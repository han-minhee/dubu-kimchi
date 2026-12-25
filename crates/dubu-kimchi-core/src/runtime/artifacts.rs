use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tempfile::NamedTempFile;
use uuid::Uuid;

use crate::context::epoch::{TurnRecord, safe_compaction_split_index};
use crate::llm::client::UsageStats;
use crate::orchestrator::trace::TraceStats;
use crate::runtime::messaging::now_ms;
use crate::types::{ArtifactMetadata, Phase, PlanArtifact, PlanStep, render_steps_markdown};

/// Manages Antigravity-style Markdown artifacts (`<session>/artifacts/`) and scratch files
/// (`<session>/scratch/`).
#[derive(Clone)]
pub struct ArtifactStore {
    artifacts_dir: PathBuf,
    scratch_dir: PathBuf,
}

impl ArtifactStore {
    #[must_use]
    pub fn new(session_dir: &Path) -> Self {
        let artifacts_dir = session_dir.join("artifacts");
        let scratch_dir = session_dir.join("scratch");
        let _ = std::fs::create_dir_all(&artifacts_dir);
        let _ = std::fs::create_dir_all(&scratch_dir);
        Self {
            artifacts_dir,
            scratch_dir,
        }
    }

    pub fn write_artifact(
        &self,
        name: &str,
        content: &str,
        summary: &str,
        user_facing: bool,
        request_feedback: bool,
    ) -> Result<(PathBuf, ArtifactMetadata)> {
        let safe_name = sanitize_artifact_name(name)?;
        let _ = std::fs::create_dir_all(&self.artifacts_dir);
        let target = self.artifacts_dir.join(&safe_name);
        let meta_path = self.artifacts_dir.join(format!("{safe_name}.meta.json"));

        let now = now_ms();
        let created_ms = if meta_path.exists() {
            std::fs::read_to_string(&meta_path)
                .ok()
                .and_then(|s| serde_json::from_str::<ArtifactMetadata>(&s).ok())
                .map_or(now, |m| m.created_ms)
        } else {
            now
        };

        let meta = ArtifactMetadata {
            name: safe_name,
            summary: summary.to_owned(),
            user_facing,
            request_feedback,
            created_ms,
            updated_ms: now,
        };

        std::fs::write(&target, content)?;
        std::fs::write(&meta_path, serde_json::to_string_pretty(&meta)?)?;
        Ok((target, meta))
    }

    #[must_use]
    pub fn list_artifacts(&self) -> Vec<(PathBuf, ArtifactMetadata)> {
        let Ok(entries) = std::fs::read_dir(&self.artifacts_dir) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for entry in entries.filter_map(Result::ok) {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name.ends_with(".meta.json") {
                continue;
            }
            let meta_path = self.artifacts_dir.join(format!("{name}.meta.json"));
            if let Ok(raw) = std::fs::read_to_string(&meta_path)
                && let Ok(meta) = serde_json::from_str::<ArtifactMetadata>(&raw)
            {
                out.push((path, meta));
            }
        }
        out.sort_by(|a, b| a.1.name.cmp(&b.1.name));
        out
    }

    #[must_use]
    pub fn scratch_dir(&self) -> &Path {
        &self.scratch_dir
    }

    #[must_use]
    pub fn artifacts_dir(&self) -> &Path {
        &self.artifacts_dir
    }
}

fn sanitize_artifact_name(name: &str) -> Result<String> {
    let trimmed = name.trim().replace('\\', "/");
    let base = trimmed.rsplit('/').next().unwrap_or("").trim();
    if base.is_empty() || base == "." || base == ".." || base.contains("..") {
        bail!("invalid artifact name `{name}`");
    }
    let clean: String = base
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if clean.ends_with(".md") || clean.ends_with(".json") || clean.ends_with(".txt") {
        Ok(clean)
    } else {
        Ok(format!("{clean}.md"))
    }
}

/// Writes Antigravity-compatible dual transcripts (`logs/transcript.jsonl` compact with
/// `truncated_fields` + `steps/step-<n>-output.txt` spillover, and `logs/transcript_full.jsonl`).
pub struct TranscriptLogger {
    compact_file: File,
    full_file: File,
    steps_dir: PathBuf,
    next_step_index: usize,
}

impl TranscriptLogger {
    pub fn create(session_dir: &Path, start_step_index: usize) -> Result<Self> {
        let logs_dir = session_dir.join("logs");
        let steps_dir = session_dir.join("steps");
        std::fs::create_dir_all(&logs_dir)?;
        std::fs::create_dir_all(&steps_dir)?;

        let compact_file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(logs_dir.join("transcript.jsonl"))?;
        let full_file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(logs_dir.join("transcript_full.jsonl"))?;

        Ok(Self {
            compact_file,
            full_file,
            steps_dir,
            next_step_index: start_step_index,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_step(
        &mut self,
        source: &str,
        entry_type: &str,
        model: Option<&str>,
        usage: Option<&UsageStats>,
        thinking: Option<&str>,
        tool_calls: Option<&Value>,
        content: &str,
    ) -> usize {
        let step_index = self.next_step_index;
        self.next_step_index += 1;
        let ts = now_ms();

        let full_entry = json!({
            "step_index": step_index,
            "source": source,
            "type": entry_type,
            "status": "DONE",
            "timestamp_ms": ts,
            "model": model,
            "input_tokens": usage.map(|u| u.prompt_tokens),
            "cache_read_tokens": usage.map(|u| u.cached_tokens),
            "output_tokens": usage.map(|u| u.completion_tokens),
            "thinking": thinking,
            "tool_calls": tool_calls,
            "content": content,
        });
        if let Ok(line) = serde_json::to_string(&full_entry) {
            let _ = writeln!(self.full_file, "{line}");
            let _ = self.full_file.flush();
        }

        const COMPACT_LIMIT: usize = 2000;
        let (compact_content, truncated_fields, step_output_path) = if content.len() > COMPACT_LIMIT
        {
            let spill = self.steps_dir.join(format!("step-{step_index}-output.txt"));
            let _ = std::fs::write(&spill, content);
            let mut end = COMPACT_LIMIT;
            while !content.is_char_boundary(end) && end > 0 {
                end -= 1;
            }
            (
                format!(
                    "{}...[truncated; full output at {}]",
                    &content[..end],
                    spill.display()
                ),
                Some(vec!["content"]),
                Some(spill.display().to_string()),
            )
        } else {
            (content.to_owned(), None, None)
        };

        let compact_entry = json!({
            "step_index": step_index,
            "source": source,
            "type": entry_type,
            "status": "DONE",
            "timestamp_ms": ts,
            "model": model,
            "input_tokens": usage.map(|u| u.prompt_tokens),
            "cache_read_tokens": usage.map(|u| u.cached_tokens),
            "output_tokens": usage.map(|u| u.completion_tokens),
            "thinking": thinking,
            "tool_calls": tool_calls,
            "content": compact_content,
            "truncated_fields": truncated_fields,
            "step_output_path": step_output_path,
        });
        if let Ok(line) = serde_json::to_string(&compact_entry) {
            let _ = writeln!(self.compact_file, "{line}");
            let _ = self.compact_file.flush();
        }

        step_index
    }

    #[must_use]
    pub fn next_step_index(&self) -> usize {
        self.next_step_index
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionSnapshot {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub research: Option<crate::research::ResearchState>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_session_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forked_from_turn: Option<usize>,
    #[serde(default)]
    pub plan_reviews_done: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_sha256: Option<String>,
    #[serde(default)]
    pub stats: TraceStats,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_id: Option<String>,
    pub session_id: String,
    pub goal: String,
    pub phase: Phase,
    pub focus: Option<String>,
    pub steps: Vec<PlanStep>,
    pub plan: Option<PlanArtifact>,
    pub exec_invocations_since_review: usize,
    pub transcript_step_index: usize,
    pub epoch: u32,
    pub turns: Vec<TurnRecord>,
    pub created_ms: u128,
    pub updated_ms: u128,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionSummary {
    pub session_id: String,
    pub goal: String,
    pub phase: Phase,
    pub focus: Option<String>,
    pub steps_done: usize,
    pub steps_total: usize,
    pub updated_ms: u128,
}

/// Reject empty or traversal-bearing session identifiers before joining filesystem paths.
pub fn validate_session_id(session_id: &str) -> Result<()> {
    if session_id.is_empty()
        || session_id == "."
        || session_id.contains("..")
        || session_id.contains('/')
        || session_id.contains('\\')
        || session_id.contains('\0')
    {
        bail!("invalid session id `{session_id}`");
    }
    Ok(())
}

impl SessionSnapshot {
    pub fn save_atomic(&self, session_dir: &Path) -> Result<()> {
        std::fs::create_dir_all(session_dir)?;
        let target = session_dir.join("state.json");
        let bytes = serde_json::to_vec_pretty(self)?;
        let mut tmp = NamedTempFile::new_in(session_dir)?;
        tmp.write_all(&bytes)?;
        tmp.flush()?;
        tmp.persist(&target).map_err(|e| e.error)?;
        Ok(())
    }

    pub fn load(worktree: &Path, session_id: &str) -> Result<Self> {
        validate_session_id(session_id)?;
        let path = worktree
            .join(".dubu-kimchi")
            .join("sessions")
            .join(session_id)
            .join("state.json");
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("failed to read session state {}", path.display()))?;
        Ok(serde_json::from_str(&raw)?)
    }
}

pub fn list_sessions(worktree: &Path) -> Result<Vec<SessionSummary>> {
    let sessions_dir = worktree.join(".dubu-kimchi").join("sessions");
    if !sessions_dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for entry in std::fs::read_dir(&sessions_dir)?.filter_map(Result::ok) {
        let state_path = entry.path().join("state.json");
        if !state_path.is_file() {
            continue;
        }
        if let Ok(raw) = std::fs::read_to_string(&state_path)
            && let Ok(snap) = serde_json::from_str::<SessionSnapshot>(&raw)
        {
            let steps_done = snap
                .steps
                .iter()
                .filter(|s| s.normalized_status() == "done")
                .count();
            out.push(SessionSummary {
                session_id: snap.session_id,
                goal: snap.goal,
                phase: snap.phase,
                focus: snap.focus,
                steps_done,
                steps_total: snap.steps.len(),
                updated_ms: snap.updated_ms,
            });
        }
    }
    out.sort_by_key(|a| std::cmp::Reverse(a.updated_ms));
    Ok(out)
}

pub fn list_sessions_filtered(worktree: &Path, query: Option<&str>) -> Result<Vec<SessionSummary>> {
    let sessions = list_sessions(worktree)?;
    let Some(needle) = query
        .map(|q| q.trim().to_lowercase())
        .filter(|q| !q.is_empty())
    else {
        return Ok(sessions);
    };
    Ok(sessions
        .into_iter()
        .filter(|s| {
            s.session_id.to_lowercase().contains(&needle)
                || s.goal.to_lowercase().contains(&needle)
                || s.focus
                    .as_deref()
                    .is_some_and(|f| f.to_lowercase().contains(&needle))
        })
        .collect())
}

pub fn delete_session(worktree: &Path, session_id: &str) -> Result<()> {
    validate_session_id(session_id)?;
    let sessions_dir = worktree.join(".dubu-kimchi").join("sessions");
    let target = sessions_dir.join(session_id);
    let meta = std::fs::symlink_metadata(&target)
        .with_context(|| format!("session `{session_id}` not found"))?;
    if meta.file_type().is_symlink() {
        bail!("refusing to delete symlinked session `{session_id}`");
    }
    if !meta.is_dir() {
        bail!("session `{session_id}` is not a directory");
    }
    let canon_sessions = std::fs::canonicalize(&sessions_dir)?;
    let canon_target = std::fs::canonicalize(&target)?;
    if !canon_target.starts_with(&canon_sessions) || canon_target == canon_sessions {
        bail!("session path escapes sessions directory: `{session_id}`");
    }
    std::fs::remove_dir_all(&canon_target)?;
    Ok(())
}

/// Fork `source_session_id` into a new session directory with an atomic `state.json`.
/// `at_turn` is treated as an exclusive `TurnRecord::index` boundary, adjusted backward
/// via `safe_compaction_split_index` so OpenAI tool-call pairs are never split.
pub fn fork_session(
    worktree: &Path,
    source_session_id: &str,
    at_turn: Option<usize>,
) -> Result<SessionSnapshot> {
    let source = SessionSnapshot::load(worktree, source_session_id)?;
    let forked_turns = match at_turn {
        Some(target_turn) => {
            let raw_cut = source
                .turns
                .iter()
                .position(|t| t.index >= target_turn)
                .unwrap_or(source.turns.len());
            let keep_recent = source.turns.len().saturating_sub(raw_cut);
            let safe_cut = safe_compaction_split_index(&source.turns, keep_recent);
            source.turns[..safe_cut].to_vec()
        }
        None => source.turns.clone(),
    };

    let forked_from_turn = forked_turns.len();
    let short = Uuid::new_v4().to_string()[..8].to_owned();
    let new_session_id = format!("fork-{short}");
    let now = now_ms();
    let forked = SessionSnapshot {
        research: source.research,
        parent_session_id: Some(source.session_id),
        forked_from_turn: Some(forked_from_turn),
        plan_reviews_done: source.plan_reviews_done,
        prefix_sha256: source.prefix_sha256.clone(),
        stats: TraceStats {
            prefix_sha256: source.prefix_sha256.unwrap_or_default(),
            ..TraceStats::default()
        },
        agent_id: source.agent_id,
        session_id: new_session_id.clone(),
        goal: source.goal,
        phase: source.phase,
        focus: source.focus,
        steps: source.steps,
        plan: source.plan,
        exec_invocations_since_review: source.exec_invocations_since_review,
        transcript_step_index: 0,
        epoch: source.epoch,
        turns: forked_turns,
        created_ms: now,
        updated_ms: now,
    };

    let session_dir = worktree
        .join(".dubu-kimchi")
        .join("sessions")
        .join(&new_session_id);
    forked.save_atomic(&session_dir)?;
    Ok(forked)
}

#[must_use]
pub fn export_session_markdown(snap: &SessionSnapshot) -> String {
    let mut out = String::new();
    out.push_str(&format!("# Session: {}\n\n", snap.session_id));
    out.push_str(&format!("- **Goal:** {}\n", snap.goal));
    out.push_str(&format!("- **Phase:** {}\n", snap.phase.as_str()));
    if let Some(ref focus) = snap.focus {
        out.push_str(&format!("- **Focus:** {focus}\n"));
    }
    out.push_str(&format!("- **Epoch:** {}\n", snap.epoch));
    if let Some(ref parent) = snap.parent_session_id {
        if let Some(turn) = snap.forked_from_turn {
            out.push_str(&format!("- **Forked from:** `{parent}` (at turn {turn})\n"));
        } else {
            out.push_str(&format!("- **Forked from:** `{parent}`\n"));
        }
    }
    if let Some(ref sha) = snap.prefix_sha256 {
        out.push_str(&format!("- **Prefix SHA-256:** `{sha}`\n"));
    }
    out.push_str(&format!("- **Updated (ms):** {}\n", snap.updated_ms));

    if !snap.steps.is_empty() {
        out.push_str("\n## Plan Steps\n\n");
        out.push_str(&render_steps_markdown(&snap.steps));
    }

    if let Some(ref plan) = snap.plan {
        out.push_str("\n## Plan Summary\n\n");
        out.push_str(plan.summary.trim());
        out.push('\n');
    }

    out.push_str("\n## Turns\n");
    if snap.turns.is_empty() {
        out.push_str("\n_No turns recorded._\n");
    } else {
        for turn in &snap.turns {
            let role = match turn.tool_name.as_deref() {
                Some(tool) => format!("{} / {}", turn.message.role, tool),
                None => turn.message.role.clone(),
            };
            let mut flags = Vec::new();
            if turn.is_state_tail {
                flags.push("state_tail");
            }
            if turn.is_compaction_checkpoint {
                flags.push("checkpoint");
            }
            if turn.masked {
                flags.push("masked");
            }
            if turn.is_error {
                flags.push("error");
            }
            let suffix = if flags.is_empty() {
                String::new()
            } else {
                format!(" [{}]", flags.join(", "))
            };
            out.push_str(&format!("\n### Turn {} ({role}){suffix}\n\n", turn.index));
            if turn.is_tool_observation || turn.is_state_tail {
                let fence = markdown_fence_for(&turn.message.content);
                out.push_str(&fence);
                out.push('\n');
                out.push_str(&turn.message.content);
                if !turn.message.content.ends_with('\n') {
                    out.push('\n');
                }
                out.push_str(&fence);
                out.push('\n');
            } else {
                out.push_str(&turn.message.content);
                if !turn.message.content.ends_with('\n') {
                    out.push('\n');
                }
            }
        }
    }
    out
}

fn markdown_fence_for(content: &str) -> String {
    let mut max_run = 0usize;
    let mut current = 0usize;
    for ch in content.chars() {
        if ch == '`' {
            current += 1;
            max_run = max_run.max(current);
        } else {
            current = 0;
        }
    }
    "`".repeat((max_run + 1).max(3))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ChatMessage;
    use tempfile::tempdir;

    fn sample_turn(
        index: usize,
        msg: ChatMessage,
        is_tool: bool,
        tool: Option<&str>,
    ) -> TurnRecord {
        TurnRecord {
            index,
            message: msg,
            is_tool_observation: is_tool,
            tool_name: tool.map(str::to_owned),
            target_hint: None,
            is_error: false,
            masked: false,
            is_state_tail: false,
            is_compaction_checkpoint: false,
            spilled_path: None,
        }
    }

    fn sample_snapshot(session_id: &str, goal: &str, turns: Vec<TurnRecord>) -> SessionSnapshot {
        SessionSnapshot {
            research: None,
            parent_session_id: None,
            forked_from_turn: None,
            plan_reviews_done: 2,
            prefix_sha256: Some("abc123def".to_owned()),
            stats: TraceStats {
                prefix_sha256: "abc123def".to_owned(),
                ..TraceStats::default()
            },
            agent_id: Some("coordinator".to_owned()),
            session_id: session_id.to_owned(),
            goal: goal.to_owned(),
            phase: Phase::Exec,
            focus: Some("Implementing checkpoints".to_owned()),
            steps: vec![PlanStep {
                title: "Add store".to_owned(),
                status: "done".to_owned(),
                target_files: vec!["checkpoints.rs".to_owned()],
            }],
            plan: Some(PlanArtifact {
                goal: goal.to_owned(),
                summary: "Add rollback support".to_owned(),
                steps: Vec::new(),
                replan_conditions: Vec::new(),
            }),
            exec_invocations_since_review: 1,
            transcript_step_index: 5,
            epoch: 1,
            turns,
            created_ms: 100,
            updated_ms: 200,
        }
    }

    #[test]
    fn validates_session_ids_and_rejects_traversal() {
        assert!(validate_session_id("sess-123_abc").is_ok());
        assert!(validate_session_id("").is_err());
        assert!(validate_session_id(".").is_err());
        assert!(validate_session_id("..").is_err());
        assert!(validate_session_id("../evil").is_err());
        assert!(validate_session_id("a/b").is_err());
        assert!(validate_session_id("a\\b").is_err());
        assert!(validate_session_id("a\0b").is_err());

        let dir = tempdir().expect("tempdir");
        assert!(SessionSnapshot::load(dir.path(), "../outside").is_err());
        assert!(delete_session(dir.path(), "../outside").is_err());
    }

    #[test]
    fn filter_fork_export_and_delete_sessions() {
        let dir = tempdir().expect("tempdir");
        let turns = vec![
            sample_turn(0, ChatMessage::user("start task"), false, None),
            sample_turn(1, ChatMessage::assistant("calling tool"), false, None),
            sample_turn(
                2,
                ChatMessage::tool(
                    "call-1",
                    "fs_read",
                    "file contents\n```rust\nfn main() {}\n```",
                ),
                true,
                Some("fs_read"),
            ),
            sample_turn(3, ChatMessage::user("follow up"), false, None),
            sample_turn(4, ChatMessage::assistant("final answer"), false, None),
        ];
        let snap1 = sample_snapshot("sess-alpha", "Refactor auth layer", turns);
        let snap2 = sample_snapshot("sess-beta", "Fix pagination", Vec::new());

        let s1_dir = dir.path().join(".dubu-kimchi/sessions/sess-alpha");
        let s2_dir = dir.path().join(".dubu-kimchi/sessions/sess-beta");
        snap1.save_atomic(&s1_dir).expect("save s1");
        snap2.save_atomic(&s2_dir).expect("save s2");

        // Backward-compat: legacy JSON without new fields still deserializes cleanly.
        let mut legacy_val = serde_json::to_value(&snap2).expect("to_value");
        let obj = legacy_val.as_object_mut().expect("obj");
        obj.remove("parent_session_id");
        obj.remove("forked_from_turn");
        obj.remove("plan_reviews_done");
        obj.remove("prefix_sha256");
        obj.remove("stats");
        obj.remove("agent_id");
        let legacy: SessionSnapshot = serde_json::from_value(legacy_val).expect("legacy parse");
        assert_eq!(legacy.plan_reviews_done, 0);
        assert!(legacy.parent_session_id.is_none());

        // Filter query matches goal/id/focus case-insensitively.
        assert_eq!(
            list_sessions_filtered(dir.path(), None).expect("all").len(),
            2
        );
        let filtered = list_sessions_filtered(dir.path(), Some("AUTH")).expect("filter");
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].session_id, "sess-alpha");

        // Fork at user turn 3 preserves tool-call pair (1, 2) and prefix_sha256.
        let fork3 = fork_session(dir.path(), "sess-alpha", Some(3)).expect("fork3");
        assert_eq!(fork3.turns.len(), 3);
        assert_eq!(fork3.parent_session_id.as_deref(), Some("sess-alpha"));
        assert_eq!(fork3.forked_from_turn, Some(3));
        assert_eq!(fork3.prefix_sha256.as_deref(), Some("abc123def"));
        assert_eq!(fork3.plan_reviews_done, 2);
        assert!(SessionSnapshot::load(dir.path(), &fork3.session_id).is_ok());

        // Fork at tool turn 2 backs up before assistant tool call 1 to avoid breaking the pair.
        let fork2 = fork_session(dir.path(), "sess-alpha", Some(2)).expect("fork2");
        assert_eq!(fork2.turns.len(), 1);
        assert_eq!(fork2.turns[0].index, 0);

        // Export markdown includes metadata, steps, plan summary, and escaped code fences.
        let md = export_session_markdown(&fork3);
        assert!(md.contains("# Session: fork-"));
        assert!(md.contains("Forked from:** `sess-alpha` (at turn 3)"));
        assert!(md.contains("Prefix SHA-256:** `abc123def`"));
        assert!(md.contains("## Plan Steps"));
        assert!(md.contains("````"));
        assert!(md.contains("fs_read"));

        // Delete removes session cleanly and rejects missing session.
        delete_session(dir.path(), &fork2.session_id).expect("delete fork2");
        assert!(SessionSnapshot::load(dir.path(), &fork2.session_id).is_err());
        assert!(delete_session(dir.path(), &fork2.session_id).is_err());
    }
}
