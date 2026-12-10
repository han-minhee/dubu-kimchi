use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tempfile::NamedTempFile;

use crate::context::epoch::TurnRecord;
use crate::llm::client::UsageStats;
use crate::runtime::messaging::now_ms;
use crate::types::{ArtifactMetadata, Phase, PlanArtifact, PlanStep};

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
