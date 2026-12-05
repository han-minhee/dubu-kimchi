use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::context::prefix::FrozenPrefix;
use crate::path_util::display_path_slash;
use crate::types::{ChatMessage, Phase, PlanStep, render_steps_markdown};

#[derive(Debug, Clone)]
pub struct RuntimeStateTail {
    pub phase: Phase,
    pub repo_root: PathBuf,
    pub worktree_path: PathBuf,
    pub git_branch: String,
    pub dirty_files: Vec<String>,
    pub pinned_rules: String,
    pub todo_markdown: String,
    pub allowed_tool_names: Vec<String>,
    pub focus: Option<String>,
    pub steps: Vec<PlanStep>,
    pub active_background_tasks: usize,
    pub active_subagents: usize,
}

impl RuntimeStateTail {
    #[must_use]
    pub fn render(&self) -> String {
        let mut out = String::new();
        out.push_str("<runtime_state>\n");
        out.push_str(&format!("phase: {}\n", self.phase.as_str()));
        if let Some(ref f) = self.focus {
            out.push_str(&format!("focus: {f}\n"));
        }
        out.push_str(&format!(
            "repo_root: {}\n",
            display_path_slash(&self.repo_root)
        ));
        out.push_str(&format!(
            "worktree: {}\n",
            display_path_slash(&self.worktree_path)
        ));
        out.push_str(&format!("git_branch: {}\n", self.git_branch));
        out.push_str(&format!(
            "active_background_tasks: {}\nactive_subagents: {}\n",
            self.active_background_tasks, self.active_subagents
        ));
        out.push_str(&format!(
            "allowed_tools: {}\n",
            self.allowed_tool_names.join(", ")
        ));
        if !self.dirty_files.is_empty() {
            out.push_str("dirty_files:\n");
            for f in self.dirty_files.iter().take(20) {
                out.push_str(&format!("  - {f}\n"));
            }
        }
        if !self.pinned_rules.trim().is_empty() {
            out.push_str("\n# Pinned Repository Rules\n");
            out.push_str(self.pinned_rules.trim());
            out.push('\n');
        }
        if !self.todo_markdown.trim().is_empty() {
            out.push_str("\n# Active Plan (todo.md)\n");
            out.push_str(self.todo_markdown.trim());
            out.push('\n');
        } else if !self.steps.is_empty() {
            out.push_str("\n# Active Steps\n");
            out.push_str(&render_steps_markdown(&self.steps));
        }
        out.push_str("</runtime_state>");
        out
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnRecord {
    pub index: usize,
    pub message: ChatMessage,
    pub is_tool_observation: bool,
    pub tool_name: Option<String>,
    pub target_hint: Option<String>,
    pub is_error: bool,
    pub masked: bool,
    pub spilled_path: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactionReport {
    pub epoch: u32,
    pub masked_turns: usize,
    pub preserved_trailing_window: usize,
    pub estimated_tokens_before: usize,
    pub estimated_tokens_after: usize,
}

/// Manages KV-cache-first append-only conversation turns and Epoch Observation Masking.
/// Within an epoch, turns are strictly appended without mutating earlier messages so local
/// prefix caches (vLLM APC / SGLang RadixTree / llama.cpp slot cache) stay warm.
pub struct ContextManager {
    pub prefix: FrozenPrefix,
    turns: Vec<TurnRecord>,
    pub epoch: u32,
    pub observation_window_m: usize,
    pub compaction_threshold: usize,
    pub last_reported_prompt_tokens: usize,
    obs_dir: PathBuf,
    last_tail_rendered: Option<String>,
}

impl ContextManager {
    #[must_use]
    pub fn new(
        prefix: FrozenPrefix,
        observation_window_m: usize,
        compaction_threshold: usize,
        obs_dir: PathBuf,
    ) -> Self {
        Self {
            prefix,
            turns: Vec::new(),
            epoch: 0,
            observation_window_m,
            compaction_threshold,
            last_reported_prompt_tokens: 0,
            obs_dir,
            last_tail_rendered: None,
        }
    }

    pub fn append_user(&mut self, content: impl Into<String>) {
        self.push_record(ChatMessage::user(content), false, None, None, false);
    }

    pub fn append_assistant(&mut self, content: impl Into<String>) {
        self.push_record(ChatMessage::assistant(content), false, None, None, false);
    }

    pub fn append_tool_observation(
        &mut self,
        tool_call_id: impl Into<String>,
        tool_name: impl Into<String>,
        target_hint: Option<String>,
        content: impl Into<String>,
        is_error: bool,
    ) {
        let name = tool_name.into();
        let msg = ChatMessage::tool(tool_call_id, name.clone(), content);
        self.push_record(msg, true, Some(name), target_hint, is_error);
    }

    fn push_record(
        &mut self,
        message: ChatMessage,
        is_tool_observation: bool,
        tool_name: Option<String>,
        target_hint: Option<String>,
        is_error: bool,
    ) {
        let index = self.turns.len();
        self.turns.push(TurnRecord {
            index,
            message,
            is_tool_observation,
            tool_name,
            target_hint,
            is_error,
            masked: false,
            spilled_path: None,
        });
    }

    /// Rough conservative token estimate (~3.5 chars/token + overhead) used between API usage reports.
    #[must_use]
    pub fn estimated_tokens(&self) -> usize {
        let mut chars = self.prefix.system_prompt.len();
        for t in &self.turns {
            chars += t.message.content.len() + 32;
        }
        let char_est = chars.div_ceil(3);
        char_est.max(self.last_reported_prompt_tokens)
    }

    pub fn record_reported_prompt_tokens(&mut self, prompt_tokens: usize) {
        if prompt_tokens > 0 {
            self.last_reported_prompt_tokens = prompt_tokens;
        }
    }

    /// Append a tail `<runtime_state>` update only if its content changed since the last tail injection,
    /// keeping intra-epoch prefix completely stable when phase/rules haven't changed.
    pub fn ensure_state_tail(&mut self, tail: &RuntimeStateTail) {
        let rendered = tail.render();
        if self.last_tail_rendered.as_deref() == Some(rendered.as_str()) {
            return;
        }
        self.last_tail_rendered = Some(rendered.clone());
        self.push_record(ChatMessage::user(rendered), false, None, None, false);
    }

    pub fn maybe_compact(&mut self, tail: &RuntimeStateTail) -> Option<CompactionReport> {
        let est = self.estimated_tokens();
        if est < self.compaction_threshold {
            return None;
        }
        Some(self.compact_now(tail))
    }

    /// Perform Epoch Observation Masking:
    /// 1. Preserve trailing `observation_window_m` turns verbatim (including errors).
    /// 2. Persist and mask older `ToolObservation` turns to recoverable file pointers.
    /// 3. Increment epoch and append refreshed `<runtime_state>` tail after masking.
    pub fn compact_now(&mut self, tail: &RuntimeStateTail) -> CompactionReport {
        let before = self.estimated_tokens();
        let cutoff = self.turns.len().saturating_sub(self.observation_window_m);
        let mut masked_turns = 0usize;

        let _ = std::fs::create_dir_all(&self.obs_dir);

        for turn in self.turns.iter_mut().take(cutoff) {
            if !turn.is_tool_observation || turn.masked {
                continue;
            }
            // Keep very small observations inline; masking them saves nothing.
            if turn.message.content.len() < 160 {
                continue;
            }
            let spill_path = self.obs_dir.join(format!("turn-{:04}.txt", turn.index));
            let _ = std::fs::write(&spill_path, &turn.message.content);

            let tool = turn.tool_name.as_deref().unwrap_or("tool");
            let target = turn.target_hint.as_deref().unwrap_or("-");
            let err_tag = if turn.is_error { " error=true" } else { "" };
            let pointer = format!(
                "[masked obs turn={} tool={} target={}{} chars={}; full output: {}]",
                turn.index,
                tool,
                target,
                err_tag,
                turn.message.content.len(),
                display_path_slash(&spill_path)
            );
            turn.message.content = pointer;
            turn.masked = true;
            turn.spilled_path = Some(spill_path);
            masked_turns += 1;
        }

        self.epoch += 1;
        self.last_reported_prompt_tokens = 0;

        // Always append refreshed constraints/worktree/todo tail AFTER compaction.
        let rendered = tail.render();
        self.last_tail_rendered = Some(rendered.clone());
        self.push_record(ChatMessage::user(rendered), false, None, None, false);

        let after = self.estimated_tokens();
        CompactionReport {
            epoch: self.epoch,
            masked_turns,
            preserved_trailing_window: self.observation_window_m,
            estimated_tokens_before: before,
            estimated_tokens_after: after,
        }
    }

    #[must_use]
    pub fn build_messages(&self) -> Vec<ChatMessage> {
        let mut out = Vec::with_capacity(1 + self.turns.len());
        out.push(ChatMessage::system(self.prefix.system_prompt.clone()));
        for turn in &self.turns {
            out.push(turn.message.clone());
        }
        out
    }

    #[must_use]
    pub fn turns(&self) -> &[TurnRecord] {
        &self.turns
    }

    pub fn restore_turns(&mut self, epoch: u32, turns: Vec<TurnRecord>) {
        self.epoch = epoch;
        self.turns = turns;
        self.last_tail_rendered = None;
    }

    #[must_use]
    pub fn obs_dir(&self) -> &Path {
        &self.obs_dir
    }
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::*;

    #[test]
    fn epoch_compaction_masks_old_observations_and_appends_refreshed_tail() {
        let dir = tempdir().expect("tempdir");
        let prefix = FrozenPrefix::build(&[], &[]);
        let mut ctx = ContextManager::new(prefix, 2, 100, dir.path().join("obs"));

        let tail = RuntimeStateTail {
            phase: Phase::Exec,
            repo_root: dir.path().to_path_buf(),
            worktree_path: dir.path().to_path_buf(),
            git_branch: "feat/test".to_owned(),
            dirty_files: vec!["src/lib.rs".to_owned()],
            pinned_rules: "Always keep pure Rust.".to_owned(),
            todo_markdown: "- [ ] 1. Edit lib.rs".to_owned(),
            allowed_tool_names: vec!["fs_read".to_owned(), "fs_edit".to_owned()],
            focus: None,
            steps: Vec::new(),
            active_background_tasks: 0,
            active_subagents: 0,
        };

        ctx.append_user("Fix lib.rs");
        ctx.append_assistant("Reading lib.rs");
        ctx.append_tool_observation(
            "c1",
            "fs_read",
            Some("src/lib.rs:1-40".to_owned()),
            "x".repeat(400),
            false,
        );
        ctx.append_assistant("Got it");
        // Within trailing window M=2:
        ctx.append_tool_observation(
            "c2",
            "shell_exec",
            Some("cargo test".to_owned()),
            format!("FAILED error trace: {}", "e".repeat(250)),
            true,
        );

        let report = ctx.compact_now(&tail);
        assert_eq!(report.epoch, 1);
        assert_eq!(report.masked_turns, 1);

        let msgs = ctx.build_messages();
        // System prompt at index 0 stays untouched
        assert_eq!(msgs[0].role, "system");
        // Old observation at index 3 (1 user, 2 assistant, 3 tool obs) was masked and spilled
        assert!(
            msgs[3]
                .content
                .starts_with("[masked obs turn=2 tool=fs_read")
        );
        let spilled = dir.path().join("obs").join("turn-0002.txt");
        assert!(spilled.exists());
        // Trailing observation at index 5 stays verbatim with error trace!
        assert!(msgs[5].content.contains("FAILED error trace"));
        // Refreshed <runtime_state> tail appended at the very end (never prepended!)
        let last = msgs.last().expect("tail message");
        assert!(last.content.contains("<runtime_state>"));
        assert!(last.content.contains("Always keep pure Rust."));
        assert!(last.content.contains("feat/test"));
    }
}
