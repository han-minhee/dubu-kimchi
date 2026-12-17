use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::context::prefix::FrozenPrefix;
use crate::llm::vision::estimate_image_tokens;
use crate::path_util::display_path_slash;
use crate::types::{
    ChatMessage, ImageAttachment, Phase, PlanStep, ToolInvocation, render_steps_markdown,
};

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
        self.render_with_options(true)
    }

    #[must_use]
    pub fn render_with_options(&self, include_pinned_rules: bool) -> String {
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
        if include_pinned_rules && !self.pinned_rules.trim().is_empty() {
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
    #[serde(default)]
    pub is_state_tail: bool,
    #[serde(default)]
    pub is_compaction_checkpoint: bool,
    pub spilled_path: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactionReport {
    pub epoch: u32,
    pub masked_turns: usize,
    #[serde(default)]
    pub stripped_thinking_turns: usize,
    #[serde(default)]
    pub collapsed_state_tails: usize,
    #[serde(default)]
    pub deduped_observations: usize,
    pub preserved_trailing_window: usize,
    pub estimated_tokens_before: usize,
    pub estimated_tokens_after: usize,
    #[serde(default = "default_strategy")]
    pub strategy: String,
    #[serde(default)]
    pub folded_turns: usize,
    #[serde(default)]
    pub checkpoint_chars: usize,
    #[serde(default)]
    pub manual: bool,
    #[serde(default)]
    pub focus_note: Option<String>,
}

fn default_strategy() -> String {
    "epoch_masking".to_owned()
}

#[derive(Debug, Clone)]
pub struct CheckpointCandidate {
    pub split_idx: usize,
    pub folded_turns: usize,
    pub prior_checkpoint: Option<String>,
    pub formatted_transcript: String,
    pub foldable_messages: Vec<ChatMessage>,
}

/// Manages KV-cache-first append-only conversation turns and progressive Epoch Compaction.
/// Within an epoch, turns are strictly appended without mutating earlier messages so local
/// prefix caches (vLLM APC / SGLang RadixTree / llama.cpp slot cache) stay warm.
pub struct ContextManager {
    pub prefix: FrozenPrefix,
    turns: Vec<TurnRecord>,
    pub epoch: u32,
    pub observation_window_m: usize,
    pub min_observation_window_m: usize,
    pub strip_old_thinking_on_compact: bool,
    pub compaction_threshold: usize,
    pub last_reported_prompt_tokens: usize,
    chars_per_token_x100: usize,
    obs_dir: PathBuf,
    last_tail_rendered: Option<String>,
    pinned_rules_emitted_in_epoch: bool,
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
            min_observation_window_m: observation_window_m,
            strip_old_thinking_on_compact: true,
            compaction_threshold,
            last_reported_prompt_tokens: 0,
            chars_per_token_x100: 300,
            obs_dir,
            last_tail_rendered: None,
            pinned_rules_emitted_in_epoch: false,
        }
    }

    #[must_use]
    pub fn with_compaction_options(
        mut self,
        min_window_m: usize,
        strip_old_thinking: bool,
    ) -> Self {
        self.min_observation_window_m = min_window_m.clamp(1, self.observation_window_m.max(1));
        self.strip_old_thinking_on_compact = strip_old_thinking;
        self
    }

    pub fn append_user(&mut self, content: impl Into<String>) {
        self.push_record(ChatMessage::user(content), false, None, None, false);
    }

    pub fn append_user_with_images(
        &mut self,
        content: impl Into<String>,
        attachments: Vec<ImageAttachment>,
    ) {
        self.push_record(
            ChatMessage::user_with_images(content, attachments),
            false,
            None,
            None,
            false,
        );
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

    pub(crate) fn append_tool_result(
        &mut self,
        call: &ToolInvocation,
        target_hint: Option<String>,
        content: String,
        is_error: bool,
    ) {
        let mut msg = ChatMessage::tool(&call.id, &call.name, content);
        msg.tool_arguments = Some(call.arguments.to_string());
        self.push_record(msg, true, Some(call.name.clone()), target_hint, is_error);
    }

    fn push_record(
        &mut self,
        message: ChatMessage,
        is_tool_observation: bool,
        tool_name: Option<String>,
        target_hint: Option<String>,
        is_error: bool,
    ) {
        self.push_record_with_tail(
            message,
            is_tool_observation,
            tool_name,
            target_hint,
            is_error,
            false,
        );
    }

    fn push_record_with_tail(
        &mut self,
        message: ChatMessage,
        is_tool_observation: bool,
        tool_name: Option<String>,
        target_hint: Option<String>,
        is_error: bool,
        is_state_tail: bool,
    ) {
        let index = self.turns.iter().map(|t| t.index + 1).max().unwrap_or(0);
        self.turns.push(TurnRecord {
            index,
            message,
            is_tool_observation,
            tool_name,
            target_hint,
            is_error,
            masked: false,
            is_state_tail,
            is_compaction_checkpoint: false,
            spilled_path: None,
        });
    }

    fn raw_char_count(&self) -> usize {
        let mut chars = self.prefix.system_prompt.len();
        for t in &self.turns {
            chars += t.message.content.len() + 32;
            if let Some(arguments) = &t.message.tool_arguments {
                chars += arguments.len() + 80;
            }
        }
        chars
    }

    /// Rough conservative token estimate (~3 chars/token initially, EMA-calibrated from usage),
    /// plus estimated tokens for any live base64 image attachments.
    #[must_use]
    pub fn char_estimated_tokens(&self) -> usize {
        let chars = self.raw_char_count();
        let text_tokens = chars
            .saturating_mul(100)
            .div_ceil(self.chars_per_token_x100.max(100));
        let image_tokens: usize = self
            .turns
            .iter()
            .flat_map(|t| t.message.attachments.iter())
            .filter(|att| att.data_base64.is_some())
            .map(|att| estimate_image_tokens(att, 0))
            .sum();
        text_tokens.saturating_add(image_tokens)
    }

    /// Count active (unmasked) image attachments currently retained in context.
    #[must_use]
    pub fn active_image_count(&self) -> usize {
        self.turns
            .iter()
            .flat_map(|t| t.message.attachments.iter())
            .filter(|att| att.data_base64.is_some())
            .count()
    }

    /// Conservative token estimate taking the max of char estimate and reported server usage.
    #[must_use]
    pub fn estimated_tokens(&self) -> usize {
        self.char_estimated_tokens()
            .max(self.last_reported_prompt_tokens)
    }

    pub fn record_reported_prompt_tokens(&mut self, prompt_tokens: usize) {
        if prompt_tokens > 0 {
            self.last_reported_prompt_tokens = prompt_tokens;
            let raw_chars = self.raw_char_count();
            if raw_chars >= 60 {
                let observed_x100 = (raw_chars.saturating_mul(100) / prompt_tokens).clamp(270, 450);
                self.chars_per_token_x100 = (self.chars_per_token_x100 * 3 + observed_x100) / 4;
            }
        }
    }

    /// Append a tail `<runtime_state>` update only if its content changed since the last tail injection,
    /// keeping intra-epoch prefix completely stable when phase/rules haven't changed, and omitting
    /// static pinned rules on subsequent intra-epoch tail updates.
    pub fn ensure_state_tail(&mut self, tail: &RuntimeStateTail) {
        let rendered = tail.render_with_options(!self.pinned_rules_emitted_in_epoch);
        if self.last_tail_rendered.as_deref() == Some(rendered.as_str()) {
            return;
        }
        self.pinned_rules_emitted_in_epoch = true;
        self.last_tail_rendered = Some(rendered.clone());
        self.push_record_with_tail(ChatMessage::user(rendered), false, None, None, false, true);
    }

    pub fn maybe_compact(&mut self, tail: &RuntimeStateTail) -> Option<CompactionReport> {
        let est = self.estimated_tokens();
        if est < self.compaction_threshold {
            return None;
        }
        if !self.has_reclaimable_turns() {
            return None;
        }
        Some(self.compact_now(tail))
    }

    pub(crate) fn has_reclaimable_turns(&self) -> bool {
        let min_win = self.min_observation_window_m.min(self.observation_window_m);
        let cutoff = safe_compaction_split_index(&self.turns, min_win);

        // A lone `<runtime_state>` tail cannot shrink context because compact_now appends
        // a refreshed tail (with pinned rules), which would grow tokens while busting KV cache.
        let pre_window_tails = self
            .turns
            .iter()
            .take(cutoff)
            .filter(|t| t.is_state_tail)
            .count();
        let pre_window_reclaimable = pre_window_tails >= 2
            || self.turns.iter().take(cutoff).any(|t| {
                (t.is_tool_observation && !t.masked && t.message.content.len() >= 160)
                    || t.message
                        .attachments
                        .iter()
                        .any(|att| att.data_base64.is_some())
                    || (self.strip_old_thinking_on_compact
                        && t.message.role == "assistant"
                        && strip_think_blocks(&t.message.content).is_some())
            });
        let prior_think_reclaimable = self.strip_old_thinking_on_compact
            && self
                .turns
                .iter()
                .take(self.turns.len().saturating_sub(1))
                .any(|t| {
                    t.message.role == "assistant"
                        && strip_think_blocks(&t.message.content).is_some()
                });
        if pre_window_reclaimable || prior_think_reclaimable {
            return true;
        }

        // Check for duplicate or covered non-error read-only observations.
        self.turns.iter().any(|t| {
            t.is_tool_observation
                && !t.masked
                && !t.is_error
                && t.message.content.len() > 80
                && superseding_read_only_turn(&self.turns, t).is_some()
        })
    }

    #[must_use]
    pub fn has_reclaimable_for_manual(&self) -> bool {
        self.has_reclaimable_turns() || self.turns.iter().filter(|t| !t.is_state_tail).count() >= 2
    }

    /// Perform multi-stage Epoch Compaction:
    /// 1. Deduplicate earlier non-error `fs_read` observations for the same target.
    /// 2. Collapse superseded `<runtime_state>` tails, mask older `ToolObservation` turns to disk,
    ///    and strip `<think>` blocks from old assistant messages outside the trailing window.
    /// 3. If still above `compaction_threshold`, progressively shrink the trailing window down toward
    ///    `min_observation_window_m` (preserving the newest turns verbatim).
    /// 4. Increment epoch and append a single refreshed `<runtime_state>` tail.
    pub fn compact_now(&mut self, tail: &RuntimeStateTail) -> CompactionReport {
        let before = self.estimated_tokens();
        let mut masked_turns = 0usize;
        let mut stripped_thinking_turns = 0usize;
        let mut collapsed_state_tails = 0usize;
        let mut deduped_observations = 0usize;

        let _ = std::fs::create_dir_all(&self.obs_dir);

        // Pass A: Deduplicate older read-only observations with identical or subsumed targets.
        let superseding: Vec<Option<usize>> = self
            .turns
            .iter()
            .map(|t| {
                if t.is_tool_observation && !t.masked && !t.is_error {
                    superseding_read_only_turn(&self.turns, t)
                } else {
                    None
                }
            })
            .collect();
        for (turn, sup_idx) in self.turns.iter_mut().zip(superseding) {
            if let Some(latest_idx) = sup_idx {
                let tool = turn.tool_name.as_deref().unwrap_or("tool");
                let target = turn.target_hint.as_deref().unwrap_or("-");
                let placeholder = format!(
                    "[superseded obs turn={} tool={tool} target={target}; newer read at turn={latest_idx}]",
                    turn.index
                );
                if turn.message.content.len() > placeholder.len() {
                    turn.message.content = placeholder;
                    turn.masked = true;
                    deduped_observations += 1;
                }
            }
        }

        // Pass B & C: Compact outside trailing `window`, halving toward `min_observation_window_m` if still over threshold.
        let min_win = self.min_observation_window_m.min(self.observation_window_m);
        let mut window = self.observation_window_m;
        let refreshed_tail = tail.render_with_options(true);
        let refreshed_tail_tokens = (refreshed_tail.len() + 32).div_ceil(3);

        loop {
            let cutoff = safe_compaction_split_index(&self.turns, window);
            let mut remove_flags = vec![false; self.turns.len()];

            for (pos, turn) in self.turns.iter_mut().take(cutoff).enumerate() {
                if turn.is_state_tail {
                    remove_flags[pos] = true;
                    collapsed_state_tails += 1;
                    continue;
                }
                if turn.is_tool_observation && !turn.masked && turn.message.content.len() >= 160 {
                    let spill_path = self.obs_dir.join(format!("turn-{:04}.txt", turn.index));
                    if std::fs::write(&spill_path, &turn.message.content).is_err() {
                        continue;
                    }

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
                } else {
                    if !turn.message.attachments.is_empty() {
                        let mut masked_imgs = Vec::new();
                        for att in &mut turn.message.attachments {
                            if att.data_base64.take().is_some() {
                                let dims = match (att.width, att.height) {
                                    (Some(w), Some(h)) => format!("{w}x{h}"),
                                    _ => "unknown".to_owned(),
                                };
                                let short_sha: String = att.sha256.chars().take(8).collect();
                                masked_imgs.push(format!(
                                    "[masked image path={} {dims} sha256={short_sha}; call fs_read_image to re-inspect]",
                                    att.path
                                ));
                                masked_turns += 1;
                            }
                        }
                        if !masked_imgs.is_empty() {
                            if !turn.message.content.is_empty() {
                                turn.message.content.push('\n');
                            }
                            turn.message.content.push_str(&masked_imgs.join("\n"));
                            turn.masked = true;
                        }
                    }
                    if self.strip_old_thinking_on_compact
                        && turn.message.role == "assistant"
                        && let Some(stripped) = strip_think_blocks(&turn.message.content)
                    {
                        turn.message.content = stripped;
                        stripped_thinking_turns += 1;
                    }
                }
            }

            if remove_flags.iter().any(|&r| r) {
                let mut iter = remove_flags.into_iter();
                self.turns.retain(|_| !iter.next().unwrap_or(false));
            }

            if self.strip_old_thinking_on_compact {
                let keep_last = self.turns.len().saturating_sub(1);
                for turn in self.turns.iter_mut().take(keep_last) {
                    if turn.message.role == "assistant"
                        && let Some(stripped) = strip_think_blocks(&turn.message.content)
                    {
                        turn.message.content = stripped;
                        stripped_thinking_turns += 1;
                    }
                }
            }

            if (self.char_estimated_tokens() + refreshed_tail_tokens) >= self.compaction_threshold
                && window > min_win
            {
                window = (window / 2).max(min_win);
            } else {
                break;
            }
        }

        self.epoch += 1;
        self.last_reported_prompt_tokens = 0;

        // Always append refreshed constraints/worktree/todo tail AFTER compaction when anything was compacted or state changed.
        let total_reclaimed =
            masked_turns + stripped_thinking_turns + collapsed_state_tails + deduped_observations;
        if total_reclaimed > 0
            || self.last_tail_rendered.as_deref() != Some(refreshed_tail.as_str())
        {
            self.last_tail_rendered = Some(refreshed_tail.clone());
            self.pinned_rules_emitted_in_epoch = true;
            self.push_record_with_tail(
                ChatMessage::user(refreshed_tail),
                false,
                None,
                None,
                false,
                true,
            );
        }

        let after = self.estimated_tokens();
        let preserved_trailing = self
            .turns
            .iter()
            .filter(|t| !t.is_state_tail)
            .count()
            .min(window);
        CompactionReport {
            epoch: self.epoch,
            masked_turns,
            stripped_thinking_turns,
            collapsed_state_tails,
            deduped_observations,
            preserved_trailing_window: preserved_trailing,
            estimated_tokens_before: before,
            estimated_tokens_after: after,
            strategy: "epoch_masking".to_owned(),
            folded_turns: 0,
            checkpoint_chars: 0,
            manual: false,
            focus_note: None,
        }
    }

    #[must_use]
    pub fn prepare_checkpoint_input(
        &self,
        keep_recent: usize,
        max_input_chars: usize,
    ) -> Option<CheckpointCandidate> {
        let split_idx = safe_compaction_split_index(&self.turns, keep_recent);
        let foldable_turns = self.turns[..split_idx]
            .iter()
            .filter(|t| !t.is_state_tail)
            .count();
        if foldable_turns < 2 {
            return None;
        }

        let prior_checkpoint = self.turns[..split_idx]
            .iter()
            .rev()
            .find(|t| t.is_compaction_checkpoint)
            .map(|t| t.message.content.clone());

        let mut foldable_messages = Vec::with_capacity(foldable_turns);
        let mut transcript = String::new();
        for turn in &self.turns[..split_idx] {
            if turn.is_state_tail {
                continue;
            }
            foldable_messages.push(turn.message.clone());
            let mut body = turn.message.content.clone();
            if turn.message.role == "assistant"
                && let Some(stripped) = strip_think_blocks(&body)
            {
                body = stripped;
            }
            if turn.is_tool_observation && body.len() > 600 {
                let preview: String = body.chars().take(500).collect();
                body = format!("{preview}... [truncated {} chars]", body.len());
            }
            for att in &turn.message.attachments {
                let dims = match (att.width, att.height) {
                    (Some(w), Some(h)) => format!("{w}x{h}"),
                    _ => "unknown".to_owned(),
                };
                body.push_str(&format!(
                    "\n[image path={} mime={} {} bytes={}]",
                    att.path, att.mime_type, dims, att.bytes
                ));
            }
            let line = format!(
                "[turn {} role={}{}]\n{}\n\n",
                turn.index,
                turn.message.role,
                turn.tool_name
                    .as_deref()
                    .map(|n| format!(" tool={n}"))
                    .unwrap_or_default(),
                body
            );
            if transcript.len() + line.len() <= max_input_chars {
                transcript.push_str(&line);
            } else {
                let rem = max_input_chars.saturating_sub(transcript.len());
                if rem > 48 {
                    let clip: String = line.chars().take(rem - 24).collect();
                    transcript.push_str(&clip);
                    transcript.push_str("\n...[clipped]\n");
                }
                break;
            }
        }

        Some(CheckpointCandidate {
            split_idx,
            folded_turns: foldable_turns,
            prior_checkpoint,
            formatted_transcript: transcript,
            foldable_messages,
        })
    }

    pub fn compact_deterministic_fold(
        &mut self,
        tail: &RuntimeStateTail,
        keep_recent: usize,
        manual: bool,
        focus_note: Option<&str>,
    ) -> Option<CompactionReport> {
        let split_idx = safe_compaction_split_index(&self.turns, keep_recent);
        let foldable_count = self.turns[..split_idx]
            .iter()
            .filter(|t| !t.is_state_tail)
            .count();
        if foldable_count < 2 {
            return None;
        }

        let summary = build_deterministic_checkpoint_body(&self.turns[..split_idx], focus_note);
        Some(self.apply_checkpoint_summary(
            split_idx,
            &summary,
            "deterministic_fold",
            tail,
            manual,
            focus_note,
        ))
    }

    pub fn apply_checkpoint_summary(
        &mut self,
        split_idx: usize,
        summary_text: &str,
        strategy: &str,
        tail: &RuntimeStateTail,
        manual: bool,
        focus_note: Option<&str>,
    ) -> CompactionReport {
        let before = self.estimated_tokens();
        let clamped_split = split_idx.min(self.turns.len());
        let next_epoch = self.epoch + 1;
        let _ = std::fs::create_dir_all(&self.obs_dir);
        let archive_path = self
            .obs_dir
            .join(format!("epoch-{next_epoch:04}-archive.txt"));

        let mut archive_text = String::new();
        let mut folded_turns = 0usize;
        for t in &self.turns[..clamped_split] {
            if !t.is_state_tail {
                folded_turns += 1;
            }
            archive_text.push_str(&format!(
                "=== turn {} role={} tool={:?} target={:?} ===\n{}\n",
                t.index, t.message.role, t.tool_name, t.target_hint, t.message.content
            ));
            for att in &t.message.attachments {
                archive_text.push_str(&format!(
                    "[image path={} mime={} bytes={} sha256={}]\n",
                    att.path, att.mime_type, att.bytes, att.sha256
                ));
            }
            archive_text.push('\n');
        }
        let _ = std::fs::write(&archive_path, archive_text);

        let next_index = self.turns.iter().map(|t| t.index + 1).max().unwrap_or(0);
        self.turns.drain(..clamped_split);
        let collapsed_state_tails = self.turns.iter().filter(|t| t.is_state_tail).count();
        self.turns.retain(|t| !t.is_state_tail);

        let checkpoint_body = format!(
            "<compaction_checkpoint epoch=\"{next_epoch}\" mode=\"{strategy}\" archive=\"{}\">\n{}\n</compaction_checkpoint>",
            display_path_slash(&archive_path),
            summary_text.trim()
        );
        let checkpoint_chars = checkpoint_body.len();

        self.turns.insert(
            0,
            TurnRecord {
                index: next_index,
                message: ChatMessage::user(checkpoint_body),
                is_tool_observation: false,
                tool_name: None,
                target_hint: None,
                is_error: false,
                masked: false,
                is_state_tail: false,
                is_compaction_checkpoint: true,
                spilled_path: Some(archive_path),
            },
        );

        let preserved_trailing_window = self.turns.len().saturating_sub(1);
        self.epoch = next_epoch;
        self.last_reported_prompt_tokens = 0;

        let refreshed_tail = tail.render_with_options(true);
        self.last_tail_rendered = Some(refreshed_tail.clone());
        self.pinned_rules_emitted_in_epoch = true;
        self.push_record_with_tail(
            ChatMessage::user(refreshed_tail),
            false,
            None,
            None,
            false,
            true,
        );

        let after = self.estimated_tokens();
        CompactionReport {
            epoch: self.epoch,
            masked_turns: 0,
            stripped_thinking_turns: 0,
            collapsed_state_tails,
            deduped_observations: 0,
            preserved_trailing_window,
            estimated_tokens_before: before,
            estimated_tokens_after: after,
            strategy: strategy.to_owned(),
            folded_turns,
            checkpoint_chars,
            manual,
            focus_note: focus_note.map(str::to_owned),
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
        self.pinned_rules_emitted_in_epoch = false;
    }

    #[must_use]
    pub fn obs_dir(&self) -> &Path {
        &self.obs_dir
    }
}

fn is_dedupable_read_only_tool(name: &str) -> bool {
    matches!(
        name,
        "code_outline" | "fs_grep" | "fs_glob" | "git_status" | "git_diff"
    )
}

fn superseding_read_only_turn(turns: &[TurnRecord], old: &TurnRecord) -> Option<usize> {
    let tool = old.tool_name.as_deref()?;
    if tool == "fs_read" {
        return superseding_fs_read_turn(turns, old);
    }
    if !is_dedupable_read_only_tool(tool) {
        return None;
    }
    turns
        .iter()
        .filter(|t| {
            t.index > old.index
                && t.is_tool_observation
                && !t.is_error
                && t.tool_name.as_deref() == Some(tool)
                && t.target_hint == old.target_hint
        })
        .map(|t| t.index)
        .max()
}

/// Choose a split index keeping at least `keep_recent` trailing turns while never
/// separating an assistant tool-call turn from its following `tool` result turns.
#[must_use]
pub fn safe_compaction_split_index(turns: &[TurnRecord], keep_recent: usize) -> usize {
    let mut split = turns.len().saturating_sub(keep_recent);
    while split > 0 && turns[split].message.role == "tool" {
        split -= 1;
    }
    if split > 0
        && turns[split - 1].message.role == "assistant"
        && turns.get(split).is_some_and(|t| t.message.role == "tool")
    {
        split -= 1;
    }
    split
}

fn build_deterministic_checkpoint_body(folded: &[TurnRecord], focus_note: Option<&str>) -> String {
    let mut out = String::new();
    if let Some(goal_turn) = folded
        .iter()
        .find(|t| t.message.role == "user" && !t.is_state_tail && !t.is_compaction_checkpoint)
    {
        let clip: String = goal_turn.message.content.chars().take(320).collect();
        out.push_str(&format!("## Goal\n{clip}\n\n"));
    }

    if let Some(prior) = folded.iter().rev().find(|t| t.is_compaction_checkpoint) {
        let clip: String = prior.message.content.chars().take(500).collect();
        out.push_str(&format!("## Prior Checkpoint\n{clip}\n\n"));
    }

    if let Some(note) = focus_note
        && !note.trim().is_empty()
    {
        out.push_str(&format!("## Focus\n{}\n\n", note.trim()));
    }

    let mut seen_targets: Vec<String> = Vec::new();
    for t in folded {
        if t.is_tool_observation {
            let tool = t.tool_name.as_deref().unwrap_or("tool");
            let target = t.target_hint.as_deref().unwrap_or("-");
            let entry = format!("{tool}: {target}");
            if !seen_targets.contains(&entry) {
                seen_targets.push(entry);
            }
        }
    }
    if !seen_targets.is_empty() {
        out.push_str("## Files & Tool Activity\n");
        for item in seen_targets.iter().take(20) {
            out.push_str(&format!("- {item}\n"));
        }
        out.push('\n');
    }

    let errors: Vec<&TurnRecord> = folded.iter().filter(|t| t.is_error).collect();
    if !errors.is_empty() {
        out.push_str("## Recent Errors\n");
        for e in errors.iter().rev().take(3).rev() {
            let snippet: String = e
                .message
                .content
                .lines()
                .take(2)
                .collect::<Vec<_>>()
                .join(" ")
                .chars()
                .take(180)
                .collect();
            out.push_str(&format!("- [turn {}] {snippet}\n", e.index));
        }
        out.push('\n');
    }

    if let Some(last_asst) = folded.iter().rev().find(|t| t.message.role == "assistant") {
        let raw = strip_think_blocks(&last_asst.message.content)
            .unwrap_or_else(|| last_asst.message.content.clone());
        let clip: String = raw.chars().take(400).collect();
        if !clip.trim().is_empty() {
            out.push_str(&format!("## Latest Assistant Conclusion\n{clip}\n"));
        }
    }
    if out.trim().is_empty() {
        out.push_str("Prior turns archived.");
    }
    out.trim().to_owned()
}

fn parse_fs_read_hint(hint: &str) -> Option<(&str, usize, usize)> {
    let (path, range) = hint.rsplit_once(':')?;
    let (start_s, end_s) = range.split_once('-')?;
    let start = start_s.parse::<usize>().ok()?;
    let end = end_s.parse::<usize>().ok()?;
    Some((path, start, end))
}

fn superseding_fs_read_turn(turns: &[TurnRecord], old: &TurnRecord) -> Option<usize> {
    let old_hint = old.target_hint.as_deref()?;
    let old_range = parse_fs_read_hint(old_hint);
    turns
        .iter()
        .filter(|t| {
            t.index > old.index
                && t.is_tool_observation
                && !t.is_error
                && t.tool_name.as_deref() == Some("fs_read")
        })
        .filter_map(|t| {
            let new_hint = t.target_hint.as_deref()?;
            if new_hint == old_hint {
                return Some(t.index);
            }
            if let (Some((p_old, s_old, e_old)), Some((p_new, s_new, e_new))) =
                (old_range, parse_fs_read_hint(new_hint))
                && p_old == p_new
                && s_new <= s_old
                && e_old <= e_new
            {
                return Some(t.index);
            }
            None
        })
        .max()
}

/// Remove top-level `<think>...</think>` reasoning blocks (and unclosed `<think>` tails)
/// without modifying any literal `<think>` text inside `<tool_call>...</tool_call>` payloads.
fn strip_think_blocks(input: &str) -> Option<String> {
    const THINK_OPEN: &str = "<think>";
    const THINK_CLOSE: &str = "</think>";
    const TOOL_OPEN: &str = "<tool_call>";
    const TOOL_CLOSE: &str = "</tool_call>";

    let mut out = String::with_capacity(input.len());
    let mut cursor = 0usize;
    let mut removed = false;

    // Handle implicit leading reasoning ending with `</think>` before any `<think>` or `<tool_call>`.
    if let Some(rel_close) = input.find(THINK_CLOSE) {
        let before_close = &input[..rel_close];
        if !before_close.contains(THINK_OPEN) && !before_close.contains(TOOL_OPEN) {
            cursor = rel_close + THINK_CLOSE.len();
            removed = true;
        }
    }

    while cursor < input.len() {
        let rest = &input[cursor..];
        let next_think = rest.find(THINK_OPEN);
        let next_tool = rest.find(TOOL_OPEN);

        match (next_think, next_tool) {
            (Some(a), Some(b)) if b < a => {
                let start = cursor + b;
                let inner_start = start + TOOL_OPEN.len();
                if let Some(rel_end) = input[inner_start..].find(TOOL_CLOSE) {
                    let end = inner_start + rel_end + TOOL_CLOSE.len();
                    out.push_str(&input[cursor..end]);
                    cursor = end;
                } else {
                    out.push_str(rest);
                    break;
                }
            }
            (None, Some(_)) | (None, None) => {
                out.push_str(rest);
                break;
            }
            (Some(a), _) => {
                let start = cursor + a;
                out.push_str(&input[cursor..start]);
                removed = true;
                let inner_start = start + THINK_OPEN.len();
                if let Some(rel_end) = input[inner_start..].find(THINK_CLOSE) {
                    cursor = inner_start + rel_end + THINK_CLOSE.len();
                } else {
                    break;
                }
            }
        }
    }

    if !removed {
        return None;
    }
    let trimmed = out.trim();
    if trimmed.is_empty() {
        Some("[reasoning omitted]".to_owned())
    } else {
        Some(trimmed.to_owned())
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

    #[test]
    fn compaction_accounts_for_refreshed_tail_and_skips_lone_tail_noop() {
        let dir = tempdir().expect("tempdir");
        let prefix = FrozenPrefix::build(&[], &[]);
        // Threshold where initial turns + a lone tail shouldn't thrash, and once oversized
        // with large observations, Pass C must shrink window from 10 down to 2 even with tail cost.
        let mut ctx = ContextManager::new(prefix, 10, 600, dir.path().join("obs"))
            .with_compaction_options(2, true);
        let tail = RuntimeStateTail {
            phase: Phase::Plan,
            repo_root: dir.path().to_path_buf(),
            worktree_path: dir.path().to_path_buf(),
            git_branch: "feat/test".to_owned(),
            dirty_files: Vec::new(),
            pinned_rules: "Pinned rules stay constant.".repeat(10),
            todo_markdown: String::new(),
            allowed_tool_names: vec!["fs_read".to_owned()],
            focus: None,
            steps: Vec::new(),
            active_background_tasks: 0,
            active_subagents: 0,
        };

        ctx.append_user("Goal");
        ctx.ensure_state_tail(&tail);
        ctx.append_assistant("Too brief");
        // Push estimated tokens over threshold using a small message below 160 chars + short tail.
        ctx.last_reported_prompt_tokens = 700;
        // A lone state tail with no maskable observations or think blocks must NOT trigger no-op compaction.
        assert!(ctx.maybe_compact(&tail).is_none());

        // Now add oversized tool observations so total fits within 10 turns (< observation_window_m=10)
        // and crosses threshold; Pass C must shrink trailing window toward min_win=2 accounting for tail.
        ctx.append_tool_observation(
            "t1",
            "fs_read",
            Some("a.rs".to_owned()),
            "A".repeat(1200),
            false,
        );
        ctx.append_assistant("Next");
        ctx.append_tool_observation(
            "t2",
            "fs_read",
            Some("b.rs".to_owned()),
            "B".repeat(1200),
            false,
        );
        ctx.append_assistant("More");
        ctx.append_tool_observation(
            "t3",
            "fs_read",
            Some("c.rs".to_owned()),
            "C".repeat(400),
            false,
        );

        let report = ctx
            .maybe_compact(&tail)
            .expect("should compact by shrinking window");
        assert!(report.preserved_trailing_window < 10);
        assert!(report.masked_turns >= 1);
        assert!(report.estimated_tokens_after < report.estimated_tokens_before);
    }

    #[test]
    fn dedups_subsumed_fs_read_ranges_within_same_file() {
        let dir = tempdir().expect("tempdir");
        let prefix = FrozenPrefix::build(&[], &[]);
        let mut ctx = ContextManager::new(prefix, 10, 100, dir.path().join("obs"));
        let tail = RuntimeStateTail {
            phase: Phase::Exec,
            repo_root: dir.path().to_path_buf(),
            worktree_path: dir.path().to_path_buf(),
            git_branch: "feat/test".to_owned(),
            dirty_files: Vec::new(),
            pinned_rules: String::new(),
            todo_markdown: String::new(),
            allowed_tool_names: vec!["fs_read".to_owned()],
            focus: None,
            steps: Vec::new(),
            active_background_tasks: 0,
            active_subagents: 0,
        };

        ctx.append_user("Inspect quantize.rs");
        ctx.append_tool_observation(
            "c1",
            "fs_read",
            Some("crates/dubu-cli/src/quantize.rs:1-60".to_owned()),
            "L".repeat(400),
            false,
        );
        ctx.append_tool_observation(
            "c2",
            "fs_read",
            Some("crates/dubu-cli/src/quantize.rs:1-90".to_owned()),
            "W".repeat(500),
            false,
        );

        let report = ctx.maybe_compact(&tail).expect("subsumed range dedup");
        assert_eq!(report.deduped_observations, 1);
        let msgs = ctx.build_messages();
        assert!(msgs[2].content.contains("[superseded obs"));
        assert!(msgs[3].content.contains("WWWW"));
    }

    #[test]
    fn calibrated_tokens_safe_split_and_deterministic_fold_preserve_invariants() {
        let dir = tempdir().expect("tempdir");
        let prefix = FrozenPrefix::build(&[], &[]);
        let initial_sha = prefix.sha256.clone();
        let mut ctx = ContextManager::new(prefix, 4, 200, dir.path().join("obs"));
        let tail = RuntimeStateTail {
            phase: Phase::Exec,
            repo_root: dir.path().to_path_buf(),
            worktree_path: dir.path().to_path_buf(),
            git_branch: "feat/compact".to_owned(),
            dirty_files: Vec::new(),
            pinned_rules: "Pure Rust only.".to_owned(),
            todo_markdown: String::new(),
            allowed_tool_names: vec!["fs_read".to_owned(), "code_outline".to_owned()],
            focus: None,
            steps: Vec::new(),
            active_background_tasks: 0,
            active_subagents: 0,
        };

        ctx.append_user("Refactor parser");
        ctx.append_tool_observation(
            "c1",
            "code_outline",
            Some("src/parser.rs".to_owned()),
            "fn parse_a()\n".repeat(30),
            false,
        );
        ctx.append_tool_observation(
            "c2",
            "code_outline",
            Some("src/parser.rs".to_owned()),
            "fn parse_a()\nfn parse_b()\n".repeat(20),
            false,
        );
        ctx.append_assistant("Calling fs_read");
        ctx.append_tool_observation(
            "c3",
            "fs_read",
            Some("src/lib.rs:1-10".to_owned()),
            "fn main() {}".to_owned(),
            false,
        );

        // Calibrate from reported prompt tokens.
        ctx.record_reported_prompt_tokens(200);
        assert!(ctx.char_estimated_tokens() > 0);

        // safe_compaction_split_index must NOT split between assistant and its tool observation.
        let split = safe_compaction_split_index(ctx.turns(), 1);
        assert_eq!(ctx.turns()[split].message.role, "assistant");

        let report = ctx
            .compact_deterministic_fold(&tail, 1, true, Some("focus on parser"))
            .expect("should fold older turns");
        assert_eq!(report.strategy, "deterministic_fold");
        assert!(report.folded_turns >= 2);
        assert!(report.manual);
        assert_eq!(report.focus_note.as_deref(), Some("focus on parser"));
        assert_eq!(ctx.prefix.sha256, initial_sha);

        let msgs = ctx.build_messages();
        assert_eq!(msgs[0].role, "system");
        assert!(msgs[1].content.contains("<compaction_checkpoint"));
        assert!(msgs[1].content.contains("focus on parser"));
        assert_eq!(msgs[2].role, "assistant");
        assert_eq!(msgs[3].role, "tool");
        assert!(msgs.last().unwrap().content.contains("<runtime_state>"));
        assert!(
            dir.path()
                .join("obs")
                .join("epoch-0001-archive.txt")
                .exists()
        );
    }

    #[test]
    fn compact_now_never_splits_parallel_tool_batch_mid_turn() {
        let dir = tempdir().expect("tempdir");
        let prefix = FrozenPrefix::build(&[], &[]);
        let mut ctx = ContextManager::new(prefix, 2, 100, dir.path().join("obs"));
        let tail = RuntimeStateTail {
            phase: Phase::Exec,
            repo_root: dir.path().to_path_buf(),
            worktree_path: dir.path().to_path_buf(),
            git_branch: "feat/test".to_owned(),
            dirty_files: Vec::new(),
            pinned_rules: String::new(),
            todo_markdown: String::new(),
            allowed_tool_names: vec!["fs_read".to_owned()],
            focus: None,
            steps: Vec::new(),
            active_background_tasks: 0,
            active_subagents: 0,
        };

        ctx.append_user("Read files");
        ctx.append_assistant("Old read");
        ctx.append_tool_observation(
            "old1",
            "fs_read",
            Some("old.rs".into()),
            "x".repeat(300),
            false,
        );
        ctx.append_assistant("Reading batch");
        ctx.append_tool_observation(
            "c1",
            "fs_read",
            Some("retry.rs".into()),
            "retry_body_".repeat(30),
            false,
        );
        ctx.append_tool_observation(
            "c2",
            "fs_read",
            Some("notes.md".into()),
            "notes_body_".repeat(30),
            false,
        );
        ctx.append_tool_observation(
            "c3",
            "fs_read",
            Some("main.rs".into()),
            "main_body_".repeat(30),
            false,
        );

        let report = ctx.compact_now(&tail);
        assert_eq!(report.masked_turns, 1);
        let msgs = ctx.build_messages();
        // Old read (msg 3: system=0, user=1, old_asst=2, old_tool=3) must be masked,
        // while ALL three parallel tool results from the latest batch must remain unmasked.
        assert!(msgs[3].content.starts_with("[masked obs turn=2"));
        assert!(msgs[5].content.contains("retry_body_"));
        assert!(msgs[6].content.contains("notes_body_"));
        assert!(msgs[7].content.contains("main_body_"));
    }
}
