use std::collections::{BTreeSet, VecDeque};

use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseEvent, MouseEventKind};
use dubu_kimchi_core::config::{PermissionMode, ThinkingEffort};
use dubu_kimchi_core::orchestrator::trace::TraceStats;
use dubu_kimchi_core::runtime::artifacts::SessionSummary;
use dubu_kimchi_core::runtime::checkpoints::{CheckpointEntry, RewindMode};
use dubu_kimchi_core::runtime::interaction::{
    InteractionKind, InteractionResponse, PendingInteractionInfo,
};
use dubu_kimchi_core::runtime::subagents::{SubagentInfo, SwarmBoardEntry};
use dubu_kimchi_core::runtime::tasks::BackgroundTaskInfo;
use dubu_kimchi_core::sandbox::policy::ApprovalScope;
use dubu_kimchi_core::tools::commands::{CommandSpec, builtin_command_specs};
use dubu_kimchi_core::types::{Phase, PlanStep, QuestionAnswer};
use dubu_kimchi_web::protocol::{ArtifactEntry, RemoteEvent, ServerStatus, SessionDetail};

const MAX_PROMPT_HISTORY: usize = 100;
const MAX_COMPLETION_ITEMS: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaneFocus {
    Sidebar,
    Chat,
    Composer,
    Aux,
}

impl PaneFocus {
    #[must_use]
    pub fn next_visible(self, show_sidebar: bool, show_aux: bool) -> Self {
        let mut order = Vec::with_capacity(4);
        order.push(Self::Composer);
        if show_sidebar {
            order.push(Self::Sidebar);
        }
        order.push(Self::Chat);
        if show_aux {
            order.push(Self::Aux);
        }
        if let Some(pos) = order.iter().position(|&p| p == self) {
            order[(pos + 1) % order.len()]
        } else {
            Self::Composer
        }
    }

    #[must_use]
    pub fn prev_visible(self, show_sidebar: bool, show_aux: bool) -> Self {
        let mut order = Vec::with_capacity(4);
        order.push(Self::Composer);
        if show_sidebar {
            order.push(Self::Sidebar);
        }
        order.push(Self::Chat);
        if show_aux {
            order.push(Self::Aux);
        }
        if let Some(pos) = order.iter().position(|&p| p == self) {
            order[(pos + order.len() - 1) % order.len()]
        } else {
            Self::Composer
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuxTab {
    Plan,
    Activity,
    Stats,
    Diff,
}

impl AuxTab {
    pub const ALL: [Self; 4] = [Self::Plan, Self::Activity, Self::Stats, Self::Diff];

    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Plan => "1:Plan",
            Self::Activity => "2:Activity",
            Self::Stats => "3:Stats",
            Self::Diff => "4:Diff",
        }
    }

    #[must_use]
    pub fn index(self) -> usize {
        match self {
            Self::Plan => 0,
            Self::Activity => 1,
            Self::Stats => 2,
            Self::Diff => 3,
        }
    }

    #[must_use]
    pub fn next(self) -> Self {
        Self::ALL[(self.index() + 1) % Self::ALL.len()]
    }

    #[must_use]
    pub fn prev(self) -> Self {
        Self::ALL[(self.index() + Self::ALL.len() - 1) % Self::ALL.len()]
    }
}

#[derive(Debug, Clone)]
pub enum ChatItemKind {
    User,
    Thinking,
    Assistant,
    ToolCall,
    ToolResult { is_error: bool },
    Diff,
    PhaseDivider,
    System,
}

#[derive(Debug, Clone)]
pub struct ChatItem {
    pub kind: ChatItemKind,
    pub header: String,
    pub body: String,
    pub collapsed: bool,
}

impl ChatItem {
    #[must_use]
    pub fn new(kind: ChatItemKind, header: String, body: String) -> Self {
        let collapsed = matches!(
            kind,
            ChatItemKind::ToolCall | ChatItemKind::ToolResult { .. } | ChatItemKind::Diff
        );
        Self {
            kind,
            header,
            body,
            collapsed,
        }
    }

    #[must_use]
    pub fn is_collapsible(&self) -> bool {
        matches!(
            self.kind,
            ChatItemKind::ToolCall | ChatItemKind::ToolResult { .. } | ChatItemKind::Diff
        )
    }
}

#[derive(Debug, Clone)]
pub struct FileDiffEntry {
    pub path: String,
    pub strategy: String,
    pub diff: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompletionKind {
    Command,
    File,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompletionCandidate {
    pub insert_text: String,
    pub display: String,
    pub description: String,
    pub kind: CompletionKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompletionToken {
    pub kind: CompletionKind,
    pub start_char: usize,
    pub end_char: usize,
    pub query: String,
}

#[derive(Debug, Clone)]
pub struct PaletteEntry {
    pub id: String,
    pub label: String,
    pub description: String,
    pub insert_only: bool,
}

#[derive(Debug, Clone)]
pub enum ActiveModal {
    None,
    Approval {
        info: PendingInteractionInfo,
        pattern_input: String,
        editing_pattern: bool,
    },
    Question {
        info: PendingInteractionInfo,
        question_idx: usize,
        option_idx: usize,
        selected_multi: BTreeSet<usize>,
        custom_mode: bool,
        custom_input: String,
        collected: Vec<QuestionAnswer>,
    },
    ArtifactReview {
        info: PendingInteractionInfo,
        feedback_input: String,
        preview_scroll: u16,
    },
    CommandPalette {
        query: String,
        selected_idx: usize,
    },
    Help,
}

impl ActiveModal {
    #[must_use]
    pub fn prompt_id(&self) -> Option<&str> {
        match self {
            Self::Approval { info, .. }
            | Self::Question { info, .. }
            | Self::ArtifactReview { info, .. } => Some(info.prompt_id.as_str()),
            Self::None | Self::CommandPalette { .. } | Self::Help => None,
        }
    }
}

#[derive(Debug, Clone)]
pub enum TuiAction {
    Quit,
    NewSession,
    SelectSession(String),
    SendPrompt {
        session_id: Option<String>,
        prompt: String,
        plan_only: bool,
        start_phase: Option<Phase>,
    },
    CancelSession {
        session_id: String,
    },
    CompactSession {
        session_id: String,
        instructions: Option<String>,
        deterministic: bool,
    },
    UndoSession {
        session_id: String,
        mode: RewindMode,
        checkpoint_id: Option<usize>,
    },
    RedoSession {
        session_id: String,
    },
    ForkSession {
        session_id: String,
        at_turn: Option<usize>,
    },
    LoadDiff {
        session_id: String,
        path: Option<String>,
        staged: bool,
    },
    ExportSession {
        session_id: String,
        format: String,
        out_path: Option<String>,
    },
    RefreshSessions {
        query: Option<String>,
    },
    RefreshCommands {
        print_to_chat: bool,
    },
    ResolveInteraction {
        prompt_id: String,
        response: InteractionResponse,
    },
    KillTask {
        session_id: String,
        task_id: String,
    },
    CycleThinking,
    CyclePermissionMode,
    SetThinking(ThinkingEffort),
    SetPermissionMode(PermissionMode),
    LoadArtifact {
        session_id: String,
        name: String,
    },
}

fn char_to_byte_idx(s: &str, char_idx: usize) -> usize {
    s.char_indices()
        .nth(char_idx)
        .map_or(s.len(), |(byte_idx, _)| byte_idx)
}

#[must_use]
pub fn fuzzy_score(pattern: &str, candidate: &str) -> Option<u32> {
    let pat = pattern.trim().to_ascii_lowercase();
    if pat.is_empty() {
        return Some(100);
    }
    let cand = candidate.to_ascii_lowercase();
    if cand == pat {
        return Some(0);
    }
    if cand.starts_with(&pat) {
        return Some(1);
    }
    if let Some(pos) = cand.find(&pat) {
        return Some(10 + pos as u32);
    }
    let mut ci = cand.chars().enumerate();
    let mut last_idx = 0usize;
    let mut gaps = 0u32;
    for pc in pat.chars() {
        let mut found = None;
        for (idx, cc) in ci.by_ref() {
            if cc == pc {
                found = Some(idx);
                break;
            }
        }
        let idx = found?;
        if idx > last_idx {
            gaps = gaps.saturating_add((idx - last_idx) as u32);
        }
        last_idx = idx + 1;
    }
    Some(100 + gaps)
}

fn parse_rewind_mode(raw: &str) -> Option<RewindMode> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "files" | "files_only" => Some(RewindMode::FilesOnly),
        "chat" | "chat_only" => Some(RewindMode::ChatOnly),
        "both" => Some(RewindMode::Both),
        _ => None,
    }
}

enum ParsedUndo {
    List,
    Rewind {
        mode: RewindMode,
        checkpoint_id: Option<usize>,
    },
}

fn parse_undo_command(arg: &str) -> Result<ParsedUndo, &'static str> {
    let tokens: Vec<&str> = arg.split_whitespace().collect();
    match tokens.as_slice() {
        [] => Ok(ParsedUndo::Rewind {
            mode: RewindMode::Both,
            checkpoint_id: None,
        }),
        ["list"] => Ok(ParsedUndo::List),
        [one] => {
            if let Some(mode) = parse_rewind_mode(one) {
                Ok(ParsedUndo::Rewind {
                    mode,
                    checkpoint_id: None,
                })
            } else if let Ok(id) = one.parse::<usize>() {
                Ok(ParsedUndo::Rewind {
                    mode: RewindMode::Both,
                    checkpoint_id: Some(id),
                })
            } else {
                Err("usage: /undo [list | files|chat|both] [checkpoint_id]")
            }
        }
        [mode_str, id_str] => {
            let mode = parse_rewind_mode(mode_str)
                .ok_or("usage: /undo [list | files|chat|both] [checkpoint_id]")?;
            let id = id_str
                .parse::<usize>()
                .map_err(|_| "usage: /undo [list | files|chat|both] [checkpoint_id]")?;
            Ok(ParsedUndo::Rewind {
                mode,
                checkpoint_id: Some(id),
            })
        }
        _ => Err("usage: /undo [list | files|chat|both] [checkpoint_id]"),
    }
}

fn command_needs_args(spec: &CommandSpec) -> bool {
    matches!(
        spec.name.as_str(),
        "research" | "swarm" | "resume" | "thinking" | "mode"
    ) || spec.usage.contains('<')
}

pub struct TuiApp {
    pub mode_label: String,
    pub connected: bool,
    pub focus_pane: PaneFocus,
    pub aux_tab: AuxTab,
    pub show_sidebar: Option<bool>,
    pub show_aux: Option<bool>,
    pub last_width: u16,
    pub last_height: u16,
    pub show_thinking: bool,
    pub plan_only: bool,
    pub is_running: bool,
    pub status: Option<ServerStatus>,
    pub sessions: Vec<SessionSummary>,
    pub selected_session_idx: usize,
    pub active_session_id: Option<String>,
    pub active_sessions: Vec<String>,
    pub dirty_files: Vec<String>,
    pub phase: Phase,
    pub live_focus: Option<String>,
    pub active_model: String,
    pub thinking_effort: ThinkingEffort,
    pub permission_mode: PermissionMode,
    pub chat: Vec<ChatItem>,
    pub chat_scroll: u16,
    pub auto_scroll: bool,
    pub selected_chat_idx: Option<usize>,
    pub composer: String,
    pub composer_cursor: usize,
    pub prompt_history: Vec<String>,
    pub history_idx: Option<usize>,
    pub history_draft: String,
    pub commands: Vec<CommandSpec>,
    pub workspace_files_cache: Vec<String>,
    pub completion_idx: usize,
    pub completion_dismissed: bool,
    last_requested_file_query: Option<String>,
    pending_file_query: Option<String>,
    pub steps: Vec<PlanStep>,
    pub tasks: Vec<BackgroundTaskInfo>,
    pub selected_task_idx: usize,
    pub subagents: Vec<SubagentInfo>,
    pub board: Vec<SwarmBoardEntry>,
    pub artifacts: Vec<ArtifactEntry>,
    pub selected_artifact_idx: usize,
    pub artifact_preview: String,
    pub artifact_preview_scroll: u16,
    pub checkpoints: Vec<CheckpointEntry>,
    pub diffs: Vec<FileDiffEntry>,
    pub diff_text: String,
    pub diff_files: Vec<String>,
    pub diff_staged: bool,
    pub diff_scroll: u16,
    pub selected_diff_file_idx: usize,
    pub stats: TraceStats,
    pub estimated_context_tokens: usize,
    pub target_context_tokens: usize,
    pub pending_interactions: VecDeque<PendingInteractionInfo>,
    pub active_modal: ActiveModal,
}

impl TuiApp {
    #[must_use]
    pub fn new(mode_label: impl Into<String>) -> Self {
        Self {
            mode_label: mode_label.into(),
            connected: true,
            focus_pane: PaneFocus::Composer,
            aux_tab: AuxTab::Plan,
            show_sidebar: None,
            show_aux: None,
            last_width: 120,
            last_height: 40,
            show_thinking: true,
            plan_only: false,
            is_running: false,
            status: None,
            sessions: Vec::new(),
            selected_session_idx: 0,
            active_session_id: None,
            active_sessions: Vec::new(),
            dirty_files: Vec::new(),
            phase: Phase::Plan,
            live_focus: None,
            active_model: "-".to_owned(),
            thinking_effort: ThinkingEffort::High,
            permission_mode: PermissionMode::Workspace,
            chat: Vec::new(),
            chat_scroll: 0,
            auto_scroll: true,
            selected_chat_idx: None,
            composer: String::new(),
            composer_cursor: 0,
            prompt_history: Vec::new(),
            history_idx: None,
            history_draft: String::new(),
            commands: builtin_command_specs(),
            workspace_files_cache: Vec::new(),
            completion_idx: 0,
            completion_dismissed: false,
            last_requested_file_query: None,
            pending_file_query: None,
            steps: Vec::new(),
            tasks: Vec::new(),
            selected_task_idx: 0,
            subagents: Vec::new(),
            board: Vec::new(),
            artifacts: Vec::new(),
            selected_artifact_idx: 0,
            artifact_preview: String::new(),
            artifact_preview_scroll: 0,
            checkpoints: Vec::new(),
            diffs: Vec::new(),
            diff_text: String::new(),
            diff_files: Vec::new(),
            diff_staged: false,
            diff_scroll: 0,
            selected_diff_file_idx: 0,
            stats: TraceStats::default(),
            estimated_context_tokens: 0,
            target_context_tokens: 0,
            pending_interactions: VecDeque::new(),
            active_modal: ActiveModal::None,
        }
    }

    #[must_use]
    pub fn effective_show_sidebar(&self, width: u16) -> bool {
        self.show_sidebar.unwrap_or(width >= 110)
    }

    #[must_use]
    pub fn effective_show_aux(&self, width: u16) -> bool {
        let has_content = !self.steps.is_empty()
            || !self.tasks.is_empty()
            || !self.subagents.is_empty()
            || !self.artifacts.is_empty()
            || !self.board.is_empty()
            || !self.diffs.is_empty()
            || !self.diff_text.is_empty();
        self.show_aux.unwrap_or(width >= 120 && has_content)
    }

    #[must_use]
    pub fn composer_cursor_byte(&self) -> usize {
        char_to_byte_idx(&self.composer, self.composer_cursor)
    }

    #[must_use]
    pub fn composer_box_height(&self, panel_width: u16) -> u16 {
        let inner_w = panel_width.saturating_sub(2).max(1) as usize;
        let mut visual_lines = 0usize;
        for line in self.composer.split('\n') {
            let len = line.chars().count();
            visual_lines += len.max(1).div_ceil(inner_w);
        }
        // Account for cursor sitting past the last character on an exact wrap boundary.
        let content_lines = visual_lines.clamp(1, 6) as u16;
        content_lines + 2
    }

    #[must_use]
    pub fn context_fill_percent(&self) -> Option<f64> {
        if self.target_context_tokens == 0 {
            return None;
        }
        Some((self.estimated_context_tokens as f64 / self.target_context_tokens as f64) * 100.0)
    }

    pub fn take_file_query(&mut self) -> Option<String> {
        self.pending_file_query.take()
    }

    pub fn set_commands(&mut self, commands: Vec<CommandSpec>) {
        if !commands.is_empty() {
            self.commands = commands;
        }
    }

    pub fn reset_session_state(&mut self) {
        self.chat.clear();
        self.chat_scroll = 0;
        self.auto_scroll = true;
        self.selected_chat_idx = None;
        self.steps.clear();
        self.tasks.clear();
        self.selected_task_idx = 0;
        self.subagents.clear();
        self.board.clear();
        self.artifacts.clear();
        self.selected_artifact_idx = 0;
        self.artifact_preview.clear();
        self.artifact_preview_scroll = 0;
        self.checkpoints.clear();
        self.diffs.clear();
        self.diff_text.clear();
        self.diff_files.clear();
        self.diff_staged = false;
        self.diff_scroll = 0;
        self.selected_diff_file_idx = 0;
        self.stats = TraceStats::default();
        self.estimated_context_tokens = 0;
        self.phase = Phase::Plan;
        self.live_focus = None;
        self.is_running = false;
        if let Some(ref st) = self.status {
            self.target_context_tokens = st.target_context_tokens;
        }
    }

    pub fn push_system(&mut self, header: impl Into<String>, body: impl Into<String>) {
        self.chat.push(ChatItem::new(
            ChatItemKind::System,
            header.into(),
            body.into(),
        ));
        self.auto_scroll = true;
    }

    #[must_use]
    pub fn max_chat_scroll(&self) -> u16 {
        let (inner_w, inner_h) = crate::tui::ui::chat_inner_size(self);
        let lines = crate::tui::ui::build_chat_lines(self);
        let total = crate::tui::ui::estimate_wrapped_lines(&lines, inner_w);
        total
            .saturating_sub(inner_h as usize)
            .min(u16::MAX as usize) as u16
    }

    pub fn scroll_chat_up(&mut self, amount: u16) {
        let max = self.max_chat_scroll();
        if self.auto_scroll {
            self.chat_scroll = max;
            self.auto_scroll = false;
        }
        self.chat_scroll = self.chat_scroll.saturating_sub(amount);
    }

    pub fn scroll_chat_down(&mut self, amount: u16) {
        let max = self.max_chat_scroll();
        if self.auto_scroll {
            self.chat_scroll = max;
            return;
        }
        let next = self.chat_scroll.saturating_add(amount);
        if next >= max {
            self.chat_scroll = max;
            self.auto_scroll = true;
        } else {
            self.chat_scroll = next;
        }
    }

    pub fn handle_mouse(&mut self, mouse: MouseEvent) {
        match mouse.kind {
            MouseEventKind::ScrollUp => self.scroll_chat_up(3),
            MouseEventKind::ScrollDown => self.scroll_chat_down(3),
            _ => {}
        }
    }

    pub fn handle_paste(&mut self, text: &str) {
        let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
        match &mut self.active_modal {
            ActiveModal::Approval {
                pattern_input,
                editing_pattern: true,
                ..
            } => {
                pattern_input.push_str(&normalized.replace('\n', " "));
            }
            ActiveModal::Question {
                custom_mode: true,
                custom_input,
                ..
            } => {
                custom_input.push_str(&normalized.replace('\n', " "));
            }
            ActiveModal::ArtifactReview { feedback_input, .. } => {
                feedback_input.push_str(&normalized.replace('\n', " "));
            }
            ActiveModal::CommandPalette {
                query,
                selected_idx,
            } => {
                query.push_str(&normalized.replace('\n', " "));
                *selected_idx = 0;
            }
            ActiveModal::None if self.focus_pane == PaneFocus::Composer => {
                let byte_idx = self.composer_cursor_byte();
                self.composer.insert_str(byte_idx, &normalized);
                self.composer_cursor += normalized.chars().count();
                self.on_composer_edited();
            }
            _ => {}
        }
    }

    pub fn apply_status(&mut self, status: ServerStatus) {
        self.active_model = status.planner_model.clone();
        self.thinking_effort = status.thinking_effort;
        self.permission_mode = status.permission_mode;
        self.dirty_files = status.dirty_files.clone();
        self.active_sessions = status.active_sessions.clone();
        if status.target_context_tokens > 0 && self.target_context_tokens == 0 {
            self.target_context_tokens = status.target_context_tokens;
        }
        if let Some(ref active) = self.active_session_id {
            self.is_running = self.active_sessions.iter().any(|s| s == active);
        }
        self.status = Some(status);
    }

    pub fn apply_session_detail(&mut self, detail: SessionDetail) {
        self.reset_session_state();
        self.active_session_id = Some(detail.snapshot.session_id.clone());
        if let Some(pos) = self
            .sessions
            .iter()
            .position(|s| s.session_id == detail.snapshot.session_id)
        {
            self.selected_session_idx = pos;
        }
        self.phase = detail.snapshot.phase;
        self.live_focus = detail.snapshot.focus.clone();
        self.steps = detail.snapshot.steps;
        self.tasks = detail.tasks;
        self.subagents = detail.subagents;
        self.board = detail.board;
        self.artifacts = detail.artifacts;
        self.checkpoints = detail.checkpoints;
        self.stats = detail.stats.unwrap_or(detail.snapshot.stats);
        self.estimated_context_tokens = detail.estimated_context_tokens;
        if detail.target_context_tokens > 0 {
            self.target_context_tokens = detail.target_context_tokens;
        }
        self.is_running = detail.is_running;

        if let Some(research) = &detail.snapshot.research {
            self.show_research(research);
        }
        for t in detail.snapshot.turns {
            if t.message.role == "system" || t.message.content.starts_with("<runtime_state>") {
                continue;
            }
            match t.message.role.as_str() {
                "user" => self.chat.push(ChatItem::new(
                    ChatItemKind::User,
                    "User".to_owned(),
                    t.message.content,
                )),
                "tool" => self.chat.push(ChatItem::new(
                    ChatItemKind::ToolResult {
                        is_error: t.is_error,
                    },
                    format!(
                        "{} {}",
                        t.tool_name.as_deref().unwrap_or("tool"),
                        if t.is_error { "ERR" } else { "OK" }
                    ),
                    t.message.content,
                )),
                _ => self.chat.push(ChatItem::new(
                    ChatItemKind::Assistant,
                    "Assistant".to_owned(),
                    t.message.content,
                )),
            }
        }
        self.auto_scroll = true;
    }

    pub fn apply_diff_response(&mut self, diff: String, files: Vec<String>, staged: bool) {
        self.diff_text = diff;
        self.diff_files = files;
        self.diff_staged = staged;
        self.diff_scroll = 0;
        if self.selected_diff_file_idx >= self.diff_files.len() {
            self.selected_diff_file_idx = 0;
        }
    }

    fn show_research(&mut self, r: &dubu_kimchi_core::research::ResearchState) {
        self.live_focus = Some(format!("{} · {} pages", r.activity, r.sources.len()));
        self.phase = match r.status.as_str() {
            "complete" => Phase::Done,
            "failed" | "stopped" => Phase::Failed,
            "review" | "planning" => Phase::Plan,
            _ => Phase::Exec,
        };
        if matches!(r.status.as_str(), "complete" | "failed" | "stopped") {
            self.is_running = false;
        }
        let body = r.report.clone().unwrap_or_else(|| {
            format!(
                "{}\n{}\n{}",
                r.activity,
                r.plan.join("\n"),
                r.sources
                    .iter()
                    .map(|s| s.url.as_str())
                    .collect::<Vec<_>>()
                    .join("\n")
            )
        });
        let card = ChatItem::new(ChatItemKind::Assistant, "Deep Research".into(), body);
        if let Some(last) = self.chat.last_mut().filter(|c| c.header == "Deep Research") {
            *last = card;
        } else {
            self.chat.push(card);
        }
        self.auto_scroll = true;
    }

    pub fn enqueue_interaction(&mut self, info: PendingInteractionInfo) {
        let dup_active = self.active_modal.prompt_id() == Some(info.prompt_id.as_str());
        let dup_queued = self
            .pending_interactions
            .iter()
            .any(|p| p.prompt_id == info.prompt_id);
        if !dup_active && !dup_queued {
            self.pending_interactions.push_back(info);
            self.advance_modal();
        }
    }

    pub fn apply_remote_event(&mut self, ev: RemoteEvent) {
        match ev {
            RemoteEvent::SessionStarted { session_id, goal } => {
                if !self.active_sessions.iter().any(|s| s == &session_id) {
                    self.active_sessions.push(session_id.clone());
                }
                if self.active_session_id.is_none() {
                    self.active_session_id = Some(session_id);
                    self.live_focus = Some(goal);
                    self.is_running = true;
                } else if self.active_session_id.as_deref() == Some(session_id.as_str()) {
                    self.live_focus = Some(goal);
                    self.is_running = true;
                }
            }
            RemoteEvent::InteractionRequired(info) => {
                self.enqueue_interaction(info);
            }
            RemoteEvent::InteractionResolved { prompt_id } => {
                if self.active_modal.prompt_id() == Some(prompt_id.as_str()) {
                    self.active_modal = ActiveModal::None;
                }
                self.pending_interactions
                    .retain(|p| p.prompt_id != prompt_id);
                self.advance_modal();
            }
            RemoteEvent::SettingsUpdated {
                thinking_effort,
                permission_mode,
            } => {
                self.thinking_effort = thinking_effort;
                self.permission_mode = permission_mode;
            }
            RemoteEvent::AuxUpdated {
                session_id,
                tasks,
                subagents,
                board,
                artifacts,
                stats,
                dirty_files,
                active_sessions,
            } => {
                self.active_sessions = active_sessions;
                if let Some(df) = dirty_files {
                    self.dirty_files = df;
                }
                if let Some(ref active) = self.active_session_id {
                    self.is_running = self.active_sessions.iter().any(|s| s == active);
                }
                if self.active_session_id.as_deref() != Some(session_id.as_str()) {
                    return;
                }
                self.tasks = tasks;
                if self.selected_task_idx >= self.tasks.len() {
                    self.selected_task_idx = self.tasks.len().saturating_sub(1);
                }
                self.subagents = subagents;
                self.board = board;
                self.artifacts = artifacts;
                if self.selected_artifact_idx >= self.artifacts.len() {
                    self.selected_artifact_idx = self.artifacts.len().saturating_sub(1);
                }
                if let Some(st) = stats {
                    self.stats = st;
                }
            }
            RemoteEvent::Ui {
                session_id,
                payload,
            } => {
                // Strictly scope UI events to the currently active session.
                if self.active_session_id.as_deref() != Some(session_id.as_str()) {
                    return;
                }
                let kind = payload["kind"].as_str().unwrap_or_default();
                match kind {
                    "research" => {
                        if let Ok(r) = serde_json::from_value(payload["data"].clone()) {
                            self.show_research(&r);
                        }
                    }
                    "preflight" => {
                        let data = &payload["data"];
                        let model = data["model"].as_str().unwrap_or("-");
                        let backend = data["backend"].as_str().unwrap_or("-");
                        let target_ctx = data["target_context_tokens"].as_u64().unwrap_or(0);
                        if target_ctx > 0 {
                            self.target_context_tokens = target_ctx as usize;
                        }
                        let mut body =
                            format!("backend={backend} model={model} target_ctx={target_ctx}");
                        if let Some(warnings) = data["warnings"].as_array() {
                            for w in warnings.iter().filter_map(|v| v.as_str()) {
                                body.push_str(&format!("\nwarn: {w}"));
                            }
                        }
                        self.chat.push(ChatItem::new(
                            ChatItemKind::System,
                            "Preflight".to_owned(),
                            body,
                        ));
                    }
                    "warning" => {
                        let msg = payload["message"].as_str().unwrap_or_default();
                        if msg.starts_with("Session failed:") {
                            self.is_running = false;
                            self.phase = Phase::Failed;
                        }
                        self.chat.push(ChatItem::new(
                            ChatItemKind::System,
                            "Warning".to_owned(),
                            msg.to_owned(),
                        ));
                        self.auto_scroll = true;
                    }
                    "artifact_written" => {
                        let name = payload["metadata"]["name"]
                            .as_str()
                            .or_else(|| payload["path"].as_str())
                            .unwrap_or("artifact");
                        let summary = payload["metadata"]["summary"].as_str().unwrap_or_default();
                        self.chat.push(ChatItem::new(
                            ChatItemKind::System,
                            format!("Artifact Written: {name}"),
                            summary.to_owned(),
                        ));
                    }
                    "subagent_event" => {
                        let cid = payload["conversation_id"].as_str().unwrap_or("-");
                        let role = payload["role"].as_str().unwrap_or("-");
                        let state = payload["state"].as_str().unwrap_or("-");
                        self.chat.push(ChatItem::new(
                            ChatItemKind::System,
                            format!("Subagent {cid}"),
                            format!("{role} [{state}]"),
                        ));
                    }
                    "file_diff" => {
                        let path = payload["path"].as_str().unwrap_or("unknown").to_owned();
                        let strategy = payload["strategy"].as_str().unwrap_or("edit").to_owned();
                        let diff = payload["diff"].as_str().unwrap_or_default().to_owned();
                        if let Some(existing) = self.diffs.iter_mut().find(|d| d.path == path) {
                            existing.strategy.clone_from(&strategy);
                            existing.diff.clone_from(&diff);
                        } else {
                            self.diffs.push(FileDiffEntry {
                                path: path.clone(),
                                strategy: strategy.clone(),
                                diff: diff.clone(),
                            });
                        }
                        self.chat.push(ChatItem::new(
                            ChatItemKind::Diff,
                            format!("diff {path} ({strategy})"),
                            diff,
                        ));
                    }
                    "thinking_delta" => {
                        let txt = payload["text"].as_str().unwrap_or_default();
                        if let Some(last) = self.chat.last_mut()
                            && matches!(last.kind, ChatItemKind::Thinking)
                        {
                            last.body.push_str(txt);
                        } else {
                            self.chat.push(ChatItem::new(
                                ChatItemKind::Thinking,
                                "Thinking".to_owned(),
                                txt.to_owned(),
                            ));
                        }
                    }
                    "content_delta" => {
                        let txt = payload["text"].as_str().unwrap_or_default();
                        if let Some(last) = self.chat.last_mut()
                            && matches!(last.kind, ChatItemKind::Assistant)
                        {
                            last.body.push_str(txt);
                        } else {
                            self.chat.push(ChatItem::new(
                                ChatItemKind::Assistant,
                                "Assistant".to_owned(),
                                txt.to_owned(),
                            ));
                        }
                    }
                    "phase_transition" => {
                        let to = payload["to"].as_str().unwrap_or("EXEC");
                        self.phase = match to {
                            "PLAN" => Phase::Plan,
                            "EXEC" => Phase::Exec,
                            "RECOVER" => Phase::Recover,
                            "DONE" => Phase::Done,
                            "FAILED" => Phase::Failed,
                            _ => self.phase,
                        };
                        if let Some(m) = payload["model"].as_str() {
                            self.active_model = m.to_owned();
                        }
                        self.chat.push(ChatItem::new(
                            ChatItemKind::PhaseDivider,
                            format!(
                                "{} -> {} | {} | swap={}ms",
                                payload["from"].as_str().unwrap_or(""),
                                to,
                                self.active_model,
                                payload["swap_ms"].as_u64().unwrap_or(0)
                            ),
                            payload["reason"].as_str().unwrap_or_default().to_owned(),
                        ));
                    }
                    "tool_call" => {
                        self.chat.push(ChatItem::new(
                            ChatItemKind::ToolCall,
                            format!("tool:call {}", payload["name"].as_str().unwrap_or("")),
                            payload["arguments"].to_string(),
                        ));
                    }
                    "tool_result" => {
                        let is_err = payload["is_error"].as_bool().unwrap_or(false);
                        self.chat.push(ChatItem::new(
                            ChatItemKind::ToolResult { is_error: is_err },
                            format!(
                                "tool:{} {}",
                                if is_err { "ERR" } else { "OK" },
                                payload["name"].as_str().unwrap_or("")
                            ),
                            payload["summary"].as_str().unwrap_or_default().to_owned(),
                        ));
                    }
                    "focus_updated" => {
                        self.live_focus = payload["focus"].as_str().map(str::to_owned);
                    }
                    "steps_updated" => {
                        if let Ok(steps) =
                            serde_json::from_value::<Vec<PlanStep>>(payload["steps"].clone())
                        {
                            self.steps = steps;
                        }
                    }
                    "system_notification" => {
                        self.chat.push(ChatItem::new(
                            ChatItemKind::System,
                            format!(
                                "System ({})",
                                payload["sender"].as_str().unwrap_or("system")
                            ),
                            payload["title"].as_str().unwrap_or_default().to_owned(),
                        ));
                    }
                    "plan_review_due" => {
                        self.chat.push(ChatItem::new(
                            ChatItemKind::System,
                            "Plan Review Due".to_owned(),
                            format!(
                                "Triggered after {} execution invocations.",
                                payload["invocations"].as_u64().unwrap_or(0)
                            ),
                        ));
                    }
                    "compaction" => {
                        self.stats.compactions += 1;
                        let data = &payload["data"];
                        let epoch = data["epoch"].as_u64().unwrap_or(0);
                        let strategy = data["strategy"].as_str().unwrap_or("epoch_masking");
                        let before = data["estimated_tokens_before"].as_u64().unwrap_or(0);
                        let after = data["estimated_tokens_after"].as_u64().unwrap_or(0);
                        let masked = data["masked_turns"].as_u64().unwrap_or(0);
                        let folded = data["folded_turns"].as_u64().unwrap_or(0);
                        self.estimated_context_tokens = after as usize;
                        self.chat.push(ChatItem::new(
                            ChatItemKind::System,
                            format!("Context Compacted (epoch {epoch}, {strategy})"),
                            format!(
                                "tokens: {before} -> {after} | masked={masked} folded={folded}"
                            ),
                        ));
                    }
                    "done" => {
                        self.is_running = false;
                        if let Some(out) = payload.get("outcome") {
                            if let Ok(st) =
                                serde_json::from_value::<TraceStats>(out["stats"].clone())
                            {
                                self.stats = st;
                            }
                            let fp = out["final_phase"].as_str().unwrap_or("DONE");
                            self.phase = match fp {
                                "FAILED" => Phase::Failed,
                                _ => Phase::Done,
                            };
                            self.chat.push(ChatItem::new(
                                ChatItemKind::PhaseDivider,
                                format!("Done [{fp}]"),
                                out["summary"].as_str().unwrap_or_default().to_owned(),
                            ));
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    pub fn advance_modal(&mut self) {
        if !matches!(self.active_modal, ActiveModal::None) {
            return;
        }
        let Some(next) = self.pending_interactions.pop_front() else {
            return;
        };
        self.active_modal = match &next.request {
            InteractionKind::Approval(req) => ActiveModal::Approval {
                pattern_input: req.summary.clone(),
                editing_pattern: false,
                info: next,
            },
            InteractionKind::Questions { .. } => ActiveModal::Question {
                info: next,
                question_idx: 0,
                option_idx: 0,
                selected_multi: BTreeSet::new(),
                custom_mode: false,
                custom_input: String::new(),
                collected: Vec::new(),
            },
            InteractionKind::ArtifactReview { .. } => ActiveModal::ArtifactReview {
                info: next,
                feedback_input: String::new(),
                preview_scroll: 0,
            },
        };
    }

    #[must_use]
    pub fn active_completion_token(&self) -> Option<CompletionToken> {
        let byte_idx = self.composer_cursor_byte();
        let before = &self.composer[..byte_idx];
        if before.starts_with('/') && !before.contains(char::is_whitespace) {
            return Some(CompletionToken {
                kind: CompletionKind::Command,
                start_char: 0,
                end_char: self.composer_cursor,
                query: before[1..].to_owned(),
            });
        }
        let tok_byte_start = before.rfind(char::is_whitespace).map_or(0, |idx| {
            idx + before[idx..].chars().next().map_or(1, char::len_utf8)
        });
        let token = &before[tok_byte_start..];
        if let Some(query) = token.strip_prefix('@') {
            return Some(CompletionToken {
                kind: CompletionKind::File,
                start_char: before[..tok_byte_start].chars().count(),
                end_char: self.composer_cursor,
                query: query.to_owned(),
            });
        }
        None
    }

    #[must_use]
    pub fn completion_items(&self) -> Vec<CompletionCandidate> {
        if self.focus_pane != PaneFocus::Composer
            || !matches!(self.active_modal, ActiveModal::None)
            || self.completion_dismissed
        {
            return Vec::new();
        }
        let Some(tok) = self.active_completion_token() else {
            return Vec::new();
        };
        let mut scored: Vec<(u32, CompletionCandidate)> = match tok.kind {
            CompletionKind::Command => self
                .commands
                .iter()
                .filter_map(|cmd| {
                    let s1 = fuzzy_score(&tok.query, &cmd.name);
                    let s2 = fuzzy_score(&tok.query, &cmd.description).map(|s| s + 50);
                    let score = s1.into_iter().chain(s2).min()?;
                    Some((
                        score,
                        CompletionCandidate {
                            insert_text: format!("/{}", cmd.name),
                            display: cmd.usage.clone(),
                            description: cmd.description.clone(),
                            kind: CompletionKind::Command,
                        },
                    ))
                })
                .collect(),
            CompletionKind::File => self
                .workspace_files_cache
                .iter()
                .filter_map(|path| {
                    let score = fuzzy_score(&tok.query, path)?;
                    Some((
                        score,
                        CompletionCandidate {
                            insert_text: format!("@{path}"),
                            display: path.clone(),
                            description: String::new(),
                            kind: CompletionKind::File,
                        },
                    ))
                })
                .collect(),
        };
        scored.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.display.cmp(&b.1.display)));
        scored
            .into_iter()
            .take(MAX_COMPLETION_ITEMS)
            .map(|(_, c)| c)
            .collect()
    }

    #[must_use]
    pub fn palette_items(&self, query: &str) -> Vec<PaletteEntry> {
        let mut entries: Vec<(u32, PaletteEntry)> = Vec::new();
        for cmd in &self.commands {
            let s1 = fuzzy_score(query, &cmd.name);
            let s2 = fuzzy_score(query, &cmd.description).map(|s| s + 40);
            if let Some(score) = s1.into_iter().chain(s2).min() {
                entries.push((
                    score,
                    PaletteEntry {
                        id: format!("cmd:/{}", cmd.name),
                        label: cmd.usage.clone(),
                        description: cmd.description.clone(),
                        insert_only: command_needs_args(cmd),
                    },
                ));
            }
        }
        let builtins = [
            ("ui:thinking", "Toggle thinking display", "Ctrl+T"),
            ("ui:plan_only", "Toggle plan-only mode", "PLAN-ONLY badge"),
            ("ui:sidebar", "Toggle sessions sidebar", "Ctrl+B"),
            ("ui:aux", "Toggle inspector pane", "Ctrl+I"),
            ("ui:diff", "Open Diff inspector tab", "Alt+4"),
            ("ui:effort", "Cycle thinking effort", "Alt+E"),
            ("ui:mode", "Cycle permission mode", "Ctrl+P"),
            ("ui:cancel", "Cancel active run", "Esc / /stop"),
            ("ui:new", "Start a fresh session", "Ctrl+N"),
        ];
        for (id, label, desc) in builtins {
            let s1 = fuzzy_score(query, label);
            let s2 = fuzzy_score(query, desc).map(|s| s + 40);
            if let Some(score) = s1.into_iter().chain(s2).min() {
                entries.push((
                    score,
                    PaletteEntry {
                        id: id.to_owned(),
                        label: label.to_owned(),
                        description: desc.to_owned(),
                        insert_only: false,
                    },
                ));
            }
        }
        entries.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.label.cmp(&b.1.label)));
        entries.into_iter().map(|(_, e)| e).collect()
    }

    fn accept_completion(&mut self) -> bool {
        let items = self.completion_items();
        if items.is_empty() {
            return false;
        }
        let Some(tok) = self.active_completion_token() else {
            return false;
        };
        let idx = self.completion_idx.min(items.len() - 1);
        let replacement = format!("{} ", items[idx].insert_text);
        let start_b = char_to_byte_idx(&self.composer, tok.start_char);
        let end_b = char_to_byte_idx(&self.composer, tok.end_char);
        self.composer.replace_range(start_b..end_b, &replacement);
        self.composer_cursor = tok.start_char + replacement.chars().count();
        self.completion_idx = 0;
        self.completion_dismissed = false;
        self.sync_file_query();
        true
    }

    fn on_composer_edited(&mut self) {
        self.history_idx = None;
        self.completion_idx = 0;
        self.completion_dismissed = false;
        self.sync_file_query();
    }

    fn sync_file_query(&mut self) {
        if let Some(tok) = self.active_completion_token()
            && tok.kind == CompletionKind::File
            && self.last_requested_file_query.as_deref() != Some(tok.query.as_str())
        {
            self.last_requested_file_query = Some(tok.query.clone());
            self.pending_file_query = Some(tok.query);
        }
    }

    fn cursor_line_col(&self) -> (usize, usize) {
        let byte_idx = self.composer_cursor_byte();
        let before = &self.composer[..byte_idx];
        let lines: Vec<&str> = before.split('\n').collect();
        let row = lines.len().saturating_sub(1);
        let col = lines.last().map_or(0, |l| l.chars().count());
        (row, col)
    }

    fn move_cursor_line_start(&mut self) {
        let byte_idx = self.composer_cursor_byte();
        let line_start_b = self.composer[..byte_idx].rfind('\n').map_or(0, |i| i + 1);
        self.composer_cursor = self.composer[..line_start_b].chars().count();
    }

    fn move_cursor_line_end(&mut self) {
        let byte_idx = self.composer_cursor_byte();
        let line_end_b = self.composer[byte_idx..]
            .find('\n')
            .map_or(self.composer.len(), |i| byte_idx + i);
        self.composer_cursor = self.composer[..line_end_b].chars().count();
    }

    fn delete_to_line_start(&mut self) {
        let cur_b = self.composer_cursor_byte();
        let line_start_b = self.composer[..cur_b].rfind('\n').map_or(0, |i| i + 1);
        if line_start_b < cur_b {
            let new_cursor = self.composer[..line_start_b].chars().count();
            self.composer.drain(line_start_b..cur_b);
            self.composer_cursor = new_cursor;
            self.on_composer_edited();
        }
    }

    fn delete_prev_word(&mut self) {
        if self.composer_cursor == 0 {
            return;
        }
        let end_b = self.composer_cursor_byte();
        let before = &self.composer[..end_b];
        let mut chars: Vec<(usize, char)> = before.char_indices().collect();
        while let Some((_, ch)) = chars.last() {
            if ch.is_whitespace() {
                chars.pop();
            } else {
                break;
            }
        }
        while let Some((_, ch)) = chars.last() {
            if !ch.is_whitespace() {
                chars.pop();
            } else {
                break;
            }
        }
        let start_b = chars.last().map_or(0, |(idx, ch)| *idx + ch.len_utf8());
        let new_cursor = self.composer[..start_b].chars().count();
        self.composer.drain(start_b..end_b);
        self.composer_cursor = new_cursor;
        self.on_composer_edited();
    }

    fn move_word_left(&mut self) {
        if self.composer_cursor == 0 {
            return;
        }
        let before = &self.composer[..self.composer_cursor_byte()];
        let mut chars: Vec<(usize, char)> = before.char_indices().collect();
        while let Some((_, ch)) = chars.last() {
            if ch.is_whitespace() {
                chars.pop();
            } else {
                break;
            }
        }
        while let Some((_, ch)) = chars.last() {
            if !ch.is_whitespace() {
                chars.pop();
            } else {
                break;
            }
        }
        let start_b = chars.last().map_or(0, |(idx, ch)| *idx + ch.len_utf8());
        self.composer_cursor = self.composer[..start_b].chars().count();
    }

    fn move_word_right(&mut self) {
        let cur_b = self.composer_cursor_byte();
        let after = &self.composer[cur_b..];
        let mut iter = after.char_indices().peekable();
        while let Some((_, ch)) = iter.peek().copied() {
            if !ch.is_whitespace() {
                iter.next();
            } else {
                break;
            }
        }
        while let Some((_, ch)) = iter.peek().copied() {
            if ch.is_whitespace() {
                iter.next();
            } else {
                break;
            }
        }
        let target_b = iter
            .peek()
            .map_or(self.composer.len(), |(idx, _)| cur_b + *idx);
        self.composer_cursor = self.composer[..target_b].chars().count();
    }

    fn move_cursor_vertical(&mut self, delta: isize) -> bool {
        let (row, col) = self.cursor_line_col();
        let lines: Vec<&str> = self.composer.split('\n').collect();
        let target_row_signed = row as isize + delta;
        if target_row_signed < 0 || target_row_signed >= lines.len() as isize {
            return false;
        }
        let target_row = target_row_signed as usize;
        let mut char_offset = 0usize;
        for line in &lines[..target_row] {
            char_offset += line.chars().count() + 1;
        }
        let target_col = col.min(lines[target_row].chars().count());
        self.composer_cursor = char_offset + target_col;
        true
    }

    fn push_history(&mut self, prompt: &str) {
        if self.prompt_history.last().map(String::as_str) != Some(prompt) {
            self.prompt_history.push(prompt.to_owned());
            if self.prompt_history.len() > MAX_PROMPT_HISTORY {
                self.prompt_history.remove(0);
            }
        }
        self.history_idx = None;
        self.history_draft.clear();
    }

    fn history_prev(&mut self) {
        if self.prompt_history.is_empty() {
            return;
        }
        let next = match self.history_idx {
            None => {
                self.history_draft.clone_from(&self.composer);
                self.prompt_history.len() - 1
            }
            Some(0) => 0,
            Some(i) => i - 1,
        };
        self.history_idx = Some(next);
        self.composer.clone_from(&self.prompt_history[next]);
        self.composer_cursor = self.composer.chars().count();
        self.completion_dismissed = true;
    }

    fn history_next(&mut self) {
        let Some(cur) = self.history_idx else {
            return;
        };
        if cur + 1 < self.prompt_history.len() {
            let next = cur + 1;
            self.history_idx = Some(next);
            self.composer.clone_from(&self.prompt_history[next]);
        } else {
            self.history_idx = None;
            self.composer = std::mem::take(&mut self.history_draft);
        }
        self.composer_cursor = self.composer.chars().count();
        self.completion_dismissed = true;
    }

    fn select_collapsible(&mut self, delta: isize) {
        let indices: Vec<usize> = self
            .chat
            .iter()
            .enumerate()
            .filter_map(|(i, c)| c.is_collapsible().then_some(i))
            .collect();
        if indices.is_empty() {
            self.selected_chat_idx = None;
            return;
        }
        let next_pos = match self
            .selected_chat_idx
            .and_then(|sel| indices.iter().position(|&i| i == sel))
        {
            Some(pos) => {
                let target = (pos as isize + delta).clamp(0, indices.len() as isize - 1);
                target as usize
            }
            None => {
                if delta < 0 {
                    indices.len() - 1
                } else {
                    0
                }
            }
        };
        self.selected_chat_idx = Some(indices[next_pos]);
    }

    fn toggle_selected_collapsible(&mut self) {
        let target = self.selected_chat_idx.or_else(|| {
            self.chat
                .iter()
                .enumerate()
                .rev()
                .find_map(|(i, c)| c.is_collapsible().then_some(i))
        });
        if let Some(idx) = target
            && let Some(item) = self.chat.get_mut(idx)
            && item.is_collapsible()
        {
            item.collapsed = !item.collapsed;
            self.selected_chat_idx = Some(idx);
        }
    }

    fn execute_palette_entry(
        &mut self,
        id: &str,
        label: &str,
        insert_only: bool,
    ) -> Option<TuiAction> {
        match id {
            "ui:thinking" => {
                self.show_thinking = !self.show_thinking;
                None
            }
            "ui:plan_only" => {
                self.plan_only = !self.plan_only;
                self.push_system(
                    "Plan-Only",
                    if self.plan_only {
                        "Enabled (next prompt stays in PLAN)."
                    } else {
                        "Disabled."
                    },
                );
                None
            }
            "ui:sidebar" => {
                let next = !self.effective_show_sidebar(self.last_width);
                self.show_sidebar = Some(next);
                if !next && self.focus_pane == PaneFocus::Sidebar {
                    self.focus_pane = PaneFocus::Composer;
                }
                None
            }
            "ui:aux" => {
                let next = !self.effective_show_aux(self.last_width);
                self.show_aux = Some(next);
                if !next && self.focus_pane == PaneFocus::Aux {
                    self.focus_pane = PaneFocus::Composer;
                }
                None
            }
            "ui:diff" => {
                self.aux_tab = AuxTab::Diff;
                self.show_aux = Some(true);
                self.active_session_id
                    .as_ref()
                    .map(|sid| TuiAction::LoadDiff {
                        session_id: sid.clone(),
                        path: None,
                        staged: self.diff_staged,
                    })
            }
            "ui:effort" => Some(TuiAction::CycleThinking),
            "ui:mode" => Some(TuiAction::CyclePermissionMode),
            "ui:cancel" => self
                .active_session_id
                .as_ref()
                .map(|sid| TuiAction::CancelSession {
                    session_id: sid.clone(),
                }),
            "ui:new" => {
                self.reset_session_state();
                self.active_session_id = None;
                self.plan_only = false;
                Some(TuiAction::NewSession)
            }
            other if other.starts_with("cmd:/") => {
                let cmd = &other["cmd:".len()..];
                if insert_only {
                    self.composer = format!("{cmd} ");
                    self.composer_cursor = self.composer.chars().count();
                    self.focus_pane = PaneFocus::Composer;
                    self.completion_dismissed = true;
                    None
                } else {
                    self.execute_prompt_or_command(cmd)
                }
            }
            _ => {
                self.push_system("Palette", format!("Unknown action: {label}"));
                None
            }
        }
    }

    pub fn execute_prompt_or_command(&mut self, prompt: &str) -> Option<TuiAction> {
        let prompt = prompt.trim();
        if prompt.is_empty() {
            return None;
        }
        if prompt == "/help" {
            self.active_modal = ActiveModal::Help;
            return None;
        }
        if prompt == "/new" {
            self.reset_session_state();
            self.active_session_id = None;
            self.plan_only = false;
            return Some(TuiAction::NewSession);
        }
        if prompt == "/stop" {
            return if let Some(ref sid) = self.active_session_id {
                Some(TuiAction::CancelSession {
                    session_id: sid.clone(),
                })
            } else {
                self.push_system("Stop", "No active session to stop.");
                None
            };
        }
        if prompt == "/status" {
            let branch = self.status.as_ref().map_or("-", |s| s.git_branch.as_str());
            let ctx = self
                .context_fill_percent()
                .map_or_else(|| "-".to_owned(), |p| format!("{p:.0}%"));
            let tok = self.stats.total_prompt_tokens + self.stats.total_completion_tokens;
            self.push_system(
                "Status",
                format!(
                    "conn={} model={} think={} mode={:?} branch={} session={} plan_only={} running={} tok={} usd=${:.4} ctx={}",
                    if self.connected { "ok" } else { "reconnecting" },
                    self.active_model,
                    self.thinking_effort.as_str(),
                    self.permission_mode,
                    branch,
                    self.active_session_id.as_deref().unwrap_or("-"),
                    self.plan_only,
                    self.is_running,
                    tok,
                    self.stats.total_estimated_usd,
                    ctx
                ),
            );
            return None;
        }
        if prompt == "/plan" {
            self.plan_only = true;
            self.push_system("Plan Mode", "plan_only enabled (next prompt runs in PLAN).");
            return None;
        }
        if let Some(arg) = prompt.strip_prefix("/plan ") {
            let body = arg.trim();
            if body.is_empty() {
                self.plan_only = true;
                self.push_system("Plan Mode", "plan_only enabled (next prompt runs in PLAN).");
                return None;
            }
            self.plan_only = true;
            self.chat.push(ChatItem::new(
                ChatItemKind::User,
                "User [PLAN]".to_owned(),
                body.to_owned(),
            ));
            self.auto_scroll = true;
            return Some(TuiAction::SendPrompt {
                session_id: self.active_session_id.clone(),
                prompt: body.to_owned(),
                plan_only: true,
                start_phase: Some(Phase::Plan),
            });
        }
        if prompt == "/exec" {
            self.plan_only = false;
            self.push_system("Exec Mode", "plan_only disabled (EXEC allowed).");
            return None;
        }
        if let Some(arg) = prompt.strip_prefix("/exec ") {
            let body = arg.trim();
            if body.is_empty() {
                self.plan_only = false;
                self.push_system("Exec Mode", "plan_only disabled (EXEC allowed).");
                return None;
            }
            self.plan_only = false;
            self.chat.push(ChatItem::new(
                ChatItemKind::User,
                "User [EXEC]".to_owned(),
                body.to_owned(),
            ));
            self.auto_scroll = true;
            return Some(TuiAction::SendPrompt {
                session_id: self.active_session_id.clone(),
                prompt: body.to_owned(),
                plan_only: false,
                start_phase: Some(Phase::Exec),
            });
        }
        if prompt == "/thinking" {
            self.push_system(
                "Thinking",
                format!("Current: {}", self.thinking_effort.as_str()),
            );
            return None;
        }
        if let Some(arg) = prompt.strip_prefix("/thinking ") {
            if let Some(eff) = ThinkingEffort::parse(arg) {
                return Some(TuiAction::SetThinking(eff));
            }
            self.push_system(
                "Thinking",
                format!("Unknown level '{arg}' (off|low|medium|high|xhigh)."),
            );
            return None;
        }
        if prompt == "/mode" {
            self.push_system("Mode", format!("Current: {:?}", self.permission_mode));
            return None;
        }
        if let Some(arg) = prompt.strip_prefix("/mode ") {
            if let Some(m) = PermissionMode::parse(arg) {
                return Some(TuiAction::SetPermissionMode(m));
            }
            self.push_system(
                "Mode",
                format!("Unknown mode '{arg}' (safe|workspace|headless)."),
            );
            return None;
        }
        if let Some((instructions, deterministic)) = crate::parse_compact_command(prompt) {
            let Some(ref sid) = self.active_session_id else {
                self.push_system("Compact", "No active session to compact yet.");
                return None;
            };
            return Some(TuiAction::CompactSession {
                session_id: sid.clone(),
                instructions,
                deterministic,
            });
        }
        if prompt == "/undo" || prompt.starts_with("/undo ") {
            let Some(ref sid) = self.active_session_id else {
                self.push_system("Undo", "No active session.");
                return None;
            };
            let arg = prompt.strip_prefix("/undo").unwrap_or("").trim();
            return match parse_undo_command(arg) {
                Ok(ParsedUndo::List) => {
                    if self.checkpoints.is_empty() {
                        self.push_system("Checkpoints", "No checkpoints recorded.");
                    } else {
                        let body = self
                            .checkpoints
                            .iter()
                            .map(|cp| {
                                format!(
                                    "#{} turn={} files={} {}",
                                    cp.id,
                                    cp.turn_index,
                                    cp.files.len(),
                                    cp.label
                                )
                            })
                            .collect::<Vec<_>>()
                            .join("\n");
                        self.push_system("Checkpoints", body);
                    }
                    None
                }
                Ok(ParsedUndo::Rewind {
                    mode,
                    checkpoint_id,
                }) => Some(TuiAction::UndoSession {
                    session_id: sid.clone(),
                    mode,
                    checkpoint_id,
                }),
                Err(msg) => {
                    self.push_system("Undo", msg);
                    None
                }
            };
        }
        if prompt == "/redo" {
            let Some(ref sid) = self.active_session_id else {
                self.push_system("Redo", "No active session.");
                return None;
            };
            return Some(TuiAction::RedoSession {
                session_id: sid.clone(),
            });
        }
        if prompt == "/fork" || prompt.starts_with("/fork ") {
            let Some(ref sid) = self.active_session_id else {
                self.push_system("Fork", "No active session.");
                return None;
            };
            let arg = prompt.strip_prefix("/fork").unwrap_or("").trim();
            let at_turn = if arg.is_empty() {
                None
            } else if let Ok(n) = arg.parse::<usize>() {
                Some(n)
            } else {
                self.push_system("Fork", "usage: /fork [turn_index]");
                return None;
            };
            return Some(TuiAction::ForkSession {
                session_id: sid.clone(),
                at_turn,
            });
        }
        if prompt == "/diff" || prompt.starts_with("/diff ") {
            let Some(ref sid) = self.active_session_id else {
                self.push_system("Diff", "No active session.");
                return None;
            };
            let mut staged = false;
            let mut path = None;
            for tok in prompt
                .strip_prefix("/diff")
                .unwrap_or("")
                .split_whitespace()
            {
                if tok == "--staged" {
                    staged = true;
                } else {
                    path = Some(tok.to_owned());
                }
            }
            self.aux_tab = AuxTab::Diff;
            self.show_aux = Some(true);
            return Some(TuiAction::LoadDiff {
                session_id: sid.clone(),
                path,
                staged,
            });
        }
        if prompt == "/export" || prompt.starts_with("/export ") {
            let Some(ref sid) = self.active_session_id else {
                self.push_system("Export", "No active session.");
                return None;
            };
            let mut format = "md".to_owned();
            let mut out_path = None;
            for tok in prompt
                .strip_prefix("/export")
                .unwrap_or("")
                .split_whitespace()
            {
                if matches!(tok, "md" | "markdown" | "json") {
                    format = if tok == "markdown" {
                        "md".to_owned()
                    } else {
                        tok.to_owned()
                    };
                } else {
                    out_path = Some(tok.to_owned());
                }
            }
            return Some(TuiAction::ExportSession {
                session_id: sid.clone(),
                format,
                out_path,
            });
        }
        if prompt == "/sessions" || prompt.starts_with("/sessions ") {
            let query = prompt
                .strip_prefix("/sessions")
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            self.show_sidebar = Some(true);
            return Some(TuiAction::RefreshSessions { query });
        }
        if prompt == "/resume" {
            self.show_sidebar = Some(true);
            self.focus_pane = PaneFocus::Sidebar;
            return Some(TuiAction::RefreshSessions { query: None });
        }
        if let Some(arg) = prompt.strip_prefix("/resume ") {
            let sid = arg.trim();
            if sid.is_empty() {
                self.show_sidebar = Some(true);
                self.focus_pane = PaneFocus::Sidebar;
                return Some(TuiAction::RefreshSessions { query: None });
            }
            return Some(TuiAction::SelectSession(sid.to_owned()));
        }
        if prompt == "/steps" {
            self.aux_tab = AuxTab::Plan;
            self.show_aux = Some(true);
            if self.steps.is_empty() {
                self.push_system("Steps", "No steps yet.");
            } else {
                let body = self
                    .steps
                    .iter()
                    .enumerate()
                    .map(|(i, s)| format!("[{}] {}. {}", s.checkbox(), i + 1, s.title))
                    .collect::<Vec<_>>()
                    .join("\n");
                self.push_system("Steps", body);
            }
            return None;
        }
        if prompt == "/artifacts" {
            self.aux_tab = AuxTab::Plan;
            self.show_aux = Some(true);
            if self.artifacts.is_empty() {
                self.push_system("Artifacts", "No artifacts yet.");
            } else {
                let body = self
                    .artifacts
                    .iter()
                    .map(|a| format!("{} — {}", a.name, a.metadata.summary))
                    .collect::<Vec<_>>()
                    .join("\n");
                self.push_system("Artifacts", body);
            }
            return None;
        }
        if prompt == "/tasks" {
            self.aux_tab = AuxTab::Activity;
            self.show_aux = Some(true);
            if self.tasks.is_empty() {
                self.push_system("Tasks", "No background tasks.");
            } else {
                let body = self
                    .tasks
                    .iter()
                    .map(|t| format!("{} [{:?}] {}", t.task_id, t.state, t.summary))
                    .collect::<Vec<_>>()
                    .join("\n");
                self.push_system("Tasks", body);
            }
            return None;
        }
        if prompt == "/subagents" {
            self.aux_tab = AuxTab::Activity;
            self.show_aux = Some(true);
            let body = if self.subagents.is_empty() && self.board.is_empty() {
                "No subagents or swarm messages.".to_owned()
            } else {
                let mut lines: Vec<String> = self
                    .subagents
                    .iter()
                    .map(|s| {
                        format!(
                            "{} | {} ({}) [{:?}]",
                            s.conversation_id, s.role, s.type_name, s.state
                        )
                    })
                    .collect();
                for b in self.board.iter().rev().take(5).rev() {
                    lines.push(format!("[{}] {}", b.sender, b.text));
                }
                lines.join("\n")
            };
            self.push_system("Subagents", body);
            return None;
        }
        if prompt == "/trace" {
            self.aux_tab = AuxTab::Stats;
            self.show_aux = Some(true);
            let ctx = self
                .context_fill_percent()
                .map_or_else(|| "-".to_owned(), |p| format!("{p:.1}%"));
            self.push_system(
                "Trace",
                format!(
                    "turns={} switches={} recoveries={} prompt_tok={} cached_tok={} comp_tok={} kv={:.1}% ctx={} usd=${:.4} compactions={} prefix_viols={}",
                    self.stats.turns,
                    self.stats.phase_transitions,
                    self.stats.recoveries,
                    self.stats.total_prompt_tokens,
                    self.stats.total_cached_tokens,
                    self.stats.total_completion_tokens,
                    self.stats.kv_cache_hit_ratio * 100.0,
                    ctx,
                    self.stats.total_estimated_usd,
                    self.stats.compactions,
                    self.stats.prefix_invariance_violations
                ),
            );
            return None;
        }
        if prompt == "/commands" {
            return Some(TuiAction::RefreshCommands {
                print_to_chat: true,
            });
        }

        self.chat.push(ChatItem::new(
            ChatItemKind::User,
            "User".to_owned(),
            prompt.to_owned(),
        ));
        self.auto_scroll = true;
        Some(TuiAction::SendPrompt {
            session_id: self.active_session_id.clone(),
            prompt: prompt.to_owned(),
            plan_only: self.plan_only,
            start_phase: None,
        })
    }

    pub fn handle_key(&mut self, key: KeyEvent) -> Option<TuiAction> {
        if key.kind == KeyEventKind::Release {
            return None;
        }
        if key.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(key.code, KeyCode::Char('c' | 'q'))
        {
            return Some(TuiAction::Quit);
        }

        // Handle CommandPalette separately so `palette_items(&self, ...)` never conflicts with `&mut self.active_modal`.
        if matches!(self.active_modal, ActiveModal::CommandPalette { .. }) {
            let query_for_count =
                if let ActiveModal::CommandPalette { query, .. } = &self.active_modal {
                    query.clone()
                } else {
                    String::new()
                };
            let item_count = self.palette_items(&query_for_count).len();
            let (q_exec, cur_idx) = if let ActiveModal::CommandPalette {
                query,
                selected_idx,
            } = &mut self.active_modal
            {
                match key.code {
                    KeyCode::Esc => {
                        self.active_modal = ActiveModal::None;
                        return None;
                    }
                    KeyCode::Up => {
                        *selected_idx = selected_idx.saturating_sub(1);
                        return None;
                    }
                    KeyCode::Down => {
                        if *selected_idx + 1 < item_count {
                            *selected_idx += 1;
                        }
                        return None;
                    }
                    KeyCode::Backspace => {
                        query.pop();
                        *selected_idx = 0;
                        return None;
                    }
                    KeyCode::Enter => (query.clone(), *selected_idx),
                    KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                        query.push(c);
                        *selected_idx = 0;
                        return None;
                    }
                    _ => return None,
                }
            } else {
                return None;
            };
            let items = self.palette_items(&q_exec);
            let selected_exec = items
                .get(cur_idx.min(items.len().saturating_sub(1)))
                .map(|item| (item.id.clone(), item.label.clone(), item.insert_only));
            self.active_modal = ActiveModal::None;
            if let Some((id, label, insert_only)) = selected_exec {
                return self.execute_palette_entry(&id, &label, insert_only);
            }
            return None;
        }

        // Modal key handling takes precedence.
        match &mut self.active_modal {
            ActiveModal::Help => {
                if matches!(key.code, KeyCode::Esc | KeyCode::Enter | KeyCode::F(1)) {
                    self.active_modal = ActiveModal::None;
                }
                return None;
            }
            ActiveModal::CommandPalette { .. } => unreachable!(),
            ActiveModal::Approval {
                info,
                pattern_input,
                editing_pattern,
            } => {
                let pid = info.prompt_id.clone();
                let fallback_summary = match &info.request {
                    InteractionKind::Approval(req) => req.summary.clone(),
                    _ => String::new(),
                };
                if *editing_pattern {
                    match key.code {
                        KeyCode::Esc | KeyCode::Tab => {
                            *editing_pattern = false;
                        }
                        KeyCode::Enter => {
                            let pat = pattern_input.trim();
                            let pat_owned = if pat.is_empty() {
                                fallback_summary
                            } else {
                                pat.to_owned()
                            };
                            self.active_modal = ActiveModal::None;
                            self.advance_modal();
                            return Some(TuiAction::ResolveInteraction {
                                prompt_id: pid,
                                response: InteractionResponse::Approval {
                                    allow: true,
                                    scope: ApprovalScope::PersistPattern(pat_owned),
                                },
                            });
                        }
                        KeyCode::Backspace => {
                            pattern_input.pop();
                        }
                        KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                            pattern_input.push(c);
                        }
                        _ => {}
                    }
                    return None;
                }
                return match key.code {
                    KeyCode::Char('y' | 'Y') => {
                        self.active_modal = ActiveModal::None;
                        self.advance_modal();
                        Some(TuiAction::ResolveInteraction {
                            prompt_id: pid,
                            response: InteractionResponse::Approval {
                                allow: true,
                                scope: ApprovalScope::Once,
                            },
                        })
                    }
                    KeyCode::Char('s' | 'S') => {
                        self.active_modal = ActiveModal::None;
                        self.advance_modal();
                        Some(TuiAction::ResolveInteraction {
                            prompt_id: pid,
                            response: InteractionResponse::Approval {
                                allow: true,
                                scope: ApprovalScope::Session,
                            },
                        })
                    }
                    KeyCode::Char('a' | 'A') => {
                        let pat = pattern_input.trim();
                        let pat_owned = if pat.is_empty() {
                            fallback_summary
                        } else {
                            pat.to_owned()
                        };
                        self.active_modal = ActiveModal::None;
                        self.advance_modal();
                        Some(TuiAction::ResolveInteraction {
                            prompt_id: pid,
                            response: InteractionResponse::Approval {
                                allow: true,
                                scope: ApprovalScope::PersistPattern(pat_owned),
                            },
                        })
                    }
                    KeyCode::Char('e' | 'E') | KeyCode::Tab => {
                        *editing_pattern = true;
                        None
                    }
                    KeyCode::Char('n' | 'N') | KeyCode::Esc => {
                        self.active_modal = ActiveModal::None;
                        self.advance_modal();
                        Some(TuiAction::ResolveInteraction {
                            prompt_id: pid,
                            response: InteractionResponse::Approval {
                                allow: false,
                                scope: ApprovalScope::Once,
                            },
                        })
                    }
                    _ => None,
                };
            }
            ActiveModal::ArtifactReview {
                info,
                feedback_input,
                preview_scroll,
            } => {
                let pid = info.prompt_id.clone();
                match key.code {
                    KeyCode::Up => {
                        *preview_scroll = preview_scroll.saturating_sub(1);
                    }
                    KeyCode::Down => {
                        *preview_scroll = preview_scroll.saturating_add(1);
                    }
                    KeyCode::PageUp => {
                        *preview_scroll = preview_scroll.saturating_sub(8);
                    }
                    KeyCode::PageDown => {
                        *preview_scroll = preview_scroll.saturating_add(8);
                    }
                    KeyCode::Enter => {
                        let fb = feedback_input.trim().to_owned();
                        let proceed = fb.is_empty();
                        self.active_modal = ActiveModal::None;
                        self.advance_modal();
                        return Some(TuiAction::ResolveInteraction {
                            prompt_id: pid,
                            response: InteractionResponse::ArtifactReview {
                                proceed,
                                feedback: if proceed { None } else { Some(fb) },
                            },
                        });
                    }
                    KeyCode::Esc => {
                        self.active_modal = ActiveModal::None;
                        self.advance_modal();
                        return Some(TuiAction::ResolveInteraction {
                            prompt_id: pid,
                            response: InteractionResponse::ArtifactReview {
                                proceed: false,
                                feedback: Some("Review cancelled.".to_owned()),
                            },
                        });
                    }
                    KeyCode::Backspace => {
                        feedback_input.pop();
                    }
                    KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                        feedback_input.push(c);
                    }
                    _ => {}
                }
                return None;
            }
            ActiveModal::Question {
                info,
                question_idx,
                option_idx,
                selected_multi,
                custom_mode,
                custom_input,
                collected,
            } => {
                if *custom_mode {
                    match key.code {
                        KeyCode::Tab | KeyCode::Esc => {
                            *custom_mode = false;
                        }
                        KeyCode::Backspace => {
                            custom_input.pop();
                        }
                        KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                            custom_input.push(c);
                        }
                        KeyCode::Enter => {
                            let trimmed = custom_input.trim().to_owned();
                            if trimmed.is_empty() {
                                return None;
                            }
                            if let InteractionKind::Questions { questions } = &info.request
                                && let Some(q) = questions.get(*question_idx)
                            {
                                collected.push(QuestionAnswer {
                                    question: q.question.clone(),
                                    selected: vec![trimmed],
                                });
                                custom_input.clear();
                                *custom_mode = false;
                                selected_multi.clear();
                                *option_idx = 0;
                                *question_idx += 1;
                                if *question_idx >= questions.len() {
                                    let pid = info.prompt_id.clone();
                                    let answers = std::mem::take(collected);
                                    self.active_modal = ActiveModal::None;
                                    self.advance_modal();
                                    return Some(TuiAction::ResolveInteraction {
                                        prompt_id: pid,
                                        response: InteractionResponse::Questions { answers },
                                    });
                                }
                            }
                        }
                        _ => {}
                    }
                    return None;
                }

                if key.code == KeyCode::Esc {
                    let pid = info.prompt_id.clone();
                    self.active_modal = ActiveModal::None;
                    self.advance_modal();
                    return Some(TuiAction::ResolveInteraction {
                        prompt_id: pid,
                        response: InteractionResponse::Questions {
                            answers: Vec::new(),
                        },
                    });
                }

                if let InteractionKind::Questions { questions } = &info.request
                    && let Some(q) = questions.get(*question_idx)
                {
                    match key.code {
                        KeyCode::Up | KeyCode::Char('k') => {
                            *option_idx = option_idx.saturating_sub(1);
                        }
                        KeyCode::Down | KeyCode::Char('j') => {
                            if *option_idx + 1 < q.options.len() {
                                *option_idx += 1;
                            }
                        }
                        KeyCode::Char(' ') if q.is_multi_select => {
                            if *option_idx < q.options.len() && !selected_multi.remove(option_idx) {
                                selected_multi.insert(*option_idx);
                            }
                        }
                        KeyCode::Char('o' | 'O') | KeyCode::Tab => {
                            *custom_mode = true;
                        }
                        KeyCode::Enter => {
                            let selected = if q.is_multi_select && !selected_multi.is_empty() {
                                selected_multi
                                    .iter()
                                    .filter_map(|&idx| q.options.get(idx).cloned())
                                    .collect()
                            } else if let Some(opt) = q.options.get(*option_idx) {
                                vec![opt.clone()]
                            } else {
                                Vec::new()
                            };
                            collected.push(QuestionAnswer {
                                question: q.question.clone(),
                                selected,
                            });
                            custom_input.clear();
                            *custom_mode = false;
                            selected_multi.clear();
                            *option_idx = 0;
                            *question_idx += 1;
                            if *question_idx >= questions.len() {
                                let pid = info.prompt_id.clone();
                                let answers = std::mem::take(collected);
                                self.active_modal = ActiveModal::None;
                                self.advance_modal();
                                return Some(TuiAction::ResolveInteraction {
                                    prompt_id: pid,
                                    response: InteractionResponse::Questions { answers },
                                });
                            }
                        }
                        _ => {}
                    }
                }
                return None;
            }
            ActiveModal::None => {}
        }

        // Global hotkeys
        match key.code {
            KeyCode::F(1) => {
                self.active_modal = ActiveModal::Help;
                return None;
            }
            KeyCode::Char('?')
                if self.focus_pane != PaneFocus::Composer || self.composer.is_empty() =>
            {
                self.active_modal = ActiveModal::Help;
                return None;
            }
            KeyCode::Char('k') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.active_modal = ActiveModal::CommandPalette {
                    query: String::new(),
                    selected_idx: 0,
                };
                return None;
            }
            KeyCode::Char('b') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                let next = !self.effective_show_sidebar(self.last_width);
                self.show_sidebar = Some(next);
                if !next && self.focus_pane == PaneFocus::Sidebar {
                    self.focus_pane = PaneFocus::Composer;
                }
                return None;
            }
            KeyCode::Char('i') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                let next = !self.effective_show_aux(self.last_width);
                self.show_aux = Some(next);
                if !next && self.focus_pane == PaneFocus::Aux {
                    self.focus_pane = PaneFocus::Composer;
                }
                return None;
            }
            KeyCode::Char('[') if self.focus_pane != PaneFocus::Composer => {
                self.aux_tab = self.aux_tab.prev();
                return None;
            }
            KeyCode::Char(']') if self.focus_pane != PaneFocus::Composer => {
                self.aux_tab = self.aux_tab.next();
                return None;
            }
            KeyCode::Char('1') if key.modifiers.contains(KeyModifiers::ALT) => {
                self.aux_tab = AuxTab::Plan;
                self.show_aux = Some(true);
                return None;
            }
            KeyCode::Char('2') if key.modifiers.contains(KeyModifiers::ALT) => {
                self.aux_tab = AuxTab::Activity;
                self.show_aux = Some(true);
                return None;
            }
            KeyCode::Char('3') if key.modifiers.contains(KeyModifiers::ALT) => {
                self.aux_tab = AuxTab::Stats;
                self.show_aux = Some(true);
                return None;
            }
            KeyCode::Char('4') if key.modifiers.contains(KeyModifiers::ALT) => {
                self.aux_tab = AuxTab::Diff;
                self.show_aux = Some(true);
                return self
                    .active_session_id
                    .as_ref()
                    .map(|sid| TuiAction::LoadDiff {
                        session_id: sid.clone(),
                        path: None,
                        staged: self.diff_staged,
                    });
            }
            KeyCode::BackTab => {
                let sb = self.effective_show_sidebar(self.last_width);
                let ax = self.effective_show_aux(self.last_width);
                self.focus_pane = self.focus_pane.prev_visible(sb, ax);
                return None;
            }
            KeyCode::Tab => {
                if !self.completion_items().is_empty() && self.accept_completion() {
                    return None;
                }
                let sb = self.effective_show_sidebar(self.last_width);
                let ax = self.effective_show_aux(self.last_width);
                self.focus_pane = self.focus_pane.next_visible(sb, ax);
                return None;
            }
            KeyCode::Esc => {
                if !self.completion_items().is_empty() {
                    self.completion_dismissed = true;
                    return None;
                }
                if self.is_running
                    && let Some(ref sid) = self.active_session_id
                {
                    return Some(TuiAction::CancelSession {
                        session_id: sid.clone(),
                    });
                }
                return None;
            }
            KeyCode::Char('n') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.reset_session_state();
                self.active_session_id = None;
                self.plan_only = false;
                return Some(TuiAction::NewSession);
            }
            KeyCode::Char('t') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.show_thinking = !self.show_thinking;
                return None;
            }
            KeyCode::Char('e') if key.modifiers.contains(KeyModifiers::ALT) => {
                return Some(TuiAction::CycleThinking);
            }
            KeyCode::Char('p') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                return Some(TuiAction::CyclePermissionMode);
            }
            KeyCode::PageUp => {
                self.scroll_chat_up(5);
                return None;
            }
            KeyCode::PageDown => {
                self.scroll_chat_down(5);
                return None;
            }
            _ => {}
        }

        match self.focus_pane {
            PaneFocus::Composer => {
                let popup_len = self.completion_items().len();
                match key.code {
                    KeyCode::Up if popup_len > 0 => {
                        self.completion_idx = self.completion_idx.saturating_sub(1);
                    }
                    KeyCode::Down if popup_len > 0 => {
                        self.completion_idx = (self.completion_idx + 1).min(popup_len - 1);
                    }
                    KeyCode::Up => {
                        if !self.move_cursor_vertical(-1) {
                            self.history_prev();
                        }
                    }
                    KeyCode::Down => {
                        if !self.move_cursor_vertical(1) {
                            self.history_next();
                        }
                    }
                    KeyCode::Char('a') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                        self.move_cursor_line_start();
                    }
                    KeyCode::Char('e') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                        self.move_cursor_line_end();
                    }
                    KeyCode::Char('u') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                        self.delete_to_line_start();
                    }
                    KeyCode::Char('w') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                        self.delete_prev_word();
                    }
                    KeyCode::Char('b') if key.modifiers.contains(KeyModifiers::ALT) => {
                        self.move_word_left();
                    }
                    KeyCode::Char('f') if key.modifiers.contains(KeyModifiers::ALT) => {
                        self.move_word_right();
                    }
                    KeyCode::Left if key.modifiers.contains(KeyModifiers::CONTROL) => {
                        self.move_word_left();
                    }
                    KeyCode::Right if key.modifiers.contains(KeyModifiers::CONTROL) => {
                        self.move_word_right();
                    }
                    KeyCode::Left => {
                        self.composer_cursor = self.composer_cursor.saturating_sub(1);
                        self.sync_file_query();
                    }
                    KeyCode::Right => {
                        let len = self.composer.chars().count();
                        self.composer_cursor = (self.composer_cursor + 1).min(len);
                        self.sync_file_query();
                    }
                    KeyCode::Home => {
                        self.move_cursor_line_start();
                    }
                    KeyCode::End => {
                        self.move_cursor_line_end();
                    }
                    KeyCode::Delete => {
                        let len = self.composer.chars().count();
                        if self.composer_cursor < len {
                            let start = char_to_byte_idx(&self.composer, self.composer_cursor);
                            let end = char_to_byte_idx(&self.composer, self.composer_cursor + 1);
                            self.composer.drain(start..end);
                            self.on_composer_edited();
                        }
                    }
                    KeyCode::Enter
                        if key.modifiers.contains(KeyModifiers::ALT)
                            || key.modifiers.contains(KeyModifiers::SHIFT) =>
                    {
                        let byte_idx = self.composer_cursor_byte();
                        self.composer.insert(byte_idx, '\n');
                        self.composer_cursor += 1;
                        self.on_composer_edited();
                    }
                    KeyCode::Enter => {
                        let prompt = self.composer.trim().to_owned();
                        if prompt.is_empty() {
                            return None;
                        }
                        self.composer.clear();
                        self.composer_cursor = 0;
                        self.completion_dismissed = false;
                        self.completion_idx = 0;
                        self.last_requested_file_query = None;
                        self.pending_file_query = None;
                        self.push_history(&prompt);
                        return self.execute_prompt_or_command(&prompt);
                    }
                    KeyCode::Backspace => {
                        if self.composer_cursor > 0 {
                            let start = char_to_byte_idx(&self.composer, self.composer_cursor - 1);
                            let end = char_to_byte_idx(&self.composer, self.composer_cursor);
                            self.composer.drain(start..end);
                            self.composer_cursor -= 1;
                            self.on_composer_edited();
                        }
                    }
                    KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                        let byte_idx = self.composer_cursor_byte();
                        self.composer.insert(byte_idx, c);
                        self.composer_cursor += 1;
                        self.on_composer_edited();
                    }
                    _ => {}
                }
            }
            PaneFocus::Sidebar => match key.code {
                KeyCode::Up | KeyCode::Char('k') => {
                    self.selected_session_idx = self.selected_session_idx.saturating_sub(1);
                }
                KeyCode::Down | KeyCode::Char('j') => {
                    if self.selected_session_idx + 1 < self.sessions.len() {
                        self.selected_session_idx += 1;
                    }
                }
                KeyCode::Enter => {
                    if let Some(s) = self.sessions.get(self.selected_session_idx) {
                        return Some(TuiAction::SelectSession(s.session_id.clone()));
                    }
                }
                _ => {}
            },
            PaneFocus::Aux => match key.code {
                KeyCode::Char('1') => {
                    self.aux_tab = AuxTab::Plan;
                }
                KeyCode::Char('2') => {
                    self.aux_tab = AuxTab::Activity;
                }
                KeyCode::Char('3') => {
                    self.aux_tab = AuxTab::Stats;
                }
                KeyCode::Char('4') => {
                    self.aux_tab = AuxTab::Diff;
                    return self
                        .active_session_id
                        .as_ref()
                        .map(|sid| TuiAction::LoadDiff {
                            session_id: sid.clone(),
                            path: None,
                            staged: self.diff_staged,
                        });
                }
                KeyCode::Up => match self.aux_tab {
                    AuxTab::Activity => {
                        self.selected_task_idx = self.selected_task_idx.saturating_sub(1);
                    }
                    AuxTab::Plan => {
                        self.selected_artifact_idx = self.selected_artifact_idx.saturating_sub(1);
                        self.artifact_preview_scroll = 0;
                    }
                    AuxTab::Diff => {
                        self.diff_scroll = self.diff_scroll.saturating_sub(2);
                    }
                    AuxTab::Stats => {}
                },
                KeyCode::Down => match self.aux_tab {
                    AuxTab::Activity if self.selected_task_idx + 1 < self.tasks.len() => {
                        self.selected_task_idx += 1;
                    }
                    AuxTab::Plan if self.selected_artifact_idx + 1 < self.artifacts.len() => {
                        self.selected_artifact_idx += 1;
                        self.artifact_preview_scroll = 0;
                    }
                    AuxTab::Diff => {
                        self.diff_scroll = self.diff_scroll.saturating_add(2);
                    }
                    _ => {}
                },
                KeyCode::Char('J') if self.aux_tab == AuxTab::Plan => {
                    self.artifact_preview_scroll = self.artifact_preview_scroll.saturating_add(3);
                }
                KeyCode::Char('K') if self.aux_tab == AuxTab::Plan => {
                    self.artifact_preview_scroll = self.artifact_preview_scroll.saturating_sub(3);
                }
                KeyCode::Char('s') if self.aux_tab == AuxTab::Diff => {
                    self.diff_staged = !self.diff_staged;
                    return self
                        .active_session_id
                        .as_ref()
                        .map(|sid| TuiAction::LoadDiff {
                            session_id: sid.clone(),
                            path: None,
                            staged: self.diff_staged,
                        });
                }
                KeyCode::Char('r') if self.aux_tab == AuxTab::Diff => {
                    return self
                        .active_session_id
                        .as_ref()
                        .map(|sid| TuiAction::LoadDiff {
                            session_id: sid.clone(),
                            path: None,
                            staged: self.diff_staged,
                        });
                }
                KeyCode::Char('k') if self.aux_tab == AuxTab::Activity => {
                    if let (Some(sid), Some(t)) = (
                        &self.active_session_id,
                        self.tasks.get(self.selected_task_idx),
                    ) {
                        return Some(TuiAction::KillTask {
                            session_id: sid.clone(),
                            task_id: t.task_id.clone(),
                        });
                    }
                }
                KeyCode::Enter if self.aux_tab == AuxTab::Plan => {
                    if let (Some(sid), Some(a)) = (
                        &self.active_session_id,
                        self.artifacts.get(self.selected_artifact_idx),
                    ) {
                        self.artifact_preview_scroll = 0;
                        return Some(TuiAction::LoadArtifact {
                            session_id: sid.clone(),
                            name: a.name.clone(),
                        });
                    }
                }
                _ => {}
            },
            PaneFocus::Chat => match key.code {
                KeyCode::Up => self.scroll_chat_up(1),
                KeyCode::Down => self.scroll_chat_down(1),
                KeyCode::Home => {
                    self.auto_scroll = false;
                    self.chat_scroll = 0;
                }
                KeyCode::End => {
                    self.auto_scroll = true;
                    self.chat_scroll = self.max_chat_scroll();
                }
                KeyCode::Char('k') => self.select_collapsible(-1),
                KeyCode::Char('j') => self.select_collapsible(1),
                KeyCode::Enter | KeyCode::Char(' ') => self.toggle_selected_collapsible(),
                _ => {}
            },
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use dubu_kimchi_core::runtime::interaction::InteractionKind;
    use dubu_kimchi_core::sandbox::policy::ApprovalRequest;
    use dubu_kimchi_core::types::{ArtifactMetadata, QuestionSpec, RiskTier};
    use ratatui::{Terminal, backend::TestBackend};
    use serde_json::json;

    use super::*;
    use crate::tui::ui::draw;

    fn sample_approval(prompt_id: &str) -> PendingInteractionInfo {
        PendingInteractionInfo {
            prompt_id: prompt_id.to_owned(),
            session_id: "sess1".to_owned(),
            request: InteractionKind::Approval(ApprovalRequest {
                tool_name: "shell_exec".to_owned(),
                tier: RiskTier::Tier3Privileged,
                summary: "rm -rf build".to_owned(),
                reasons: vec!["destructive".to_owned()],
            }),
            created_ms: 0,
        }
    }

    fn sample_review(prompt_id: &str, preview: &str) -> PendingInteractionInfo {
        PendingInteractionInfo {
            prompt_id: prompt_id.to_owned(),
            session_id: "sess1".to_owned(),
            request: InteractionKind::ArtifactReview {
                path: PathBuf::from("plan.md"),
                metadata: ArtifactMetadata {
                    name: "plan.md".to_owned(),
                    summary: "Implementation plan".to_owned(),
                    user_facing: true,
                    request_feedback: true,
                    created_ms: 1,
                    updated_ms: 2,
                },
                content_preview: preview.to_owned(),
            },
            created_ms: 0,
        }
    }

    #[test]
    fn composer_ignores_key_releases() {
        let mut app = TuiApp::new("LOCAL");
        for c in "/research compare trials".chars() {
            for kind in [KeyEventKind::Press, KeyEventKind::Release] {
                app.handle_key(KeyEvent::new_with_kind(
                    KeyCode::Char(c),
                    KeyModifiers::NONE,
                    kind,
                ));
            }
        }
        assert_eq!(app.composer, "/research compare trials");
        app.handle_key(KeyEvent::new(KeyCode::Home, KeyModifiers::NONE));
        app.handle_key(KeyEvent::new(KeyCode::Char('!'), KeyModifiers::NONE));
        assert_eq!(app.composer, "!/research compare trials");
    }

    #[test]
    fn responsive_layout_and_aux_tabs_adapt_to_width() {
        let mut app = TuiApp::new("LOCAL");
        assert!(!app.effective_show_sidebar(100));
        assert!(app.effective_show_sidebar(120));
        assert!(!app.effective_show_aux(140));
        app.steps.push(PlanStep {
            title: "Read".to_owned(),
            status: "pending".to_owned(),
            target_files: Vec::new(),
        });
        assert!(app.effective_show_aux(140));
        app.last_width = 100;
        app.handle_key(KeyEvent::new(KeyCode::Char('b'), KeyModifiers::CONTROL));
        assert_eq!(app.show_sidebar, Some(true));
        app.handle_key(KeyEvent::new(KeyCode::Char('i'), KeyModifiers::CONTROL));
        assert_eq!(app.show_aux, Some(true));
        assert_eq!(app.aux_tab, AuxTab::Plan);
        app.handle_key(KeyEvent::new(KeyCode::Char('2'), KeyModifiers::ALT));
        assert_eq!(app.aux_tab, AuxTab::Activity);
        app.handle_key(KeyEvent::new(KeyCode::Char('4'), KeyModifiers::ALT));
        assert_eq!(app.aux_tab, AuxTab::Diff);
    }

    #[test]
    fn test_backend_renders_three_panes_and_modals() {
        let mut app = TuiApp::new("LOCAL");
        app.apply_remote_event(RemoteEvent::SessionStarted {
            session_id: "sess1".to_owned(),
            goal: "Build parser".to_owned(),
        });
        app.apply_remote_event(RemoteEvent::Ui {
            session_id: "sess1".to_owned(),
            payload: json!({"kind": "focus_updated", "focus": "Editing parser.rs"}),
        });
        app.apply_remote_event(RemoteEvent::Ui {
            session_id: "sess1".to_owned(),
            payload: json!({
                "kind": "steps_updated",
                "steps": [
                    {"title": "Read file", "status": "done", "target_files": []},
                    {"title": "Patch code", "status": "in_progress", "target_files": []}
                ]
            }),
        });
        app.apply_remote_event(RemoteEvent::Ui {
            session_id: "sess1".to_owned(),
            payload: json!({"kind": "thinking_delta", "phase": "PLAN", "text": "Checking lines"}),
        });
        app.apply_remote_event(RemoteEvent::Ui {
            session_id: "sess1".to_owned(),
            payload: json!({"kind": "content_delta", "phase": "EXEC", "text": "Patched parser.rs"}),
        });

        let backend = TestBackend::new(140, 40);
        let mut term = Terminal::new(backend).expect("term");
        term.draw(|f| draw(f, &app)).expect("draw");
        let buf_text = format!("{:?}", term.backend().buffer());
        assert!(buf_text.contains("DUBU KIMCHI"));
        assert!(buf_text.contains("Editing parser.rs"));
        assert!(buf_text.contains("Patch code"));
        assert!(buf_text.contains("Patched parser.rs"));

        // Verify Tier-3 approval modal renders and resolves via 'y'
        app.apply_remote_event(RemoteEvent::InteractionRequired(sample_approval("prm-1")));
        term.draw(|f| draw(f, &app)).expect("draw modal");
        let modal_buf = format!("{:?}", term.backend().buffer());
        assert!(modal_buf.contains("Approval Required"));
        assert!(modal_buf.contains("rm -rf build"));
        assert!(modal_buf.contains("Tier3Privileged"));

        let act = app.handle_key(KeyEvent::new(KeyCode::Char('y'), KeyModifiers::NONE));
        assert!(matches!(
            act,
            Some(TuiAction::ResolveInteraction {
                response: InteractionResponse::Approval {
                    allow: true,
                    scope: ApprovalScope::Once,
                },
                ..
            })
        ));
    }

    #[test]
    fn approval_scopes_once_session_and_persist_pattern() {
        let mut app = TuiApp::new("LOCAL");
        app.enqueue_interaction(sample_approval("p-session"));
        let act = app.handle_key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::NONE));
        assert!(matches!(
            act,
            Some(TuiAction::ResolveInteraction {
                prompt_id,
                response: InteractionResponse::Approval {
                    allow: true,
                    scope: ApprovalScope::Session,
                },
            }) if prompt_id == "p-session"
        ));

        app.enqueue_interaction(sample_approval("p-persist"));
        app.handle_key(KeyEvent::new(KeyCode::Char('e'), KeyModifiers::NONE));
        app.handle_key(KeyEvent::new(KeyCode::Char('!'), KeyModifiers::NONE));
        let act = app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert!(matches!(
            act,
            Some(TuiAction::ResolveInteraction {
                prompt_id,
                response: InteractionResponse::Approval {
                    allow: true,
                    scope: ApprovalScope::PersistPattern(pat),
                },
            }) if prompt_id == "p-persist" && pat == "rm -rf build!"
        ));
    }

    #[test]
    fn interaction_resolved_dismisses_all_modal_types() {
        let mut app = TuiApp::new("LOCAL");
        app.enqueue_interaction(sample_approval("p-a"));
        assert!(matches!(app.active_modal, ActiveModal::Approval { .. }));
        app.apply_remote_event(RemoteEvent::InteractionResolved {
            prompt_id: "p-a".to_owned(),
        });
        assert!(matches!(app.active_modal, ActiveModal::None));

        app.enqueue_interaction(sample_review("p-r", "preview"));
        assert!(matches!(
            app.active_modal,
            ActiveModal::ArtifactReview { .. }
        ));
        app.apply_remote_event(RemoteEvent::InteractionResolved {
            prompt_id: "p-r".to_owned(),
        });
        assert!(matches!(app.active_modal, ActiveModal::None));

        app.enqueue_interaction(PendingInteractionInfo {
            prompt_id: "p-q".to_owned(),
            session_id: "sess1".to_owned(),
            request: InteractionKind::Questions {
                questions: vec![QuestionSpec {
                    question: "Pick".to_owned(),
                    options: vec!["A".to_owned(), "B".to_owned()],
                    is_multi_select: false,
                }],
            },
            created_ms: 0,
        });
        assert!(matches!(app.active_modal, ActiveModal::Question { .. }));
        app.apply_remote_event(RemoteEvent::InteractionResolved {
            prompt_id: "p-q".to_owned(),
        });
        assert!(matches!(app.active_modal, ActiveModal::None));
    }

    #[test]
    fn ui_events_are_strictly_scoped_by_active_session() {
        let mut app = TuiApp::new("LOCAL");
        // No active session -> ignore stray UI events
        app.apply_remote_event(RemoteEvent::Ui {
            session_id: "other".to_owned(),
            payload: json!({"kind": "content_delta", "text": "leaked"}),
        });
        assert!(app.chat.is_empty());

        app.active_session_id = Some("sess-a".to_owned());
        app.apply_remote_event(RemoteEvent::Ui {
            session_id: "sess-b".to_owned(),
            payload: json!({"kind": "warning", "message": "wrong session"}),
        });
        assert!(app.chat.is_empty());

        app.apply_remote_event(RemoteEvent::Ui {
            session_id: "sess-a".to_owned(),
            payload: json!({"kind": "warning", "message": "Session failed: boom"}),
        });
        assert_eq!(app.chat.len(), 1);
        assert_eq!(app.phase, Phase::Failed);

        app.apply_remote_event(RemoteEvent::Ui {
            session_id: "sess-a".to_owned(),
            payload: json!({
                "kind": "file_diff",
                "path": "src/lib.rs",
                "strategy": "replace",
                "diff": "@@ -1 +1 @@\n-old\n+new"
            }),
        });
        assert_eq!(app.diffs.len(), 1);
        assert_eq!(app.chat.len(), 2);
    }

    #[test]
    fn question_modal_supports_multiselect_custom_toggle_and_esc_cancel() {
        let mut app = TuiApp::new("LOCAL");
        app.enqueue_interaction(PendingInteractionInfo {
            prompt_id: "q-multi".to_owned(),
            session_id: "sess1".to_owned(),
            request: InteractionKind::Questions {
                questions: vec![QuestionSpec {
                    question: "Features?".to_owned(),
                    options: vec!["One".to_owned(), "Two".to_owned(), "Three".to_owned()],
                    is_multi_select: true,
                }],
            },
            created_ms: 0,
        });
        app.handle_key(KeyEvent::new(KeyCode::Char(' '), KeyModifiers::NONE));
        app.handle_key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));
        app.handle_key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));
        app.handle_key(KeyEvent::new(KeyCode::Char(' '), KeyModifiers::NONE));
        // Typing without custom toggle must NOT overwrite selection.
        app.handle_key(KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE));
        let act = app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert!(matches!(
            act,
            Some(TuiAction::ResolveInteraction {
                response: InteractionResponse::Questions { answers },
                ..
            }) if answers.len() == 1 && answers[0].selected == vec!["One".to_owned(), "Three".to_owned()]
        ));

        // Explicit custom toggle via 'o'
        app.enqueue_interaction(PendingInteractionInfo {
            prompt_id: "q-custom".to_owned(),
            session_id: "sess1".to_owned(),
            request: InteractionKind::Questions {
                questions: vec![QuestionSpec {
                    question: "Choice?".to_owned(),
                    options: vec!["Default".to_owned()],
                    is_multi_select: false,
                }],
            },
            created_ms: 0,
        });
        app.handle_key(KeyEvent::new(KeyCode::Char('o'), KeyModifiers::NONE));
        for c in "custom".chars() {
            app.handle_key(KeyEvent::new(KeyCode::Char(c), KeyModifiers::NONE));
        }
        let act = app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert!(matches!(
            act,
            Some(TuiAction::ResolveInteraction {
                response: InteractionResponse::Questions { answers },
                ..
            }) if answers[0].selected == vec!["custom".to_owned()]
        ));

        // Esc cancels
        app.enqueue_interaction(PendingInteractionInfo {
            prompt_id: "q-cancel".to_owned(),
            session_id: "sess1".to_owned(),
            request: InteractionKind::Questions {
                questions: vec![QuestionSpec {
                    question: "Skip?".to_owned(),
                    options: vec!["Yes".to_owned()],
                    is_multi_select: false,
                }],
            },
            created_ms: 0,
        });
        let act = app.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        assert!(matches!(
            act,
            Some(TuiAction::ResolveInteraction {
                response: InteractionResponse::Questions { answers },
                ..
            }) if answers.is_empty()
        ));
    }

    #[test]
    fn artifact_review_esc_does_not_approve_and_renders_preview() {
        let mut app = TuiApp::new("LOCAL");
        app.enqueue_interaction(sample_review("ar-1", "# Heading\nBody line 1\nBody line 2"));
        let backend = TestBackend::new(100, 30);
        let mut term = Terminal::new(backend).expect("term");
        term.draw(|f| draw(f, &app)).expect("draw");
        let buf = format!("{:?}", term.backend().buffer());
        assert!(buf.contains("# Heading"));

        let act = app.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        assert!(matches!(
            act,
            Some(TuiAction::ResolveInteraction {
                prompt_id,
                response: InteractionResponse::ArtifactReview {
                    proceed: false,
                    feedback: Some(_),
                },
            }) if prompt_id == "ar-1"
        ));
    }

    #[test]
    fn scroll_clamps_downward_and_reenables_auto_scroll_at_bottom() {
        let mut app = TuiApp::new("LOCAL");
        app.last_width = 60;
        app.last_height = 18;
        app.show_sidebar = Some(false);
        app.show_aux = Some(false);
        app.chat.push(ChatItem::new(
            ChatItemKind::Assistant,
            "Assistant".to_owned(),
            "word ".repeat(300),
        ));
        let max = app.max_chat_scroll();
        assert!(max > 0);
        app.scroll_chat_up(3);
        assert!(!app.auto_scroll);
        assert_eq!(app.chat_scroll, max - 3);
        app.scroll_chat_down(50);
        assert!(app.auto_scroll);
        assert_eq!(app.chat_scroll, max);
    }

    #[test]
    fn prompt_history_multiline_and_readline_keys() {
        let mut app = TuiApp::new("LOCAL");
        app.handle_paste("line one");
        app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::ALT));
        app.handle_paste("line two");
        assert_eq!(app.composer, "line one\nline two");
        assert!(app.composer_box_height(80) >= 4);

        app.handle_key(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::CONTROL));
        app.handle_key(KeyEvent::new(KeyCode::Char('e'), KeyModifiers::CONTROL));
        app.handle_key(KeyEvent::new(KeyCode::Char('w'), KeyModifiers::CONTROL));
        assert_eq!(app.composer, "line one\nline ");

        let act = app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert!(matches!(act, Some(TuiAction::SendPrompt { .. })));
        assert!(app.composer.is_empty());

        app.handle_key(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE));
        assert_eq!(app.composer, "line one\nline");
    }

    #[test]
    fn slash_and_file_autocomplete_and_palette() {
        let mut app = TuiApp::new("LOCAL");
        app.workspace_files_cache = vec![
            "crates/dubu-kimchi-cli/src/tui/app.rs".to_owned(),
            "README.md".to_owned(),
        ];
        app.handle_paste("/dif");
        let cmd_items = app.completion_items();
        assert!(cmd_items.iter().any(|c| c.insert_text == "/diff"));
        app.handle_key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE));
        assert_eq!(app.composer, "/diff ");

        app.handle_paste("@app");
        let file_items = app.completion_items();
        assert!(file_items[0].insert_text.contains("app.rs"));
        assert_eq!(app.take_file_query(), Some("app".to_owned()));
        app.handle_key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE));
        assert!(
            app.composer
                .contains("@crates/dubu-kimchi-cli/src/tui/app.rs ")
        );

        app.handle_key(KeyEvent::new(KeyCode::Char('k'), KeyModifiers::CONTROL));
        assert!(matches!(
            app.active_modal,
            ActiveModal::CommandPalette { .. }
        ));
        app.handle_paste("diff");
        let items = app.palette_items("diff");
        assert!(!items.is_empty());
        app.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        assert!(matches!(app.active_modal, ActiveModal::None));
    }

    #[test]
    fn ctrl_n_resets_all_session_state_cleanly() {
        let mut app = TuiApp::new("LOCAL");
        app.active_session_id = Some("old".to_owned());
        app.phase = Phase::Exec;
        app.is_running = true;
        app.selected_task_idx = 2;
        app.selected_artifact_idx = 3;
        app.artifact_preview = "old preview".to_owned();
        app.stats.turns = 9;
        app.diffs.push(FileDiffEntry {
            path: "a.rs".to_owned(),
            strategy: "edit".to_owned(),
            diff: "+x".to_owned(),
        });
        app.steps.push(PlanStep {
            title: "s".to_owned(),
            status: "done".to_owned(),
            target_files: vec![],
        });

        let act = app.handle_key(KeyEvent::new(KeyCode::Char('n'), KeyModifiers::CONTROL));
        assert!(matches!(act, Some(TuiAction::NewSession)));
        assert!(app.active_session_id.is_none());
        assert_eq!(app.phase, Phase::Plan);
        assert!(!app.is_running);
        assert!(app.steps.is_empty());
        assert!(app.tasks.is_empty());
        assert!(app.subagents.is_empty());
        assert!(app.board.is_empty());
        assert!(app.artifacts.is_empty());
        assert!(app.diffs.is_empty());
        assert!(app.artifact_preview.is_empty());
        assert_eq!(app.stats.turns, 0);
        assert_eq!(app.selected_task_idx, 0);
        assert_eq!(app.selected_artifact_idx, 0);
    }

    #[test]
    fn tui_slash_compact_and_compaction_event_render_cleanly() {
        let mut app = TuiApp::new("LOCAL");
        app.active_session_id = Some("sess-cmp".to_owned());
        app.composer = "/compact --deterministic focus tests".to_owned();
        let act = app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert!(matches!(
            act,
            Some(TuiAction::CompactSession {
                session_id,
                instructions: Some(inst),
                deterministic: true,
            }) if session_id == "sess-cmp" && inst == "focus tests"
        ));

        app.apply_remote_event(RemoteEvent::Ui {
            session_id: "sess-cmp".to_owned(),
            payload: json!({
                "kind": "compaction",
                "data": {
                    "epoch": 2,
                    "strategy": "llm_checkpoint",
                    "estimated_tokens_before": 9000,
                    "estimated_tokens_after": 1800,
                    "masked_turns": 3,
                    "folded_turns": 6
                }
            }),
        });
        assert_eq!(app.stats.compactions, 1);
        let backend = TestBackend::new(120, 30);
        let mut term = Terminal::new(backend).expect("term");
        term.draw(|f| draw(f, &app)).expect("draw");
        let buf_text = format!("{:?}", term.backend().buffer());
        assert!(buf_text.contains("Context Compacted"));
        assert!(buf_text.contains("9000 -> 1800"));
    }

    #[test]
    fn help_and_effort_bindings_free_backspace_and_eol() {
        let mut app = TuiApp::new("LOCAL");
        // Ctrl+H no longer opens Help
        app.handle_key(KeyEvent::new(KeyCode::Char('h'), KeyModifiers::CONTROL));
        assert!(matches!(app.active_modal, ActiveModal::None));
        // Alt+E cycles thinking effort; Ctrl+E moves to end-of-line
        let eff = app.handle_key(KeyEvent::new(KeyCode::Char('e'), KeyModifiers::ALT));
        assert!(matches!(eff, Some(TuiAction::CycleThinking)));
        app.handle_paste("abc");
        app.handle_key(KeyEvent::new(KeyCode::Home, KeyModifiers::NONE));
        app.handle_key(KeyEvent::new(KeyCode::Char('e'), KeyModifiers::CONTROL));
        assert_eq!(app.composer_cursor, 3);
        // F1 opens Help
        app.handle_key(KeyEvent::new(KeyCode::F(1), KeyModifiers::NONE));
        assert!(matches!(app.active_modal, ActiveModal::Help));
    }
}
