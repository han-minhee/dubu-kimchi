use std::collections::VecDeque;

use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use dubu_kimchi_core::config::{PermissionMode, ThinkingEffort};
use dubu_kimchi_core::orchestrator::trace::TraceStats;
use dubu_kimchi_core::runtime::artifacts::SessionSummary;
use dubu_kimchi_core::runtime::interaction::{
    InteractionKind, InteractionResponse, PendingInteractionInfo,
};
use dubu_kimchi_core::runtime::subagents::{SubagentInfo, SwarmBoardEntry};
use dubu_kimchi_core::runtime::tasks::BackgroundTaskInfo;
use dubu_kimchi_core::types::{Phase, PlanStep, QuestionAnswer};
use dubu_kimchi_web::protocol::{ArtifactEntry, RemoteEvent, ServerStatus, SessionDetail};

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
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuxTab {
    Plan,
    Activity,
    Stats,
}

impl AuxTab {
    pub const ALL: [Self; 3] = [Self::Plan, Self::Activity, Self::Stats];

    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Plan => "1:Plan",
            Self::Activity => "2:Activity",
            Self::Stats => "3:Stats",
        }
    }

    #[must_use]
    pub fn index(self) -> usize {
        match self {
            Self::Plan => 0,
            Self::Activity => 1,
            Self::Stats => 2,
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
    PhaseDivider,
    System,
}

#[derive(Debug, Clone)]
pub struct ChatItem {
    pub kind: ChatItemKind,
    pub header: String,
    pub body: String,
}

#[derive(Debug, Clone)]
pub enum ActiveModal {
    None,
    Approval(PendingInteractionInfo),
    Question {
        info: PendingInteractionInfo,
        question_idx: usize,
        option_idx: usize,
        custom_input: String,
        collected: Vec<QuestionAnswer>,
    },
    ArtifactReview {
        info: PendingInteractionInfo,
        feedback_input: String,
    },
    Help,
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
    },
    CompactSession {
        session_id: String,
        instructions: Option<String>,
        deterministic: bool,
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

pub struct TuiApp {
    pub mode_label: String,
    pub connected: bool,
    pub focus_pane: PaneFocus,
    pub aux_tab: AuxTab,
    pub show_sidebar: Option<bool>,
    pub show_aux: Option<bool>,
    pub last_width: u16,
    pub show_thinking: bool,
    pub plan_only: bool,
    pub status: Option<ServerStatus>,
    pub sessions: Vec<SessionSummary>,
    pub selected_session_idx: usize,
    pub active_session_id: Option<String>,
    pub phase: Phase,
    pub live_focus: Option<String>,
    pub active_model: String,
    pub thinking_effort: ThinkingEffort,
    pub permission_mode: PermissionMode,
    pub chat: Vec<ChatItem>,
    pub chat_scroll: u16,
    pub auto_scroll: bool,
    pub composer: String,
    pub composer_cursor: usize,
    pub steps: Vec<PlanStep>,
    pub tasks: Vec<BackgroundTaskInfo>,
    pub selected_task_idx: usize,
    pub subagents: Vec<SubagentInfo>,
    pub board: Vec<SwarmBoardEntry>,
    pub artifacts: Vec<ArtifactEntry>,
    pub selected_artifact_idx: usize,
    pub artifact_preview: String,
    pub stats: TraceStats,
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
            show_thinking: true,
            plan_only: false,
            status: None,
            sessions: Vec::new(),
            selected_session_idx: 0,
            active_session_id: None,
            phase: Phase::Plan,
            live_focus: None,
            active_model: "-".to_owned(),
            thinking_effort: ThinkingEffort::High,
            permission_mode: PermissionMode::Workspace,
            chat: Vec::new(),
            chat_scroll: 0,
            auto_scroll: true,
            composer: String::new(),
            composer_cursor: 0,
            steps: Vec::new(),
            tasks: Vec::new(),
            selected_task_idx: 0,
            subagents: Vec::new(),
            board: Vec::new(),
            artifacts: Vec::new(),
            selected_artifact_idx: 0,
            artifact_preview: String::new(),
            stats: TraceStats::default(),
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
            || !self.board.is_empty();
        self.show_aux.unwrap_or(width >= 120 && has_content)
    }

    #[must_use]
    pub fn composer_cursor_byte(&self) -> usize {
        char_to_byte_idx(&self.composer, self.composer_cursor)
    }

    pub fn handle_mouse(&mut self, mouse: crossterm::event::MouseEvent) {
        use crossterm::event::MouseEventKind;
        match mouse.kind {
            MouseEventKind::ScrollUp => {
                self.auto_scroll = false;
                self.chat_scroll = self.chat_scroll.saturating_sub(3);
            }
            MouseEventKind::ScrollDown => {
                self.chat_scroll = self.chat_scroll.saturating_add(3);
            }
            _ => {}
        }
    }

    pub fn apply_status(&mut self, status: ServerStatus) {
        self.active_model = status.planner_model.clone();
        self.thinking_effort = status.thinking_effort;
        self.permission_mode = status.permission_mode;
        self.status = Some(status);
    }

    pub fn apply_session_detail(&mut self, detail: SessionDetail) {
        self.active_session_id = Some(detail.snapshot.session_id.clone());
        self.phase = detail.snapshot.phase;
        self.live_focus = detail.snapshot.focus.clone();
        self.steps = detail.snapshot.steps;
        self.tasks = detail.tasks;
        self.subagents = detail.subagents;
        self.board = detail.board;
        self.artifacts = detail.artifacts;

        self.chat.clear();
        if let Some(research) = &detail.snapshot.research {
            self.show_research(research);
        }
        for t in detail.snapshot.turns {
            if t.message.role == "system" || t.message.content.starts_with("<runtime_state>") {
                continue;
            }
            match t.message.role.as_str() {
                "user" => self.chat.push(ChatItem {
                    kind: ChatItemKind::User,
                    header: "User".to_owned(),
                    body: t.message.content,
                }),
                "tool" => self.chat.push(ChatItem {
                    kind: ChatItemKind::ToolResult {
                        is_error: t.is_error,
                    },
                    header: format!(
                        "{} {}",
                        t.tool_name.as_deref().unwrap_or("tool"),
                        if t.is_error { "ERR" } else { "OK" }
                    ),
                    body: t.message.content,
                }),
                _ => self.chat.push(ChatItem {
                    kind: ChatItemKind::Assistant,
                    header: "Assistant".to_owned(),
                    body: t.message.content,
                }),
            }
        }
        self.auto_scroll = true;
    }

    fn show_research(&mut self, r: &dubu_kimchi_core::research::ResearchState) {
        self.live_focus = Some(format!("{} · {} pages", r.activity, r.sources.len()));
        self.phase = match r.status.as_str() {
            "complete" => Phase::Done,
            "failed" | "stopped" => Phase::Failed,
            "review" | "planning" => Phase::Plan,
            _ => Phase::Exec,
        };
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
        let card = ChatItem {
            kind: ChatItemKind::Assistant,
            header: "Deep Research".into(),
            body,
        };
        if let Some(last) = self.chat.last_mut().filter(|c| c.header == "Deep Research") {
            *last = card;
        } else {
            self.chat.push(card);
        }
        self.auto_scroll = true;
    }

    pub fn apply_remote_event(&mut self, ev: RemoteEvent) {
        match ev {
            RemoteEvent::SessionStarted { session_id, goal } => {
                if self.active_session_id.is_none() {
                    self.active_session_id = Some(session_id);
                }
                self.live_focus = Some(goal);
            }
            RemoteEvent::InteractionRequired(info) => {
                self.pending_interactions.push_back(info);
                self.advance_modal();
            }
            RemoteEvent::InteractionResolved { prompt_id } => {
                if matches!(&self.active_modal,ActiveModal::Question { info,.. } if info.prompt_id==prompt_id)
                {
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
            RemoteEvent::Ui {
                session_id,
                payload,
            } => {
                if let Some(ref active) = self.active_session_id
                    && active != &session_id
                {
                    return;
                }
                let kind = payload["kind"].as_str().unwrap_or_default();
                match kind {
                    "research" => {
                        if let Ok(r) = serde_json::from_value(payload["data"].clone()) {
                            self.show_research(&r);
                        }
                    }
                    "thinking_delta" => {
                        let txt = payload["text"].as_str().unwrap_or_default();
                        if let Some(last) = self.chat.last_mut()
                            && matches!(last.kind, ChatItemKind::Thinking)
                        {
                            last.body.push_str(txt);
                        } else {
                            self.chat.push(ChatItem {
                                kind: ChatItemKind::Thinking,
                                header: "Thinking".to_owned(),
                                body: txt.to_owned(),
                            });
                        }
                    }
                    "content_delta" => {
                        let txt = payload["text"].as_str().unwrap_or_default();
                        if let Some(last) = self.chat.last_mut()
                            && matches!(last.kind, ChatItemKind::Assistant)
                        {
                            last.body.push_str(txt);
                        } else {
                            self.chat.push(ChatItem {
                                kind: ChatItemKind::Assistant,
                                header: "Assistant".to_owned(),
                                body: txt.to_owned(),
                            });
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
                        self.chat.push(ChatItem {
                            kind: ChatItemKind::PhaseDivider,
                            header: format!(
                                "{} -> {} | {} | swap={}ms",
                                payload["from"].as_str().unwrap_or(""),
                                to,
                                self.active_model,
                                payload["swap_ms"].as_u64().unwrap_or(0)
                            ),
                            body: payload["reason"].as_str().unwrap_or_default().to_owned(),
                        });
                    }
                    "tool_call" => {
                        self.chat.push(ChatItem {
                            kind: ChatItemKind::ToolCall,
                            header: format!("tool:call {}", payload["name"].as_str().unwrap_or("")),
                            body: payload["arguments"].to_string(),
                        });
                    }
                    "tool_result" => {
                        let is_err = payload["is_error"].as_bool().unwrap_or(false);
                        self.chat.push(ChatItem {
                            kind: ChatItemKind::ToolResult { is_error: is_err },
                            header: format!(
                                "tool:{} {}",
                                if is_err { "ERR" } else { "OK" },
                                payload["name"].as_str().unwrap_or("")
                            ),
                            body: payload["summary"].as_str().unwrap_or_default().to_owned(),
                        });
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
                        self.chat.push(ChatItem {
                            kind: ChatItemKind::System,
                            header: format!(
                                "System ({})",
                                payload["sender"].as_str().unwrap_or("system")
                            ),
                            body: payload["title"].as_str().unwrap_or_default().to_owned(),
                        });
                    }
                    "plan_review_due" => {
                        self.chat.push(ChatItem {
                            kind: ChatItemKind::System,
                            header: "Plan Review Due".to_owned(),
                            body: format!(
                                "Triggered after {} execution invocations.",
                                payload["invocations"].as_u64().unwrap_or(0)
                            ),
                        });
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
                        self.chat.push(ChatItem {
                            kind: ChatItemKind::System,
                            header: format!("Context Compacted (epoch {epoch}, {strategy})"),
                            body: format!(
                                "tokens: {before} -> {after} | masked={masked} folded={folded}"
                            ),
                        });
                    }
                    "done" => {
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
                            self.chat.push(ChatItem {
                                kind: ChatItemKind::PhaseDivider,
                                header: format!("Done [{fp}]"),
                                body: out["summary"].as_str().unwrap_or_default().to_owned(),
                            });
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
            InteractionKind::Approval(_) => ActiveModal::Approval(next),
            InteractionKind::Questions { .. } => ActiveModal::Question {
                info: next,
                question_idx: 0,
                option_idx: 0,
                custom_input: String::new(),
                collected: Vec::new(),
            },
            InteractionKind::ArtifactReview { .. } => ActiveModal::ArtifactReview {
                info: next,
                feedback_input: String::new(),
            },
        };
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

        // Modal key handling takes precedence.
        match &mut self.active_modal {
            ActiveModal::Help => {
                if matches!(key.code, KeyCode::Esc | KeyCode::Enter | KeyCode::F(1)) {
                    self.active_modal = ActiveModal::None;
                }
                return None;
            }
            ActiveModal::Approval(info) => {
                let pid = info.prompt_id.clone();
                return match key.code {
                    KeyCode::Char('y' | 'Y') => {
                        self.active_modal = ActiveModal::None;
                        self.advance_modal();
                        Some(TuiAction::ResolveInteraction {
                            prompt_id: pid,
                            response: InteractionResponse::Approval { allow: true },
                        })
                    }
                    KeyCode::Char('n' | 'N') | KeyCode::Esc => {
                        self.active_modal = ActiveModal::None;
                        self.advance_modal();
                        Some(TuiAction::ResolveInteraction {
                            prompt_id: pid,
                            response: InteractionResponse::Approval { allow: false },
                        })
                    }
                    _ => None,
                };
            }
            ActiveModal::ArtifactReview {
                info,
                feedback_input,
            } => {
                let pid = info.prompt_id.clone();
                match key.code {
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
                                proceed: true,
                                feedback: None,
                            },
                        });
                    }
                    KeyCode::Backspace => {
                        feedback_input.pop();
                    }
                    KeyCode::Char(c) => {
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
                custom_input,
                collected,
            } => {
                if let InteractionKind::Questions { questions } = &info.request
                    && let Some(q) = questions.get(*question_idx)
                {
                    match key.code {
                        KeyCode::Up => {
                            *option_idx = option_idx.saturating_sub(1);
                        }
                        KeyCode::Down => {
                            if *option_idx + 1 < q.options.len() {
                                *option_idx += 1;
                            }
                        }
                        KeyCode::Backspace => {
                            custom_input.pop();
                        }
                        KeyCode::Char(c) => {
                            custom_input.push(c);
                        }
                        KeyCode::Enter => {
                            let selected = if !custom_input.trim().is_empty() {
                                vec![custom_input.trim().to_owned()]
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
            KeyCode::Char('h') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.active_modal = ActiveModal::Help;
                return None;
            }
            KeyCode::Char('?') if self.focus_pane != PaneFocus::Composer => {
                self.active_modal = ActiveModal::Help;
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
            KeyCode::Tab => {
                let sb = self.effective_show_sidebar(self.last_width);
                let ax = self.effective_show_aux(self.last_width);
                self.focus_pane = self.focus_pane.next_visible(sb, ax);
                return None;
            }
            KeyCode::Char('n') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.active_session_id = None;
                self.chat.clear();
                self.steps.clear();
                self.live_focus = None;
                return Some(TuiAction::NewSession);
            }
            KeyCode::Char('t') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.show_thinking = !self.show_thinking;
                return None;
            }
            KeyCode::Char('e') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                return Some(TuiAction::CycleThinking);
            }
            KeyCode::Char('p') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                return Some(TuiAction::CyclePermissionMode);
            }
            KeyCode::PageUp => {
                self.auto_scroll = false;
                self.chat_scroll = self.chat_scroll.saturating_sub(5);
                return None;
            }
            KeyCode::PageDown => {
                self.chat_scroll = self.chat_scroll.saturating_add(5);
                return None;
            }
            _ => {}
        }

        match self.focus_pane {
            PaneFocus::Composer => match key.code {
                KeyCode::Char('u') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                    self.composer.clear();
                    self.composer_cursor = 0;
                }
                KeyCode::Left => {
                    self.composer_cursor = self.composer_cursor.saturating_sub(1);
                }
                KeyCode::Right => {
                    let len = self.composer.chars().count();
                    self.composer_cursor = (self.composer_cursor + 1).min(len);
                }
                KeyCode::Home => {
                    self.composer_cursor = 0;
                }
                KeyCode::End => {
                    self.composer_cursor = self.composer.chars().count();
                }
                KeyCode::Delete => {
                    let len = self.composer.chars().count();
                    if self.composer_cursor < len {
                        let start = char_to_byte_idx(&self.composer, self.composer_cursor);
                        let end = char_to_byte_idx(&self.composer, self.composer_cursor + 1);
                        self.composer.drain(start..end);
                    }
                }
                KeyCode::Enter => {
                    let prompt = self.composer.trim().to_owned();
                    if prompt.is_empty() {
                        return None;
                    }
                    self.composer.clear();
                    self.composer_cursor = 0;
                    if prompt == "/help" {
                        self.active_modal = ActiveModal::Help;
                        return None;
                    }
                    if prompt == "/new" {
                        self.active_session_id = None;
                        self.chat.clear();
                        self.steps.clear();
                        self.live_focus = None;
                        return Some(TuiAction::NewSession);
                    }
                    if prompt == "/status" {
                        let branch = self.status.as_ref().map_or("-", |s| s.git_branch.as_str());
                        self.chat.push(ChatItem {
                            kind: ChatItemKind::System,
                            header: "Status".to_owned(),
                            body: format!(
                                "model={} think={} mode={:?} branch={} session={}",
                                self.active_model,
                                self.thinking_effort.as_str(),
                                self.permission_mode,
                                branch,
                                self.active_session_id.as_deref().unwrap_or("-")
                            ),
                        });
                        self.auto_scroll = true;
                        return None;
                    }
                    if let Some(arg) = prompt.strip_prefix("/thinking ") {
                        if let Some(eff) = ThinkingEffort::parse(arg) {
                            return Some(TuiAction::SetThinking(eff));
                        }
                        self.chat.push(ChatItem {
                            kind: ChatItemKind::System,
                            header: "Thinking".to_owned(),
                            body: format!("Unknown level '{arg}' (off|low|medium|high|xhigh)."),
                        });
                        self.auto_scroll = true;
                        return None;
                    }
                    if let Some(arg) = prompt.strip_prefix("/mode ") {
                        if let Some(m) = PermissionMode::parse(arg) {
                            return Some(TuiAction::SetPermissionMode(m));
                        }
                        self.chat.push(ChatItem {
                            kind: ChatItemKind::System,
                            header: "Mode".to_owned(),
                            body: format!("Unknown mode '{arg}' (safe|workspace|headless)."),
                        });
                        self.auto_scroll = true;
                        return None;
                    }
                    if let Some((instructions, deterministic)) =
                        crate::parse_compact_command(&prompt)
                    {
                        let Some(ref sid) = self.active_session_id else {
                            self.chat.push(ChatItem {
                                kind: ChatItemKind::System,
                                header: "Compact".to_owned(),
                                body: "No active session to compact yet.".to_owned(),
                            });
                            self.auto_scroll = true;
                            return None;
                        };
                        return Some(TuiAction::CompactSession {
                            session_id: sid.clone(),
                            instructions,
                            deterministic,
                        });
                    }
                    self.chat.push(ChatItem {
                        kind: ChatItemKind::User,
                        header: "User".to_owned(),
                        body: prompt.clone(),
                    });
                    self.auto_scroll = true;
                    return Some(TuiAction::SendPrompt {
                        session_id: self.active_session_id.clone(),
                        prompt,
                        plan_only: self.plan_only,
                    });
                }
                KeyCode::Backspace => {
                    if self.composer_cursor > 0 {
                        let start = char_to_byte_idx(&self.composer, self.composer_cursor - 1);
                        let end = char_to_byte_idx(&self.composer, self.composer_cursor);
                        self.composer.drain(start..end);
                        self.composer_cursor -= 1;
                    }
                }
                KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                    let byte_idx = char_to_byte_idx(&self.composer, self.composer_cursor);
                    self.composer.insert(byte_idx, c);
                    self.composer_cursor += 1;
                }
                _ => {}
            },
            PaneFocus::Sidebar => match key.code {
                KeyCode::Up => {
                    self.selected_session_idx = self.selected_session_idx.saturating_sub(1);
                }
                KeyCode::Down => {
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
                KeyCode::Up => match self.aux_tab {
                    AuxTab::Activity => {
                        self.selected_task_idx = self.selected_task_idx.saturating_sub(1);
                    }
                    AuxTab::Plan => {
                        self.selected_artifact_idx = self.selected_artifact_idx.saturating_sub(1);
                    }
                    AuxTab::Stats => {}
                },
                KeyCode::Down => match self.aux_tab {
                    AuxTab::Activity if self.selected_task_idx + 1 < self.tasks.len() => {
                        self.selected_task_idx += 1;
                    }
                    AuxTab::Plan if self.selected_artifact_idx + 1 < self.artifacts.len() => {
                        self.selected_artifact_idx += 1;
                    }
                    _ => {}
                },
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
                        return Some(TuiAction::LoadArtifact {
                            session_id: sid.clone(),
                            name: a.name.clone(),
                        });
                    }
                }
                _ => {}
            },
            PaneFocus::Chat => match key.code {
                KeyCode::Up => {
                    self.auto_scroll = false;
                    self.chat_scroll = self.chat_scroll.saturating_sub(1);
                }
                KeyCode::Down => {
                    self.chat_scroll = self.chat_scroll.saturating_add(1);
                }
                _ => {}
            },
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use dubu_kimchi_core::runtime::interaction::InteractionKind;
    use dubu_kimchi_core::sandbox::policy::ApprovalRequest;
    use dubu_kimchi_core::types::RiskTier;
    use ratatui::{Terminal, backend::TestBackend};
    use serde_json::json;

    use super::*;
    use crate::tui::ui::draw;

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
        app.apply_remote_event(RemoteEvent::InteractionRequired(PendingInteractionInfo {
            prompt_id: "prm-1".to_owned(),
            session_id: "sess1".to_owned(),
            request: InteractionKind::Approval(ApprovalRequest {
                tool_name: "shell_exec".to_owned(),
                tier: RiskTier::Tier3Privileged,
                summary: "rm -rf build".to_owned(),
                reasons: vec!["destructive".to_owned()],
            }),
            created_ms: 0,
        }));
        term.draw(|f| draw(f, &app)).expect("draw modal");
        let modal_buf = format!("{:?}", term.backend().buffer());
        assert!(modal_buf.contains("Approval Required"));
        assert!(modal_buf.contains("rm -rf build"));

        let act = app.handle_key(KeyEvent::new(KeyCode::Char('y'), KeyModifiers::NONE));
        assert!(matches!(
            act,
            Some(TuiAction::ResolveInteraction {
                response: InteractionResponse::Approval { allow: true },
                ..
            })
        ));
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
}
