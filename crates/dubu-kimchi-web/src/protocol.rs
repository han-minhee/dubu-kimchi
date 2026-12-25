use std::path::PathBuf;

use dubu_kimchi_core::config::{BackendKind, PermissionMode, ServingTopology, ThinkingEffort};
use dubu_kimchi_core::context::epoch::CompactionReport;
use dubu_kimchi_core::llm::client::StreamDelta;
use dubu_kimchi_core::orchestrator::state::UiEvent;
pub use dubu_kimchi_core::orchestrator::trace::TraceStats;
use dubu_kimchi_core::runtime::artifacts::{SessionSnapshot, SessionSummary};
pub use dubu_kimchi_core::runtime::checkpoints::{CheckpointEntry, RewindMode};
use dubu_kimchi_core::runtime::interaction::PendingInteractionInfo;
use dubu_kimchi_core::runtime::subagents::{SubagentInfo, SwarmBoardEntry};
use dubu_kimchi_core::runtime::tasks::BackgroundTaskInfo;
pub use dubu_kimchi_core::sandbox::policy::ApprovalScope;
pub use dubu_kimchi_core::tools::commands::{CommandSource, CommandSpec};
use dubu_kimchi_core::tools::registry::SwarmTaskInput;
use dubu_kimchi_core::types::{ArtifactMetadata, Phase};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum RemoteEvent {
    SessionStarted {
        session_id: String,
        goal: String,
    },
    Ui {
        session_id: String,
        payload: Value,
    },
    InteractionRequired(PendingInteractionInfo),
    InteractionResolved {
        prompt_id: String,
    },
    SettingsUpdated {
        thinking_effort: ThinkingEffort,
        permission_mode: PermissionMode,
    },
    AuxUpdated {
        session_id: String,
        #[serde(default)]
        tasks: Vec<BackgroundTaskInfo>,
        #[serde(default)]
        subagents: Vec<SubagentInfo>,
        #[serde(default)]
        board: Vec<SwarmBoardEntry>,
        #[serde(default)]
        artifacts: Vec<ArtifactEntry>,
        #[serde(default)]
        stats: Option<TraceStats>,
        #[serde(default)]
        dirty_files: Option<Vec<String>>,
        #[serde(default)]
        active_sessions: Vec<String>,
    },
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionMode {
    #[default]
    Coding,
    Research,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StartSessionReq {
    #[serde(default)]
    pub mode: SessionMode,
    #[serde(default)]
    pub review_plan: bool,
    pub prompt: String,
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub plan_only: bool,
    #[serde(default)]
    pub start_phase: Option<Phase>,
    #[serde(default)]
    pub images: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PromptReq {
    pub prompt: String,
    #[serde(default)]
    pub images: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactSessionReq {
    #[serde(default)]
    pub instructions: Option<String>,
    #[serde(default)]
    pub deterministic: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactSessionResp {
    pub session_id: String,
    pub report: Option<CompactionReport>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CancelSessionResp {
    pub session_id: String,
    pub cancelled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UndoSessionReq {
    #[serde(default = "default_rewind_mode")]
    pub mode: RewindMode,
    #[serde(default)]
    pub checkpoint_id: Option<usize>,
}

impl Default for UndoSessionReq {
    fn default() -> Self {
        Self {
            mode: RewindMode::Both,
            checkpoint_id: None,
        }
    }
}

fn default_rewind_mode() -> RewindMode {
    RewindMode::Both
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RewindResp {
    pub session_id: String,
    pub restored_files: Vec<String>,
    #[serde(default)]
    pub checkpoint_id: Option<usize>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ForkSessionReq {
    #[serde(default)]
    pub at_turn: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForkSessionResp {
    pub source_session_id: String,
    pub session_id: String,
    #[serde(default)]
    pub forked_from_turn: Option<usize>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DeleteSessionResp {
    pub session_id: String,
    pub deleted: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SessionDiffResp {
    pub session_id: String,
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub staged: bool,
    pub diff: String,
    #[serde(default)]
    pub files: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SessionExportResp {
    pub session_id: String,
    pub format: String,
    pub content: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CommandsListResp {
    pub commands: Vec<CommandSpec>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WorkspaceFilesResp {
    pub files: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SettingsReq {
    #[serde(default)]
    pub thinking_effort: Option<String>,
    #[serde(default)]
    pub permission_mode: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwarmReq {
    pub tasks: Vec<SwarmTaskInput>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoginReq {
    pub token: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerStatus {
    pub version: String,
    pub workdir: PathBuf,
    pub git_branch: String,
    pub dirty_files: Vec<String>,
    pub topology: ServingTopology,
    pub planner_model: String,
    pub planner_backend: BackendKind,
    pub executor_model: String,
    pub executor_backend: BackendKind,
    pub thinking_effort: ThinkingEffort,
    #[serde(default)]
    pub planner_thinking_effort: Option<ThinkingEffort>,
    #[serde(default)]
    pub executor_thinking_effort: Option<ThinkingEffort>,
    pub permission_mode: PermissionMode,
    pub auth_required: bool,
    pub active_sessions: Vec<String>,
    #[serde(default)]
    pub target_context_tokens: usize,
    #[serde(default)]
    pub epoch_compaction_threshold: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionDetail {
    pub snapshot: SessionSnapshot,
    pub tasks: Vec<BackgroundTaskInfo>,
    pub subagents: Vec<SubagentInfo>,
    pub board: Vec<SwarmBoardEntry>,
    pub artifacts: Vec<ArtifactEntry>,
    #[serde(default)]
    pub checkpoints: Vec<CheckpointEntry>,
    #[serde(default)]
    pub stats: Option<TraceStats>,
    #[serde(default)]
    pub estimated_context_tokens: usize,
    #[serde(default)]
    pub target_context_tokens: usize,
    #[serde(default)]
    pub is_running: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactEntry {
    pub name: String,
    pub path: PathBuf,
    pub metadata: ArtifactMetadata,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionsListResp {
    pub sessions: Vec<SessionSummary>,
}

/// Convert an in-process `UiEvent` into a uniform JSON wire payload consumed by Web UI & remote TUI.
#[must_use]
pub fn ui_event_to_json(ev: &UiEvent) -> Value {
    match ev {
        UiEvent::Preflight(r) => json!({"kind": "preflight", "data": r}),
        UiEvent::PhaseTransition {
            from,
            to,
            model,
            thinking,
            swap_ms,
            reason,
        } => json!({
            "kind": "phase_transition",
            "from": from.as_str(),
            "to": to.as_str(),
            "model": model,
            "thinking": thinking,
            "swap_ms": swap_ms,
            "reason": reason,
        }),
        UiEvent::StreamDelta { phase, delta } => match delta {
            StreamDelta::Thinking(t) => {
                json!({"kind": "thinking_delta", "phase": phase.as_str(), "text": t})
            }
            StreamDelta::Content(c) => {
                json!({"kind": "content_delta", "phase": phase.as_str(), "text": c})
            }
        },
        UiEvent::ToolCall {
            phase,
            name,
            arguments,
        } => json!({
            "kind": "tool_call",
            "phase": phase.as_str(),
            "name": name,
            "arguments": arguments,
        }),
        UiEvent::ToolResult {
            phase,
            name,
            is_error,
            summary,
        } => json!({
            "kind": "tool_result",
            "phase": phase.as_str(),
            "name": name,
            "is_error": is_error,
            "summary": summary,
        }),
        UiEvent::FileDiff {
            path,
            strategy,
            diff,
        } => json!({
            "kind": "file_diff",
            "path": path,
            "strategy": strategy,
            "diff": diff,
        }),
        UiEvent::FocusUpdated(focus) => json!({"kind": "focus_updated", "focus": focus}),
        UiEvent::StepsUpdated(steps) => json!({"kind": "steps_updated", "steps": steps}),
        UiEvent::ArtifactWritten { path, metadata } => json!({
            "kind": "artifact_written",
            "path": path,
            "metadata": &**metadata,
        }),
        UiEvent::PlanReviewTriggered { invocations } => {
            json!({"kind": "plan_review_due", "invocations": invocations})
        }
        UiEvent::SystemNotification { sender, title } => {
            json!({"kind": "system_notification", "sender": sender, "title": title})
        }
        UiEvent::SubagentEvent {
            conversation_id,
            role,
            state,
        } => json!({
            "kind": "subagent_event",
            "conversation_id": conversation_id,
            "role": role,
            "state": state,
        }),
        UiEvent::Compaction(c) => json!({"kind": "compaction", "data": c}),
        UiEvent::Warning(w) => json!({"kind": "warning", "message": w}),
        UiEvent::Done(o) => json!({"kind": "done", "outcome": &**o}),
    }
}
