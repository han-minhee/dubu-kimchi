use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::context::sanitize::sanitize_untrusted_text;
use crate::runtime::artifacts::ArtifactStore;
use crate::runtime::interaction::{ArtifactFeedbackDecision, SharedInteraction};
use crate::runtime::messaging::MessageHub;
use crate::runtime::subagents::{InvokeSubagentRequest, SubagentManager, SubagentTypeDef};
use crate::runtime::tasks::{SpawnCommandResult, TaskManager};
use crate::sandbox::os::SandboxedRunner;
use crate::sandbox::policy::{
    ApprovalDecision, ApprovalRequest, SharedApprover, classify_shell_command,
    ensure_within_worktree,
};
use crate::tools::git::{git_diff, git_log, git_status_lines};
use crate::tools::hashline::{
    HashlineEdit, apply_block_edit, apply_full_rewrite, apply_hashline_patch,
};
use crate::tools::lsp::code_diagnostics;
use crate::tools::outline::extract_outline;
use crate::tools::search::{fs_glob, fs_grep, fs_read};
use crate::tools::skills::SkillCatalog;
use crate::types::{
    ArtifactMetadata, Phase, PlanArtifact, PlanStep, QuestionSpec, RiskTier, ToolInvocation,
    ToolSpec,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwarmTaskInput {
    pub id: String,
    pub prompt: String,
    pub output_schema: Value,
}

#[derive(Debug, Clone)]
pub enum ToolControlSignal {
    None,
    SubmitPlan(PlanArtifact),
    ExitPlanMode(PlanArtifact),
    EnterPlanMode(String),
    UpdateSteps(Vec<PlanStep>),
    UpdateFocus(String),
    ArtifactWritten {
        path: PathBuf,
        metadata: ArtifactMetadata,
        feedback: Option<String>,
    },
    EscalateRecover(String),
    TaskComplete(String),
    DispatchSwarm(Vec<SwarmTaskInput>),
    SubmitResults(Value),
    SubagentChanged {
        conversation_id: String,
        role: String,
        state: String,
    },
}

#[derive(Debug, Clone)]
pub struct ToolExecutionResult {
    pub output: String,
    pub target_hint: Option<String>,
    pub is_error: bool,
    pub is_edit_rejection: bool,
    pub is_test_failure: bool,
    pub control: ToolControlSignal,
}

#[must_use]
pub fn builtin_tool_specs() -> Vec<ToolSpec> {
    vec![
        ToolSpec {
            name: "fs_read".to_owned(),
            description: "Read a file slice inside the active worktree with Hashline `line:hash4|` anchors."
                .to_owned(),
            parameters: json!({
                "type": "object",
                "required": ["path"],
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "minimum": 1},
                    "end_line": {"type": "integer", "minimum": 1}
                }
            }),
            risk_tier: RiskTier::Tier1ReadOnly,
            allowed_phases: vec![Phase::Plan, Phase::Exec, Phase::Recover],
        },
        ToolSpec {
            name: "fs_glob".to_owned(),
            description: "Find files matching a glob pattern inside the worktree.".to_owned(),
            parameters: json!({
                "type": "object",
                "required": ["pattern"],
                "properties": {
                    "pattern": {"type": "string"},
                    "max_results": {"type": "integer", "minimum": 1}
                }
            }),
            risk_tier: RiskTier::Tier1ReadOnly,
            allowed_phases: vec![Phase::Plan, Phase::Exec, Phase::Recover],
        },
        ToolSpec {
            name: "fs_grep".to_owned(),
            description: "Search file contents inside the worktree using ripgrep or regex."
                .to_owned(),
            parameters: json!({
                "type": "object",
                "required": ["pattern"],
                "properties": {
                    "pattern": {"type": "string"},
                    "glob": {"type": "string"},
                    "max_matches": {"type": "integer", "minimum": 1}
                }
            }),
            risk_tier: RiskTier::Tier1ReadOnly,
            allowed_phases: vec![Phase::Plan, Phase::Exec, Phase::Recover],
        },
        ToolSpec {
            name: "code_outline".to_owned(),
            description: "Extract structural symbols, line ranges, and block hashes for a file."
                .to_owned(),
            parameters: json!({
                "type": "object",
                "required": ["path"],
                "properties": {
                    "path": {"type": "string"}
                }
            }),
            risk_tier: RiskTier::Tier1ReadOnly,
            allowed_phases: vec![Phase::Plan, Phase::Exec, Phase::Recover],
        },
        ToolSpec {
            name: "code_diagnostics".to_owned(),
            description: "Collect compiler or LSP diagnostics in the active worktree.".to_owned(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string"}
                }
            }),
            risk_tier: RiskTier::Tier1ReadOnly,
            allowed_phases: vec![Phase::Plan, Phase::Exec, Phase::Recover],
        },
        ToolSpec {
            name: "git_status".to_owned(),
            description: "Inspect git working tree status.".to_owned(),
            parameters: json!({"type": "object", "properties": {}}),
            risk_tier: RiskTier::Tier1ReadOnly,
            allowed_phases: vec![Phase::Plan, Phase::Exec, Phase::Recover],
        },
        ToolSpec {
            name: "git_diff".to_owned(),
            description: "Inspect git diff in the active worktree.".to_owned(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "staged": {"type": "boolean"}
                }
            }),
            risk_tier: RiskTier::Tier1ReadOnly,
            allowed_phases: vec![Phase::Plan, Phase::Exec, Phase::Recover],
        },
        ToolSpec {
            name: "git_log".to_owned(),
            description: "Inspect recent git commit history.".to_owned(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "minimum": 1}
                }
            }),
            risk_tier: RiskTier::Tier1ReadOnly,
            allowed_phases: vec![Phase::Plan, Phase::Exec, Phase::Recover],
        },
        ToolSpec {
            name: "skill_load".to_owned(),
            description: "Load the full body of a discovered SKILL.md by name.".to_owned(),
            parameters: json!({
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": {"type": "string"}
                }
            }),
            risk_tier: RiskTier::Tier1ReadOnly,
            allowed_phases: vec![Phase::Plan, Phase::Exec, Phase::Recover],
        },
        ToolSpec {
            name: "plan_submit".to_owned(),
            description: "Submit the structured execution plan and transition PLAN/RECOVER -> EXEC."
                .to_owned(),
            parameters: json!({
                "type": "object",
                "required": ["summary", "steps"],
                "properties": {
                    "goal": {"type": "string"},
                    "summary": {"type": "string"},
                    "steps": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["title", "status"],
                            "properties": {
                                "title": {"type": "string"},
                                "status": {"type": "string"},
                                "target_files": {"type": "array", "items": {"type": "string"}}
                            }
                        }
                    },
                    "replan_conditions": {"type": "array", "items": {"type": "string"}}
                }
            }),
            risk_tier: RiskTier::Tier1ReadOnly,
            allowed_phases: vec![Phase::Plan, Phase::Recover],
        },
        ToolSpec {
            name: "fs_edit".to_owned(),
            description: "Edit or create a file using Hashline `edits`, AdaEdit `block_edit`, or `full_rewrite`. For Hashline anchors, copy only `line:hash4` from `fs_read`."
                .to_owned(),
            parameters: json!({
                "type": "object",
                "required": ["path"],
                "properties": {
                    "path": {"type": "string"},
                    "strategy": {"type": "string", "enum": ["hashline", "block_edit", "full_rewrite"]},
                    "edits": {
                        "type": "array",
                        "items": {
                            "oneOf": [
                                {
                                    "type": "object",
                                    "required": ["op", "start_anchor", "end_anchor", "new_lines"],
                                    "properties": {
                                        "op": {"const": "replace_range"},
                                        "start_anchor": {"type": "string"},
                                        "end_anchor": {"type": "string"},
                                        "new_lines": {"type": "array", "items": {"type": "string"}}
                                    }
                                },
                                {
                                    "type": "object",
                                    "required": ["op", "anchor", "new_lines"],
                                    "properties": {
                                        "op": {"const": "insert_after"},
                                        "anchor": {"type": "string"},
                                        "new_lines": {"type": "array", "items": {"type": "string"}}
                                    }
                                },
                                {
                                    "type": "object",
                                    "required": ["op", "start_anchor", "end_anchor"],
                                    "properties": {
                                        "op": {"const": "delete_range"},
                                        "start_anchor": {"type": "string"},
                                        "end_anchor": {"type": "string"}
                                    }
                                }
                            ]
                        }
                    },
                    "symbol": {"type": "string"},
                    "expected_block_hash": {"type": "string"},
                    "new_block": {"type": "string"},
                    "expected_file_sha256": {"type": "string"},
                    "content": {"type": "string"}
                }
            }),
            risk_tier: RiskTier::Tier2ScopedWrite,
            allowed_phases: vec![Phase::Exec],
        },
        ToolSpec {
            name: "shell_exec".to_owned(),
            description: "Run a shell command inside the OS-sandboxed worktree (supports optional `wait_ms` / `is_daemon` backgrounding).".to_owned(),
            parameters: json!({
                "type": "object",
                "required": ["command"],
                "properties": {
                    "command": {"type": "string"},
                    "timeout_secs": {"type": "integer", "minimum": 1},
                    "wait_ms": {"type": "integer", "minimum": 50, "maximum": 10000},
                    "is_daemon": {"type": "boolean"},
                    "notification_timeout_secs": {"type": "integer", "minimum": 1},
                    "summary": {"type": "string"}
                }
            }),
            risk_tier: RiskTier::Tier2ScopedWrite,
            allowed_phases: vec![Phase::Exec],
        },
        ToolSpec {
            name: "update_steps".to_owned(),
            description: "Replace the live task checklist shown to the user (statuses: pending, in_progress, done, skipped, failed).".to_owned(),
            parameters: json!({
                "type": "object",
                "required": ["steps"],
                "properties": {
                    "steps": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["title", "status"],
                            "properties": {
                                "title": {"type": "string"},
                                "status": {"type": "string", "enum": ["pending", "in_progress", "done", "skipped", "failed"]},
                                "target_files": {"type": "array", "items": {"type": "string"}}
                            }
                        }
                    }
                }
            }),
            risk_tier: RiskTier::Tier1ReadOnly,
            allowed_phases: vec![Phase::Plan, Phase::Exec, Phase::Recover],
        },
        ToolSpec {
            name: "update_focus".to_owned(),
            description: "Update the concise high-level live status phrase shown to the user.".to_owned(),
            parameters: json!({
                "type": "object",
                "required": ["focus"],
                "properties": {
                    "focus": {"type": "string"}
                }
            }),
            risk_tier: RiskTier::Tier1ReadOnly,
            allowed_phases: vec![Phase::Plan, Phase::Exec, Phase::Recover],
        },
        ToolSpec {
            name: "exit_plan_mode".to_owned(),
            description: "Exit PLAN/RECOVER and hand off the finalized plan to EXEC.".to_owned(),
            parameters: json!({
                "type": "object",
                "required": ["plan"],
                "properties": {
                    "plan": {"type": "string"},
                    "goal": {"type": "string"},
                    "steps": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["title", "status"],
                            "properties": {
                                "title": {"type": "string"},
                                "status": {"type": "string"},
                                "target_files": {"type": "array", "items": {"type": "string"}}
                            }
                        }
                    },
                    "replan_conditions": {"type": "array", "items": {"type": "string"}}
                }
            }),
            risk_tier: RiskTier::Tier1ReadOnly,
            allowed_phases: vec![Phase::Plan, Phase::Recover],
        },
        ToolSpec {
            name: "enter_plan_mode".to_owned(),
            description: "Hand back from EXEC to PLAN for design decision or periodic plan review.".to_owned(),
            parameters: json!({
                "type": "object",
                "required": ["reason"],
                "properties": {
                    "reason": {"type": "string"}
                }
            }),
            risk_tier: RiskTier::Tier1ReadOnly,
            allowed_phases: vec![Phase::Exec],
        },
        ToolSpec {
            name: "ask_question".to_owned(),
            description: "Ask the user one or more structured multiple-choice questions and wait for answers.".to_owned(),
            parameters: json!({
                "type": "object",
                "required": ["questions"],
                "properties": {
                    "questions": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["question", "options"],
                            "properties": {
                                "question": {"type": "string"},
                                "options": {"type": "array", "items": {"type": "string"}},
                                "is_multi_select": {"type": "boolean"}
                            }
                        }
                    }
                }
            }),
            risk_tier: RiskTier::Tier1ReadOnly,
            allowed_phases: vec![Phase::Plan, Phase::Exec, Phase::Recover],
        },
        ToolSpec {
            name: "artifact_write".to_owned(),
            description: "Write a Markdown artifact in the session artifacts directory and optionally request user review feedback.".to_owned(),
            parameters: json!({
                "type": "object",
                "required": ["name", "content", "summary"],
                "properties": {
                    "name": {"type": "string"},
                    "content": {"type": "string"},
                    "summary": {"type": "string"},
                    "user_facing": {"type": "boolean"},
                    "request_feedback": {"type": "boolean"}
                }
            }),
            risk_tier: RiskTier::Tier1ReadOnly,
            allowed_phases: vec![Phase::Plan, Phase::Exec, Phase::Recover],
        },
        ToolSpec {
            name: "manage_task".to_owned(),
            description: "List, inspect, send stdin to, or kill background tasks and scheduled jobs.".to_owned(),
            parameters: json!({
                "type": "object",
                "required": ["action"],
                "properties": {
                    "action": {"type": "string", "enum": ["list", "status", "send_input", "kill"]},
                    "task_id": {"type": "string"},
                    "input": {"type": "string"}
                }
            }),
            risk_tier: RiskTier::Tier1ReadOnly,
            allowed_phases: vec![Phase::Plan, Phase::Exec, Phase::Recover],
        },
        ToolSpec {
            name: "schedule".to_owned(),
            description: "Schedule a one-shot timer (with optional early cancellation condition) or a 5-field UTC cron job.".to_owned(),
            parameters: json!({
                "type": "object",
                "required": ["prompt"],
                "properties": {
                    "duration_seconds": {"type": "integer", "minimum": 1},
                    "cron_expression": {"type": "string"},
                    "prompt": {"type": "string"},
                    "timer_condition": {"type": "string"},
                    "max_iterations": {"type": "integer", "minimum": 1},
                    "is_daemon": {"type": "boolean"}
                }
            }),
            risk_tier: RiskTier::Tier1ReadOnly,
            allowed_phases: vec![Phase::Plan, Phase::Exec, Phase::Recover],
        },
        ToolSpec {
            name: "subagent_define".to_owned(),
            description: "Define a reusable custom subagent type.".to_owned(),
            parameters: json!({
                "type": "object",
                "required": ["name", "description", "system_prompt"],
                "properties": {
                    "name": {"type": "string"},
                    "description": {"type": "string"},
                    "system_prompt": {"type": "string"},
                    "enable_write_tools": {"type": "boolean"}
                }
            }),
            risk_tier: RiskTier::Tier1ReadOnly,
            allowed_phases: vec![Phase::Plan, Phase::Exec, Phase::Recover],
        },
        ToolSpec {
            name: "subagent_invoke".to_owned(),
            description: "Launch a persistent background subagent (`research`, `worker`, or custom type) that notifies via MessageHub.".to_owned(),
            parameters: json!({
                "type": "object",
                "required": ["type_name", "role", "prompt"],
                "properties": {
                    "type_name": {"type": "string"},
                    "role": {"type": "string"},
                    "prompt": {"type": "string"},
                    "workspace": {"type": "string", "enum": ["inherit", "worktree", "branch"]}
                }
            }),
            risk_tier: RiskTier::Tier1ReadOnly,
            allowed_phases: vec![Phase::Plan, Phase::Exec, Phase::Recover],
        },
        ToolSpec {
            name: "subagent_message".to_owned(),
            description: "Send a follow-up message to an existing subagent conversationId.".to_owned(),
            parameters: json!({
                "type": "object",
                "required": ["recipient", "message"],
                "properties": {
                    "recipient": {"type": "string"},
                    "message": {"type": "string"}
                }
            }),
            risk_tier: RiskTier::Tier1ReadOnly,
            allowed_phases: vec![Phase::Plan, Phase::Exec, Phase::Recover],
        },
        ToolSpec {
            name: "subagent_manage".to_owned(),
            description: "List active subagents or terminate specific/all subagents.".to_owned(),
            parameters: json!({
                "type": "object",
                "required": ["action"],
                "properties": {
                    "action": {"type": "string", "enum": ["list", "kill", "kill_all"]},
                    "conversation_ids": {"type": "array", "items": {"type": "string"}}
                }
            }),
            risk_tier: RiskTier::Tier1ReadOnly,
            allowed_phases: vec![Phase::Plan, Phase::Exec, Phase::Recover],
        },
        ToolSpec {
            name: "swarm_dispatch".to_owned(),
            description: "Run parallel subtasks in isolated git worktrees with schema-validated results."
                .to_owned(),
            parameters: json!({
                "type": "object",
                "required": ["tasks"],
                "properties": {
                    "tasks": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["id", "prompt", "output_schema"],
                            "properties": {
                                "id": {"type": "string"},
                                "prompt": {"type": "string"},
                                "output_schema": {"type": "object"}
                            }
                        }
                    }
                }
            }),
            risk_tier: RiskTier::Tier2ScopedWrite,
            allowed_phases: vec![Phase::Exec],
        },
        ToolSpec {
            name: "escalate_recover".to_owned(),
            description: "Explicitly escalate execution back to RECOVER mode with a reason."
                .to_owned(),
            parameters: json!({
                "type": "object",
                "required": ["reason"],
                "properties": {
                    "reason": {"type": "string"}
                }
            }),
            risk_tier: RiskTier::Tier1ReadOnly,
            allowed_phases: vec![Phase::Exec],
        },
        ToolSpec {
            name: "task_complete".to_owned(),
            description: "Mark the current task as DONE and present the final summary.".to_owned(),
            parameters: json!({
                "type": "object",
                "required": ["summary"],
                "properties": {
                    "summary": {"type": "string"}
                }
            }),
            risk_tier: RiskTier::Tier1ReadOnly,
            allowed_phases: vec![Phase::Exec],
        },
        ToolSpec {
            name: "submit_results".to_owned(),
            description: "Submit structured JSON results for a swarm subtask.".to_owned(),
            parameters: json!({
                "type": "object",
                "required": ["results"],
                "properties": {
                    "results": {"type": "object"}
                }
            }),
            risk_tier: RiskTier::Tier1ReadOnly,
            allowed_phases: vec![Phase::Exec],
        },
    ]
}

#[must_use]
pub fn tools_for_phase(all: &[ToolSpec], phase: Phase, is_swarm_worker: bool) -> Vec<&ToolSpec> {
    tools_for_phase_filtered(all, phase, is_swarm_worker, false, false)
}

#[must_use]
pub fn tools_for_phase_filtered(
    all: &[ToolSpec],
    phase: Phase,
    is_swarm_worker: bool,
    read_only_only: bool,
    plan_review_due: bool,
) -> Vec<&ToolSpec> {
    if plan_review_due && phase == Phase::Exec {
        return all
            .iter()
            .filter(|t| t.name == "enter_plan_mode" || t.name == "escalate_recover")
            .collect();
    }

    all.iter()
        .filter(|t| {
            if !t.allowed_phases.contains(&phase) {
                return false;
            }
            if read_only_only && t.risk_tier != RiskTier::Tier1ReadOnly {
                return false;
            }
            if is_swarm_worker && (t.name == "swarm_dispatch" || t.name == "task_complete") {
                return false;
            }
            if !is_swarm_worker && t.name == "submit_results" {
                return false;
            }
            true
        })
        .collect()
}

pub struct ToolExecutor {
    pub agent_id: String,
    pub worktree: PathBuf,
    pub specs: Vec<ToolSpec>,
    pub skills: SkillCatalog,
    pub approver: SharedApprover,
    pub interaction: SharedInteraction,
    pub runner: SandboxedRunner,
    pub proxy_url: Option<String>,
    pub lsp_command: Option<Vec<String>>,
    pub max_output_chars: usize,
    pub is_swarm_worker: bool,
    pub read_only_only: bool,
    pub hub: MessageHub,
    pub tasks: TaskManager,
    pub artifacts: ArtifactStore,
    pub subagents: std::sync::Arc<SubagentManager>,
    pub default_wait_ms: Option<u64>,
}

impl ToolExecutor {
    pub async fn execute(
        &self,
        phase: Phase,
        plan_review_due: bool,
        call: &ToolInvocation,
    ) -> ToolExecutionResult {
        let Some(spec) = self.specs.iter().find(|s| s.name == call.name) else {
            return ToolExecutionResult {
                output: format!("Error: unknown tool `{}`", call.name),
                target_hint: None,
                is_error: true,
                is_edit_rejection: false,
                is_test_failure: false,
                control: ToolControlSignal::None,
            };
        };

        let allowed = tools_for_phase_filtered(
            &self.specs,
            phase,
            self.is_swarm_worker,
            self.read_only_only,
            plan_review_due,
        );
        if !allowed.iter().any(|t| t.name == spec.name) {
            return ToolExecutionResult {
                output: format!(
                    "Error: tool `{}` is not permitted in phase {}{}",
                    call.name,
                    phase.as_str(),
                    if plan_review_due {
                        " (plan review due: call enter_plan_mode)"
                    } else {
                        ""
                    }
                ),
                target_hint: None,
                is_error: true,
                is_edit_rejection: false,
                is_test_failure: false,
                control: ToolControlSignal::None,
            };
        }

        match call.name.as_str() {
            "fs_read" => self.exec_fs_read(&call.arguments),
            "fs_glob" => self.exec_fs_glob(&call.arguments),
            "fs_grep" => self.exec_fs_grep(&call.arguments).await,
            "code_outline" => self.exec_code_outline(&call.arguments),
            "code_diagnostics" => self.exec_code_diagnostics(&call.arguments).await,
            "git_status" => self.exec_git_status().await,
            "git_diff" => self.exec_git_diff(&call.arguments).await,
            "git_log" => self.exec_git_log(&call.arguments).await,
            "skill_load" => self.exec_skill_load(&call.arguments),
            "plan_submit" => self.exec_plan_submit(&call.arguments),
            "exit_plan_mode" => self.exec_exit_plan_mode(&call.arguments),
            "enter_plan_mode" => {
                let reason = call.arguments["reason"]
                    .as_str()
                    .unwrap_or("plan review requested")
                    .to_owned();
                ToolExecutionResult {
                    output: format!("Handing back to PLAN mode: {reason}"),
                    target_hint: None,
                    is_error: false,
                    is_edit_rejection: false,
                    is_test_failure: false,
                    control: ToolControlSignal::EnterPlanMode(reason),
                }
            }
            "update_steps" => self.exec_update_steps(&call.arguments),
            "update_focus" => self.exec_update_focus(&call.arguments),
            "ask_question" => self.exec_ask_question(&call.arguments).await,
            "artifact_write" => self.exec_artifact_write(&call.arguments).await,
            "manage_task" => self.exec_manage_task(&call.arguments).await,
            "schedule" => self.exec_schedule(&call.arguments),
            "subagent_define" => self.exec_subagent_define(&call.arguments),
            "subagent_invoke" => self.exec_subagent_invoke(phase, &call.arguments).await,
            "subagent_message" => self.exec_subagent_message(&call.arguments),
            "subagent_manage" => self.exec_subagent_manage(&call.arguments).await,
            "fs_edit" => self.exec_fs_edit(&call.arguments).await,
            "shell_exec" => self.exec_shell_exec(&call.arguments).await,
            "swarm_dispatch" => self.exec_swarm_dispatch(&call.arguments),
            "escalate_recover" => {
                let reason = call.arguments["reason"]
                    .as_str()
                    .unwrap_or("explicit escalation")
                    .to_owned();
                ToolExecutionResult {
                    output: format!("Escalating to RECOVER: {reason}"),
                    target_hint: None,
                    is_error: false,
                    is_edit_rejection: false,
                    is_test_failure: false,
                    control: ToolControlSignal::EscalateRecover(reason),
                }
            }
            "task_complete" => {
                let summary = call.arguments["summary"]
                    .as_str()
                    .unwrap_or("Task completed.")
                    .to_owned();
                ToolExecutionResult {
                    output: summary.clone(),
                    target_hint: None,
                    is_error: false,
                    is_edit_rejection: false,
                    is_test_failure: false,
                    control: ToolControlSignal::TaskComplete(summary),
                }
            }
            "submit_results" => {
                let val = call
                    .arguments
                    .get("results")
                    .cloned()
                    .unwrap_or_else(|| call.arguments.clone());
                ToolExecutionResult {
                    output: "Submitted structured swarm results.".to_owned(),
                    target_hint: None,
                    is_error: false,
                    is_edit_rejection: false,
                    is_test_failure: false,
                    control: ToolControlSignal::SubmitResults(val),
                }
            }
            _ => ToolExecutionResult {
                output: format!("Error: unhandled tool `{}`", call.name),
                target_hint: None,
                is_error: true,
                is_edit_rejection: false,
                is_test_failure: false,
                control: ToolControlSignal::None,
            },
        }
    }

    fn exec_fs_read(&self, args: &Value) -> ToolExecutionResult {
        let Some(path) = args.get("path").and_then(Value::as_str) else {
            return err_res("fs_read requires string `path`", None);
        };
        let start = args
            .get("start_line")
            .and_then(Value::as_u64)
            .map(|n| n as usize);
        let end = args
            .get("end_line")
            .and_then(Value::as_u64)
            .map(|n| n as usize);
        match fs_read(&self.worktree, path, start, end) {
            Ok(res) => {
                let hint = Some(format!("{}:{}-{}", res.path, res.start_line, res.end_line));
                let mut out = format!(
                    "path={} lines={}-{} total={} sha256={}\n",
                    res.path, res.start_line, res.end_line, res.total_lines, res.file_sha256
                );
                if !res.sanitized_findings.is_empty() {
                    out.push_str(&format!("warnings={}\n", res.sanitized_findings.join("; ")));
                }
                out.push_str(&res.content_hashline);
                if !res.content_hashline.ends_with('\n') {
                    out.push('\n');
                }
                ok_res(self.bound_output(out), hint)
            }
            Err(e) => err_res(format!("fs_read error: {e}"), Some(path.to_owned())),
        }
    }

    fn exec_fs_glob(&self, args: &Value) -> ToolExecutionResult {
        let Some(pattern) = args.get("pattern").and_then(Value::as_str) else {
            return err_res("fs_glob requires string `pattern`", None);
        };
        let max = args
            .get("max_results")
            .and_then(Value::as_u64)
            .unwrap_or(200) as usize;
        match fs_glob(&self.worktree, pattern, max) {
            Ok(files) => ok_res(
                self.bound_output(serde_json::to_string(&files).unwrap_or_default()),
                Some(pattern.to_owned()),
            ),
            Err(e) => err_res(format!("fs_glob error: {e}"), Some(pattern.to_owned())),
        }
    }

    async fn exec_fs_grep(&self, args: &Value) -> ToolExecutionResult {
        let Some(pattern) = args.get("pattern").and_then(Value::as_str) else {
            return err_res("fs_grep requires string `pattern`", None);
        };
        let glob = args.get("glob").and_then(Value::as_str);
        let max = args
            .get("max_matches")
            .and_then(Value::as_u64)
            .unwrap_or(100) as usize;
        match fs_grep(&self.worktree, pattern, glob, max).await {
            Ok(matches) => ok_res(
                self.bound_output(serde_json::to_string(&matches).unwrap_or_default()),
                Some(pattern.to_owned()),
            ),
            Err(e) => err_res(format!("fs_grep error: {e}"), Some(pattern.to_owned())),
        }
    }

    fn exec_code_outline(&self, args: &Value) -> ToolExecutionResult {
        let Some(rel_path) = args.get("path").and_then(Value::as_str) else {
            return err_res("code_outline requires string `path`", None);
        };
        let Ok(target) = ensure_within_worktree(&self.worktree, Path::new(rel_path)) else {
            return err_res(
                format!("code_outline error: path `{rel_path}` outside worktree"),
                Some(rel_path.to_owned()),
            );
        };
        match std::fs::read_to_string(&target) {
            Ok(raw) => {
                let clean = sanitize_untrusted_text(&raw).clean;
                let syms = extract_outline(&target, &clean);
                let json_out = serde_json::to_string(&syms).unwrap_or_default();
                let outline_cap = self.max_output_chars.min(4000);
                let bounded = if json_out.len() > outline_cap {
                    let preview: String = syms
                        .iter()
                        .take(80)
                        .map(|s| format!("{}:{} ({}-{})", s.kind, s.name, s.start_line, s.end_line))
                        .collect::<Vec<_>>()
                        .join("\n");
                    format!(
                        "[outline compact: {} symbols total; lines follow]\n{}",
                        syms.len(),
                        preview
                    )
                } else {
                    json_out
                };
                ok_res(bounded, Some(rel_path.to_owned()))
            }
            Err(e) => err_res(
                format!("code_outline error: {e}"),
                Some(rel_path.to_owned()),
            ),
        }
    }

    async fn exec_code_diagnostics(&self, args: &Value) -> ToolExecutionResult {
        let path = args.get("path").and_then(Value::as_str);
        match code_diagnostics(&self.worktree, path, self.lsp_command.as_deref()).await {
            Ok(rep) => ok_res(
                self.bound_output(serde_json::to_string(&rep).unwrap_or_default()),
                path.map(str::to_owned),
            ),
            Err(e) => err_res(
                format!("code_diagnostics error: {e}"),
                path.map(str::to_owned),
            ),
        }
    }

    async fn exec_git_status(&self) -> ToolExecutionResult {
        match git_status_lines(&self.worktree).await {
            Ok(lines) => ok_res(
                if lines.is_empty() {
                    "(clean)".to_owned()
                } else {
                    lines.join("\n")
                },
                None,
            ),
            Err(e) => err_res(format!("git_status error: {e}"), None),
        }
    }

    async fn exec_git_diff(&self, args: &Value) -> ToolExecutionResult {
        let staged = args.get("staged").and_then(Value::as_bool).unwrap_or(false);
        match git_diff(&self.worktree, staged).await {
            Ok(diff) => ok_res(
                self.bound_output(if diff.is_empty() {
                    "(empty diff)".to_owned()
                } else {
                    diff
                }),
                None,
            ),
            Err(e) => err_res(format!("git_diff error: {e}"), None),
        }
    }

    async fn exec_git_log(&self, args: &Value) -> ToolExecutionResult {
        let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(10) as usize;
        match git_log(&self.worktree, limit).await {
            Ok(log) => ok_res(self.bound_output(log), None),
            Err(e) => err_res(format!("git_log error: {e}"), None),
        }
    }

    fn exec_skill_load(&self, args: &Value) -> ToolExecutionResult {
        let Some(name) = args.get("name").and_then(Value::as_str) else {
            return err_res("skill_load requires string `name`", None);
        };
        match self.skills.get(name) {
            Some(skill) => ok_res(
                self.bound_output(format!(
                    "# Skill: {}\n{}\n\n{}",
                    skill.name, skill.description, skill.body
                )),
                Some(name.to_owned()),
            ),
            None => err_res(format!("unknown skill `{name}`"), Some(name.to_owned())),
        }
    }

    fn exec_plan_submit(&self, args: &Value) -> ToolExecutionResult {
        let goal = args
            .get("goal")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let summary = args
            .get("summary")
            .and_then(Value::as_str)
            .unwrap_or("Execution plan")
            .to_owned();
        let steps_val = args.get("steps").cloned().unwrap_or_else(|| json!([]));
        let steps = serde_json::from_value(steps_val).unwrap_or_default();
        let replan_conditions = args
            .get("replan_conditions")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default();

        let plan = PlanArtifact {
            goal,
            summary,
            steps,
            replan_conditions,
        };
        let todo = plan.to_todo_markdown();
        ToolExecutionResult {
            output: format!("Plan accepted.\n{todo}"),
            target_hint: Some("todo.md".to_owned()),
            is_error: false,
            is_edit_rejection: false,
            is_test_failure: false,
            control: ToolControlSignal::SubmitPlan(plan),
        }
    }

    async fn exec_fs_edit(&self, args: &Value) -> ToolExecutionResult {
        let Some(rel_path) = args.get("path").and_then(Value::as_str) else {
            return err_res("fs_edit requires string `path`", None);
        };
        let target = match ensure_within_worktree(&self.worktree, Path::new(rel_path)) {
            Ok(p) => p,
            Err(e) => {
                return ToolExecutionResult {
                    output: format!("fs_edit permission error: {e}"),
                    target_hint: Some(rel_path.to_owned()),
                    is_error: true,
                    is_edit_rejection: true,
                    is_test_failure: false,
                    control: ToolControlSignal::None,
                };
            }
        };

        let decision = self
            .approver
            .decide(ApprovalRequest {
                tool_name: "fs_edit".to_owned(),
                tier: RiskTier::Tier2ScopedWrite,
                summary: format!("Edit file `{rel_path}`"),
                reasons: Vec::new(),
            })
            .await;
        if decision == ApprovalDecision::Deny {
            return ToolExecutionResult {
                output: format!("fs_edit denied by permission policy for `{rel_path}`"),
                target_hint: Some(rel_path.to_owned()),
                is_error: true,
                is_edit_rejection: true,
                is_test_failure: false,
                control: ToolControlSignal::None,
            };
        }

        let strategy = args.get("strategy").and_then(Value::as_str);
        let outcome = if strategy == Some("block_edit") || args.get("symbol").is_some() {
            let symbol = args
                .get("symbol")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let expected_hash = args
                .get("expected_block_hash")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let Some(new_block) = args.get("new_block").and_then(Value::as_str) else {
                return edit_rejection("fs_edit block_edit requires string `new_block`", rel_path);
            };
            apply_block_edit(&target, symbol, expected_hash, new_block)
        } else if strategy == Some("full_rewrite")
            || (args.get("edits").is_none() && args.get("content").is_some())
        {
            let content = match resolve_full_rewrite_content(&target, args.get("content")) {
                Ok(c) => c,
                Err(msg) => return edit_rejection(msg, rel_path),
            };
            let expected_sha = args.get("expected_file_sha256").and_then(Value::as_str);
            apply_full_rewrite(&target, expected_sha, &content)
        } else {
            let edits_val = args.get("edits").cloned().unwrap_or_else(|| json!([]));
            let edits: Vec<HashlineEdit> = match serde_json::from_value(edits_val) {
                Ok(v) => v,
                Err(e) => {
                    return edit_rejection(
                        format!("fs_edit invalid `edits` schema: {e}"),
                        rel_path,
                    );
                }
            };
            apply_hashline_patch(&target, &edits)
        };

        match outcome {
            Ok(out) => ok_res(
                self.bound_output(serde_json::to_string(&out).unwrap_or_default()),
                Some(rel_path.to_owned()),
            ),
            Err(e) => ToolExecutionResult {
                output: format!("fs_edit rejected: {e}"),
                target_hint: Some(rel_path.to_owned()),
                is_error: true,
                is_edit_rejection: true,
                is_test_failure: false,
                control: ToolControlSignal::None,
            },
        }
    }

    async fn exec_shell_exec(&self, args: &Value) -> ToolExecutionResult {
        let Some(cmd) = args.get("command").and_then(Value::as_str) else {
            return err_res("shell_exec requires string `command`", None);
        };
        let timeout_secs = args
            .get("timeout_secs")
            .and_then(Value::as_u64)
            .unwrap_or(60)
            .clamp(1, 600);
        let wait_ms = args
            .get("wait_ms")
            .and_then(Value::as_u64)
            .or(self.default_wait_ms);
        let is_daemon = args
            .get("is_daemon")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let notif_timeout = args
            .get("notification_timeout_secs")
            .and_then(Value::as_u64);
        let summary = args.get("summary").and_then(Value::as_str);

        let risk = classify_shell_command(cmd, &self.worktree);
        let decision = self
            .approver
            .decide(ApprovalRequest {
                tool_name: "shell_exec".to_owned(),
                tier: risk.tier,
                summary: cmd.to_owned(),
                reasons: risk.reasons.clone(),
            })
            .await;

        if decision == ApprovalDecision::Deny {
            return ToolExecutionResult {
                output: format!(
                    "shell_exec denied ({:?}): {}",
                    risk.tier,
                    if risk.reasons.is_empty() {
                        "permission policy denied execution".to_owned()
                    } else {
                        risk.reasons.join("; ")
                    }
                ),
                target_hint: Some(cmd.chars().take(60).collect()),
                is_error: true,
                is_edit_rejection: false,
                is_test_failure: false,
                control: ToolControlSignal::None,
            };
        }

        match self
            .tasks
            .spawn_or_run(
                cmd,
                summary,
                &self.worktree,
                Duration::from_secs(timeout_secs),
                self.proxy_url.as_deref(),
                wait_ms,
                is_daemon,
                notif_timeout,
                &self.agent_id,
            )
            .await
        {
            Ok(SpawnCommandResult::Finished(out)) => {
                let clean_stdout = sanitize_untrusted_text(&out.stdout).clean;
                let clean_stderr = sanitize_untrusted_text(&out.stderr).clean;
                let failed = out.timed_out || out.exit_code != 0;
                let formatted = format!(
                    "sandbox={} exit_code={} timed_out={} duration_ms={}\n--- stdout ---\n{}\n--- stderr ---\n{}",
                    out.sandbox_backend,
                    out.exit_code,
                    out.timed_out,
                    out.duration_ms,
                    clean_stdout.trim_end(),
                    clean_stderr.trim_end()
                );
                ToolExecutionResult {
                    output: self.bound_output(formatted),
                    target_hint: Some(cmd.chars().take(60).collect()),
                    is_error: failed,
                    is_edit_rejection: false,
                    is_test_failure: failed,
                    control: ToolControlSignal::None,
                }
            }
            Ok(SpawnCommandResult::Backgrounded {
                task_id,
                log_path,
                initial_log,
            }) => ok_res(
                self.bound_output(format!(
                    "Command moved to background: task_id={task_id} is_daemon={is_daemon}\nlog={}\ninitial_output:\n{}",
                    log_path.display(),
                    initial_log
                )),
                Some(task_id),
            ),
            Err(e) => ToolExecutionResult {
                output: format!("shell_exec spawn error: {e}"),
                target_hint: Some(cmd.chars().take(60).collect()),
                is_error: true,
                is_edit_rejection: false,
                is_test_failure: true,
                control: ToolControlSignal::None,
            },
        }
    }

    fn exec_update_steps(&self, args: &Value) -> ToolExecutionResult {
        let steps_val = args.get("steps").cloned().unwrap_or_else(|| json!([]));
        match serde_json::from_value::<Vec<PlanStep>>(steps_val) {
            Ok(steps) => {
                let count = steps.len();
                ToolExecutionResult {
                    output: format!("Updated checklist with {count} step(s)."),
                    target_hint: Some("todo.md".to_owned()),
                    is_error: false,
                    is_edit_rejection: false,
                    is_test_failure: false,
                    control: ToolControlSignal::UpdateSteps(steps),
                }
            }
            Err(e) => err_res(format!("update_steps invalid schema: {e}"), None),
        }
    }

    fn exec_update_focus(&self, args: &Value) -> ToolExecutionResult {
        let Some(focus) = args.get("focus").and_then(Value::as_str) else {
            return err_res("update_focus requires string `focus`", None);
        };
        ToolExecutionResult {
            output: format!("Focus updated: {focus}"),
            target_hint: None,
            is_error: false,
            is_edit_rejection: false,
            is_test_failure: false,
            control: ToolControlSignal::UpdateFocus(focus.to_owned()),
        }
    }

    fn exec_exit_plan_mode(&self, args: &Value) -> ToolExecutionResult {
        let Some(plan_text) = args.get("plan").and_then(Value::as_str) else {
            return err_res("exit_plan_mode requires string `plan`", None);
        };
        let goal = args
            .get("goal")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let steps: Vec<PlanStep> = args
            .get("steps")
            .cloned()
            .and_then(|v| serde_json::from_value(v).ok())
            .unwrap_or_default();
        let replan_conditions = args
            .get("replan_conditions")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        let plan = PlanArtifact {
            goal,
            summary: plan_text.to_owned(),
            steps,
            replan_conditions,
        };
        ToolExecutionResult {
            output: "Plan approved; transitioning to EXEC mode.".to_owned(),
            target_hint: Some("artifacts/plan.md".to_owned()),
            is_error: false,
            is_edit_rejection: false,
            is_test_failure: false,
            control: ToolControlSignal::ExitPlanMode(plan),
        }
    }

    async fn exec_ask_question(&self, args: &Value) -> ToolExecutionResult {
        let q_val = args.get("questions").cloned().unwrap_or_else(|| json!([]));
        let questions: Vec<QuestionSpec> = match serde_json::from_value(q_val) {
            Ok(q) if !Vec::<QuestionSpec>::is_empty(&q) => q,
            Ok(_) => return err_res("ask_question requires non-empty `questions`", None),
            Err(e) => return err_res(format!("ask_question invalid schema: {e}"), None),
        };
        let answers = self.interaction.ask(questions).await;
        ok_res(
            serde_json::to_string_pretty(&answers).unwrap_or_default(),
            None,
        )
    }

    async fn exec_artifact_write(&self, args: &Value) -> ToolExecutionResult {
        let Some(name) = args.get("name").and_then(Value::as_str) else {
            return err_res("artifact_write requires string `name`", None);
        };
        let Some(content) = args.get("content").and_then(Value::as_str) else {
            return err_res("artifact_write requires string `content`", None);
        };
        let summary = args
            .get("summary")
            .and_then(Value::as_str)
            .unwrap_or("Artifact");
        let user_facing = args
            .get("user_facing")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let request_feedback = args
            .get("request_feedback")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        match self
            .artifacts
            .write_artifact(name, content, summary, user_facing, request_feedback)
        {
            Ok((path, meta)) => {
                let feedback = if request_feedback {
                    match self.interaction.review(&path, &meta).await {
                        ArtifactFeedbackDecision::Proceed => None,
                        ArtifactFeedbackDecision::Feedback(fb) => Some(fb),
                    }
                } else {
                    None
                };
                let msg = if let Some(ref fb) = feedback {
                    format!("Wrote artifact {} with user feedback: {fb}", path.display())
                } else {
                    format!("Wrote artifact {}", path.display())
                };
                ToolExecutionResult {
                    output: msg,
                    target_hint: Some(name.to_owned()),
                    is_error: false,
                    is_edit_rejection: false,
                    is_test_failure: false,
                    control: ToolControlSignal::ArtifactWritten {
                        path,
                        metadata: meta,
                        feedback,
                    },
                }
            }
            Err(e) => err_res(format!("artifact_write error: {e}"), Some(name.to_owned())),
        }
    }

    async fn exec_manage_task(&self, args: &Value) -> ToolExecutionResult {
        let Some(action) = args.get("action").and_then(Value::as_str) else {
            return err_res("manage_task requires string `action`", None);
        };
        match action {
            "list" => ok_res(
                serde_json::to_string_pretty(&self.tasks.list()).unwrap_or_default(),
                None,
            ),
            "status" => {
                let Some(tid) = args.get("task_id").and_then(Value::as_str) else {
                    return err_res("manage_task status requires `task_id`", None);
                };
                match self.tasks.status(tid) {
                    Ok((info, tail)) => ok_res(
                        self.bound_output(format!(
                            "{}\n--- log tail ---\n{tail}",
                            serde_json::to_string_pretty(&info).unwrap_or_default()
                        )),
                        Some(tid.to_owned()),
                    ),
                    Err(e) => err_res(format!("manage_task error: {e}"), Some(tid.to_owned())),
                }
            }
            "send_input" => {
                let Some(tid) = args.get("task_id").and_then(Value::as_str) else {
                    return err_res("manage_task send_input requires `task_id`", None);
                };
                let input = args
                    .get("input")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                match self.tasks.send_input(tid, input).await {
                    Ok(()) => ok_res(format!("Sent input to `{tid}`."), Some(tid.to_owned())),
                    Err(e) => err_res(format!("manage_task error: {e}"), Some(tid.to_owned())),
                }
            }
            "kill" => {
                let Some(tid) = args.get("task_id").and_then(Value::as_str) else {
                    return err_res("manage_task kill requires `task_id`", None);
                };
                match self.tasks.kill(tid) {
                    Ok(()) => ok_res(format!("Killed task `{tid}`."), Some(tid.to_owned())),
                    Err(e) => err_res(format!("manage_task error: {e}"), Some(tid.to_owned())),
                }
            }
            other => err_res(format!("unknown manage_task action `{other}`"), None),
        }
    }

    fn exec_schedule(&self, args: &Value) -> ToolExecutionResult {
        let Some(prompt) = args.get("prompt").and_then(Value::as_str) else {
            return err_res("schedule requires string `prompt`", None);
        };
        if let Some(secs) = args.get("duration_seconds").and_then(Value::as_u64) {
            let cond = args
                .get("timer_condition")
                .and_then(Value::as_str)
                .unwrap_or("never");
            let tid =
                self.tasks
                    .schedule_timer(secs.max(1), prompt.to_owned(), cond, &self.agent_id);
            return ok_res(
                format!("Scheduled timer `{tid}` for {secs}s (condition={cond})."),
                Some(tid),
            );
        }
        if let Some(cron) = args.get("cron_expression").and_then(Value::as_str) {
            let max_iter = args
                .get("max_iterations")
                .and_then(Value::as_u64)
                .map(|n| n as usize);
            let is_daemon = args
                .get("is_daemon")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            return match self.tasks.schedule_cron(
                cron,
                prompt.to_owned(),
                max_iter,
                is_daemon,
                &self.agent_id,
            ) {
                Ok(tid) => ok_res(
                    format!("Scheduled cron `{tid}` (`{cron}`, is_daemon={is_daemon})."),
                    Some(tid),
                ),
                Err(e) => err_res(format!("schedule cron error: {e}"), None),
            };
        }
        err_res(
            "schedule requires either `duration_seconds` or `cron_expression`",
            None,
        )
    }

    fn exec_subagent_define(&self, args: &Value) -> ToolExecutionResult {
        let Some(name) = args.get("name").and_then(Value::as_str) else {
            return err_res("subagent_define requires `name`", None);
        };
        let description = args
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let system_prompt = args
            .get("system_prompt")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let enable_write_tools = args
            .get("enable_write_tools")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        self.subagents.define_type(SubagentTypeDef {
            name: name.to_owned(),
            description,
            system_prompt,
            enable_write_tools,
            enable_subagent_tools: false,
        });
        ok_res(
            format!("Defined subagent type `{name}`."),
            Some(name.to_owned()),
        )
    }

    async fn exec_subagent_invoke(&self, phase: Phase, args: &Value) -> ToolExecutionResult {
        let Some(type_name) = args.get("type_name").and_then(Value::as_str) else {
            return err_res("subagent_invoke requires `type_name`", None);
        };
        let role = args
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or(type_name);
        let Some(prompt) = args.get("prompt").and_then(Value::as_str) else {
            return err_res("subagent_invoke requires `prompt`", None);
        };
        let workspace = args
            .get("workspace")
            .and_then(Value::as_str)
            .unwrap_or("inherit");

        if (phase != Phase::Exec || self.read_only_only)
            && let Some(def) = self.subagents.get_type(type_name)
            && def.enable_write_tools
        {
            return err_res(
                format!(
                    "subagent type `{type_name}` enables write tools and cannot be invoked in {} phase",
                    phase.as_str()
                ),
                Some(type_name.to_owned()),
            );
        }

        match self
            .subagents
            .invoke(InvokeSubagentRequest {
                parent_id: self.agent_id.clone(),
                type_name: type_name.to_owned(),
                role: role.to_owned(),
                prompt: prompt.to_owned(),
                workspace: workspace.to_owned(),
            })
            .await
        {
            Ok(info) => ToolExecutionResult {
                output: serde_json::to_string_pretty(&info).unwrap_or_default(),
                target_hint: Some(info.conversation_id.clone()),
                is_error: false,
                is_edit_rejection: false,
                is_test_failure: false,
                control: ToolControlSignal::SubagentChanged {
                    conversation_id: info.conversation_id,
                    role: info.role,
                    state: "working".to_owned(),
                },
            },
            Err(e) => err_res(format!("subagent_invoke error: {e}"), None),
        }
    }

    fn exec_subagent_message(&self, args: &Value) -> ToolExecutionResult {
        let Some(recipient) = args.get("recipient").and_then(Value::as_str) else {
            return err_res("subagent_message requires `recipient`", None);
        };
        let Some(message) = args.get("message").and_then(Value::as_str) else {
            return err_res("subagent_message requires `message`", None);
        };
        match self
            .subagents
            .send_message(&self.agent_id, recipient, message)
        {
            Ok(()) => ok_res(
                format!("Sent message to subagent `{recipient}`."),
                Some(recipient.to_owned()),
            ),
            Err(e) => err_res(
                format!("subagent_message error: {e}"),
                Some(recipient.to_owned()),
            ),
        }
    }

    async fn exec_subagent_manage(&self, args: &Value) -> ToolExecutionResult {
        let Some(action) = args.get("action").and_then(Value::as_str) else {
            return err_res("subagent_manage requires `action`", None);
        };
        match action {
            "list" => ok_res(
                serde_json::to_string_pretty(&self.subagents.list()).unwrap_or_default(),
                None,
            ),
            "kill" => {
                let ids: Vec<String> = args
                    .get("conversation_ids")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .map(str::to_owned)
                            .collect()
                    })
                    .unwrap_or_default();
                let killed = self.subagents.kill(&ids).await;
                ok_res(format!("Killed subagent(s): {killed:?}"), None)
            }
            "kill_all" => {
                let killed = self.subagents.kill_all().await;
                ok_res(format!("Killed all subagents: {killed:?}"), None)
            }
            other => err_res(format!("unknown subagent_manage action `{other}`"), None),
        }
    }

    fn exec_swarm_dispatch(&self, args: &Value) -> ToolExecutionResult {
        let tasks_val = args.get("tasks").cloned().unwrap_or_else(|| json!([]));
        match serde_json::from_value::<Vec<SwarmTaskInput>>(tasks_val) {
            Ok(tasks) if !tasks.is_empty() => ToolExecutionResult {
                output: format!("Dispatching {} swarm subtask(s).", tasks.len()),
                target_hint: None,
                is_error: false,
                is_edit_rejection: false,
                is_test_failure: false,
                control: ToolControlSignal::DispatchSwarm(tasks),
            },
            Ok(_) => err_res("swarm_dispatch requires non-empty `tasks` array", None),
            Err(e) => err_res(format!("swarm_dispatch invalid tasks schema: {e}"), None),
        }
    }

    fn bound_output(&self, s: String) -> String {
        if s.len() <= self.max_output_chars {
            return s;
        }
        let budget = self.max_output_chars;
        let head_target = (budget * 2) / 5;
        let tail_target = budget.saturating_sub(head_target);

        let mut head_end = head_target.min(s.len());
        while !s.is_char_boundary(head_end) && head_end > 0 {
            head_end -= 1;
        }

        let mut tail_start = s.len().saturating_sub(tail_target);
        while !s.is_char_boundary(tail_start) && tail_start < s.len() {
            tail_start += 1;
        }

        if tail_start <= head_end {
            return s;
        }

        let omitted = tail_start.saturating_sub(head_end);
        format!(
            "{}\n...[omitted {omitted} chars]...\n{}",
            &s[..head_end],
            &s[tail_start..]
        )
    }
}

fn edit_rejection(output: impl Into<String>, rel_path: &str) -> ToolExecutionResult {
    ToolExecutionResult {
        output: output.into(),
        target_hint: Some(rel_path.to_owned()),
        is_error: true,
        is_edit_rejection: true,
        is_test_failure: false,
        control: ToolControlSignal::None,
    }
}

/// Extract text for `fs_edit` full rewrites, pretty-printing structured JSON objects/arrays
/// for `.json` targets and rejecting non-string payloads on other files rather than truncating to `""`.
fn resolve_full_rewrite_content<'a>(
    target: &Path,
    content_val: Option<&'a Value>,
) -> Result<std::borrow::Cow<'a, str>, String> {
    match content_val {
        Some(Value::String(s)) => Ok(std::borrow::Cow::Borrowed(s.as_str())),
        Some(val @ (Value::Object(_) | Value::Array(_)))
            if target
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("json")) =>
        {
            let mut pretty = serde_json::to_string_pretty(val)
                .map_err(|e| format!("failed to serialize JSON `content`: {e}"))?;
            pretty.push('\n');
            Ok(std::borrow::Cow::Owned(pretty))
        }
        _ => Err("fs_edit full_rewrite requires string `content`".to_owned()),
    }
}

fn ok_res(output: String, target_hint: Option<String>) -> ToolExecutionResult {
    ToolExecutionResult {
        output,
        target_hint,
        is_error: false,
        is_edit_rejection: false,
        is_test_failure: false,
        control: ToolControlSignal::None,
    }
}

fn err_res(output: impl Into<String>, target_hint: Option<String>) -> ToolExecutionResult {
    ToolExecutionResult {
        output: output.into(),
        target_hint,
        is_error: true,
        is_edit_rejection: false,
        is_test_failure: false,
        control: ToolControlSignal::None,
    }
}

/// Minimal structural JSON Schema validator used to validate swarm `submit_results` payloads
/// against planner-defined schemas without external C or heavy JSON-schema crates.
pub fn validate_json_against_schema(value: &Value, schema: &Value) -> Result<(), String> {
    if let Some(expected_type) = schema.get("type").and_then(Value::as_str) {
        let type_ok = match expected_type {
            "object" => value.is_object(),
            "array" => value.is_array(),
            "string" => value.is_string(),
            "integer" => value.is_i64() || value.is_u64(),
            "number" => value.is_number(),
            "boolean" => value.is_boolean(),
            "null" => value.is_null(),
            _ => true,
        };
        if !type_ok {
            return Err(format!("expected JSON type `{expected_type}`, got {value}"));
        }
    }

    if let Some(obj) = value.as_object() {
        if let Some(req) = schema.get("required").and_then(Value::as_array) {
            for r in req {
                if let Some(key) = r.as_str()
                    && !obj.contains_key(key)
                {
                    return Err(format!("missing required field `{key}`"));
                }
            }
        }
        if let Some(props) = schema.get("properties").and_then(Value::as_object) {
            for (k, sub_schema) in props {
                if let Some(v) = obj.get(k) {
                    validate_json_against_schema(v, sub_schema)?;
                }
            }
        }
    }

    if let Some(arr) = value.as_array()
        && let Some(item_schema) = schema.get("items")
    {
        for item in arr {
            validate_json_against_schema(item, item_schema)?;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_rewrite_content_handles_json_object_and_rejects_non_json() {
        let dir = tempfile::tempdir().expect("tempdir");
        let pkg_path = dir.path().join("package.json");
        let obj = json!({"name": "linear-clone", "type": "module"});
        let resolved = resolve_full_rewrite_content(&pkg_path, Some(&obj))
            .expect("JSON object allowed for .json file");
        let out = apply_full_rewrite(&pkg_path, None, &resolved).expect("rewrite succeeds");
        assert!(out.lines_after >= 3);
        let written = std::fs::read_to_string(&pkg_path).expect("read written package.json");
        let parsed: Value = serde_json::from_str(&written).expect("valid JSON");
        assert_eq!(parsed["type"], "module");

        let js_path = dir.path().join("main.js");
        let err = resolve_full_rewrite_content(&js_path, Some(&obj))
            .expect_err("non-string content rejected for .js target");
        assert!(err.contains("requires string `content`"));
        assert!(!js_path.exists());
    }
}
