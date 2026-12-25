use serde_json::{Value, json};

use crate::types::{Phase, RiskTier, ToolSpec};

const ALL_PHASES: &[Phase] = &[Phase::Plan, Phase::Exec, Phase::Recover];
const PLAN_RECOVER: &[Phase] = &[Phase::Plan, Phase::Recover];
const EXEC_ONLY: &[Phase] = &[Phase::Exec];

fn obj_schema(required: &[&str], properties: Value) -> Value {
    if required.is_empty() {
        json!({"type": "object", "properties": properties})
    } else {
        json!({"type": "object", "required": required, "properties": properties})
    }
}

fn tool_spec(
    name: &str,
    description: &str,
    parameters: Value,
    risk_tier: RiskTier,
    allowed_phases: &[Phase],
) -> ToolSpec {
    ToolSpec {
        name: name.to_owned(),
        description: description.to_owned(),
        parameters,
        risk_tier,
        allowed_phases: allowed_phases.to_vec(),
    }
}

#[must_use]
pub fn builtin_tool_specs() -> Vec<ToolSpec> {
    let plan_steps_schema = json!({
        "type": "array",
        "items": obj_schema(&["title", "status"], json!({
            "title": {"type": "string"},
            "status": {"type": "string"},
            "target_files": {"type": "array", "items": {"type": "string"}}
        }))
    });
    let str_prop = json!({"type": "string"});
    let pos_int_prop = json!({"type": "integer", "minimum": 1});
    let bool_prop = json!({"type": "boolean"});

    vec![
        tool_spec(
            "fs_read",
            "Read a file slice inside the active worktree with Hashline `line:hash4|` anchors.",
            obj_schema(
                &["path"],
                json!({"path": str_prop, "start_line": pos_int_prop, "end_line": pos_int_prop}),
            ),
            RiskTier::Tier1ReadOnly,
            ALL_PHASES,
        ),
        tool_spec(
            "fs_read_image",
            "Read a PNG, JPEG, WebP, or GIF image inside the worktree for multimodal visual inspection.",
            obj_schema(
                &["path"],
                json!({
                    "path": str_prop,
                    "detail": {"type": "string", "enum": ["auto", "low", "high"]},
                    "question": str_prop
                }),
            ),
            RiskTier::Tier1ReadOnly,
            ALL_PHASES,
        ),
        tool_spec(
            "fs_glob",
            "Find files matching a glob pattern inside the worktree.",
            obj_schema(
                &["pattern"],
                json!({"pattern": str_prop, "max_results": pos_int_prop}),
            ),
            RiskTier::Tier1ReadOnly,
            ALL_PHASES,
        ),
        tool_spec(
            "fs_grep",
            "Search file contents inside the worktree using ripgrep or regex.",
            obj_schema(
                &["pattern"],
                json!({"pattern": str_prop, "glob": str_prop, "max_matches": pos_int_prop}),
            ),
            RiskTier::Tier1ReadOnly,
            ALL_PHASES,
        ),
        tool_spec(
            "code_outline",
            "Extract structural symbols, line ranges, and block hashes for a file.",
            obj_schema(&["path"], json!({"path": str_prop})),
            RiskTier::Tier1ReadOnly,
            ALL_PHASES,
        ),
        tool_spec(
            "code_diagnostics",
            "Collect compiler or LSP diagnostics in the active worktree.",
            obj_schema(&[], json!({"path": str_prop})),
            RiskTier::Tier1ReadOnly,
            ALL_PHASES,
        ),
        tool_spec(
            "git_status",
            "Inspect git working tree status.",
            obj_schema(&[], json!({})),
            RiskTier::Tier1ReadOnly,
            ALL_PHASES,
        ),
        tool_spec(
            "git_diff",
            "Inspect git diff in the active worktree.",
            obj_schema(&[], json!({"staged": bool_prop})),
            RiskTier::Tier1ReadOnly,
            ALL_PHASES,
        ),
        tool_spec(
            "git_log",
            "Inspect recent git commit history.",
            obj_schema(&[], json!({"limit": pos_int_prop})),
            RiskTier::Tier1ReadOnly,
            ALL_PHASES,
        ),
        tool_spec(
            "skill_load",
            "Load the full body of a discovered SKILL.md by name.",
            obj_schema(&["name"], json!({"name": str_prop})),
            RiskTier::Tier1ReadOnly,
            ALL_PHASES,
        ),
        tool_spec(
            "plan_submit",
            "Submit the structured execution plan and transition PLAN/RECOVER -> EXEC.",
            obj_schema(
                &["summary", "steps"],
                json!({
                    "goal": str_prop,
                    "summary": str_prop,
                    "steps": plan_steps_schema,
                    "replan_conditions": {"type": "array", "items": str_prop}
                }),
            ),
            RiskTier::Tier1ReadOnly,
            PLAN_RECOVER,
        ),
        tool_spec(
            "fs_edit",
            "Edit or create a file using Hashline `edits`, AdaEdit `block_edit`, `search_replace`, or `full_rewrite`. For Hashline anchors, copy only `line:hash4` from `fs_read`.",
            obj_schema(
                &["path"],
                json!({
                    "path": str_prop,
                    "strategy": {"type": "string", "enum": ["hashline", "block_edit", "search_replace", "full_rewrite"]},
                    "edits": {
                        "type": "array",
                        "items": {
                            "oneOf": [
                                obj_schema(&["op", "start_anchor", "end_anchor", "new_lines"], json!({
                                    "op": {"const": "replace_range"},
                                    "start_anchor": str_prop,
                                    "end_anchor": str_prop,
                                    "new_lines": {"type": "array", "items": str_prop}
                                })),
                                obj_schema(&["op", "anchor", "new_lines"], json!({
                                    "op": {"const": "insert_after"},
                                    "anchor": str_prop,
                                    "new_lines": {"type": "array", "items": str_prop}
                                })),
                                obj_schema(&["op", "start_anchor", "end_anchor"], json!({
                                    "op": {"const": "delete_range"},
                                    "start_anchor": str_prop,
                                    "end_anchor": str_prop
                                }))
                            ]
                        }
                    },
                    "symbol": str_prop,
                    "expected_block_hash": str_prop,
                    "new_block": str_prop,
                    "old_text": str_prop,
                    "new_text": str_prop,
                    "expected_file_sha256": str_prop,
                    "content": str_prop
                }),
            ),
            RiskTier::Tier2ScopedWrite,
            EXEC_ONLY,
        ),
        tool_spec(
            "shell_exec",
            "Run a shell command inside the OS-sandboxed worktree (supports optional `wait_ms` / `is_daemon` backgrounding).",
            obj_schema(
                &["command"],
                json!({
                    "command": str_prop,
                    "timeout_secs": pos_int_prop,
                    "wait_ms": {"type": "integer", "minimum": 50, "maximum": 10000},
                    "is_daemon": bool_prop,
                    "notification_timeout_secs": pos_int_prop,
                    "summary": str_prop
                }),
            ),
            RiskTier::Tier2ScopedWrite,
            EXEC_ONLY,
        ),
        tool_spec(
            "update_steps",
            "Replace the live task checklist shown to the user (statuses: pending, in_progress, done, skipped, failed).",
            obj_schema(
                &["steps"],
                json!({
                    "steps": {
                        "type": "array",
                        "items": obj_schema(&["title", "status"], json!({
                            "title": str_prop,
                            "status": {"type": "string", "enum": ["pending", "in_progress", "done", "skipped", "failed"]},
                            "target_files": {"type": "array", "items": str_prop}
                        }))
                    }
                }),
            ),
            RiskTier::Tier1ReadOnly,
            ALL_PHASES,
        ),
        tool_spec(
            "update_focus",
            "Update the concise high-level live status phrase shown to the user.",
            obj_schema(&["focus"], json!({"focus": str_prop})),
            RiskTier::Tier1ReadOnly,
            ALL_PHASES,
        ),
        tool_spec(
            "exit_plan_mode",
            "Exit PLAN/RECOVER and hand off the finalized plan to EXEC.",
            obj_schema(
                &["plan"],
                json!({
                    "plan": str_prop,
                    "goal": str_prop,
                    "steps": plan_steps_schema,
                    "replan_conditions": {"type": "array", "items": str_prop}
                }),
            ),
            RiskTier::Tier1ReadOnly,
            PLAN_RECOVER,
        ),
        tool_spec(
            "enter_plan_mode",
            "Hand back from EXEC to PLAN for design decision or periodic plan review.",
            obj_schema(&["reason"], json!({"reason": str_prop})),
            RiskTier::Tier1ReadOnly,
            EXEC_ONLY,
        ),
        tool_spec(
            "ask_question",
            "Ask the user one or more structured multiple-choice questions and wait for answers.",
            obj_schema(
                &["questions"],
                json!({
                    "questions": {
                        "type": "array",
                        "items": obj_schema(&["question", "options"], json!({
                            "question": str_prop,
                            "options": {"type": "array", "items": str_prop},
                            "is_multi_select": bool_prop
                        }))
                    }
                }),
            ),
            RiskTier::Tier1ReadOnly,
            ALL_PHASES,
        ),
        tool_spec(
            "artifact_write",
            "Write a Markdown artifact in the session artifacts directory and optionally request user review feedback.",
            obj_schema(
                &["name", "content", "summary"],
                json!({
                    "name": str_prop,
                    "content": str_prop,
                    "summary": str_prop,
                    "user_facing": bool_prop,
                    "request_feedback": bool_prop
                }),
            ),
            RiskTier::Tier1ReadOnly,
            ALL_PHASES,
        ),
        tool_spec(
            "manage_task",
            "List, inspect, send stdin to, or kill background tasks and scheduled jobs.",
            obj_schema(
                &["action"],
                json!({
                    "action": {"type": "string", "enum": ["list", "status", "send_input", "kill"]},
                    "task_id": str_prop,
                    "input": str_prop
                }),
            ),
            RiskTier::Tier1ReadOnly,
            ALL_PHASES,
        ),
        tool_spec(
            "schedule",
            "Schedule a one-shot timer (with optional early cancellation condition) or a 5-field UTC cron job.",
            obj_schema(
                &["prompt"],
                json!({
                    "duration_seconds": pos_int_prop,
                    "cron_expression": str_prop,
                    "prompt": str_prop,
                    "timer_condition": str_prop,
                    "max_iterations": pos_int_prop,
                    "is_daemon": bool_prop
                }),
            ),
            RiskTier::Tier1ReadOnly,
            ALL_PHASES,
        ),
        tool_spec(
            "subagent_define",
            "Define a reusable custom subagent type.",
            obj_schema(
                &["name", "description", "system_prompt"],
                json!({
                    "name": str_prop,
                    "description": str_prop,
                    "system_prompt": str_prop,
                    "enable_write_tools": bool_prop
                }),
            ),
            RiskTier::Tier1ReadOnly,
            ALL_PHASES,
        ),
        tool_spec(
            "subagent_invoke",
            "Launch a persistent background subagent (`research`, `worker`, or custom type) that notifies via MessageHub.",
            obj_schema(
                &["type_name", "role", "prompt"],
                json!({
                    "type_name": str_prop,
                    "role": str_prop,
                    "prompt": str_prop,
                    "workspace": {"type": "string", "enum": ["inherit", "worktree", "branch"]}
                }),
            ),
            RiskTier::Tier1ReadOnly,
            ALL_PHASES,
        ),
        tool_spec(
            "subagent_message",
            "Send a follow-up message to an existing subagent conversationId.",
            obj_schema(
                &["recipient", "message"],
                json!({"recipient": str_prop, "message": str_prop}),
            ),
            RiskTier::Tier1ReadOnly,
            ALL_PHASES,
        ),
        tool_spec(
            "subagent_manage",
            "List active subagents or terminate specific/all subagents.",
            obj_schema(
                &["action"],
                json!({
                    "action": {"type": "string", "enum": ["list", "kill", "kill_all"]},
                    "conversation_ids": {"type": "array", "items": str_prop}
                }),
            ),
            RiskTier::Tier1ReadOnly,
            ALL_PHASES,
        ),
        tool_spec(
            "swarm_dispatch",
            "Run parallel subtasks in isolated git worktrees with schema-validated results.",
            obj_schema(
                &["tasks"],
                json!({
                    "tasks": {
                        "type": "array",
                        "items": obj_schema(&["id", "prompt", "output_schema"], json!({
                            "id": str_prop,
                            "prompt": str_prop,
                            "output_schema": {"type": "object"}
                        }))
                    }
                }),
            ),
            RiskTier::Tier2ScopedWrite,
            EXEC_ONLY,
        ),
        tool_spec(
            "escalate_recover",
            "Explicitly escalate execution back to RECOVER mode with a reason.",
            obj_schema(&["reason"], json!({"reason": str_prop})),
            RiskTier::Tier1ReadOnly,
            EXEC_ONLY,
        ),
        tool_spec(
            "task_complete",
            "Mark the current task as DONE and present the final summary.",
            obj_schema(&["summary"], json!({"summary": str_prop})),
            RiskTier::Tier1ReadOnly,
            EXEC_ONLY,
        ),
        tool_spec(
            "submit_results",
            "Submit structured JSON results for a swarm subtask.",
            obj_schema(&["results"], json!({"results": {"type": "object"}})),
            RiskTier::Tier1ReadOnly,
            EXEC_ONLY,
        ),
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
