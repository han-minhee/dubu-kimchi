use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::context::sanitize::sanitize_untrusted_text;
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
use crate::types::{Phase, PlanArtifact, RiskTier, ToolInvocation, ToolSpec};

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
    EscalateRecover(String),
    TaskComplete(String),
    DispatchSwarm(Vec<SwarmTaskInput>),
    SubmitResults(Value),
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
            description: "Edit or create a file using Hashline `edits`, AdaEdit `block_edit`, or `full_rewrite`."
                .to_owned(),
            parameters: json!({
                "type": "object",
                "required": ["path"],
                "properties": {
                    "path": {"type": "string"},
                    "strategy": {"type": "string", "enum": ["hashline", "block_edit", "full_rewrite"]},
                    "edits": {"type": "array"},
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
            description: "Run a shell command inside the OS-sandboxed worktree.".to_owned(),
            parameters: json!({
                "type": "object",
                "required": ["command"],
                "properties": {
                    "command": {"type": "string"},
                    "timeout_secs": {"type": "integer", "minimum": 1}
                }
            }),
            risk_tier: RiskTier::Tier2ScopedWrite,
            allowed_phases: vec![Phase::Exec],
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
    all.iter()
        .filter(|t| {
            if !t.allowed_phases.contains(&phase) {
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
    pub worktree: PathBuf,
    pub specs: Vec<ToolSpec>,
    pub skills: SkillCatalog,
    pub approver: SharedApprover,
    pub runner: SandboxedRunner,
    pub proxy_url: Option<String>,
    pub lsp_command: Option<Vec<String>>,
    pub max_output_chars: usize,
    pub is_swarm_worker: bool,
}

impl ToolExecutor {
    pub async fn execute(&self, phase: Phase, call: &ToolInvocation) -> ToolExecutionResult {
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

        let allowed = tools_for_phase(&self.specs, phase, self.is_swarm_worker);
        if !allowed.iter().any(|t| t.name == spec.name) {
            return ToolExecutionResult {
                output: format!(
                    "Error: tool `{}` is not permitted in phase {}",
                    call.name,
                    phase.as_str()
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
                let json_out = serde_json::to_string_pretty(&res).unwrap_or_default();
                ok_res(self.bound_output(json_out), hint)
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
                self.bound_output(serde_json::to_string_pretty(&files).unwrap_or_default()),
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
                self.bound_output(serde_json::to_string_pretty(&matches).unwrap_or_default()),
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
                ok_res(
                    self.bound_output(serde_json::to_string_pretty(&syms).unwrap_or_default()),
                    Some(rel_path.to_owned()),
                )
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
                self.bound_output(serde_json::to_string_pretty(&rep).unwrap_or_default()),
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
            let new_block = args
                .get("new_block")
                .and_then(Value::as_str)
                .unwrap_or_default();
            apply_block_edit(&target, symbol, expected_hash, new_block)
        } else if strategy == Some("full_rewrite")
            || (args.get("edits").is_none() && args.get("content").is_some())
        {
            let content = args
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let expected_sha = args.get("expected_file_sha256").and_then(Value::as_str);
            apply_full_rewrite(&target, expected_sha, content)
        } else {
            let edits_val = args.get("edits").cloned().unwrap_or_else(|| json!([]));
            let edits: Vec<HashlineEdit> = match serde_json::from_value(edits_val) {
                Ok(v) => v,
                Err(e) => {
                    return ToolExecutionResult {
                        output: format!("fs_edit invalid `edits` schema: {e}"),
                        target_hint: Some(rel_path.to_owned()),
                        is_error: true,
                        is_edit_rejection: true,
                        is_test_failure: false,
                        control: ToolControlSignal::None,
                    };
                }
            };
            apply_hashline_patch(&target, &edits)
        };

        match outcome {
            Ok(out) => ok_res(
                self.bound_output(serde_json::to_string_pretty(&out).unwrap_or_default()),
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
            .runner
            .run_command(
                cmd,
                &self.worktree,
                Duration::from_secs(timeout_secs),
                self.proxy_url.as_deref(),
            )
            .await
        {
            Ok(out) => {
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
        let mut end = self.max_output_chars;
        while !s.is_char_boundary(end) && end > 0 {
            end -= 1;
        }
        format!(
            "{}\n...[truncated {} chars]",
            &s[..end],
            s.len().saturating_sub(end)
        )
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
