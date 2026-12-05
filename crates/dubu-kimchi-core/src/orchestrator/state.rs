use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use uuid::Uuid;

use crate::config::{Config, EndpointSpec, ThinkingEffort};
use crate::context::epoch::{CompactionReport, ContextManager, RuntimeStateTail};
use crate::context::prefix::FrozenPrefix;
use crate::llm::client::{ChatRequest, LlmClient, PreflightReport, StreamDelta};
use crate::llm::sleep_swap::{ActiveRole, ResidencyManager};
use crate::orchestrator::swarm::SwarmCoordinator;
use crate::orchestrator::trace::{TraceLogger, TraceStats};
use crate::path_util::normalize_path;
use crate::sandbox::egress::EgressProxy;
use crate::sandbox::os::SandboxedRunner;
use crate::sandbox::policy::SharedApprover;
use crate::tools::git::{git_branch, git_diff, git_repo_root, git_status_lines};
use crate::tools::registry::{
    ToolControlSignal, ToolExecutor, builtin_tool_specs, tools_for_phase,
    validate_json_against_schema,
};
use crate::tools::skills::SkillCatalog;
use crate::types::{Phase, PlanArtifact};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionOutcome {
    pub session_id: String,
    pub final_phase: Phase,
    pub summary: String,
    pub plan: Option<PlanArtifact>,
    pub swarm_submitted_results: Option<Value>,
    pub trace_path: PathBuf,
    pub stats: TraceStats,
}

#[derive(Debug, Clone)]
pub enum UiEvent {
    Preflight(PreflightReport),
    PhaseTransition {
        from: Phase,
        to: Phase,
        model: String,
        thinking: String,
        swap_ms: u64,
        reason: String,
    },
    StreamDelta {
        phase: Phase,
        delta: StreamDelta,
    },
    ToolCall {
        phase: Phase,
        name: String,
        arguments: Value,
    },
    ToolResult {
        phase: Phase,
        name: String,
        is_error: bool,
        summary: String,
    },
    Compaction(CompactionReport),
    Warning(String),
    Done(Box<SessionOutcome>),
}

pub struct OrchestratorOptions {
    pub plan_only: bool,
    pub stream: bool,
    pub thinking_override: Option<ThinkingEffort>,
    pub start_phase: Phase,
    pub is_swarm_worker: bool,
    pub worker_output_schema: Option<Value>,
    pub session_id: Option<String>,
}

impl Default for OrchestratorOptions {
    fn default() -> Self {
        Self {
            plan_only: false,
            stream: true,
            thinking_override: None,
            start_phase: Phase::Plan,
            is_swarm_worker: false,
            worker_output_schema: None,
            session_id: None,
        }
    }
}

pub struct Orchestrator {
    pub config: Config,
    pub worktree: PathBuf,
    pub repo_root: PathBuf,
    pub session_id: String,
    pub session_dir: PathBuf,
    pub phase: Phase,
    pub plan: Option<PlanArtifact>,
    pub ctx: ContextManager,
    pub trace: TraceLogger,
    pub client: LlmClient,
    pub residency: ResidencyManager,
    pub executor: ToolExecutor,
    pub egress_proxy: EgressProxy,
    pub options: OrchestratorOptions,
}

impl Orchestrator {
    pub async fn create(
        config: Config,
        worktree: &Path,
        approver: SharedApprover,
        options: OrchestratorOptions,
    ) -> Result<Self> {
        let worktree = normalize_path(
            &std::fs::canonicalize(worktree).unwrap_or_else(|_| worktree.to_path_buf()),
        );
        let repo_root = git_repo_root(&worktree).await;
        let session_id = options
            .session_id
            .clone()
            .unwrap_or_else(|| Uuid::new_v4().to_string()[..8].to_owned());
        let session_dir = worktree
            .join(".dubu-kimchi")
            .join("sessions")
            .join(&session_id);
        let obs_dir = session_dir.join("obs");

        let skills = SkillCatalog::discover(&worktree);
        let specs = builtin_tool_specs();
        let prefix = FrozenPrefix::build(&skills.index_entries(), &specs);
        let prefix_sha = prefix.sha256.clone();

        let mut trace = TraceLogger::create(&session_dir, prefix_sha)?;
        for finding in &skills.sanitizer_findings {
            trace.log(
                "sanitizer_finding",
                options.start_phase,
                None,
                None,
                json!({"finding": finding}),
            );
        }

        let ctx = ContextManager::new(
            prefix,
            config.context_budget.observation_window_m,
            config.context_budget.epoch_compaction_threshold,
            obs_dir,
        );

        let egress_proxy = EgressProxy::start(config.egress.clone()).await?;
        let proxy_url = egress_proxy.proxy_url();
        let client = LlmClient::new();
        let residency = ResidencyManager::new(
            config.topology,
            config.sleep_mode.clone(),
            config.planner.clone(),
            config.executor.clone(),
            client.clone(),
        );

        let executor = ToolExecutor {
            worktree: worktree.clone(),
            specs,
            skills,
            approver,
            runner: SandboxedRunner::new(),
            proxy_url: Some(proxy_url),
            lsp_command: config.lsp_command.clone(),
            max_output_chars: 16_000,
            is_swarm_worker: options.is_swarm_worker,
        };

        Ok(Self {
            config,
            worktree,
            repo_root,
            session_id,
            session_dir,
            phase: options.start_phase,
            plan: None,
            ctx,
            trace,
            client,
            residency,
            executor,
            egress_proxy,
            options,
        })
    }

    pub async fn run_preflight(
        &mut self,
        event_tx: Option<&mpsc::UnboundedSender<UiEvent>>,
    ) -> Result<()> {
        if self.config.skip_preflight {
            return Ok(());
        }
        let p_report = self
            .client
            .preflight(&self.config.planner, &self.config.context_budget)
            .await?;
        self.trace.log(
            "preflight",
            self.phase,
            Some(&self.config.planner.model),
            None,
            serde_json::to_value(&p_report)?,
        );
        if let Some(tx) = event_tx {
            let _ = tx.send(UiEvent::Preflight(p_report));
        }
        if self.config.executor.base_url != self.config.planner.base_url
            || self.config.executor.backend != self.config.planner.backend
        {
            let e_report = self
                .client
                .preflight(&self.config.executor, &self.config.context_budget)
                .await?;
            self.trace.log(
                "preflight",
                self.phase,
                Some(&self.config.executor.model),
                None,
                serde_json::to_value(&e_report)?,
            );
            if let Some(tx) = event_tx {
                let _ = tx.send(UiEvent::Preflight(e_report));
            }
        }
        Ok(())
    }

    pub async fn run_task(
        &mut self,
        goal: &str,
        event_tx: Option<mpsc::UnboundedSender<UiEvent>>,
    ) -> Result<SessionOutcome> {
        self.run_preflight(event_tx.as_ref()).await?;

        self.ctx.append_user(goal.to_owned());
        self.trace
            .log("task_start", self.phase, None, None, json!({"goal": goal}));

        let session_started = Instant::now();
        let max_session_secs = self.config.context_budget.session_timeout_secs;
        let mut consecutive_edit_rejections = 0usize;
        let mut consecutive_test_failures = 0usize;
        let mut consecutive_empty_turns = 0usize;
        let mut recoveries_used = 0usize;
        let mut final_summary = String::new();
        let mut swarm_submitted_results: Option<Value> = None;

        for turn in 0..self.config.context_budget.max_turns {
            if session_started.elapsed().as_secs() >= max_session_secs {
                self.phase = Phase::Failed;
                final_summary = format!("Session exceeded timeout of {max_session_secs}s");
                break;
            }

            // Pillar 2: verify Token-0 prefix byte-for-byte invariance before every turn.
            self.trace.stats.prefix_invariance_checks += 1;
            if let Err(e) = self.ctx.prefix.verify_invariant() {
                self.trace.stats.prefix_invariance_violations += 1;
                return Err(e);
            }

            let tail = self.build_runtime_tail().await;
            if let Some(compaction) = self.ctx.maybe_compact(&tail) {
                self.trace.stats.compactions += 1;
                self.trace.log(
                    "epoch_compaction",
                    self.phase,
                    None,
                    None,
                    serde_json::to_value(&compaction)?,
                );
                if let Some(ref tx) = event_tx {
                    let _ = tx.send(UiEvent::Compaction(compaction));
                }
            } else {
                self.ctx.ensure_state_tail(&tail);
            }

            let (role, endpoint) = self.endpoint_for_phase(self.phase);
            let thinking = self
                .options
                .thinking_override
                .unwrap_or(endpoint.thinking_effort);

            if let Some(swap) = self.residency.ensure_active(role).await? {
                self.trace.stats.model_swaps += 1;
                self.trace.stats.total_swap_ms += swap.latency_ms;
                self.trace.log(
                    "model_swap",
                    self.phase,
                    Some(&swap.to_model),
                    Some(thinking.as_str()),
                    serde_json::to_value(&swap)?,
                );
            }

            let allowed_tools = tools_for_phase(
                &self.executor.specs,
                self.phase,
                self.options.is_swarm_worker,
            );
            let messages = self.ctx.build_messages();
            let est_tokens = self.ctx.estimated_tokens();

            let (delta_tx, mut delta_rx) = mpsc::unbounded_channel();
            let forward_handle = event_tx.as_ref().map(|ui_tx| {
                let ui_tx = ui_tx.clone();
                let phase = self.phase;
                tokio::spawn(async move {
                    while let Some(delta) = delta_rx.recv().await {
                        let _ = ui_tx.send(UiEvent::StreamDelta { phase, delta });
                    }
                })
            });

            let resp = self
                .client
                .chat_completion(
                    ChatRequest {
                        endpoint: &endpoint,
                        messages: &messages,
                        allowed_tools: &allowed_tools,
                        budget: &self.config.context_budget,
                        estimated_prompt_tokens: est_tokens,
                        stream: self.options.stream,
                        thinking_override: Some(thinking),
                    },
                    Some(delta_tx),
                )
                .await?;

            if let Some(h) = forward_handle {
                let _ = h.await;
            }

            self.trace.stats.turns += 1;
            self.trace.record_usage(&resp.usage);
            self.ctx
                .record_reported_prompt_tokens(resp.usage.prompt_tokens);
            self.trace.log(
                "llm_turn",
                self.phase,
                Some(&endpoint.model),
                Some(thinking.as_str()),
                json!({
                    "turn": turn,
                    "ttft_ms": resp.ttft_ms,
                    "latency_ms": resp.latency_ms,
                    "finish_reason": resp.finish_reason,
                    "usage": resp.usage,
                    "tool_call_count": resp.parsed.tool_calls.len(),
                    "truncated_tool_call": resp.parsed.truncated_tool_call,
                    "is_empty": resp.parsed.is_empty,
                }),
            );

            self.ctx.append_assistant(resp.raw_content.clone());

            // Stall taxonomy mitigation 1: severed/truncated tool calls
            if resp.parsed.truncated_tool_call {
                self.trace.stats.truncated_tool_calls += 1;
                consecutive_empty_turns += 1;
                let msg = "Warning: your previous `<tool_call>` was truncated or malformed JSON. Emit smaller, valid `<tool_call>` JSON payloads within output headroom.";
                self.ctx.append_user(msg);
                if let Some(ref tx) = event_tx {
                    let _ = tx.send(UiEvent::Warning(msg.to_owned()));
                }
            } else if resp.parsed.is_empty {
                // Stall taxonomy mitigation 2: empty reasoning turns
                self.trace.stats.empty_turns += 1;
                consecutive_empty_turns += 1;
                let msg = "Warning: empty response with no visible text or tool call. Either invoke an allowed tool or summarize your result.";
                self.ctx.append_user(msg);
                if let Some(ref tx) = event_tx {
                    let _ = tx.send(UiEvent::Warning(msg.to_owned()));
                }
            } else {
                consecutive_empty_turns = 0;
            }

            if resp.parsed.tool_calls.is_empty() {
                if !resp.parsed.is_empty && !resp.parsed.truncated_tool_call {
                    if self.phase == Phase::Exec && !self.options.is_swarm_worker {
                        self.ctx.append_user(
                            "Continue with the next tool call or invoke `task_complete` once verification passes.",
                        );
                    } else if self.phase == Phase::Plan || self.phase == Phase::Recover {
                        self.ctx
                            .append_user("Please finalize your plan by invoking `plan_submit`.");
                    }
                }
                if consecutive_empty_turns >= self.config.escalation.max_empty_turns
                    && self.phase == Phase::Exec
                {
                    if self
                        .transition_to_recover(
                            "consecutive empty or truncated turns",
                            &mut recoveries_used,
                            event_tx.as_ref(),
                        )
                        .await
                        .is_err()
                    {
                        self.phase = Phase::Failed;
                        final_summary = "Exceeded max_recoveries after repeated stalls".to_owned();
                        break;
                    }
                    consecutive_empty_turns = 0;
                }
                continue;
            }

            let mut phase_changed = false;
            for call in &resp.parsed.tool_calls {
                if let Some(ref tx) = event_tx {
                    let _ = tx.send(UiEvent::ToolCall {
                        phase: self.phase,
                        name: call.name.clone(),
                        arguments: call.arguments.clone(),
                    });
                }

                let exec_res = self.executor.execute(self.phase, call).await;

                if call.name == "fs_edit" {
                    self.trace.stats.edit_attempts += 1;
                    if exec_res.is_edit_rejection {
                        self.trace.stats.edit_rejections += 1;
                        consecutive_edit_rejections += 1;
                    } else {
                        consecutive_edit_rejections = 0;
                    }
                }
                if call.name == "shell_exec" {
                    self.trace.stats.shell_runs += 1;
                    if exec_res.is_test_failure {
                        self.trace.stats.shell_failures += 1;
                        consecutive_test_failures += 1;
                    } else {
                        consecutive_test_failures = 0;
                    }
                }

                let mut observation_text = exec_res.output.clone();
                let mut is_err = exec_res.is_error;

                match exec_res.control {
                    ToolControlSignal::SubmitPlan(plan) => {
                        let todo = plan.to_todo_markdown();
                        let _ = std::fs::write(self.session_dir.join("todo.md"), &todo);
                        let _ = std::fs::write(
                            self.session_dir.join("plan.json"),
                            serde_json::to_string_pretty(&plan).unwrap_or_default(),
                        );
                        self.plan = Some(plan);
                        if self.options.plan_only {
                            self.phase = Phase::Done;
                            final_summary = "Plan generated (--plan-only).".to_owned();
                            phase_changed = true;
                        } else {
                            self.transition_phase(
                                Phase::Exec,
                                "plan_submit accepted",
                                event_tx.as_ref(),
                            )
                            .await?;
                            consecutive_edit_rejections = 0;
                            consecutive_test_failures = 0;
                            consecutive_empty_turns = 0;
                            phase_changed = true;
                        }
                    }
                    ToolControlSignal::EscalateRecover(reason) => {
                        if self
                            .transition_to_recover(&reason, &mut recoveries_used, event_tx.as_ref())
                            .await
                            .is_err()
                        {
                            self.phase = Phase::Failed;
                            final_summary = format!("Exceeded max_recoveries: {reason}");
                        }
                        phase_changed = true;
                    }
                    ToolControlSignal::TaskComplete(summary) => {
                        self.phase = Phase::Done;
                        final_summary = summary;
                        phase_changed = true;
                    }
                    ToolControlSignal::SubmitResults(val) => {
                        if let Some(ref schema) = self.options.worker_output_schema {
                            if let Err(err) = validate_json_against_schema(&val, schema) {
                                is_err = true;
                                observation_text = format!(
                                    "submit_results schema validation failed: {err}. Fix your JSON payload and call submit_results again."
                                );
                            } else {
                                swarm_submitted_results = Some(val);
                                self.phase = Phase::Done;
                                final_summary = "Swarm subtask completed and validated.".to_owned();
                                phase_changed = true;
                            }
                        } else {
                            swarm_submitted_results = Some(val);
                            self.phase = Phase::Done;
                            final_summary = "Swarm subtask completed.".to_owned();
                            phase_changed = true;
                        }
                    }
                    ToolControlSignal::DispatchSwarm(tasks) => {
                        let coord = SwarmCoordinator::new(
                            self.config.clone(),
                            self.repo_root.clone(),
                            self.executor.approver.clone(),
                        );
                        match Box::pin(coord.run_tasks(tasks, event_tx.clone())).await {
                            Ok(report) => {
                                observation_text =
                                    serde_json::to_string_pretty(&report).unwrap_or_default();
                            }
                            Err(e) => {
                                is_err = true;
                                observation_text = format!("swarm_dispatch failed: {e}");
                            }
                        }
                    }
                    ToolControlSignal::None => {}
                }

                self.trace.log(
                    "tool_result",
                    self.phase,
                    Some(&endpoint.model),
                    None,
                    json!({
                        "tool": call.name,
                        "is_error": is_err,
                        "target": exec_res.target_hint,
                    }),
                );

                if let Some(ref tx) = event_tx {
                    let preview: String = observation_text.chars().take(180).collect();
                    let _ = tx.send(UiEvent::ToolResult {
                        phase: self.phase,
                        name: call.name.clone(),
                        is_error: is_err,
                        summary: preview,
                    });
                }

                self.ctx.append_tool_observation(
                    call.id.clone(),
                    call.name.clone(),
                    exec_res.target_hint,
                    observation_text,
                    is_err,
                );

                if matches!(self.phase, Phase::Done | Phase::Failed) {
                    break;
                }
            }

            if matches!(self.phase, Phase::Done | Phase::Failed) {
                break;
            }

            // Deterministic escalation rules from EXEC -> RECOVER
            if !phase_changed && self.phase == Phase::Exec {
                let escalate_reason = if consecutive_edit_rejections
                    >= self.config.escalation.max_consecutive_edit_rejections
                {
                    Some(format!(
                        "{consecutive_edit_rejections} consecutive edit-hash rejections"
                    ))
                } else if consecutive_test_failures
                    >= self.config.escalation.max_consecutive_test_failures
                {
                    Some(format!(
                        "{consecutive_test_failures} consecutive shell/test failures"
                    ))
                } else {
                    None
                };

                if let Some(reason) = escalate_reason {
                    if self
                        .transition_to_recover(&reason, &mut recoveries_used, event_tx.as_ref())
                        .await
                        .is_err()
                    {
                        self.phase = Phase::Failed;
                        final_summary = format!("Exceeded max_recoveries after: {reason}");
                        break;
                    }
                    consecutive_edit_rejections = 0;
                    consecutive_test_failures = 0;
                }
            }
        }

        if !matches!(self.phase, Phase::Done | Phase::Failed) {
            self.phase = Phase::Failed;
            final_summary = format!(
                "Reached max_turns ({}) without completion",
                self.config.context_budget.max_turns
            );
        }

        self.trace.stats.egress_blocked = self.egress_proxy.blocked_count();
        self.trace.log(
            "session_end",
            self.phase,
            None,
            None,
            json!({"summary": final_summary, "stats": self.trace.stats}),
        );

        let outcome = SessionOutcome {
            session_id: self.session_id.clone(),
            final_phase: self.phase,
            summary: final_summary,
            plan: self.plan.clone(),
            swarm_submitted_results,
            trace_path: self.trace.path().to_path_buf(),
            stats: self.trace.stats.clone(),
        };
        if let Some(ref tx) = event_tx {
            let _ = tx.send(UiEvent::Done(Box::new(outcome.clone())));
        }
        Ok(outcome)
    }

    async fn transition_to_recover(
        &mut self,
        reason: &str,
        recoveries_used: &mut usize,
        event_tx: Option<&mpsc::UnboundedSender<UiEvent>>,
    ) -> Result<()> {
        *recoveries_used += 1;
        if *recoveries_used > self.config.escalation.max_recoveries {
            anyhow::bail!("max_recoveries exceeded");
        }
        self.transition_phase(Phase::Recover, reason, event_tx)
            .await?;

        let diff = git_diff(&self.worktree, false)
            .await
            .unwrap_or_else(|_| "(git diff unavailable)".to_owned());
        let diff_trimmed: String = diff.chars().take(4000).collect();
        self.ctx.append_user(format!(
            "RECOVER MODE TRIGGERED ({reason}). Review the failure trace above and current git diff below, then invoke `plan_submit` with a revised plan:\n```diff\n{diff_trimmed}\n```"
        ));
        Ok(())
    }

    async fn transition_phase(
        &mut self,
        next: Phase,
        reason: &str,
        event_tx: Option<&mpsc::UnboundedSender<UiEvent>>,
    ) -> Result<()> {
        let prev = self.phase;
        let (role, endpoint) = self.endpoint_for_phase(next);
        let thinking = self
            .options
            .thinking_override
            .unwrap_or(endpoint.thinking_effort);
        let swap_ms = if let Some(swap) = self.residency.ensure_active(role).await? {
            self.trace.stats.model_swaps += 1;
            self.trace.stats.total_swap_ms += swap.latency_ms;
            swap.latency_ms
        } else {
            0
        };
        self.phase = next;
        self.trace.log_phase_transition(
            prev,
            next,
            &endpoint.model,
            thinking.as_str(),
            swap_ms,
            reason,
        );
        if let Some(tx) = event_tx {
            let _ = tx.send(UiEvent::PhaseTransition {
                from: prev,
                to: next,
                model: endpoint.model,
                thinking: thinking.as_str().to_owned(),
                swap_ms,
                reason: reason.to_owned(),
            });
        }
        Ok(())
    }

    fn endpoint_for_phase(&self, phase: Phase) -> (ActiveRole, EndpointSpec) {
        match phase {
            Phase::Plan | Phase::Recover => (ActiveRole::Planner, self.config.planner.clone()),
            Phase::Exec | Phase::Done | Phase::Failed => {
                (ActiveRole::Executor, self.config.executor.clone())
            }
        }
    }

    async fn build_runtime_tail(&self) -> RuntimeStateTail {
        let branch = git_branch(&self.worktree).await;
        let dirty_files = git_status_lines(&self.worktree).await.unwrap_or_default();
        let todo_markdown = self
            .plan
            .as_ref()
            .map(PlanArtifact::to_todo_markdown)
            .unwrap_or_default();
        let allowed_tool_names = tools_for_phase(
            &self.executor.specs,
            self.phase,
            self.options.is_swarm_worker,
        )
        .into_iter()
        .map(|t| t.name.clone())
        .collect();

        RuntimeStateTail {
            phase: self.phase,
            repo_root: self.repo_root.clone(),
            worktree_path: self.worktree.clone(),
            git_branch: branch,
            dirty_files,
            pinned_rules: self.executor.skills.pinned_rules.clone(),
            todo_markdown,
            allowed_tool_names,
        }
    }
}
