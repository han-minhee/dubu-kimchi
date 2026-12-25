use std::collections::BTreeSet;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::{mpsc, watch};
use uuid::Uuid;

use crate::config::{
    BackendKind, CompactionMode, Config, EndpointSpec, PlanReviewPolicy, ThinkingEffort,
    VisionRouting,
};
use crate::context::epoch::{CompactionReport, ContextManager, RuntimeStateTail};
use crate::context::prefix::FrozenPrefix;
use crate::llm::client::{
    ChatRequest, ChatResponse, LlmClient, PreflightReport, StreamDelta, is_context_overflow_error,
};
use crate::llm::limits::{ApiLimitTracker, BudgetCheckOutcome, estimate_usage_usd};
use crate::llm::sleep_swap::{ActiveRole, ResidencyManager};
use crate::orchestrator::swarm::SwarmCoordinator;
use crate::orchestrator::trace::{TraceLogger, TraceStats};
use crate::path_util::normalize_path;
use crate::runtime::artifacts::{ArtifactStore, SessionSnapshot, TranscriptLogger};
use crate::runtime::checkpoints::{CheckpointEntry, CheckpointStore, RewindMode};
use crate::runtime::hooks::{HookDecision, HookEvent, HookRunner};
use crate::runtime::interaction::{
    ArtifactFeedbackDecision, HeadlessInteraction, SharedInteraction,
};
use crate::runtime::messaging::{AgentMessage, MessageHub, now_ms};
use crate::runtime::subagents::SubagentManager;
use crate::runtime::tasks::TaskManager;
use crate::sandbox::egress::EgressProxy;
use crate::sandbox::os::SandboxedRunner;
use crate::sandbox::policy::{PermissionStore, SharedApprover};
use crate::tools::git::{git_branch, git_diff, git_repo_root, git_status_lines};
use crate::tools::registry::{
    ToolControlSignal, ToolExecutor, builtin_tool_specs, tools_for_phase_filtered,
    validate_json_against_schema,
};
use crate::tools::skills::SkillCatalog;
use crate::types::{
    ArtifactMetadata, ImageAttachment, Phase, PlanArtifact, PlanStep, render_steps_markdown,
};

#[derive(Debug)]
pub struct CompactCommand {
    pub instructions: Option<String>,
    pub deterministic: bool,
    pub reply_tx: Option<tokio::sync::oneshot::Sender<Result<Option<CompactionReport>>>>,
}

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
    FileDiff {
        path: String,
        strategy: String,
        diff: String,
    },
    FocusUpdated(String),
    StepsUpdated(Vec<PlanStep>),
    ArtifactWritten {
        path: PathBuf,
        metadata: Box<ArtifactMetadata>,
    },
    PlanReviewTriggered {
        invocations: usize,
    },
    SystemNotification {
        sender: String,
        title: String,
    },
    SubagentEvent {
        conversation_id: String,
        role: String,
        state: String,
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
    pub read_only_only: bool,
    pub worker_output_schema: Option<Value>,
    pub session_id: Option<String>,
    pub cancel_rx: Option<watch::Receiver<bool>>,
}

impl Default for OrchestratorOptions {
    fn default() -> Self {
        Self {
            plan_only: false,
            stream: true,
            thinking_override: None,
            start_phase: Phase::Plan,
            is_swarm_worker: false,
            read_only_only: false,
            worker_output_schema: None,
            session_id: None,
            cancel_rx: None,
        }
    }
}

pub struct Orchestrator {
    pub config: Config,
    pub worktree: PathBuf,
    pub repo_root: PathBuf,
    pub session_id: String,
    pub agent_id: String,
    pub session_dir: PathBuf,
    pub phase: Phase,
    pub goal: String,
    pub focus: Option<String>,
    pub steps: Vec<PlanStep>,
    pub plan: Option<PlanArtifact>,
    pub exec_invocations_since_review: usize,
    pub plan_reviews_done: usize,
    pub preflight_done: bool,
    pub created_ms: u128,
    pub ctx: ContextManager,
    pub trace: TraceLogger,
    pub transcript: TranscriptLogger,
    pub hub: MessageHub,
    pub tasks: TaskManager,
    pub artifacts: ArtifactStore,
    pub subagents: Arc<SubagentManager>,
    pub checkpoints: Arc<Mutex<CheckpointStore>>,
    pub permissions: Arc<RwLock<PermissionStore>>,
    pub hooks: Arc<HookRunner>,
    pub limit_tracker: Arc<ApiLimitTracker>,
    pub client: LlmClient,
    pub residency: ResidencyManager,
    pub executor: ToolExecutor,
    pub egress_proxy: EgressProxy,
    pub options: OrchestratorOptions,
    pub user_interrupt_rx: Option<mpsc::UnboundedReceiver<String>>,
    pub compact_rx: Option<mpsc::UnboundedReceiver<CompactCommand>>,
    active_subdir_rules_shared: Arc<Mutex<BTreeSet<PathBuf>>>,
    parent_session_id: Option<String>,
    forked_from_turn: Option<usize>,
    pending_resume_warning: Option<String>,
    cached_git_branch: String,
    cached_dirty_files: Vec<String>,
    git_state_dirty: bool,
}

#[derive(Default)]
struct TurnLoopState {
    consecutive_edit_rejections: usize,
    consecutive_test_failures: usize,
    consecutive_empty_turns: usize,
    recoveries_used: usize,
    adaptive_thinking: Option<ThinkingEffort>,
    plan_review_due: bool,
    plan_review_notice_sent: bool,
    pending_attached_images: Vec<ImageAttachment>,
    final_summary: String,
    swarm_submitted_results: Option<Value>,
}

impl Orchestrator {
    pub async fn create(
        config: Config,
        worktree: &Path,
        approver: SharedApprover,
        options: OrchestratorOptions,
    ) -> Result<Self> {
        Self::create_with_runtime(
            config,
            worktree,
            approver,
            Arc::new(HeadlessInteraction),
            options,
            None,
        )
        .await
    }

    pub async fn create_with_runtime(
        config: Config,
        worktree: &Path,
        approver: SharedApprover,
        interaction: SharedInteraction,
        options: OrchestratorOptions,
        hub_opt: Option<MessageHub>,
    ) -> Result<Self> {
        Self::create_internal(
            config,
            worktree,
            approver,
            interaction,
            options,
            hub_opt,
            0,
            None,
            false,
        )
        .await
    }

    pub(crate) async fn create_with_runtime_and_limits(
        config: Config,
        worktree: &Path,
        approver: SharedApprover,
        interaction: SharedInteraction,
        options: OrchestratorOptions,
        hub_opt: Option<MessageHub>,
        limit_tracker_opt: Option<Arc<ApiLimitTracker>>,
    ) -> Result<Self> {
        Self::create_internal(
            config,
            worktree,
            approver,
            interaction,
            options,
            hub_opt,
            0,
            limit_tracker_opt,
            false,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn create_internal(
        config: Config,
        worktree: &Path,
        approver: SharedApprover,
        interaction: SharedInteraction,
        mut options: OrchestratorOptions,
        hub_opt: Option<MessageHub>,
        start_step_index: usize,
        limit_tracker_opt: Option<Arc<ApiLimitTracker>>,
        preserve_start_phase: bool,
    ) -> Result<Self> {
        if !preserve_start_phase
            && !options.plan_only
            && options.start_phase == Phase::Plan
            && config.orchestrator.skip_initial_plan
        {
            options.start_phase = Phase::Exec;
        }
        let worktree = normalize_path(
            &std::fs::canonicalize(worktree).unwrap_or_else(|_| worktree.to_path_buf()),
        );
        let repo_root = git_repo_root(&worktree).await;
        let session_id = options
            .session_id
            .clone()
            .unwrap_or_else(|| Uuid::new_v4().to_string()[..8].to_owned());
        let agent_id = if options.session_id.is_some() {
            session_id.clone()
        } else {
            "coordinator".to_owned()
        };
        let session_dir = worktree
            .join(".dubu-kimchi")
            .join("sessions")
            .join(&session_id);
        let obs_dir = session_dir.join("obs");

        let skills = SkillCatalog::discover(&worktree);
        let mut specs = builtin_tool_specs();
        let worker_tools = config
            .swarm
            .worker_tools
            .as_ref()
            .filter(|_| options.is_swarm_worker);
        let prefix = if let Some(allowed) = worker_tools {
            specs.retain(|tool| tool.name != "task_complete" && tool.name != "swarm_dispatch");
            for name in allowed {
                if !specs.iter().any(|tool| tool.name == *name) {
                    bail!("Unknown or unavailable swarm worker tool: {name}");
                }
            }
            specs.retain(|tool| {
                matches!(
                    tool.name.as_str(),
                    "submit_results" | "enter_plan_mode" | "exit_plan_mode"
                ) || allowed.contains(&tool.name)
            });
            FrozenPrefix::build_for_swarm(&skills.index_entries(), &specs)
        } else {
            FrozenPrefix::build(&skills.index_entries(), &specs)
        };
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

        let transcript = TranscriptLogger::create(&session_dir, start_step_index)?;
        let hub = hub_opt.unwrap_or_else(|| MessageHub::new(session_dir.join("messages")));
        hub.register_inbox(&agent_id);
        let tasks = TaskManager::new(session_dir.join("tasks"), hub.clone());
        let artifacts = ArtifactStore::new(&session_dir);
        let limit_tracker = limit_tracker_opt
            .unwrap_or_else(|| ApiLimitTracker::new(config.api_limits.clone(), &worktree));
        let subagents = Arc::new(
            SubagentManager::new(
                config.clone(),
                worktree.clone(),
                repo_root.clone(),
                session_dir.clone(),
                hub.clone(),
                Arc::clone(&approver),
                Arc::clone(&interaction),
            )
            .with_limit_tracker(Arc::clone(&limit_tracker)),
        );

        let ctx = ContextManager::new(
            prefix,
            config.context_budget.observation_window_m,
            config.context_budget.epoch_compaction_threshold,
            obs_dir,
        )
        .with_compaction_options(
            config.context_budget.min_observation_window_m,
            config.context_budget.strip_old_thinking_on_compact,
        );

        let egress_proxy = EgressProxy::start_with_blocked_ports(
            config.egress.clone(),
            config.egress.blocked_localhost_ports.clone(),
        )
        .await?;
        let proxy_url = egress_proxy.proxy_url();
        let client = LlmClient::with_limits(Arc::clone(&limit_tracker));
        let residency = ResidencyManager::new(
            config.topology,
            config.sleep_mode.clone(),
            config.planner.clone(),
            config.executor.clone(),
            client.clone(),
        );

        let checkpoints = Arc::new(Mutex::new(CheckpointStore::load_or_new(&session_dir)));
        let permissions = Arc::new(RwLock::new(PermissionStore::load(
            &worktree,
            &config.permissions,
        )));
        let hooks = Arc::new(HookRunner::load(&worktree, &config.hooks));
        let active_subdir_rules_shared = Arc::new(Mutex::new(BTreeSet::new()));

        let executor = ToolExecutor {
            agent_id: agent_id.clone(),
            worktree: worktree.clone(),
            specs,
            skills,
            approver,
            interaction,
            runner: SandboxedRunner::new().with_require_isolation(config.sandbox_require_isolation),
            proxy_url: Some(proxy_url),
            lsp_command: config.lsp_command.clone(),
            max_output_chars: config.context_budget.max_tool_output_chars.max(1024),
            max_image_bytes: config.vision.max_image_bytes.max(1024),
            default_image_detail: config.vision.default_detail,
            is_swarm_worker: options.is_swarm_worker,
            read_only_only: options.read_only_only,
            hub: hub.clone(),
            tasks: tasks.clone(),
            artifacts: artifacts.clone(),
            subagents: Arc::clone(&subagents),
            default_wait_ms: config.orchestrator.default_wait_ms_before_async,
            session_dir: None,
            checkpoints: None,
            permissions: None,
            hooks: None,
            active_subdir_rules: None,
            obs_spill_seq: None,
        }
        .with_session_dir(session_dir.clone())
        .with_checkpoints(Arc::clone(&checkpoints))
        .with_permissions(Arc::clone(&permissions))
        .with_hooks(Arc::clone(&hooks))
        .with_active_subdir_rules(Arc::clone(&active_subdir_rules_shared));

        Ok(Self {
            config,
            worktree,
            repo_root,
            session_id,
            agent_id,
            session_dir,
            phase: options.start_phase,
            goal: String::new(),
            focus: None,
            steps: Vec::new(),
            plan: None,
            exec_invocations_since_review: 0,
            plan_reviews_done: 0,
            preflight_done: false,
            created_ms: now_ms(),
            ctx,
            trace,
            transcript,
            hub,
            tasks,
            artifacts,
            subagents,
            checkpoints,
            permissions,
            hooks,
            limit_tracker,
            client,
            residency,
            executor,
            egress_proxy,
            options,
            user_interrupt_rx: None,
            compact_rx: None,
            active_subdir_rules_shared,
            parent_session_id: None,
            forked_from_turn: None,
            pending_resume_warning: None,
            cached_git_branch: String::new(),
            cached_dirty_files: Vec::new(),
            git_state_dirty: true,
        })
    }

    /// Resume a persisted session from `<worktree>/.dubu-kimchi/sessions/<session_id>/state.json`,
    /// preserving non-terminal `Phase` (unless overridden by `options.start_phase`), stats,
    /// plan review count, agent id, turns, steps, focus, and epoch state.
    pub async fn resume(
        config: Config,
        worktree: &Path,
        session_id: &str,
        approver: SharedApprover,
        interaction: SharedInteraction,
        mut options: OrchestratorOptions,
    ) -> Result<Self> {
        let snap = SessionSnapshot::load(worktree, session_id)?;
        if snap.research.is_some() {
            bail!("open the saved research report or start a new research session");
        }
        options.session_id = Some(snap.session_id.clone());
        let preserve_phase = if options.start_phase == Phase::Plan
            && !matches!(snap.phase, Phase::Done | Phase::Failed)
        {
            options.start_phase = snap.phase;
            true
        } else {
            false
        };

        let mut orch = Self::create_internal(
            config,
            worktree,
            approver,
            interaction,
            options,
            None,
            snap.transcript_step_index,
            None,
            preserve_phase,
        )
        .await?;

        orch.goal = snap.goal;
        orch.focus = snap.focus;
        orch.steps = snap.steps;
        orch.plan = snap.plan;
        orch.exec_invocations_since_review = snap.exec_invocations_since_review;
        orch.plan_reviews_done = snap.plan_reviews_done;
        orch.parent_session_id = snap.parent_session_id;
        orch.forked_from_turn = snap.forked_from_turn;
        orch.created_ms = snap.created_ms;

        if let Some(ref saved_agent_id) = snap.agent_id
            && !saved_agent_id.trim().is_empty()
            && saved_agent_id != &orch.agent_id
        {
            orch.agent_id = saved_agent_id.clone();
            orch.executor.agent_id = saved_agent_id.clone();
            orch.hub.register_inbox(saved_agent_id);
        }

        let current_prefix_sha = orch.ctx.prefix.sha256.clone();
        if let Some(ref saved_prefix) = snap.prefix_sha256
            && saved_prefix != &current_prefix_sha
        {
            let msg = format!(
                "Prefix SHA-256 drift detected on resume (saved {saved_prefix}, current {current_prefix_sha})"
            );
            orch.trace.log(
                "prefix_drift_warning",
                orch.phase,
                None,
                None,
                json!({
                    "saved_prefix_sha256": saved_prefix,
                    "current_prefix_sha256": current_prefix_sha,
                }),
            );
            orch.pending_resume_warning = Some(msg);
        }

        let mut restored_stats = snap.stats;
        if restored_stats.prefix_sha256.is_empty() {
            restored_stats.prefix_sha256 = current_prefix_sha;
        }
        orch.trace.stats = restored_stats;

        orch.ctx.restore_turns(snap.epoch, snap.turns);
        orch.active_subdir_rules_shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        Ok(orch)
    }

    #[must_use]
    pub fn list_checkpoints(&self) -> Vec<CheckpointEntry> {
        self.checkpoints
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .list()
            .to_vec()
    }

    pub fn rewind(&mut self, mode: RewindMode, target_checkpoint_id: usize) -> Result<Vec<String>> {
        let (target_turn_index, restored_files) = {
            let mut cp = self
                .checkpoints
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let turn_index = cp
                .list()
                .iter()
                .find(|e| e.id == target_checkpoint_id)
                .map(|e| e.turn_index)
                .ok_or_else(|| anyhow::anyhow!("unknown checkpoint id {target_checkpoint_id}"))?;
            let files = match mode {
                RewindMode::FilesOnly | RewindMode::Both => {
                    cp.rewind_files(&self.worktree, target_checkpoint_id)?
                }
                RewindMode::ChatOnly => Vec::new(),
            };
            (turn_index, files)
        };

        if matches!(mode, RewindMode::ChatOnly | RewindMode::Both) {
            let kept = self
                .ctx
                .turns()
                .iter()
                .filter(|t| t.index < target_turn_index)
                .cloned()
                .collect();
            self.ctx.restore_turns(self.ctx.epoch, kept);
            self.active_subdir_rules_shared
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clear();
        }
        if matches!(mode, RewindMode::FilesOnly | RewindMode::Both) {
            self.git_state_dirty = true;
        }
        self.save_snapshot();
        Ok(restored_files)
    }

    pub fn redo(&mut self) -> Result<Vec<String>> {
        let restored = self
            .checkpoints
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .redo_files(&self.worktree)?;
        self.git_state_dirty = true;
        self.save_snapshot();
        Ok(restored)
    }

    pub async fn shutdown(&self) {
        self.tasks.kill_all();
        let _ = self.subagents.kill_all().await;
    }

    pub fn run_task_boxed<'a>(
        &'a mut self,
        goal: &'a str,
        event_tx: Option<mpsc::UnboundedSender<UiEvent>>,
    ) -> Pin<Box<dyn Future<Output = Result<SessionOutcome>> + Send + 'a>> {
        Box::pin(self.run_task(goal, event_tx))
    }

    pub async fn run_preflight(
        &mut self,
        event_tx: Option<&mpsc::UnboundedSender<UiEvent>>,
    ) -> Result<()> {
        if self.preflight_done || self.config.skip_preflight {
            self.preflight_done = true;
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
            || self.config.executor.model != self.config.planner.model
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
        if let Some(ref v_ep) = self.config.vision.endpoint
            && (v_ep.base_url != self.config.planner.base_url
                || v_ep.backend != self.config.planner.backend
                || v_ep.model != self.config.planner.model)
            && (v_ep.base_url != self.config.executor.base_url
                || v_ep.backend != self.config.executor.backend
                || v_ep.model != self.config.executor.model)
        {
            let v_report = self
                .client
                .preflight(v_ep, &self.config.context_budget)
                .await?;
            self.trace.log(
                "preflight",
                self.phase,
                Some(&v_ep.model),
                None,
                serde_json::to_value(&v_report)?,
            );
            if let Some(tx) = event_tx {
                let _ = tx.send(UiEvent::Preflight(v_report));
            }
        }
        self.preflight_done = true;
        Ok(())
    }

    pub async fn run_task(
        &mut self,
        goal: &str,
        event_tx: Option<mpsc::UnboundedSender<UiEvent>>,
    ) -> Result<SessionOutcome> {
        self.run_task_with_images(goal, Vec::new(), event_tx).await
    }

    pub async fn run_task_with_images(
        &mut self,
        goal: &str,
        images: Vec<ImageAttachment>,
        event_tx: Option<mpsc::UnboundedSender<UiEvent>>,
    ) -> Result<SessionOutcome> {
        self.run_preflight(event_tx.as_ref()).await?;

        if let Some(warning) = self.pending_resume_warning.take()
            && let Some(ref tx) = event_tx
        {
            let _ = tx.send(UiEvent::Warning(warning));
        }

        if self.goal.is_empty() {
            self.goal = goal.to_owned();
        }
        // Emit the initial runtime state before the task prompt so models never mistake
        // a trailing `<runtime_state>` block for a promptless system message.
        if self.ctx.turns().is_empty() {
            let initial_tail = self.build_runtime_tail().await;
            self.ctx.ensure_state_tail(&initial_tail);
        }
        let user_turn_index = self.next_turn_record_index();
        self.checkpoints
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .begin_turn(user_turn_index, &truncate_chars(goal, 80));
        if images.is_empty() {
            self.ctx.append_user(goal.to_owned());
        } else {
            self.ctx.append_user_with_images(goal.to_owned(), images);
        }
        self.transcript
            .record_step("USER_EXPLICIT", "USER_INPUT", None, None, None, None, goal);
        self.trace
            .log("task_start", self.phase, None, None, json!({"goal": goal}));

        let session_started = Instant::now();
        let max_session_secs = self.config.context_budget.session_timeout_secs;
        let mut state = TurnLoopState::default();

        for turn in 0..self.config.context_budget.max_turns {
            if self.is_cancelled() {
                self.mark_cancelled(&mut state, event_tx.as_ref());
                break;
            }
            if session_started.elapsed().as_secs() >= max_session_secs {
                self.phase = Phase::Failed;
                state.final_summary = format!("Session exceeded timeout of {max_session_secs}s");
                break;
            }

            self.poll_turn_interrupts_and_reviews(&mut state, event_tx.as_ref())
                .await?;

            // Pillar 2: verify Token-0 prefix byte-for-byte invariance before every turn.
            self.trace.stats.prefix_invariance_checks += 1;
            if let Err(e) = self.ctx.prefix.verify_invariant() {
                self.trace.stats.prefix_invariance_violations += 1;
                return Err(e);
            }

            if self
                .compact_context(false, None, false, event_tx.as_ref())
                .await?
                .is_none()
            {
                let tail = self.build_runtime_tail().await;
                self.ctx.ensure_state_tail(&tail);
            }

            let (mut role, mut endpoint) = self.endpoint_for_phase(self.phase);
            let mut role_name = match role {
                ActiveRole::Planner => "planner",
                ActiveRole::Executor => "executor",
            };

            match self.limit_tracker.check_budget(role_name, &endpoint) {
                Ok(BudgetCheckOutcome::Proceed { warnings }) => {
                    for w in warnings {
                        self.trace.log(
                            "budget_warning",
                            self.phase,
                            Some(&endpoint.model),
                            None,
                            json!({"role": role_name, "warning": w}),
                        );
                        if let Some(ref tx) = event_tx {
                            let _ = tx.send(UiEvent::Warning(w));
                        }
                    }
                }
                Ok(BudgetCheckOutcome::DowngradeToExecutor { reason }) => {
                    let msg = format!(
                        "API budget downgrade ({reason}); routing turn to executor `{}`",
                        self.config.executor.model
                    );
                    self.trace.log(
                        "budget_downgrade",
                        self.phase,
                        Some(&self.config.executor.model),
                        None,
                        json!({"from_role": role_name, "reason": reason}),
                    );
                    if let Some(ref tx) = event_tx {
                        let _ = tx.send(UiEvent::Warning(msg));
                    }
                    role = ActiveRole::Executor;
                    role_name = "executor";
                    endpoint = self.config.executor.clone();
                }
                Err(err) => {
                    self.phase = Phase::Failed;
                    state.final_summary = format!("{err:#}");
                    break;
                }
            }

            let eff_budget = endpoint.effective_budget(&self.config.context_budget);
            let raw_thinking = state
                .adaptive_thinking
                .or(self.options.thinking_override)
                .unwrap_or(endpoint.thinking_effort);
            let thinking = endpoint.effective_thinking_effort(raw_thinking);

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

            let permit = self
                .limit_tracker
                .acquire_permit(
                    role_name,
                    &endpoint,
                    Duration::from_secs(eff_budget.turn_timeout_secs.max(10)),
                )
                .await?;
            let mut cancel_rx = self.options.cancel_rx.clone();
            let resp = tokio::select! {
                () = wait_cancelled(cancel_rx.as_mut()) => {
                    drop(permit);
                    self.mark_cancelled(&mut state, event_tx.as_ref());
                    break;
                }
                res = self.chat_turn_with_overflow_retry(
                    &endpoint,
                    &eff_budget,
                    thinking,
                    state.plan_review_due,
                    event_tx.as_ref(),
                ) => res?,
            };
            drop(permit);

            self.limit_tracker
                .record_call(role_name, &endpoint, &resp.usage, resp.images_sent);
            self.trace.stats.turns += 1;
            self.trace.stats.total_estimated_usd +=
                estimate_usage_usd(&endpoint.limits, &resp.usage);
            self.trace.stats.images_sent += resp.images_sent;
            self.trace.record_usage(&resp.usage);
            self.ctx
                .record_reported_prompt_tokens(resp.usage.prompt_tokens);
            let mut turn_detail = json!({
                "turn": turn,
                "role": role_name,
                "ttft_ms": resp.ttft_ms,
                "latency_ms": resp.latency_ms,
                "finish_reason": resp.finish_reason,
                "usage": resp.usage,
                "images_sent": resp.images_sent,
                "tool_call_count": resp.parsed.tool_calls.len(),
                "truncated_tool_call": resp.parsed.truncated_tool_call,
                "is_empty": resp.parsed.is_empty,
            });
            if !resp.rate_limit_headers.is_empty() {
                turn_detail["rate_limit_headers"] = json!(resp.rate_limit_headers);
            }
            self.trace.log(
                "llm_turn",
                self.phase,
                Some(&endpoint.model),
                Some(thinking.as_str()),
                turn_detail,
            );

            let tc_json = (!resp.parsed.tool_calls.is_empty())
                .then(|| serde_json::to_value(&resp.parsed.tool_calls).ok())
                .flatten();
            self.transcript.record_step(
                "MODEL",
                "PLANNER_RESPONSE",
                Some(&endpoint.model),
                Some(&resp.usage),
                resp.parsed.thinking.as_deref(),
                tc_json.as_ref(),
                &resp.raw_content,
            );

            let replay_tools = endpoint.backend == BackendKind::OpenAiCompat;
            let assistant_msg = if replay_tools && !resp.parsed.tool_calls.is_empty() {
                resp.parsed.content.clone()
            } else if resp.parsed.is_empty && resp.raw_content.trim().is_empty() {
                "[empty response]".to_owned()
            } else {
                resp.raw_content.clone()
            };
            self.ctx.append_assistant(assistant_msg);

            // Stall taxonomy mitigation 1 & 2: truncated tool calls, loops, or empty turns
            if resp.parsed.truncated_tool_call {
                self.trace.stats.truncated_tool_calls += 1;
                state.consecutive_empty_turns += 1;
                let msg = "Warning: your previous `<tool_call>` was truncated or malformed JSON. Emit smaller, valid `<tool_call>` JSON payloads within output headroom.";
                self.ctx.append_user(msg);
                if let Some(ref tx) = event_tx {
                    let _ = tx.send(UiEvent::Warning(msg.to_owned()));
                }
            } else if resp.parsed.is_repetitive_loop {
                self.trace.stats.empty_turns += 1;
                state.consecutive_empty_turns += 1;
                let msg = "Warning: repetitive output loop detected with no tool call. Stop repeating prose and immediately invoke one concrete tool (`fs_read`, `fs_grep`, `fs_edit`, `shell_exec`, or `exit_plan_mode`).";
                self.ctx.append_user(msg);
                if let Some(ref tx) = event_tx {
                    let _ = tx.send(UiEvent::Warning(msg.to_owned()));
                }
            } else if resp.parsed.is_empty {
                self.trace.stats.empty_turns += 1;
                state.consecutive_empty_turns += 1;
                let msg = if resp.finish_reason.as_deref() == Some("length") {
                    state.adaptive_thinking = Some(step_down_thinking(thinking));
                    "Warning: your previous turn exhausted the output token limit during reasoning before producing any text or tool call. Keep reasoning brief and emit the required tool call immediately."
                } else {
                    "Warning: empty response with no visible text or tool call. Either invoke an allowed tool or summarize your result."
                };
                self.ctx.append_user(msg);
                if let Some(ref tx) = event_tx {
                    let _ = tx.send(UiEvent::Warning(msg.to_owned()));
                }
            } else {
                state.consecutive_empty_turns = 0;
            }

            if resp.parsed.tool_calls.is_empty() {
                let waiting_async = !resp.parsed.truncated_tool_call
                    && (self.tasks.active_non_daemon_count() > 0
                        || self.subagents.active_working_count() > 0);
                if waiting_async {
                    // Reactive wakeup (zero polling!): wait for task/timer/subagent notification.
                    let wait_dur =
                        Duration::from_secs(self.config.context_budget.turn_timeout_secs.max(10));
                    let mut cancel_rx = self.options.cancel_rx.clone();
                    let next_msg = tokio::select! {
                        () = wait_cancelled(cancel_rx.as_mut()) => {
                            self.mark_cancelled(&mut state, event_tx.as_ref());
                            break;
                        }
                        msg = self.hub.wait_next(&self.agent_id, wait_dur) => msg,
                    };
                    if let Some(msg) = next_msg {
                        self.ingest_system_notification(msg, event_tx.as_ref());
                        state.consecutive_empty_turns = 0;
                        self.save_snapshot();
                        continue;
                    }
                }

                // Direct planner response for pure questions or post-review completion.
                if self.phase == Phase::Plan
                    && self.config.orchestrator.allow_direct_plan_answer
                    && !self.options.plan_only
                    && !resp.parsed.is_empty
                    && !resp.parsed.truncated_tool_call
                    && !resp.parsed.is_repetitive_loop
                    && resp.finish_reason.as_deref() != Some("length")
                {
                    self.phase = Phase::Done;
                    state.final_summary = resp.parsed.content.clone();
                    self.save_snapshot();
                    break;
                }

                if !resp.parsed.is_empty
                    && !resp.parsed.truncated_tool_call
                    && !resp.parsed.is_repetitive_loop
                {
                    if self.phase == Phase::Exec && !self.options.is_swarm_worker {
                        if state.plan_review_due {
                            self.ctx.append_user(
                                "Call `enter_plan_mode` now to complete the pending plan review.",
                            );
                        } else {
                            self.ctx.append_user(
                                "Continue with the next tool call or invoke `task_complete` once verification passes.",
                            );
                        }
                    } else if self.phase == Phase::Plan || self.phase == Phase::Recover {
                        self.ctx.append_user(
                            "Please finalize your plan by invoking `exit_plan_mode` (or `plan_submit`).",
                        );
                    }
                }
                if state.consecutive_empty_turns >= self.config.escalation.max_empty_turns
                    && self.phase == Phase::Exec
                {
                    match self
                        .transition_to_recover(
                            "consecutive empty or truncated turns",
                            &mut state.recoveries_used,
                            event_tx.as_ref(),
                        )
                        .await
                    {
                        Ok(recover_msg) => {
                            self.ctx.append_user(recover_msg);
                        }
                        Err(_) => {
                            self.phase = Phase::Failed;
                            state.final_summary =
                                "Exceeded max_recoveries after repeated stalls".to_owned();
                            break;
                        }
                    }
                    state.consecutive_empty_turns = 0;
                }
                self.save_snapshot();
                continue;
            }

            state.adaptive_thinking = None;
            let mut phase_changed = false;
            let mut cancelled = false;
            let calls = &resp.parsed.tool_calls;
            let mut idx = 0usize;
            while idx < calls.len() {
                if self.is_cancelled() {
                    self.mark_cancelled(&mut state, event_tx.as_ref());
                    cancelled = true;
                    break;
                }

                let batch_end = if !state.plan_review_due
                    && is_parallel_read_only_tool(&calls[idx].name)
                    && idx + 1 < calls.len()
                    && is_parallel_read_only_tool(&calls[idx + 1].name)
                {
                    let mut end = idx + 2;
                    while end < calls.len() && is_parallel_read_only_tool(&calls[end].name) {
                        end += 1;
                    }
                    end
                } else {
                    idx + 1
                };

                let batch = &calls[idx..batch_end];
                if let Some(ref tx) = event_tx {
                    for call in batch {
                        let _ = tx.send(UiEvent::ToolCall {
                            phase: self.phase,
                            name: call.name.clone(),
                            arguments: call.arguments.clone(),
                        });
                    }
                }

                let exec_results = if batch.len() > 1 {
                    let futs: Vec<
                        Pin<
                            Box<
                                dyn Future<Output = crate::tools::registry::ToolExecutionResult>
                                    + Send
                                    + '_,
                            >,
                        >,
                    > = batch
                        .iter()
                        .map(|call| {
                            Box::pin(
                                self.executor
                                    .execute(self.phase, state.plan_review_due, call),
                            )
                                as Pin<Box<dyn Future<Output = _> + Send + '_>>
                        })
                        .collect();
                    join_futures(futs).await
                } else {
                    vec![
                        self.executor
                            .execute(self.phase, state.plan_review_due, &batch[0])
                            .await,
                    ]
                };
                self.sync_active_subdir_rules();

                for (call, exec_res) in batch.iter().zip(exec_results) {
                    if self.phase == Phase::Exec {
                        self.exec_invocations_since_review += 1;
                    }

                    if matches!(
                        call.name.as_str(),
                        "fs_edit" | "shell_exec" | "swarm_dispatch" | "subagent_invoke"
                    ) {
                        self.git_state_dirty = true;
                    }
                    if call.name == "fs_edit" {
                        self.trace.stats.edit_attempts += 1;
                        if exec_res.is_edit_rejection {
                            self.trace.stats.edit_rejections += 1;
                            state.consecutive_edit_rejections += 1;
                        } else {
                            state.consecutive_edit_rejections = 0;
                        }
                    }
                    if call.name == "shell_exec" {
                        self.trace.stats.shell_runs += 1;
                        if exec_res.is_test_failure {
                            self.trace.stats.shell_failures += 1;
                            state.consecutive_test_failures += 1;
                        } else {
                            state.consecutive_test_failures = 0;
                        }
                    }

                    let mut observation_text = exec_res.output.clone();
                    let mut is_err = exec_res.is_error;
                    let (changed, deferred_user_messages) = self
                        .apply_tool_control_signal(
                            exec_res.control,
                            &mut observation_text,
                            &mut is_err,
                            &mut state,
                            event_tx.as_ref(),
                        )
                        .await?;
                    phase_changed = changed;

                    self.transcript.record_step(
                        "MODEL",
                        "GENERIC",
                        Some(&endpoint.model),
                        None,
                        None,
                        None,
                        &observation_text,
                    );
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
                        if let Some(diff_ev) = exec_res.file_diff {
                            let _ = tx.send(UiEvent::FileDiff {
                                path: diff_ev.path,
                                strategy: diff_ev.strategy,
                                diff: diff_ev.diff,
                            });
                        }
                    }

                    // Always append the tool result BEFORE any follow-up `role:"user"` message
                    // injected by control signals so OpenAI tool-call pairing stays valid.
                    if replay_tools {
                        self.ctx.append_tool_result(
                            call,
                            exec_res.target_hint,
                            observation_text,
                            is_err,
                        );
                    } else {
                        self.ctx.append_tool_observation(
                            &call.id,
                            &call.name,
                            exec_res.target_hint,
                            observation_text,
                            is_err,
                        );
                    }
                    for msg in deferred_user_messages {
                        self.ctx.append_user(msg);
                    }

                    if matches!(self.phase, Phase::Done | Phase::Failed) || phase_changed {
                        break;
                    }
                }

                if matches!(self.phase, Phase::Done | Phase::Failed) || phase_changed {
                    break;
                }
                idx = batch_end;
            }

            if cancelled {
                break;
            }

            if !matches!(self.phase, Phase::Done | Phase::Failed)
                && !state.pending_attached_images.is_empty()
            {
                let imgs = std::mem::take(&mut state.pending_attached_images);
                self.ctx.append_user_with_images(
                    "Attached image(s) from `fs_read_image` for visual inspection.",
                    imgs,
                );
            }

            self.save_snapshot();

            if matches!(self.phase, Phase::Done | Phase::Failed) {
                break;
            }

            // Deterministic escalation rules from EXEC -> RECOVER
            if !phase_changed && self.phase == Phase::Exec {
                let escalate_reason = if state.consecutive_edit_rejections
                    >= self.config.escalation.max_consecutive_edit_rejections
                {
                    Some(format!(
                        "{} consecutive edit-hash rejections",
                        state.consecutive_edit_rejections
                    ))
                } else if state.consecutive_test_failures
                    >= self.config.escalation.max_consecutive_test_failures
                {
                    Some(format!(
                        "{} consecutive shell/test failures",
                        state.consecutive_test_failures
                    ))
                } else {
                    None
                };

                if let Some(reason) = escalate_reason {
                    match self
                        .transition_to_recover(
                            &reason,
                            &mut state.recoveries_used,
                            event_tx.as_ref(),
                        )
                        .await
                    {
                        Ok(recover_msg) => {
                            self.ctx.append_user(recover_msg);
                        }
                        Err(_) => {
                            self.phase = Phase::Failed;
                            state.final_summary =
                                format!("Exceeded max_recoveries after: {reason}");
                            break;
                        }
                    }
                    state.plan_review_due = false;
                    state.plan_review_notice_sent = false;
                    state.consecutive_edit_rejections = 0;
                    state.consecutive_test_failures = 0;
                }
            }
        }

        if !matches!(self.phase, Phase::Done | Phase::Failed) {
            self.phase = Phase::Failed;
            state.final_summary = format!(
                "Reached max_turns ({}) without completion",
                self.config.context_budget.max_turns
            );
        }

        let stop_outcome = self
            .hooks
            .run(
                HookEvent::Stop,
                None,
                &json!({
                    "session_id": self.session_id,
                    "final_phase": self.phase.as_str(),
                    "summary": state.final_summary,
                }),
                &self.worktree,
            )
            .await;
        if !stop_outcome.notes.is_empty() || !matches!(stop_outcome.decision, HookDecision::Allow) {
            self.trace.log(
                "stop_hook",
                self.phase,
                None,
                None,
                json!({
                    "decision": format!("{:?}", stop_outcome.decision),
                    "notes": stop_outcome.notes,
                }),
            );
            if let Some(ref tx) = event_tx {
                match stop_outcome.decision {
                    HookDecision::Block(reason) => {
                        let _ = tx.send(UiEvent::Warning(format!("Stop hook blocked: {reason}")));
                    }
                    HookDecision::Ask(reason) => {
                        let _ = tx.send(UiEvent::Warning(format!("Stop hook note: {reason}")));
                    }
                    HookDecision::Allow => {}
                }
            }
        }

        Ok(self.finish_run(
            state.final_summary,
            state.swarm_submitted_results,
            event_tx.as_ref(),
        ))
    }

    fn ingest_system_notification(
        &mut self,
        msg: AgentMessage,
        event_tx: Option<&mpsc::UnboundedSender<UiEvent>>,
    ) {
        let block = msg.format_system_block();
        self.ctx.append_user(block.clone());
        self.transcript
            .record_step("SYSTEM", "SYSTEM_MESSAGE", None, None, None, None, &block);
        if let Some(tx) = event_tx {
            let _ = tx.send(UiEvent::SystemNotification {
                sender: msg.sender,
                title: msg.title,
            });
        }
    }

    fn persist_plan_and_steps(
        &mut self,
        write_plan_artifact: bool,
        event_tx: Option<&mpsc::UnboundedSender<UiEvent>>,
    ) {
        let _ = std::fs::write(
            self.session_dir.join("steps.json"),
            serde_json::to_string_pretty(&self.steps).unwrap_or_default(),
        );
        let todo = self
            .plan
            .as_ref()
            .map(PlanArtifact::to_todo_markdown)
            .unwrap_or_else(|| render_steps_markdown(&self.steps));
        let _ = std::fs::write(self.session_dir.join("todo.md"), &todo);

        if write_plan_artifact {
            if let Some(ref plan) = self.plan {
                let _ = std::fs::write(
                    self.session_dir.join("plan.json"),
                    serde_json::to_string_pretty(plan).unwrap_or_default(),
                );
                if let Ok((art_path, meta)) = self.artifacts.write_artifact(
                    "plan.md",
                    &format!("{}\n\n{}", plan.summary, todo),
                    "Execution plan",
                    true,
                    false,
                ) && let Some(tx) = event_tx
                {
                    let _ = tx.send(UiEvent::ArtifactWritten {
                        path: art_path,
                        metadata: Box::new(meta),
                    });
                }
            }
        } else if let Some(tx) = event_tx {
            let _ = tx.send(UiEvent::StepsUpdated(self.steps.clone()));
        }
    }

    async fn poll_turn_interrupts_and_reviews(
        &mut self,
        state: &mut TurnLoopState,
        event_tx: Option<&mpsc::UnboundedSender<UiEvent>>,
    ) -> Result<()> {
        let mut pending_interrupts = Vec::new();
        if let Some(ref mut rx) = self.user_interrupt_rx {
            while let Ok(user_msg) = rx.try_recv() {
                pending_interrupts.push(user_msg);
            }
        }
        if !pending_interrupts.is_empty() {
            if self.phase == Phase::Exec {
                self.transition_phase(Phase::Plan, "user message interrupt", event_tx)
                    .await?;
                state.plan_review_due = false;
                state.plan_review_notice_sent = false;
            }
            let turn_index = self.next_turn_record_index();
            self.checkpoints
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .begin_turn(turn_index, &truncate_chars(&pending_interrupts[0], 80));
            for user_msg in pending_interrupts {
                self.ctx.append_user(user_msg.clone());
                self.transcript.record_step(
                    "USER_EXPLICIT",
                    "USER_INPUT",
                    None,
                    None,
                    None,
                    None,
                    &user_msg,
                );
            }
        }

        let mut pending_compacts = Vec::new();
        if let Some(ref mut rx) = self.compact_rx {
            while let Ok(cmd) = rx.try_recv() {
                pending_compacts.push(cmd);
            }
        }
        for cmd in pending_compacts {
            let res = self
                .compact_context(
                    true,
                    cmd.instructions.as_deref(),
                    cmd.deterministic,
                    event_tx,
                )
                .await;
            if let Some(reply) = cmd.reply_tx {
                let _ = reply.send(res);
            }
        }

        let pending_msgs = self.hub.drain_pending(&self.agent_id).await;
        for msg in pending_msgs {
            self.ingest_system_notification(msg, event_tx);
        }

        if self.phase == Phase::Exec
            && self.config.orchestrator.plan_review_cadence > 0
            && self.exec_invocations_since_review >= self.config.orchestrator.plan_review_cadence
            && self.plan_reviews_done < self.config.orchestrator.max_plan_reviews
        {
            state.plan_review_due = true;
            if !state.plan_review_notice_sent {
                state.plan_review_notice_sent = true;
                let notice = format!(
                    "[plan review due] {} execution tool invocations have run since the last plan review. Call `enter_plan_mode` now with a status report.",
                    self.exec_invocations_since_review
                );
                self.ctx.append_user(notice.clone());
                self.transcript.record_step(
                    "SYSTEM",
                    "SYSTEM_MESSAGE",
                    None,
                    None,
                    None,
                    None,
                    &notice,
                );
                if let Some(tx) = event_tx {
                    let _ = tx.send(UiEvent::PlanReviewTriggered {
                        invocations: self.exec_invocations_since_review,
                    });
                }
            }
        }

        Ok(())
    }

    async fn chat_turn_with_overflow_retry(
        &mut self,
        endpoint: &EndpointSpec,
        budget: &crate::config::ContextBudget,
        thinking: ThinkingEffort,
        plan_review_due: bool,
        event_tx: Option<&mpsc::UnboundedSender<UiEvent>>,
    ) -> Result<ChatResponse> {
        let mut overflow_attempt = 0usize;
        loop {
            let allowed_tools = tools_for_phase_filtered(
                &self.executor.specs,
                self.phase,
                self.options.is_swarm_worker,
                self.options.read_only_only,
                plan_review_due,
            );
            let messages = self.ctx.build_messages();
            let est_tokens = self.ctx.estimated_tokens();

            let (delta_tx, mut delta_rx) = mpsc::unbounded_channel();
            let forward_handle = event_tx.map(|ui_tx| {
                let ui_tx = ui_tx.clone();
                let phase = self.phase;
                tokio::spawn(async move {
                    while let Some(delta) = delta_rx.recv().await {
                        let _ = ui_tx.send(UiEvent::StreamDelta { phase, delta });
                    }
                })
            });

            let call_res = self
                .client
                .chat_completion(
                    ChatRequest {
                        endpoint,
                        messages: &messages,
                        allowed_tools: &allowed_tools,
                        budget,
                        estimated_prompt_tokens: est_tokens,
                        stream: self.options.stream,
                        thinking_override: Some(thinking),
                        session_id: Some(self.session_id.as_str()),
                    },
                    Some(delta_tx),
                )
                .await;

            if let Some(h) = forward_handle {
                let _ = h.await;
            }

            match call_res {
                Ok(r) => return Ok(r),
                Err(err)
                    if is_context_overflow_error(&err)
                        && overflow_attempt < self.config.context_budget.max_overflow_retries =>
                {
                    overflow_attempt += 1;
                    let force_det = overflow_attempt >= 2;
                    let keep_win = force_det.then(|| {
                        self.config
                            .context_budget
                            .min_observation_window_m
                            .clamp(1, 2)
                    });
                    self.trace.log(
                        "context_overflow_retry",
                        self.phase,
                        Some(&endpoint.model),
                        None,
                        json!({
                            "attempt": overflow_attempt,
                            "error": err.to_string(),
                            "deterministic": force_det,
                        }),
                    );
                    if let Some(tx) = event_tx {
                        let _ = tx.send(UiEvent::Warning(format!(
                            "Context limit hit; running emergency compaction (attempt {overflow_attempt})"
                        )));
                    }
                    let compacted = self
                        .compact_context_with_window(
                            true,
                            Some("Emergency context-overflow compaction"),
                            force_det,
                            keep_win,
                            event_tx,
                        )
                        .await?;
                    let shrunk = compacted.as_ref().is_some_and(|r| {
                        r.estimated_tokens_after < r.estimated_tokens_before || r.folded_turns > 0
                    });
                    if !shrunk {
                        return Err(err);
                    }
                }
                Err(err) => return Err(err),
            }
        }
    }

    async fn apply_tool_control_signal(
        &mut self,
        control: ToolControlSignal,
        observation_text: &mut String,
        is_err: &mut bool,
        state: &mut TurnLoopState,
        event_tx: Option<&mpsc::UnboundedSender<UiEvent>>,
    ) -> Result<(bool, Vec<String>)> {
        let mut phase_changed = false;
        let mut deferred_user_messages = Vec::new();
        match control {
            ToolControlSignal::ExitPlanMode(mut plan) => {
                if plan.goal.is_empty() {
                    plan.goal = self.goal.clone();
                }
                if plan.steps.is_empty() && !self.steps.is_empty() {
                    plan.steps = self.steps.clone();
                } else if !plan.steps.is_empty() {
                    self.steps = plan.steps.clone();
                }

                if self.config.orchestrator.plan_review_policy == PlanReviewPolicy::RequestReview {
                    let todo = plan.to_todo_markdown();
                    let body = format!("{}\n\n{todo}", plan.summary);
                    if let Ok((art_path, meta)) = self.artifacts.write_artifact(
                        "implementation_plan.md",
                        &body,
                        "Implementation plan for review",
                        true,
                        true,
                    ) {
                        if let Some(tx) = event_tx {
                            let _ = tx.send(UiEvent::ArtifactWritten {
                                path: art_path.clone(),
                                metadata: Box::new(meta.clone()),
                            });
                        }
                        if let ArtifactFeedbackDecision::Feedback(fb) =
                            self.executor.interaction.review(&art_path, &meta).await
                        {
                            self.plan = Some(plan);
                            self.persist_plan_and_steps(false, event_tx);
                            observation_text.push_str(&format!(
                                "\nUser requested changes to implementation_plan.md: {fb}"
                            ));
                            return Ok((false, deferred_user_messages));
                        }
                    }
                }

                self.plan = Some(plan);
                self.persist_plan_and_steps(true, event_tx);
                if self.options.plan_only {
                    self.phase = Phase::Done;
                    state.final_summary = "Plan generated (--plan-only).".to_owned();
                } else {
                    self.transition_phase(Phase::Exec, "plan accepted", event_tx)
                        .await?;
                    self.exec_invocations_since_review = 0;
                    state.plan_review_due = false;
                    state.plan_review_notice_sent = false;
                    state.consecutive_edit_rejections = 0;
                    state.consecutive_test_failures = 0;
                    state.consecutive_empty_turns = 0;
                }
                phase_changed = true;
            }
            ToolControlSignal::SubmitPlan(mut plan) => {
                if plan.goal.is_empty() {
                    plan.goal = self.goal.clone();
                }
                if plan.steps.is_empty() && !self.steps.is_empty() {
                    plan.steps = self.steps.clone();
                } else if !plan.steps.is_empty() {
                    self.steps = plan.steps.clone();
                }
                self.plan = Some(plan);
                self.persist_plan_and_steps(true, event_tx);
                if self.options.plan_only {
                    self.phase = Phase::Done;
                    state.final_summary = "Plan generated (--plan-only).".to_owned();
                } else {
                    self.transition_phase(Phase::Exec, "plan accepted", event_tx)
                        .await?;
                    self.exec_invocations_since_review = 0;
                    state.plan_review_due = false;
                    state.plan_review_notice_sent = false;
                    state.consecutive_edit_rejections = 0;
                    state.consecutive_test_failures = 0;
                    state.consecutive_empty_turns = 0;
                }
                phase_changed = true;
            }
            ToolControlSignal::EnterPlanMode(reason) => {
                self.transition_phase(Phase::Plan, &reason, event_tx)
                    .await?;
                state.plan_review_due = false;
                state.plan_review_notice_sent = false;
                self.exec_invocations_since_review = 0;
                self.plan_reviews_done += 1;
                let diff = git_diff(&self.worktree, false)
                    .await
                    .unwrap_or_default()
                    .chars()
                    .take(3000)
                    .collect::<String>();
                deferred_user_messages.push(format!(
                    "[plan review] Entered PLAN mode: {reason}\nReview progress, either call `exit_plan_mode` with a refined plan to continue execution or answer the user directly to finish.\nCurrent diff:\n```diff\n{diff}\n```"
                ));
                phase_changed = true;
            }
            ToolControlSignal::UpdateSteps(steps) => {
                self.steps = steps.clone();
                if let Some(ref mut plan) = self.plan {
                    plan.steps = steps;
                }
                self.persist_plan_and_steps(false, event_tx);
            }
            ToolControlSignal::UpdateFocus(focus) => {
                self.focus = Some(focus.clone());
                if let Some(tx) = event_tx {
                    let _ = tx.send(UiEvent::FocusUpdated(focus));
                }
            }
            ToolControlSignal::AttachImage {
                attachment,
                question,
            } => {
                let (active_role, active_ep) = self.endpoint_for_phase(self.phase);
                enum VisionAction<'a> {
                    AttachDirect,
                    InspectWith(&'a str, &'a EndpointSpec),
                    Unavailable,
                }
                let action = match self.config.vision.routing {
                    VisionRouting::ActiveEndpoint => {
                        if active_ep.vision.enabled {
                            VisionAction::AttachDirect
                        } else if let Some(ref v_ep) = self.config.vision.endpoint
                            && v_ep.vision.enabled
                        {
                            VisionAction::InspectWith("vision", v_ep)
                        } else if self.config.planner.vision.enabled {
                            VisionAction::InspectWith("planner", &self.config.planner)
                        } else if self.config.executor.vision.enabled {
                            VisionAction::InspectWith("executor", &self.config.executor)
                        } else {
                            VisionAction::Unavailable
                        }
                    }
                    VisionRouting::Planner => {
                        if active_role == ActiveRole::Planner && self.config.planner.vision.enabled
                        {
                            VisionAction::AttachDirect
                        } else if self.config.planner.vision.enabled {
                            VisionAction::InspectWith("planner", &self.config.planner)
                        } else {
                            VisionAction::Unavailable
                        }
                    }
                    VisionRouting::Executor => {
                        if active_role == ActiveRole::Executor
                            && self.config.executor.vision.enabled
                        {
                            VisionAction::AttachDirect
                        } else if self.config.executor.vision.enabled {
                            VisionAction::InspectWith("executor", &self.config.executor)
                        } else {
                            VisionAction::Unavailable
                        }
                    }
                    VisionRouting::Dedicated => match self.config.vision.endpoint {
                        Some(ref v_ep) if v_ep.vision.enabled => {
                            VisionAction::InspectWith("vision", v_ep)
                        }
                        _ => VisionAction::Unavailable,
                    },
                };

                match action {
                    VisionAction::AttachDirect => {
                        let projected =
                            self.ctx.active_image_count() + state.pending_attached_images.len() + 1;
                        if projected > self.config.vision.max_images_in_context
                            && let Some(tx) = event_tx
                        {
                            let _ = tx.send(UiEvent::Warning(format!(
                                "Context now holds {projected} active images (max_images_in_context={}); older images will be masked on compaction",
                                self.config.vision.max_images_in_context
                            )));
                        }
                        state.pending_attached_images.push(attachment);
                    }
                    VisionAction::InspectWith(v_role, v_ep) => {
                        let v_ep_owned = v_ep.clone();
                        match self.limit_tracker.check_budget(v_role, &v_ep_owned) {
                            Ok(BudgetCheckOutcome::Proceed { warnings }) => {
                                for w in warnings {
                                    if let Some(tx) = event_tx {
                                        let _ = tx.send(UiEvent::Warning(w));
                                    }
                                }
                                let timeout = Duration::from_secs(
                                    v_ep_owned
                                        .effective_budget(&self.config.context_budget)
                                        .turn_timeout_secs
                                        .max(10),
                                );
                                match self
                                    .limit_tracker
                                    .acquire_permit(v_role, &v_ep_owned, timeout)
                                    .await
                                {
                                    Ok(permit) => {
                                        let res = self
                                            .client
                                            .inspect_image(
                                                &v_ep_owned,
                                                &self.config.context_budget,
                                                &attachment,
                                                question.as_deref(),
                                                Some(self.session_id.as_str()),
                                            )
                                            .await;
                                        drop(permit);
                                        match res {
                                            Ok(v_resp) => {
                                                self.limit_tracker.record_call(
                                                    v_role,
                                                    &v_ep_owned,
                                                    &v_resp.usage,
                                                    v_resp.images_sent,
                                                );
                                                self.trace.record_usage(&v_resp.usage);
                                                self.trace.stats.total_estimated_usd +=
                                                    estimate_usage_usd(
                                                        &v_ep_owned.limits,
                                                        &v_resp.usage,
                                                    );
                                                self.trace.stats.images_sent += v_resp.images_sent;
                                                observation_text.push_str(&format!(
                                                    "\n[vision analysis ({})]\n{}",
                                                    v_ep_owned.model,
                                                    v_resp.parsed.content.trim()
                                                ));
                                            }
                                            Err(e) => {
                                                *is_err = true;
                                                *observation_text = format!(
                                                    "delegated vision inspection failed on {}: {e}",
                                                    v_ep_owned.model
                                                );
                                            }
                                        }
                                    }
                                    Err(e) => {
                                        *is_err = true;
                                        *observation_text =
                                            format!("delegated vision rate-limit error: {e}");
                                    }
                                }
                            }
                            Ok(BudgetCheckOutcome::DowngradeToExecutor { reason }) => {
                                *is_err = true;
                                *observation_text = format!("delegated vision skipped ({reason})");
                            }
                            Err(e) => {
                                *is_err = true;
                                *observation_text =
                                    format!("delegated vision budget exceeded: {e}");
                            }
                        }
                    }
                    VisionAction::Unavailable => {
                        *is_err = true;
                        *observation_text = "No vision-enabled endpoint is configured. Enable `[planner.vision]`, `[executor.vision]`, or `[vision.endpoint]` with `enabled = true`.".to_owned();
                    }
                }
            }
            ToolControlSignal::ArtifactWritten {
                path,
                metadata,
                feedback,
            } => {
                if let Some(tx) = event_tx {
                    let _ = tx.send(UiEvent::ArtifactWritten {
                        path,
                        metadata: Box::new(metadata),
                    });
                }
                if let Some(fb) = feedback {
                    *observation_text = format!("{observation_text}\nUser requested changes: {fb}");
                }
            }
            ToolControlSignal::SubagentChanged {
                conversation_id,
                role,
                state: subagent_state,
            } => {
                if let Some(tx) = event_tx {
                    let _ = tx.send(UiEvent::SubagentEvent {
                        conversation_id,
                        role,
                        state: subagent_state,
                    });
                }
            }
            ToolControlSignal::EscalateRecover(reason) => {
                match self
                    .transition_to_recover(&reason, &mut state.recoveries_used, event_tx)
                    .await
                {
                    Ok(recover_msg) => {
                        deferred_user_messages.push(recover_msg);
                    }
                    Err(_) => {
                        self.phase = Phase::Failed;
                        state.final_summary = format!("Exceeded max_recoveries: {reason}");
                    }
                }
                state.plan_review_due = false;
                state.plan_review_notice_sent = false;
                phase_changed = true;
            }
            ToolControlSignal::TaskComplete(summary) => {
                self.phase = Phase::Done;
                state.final_summary = summary;
                phase_changed = true;
            }
            ToolControlSignal::SubmitResults(val) => {
                if let Some(ref schema) = self.options.worker_output_schema
                    && let Err(err) = validate_json_against_schema(&val, schema)
                {
                    *is_err = true;
                    *observation_text = format!(
                        "submit_results schema validation failed: {err}. Fix your JSON payload and call submit_results again."
                    );
                } else {
                    state.swarm_submitted_results = Some(val);
                    self.phase = Phase::Done;
                    state.final_summary = if self.options.worker_output_schema.is_some() {
                        "Swarm subtask completed and validated.".to_owned()
                    } else {
                        "Swarm subtask completed.".to_owned()
                    };
                    phase_changed = true;
                }
            }
            ToolControlSignal::DispatchSwarm(tasks) => {
                let coord = SwarmCoordinator::new(
                    self.config.clone(),
                    self.repo_root.clone(),
                    self.executor.approver.clone(),
                )
                .with_limit_tracker(Arc::clone(&self.limit_tracker));
                match Box::pin(coord.run_tasks(tasks, event_tx.cloned())).await {
                    Ok(report) => {
                        *is_err = report.has_failures();
                        *observation_text =
                            serde_json::to_string_pretty(&report).unwrap_or_default();
                    }
                    Err(e) => {
                        *is_err = true;
                        *observation_text = format!("swarm_dispatch failed: {e}");
                    }
                }
            }
            ToolControlSignal::None => {}
        }
        Ok((phase_changed, deferred_user_messages))
    }

    pub(crate) fn fail_run(
        &mut self,
        summary: String,
        event_tx: Option<&mpsc::UnboundedSender<UiEvent>>,
    ) -> SessionOutcome {
        self.phase = Phase::Failed;
        self.finish_run(summary, None, event_tx)
    }

    fn finish_run(
        &mut self,
        final_summary: String,
        swarm_submitted_results: Option<Value>,
        event_tx: Option<&mpsc::UnboundedSender<UiEvent>>,
    ) -> SessionOutcome {
        self.trace.stats.egress_blocked = self.egress_proxy.blocked_count();
        if self.phase == Phase::Done {
            self.write_walkthrough_artifact(&final_summary, event_tx);
        }
        self.save_snapshot();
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
        if let Some(tx) = event_tx {
            let _ = tx.send(UiEvent::Done(Box::new(outcome.clone())));
        }
        outcome
    }

    fn write_walkthrough_artifact(
        &self,
        final_summary: &str,
        event_tx: Option<&mpsc::UnboundedSender<UiEvent>>,
    ) {
        let mut md = String::new();
        md.push_str("# Walkthrough\n\n");
        md.push_str("## Goal\n");
        md.push_str(if self.goal.trim().is_empty() {
            "(unspecified)"
        } else {
            self.goal.trim()
        });
        md.push_str("\n\n## Summary\n");
        md.push_str(final_summary.trim());
        md.push_str("\n\n## Steps\n");
        if self.steps.is_empty() {
            md.push_str("- (none recorded)\n");
        } else {
            md.push_str(&render_steps_markdown(&self.steps));
            if !md.ends_with('\n') {
                md.push('\n');
            }
        }
        md.push_str("\n## Changed Files\n");
        if self.cached_dirty_files.is_empty() {
            md.push_str("- (none recorded)\n");
        } else {
            for f in &self.cached_dirty_files {
                md.push_str(&format!("- {f}\n"));
            }
        }
        let s = &self.trace.stats;
        md.push_str(&format!(
            "\n## Stats\n- turns: {}\n- edit_attempts: {} (rejections: {})\n- shell_runs: {} (failures: {})\n- compactions: {}\n- prompt_tokens: {} (cached: {})\n- completion_tokens: {}\n- estimated_usd: {:.6}\n",
            s.turns,
            s.edit_attempts,
            s.edit_rejections,
            s.shell_runs,
            s.shell_failures,
            s.compactions,
            s.total_prompt_tokens,
            s.total_cached_tokens,
            s.total_completion_tokens,
            s.total_estimated_usd,
        ));
        if let Ok((path, meta)) =
            self.artifacts
                .write_artifact("walkthrough.md", &md, "Session walkthrough", true, false)
            && let Some(tx) = event_tx
        {
            let _ = tx.send(UiEvent::ArtifactWritten {
                path,
                metadata: Box::new(meta),
            });
        }
    }

    pub async fn compact_context(
        &mut self,
        manual: bool,
        instructions: Option<&str>,
        force_deterministic: bool,
        event_tx: Option<&mpsc::UnboundedSender<UiEvent>>,
    ) -> Result<Option<CompactionReport>> {
        self.compact_context_with_window(manual, instructions, force_deterministic, None, event_tx)
            .await
    }

    async fn compact_context_with_window(
        &mut self,
        manual: bool,
        instructions: Option<&str>,
        force_deterministic: bool,
        keep_recent_override: Option<usize>,
        event_tx: Option<&mpsc::UnboundedSender<UiEvent>>,
    ) -> Result<Option<CompactionReport>> {
        self.trace.stats.prefix_invariance_checks += 1;
        if let Err(e) = self.ctx.prefix.verify_invariant() {
            self.trace.stats.prefix_invariance_violations += 1;
            return Err(e);
        }

        let tail = self.build_runtime_tail().await;
        let (_active_role, active_ep) = self.endpoint_for_phase(self.phase);
        let budget = active_ep.effective_budget(&self.config.context_budget);
        self.ctx.compaction_threshold = budget.epoch_compaction_threshold;
        let est_before = self.ctx.estimated_tokens();
        let epoch_before = self.ctx.epoch;

        let pre_compact = self
            .hooks
            .run(
                HookEvent::PreCompact,
                None,
                &json!({
                    "manual": manual,
                    "deterministic": force_deterministic,
                    "epoch": epoch_before,
                    "estimated_tokens": est_before,
                    "instructions": instructions,
                }),
                &self.worktree,
            )
            .await;
        if let HookDecision::Block(reason) = pre_compact.decision {
            if let Some(tx) = event_tx {
                let _ = tx.send(UiEvent::Warning(format!(
                    "Compaction blocked by PreCompact hook: {reason}"
                )));
            }
            return Ok(None);
        }

        let mask_report = if !manual {
            self.ctx.maybe_compact(&tail)
        } else if self.ctx.has_reclaimable_turns() {
            Some(self.ctx.compact_now(&tail))
        } else {
            None
        };

        let est_after_mask = self.ctx.estimated_tokens();
        let needs_checkpoint = if manual {
            true
        } else {
            match budget.compaction_mode {
                CompactionMode::Deterministic => {
                    est_after_mask >= budget.effective_semantic_threshold()
                }
                CompactionMode::Hybrid => {
                    est_after_mask >= budget.effective_semantic_threshold()
                        || (mask_report.is_some()
                            && est_after_mask >= budget.effective_compaction_target())
                }
                CompactionMode::Semantic => {
                    est_before >= budget.epoch_compaction_threshold
                        || est_after_mask >= budget.effective_compaction_target()
                }
            }
        };

        let keep_recent = keep_recent_override.unwrap_or_else(|| {
            if manual {
                budget.min_observation_window_m.clamp(1, 4)
            } else {
                budget.min_observation_window_m.clamp(2, 6)
            }
        });

        let checkpoint_report = if needs_checkpoint {
            let max_input_chars = budget
                .target_context_tokens
                .saturating_mul(2)
                .clamp(4_000, 48_000);
            if force_deterministic || budget.compaction_mode == CompactionMode::Deterministic {
                self.ctx
                    .compact_deterministic_fold(&tail, keep_recent, manual, instructions)
            } else if let Some(cand) = self
                .ctx
                .prepare_checkpoint_input(keep_recent, max_input_chars)
            {
                let (comp_role, endpoint) = if budget.compaction_use_executor {
                    ("executor", self.config.executor.clone())
                } else {
                    let (r, ep) = self.endpoint_for_phase(self.phase);
                    let rn = match r {
                        ActiveRole::Planner => "planner",
                        ActiveRole::Executor => "executor",
                    };
                    (rn, ep)
                };
                let mut applied: Option<CompactionReport> = None;

                if endpoint.backend == BackendKind::Dubu && budget.use_server_compaction {
                    let all_msgs = self.ctx.build_messages();
                    let preserve_recent = self.ctx.turns().len().saturating_sub(cand.split_idx);
                    if let Ok(srv_resp) = self
                        .client
                        .compact_context_server(
                            &endpoint,
                            &budget,
                            &all_msgs,
                            preserve_recent,
                            budget.effective_compaction_target(),
                            instructions,
                        )
                        .await
                        && let Some(summary) = srv_resp.checkpoint_summary
                        && !summary.trim().is_empty()
                    {
                        applied = Some(self.ctx.apply_checkpoint_summary(
                            cand.split_idx,
                            &summary,
                            "server_compact",
                            &tail,
                            manual,
                            instructions,
                        ));
                    }
                }

                if applied.is_none() {
                    let comp_timeout = Duration::from_secs(budget.turn_timeout_secs.max(15));
                    let permit_res = self
                        .limit_tracker
                        .acquire_permit(comp_role, &endpoint, comp_timeout)
                        .await;
                    let sum_res = match permit_res {
                        Ok(_permit) => {
                            self.client
                                .summarize_for_compaction_with_usage(
                                    &endpoint,
                                    &budget,
                                    &cand,
                                    instructions,
                                    Some(self.session_id.as_str()),
                                )
                                .await
                        }
                        Err(err) => Err(err),
                    };
                    match sum_res {
                        Ok((summary, usage)) => {
                            self.limit_tracker
                                .record_call(comp_role, &endpoint, &usage, 0);
                            self.trace.record_usage(&usage);
                            self.trace.stats.total_estimated_usd +=
                                estimate_usage_usd(&endpoint.limits, &usage);
                            applied = Some(self.ctx.apply_checkpoint_summary(
                                cand.split_idx,
                                &summary,
                                "llm_checkpoint",
                                &tail,
                                manual,
                                instructions,
                            ));
                        }
                        Err(err) => {
                            if let Some(tx) = event_tx {
                                let _ = tx.send(UiEvent::Warning(format!(
                                    "Semantic compaction fell back to deterministic fold: {err}"
                                )));
                            }
                            applied = self.ctx.compact_deterministic_fold(
                                &tail,
                                keep_recent,
                                manual,
                                instructions,
                            );
                        }
                    }
                }
                applied
            } else {
                None
            }
        } else {
            None
        };

        let mut final_report = checkpoint_report.or(mask_report);
        if self.ctx.epoch != epoch_before {
            self.active_subdir_rules_shared
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clear();
        }
        if let Some(ref mut rep) = final_report {
            rep.estimated_tokens_before = est_before;
            rep.manual = manual;
            if instructions.is_some() {
                rep.focus_note = instructions.map(str::to_owned);
            }
            self.ctx.prefix.verify_invariant()?;
            self.trace.stats.compactions += 1;
            self.trace.log(
                "epoch_compaction",
                self.phase,
                None,
                None,
                serde_json::to_value(&*rep)?,
            );
            self.transcript.record_step(
                "SYSTEM",
                "SYSTEM_MESSAGE",
                None,
                None,
                None,
                None,
                &format!(
                    "[compaction epoch={} strategy={} tokens={}->{} masked={} folded={}]",
                    rep.epoch,
                    rep.strategy,
                    rep.estimated_tokens_before,
                    rep.estimated_tokens_after,
                    rep.masked_turns,
                    rep.folded_turns
                ),
            );
            self.save_snapshot();
            if let Some(tx) = event_tx {
                let _ = tx.send(UiEvent::Compaction(rep.clone()));
            }
        }

        Ok(final_report)
    }

    fn save_snapshot(&self) {
        let snap = SessionSnapshot {
            research: None,
            parent_session_id: self.parent_session_id.clone(),
            forked_from_turn: self.forked_from_turn,
            plan_reviews_done: self.plan_reviews_done,
            prefix_sha256: Some(self.ctx.prefix.sha256.clone()),
            stats: self.trace.stats.clone(),
            agent_id: Some(self.agent_id.clone()),
            session_id: self.session_id.clone(),
            goal: self.goal.clone(),
            phase: self.phase,
            focus: self.focus.clone(),
            steps: self.steps.clone(),
            plan: self.plan.clone(),
            exec_invocations_since_review: self.exec_invocations_since_review,
            transcript_step_index: self.transcript.next_step_index(),
            epoch: self.ctx.epoch,
            turns: self.ctx.turns().to_vec(),
            created_ms: self.created_ms,
            updated_ms: now_ms(),
        };
        let _ = snap.save_atomic(&self.session_dir);
    }

    async fn transition_to_recover(
        &mut self,
        reason: &str,
        recoveries_used: &mut usize,
        event_tx: Option<&mpsc::UnboundedSender<UiEvent>>,
    ) -> Result<String> {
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
        Ok(format!(
            "RECOVER MODE TRIGGERED ({reason}). Review the failure trace above and current git diff below, then invoke `exit_plan_mode` (or `plan_submit`) with a revised plan:\n```diff\n{diff_trimmed}\n```"
        ))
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
        self.git_state_dirty = true;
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

    async fn build_runtime_tail(&mut self) -> RuntimeStateTail {
        if self.git_state_dirty {
            self.cached_git_branch = git_branch(&self.worktree).await;
            self.cached_dirty_files = git_status_lines(&self.worktree).await.unwrap_or_default();
            self.git_state_dirty = false;
        }
        let branch = self.cached_git_branch.clone();
        let dirty_files = self.cached_dirty_files.clone();
        let todo_markdown = self
            .plan
            .as_ref()
            .map(PlanArtifact::to_todo_markdown)
            .unwrap_or_default();
        let allowed_tool_names = tools_for_phase_filtered(
            &self.executor.specs,
            self.phase,
            self.options.is_swarm_worker,
            self.options.read_only_only,
            false,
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
            focus: self.focus.clone(),
            steps: self.steps.clone(),
            active_background_tasks: self.tasks.active_non_daemon_count(),
            active_subagents: self.subagents.active_working_count(),
        }
    }

    fn is_cancelled(&self) -> bool {
        self.options
            .cancel_rx
            .as_ref()
            .is_some_and(|rx| *rx.borrow())
    }

    fn mark_cancelled(
        &mut self,
        state: &mut TurnLoopState,
        event_tx: Option<&mpsc::UnboundedSender<UiEvent>>,
    ) {
        self.phase = Phase::Failed;
        state.final_summary = "Cancelled by user.".to_owned();
        if let Some(tx) = event_tx {
            let _ = tx.send(UiEvent::Warning("Cancelled by user.".to_owned()));
        }
        self.save_snapshot();
    }

    fn next_turn_record_index(&self) -> usize {
        self.ctx
            .turns()
            .iter()
            .map(|t| t.index + 1)
            .max()
            .unwrap_or(0)
    }

    fn sync_active_subdir_rules(&mut self) {
        let shared = self
            .active_subdir_rules_shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        *self.ctx.active_subdir_rules_mut() = shared;
    }
}

fn is_parallel_read_only_tool(name: &str) -> bool {
    matches!(
        name,
        "fs_read"
            | "fs_glob"
            | "fs_grep"
            | "code_outline"
            | "code_diagnostics"
            | "git_status"
            | "git_diff"
            | "git_log"
            | "skill_load"
    )
}

async fn join_futures<T>(mut futs: Vec<Pin<Box<dyn Future<Output = T> + Send + '_>>>) -> Vec<T> {
    let mut results: Vec<Option<T>> = (0..futs.len()).map(|_| None).collect();
    std::future::poll_fn(|cx| {
        let mut all_done = true;
        for (i, fut) in futs.iter_mut().enumerate() {
            if results[i].is_some() {
                continue;
            }
            match fut.as_mut().poll(cx) {
                std::task::Poll::Ready(val) => results[i] = Some(val),
                std::task::Poll::Pending => all_done = false,
            }
        }
        if all_done {
            std::task::Poll::Ready(())
        } else {
            std::task::Poll::Pending
        }
    })
    .await;
    results
        .into_iter()
        .map(|r| r.expect("future completed"))
        .collect()
}

async fn wait_cancelled(rx: Option<&mut watch::Receiver<bool>>) {
    let Some(rx) = rx else {
        std::future::pending::<()>().await;
        return;
    };
    loop {
        if *rx.borrow() {
            return;
        }
        if rx.changed().await.is_err() {
            std::future::pending::<()>().await;
            return;
        }
    }
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

fn step_down_thinking(effort: ThinkingEffort) -> ThinkingEffort {
    match effort {
        ThinkingEffort::XHigh => ThinkingEffort::High,
        ThinkingEffort::High => ThinkingEffort::Medium,
        ThinkingEffort::Medium | ThinkingEffort::Low => ThinkingEffort::Low,
        ThinkingEffort::Off => ThinkingEffort::Off,
    }
}
