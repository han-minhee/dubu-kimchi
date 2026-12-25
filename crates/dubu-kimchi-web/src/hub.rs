use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use dubu_kimchi_core::config::{Config, PermissionMode, ThinkingEffort};
use dubu_kimchi_core::context::epoch::{CompactionReport, TurnRecord};
use dubu_kimchi_core::llm::vision::load_image_attachment;
use dubu_kimchi_core::orchestrator::state::{
    CompactCommand, Orchestrator, OrchestratorOptions, UiEvent,
};
use dubu_kimchi_core::orchestrator::swarm::{SwarmCoordinator, SwarmReport};
use dubu_kimchi_core::orchestrator::trace::TraceStats;
use dubu_kimchi_core::path_util::{display_path_slash, normalize_path};
use dubu_kimchi_core::runtime::artifacts::{
    ArtifactStore, SessionSnapshot, SessionSummary, delete_session as core_delete_session,
    export_session_markdown, fork_session as core_fork_session,
    list_sessions_filtered as core_list_sessions_filtered, validate_session_id,
};
use dubu_kimchi_core::runtime::checkpoints::{CheckpointStore, RewindMode};
use dubu_kimchi_core::runtime::interaction::{
    BrokerApprover, BrokerInteraction, InteractionBroker, InteractionKind, InteractionResponse,
    PendingInteractionInfo,
};
use dubu_kimchi_core::runtime::subagents::{SubagentInfo, SubagentManager, SwarmBoardEntry};
use dubu_kimchi_core::runtime::tasks::{BackgroundTaskInfo, TaskManager};
use dubu_kimchi_core::sandbox::policy::{ApprovalScope, PermissionStore, ensure_within_worktree};
use dubu_kimchi_core::tools::commands::{
    CommandSource, CommandSpec, discover_commands, expand_command_template, expand_file_mentions,
};
use dubu_kimchi_core::tools::git::{
    git_branch, git_diff, git_output, git_repo_root, git_status_lines,
};
use dubu_kimchi_core::tools::hashline::compute_unified_diff;
use dubu_kimchi_core::tools::registry::SwarmTaskInput;
use dubu_kimchi_core::tools::search::list_workspace_files;
use dubu_kimchi_core::tools::skills::SkillCatalog;
use dubu_kimchi_core::types::Phase;
use subtle::ConstantTimeEq;
use tokio::sync::{broadcast, mpsc, watch};
use uuid::Uuid;

use crate::protocol::{
    ArtifactEntry, CompactSessionReq, RemoteEvent, RewindResp, ServerStatus, SessionDetail,
    SessionDiffResp, SessionExportResp, SettingsReq, StartSessionReq, ui_event_to_json,
};

const MAX_UNTRACKED_DIFF_BYTES: u64 = 512 * 1024;

struct SessionAux {
    tasks: Vec<BackgroundTaskInfo>,
    subagents: Vec<SubagentInfo>,
    artifacts: Vec<ArtifactEntry>,
    board: Vec<SwarmBoardEntry>,
    stats: Option<TraceStats>,
}

struct ActiveSessionHandle {
    interrupt_tx: mpsc::UnboundedSender<String>,
    compact_tx: mpsc::UnboundedSender<CompactCommand>,
    cancel_tx: watch::Sender<bool>,
    tasks: TaskManager,
    subagents: Arc<SubagentManager>,
    artifacts: ArtifactStore,
    running: bool,
}

/// Shared daemon state powering both the local `ratatui` TUI and the remote Axum Web/WS/SSE server.
pub struct DaemonState {
    pub config: RwLock<Config>,
    pub permission_mode: Arc<RwLock<PermissionMode>>,
    pub permission_store: Arc<RwLock<PermissionStore>>,
    pub workdir: PathBuf,
    pub auth_token: Option<String>,
    pub broker: Arc<InteractionBroker>,
    pub events_tx: broadcast::Sender<RemoteEvent>,
    sessions: Arc<Mutex<HashMap<String, ActiveSessionHandle>>>,
    research: Mutex<HashMap<String, tokio::sync::oneshot::Sender<()>>>,
}

impl DaemonState {
    #[must_use]
    pub fn new(config: Config, workdir: PathBuf, auth_token: Option<String>) -> Arc<Self> {
        let norm_wd =
            normalize_path(&std::fs::canonicalize(&workdir).unwrap_or_else(|_| workdir.clone()));
        let perm = Arc::new(RwLock::new(config.permission_mode));
        let permission_store = Arc::new(RwLock::new(PermissionStore::load(
            &norm_wd,
            &config.permissions,
        )));
        let (events_tx, _) = broadcast::channel(512);
        let (req_tx, mut req_rx) = mpsc::unbounded_channel::<PendingInteractionInfo>();
        let (res_tx, mut res_rx) = mpsc::unbounded_channel::<String>();
        let broker = Arc::new(InteractionBroker::new(Some(req_tx), Some(res_tx)));

        let ev_tx_req = events_tx.clone();
        tokio::spawn(async move {
            while let Some(info) = req_rx.recv().await {
                let _ = ev_tx_req.send(RemoteEvent::InteractionRequired(info));
            }
        });
        let ev_tx_res = events_tx.clone();
        tokio::spawn(async move {
            while let Some(prompt_id) = res_rx.recv().await {
                let _ = ev_tx_res.send(RemoteEvent::InteractionResolved { prompt_id });
            }
        });

        Arc::new(Self {
            config: RwLock::new(config),
            permission_mode: perm,
            permission_store,
            workdir: norm_wd,
            auth_token,
            broker,
            events_tx,
            research: Mutex::default(),
            sessions: Arc::new(Mutex::new(HashMap::new())),
        })
    }

    #[must_use]
    pub fn subscribe(&self) -> broadcast::Receiver<RemoteEvent> {
        self.events_tx.subscribe()
    }

    #[must_use]
    pub fn verify_token(&self, candidate: &str) -> bool {
        let Some(ref expected) = self.auth_token else {
            return true;
        };
        bool::from(expected.as_bytes().ct_eq(candidate.as_bytes()))
    }

    pub async fn status(&self) -> ServerStatus {
        let branch = git_branch(&self.workdir).await;
        let dirty_files = git_status_lines(&self.workdir).await.unwrap_or_default();
        let cfg = self
            .config
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let perm = *self
            .permission_mode
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let planner_budget = cfg.planner.effective_budget(&cfg.context_budget);
        let active_sessions = self.active_session_ids();
        ServerStatus {
            version: env!("CARGO_PKG_VERSION").to_owned(),
            workdir: self.workdir.clone(),
            git_branch: branch,
            dirty_files,
            topology: cfg.topology,
            planner_model: cfg.planner.model,
            planner_backend: cfg.planner.backend,
            executor_model: cfg.executor.model,
            executor_backend: cfg.executor.backend,
            thinking_effort: cfg.planner.thinking_effort,
            planner_thinking_effort: Some(cfg.planner.thinking_effort),
            executor_thinking_effort: Some(cfg.executor.thinking_effort),
            permission_mode: perm,
            auth_required: self.auth_token.is_some(),
            active_sessions,
            target_context_tokens: planner_budget.target_context_tokens,
            epoch_compaction_threshold: planner_budget.epoch_compaction_threshold,
        }
    }

    pub fn update_settings(&self, req: SettingsReq) -> Result<(ThinkingEffort, PermissionMode)> {
        let mut cfg = self
            .config
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(ref eff_str) = req.thinking_effort {
            let eff = ThinkingEffort::parse(eff_str)
                .with_context(|| format!("unknown thinking_effort `{eff_str}`"))?;
            cfg.planner.thinking_effort = eff;
            cfg.executor.thinking_effort = eff;
        }
        if let Some(ref mode_str) = req.permission_mode {
            let mode = PermissionMode::parse(mode_str)
                .with_context(|| format!("unknown permission_mode `{mode_str}`"))?;
            cfg.permission_mode = mode;
            *self
                .permission_mode
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = mode;
        }
        let eff = cfg.planner.thinking_effort;
        let perm = cfg.permission_mode;
        let _ = self.events_tx.send(RemoteEvent::SettingsUpdated {
            thinking_effort: eff,
            permission_mode: perm,
        });
        Ok((eff, perm))
    }

    pub fn list_sessions(&self) -> Result<Vec<SessionSummary>> {
        self.list_sessions_filtered(None)
    }

    pub fn list_sessions_filtered(&self, query: Option<&str>) -> Result<Vec<SessionSummary>> {
        core_list_sessions_filtered(&self.workdir, query)
    }

    pub fn delete_session(&self, session_id: &str) -> Result<()> {
        validate_session_id(session_id)?;
        if self.is_session_running(session_id) {
            bail!("cannot delete active session `{session_id}`; stop it first");
        }
        {
            self.sessions
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(session_id);
        }
        core_delete_session(&self.workdir, session_id)?;
        self.resolve_pending_for_session(session_id);
        let _ = self.events_tx.send(RemoteEvent::AuxUpdated {
            session_id: session_id.to_owned(),
            tasks: Vec::new(),
            subagents: Vec::new(),
            board: Vec::new(),
            artifacts: Vec::new(),
            stats: None,
            dirty_files: None,
            active_sessions: self.active_session_ids(),
        });
        Ok(())
    }

    pub fn fork_session(
        &self,
        source_session_id: &str,
        at_turn: Option<usize>,
    ) -> Result<SessionSnapshot> {
        core_fork_session(&self.workdir, source_session_id, at_turn)
    }

    pub async fn undo_session(
        &self,
        session_id: &str,
        mode: RewindMode,
        checkpoint_id: Option<usize>,
    ) -> Result<RewindResp> {
        validate_session_id(session_id)?;
        if self.is_session_running(session_id) {
            bail!("cannot undo while session `{session_id}` is running; stop it first");
        }
        let mut snap = SessionSnapshot::load(&self.workdir, session_id)?;
        let session_dir = self.session_dir(session_id);
        let mut cp = CheckpointStore::load_or_new(&session_dir);
        let (target_id, target_turn_index) = match checkpoint_id {
            Some(cid) => cp
                .list()
                .iter()
                .find(|e| e.id == cid)
                .map(|e| (e.id, e.turn_index))
                .with_context(|| format!("unknown checkpoint id {cid}"))?,
            None => cp
                .list()
                .iter()
                .rev()
                .find(|e| !e.files.is_empty())
                .or_else(|| cp.list().last())
                .map(|e| (e.id, e.turn_index))
                .context("no checkpoints available to undo")?,
        };

        let restored_files = match mode {
            RewindMode::FilesOnly | RewindMode::Both => {
                cp.rewind_files(&self.workdir, target_id)?
            }
            RewindMode::ChatOnly => Vec::new(),
        };
        if matches!(mode, RewindMode::ChatOnly | RewindMode::Both) {
            snap.turns.retain(|t| t.index < target_turn_index);
            snap.updated_ms = now_ms();
            snap.save_atomic(&session_dir)?;
        }
        self.emit_aux_updated(
            session_id,
            matches!(mode, RewindMode::FilesOnly | RewindMode::Both),
        )
        .await;
        Ok(RewindResp {
            session_id: session_id.to_owned(),
            restored_files,
            checkpoint_id: Some(target_id),
        })
    }

    pub async fn redo_session(&self, session_id: &str) -> Result<RewindResp> {
        validate_session_id(session_id)?;
        if self.is_session_running(session_id) {
            bail!("cannot redo while session `{session_id}` is running; stop it first");
        }
        let _ = SessionSnapshot::load(&self.workdir, session_id)?;
        let session_dir = self.session_dir(session_id);
        let mut cp = CheckpointStore::load_or_new(&session_dir);
        let restored_files = cp.redo_files(&self.workdir)?;
        self.emit_aux_updated(session_id, true).await;
        Ok(RewindResp {
            session_id: session_id.to_owned(),
            restored_files,
            checkpoint_id: None,
        })
    }

    pub async fn session_diff(
        &self,
        session_id: &str,
        path: Option<&str>,
        staged: bool,
    ) -> Result<SessionDiffResp> {
        validate_session_id(session_id)?;
        let state_path = self.session_dir(session_id).join("state.json");
        if !state_path.is_file() {
            bail!("session `{session_id}` not found");
        }
        let files = git_status_lines(&self.workdir).await.unwrap_or_default();
        let trimmed_path = path.map(str::trim).filter(|p| !p.is_empty());
        let (norm_rel, diff) = if let Some(raw_path) = trimmed_path {
            let target = ensure_within_worktree(&self.workdir, Path::new(raw_path))?;
            let rel = target
                .strip_prefix(&self.workdir)
                .map_or_else(|_| raw_path.replace('\\', "/"), display_path_slash);
            let mut out = if staged {
                git_output(&self.workdir, &["diff", "--staged", "--", &rel])
                    .await
                    .unwrap_or_default()
            } else {
                git_output(&self.workdir, &["diff", "--", &rel])
                    .await
                    .unwrap_or_default()
            };
            if out.trim().is_empty()
                && !staged
                && target.is_file()
                && let Ok(meta) = std::fs::metadata(&target)
                && meta.len() <= MAX_UNTRACKED_DIFF_BYTES
                && let Ok(after) = std::fs::read_to_string(&target)
            {
                out = compute_unified_diff(&rel, "", &after);
            }
            (Some(rel), out)
        } else {
            let out = git_diff(&self.workdir, staged).await.unwrap_or_default();
            (None, out)
        };
        Ok(SessionDiffResp {
            session_id: session_id.to_owned(),
            path: norm_rel,
            staged,
            diff,
            files,
        })
    }

    pub fn export_session(&self, session_id: &str, format: &str) -> Result<SessionExportResp> {
        let snap = SessionSnapshot::load(&self.workdir, session_id)?;
        let (fmt, content) = match format.trim().to_ascii_lowercase().as_str() {
            "" | "md" | "markdown" => ("md", export_session_markdown(&snap)),
            "json" => ("json", serde_json::to_string_pretty(&snap)?),
            other => bail!("unsupported export format `{other}` (expected `md` or `json`)"),
        };
        Ok(SessionExportResp {
            session_id: session_id.to_owned(),
            format: fmt.to_owned(),
            content,
        })
    }

    #[must_use]
    pub fn list_commands(&self) -> Vec<CommandSpec> {
        let skills = SkillCatalog::discover(&self.workdir);
        discover_commands(&self.workdir, &skills)
    }

    pub fn workspace_files(
        &self,
        query: Option<&str>,
        limit: Option<usize>,
    ) -> Result<Vec<String>> {
        let cap = limit.unwrap_or(200).clamp(1, 1000);
        list_workspace_files(&self.workdir, query, cap)
    }

    pub fn session_detail(&self, session_id: &str) -> Result<SessionDetail> {
        let snapshot = SessionSnapshot::load(&self.workdir, session_id)?;
        let session_dir = self.session_dir(session_id);
        let aux = self.collect_session_aux(session_id);
        let (tasks, subagents, artifacts, board) =
            (aux.tasks, aux.subagents, aux.artifacts, aux.board);
        let checkpoints = CheckpointStore::load_or_new(&session_dir).list().to_vec();
        let cfg = self
            .config
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let endpoint = match snapshot.phase {
            Phase::Plan | Phase::Recover => &cfg.planner,
            Phase::Exec | Phase::Done | Phase::Failed => &cfg.executor,
        };
        let target_context_tokens = endpoint
            .effective_budget(&cfg.context_budget)
            .target_context_tokens;
        let estimated_context_tokens = estimate_turns_tokens(&snapshot.turns);
        let stats = Some(snapshot.stats.clone());
        let is_running = self.is_session_running(session_id);

        Ok(SessionDetail {
            snapshot,
            tasks,
            subagents,
            board,
            artifacts,
            checkpoints,
            stats,
            estimated_context_tokens,
            target_context_tokens,
            is_running,
        })
    }

    pub fn list_artifacts(&self, session_id: &str) -> Vec<ArtifactEntry> {
        if validate_session_id(session_id).is_err() {
            return Vec::new();
        }
        let session_dir = self.session_dir(session_id);
        ArtifactStore::new(&session_dir)
            .list_artifacts()
            .into_iter()
            .map(|(path, metadata)| ArtifactEntry {
                name: metadata.name.clone(),
                path,
                metadata,
            })
            .collect()
    }

    pub fn read_artifact(&self, session_id: &str, name: &str) -> Result<String> {
        validate_session_id(session_id)?;
        let session_dir = self.session_dir(session_id);
        let safe = name.replace(['/', '\\'], "");
        if safe.is_empty() || safe.contains("..") {
            bail!("invalid artifact name `{name}`");
        }
        let path = session_dir.join("artifacts").join(safe);
        std::fs::read_to_string(&path)
            .with_context(|| format!("failed to read artifact {}", path.display()))
    }

    pub fn list_tasks(&self, session_id: &str) -> Vec<BackgroundTaskInfo> {
        self.sessions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(session_id)
            .map(|h| h.tasks.list())
            .unwrap_or_default()
    }

    pub async fn kill_task(&self, session_id: &str, task_id: &str) -> Result<()> {
        let tasks = self
            .sessions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(session_id)
            .map(|h| h.tasks.clone())
            .with_context(|| format!("session `{session_id}` is not active"))?;
        tasks.kill(task_id)?;
        self.emit_aux_updated(session_id, false).await;
        Ok(())
    }

    pub fn list_subagents(&self, session_id: &str) -> Vec<SubagentInfo> {
        self.sessions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(session_id)
            .map(|h| h.subagents.list())
            .unwrap_or_default()
    }

    pub async fn cancel_session(&self, session_id: &str) -> Result<bool> {
        validate_session_id(session_id)?;
        let research_cancel = self
            .research
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(session_id);
        if let Some(tx) = research_cancel {
            let _ = tx.send(());
            self.resolve_pending_for_session(session_id);
            self.emit_aux_updated(session_id, false).await;
            return Ok(true);
        }

        let cancel_tx = self
            .sessions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(session_id)
            .filter(|h| h.running)
            .map(|h| h.cancel_tx.clone());
        if let Some(tx) = cancel_tx {
            let _ = tx.send(true);
            self.resolve_pending_for_session(session_id);
            self.emit_aux_updated(session_id, false).await;
            return Ok(true);
        }

        Ok(false)
    }

    pub async fn emit_aux_updated(&self, session_id: &str, include_dirty_files: bool) {
        let aux = self.collect_session_aux(session_id);
        let dirty_files = if include_dirty_files {
            Some(git_status_lines(&self.workdir).await.unwrap_or_default())
        } else {
            None
        };
        let active_sessions = self.active_session_ids();
        let _ = self.events_tx.send(RemoteEvent::AuxUpdated {
            session_id: session_id.to_owned(),
            tasks: aux.tasks,
            subagents: aux.subagents,
            board: aux.board,
            artifacts: aux.artifacts,
            stats: aux.stats,
            dirty_files,
            active_sessions,
        });
    }

    pub async fn start_or_resume_session(self: &Arc<Self>, req: StartSessionReq) -> Result<String> {
        if let Some(ref sid) = req.session_id {
            validate_session_id(sid)?;
        }
        let cfg = self
            .config
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();

        if req.mode == crate::protocol::SessionMode::Research {
            anyhow::ensure!(
                req.session_id.is_none()
                    && !req.plan_only
                    && req.start_phase.is_none()
                    && req.images.is_empty(),
                "research requires a new session without image attachments"
            );
            return self.start_research(cfg, req);
        }
        anyhow::ensure!(!req.review_plan, "review_plan requires research mode");
        let mut loaded_images = Vec::with_capacity(req.images.len());
        for rel in &req.images {
            loaded_images.push(load_image_attachment(
                &self.workdir,
                rel,
                cfg.vision.default_detail,
                cfg.vision.max_image_bytes.max(1024),
                true,
            )?);
        }
        let is_resume = req
            .session_id
            .as_deref()
            .is_some_and(|sid| self.session_dir(sid).join("state.json").is_file());

        let sid = req
            .session_id
            .clone()
            .unwrap_or_else(|| Uuid::new_v4().to_string()[..8].to_owned());

        let running_tx = {
            let guard = self
                .sessions
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard
                .get(&sid)
                .filter(|h| h.running)
                .map(|h| h.interrupt_tx.clone())
        };
        if let Some(tx) = running_tx {
            if req.prompt.trim() == "/stop" {
                let _ = self.cancel_session(&sid).await?;
                return Ok(sid);
            }
            let (expanded, _, _) = self.expand_prompt_for_worktree(&req.prompt);
            let _ = tx.send(expanded);
            return Ok(sid);
        }

        let (expanded_prompt, cmd_phase, cmd_thinking) =
            self.expand_prompt_for_worktree(&req.prompt);

        let approver = self.build_approver(&sid);
        let interaction = Arc::new(BrokerInteraction {
            session_id: sid.clone(),
            broker: Arc::clone(&self.broker),
        });

        let (cancel_tx, cancel_rx) = watch::channel(false);
        let opts = OrchestratorOptions {
            plan_only: req.plan_only,
            stream: true,
            thinking_override: cmd_thinking,
            start_phase: req.start_phase.or(cmd_phase).unwrap_or(Phase::Plan),
            session_id: Some(sid.clone()),
            cancel_rx: Some(cancel_rx),
            ..OrchestratorOptions::default()
        };

        let mut orch = if is_resume {
            Orchestrator::resume(cfg, &self.workdir, &sid, approver, interaction, opts).await?
        } else {
            Orchestrator::create_with_runtime(cfg, &self.workdir, approver, interaction, opts, None)
                .await?
        };
        if orch.goal.is_empty() {
            orch.goal = req.prompt.clone();
        }

        let (interrupt_tx, interrupt_rx) = mpsc::unbounded_channel();
        orch.user_interrupt_rx = Some(interrupt_rx);
        let (compact_tx, compact_rx) = mpsc::unbounded_channel();
        orch.compact_rx = Some(compact_rx);

        {
            let mut guard = self
                .sessions
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.insert(
                sid.clone(),
                ActiveSessionHandle {
                    interrupt_tx,
                    compact_tx,
                    cancel_tx,
                    tasks: orch.tasks.clone(),
                    subagents: Arc::clone(&orch.subagents),
                    artifacts: orch.artifacts.clone(),
                    running: true,
                },
            );
        }

        let _ = self.events_tx.send(RemoteEvent::SessionStarted {
            session_id: sid.clone(),
            goal: req.prompt.clone(),
        });

        let (ui_tx, mut ui_rx) = mpsc::unbounded_channel::<UiEvent>();
        let ev_tx_fwd = self.events_tx.clone();
        let state_weak = Arc::downgrade(self);
        let sid_fwd = sid.clone();
        tokio::spawn(async move {
            while let Some(ev) = ui_rx.recv().await {
                let emit_aux = matches!(
                    ev,
                    UiEvent::ArtifactWritten { .. }
                        | UiEvent::SubagentEvent { .. }
                        | UiEvent::FileDiff { .. }
                        | UiEvent::ToolResult { .. }
                        | UiEvent::SystemNotification { .. }
                        | UiEvent::Compaction(_)
                        | UiEvent::Done(_)
                );
                let include_dirty = matches!(
                    ev,
                    UiEvent::FileDiff { .. } | UiEvent::Done(_) | UiEvent::ArtifactWritten { .. }
                );
                let _ = ev_tx_fwd.send(RemoteEvent::Ui {
                    session_id: sid_fwd.clone(),
                    payload: ui_event_to_json(&ev),
                });
                if emit_aux && let Some(st) = state_weak.upgrade() {
                    st.emit_aux_updated(&sid_fwd, include_dirty).await;
                }
            }
        });

        let state_ref = Arc::clone(self);
        let sid_run = sid.clone();
        tokio::spawn(async move {
            let res = orch
                .run_task_with_images(&expanded_prompt, loaded_images, Some(ui_tx.clone()))
                .await;
            let should_resolve = res.is_err();
            if let Err(e) = &res {
                let _ = ui_tx.send(UiEvent::Warning(format!("Session failed: {e}")));
            }
            orch.shutdown().await;
            drop(ui_tx);
            {
                let mut guard = state_ref
                    .sessions
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(h) = guard.get_mut(&sid_run) {
                    h.running = false;
                }
            }
            if should_resolve {
                state_ref.resolve_pending_for_session(&sid_run);
            }
            state_ref.emit_aux_updated(&sid_run, true).await;
        });

        Ok(sid)
    }

    fn start_research(self: &Arc<Self>, cfg: Config, req: StartSessionReq) -> Result<String> {
        use dubu_kimchi_core::research::ResearchSession;
        let session = ResearchSession::create(&self.workdir, &req.prompt, &cfg)?;
        let id = session.id.clone();
        let (tx, rx) = tokio::sync::oneshot::channel();
        self.research
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(id.clone(), tx);
        let state = self.clone();
        let sid = id.clone();
        let interaction = Arc::new(BrokerInteraction {
            session_id: id.clone(),
            broker: self.broker.clone(),
        });
        let _ = self.events_tx.send(RemoteEvent::SessionStarted {
            session_id: id.clone(),
            goal: req.prompt,
        });
        tokio::spawn(async move {
            let result = session
                .run(&cfg, req.review_plan, interaction, rx, |r| {
                    let _ = state.events_tx.send(RemoteEvent::Ui {
                        session_id: sid.clone(),
                        payload: serde_json::json!({"kind":"research","data":r}),
                    });
                })
                .await;
            if let Err(e) = result {
                tracing::debug!("research {sid} ended: {e}");
            }
            state
                .research
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&sid);
            state.resolve_pending_for_session(&sid);
            state.emit_aux_updated(&sid, false).await;
        });
        Ok(id)
    }

    pub async fn send_prompt(self: &Arc<Self>, session_id: &str, prompt: String) -> Result<String> {
        self.send_prompt_with_images(session_id, prompt, Vec::new())
            .await
    }

    pub async fn send_prompt_with_images(
        self: &Arc<Self>,
        session_id: &str,
        prompt: String,
        images: Vec<String>,
    ) -> Result<String> {
        validate_session_id(session_id)?;
        if prompt.trim() == "/stop" {
            let _ = self.cancel_session(session_id).await?;
            return Ok(session_id.to_owned());
        }
        {
            let active = self
                .research
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if active.contains_key(session_id) {
                bail!("research is running; use /stop to cancel");
            }
        }
        let running_tx = {
            let guard = self
                .sessions
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard
                .get(session_id)
                .filter(|h| h.running)
                .map(|h| h.interrupt_tx.clone())
        };
        if let Some(tx) = running_tx {
            let (mut expanded, _, _) = self.expand_prompt_for_worktree(&prompt);
            if !images.is_empty() {
                let cfg = self
                    .config
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone();
                let mut validated = Vec::with_capacity(images.len());
                for rel in &images {
                    let att = load_image_attachment(
                        &self.workdir,
                        rel,
                        cfg.vision.default_detail,
                        cfg.vision.max_image_bytes.max(1024),
                        true,
                    )?;
                    validated.push(att.path);
                }
                expanded.push_str(&format!(
                    "\n\nAttached image(s) in worktree (inspect with `fs_read_image`): {}",
                    validated.join(", ")
                ));
            }
            tx.send(expanded)?;
            return Ok(session_id.to_owned());
        }
        self.start_or_resume_session(StartSessionReq {
            mode: Default::default(),
            review_plan: false,
            prompt,
            session_id: Some(session_id.to_owned()),
            plan_only: false,
            start_phase: None,
            images,
        })
        .await
    }

    pub async fn compact_session(
        self: &Arc<Self>,
        session_id: &str,
        req: CompactSessionReq,
    ) -> Result<Option<CompactionReport>> {
        validate_session_id(session_id)?;
        let running_tx = {
            let guard = self
                .sessions
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard
                .get(session_id)
                .filter(|h| h.running)
                .map(|h| h.compact_tx.clone())
        };

        if let Some(tx) = running_tx {
            let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
            tx.send(CompactCommand {
                instructions: req.instructions,
                deterministic: req.deterministic,
                reply_tx: Some(reply_tx),
            })?;
            let res = tokio::time::timeout(std::time::Duration::from_secs(60), reply_rx)
                .await
                .context("timed out waiting for running session to compact")?
                .context("session stopped before returning compaction report")?;
            self.emit_aux_updated(session_id, false).await;
            return res;
        }

        let cfg = self
            .config
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let approver = self.build_approver(session_id);
        let interaction = Arc::new(BrokerInteraction {
            session_id: session_id.to_owned(),
            broker: Arc::clone(&self.broker),
        });
        let opts = OrchestratorOptions {
            session_id: Some(session_id.to_owned()),
            ..OrchestratorOptions::default()
        };
        let mut orch =
            Orchestrator::resume(cfg, &self.workdir, session_id, approver, interaction, opts)
                .await?;
        let (ui_tx, mut ui_rx) = mpsc::unbounded_channel::<UiEvent>();
        let ev_tx = self.events_tx.clone();
        let sid = session_id.to_owned();
        let fwd = tokio::spawn(async move {
            while let Some(ev) = ui_rx.recv().await {
                let _ = ev_tx.send(RemoteEvent::Ui {
                    session_id: sid.clone(),
                    payload: ui_event_to_json(&ev),
                });
            }
        });
        let rep = orch
            .compact_context(
                true,
                req.instructions.as_deref(),
                req.deterministic,
                Some(&ui_tx),
            )
            .await;
        drop(ui_tx);
        let _ = fwd.await;
        self.emit_aux_updated(session_id, false).await;
        rep
    }

    pub async fn run_swarm(
        self: &Arc<Self>,
        session_id: &str,
        tasks: Vec<SwarmTaskInput>,
    ) -> Result<SwarmReport> {
        let cfg = self
            .config
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let repo_root = git_repo_root(&self.workdir).await;
        let approver = self.build_approver(session_id);
        let (ui_tx, mut ui_rx) = mpsc::unbounded_channel::<UiEvent>();
        let ev_tx = self.events_tx.clone();
        let sid = session_id.to_owned();
        tokio::spawn(async move {
            while let Some(ev) = ui_rx.recv().await {
                let _ = ev_tx.send(RemoteEvent::Ui {
                    session_id: sid.clone(),
                    payload: ui_event_to_json(&ev),
                });
            }
        });
        let coord = SwarmCoordinator::new(cfg, repo_root, approver);
        let rep = coord.run_tasks(tasks, Some(ui_tx)).await;
        if validate_session_id(session_id).is_ok() {
            self.emit_aux_updated(session_id, true).await;
        }
        rep
    }

    pub fn resolve_interaction(&self, prompt_id: &str, resp: InteractionResponse) -> Result<()> {
        self.broker.resolve(prompt_id, resp)
    }

    #[must_use]
    pub fn list_pending_interactions(&self) -> Vec<PendingInteractionInfo> {
        self.broker.list_pending()
    }

    fn session_dir(&self, session_id: &str) -> PathBuf {
        self.workdir
            .join(".dubu-kimchi")
            .join("sessions")
            .join(session_id)
    }

    fn build_approver(&self, session_id: &str) -> Arc<BrokerApprover> {
        Arc::new(
            BrokerApprover {
                session_id: session_id.to_owned(),
                mode: Arc::clone(&self.permission_mode),
                broker: Arc::clone(&self.broker),
                permission_store: None,
            }
            .with_permission_store(Arc::clone(&self.permission_store)),
        )
    }

    fn is_session_running(&self, session_id: &str) -> bool {
        let coding = self
            .sessions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(session_id)
            .is_some_and(|h| h.running);
        if coding {
            return true;
        }
        self.research
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(session_id)
    }

    fn active_session_ids(&self) -> Vec<String> {
        let mut active: Vec<String> = self
            .sessions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .filter(|(_, h)| h.running)
            .map(|(id, _)| id.clone())
            .collect();
        active.extend(
            self.research
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .keys()
                .cloned(),
        );
        active.sort();
        active.dedup();
        active
    }

    fn resolve_pending_for_session(&self, session_id: &str) {
        for info in self
            .broker
            .list_pending()
            .into_iter()
            .filter(|p| p.session_id == session_id)
        {
            let response = match info.request {
                InteractionKind::Approval(_) => InteractionResponse::Approval {
                    allow: false,
                    scope: ApprovalScope::Once,
                },
                InteractionKind::Questions { .. } => {
                    InteractionResponse::Questions { answers: vec![] }
                }
                InteractionKind::ArtifactReview { .. } => InteractionResponse::ArtifactReview {
                    proceed: false,
                    feedback: None,
                },
            };
            let _ = self.broker.resolve(&info.prompt_id, response);
            let _ = self.events_tx.send(RemoteEvent::InteractionResolved {
                prompt_id: info.prompt_id,
            });
        }
    }

    fn collect_session_aux(&self, session_id: &str) -> SessionAux {
        if validate_session_id(session_id).is_err() {
            return SessionAux {
                tasks: Vec::new(),
                subagents: Vec::new(),
                artifacts: Vec::new(),
                board: Vec::new(),
                stats: None,
            };
        }
        let session_dir = self.session_dir(session_id);
        let (tasks, subagents, artifacts_store) = {
            let guard = self
                .sessions
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(h) = guard.get(session_id) {
                (h.tasks.list(), h.subagents.list(), h.artifacts.clone())
            } else {
                (Vec::new(), Vec::new(), ArtifactStore::new(&session_dir))
            }
        };
        let artifacts = artifacts_store
            .list_artifacts()
            .into_iter()
            .map(|(path, metadata)| ArtifactEntry {
                name: metadata.name.clone(),
                path,
                metadata,
            })
            .collect();
        let board_path = session_dir.join("swarm_board.jsonl");
        let board = if let Ok(raw) = std::fs::read_to_string(&board_path) {
            raw.lines()
                .filter_map(|l| serde_json::from_str::<SwarmBoardEntry>(l).ok())
                .collect()
        } else {
            Vec::new()
        };
        let stats = SessionSnapshot::load(&self.workdir, session_id)
            .ok()
            .map(|s| s.stats);
        SessionAux {
            tasks,
            subagents,
            artifacts,
            board,
            stats,
        }
    }

    fn expand_prompt_for_worktree(
        &self,
        raw_prompt: &str,
    ) -> (String, Option<Phase>, Option<ThinkingEffort>) {
        let trimmed = raw_prompt.trim();
        if let Some(after_slash) = trimmed.strip_prefix('/') {
            let split_idx = after_slash
                .find(char::is_whitespace)
                .unwrap_or(after_slash.len());
            let cmd_name = &after_slash[..split_idx];
            let args = after_slash[split_idx..].trim();
            if !cmd_name.is_empty() {
                let skills = SkillCatalog::discover(&self.workdir);
                let cmds = discover_commands(&self.workdir, &skills);
                if let Some(spec) = cmds
                    .iter()
                    .find(|c| c.name == cmd_name && c.source != CommandSource::Builtin)
                {
                    let cmd_expanded = expand_command_template(spec, args);
                    let phase = spec.phase.as_deref().and_then(parse_phase_name);
                    let thinking = spec
                        .thinking_effort
                        .as_deref()
                        .and_then(ThinkingEffort::parse);
                    let (with_mentions, _) = expand_file_mentions(&self.workdir, &cmd_expanded);
                    return (with_mentions, phase, thinking);
                }
            }
        }
        let (with_mentions, _) = expand_file_mentions(&self.workdir, raw_prompt);
        (with_mentions, None, None)
    }
}

fn parse_phase_name(raw: &str) -> Option<Phase> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "plan" => Some(Phase::Plan),
        "exec" => Some(Phase::Exec),
        "recover" => Some(Phase::Recover),
        _ => None,
    }
}

fn estimate_turns_tokens(turns: &[TurnRecord]) -> usize {
    let start = turns
        .iter()
        .rposition(|t| t.is_compaction_checkpoint)
        .unwrap_or(0);
    let mut chars = 0usize;
    for turn in &turns[start..] {
        chars = chars.saturating_add(turn.message.content.len());
        if let Some(ref args) = turn.message.tool_arguments {
            chars = chars.saturating_add(args.len());
        }
        chars = chars.saturating_add(80);
    }
    chars / 4
}

fn now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis())
}
