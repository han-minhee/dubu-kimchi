use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, RwLock};

use anyhow::{Context, Result, bail};
use dubu_kimchi_core::config::{Config, PermissionMode, ThinkingEffort};
use dubu_kimchi_core::context::epoch::CompactionReport;
use dubu_kimchi_core::llm::vision::load_image_attachment;
use dubu_kimchi_core::orchestrator::state::{
    CompactCommand, Orchestrator, OrchestratorOptions, UiEvent,
};
use dubu_kimchi_core::orchestrator::swarm::{SwarmCoordinator, SwarmReport};
use dubu_kimchi_core::path_util::normalize_path;
use dubu_kimchi_core::runtime::artifacts::{ArtifactStore, SessionSnapshot, list_sessions};
use dubu_kimchi_core::runtime::interaction::{
    BrokerApprover, BrokerInteraction, InteractionBroker, InteractionResponse,
    PendingInteractionInfo,
};
use dubu_kimchi_core::runtime::subagents::{SubagentInfo, SubagentManager, SwarmBoardEntry};
use dubu_kimchi_core::runtime::tasks::{BackgroundTaskInfo, TaskManager};
use dubu_kimchi_core::tools::git::{git_branch, git_repo_root, git_status_lines};
use dubu_kimchi_core::tools::registry::SwarmTaskInput;
use dubu_kimchi_core::types::Phase;
use subtle::ConstantTimeEq;
use tokio::sync::{broadcast, mpsc};
use uuid::Uuid;

use crate::protocol::{
    ArtifactEntry, CompactSessionReq, RemoteEvent, ServerStatus, SessionDetail, SettingsReq,
    StartSessionReq, ui_event_to_json,
};

struct ActiveSessionHandle {
    interrupt_tx: mpsc::UnboundedSender<String>,
    compact_tx: mpsc::UnboundedSender<CompactCommand>,
    tasks: TaskManager,
    subagents: Arc<SubagentManager>,
    artifacts: ArtifactStore,
    running: bool,
}

/// Shared daemon state powering both the local `ratatui` TUI and the remote Axum Web/WS/SSE server.
pub struct DaemonState {
    pub config: RwLock<Config>,
    pub permission_mode: Arc<RwLock<PermissionMode>>,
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
        let mut active_sessions: Vec<String> = self
            .sessions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .filter(|(_, h)| h.running)
            .map(|(id, _)| id.clone())
            .collect();

        active_sessions.extend(
            self.research
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .keys()
                .cloned(),
        );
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
            permission_mode: perm,
            auth_required: self.auth_token.is_some(),
            active_sessions,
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

    pub fn list_sessions(
        &self,
    ) -> Result<Vec<dubu_kimchi_core::runtime::artifacts::SessionSummary>> {
        list_sessions(&self.workdir)
    }

    pub fn session_detail(&self, session_id: &str) -> Result<SessionDetail> {
        let snapshot = SessionSnapshot::load(&self.workdir, session_id)?;
        let session_dir = self
            .workdir
            .join(".dubu-kimchi")
            .join("sessions")
            .join(session_id);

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

        Ok(SessionDetail {
            snapshot,
            tasks,
            subagents,
            board,
            artifacts,
        })
    }

    pub fn list_artifacts(&self, session_id: &str) -> Vec<ArtifactEntry> {
        let session_dir = self
            .workdir
            .join(".dubu-kimchi")
            .join("sessions")
            .join(session_id);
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
        let session_dir = self
            .workdir
            .join(".dubu-kimchi")
            .join("sessions")
            .join(session_id);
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

    pub fn kill_task(&self, session_id: &str, task_id: &str) -> Result<()> {
        let tasks = self
            .sessions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(session_id)
            .map(|h| h.tasks.clone())
            .with_context(|| format!("session `{session_id}` is not active"))?;
        tasks.kill(task_id)
    }

    pub fn list_subagents(&self, session_id: &str) -> Vec<SubagentInfo> {
        self.sessions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(session_id)
            .map(|h| h.subagents.list())
            .unwrap_or_default()
    }

    pub async fn start_or_resume_session(self: &Arc<Self>, req: StartSessionReq) -> Result<String> {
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
        let is_resume = req.session_id.as_deref().is_some_and(|sid| {
            self.workdir
                .join(".dubu-kimchi")
                .join("sessions")
                .join(sid)
                .join("state.json")
                .is_file()
        });

        let sid = req
            .session_id
            .clone()
            .unwrap_or_else(|| Uuid::new_v4().to_string()[..8].to_owned());

        {
            let guard = self
                .sessions
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(h) = guard.get(&sid)
                && h.running
            {
                let _ = h.interrupt_tx.send(req.prompt.clone());
                return Ok(sid);
            }
        }

        let approver = Arc::new(BrokerApprover {
            session_id: sid.clone(),
            mode: Arc::clone(&self.permission_mode),
            broker: Arc::clone(&self.broker),
        });
        let interaction = Arc::new(BrokerInteraction {
            session_id: sid.clone(),
            broker: Arc::clone(&self.broker),
        });

        let opts = OrchestratorOptions {
            plan_only: req.plan_only,
            stream: true,
            start_phase: req.start_phase.unwrap_or(Phase::Plan),
            session_id: Some(sid.clone()),
            ..OrchestratorOptions::default()
        };

        let mut orch = if is_resume {
            Orchestrator::resume(cfg, &self.workdir, &sid, approver, interaction, opts).await?
        } else {
            Orchestrator::create_with_runtime(cfg, &self.workdir, approver, interaction, opts, None)
                .await?
        };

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
        let sid_fwd = sid.clone();
        tokio::spawn(async move {
            while let Some(ev) = ui_rx.recv().await {
                let _ = ev_tx_fwd.send(RemoteEvent::Ui {
                    session_id: sid_fwd.clone(),
                    payload: ui_event_to_json(&ev),
                });
            }
        });

        let state_ref = Arc::clone(self);
        let sid_run = sid.clone();
        let prompt = req.prompt;
        tokio::spawn(async move {
            let res = orch
                .run_task_with_images(&prompt, loaded_images, Some(ui_tx.clone()))
                .await;
            if let Err(e) = res {
                let _ = ui_tx.send(UiEvent::Warning(format!("Session failed: {e}")));
            }
            let mut guard = state_ref
                .sessions
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(h) = guard.get_mut(&sid_run) {
                h.running = false;
            }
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
            for info in state
                .broker
                .list_pending()
                .into_iter()
                .filter(|p| p.session_id == sid)
            {
                let _ = state.broker.resolve(
                    &info.prompt_id,
                    InteractionResponse::Questions { answers: vec![] },
                );
                let _ = state.events_tx.send(RemoteEvent::InteractionResolved {
                    prompt_id: info.prompt_id,
                });
            }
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
        mut prompt: String,
        images: Vec<String>,
    ) -> Result<String> {
        {
            let mut active = self
                .research
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if active.contains_key(session_id) {
                anyhow::ensure!(
                    prompt.trim() == "/stop",
                    "research is running; use /stop to cancel"
                );
                if let Some(cancel) = active.remove(session_id) {
                    let _ = cancel.send(());
                }
                return Ok(session_id.to_owned());
            }
        }
        {
            let guard = self
                .sessions
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(h) = guard.get(session_id)
                && h.running
            {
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
                    prompt.push_str(&format!(
                        "\n\nAttached image(s) in worktree (inspect with `fs_read_image`): {}",
                        validated.join(", ")
                    ));
                }
                h.interrupt_tx.send(prompt)?;
                return Ok(session_id.to_owned());
            }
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
            return res;
        }

        let cfg = self
            .config
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let approver = Arc::new(BrokerApprover {
            session_id: session_id.to_owned(),
            mode: Arc::clone(&self.permission_mode),
            broker: Arc::clone(&self.broker),
        });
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
        let approver = Arc::new(BrokerApprover {
            session_id: session_id.to_owned(),
            mode: Arc::clone(&self.permission_mode),
            broker: Arc::clone(&self.broker),
        });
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
        coord.run_tasks(tasks, Some(ui_tx)).await
    }

    pub fn resolve_interaction(&self, prompt_id: &str, resp: InteractionResponse) -> Result<()> {
        self.broker.resolve(prompt_id, resp)
    }

    #[must_use]
    pub fn list_pending_interactions(&self) -> Vec<PendingInteractionInfo> {
        self.broker.list_pending()
    }
}
