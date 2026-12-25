use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::{Semaphore, mpsc};
use tokio::task::JoinSet;
use uuid::Uuid;

use crate::config::{Config, ServingTopology, SleepModeConfig};
use crate::llm::limits::ApiLimitTracker;
use crate::orchestrator::state::{Orchestrator, OrchestratorOptions, UiEvent};
use crate::orchestrator::trace::TraceStats;
use crate::runtime::interaction::HeadlessInteraction;
use crate::sandbox::policy::SharedApprover;
use crate::tools::git::{create_worktree, remove_clean_worktree, worktree_diff_stat};
use crate::tools::registry::SwarmTaskInput;
use crate::types::Phase;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwarmSpec {
    #[serde(default)]
    pub base_ref: Option<String>,
    pub tasks: Vec<SwarmTaskInput>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwarmWorkerOutcome {
    pub task_id: String,
    pub branch: String,
    pub worktree_path: PathBuf,
    pub final_phase: Phase,
    pub submitted_results: Option<Value>,
    pub diff_stat: String,
    pub summary: String,
    pub stats: TraceStats,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwarmReport {
    pub swarm_id: String,
    pub prefix_sha256: String,
    pub workers: Vec<SwarmWorkerOutcome>,
}

impl SwarmReport {
    #[must_use]
    pub fn has_failures(&self) -> bool {
        self.workers
            .iter()
            .any(|worker| worker.final_phase != Phase::Done)
    }
}

pub struct SwarmCoordinator {
    config: Config,
    repo_root: PathBuf,
    approver: SharedApprover,
    limit_tracker: Option<Arc<ApiLimitTracker>>,
}

impl SwarmCoordinator {
    #[must_use]
    pub fn new(config: Config, repo_root: PathBuf, approver: SharedApprover) -> Self {
        Self {
            config,
            repo_root,
            approver,
            limit_tracker: None,
        }
    }

    #[must_use]
    pub fn with_limit_tracker(mut self, limit_tracker: Arc<ApiLimitTracker>) -> Self {
        self.limit_tracker = Some(limit_tracker);
        self
    }

    pub async fn run_spec(
        &self,
        spec: SwarmSpec,
        event_tx: Option<mpsc::UnboundedSender<UiEvent>>,
    ) -> Result<SwarmReport> {
        self.run_tasks_with_ref(spec.tasks, spec.base_ref.as_deref(), event_tx)
            .await
    }

    pub fn run_tasks<'a>(
        &'a self,
        tasks: Vec<SwarmTaskInput>,
        event_tx: Option<mpsc::UnboundedSender<UiEvent>>,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<SwarmReport>> + Send + 'a>> {
        Box::pin(self.run_tasks_with_ref(tasks, None, event_tx))
    }

    async fn run_tasks_with_ref(
        &self,
        tasks: Vec<SwarmTaskInput>,
        base_ref: Option<&str>,
        event_tx: Option<mpsc::UnboundedSender<UiEvent>>,
    ) -> Result<SwarmReport> {
        let swarm_id = Uuid::new_v4().to_string()[..8].to_owned();
        let base = base_ref.unwrap_or("HEAD").to_owned();
        let concurrency = self.config.swarm.max_concurrency.max(1);
        let sem = Arc::new(Semaphore::new(concurrency));
        let mut join_set = JoinSet::new();
        let mut pending = HashMap::new();
        let mut identifiers = HashSet::new();
        let mut jobs = Vec::with_capacity(tasks.len());

        for task in tasks {
            let safe_id: String = task
                .id
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                        c
                    } else {
                        '-'
                    }
                })
                .collect();
            if safe_id.is_empty() || !identifiers.insert(safe_id.clone()) {
                bail!(
                    "Swarm task ID must produce a unique, nonempty worktree name: {:?}",
                    task.id
                );
            }
            jobs.push((task, safe_id));
        }

        let mut worker_config = self.config.clone();
        if let Some(ref swarm_ep) = worker_config.swarm.endpoint {
            worker_config.executor = swarm_ep.clone();
            worker_config.planner = swarm_ep.clone();
            worker_config.topology = ServingTopology::SingleModelAdaptive;
            worker_config.sleep_mode = SleepModeConfig::None;
        } else if concurrency > 1 && worker_config.topology == ServingTopology::SleepSwappedDual {
            // A worker in recovery cannot put another worker's model to sleep.
            worker_config.sleep_mode = SleepModeConfig::None;
        }

        let shared_limits = self.limit_tracker.clone().unwrap_or_else(|| {
            ApiLimitTracker::new(self.config.api_limits.clone(), &self.repo_root)
        });

        for (task, safe_id) in jobs {
            let permit = Arc::clone(&sem).acquire_owned().await?;
            let cfg = worker_config.clone();
            let repo_root = self.repo_root.clone();
            let approver = Arc::clone(&self.approver);
            let tx = event_tx.clone();
            let base = base.clone();
            let worker_limits = Arc::clone(&shared_limits);
            let session_id = format!("swarm-{swarm_id}-{safe_id}");
            let initial = SwarmWorkerOutcome {
                task_id: task.id.clone(),
                branch: format!("swarm/{swarm_id}/{safe_id}"),
                worktree_path: repo_root
                    .join(".dubu-kimchi")
                    .join("worktrees")
                    .join(&swarm_id)
                    .join(&safe_id),
                final_phase: Phase::Failed,
                submitted_results: None,
                diff_stat: String::new(),
                summary: String::new(),
                stats: TraceStats::default(),
            };
            let mut worker = initial.clone();

            let handle = join_set.spawn(async move {
                let _permit = permit;
                let cleanup_worktrees = cfg.swarm.cleanup_worktrees;
                let result = async {
                    create_worktree(&repo_root, &worker.worktree_path, &worker.branch, &base)
                        .await
                        .context("Create swarm worktree")?;
                    let worker_prompt = format!(
                        "SWARM SUBTASK `{}` (isolated worktree).\n\nTask:\n{}\n\nYou MUST finish by calling `submit_results` with JSON matching this schema:\n{}",
                        task.id,
                        task.prompt,
                        serde_json::to_string_pretty(&task.output_schema)?
                    );
                    let mut orch = Orchestrator::create_with_runtime_and_limits(
                        cfg,
                        &worker.worktree_path,
                        approver,
                        Arc::new(HeadlessInteraction),
                        OrchestratorOptions {
                            stream: false,
                            start_phase: Phase::Exec,
                            is_swarm_worker: true,
                            worker_output_schema: Some(task.output_schema),
                            session_id: Some(session_id),
                            ..OrchestratorOptions::default()
                        },
                        None,
                        Some(worker_limits),
                    )
                    .await
                    .context("Initialize swarm worker")?;

                    let (worker_tx, forward_handle) = if let Some(parent_tx) = tx.clone() {
                        let (w_tx, mut w_rx) = mpsc::unbounded_channel::<UiEvent>();
                        let worker_label = task.id.clone();
                        let handle = tokio::spawn(async move {
                            while let Some(ev) = w_rx.recv().await {
                                match ev {
                                    // Never leak a worker's terminal Done event onto the coordinator stream.
                                    UiEvent::Done(done) => {
                                        let _ = parent_tx.send(UiEvent::SystemNotification {
                                            sender: format!("swarm:{worker_label}"),
                                            title: format!(
                                                "Worker `{worker_label}` finished ({})",
                                                done.final_phase.as_str()
                                            ),
                                        });
                                    }
                                    other => {
                                        let _ = parent_tx.send(other);
                                    }
                                }
                            }
                        });
                        (Some(w_tx), Some(handle))
                    } else {
                        (None, None)
                    };

                    let outcome = match Box::pin(orch.run_task(&worker_prompt, worker_tx)).await {
                        Ok(outcome) => outcome,
                        Err(err) => {
                            let (fail_tx, fail_handle) = if let Some(parent_tx) = tx.clone() {
                                let (w_tx, mut w_rx) = mpsc::unbounded_channel::<UiEvent>();
                                let worker_label = task.id.clone();
                                let handle = tokio::spawn(async move {
                                    while let Some(ev) = w_rx.recv().await {
                                        if let UiEvent::Done(done) = ev {
                                            let _ = parent_tx.send(UiEvent::SystemNotification {
                                                sender: format!("swarm:{worker_label}"),
                                                title: format!(
                                                    "Worker `{worker_label}` failed ({})",
                                                    done.final_phase.as_str()
                                                ),
                                            });
                                        } else {
                                            let _ = parent_tx.send(ev);
                                        }
                                    }
                                });
                                (Some(w_tx), Some(handle))
                            } else {
                                (None, None)
                            };
                            let out = orch.fail_run(format!("{err:#}"), fail_tx.as_ref());
                            drop(fail_tx);
                            if let Some(h) = fail_handle {
                                let _ = h.await;
                            }
                            out
                        }
                    };
                    if let Some(h) = forward_handle {
                        let _ = h.await;
                    }
                    worker.final_phase = outcome.final_phase;
                    worker.submitted_results = outcome.swarm_submitted_results;
                    worker.summary = outcome.summary;
                    worker.stats = outcome.stats;
                    Ok::<_, anyhow::Error>(())
                }
                .await;

                if let Err(err) = result {
                    worker.summary = format!("{err:#}");
                } else {
                    match worktree_diff_stat(&worker.worktree_path).await {
                        Ok(stat) => {
                            if cleanup_worktrees && worker.final_phase == Phase::Done && stat.is_empty() {
                                let _ = remove_clean_worktree(&repo_root, &worker.worktree_path).await;
                            }
                            worker.diff_stat = stat;
                        }
                        Err(err) => worker.diff_stat = format!("Unable to inspect worktree: {err:#}"),
                    }
                }
                worker
            });
            pending.insert(handle.id(), initial);
        }

        let mut workers = Vec::with_capacity(pending.len());
        while let Some(res) = join_set.join_next_with_id().await {
            match res {
                Ok((id, outcome)) => {
                    pending.remove(&id);
                    workers.push(outcome);
                }
                Err(err) => {
                    let mut outcome = pending.remove(&err.id()).expect("worker is registered");
                    outcome.summary = format!("Swarm worker stopped: {err}");
                    if let Ok(stat) = worktree_diff_stat(&outcome.worktree_path).await {
                        outcome.diff_stat = stat;
                    }
                    workers.push(outcome);
                }
            }
        }
        workers.sort_by(|a, b| a.task_id.cmp(&b.task_id));

        let prefix_sha256 = workers
            .iter()
            .find(|worker| !worker.stats.prefix_sha256.is_empty())
            .map(|worker| worker.stats.prefix_sha256.clone())
            .unwrap_or_default();

        Ok(SwarmReport {
            swarm_id,
            prefix_sha256,
            workers,
        })
    }
}
