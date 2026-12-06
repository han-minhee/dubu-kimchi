use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::{Semaphore, mpsc};
use tokio::task::JoinSet;
use uuid::Uuid;

use crate::config::{Config, ServingTopology, SleepModeConfig};
use crate::orchestrator::state::{Orchestrator, OrchestratorOptions, UiEvent};
use crate::orchestrator::trace::TraceStats;
use crate::sandbox::policy::SharedApprover;
use crate::tools::git::{create_worktree, remove_worktree, worktree_diff_stat};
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

pub struct SwarmCoordinator {
    config: Config,
    repo_root: PathBuf,
    approver: SharedApprover,
}

impl SwarmCoordinator {
    #[must_use]
    pub fn new(config: Config, repo_root: PathBuf, approver: SharedApprover) -> Self {
        Self {
            config,
            repo_root,
            approver,
        }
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

        for task in tasks {
            let permit = Arc::clone(&sem).acquire_owned().await?;
            let mut cfg = self.config.clone();
            if let Some(ref swarm_ep) = cfg.swarm.endpoint {
                cfg.executor = swarm_ep.clone();
                cfg.planner = swarm_ep.clone();
                cfg.topology = ServingTopology::SingleModelAdaptive;
                cfg.sleep_mode = SleepModeConfig::None;
            } else if concurrency > 1 && cfg.topology == ServingTopology::SleepSwappedDual {
                // Prevent a recovering worker from putting a shared GPU to sleep while siblings run.
                cfg.sleep_mode = SleepModeConfig::None;
            }
            let repo_root = self.repo_root.clone();
            let approver = Arc::clone(&self.approver);
            let tx = event_tx.clone();
            let swarm_id_cl = swarm_id.clone();
            let base_cl = base.clone();

            join_set.spawn(async move {
                let _permit = permit;
                let safe_id: String = task
                    .id
                    .chars()
                    .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '-' })
                    .collect();
                let branch = format!("swarm/{swarm_id_cl}/{safe_id}");
                let wt_path = repo_root
                    .join(".dubu-kimchi")
                    .join("worktrees")
                    .join(&swarm_id_cl)
                    .join(&safe_id);

                create_worktree(&repo_root, &wt_path, &branch, &base_cl).await?;

                let worker_prompt = format!(
                    "SWARM SUBTASK `{}` (isolated worktree).\n\nTask:\n{}\n\nYou MUST finish by calling `submit_results` with JSON matching this schema:\n{}",
                    task.id,
                    task.prompt,
                    serde_json::to_string_pretty(&task.output_schema).unwrap_or_default()
                );

                let mut orch = Orchestrator::create(
                    cfg.clone(),
                    &wt_path,
                    approver,
                    OrchestratorOptions {
                        plan_only: false,
                        stream: false,
                        thinking_override: None,
                        start_phase: Phase::Exec,
                        is_swarm_worker: true,
                        worker_output_schema: Some(task.output_schema.clone()),
                        session_id: Some(format!("swarm-{swarm_id_cl}-{safe_id}")),
                        ..OrchestratorOptions::default()
                    },
                )
                .await?;

                let outcome = Box::pin(orch.run_task(&worker_prompt, tx)).await?;
                let diff_stat = worktree_diff_stat(&wt_path).await.unwrap_or_default();

                if cfg.swarm.cleanup_worktrees {
                    let _ = remove_worktree(&repo_root, &wt_path).await;
                }

                Ok::<SwarmWorkerOutcome, anyhow::Error>(SwarmWorkerOutcome {
                    task_id: task.id,
                    branch,
                    worktree_path: wt_path,
                    final_phase: outcome.final_phase,
                    submitted_results: outcome.swarm_submitted_results,
                    diff_stat,
                    summary: outcome.summary,
                    stats: outcome.stats,
                })
            });
        }

        let mut workers = Vec::new();
        while let Some(res) = join_set.join_next().await {
            workers.push(res??);
        }
        workers.sort_by(|a, b| a.task_id.cmp(&b.task_id));

        let prefix_sha256 = workers
            .first()
            .map(|w| w.stats.prefix_sha256.clone())
            .unwrap_or_default();

        Ok(SwarmReport {
            swarm_id,
            prefix_sha256,
            workers,
        })
    }
}
