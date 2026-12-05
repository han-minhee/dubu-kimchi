use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use tempfile::tempdir;

use crate::config::Config;
use crate::orchestrator::state::{Orchestrator, OrchestratorOptions};
use crate::sandbox::os::SandboxedRunner;
use crate::sandbox::policy::SharedApprover;
use crate::tools::git::git_output;
use crate::types::Phase;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchTask {
    pub id: String,
    pub repo_path: PathBuf,
    #[serde(default)]
    pub commit_ref: Option<String>,
    pub prompt: String,
    pub verify_command: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchProfile {
    pub name: String,
    pub config_path: PathBuf,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchSuite {
    pub tasks: Vec<BenchTask>,
    pub profiles: Vec<BenchProfile>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchRunRecord {
    pub task_id: String,
    pub profile: String,
    pub run_order: usize,
    pub completion_ms: u64,
    pub final_phase: Phase,
    pub verify_passed: bool,
    pub edit_attempts: usize,
    pub edit_rejections: usize,
    pub edit_rejection_rate: f64,
    pub kv_cache_hit_ratio: f64,
    pub prefix_invariance_pct: f64,
    pub model_swaps: usize,
    pub total_swap_ms: u64,
    pub recoveries: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchProfileAggregate {
    pub profile: String,
    pub total_runs: usize,
    pub verify_pass_rate: f64,
    pub avg_completion_ms: f64,
    pub avg_edit_rejection_rate: f64,
    pub avg_kv_cache_hit_ratio: f64,
    pub prefix_invariance_pct: f64,
    pub total_recoveries: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchReport {
    pub runs: Vec<BenchRunRecord>,
    pub aggregates: Vec<BenchProfileAggregate>,
}

impl BenchReport {
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        out.push_str("| Profile | Runs | Pass Rate | Avg Time (ms) | Edit Reject Rate | KV Cache Hit | Prefix Invariance | Recoveries |\n");
        out.push_str("|---|---:|---:|---:|---:|---:|---:|---:|\n");
        for agg in &self.aggregates {
            out.push_str(&format!(
                "| {} | {} | {:.1}% | {:.0} | {:.1}% | {:.1}% | {:.1}% | {} |\n",
                agg.profile,
                agg.total_runs,
                agg.verify_pass_rate * 100.0,
                agg.avg_completion_ms,
                agg.avg_edit_rejection_rate * 100.0,
                agg.avg_kv_cache_hit_ratio * 100.0,
                agg.prefix_invariance_pct,
                agg.total_recoveries
            ));
        }
        out
    }
}

/// Run a Stage 6 controlled benchmark alternating profile execution order across tasks
/// in isolated temporary git checkouts locked to each task's `commit_ref`.
pub async fn run_benchmark_suite(
    suite: &BenchSuite,
    approver: SharedApprover,
) -> Result<BenchReport> {
    let mut loaded_profiles = Vec::with_capacity(suite.profiles.len());
    for p in &suite.profiles {
        let cfg = Config::load(Some(&p.config_path))
            .with_context(|| format!("failed to load bench profile `{}`", p.name))?;
        loaded_profiles.push((p.name.clone(), cfg));
    }

    let mut runs = Vec::new();
    let mut global_order = 0usize;

    for (task_idx, task) in suite.tasks.iter().enumerate() {
        let n = loaded_profiles.len().max(1);
        for offset in 0..loaded_profiles.len() {
            let prof_idx = (task_idx + offset) % n;
            let (prof_name, cfg) = &loaded_profiles[prof_idx];
            global_order += 1;

            let tmp = tempdir()?;
            let workdir = tmp.path().join("checkout");
            let commit = task.commit_ref.as_deref().unwrap_or("HEAD");
            clone_pinned_checkout(&task.repo_path, &workdir, commit).await?;

            let started = Instant::now();
            let mut orch = Orchestrator::create(
                cfg.clone(),
                &workdir,
                approver.clone(),
                OrchestratorOptions {
                    stream: false,
                    ..OrchestratorOptions::default()
                },
            )
            .await?;

            let outcome = orch.run_task(&task.prompt, None).await?;
            let verify_out = SandboxedRunner::new()
                .run_command(
                    &task.verify_command,
                    &workdir,
                    Duration::from_secs(120),
                    None,
                )
                .await?;
            let verify_passed = !verify_out.timed_out && verify_out.exit_code == 0;
            let completion_ms = started.elapsed().as_millis() as u64;

            let edit_rejection_rate = if outcome.stats.edit_attempts > 0 {
                outcome.stats.edit_rejections as f64 / outcome.stats.edit_attempts as f64
            } else {
                0.0
            };
            let prefix_invariance_pct = if outcome.stats.prefix_invariance_checks > 0 {
                100.0
                    * (outcome.stats.prefix_invariance_checks
                        - outcome.stats.prefix_invariance_violations) as f64
                    / outcome.stats.prefix_invariance_checks as f64
            } else {
                100.0
            };

            runs.push(BenchRunRecord {
                task_id: task.id.clone(),
                profile: prof_name.clone(),
                run_order: global_order,
                completion_ms,
                final_phase: outcome.final_phase,
                verify_passed,
                edit_attempts: outcome.stats.edit_attempts,
                edit_rejections: outcome.stats.edit_rejections,
                edit_rejection_rate,
                kv_cache_hit_ratio: outcome.stats.kv_cache_hit_ratio,
                prefix_invariance_pct,
                model_swaps: outcome.stats.model_swaps,
                total_swap_ms: outcome.stats.total_swap_ms,
                recoveries: outcome.stats.recoveries,
            });
        }
    }

    let mut aggregates = Vec::new();
    for (prof_name, _) in &loaded_profiles {
        let p_runs: Vec<&BenchRunRecord> =
            runs.iter().filter(|r| &r.profile == prof_name).collect();
        let count = p_runs.len().max(1) as f64;
        let pass_count = p_runs.iter().filter(|r| r.verify_passed).count() as f64;
        let avg_ms = p_runs.iter().map(|r| r.completion_ms as f64).sum::<f64>() / count;
        let avg_rej = p_runs.iter().map(|r| r.edit_rejection_rate).sum::<f64>() / count;
        let avg_kv = p_runs.iter().map(|r| r.kv_cache_hit_ratio).sum::<f64>() / count;
        let avg_inv = p_runs.iter().map(|r| r.prefix_invariance_pct).sum::<f64>() / count;
        let total_rec = p_runs.iter().map(|r| r.recoveries).sum();

        aggregates.push(BenchProfileAggregate {
            profile: prof_name.clone(),
            total_runs: p_runs.len(),
            verify_pass_rate: pass_count / count,
            avg_completion_ms: avg_ms,
            avg_edit_rejection_rate: avg_rej,
            avg_kv_cache_hit_ratio: avg_kv,
            prefix_invariance_pct: avg_inv,
            total_recoveries: total_rec,
        });
    }

    Ok(BenchReport { runs, aggregates })
}

async fn clone_pinned_checkout(
    repo_path: &std::path::Path,
    dest: &std::path::Path,
    commit_ref: &str,
) -> Result<()> {
    let parent = dest.parent().unwrap_or(dest);
    std::fs::create_dir_all(parent)?;
    let repo_str = repo_path.to_string_lossy().to_string();
    let dest_str = dest.to_string_lossy().to_string();
    git_output(parent, &["clone", "--no-checkout", &repo_str, &dest_str]).await?;
    git_output(dest, &["checkout", commit_ref]).await?;
    Ok(())
}
