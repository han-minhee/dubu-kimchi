use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use dubu_kimchi_core::config::{Config, PermissionMode, ThinkingEffort};
use dubu_kimchi_core::orchestrator::state::{Orchestrator, OrchestratorOptions, UiEvent};
use dubu_kimchi_core::orchestrator::swarm::SwarmCoordinator;
use dubu_kimchi_core::sandbox::policy::AutoPolicyApprover;
use dubu_kimchi_core::tools::git::{git_branch, git_repo_root};
use dubu_kimchi_core::tools::registry::SwarmTaskInput;
use dubu_kimchi_core::types::{Phase, PlanArtifact};
use serde_json::json;
use tokio::sync::mpsc;

use crate::render::{OutputFormat, spawn_ui_renderer};

pub async fn run_repl(mut config: Config, workdir: PathBuf) -> Result<()> {
    println!("Dubu Kimchi REPL (workdir: {})", workdir.display());
    println!("Type a task prompt or /help for commands.");

    let mut thinking_override: Option<ThinkingEffort> = None;
    let mut last_plan: Option<PlanArtifact> = None;
    let mut last_trace: Option<PathBuf> = None;

    let stdin = io::stdin();
    loop {
        print!("\ndubu-kimchi> ");
        io::stdout().flush()?;
        let mut line = String::new();
        let bytes = stdin.lock().read_line(&mut line)?;
        if bytes == 0 {
            break;
        }
        let input = line.trim();
        if input.is_empty() {
            continue;
        }

        if input == "/quit" || input == "/exit" {
            break;
        }
        if input == "/help" {
            print_help();
            continue;
        }
        if input == "/status" {
            let branch = git_branch(&workdir).await;
            println!(
                "topology={:?} permission={:?} branch={} planner={} ({}) executor={} ({}) thinking_override={:?}",
                config.topology,
                config.permission_mode,
                branch,
                config.planner.model,
                config.planner.backend.as_str(),
                config.executor.model,
                config.executor.backend.as_str(),
                thinking_override,
            );
            continue;
        }
        if let Some(arg) = input.strip_prefix("/thinking ") {
            if let Some(eff) = ThinkingEffort::parse(arg) {
                thinking_override = Some(eff);
                println!("thinking_override set to {}", eff.as_str());
            } else {
                println!("unknown thinking level `{arg}` (use off|low|medium|high|xhigh)");
            }
            continue;
        }
        if let Some(arg) = input.strip_prefix("/mode ") {
            if let Some(mode) = PermissionMode::parse(arg) {
                config.permission_mode = mode;
                println!("permission_mode set to {:?}", mode);
            } else {
                println!("unknown mode `{arg}` (use safe|workspace|headless)");
            }
            continue;
        }
        if input.starts_with("/trace") {
            let tail_n = input
                .split_whitespace()
                .nth(1)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(15);
            if let Some(ref p) = last_trace {
                print_trace_tail(p, tail_n);
            } else {
                println!("no session trace recorded yet in this REPL");
            }
            continue;
        }
        if input == "/compact" {
            println!(
                "Epoch compaction runs automatically at threshold {} tokens; starting fresh session or use /status.",
                config.context_budget.epoch_compaction_threshold
            );
            continue;
        }
        if let Some(arg) = input.strip_prefix("/swarm ") {
            let tasks: Vec<SwarmTaskInput> = arg
                .split(";;")
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .enumerate()
                .map(|(i, prompt)| SwarmTaskInput {
                    id: format!("task-{}", i + 1),
                    prompt: prompt.to_owned(),
                    output_schema: json!({
                        "type": "object",
                        "required": ["summary"],
                        "properties": {
                            "summary": {"type": "string"}
                        }
                    }),
                })
                .collect();
            if tasks.is_empty() {
                println!("usage: /swarm <task 1> ;; <task 2>");
                continue;
            }
            let repo_root = git_repo_root(&workdir).await;
            let approver = Arc::new(AutoPolicyApprover {
                mode: config.permission_mode,
                interactive_prompt: true,
            });
            let coord = SwarmCoordinator::new(config.clone(), repo_root, approver);
            match coord.run_tasks(tasks, None).await {
                Ok(rep) => println!("{}", serde_json::to_string_pretty(&rep)?),
                Err(e) => eprintln!("swarm error: {e}"),
            }
            continue;
        }

        let (prompt, plan_only, start_phase) = if let Some(p) = input.strip_prefix("/plan ") {
            (p.trim().to_owned(), true, Phase::Plan)
        } else if input == "/exec" {
            if let Some(ref plan) = last_plan {
                (
                    format!(
                        "Execute the previously approved plan:\n{}",
                        plan.to_todo_markdown()
                    ),
                    false,
                    Phase::Exec,
                )
            } else {
                println!("no prior /plan artifact available; enter a task prompt first");
                continue;
            }
        } else {
            (input.to_owned(), false, Phase::Plan)
        };

        let approver = Arc::new(AutoPolicyApprover {
            mode: config.permission_mode,
            interactive_prompt: true,
        });
        let (tx, rx) = mpsc::unbounded_channel::<UiEvent>();
        let ui_handle = spawn_ui_renderer(OutputFormat::Text, rx);

        let mut orch = Orchestrator::create(
            config.clone(),
            &workdir,
            approver,
            OrchestratorOptions {
                plan_only,
                stream: true,
                thinking_override,
                start_phase,
                ..OrchestratorOptions::default()
            },
        )
        .await?;

        if let Some(ref p) = last_plan
            && start_phase == Phase::Exec
        {
            orch.plan = Some(p.clone());
        }

        match orch.run_task(&prompt, Some(tx)).await {
            Ok(outcome) => {
                if outcome.plan.is_some() {
                    last_plan = outcome.plan;
                }
                last_trace = Some(outcome.trace_path);
            }
            Err(e) => {
                eprintln!("\n[error] {e}");
            }
        }
        let _ = ui_handle.await;
    }

    Ok(())
}

pub fn print_trace_tail(path: &PathBuf, tail_n: usize) {
    match std::fs::read_to_string(path) {
        Ok(content) => {
            let lines: Vec<&str> = content.lines().collect();
            let start = lines.len().saturating_sub(tail_n);
            for line in &lines[start..] {
                println!("{line}");
            }
        }
        Err(e) => eprintln!("failed to read trace {}: {e}", path.display()),
    }
}

fn print_help() {
    println!(
        "Commands:\n\
         /plan <prompt>          Run read-only PLAN phase only and store todo.md\n\
         /exec                   Execute the last generated /plan\n\
         /swarm <t1> ;; <t2>     Run parallel subtasks in isolated git worktrees\n\
         /thinking <level>       Override thinking effort (off|low|medium|high|xhigh)\n\
         /mode <safe|workspace>  Switch permission mode\n\
         /status                 Show active topology, models, and git branch\n\
         /trace [n]              Print last n JSONL trace entries\n\
         /quit                   Exit REPL"
    );
}
