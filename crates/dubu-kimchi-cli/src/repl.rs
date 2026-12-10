use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use dubu_kimchi_core::config::{Config, PermissionMode, ThinkingEffort};
use dubu_kimchi_core::orchestrator::state::{Orchestrator, OrchestratorOptions, UiEvent};
use dubu_kimchi_core::orchestrator::swarm::SwarmCoordinator;
use dubu_kimchi_core::runtime::artifacts::{SessionSnapshot, list_sessions};
use dubu_kimchi_core::runtime::interaction::InteractiveCliInteraction;
use dubu_kimchi_core::sandbox::policy::AutoPolicyApprover;
use dubu_kimchi_core::tools::git::{git_branch, git_repo_root};
use dubu_kimchi_core::tools::registry::SwarmTaskInput;
use dubu_kimchi_core::types::{Phase, PlanArtifact, render_steps_markdown};
use serde_json::json;
use tokio::sync::mpsc;

use crate::render::{OutputFormat, spawn_ui_renderer};

pub async fn run_repl(mut config: Config, workdir: PathBuf) -> Result<()> {
    println!("Dubu Kimchi REPL (workdir: {})", workdir.display());
    println!("Type a task prompt or /help for commands.");

    let mut thinking_override: Option<ThinkingEffort> = None;
    let mut last_plan: Option<PlanArtifact> = None;
    let mut last_trace: Option<PathBuf> = None;
    let mut current_session_id: Option<String> = None;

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
        if let Some((q, review)) = dubu_kimchi_core::research::slash_command(input) {
            if let Err(e) =
                crate::run_research(&config, &workdir, q, review, crate::CliFormat::Text).await
            {
                eprintln!("{e:#}");
            }
            continue;
        }
        if input == "/help" {
            print_help();
            continue;
        }
        if input == "/new" {
            current_session_id = None;
            last_plan = None;
            println!("Started fresh session context.");
            continue;
        }
        if input == "/status" {
            let branch = git_branch(&workdir).await;
            println!(
                "session={:?} topology={:?} permission={:?} branch={} planner={} ({}) executor={} ({}) thinking_override={:?}",
                current_session_id,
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
        if input == "/sessions" {
            match list_sessions(&workdir) {
                Ok(list) if list.is_empty() => println!("No saved sessions."),
                Ok(list) => {
                    for s in list {
                        println!(
                            "{} [{}] steps={}/{} goal={}",
                            s.session_id,
                            s.phase.as_str(),
                            s.steps_done,
                            s.steps_total,
                            s.goal
                        );
                    }
                }
                Err(e) => eprintln!("sessions error: {e}"),
            }
            continue;
        }
        if let Some(id) = input.strip_prefix("/resume ") {
            let sid = id.trim();
            match SessionSnapshot::load(&workdir, sid) {
                Ok(snap) => {
                    if let Some(state) = snap.research {
                        crate::print_saved_research(
                            &snap.session_id,
                            &state,
                            crate::CliFormat::Text,
                        );
                        continue;
                    }
                    current_session_id = Some(snap.session_id.clone());
                    last_plan = snap.plan;
                    println!(
                        "Active session switched to {} (phase={}, steps={})",
                        snap.session_id,
                        snap.phase.as_str(),
                        snap.steps.len()
                    );
                }
                Err(e) => eprintln!("failed to load session `{sid}`: {e}"),
            }
            continue;
        }
        if input == "/steps" {
            if let Some(ref sid) = current_session_id
                && let Ok(snap) = SessionSnapshot::load(&workdir, sid)
            {
                println!("{}", render_steps_markdown(&snap.steps).trim_end());
            } else {
                println!("No active steps yet.");
            }
            continue;
        }
        if input == "/artifacts" {
            if let Some(ref sid) = current_session_id {
                let art_dir = workdir
                    .join(".dubu-kimchi")
                    .join("sessions")
                    .join(sid)
                    .join("artifacts");
                if let Ok(entries) = std::fs::read_dir(&art_dir) {
                    for e in entries.filter_map(Result::ok) {
                        println!("{}", e.path().display());
                    }
                }
            } else {
                println!("No active session.");
            }
            continue;
        }
        if input == "/tasks" {
            if let Some(ref sid) = current_session_id {
                let task_dir = workdir
                    .join(".dubu-kimchi")
                    .join("sessions")
                    .join(sid)
                    .join("tasks");
                if let Ok(entries) = std::fs::read_dir(&task_dir) {
                    for e in entries.filter_map(Result::ok) {
                        println!("{}", e.path().display());
                    }
                }
            } else {
                println!("No active session.");
            }
            continue;
        }
        if input == "/subagents" {
            if let Some(ref sid) = current_session_id {
                let board = workdir
                    .join(".dubu-kimchi")
                    .join("sessions")
                    .join(sid)
                    .join("swarm_board.jsonl");
                if let Ok(raw) = std::fs::read_to_string(&board) {
                    for l in raw
                        .lines()
                        .rev()
                        .take(10)
                        .collect::<Vec<_>>()
                        .into_iter()
                        .rev()
                    {
                        println!("{l}");
                    }
                } else {
                    println!("No subagent activity recorded for session `{sid}`.");
                }
            } else {
                println!("No active session.");
            }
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
        if input == "/compact" || input.starts_with("/compact ") {
            let Some(ref sid) = current_session_id else {
                println!("No active session yet. Start or /resume a session first.");
                continue;
            };
            let rest = input.strip_prefix("/compact").unwrap_or("").trim();
            let mut deterministic = false;
            let mut focus_parts = Vec::new();
            for tok in rest.split_whitespace() {
                if tok == "--deterministic" || tok == "--fast" {
                    deterministic = true;
                } else {
                    focus_parts.push(tok);
                }
            }
            let note_str = focus_parts.join(" ");
            let note = (!note_str.is_empty()).then_some(note_str.as_str());

            let approver = Arc::new(AutoPolicyApprover {
                mode: config.permission_mode,
                interactive_prompt: true,
            });
            let interaction = Arc::new(InteractiveCliInteraction);
            let (tx, rx) = mpsc::unbounded_channel::<UiEvent>();
            let ui_handle = spawn_ui_renderer(OutputFormat::Text, rx);
            let mut orch = Orchestrator::resume(
                config.clone(),
                &workdir,
                sid,
                approver,
                interaction,
                OrchestratorOptions::default(),
            )
            .await?;
            match orch
                .compact_context(true, note, deterministic, Some(&tx))
                .await
            {
                Ok(Some(rep)) => {
                    println!(
                        "Compacted session {} (epoch={}, strategy={}): {} -> {} est. tokens (masked={}, folded={})",
                        sid,
                        rep.epoch,
                        rep.strategy,
                        rep.estimated_tokens_before,
                        rep.estimated_tokens_after,
                        rep.masked_turns,
                        rep.folded_turns
                    );
                }
                Ok(None) => {
                    println!("Context in session {sid} has no foldable history yet.");
                }
                Err(e) => eprintln!("compaction error: {e}"),
            }
            drop(tx);
            let _ = ui_handle.await;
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
        let interaction = Arc::new(InteractiveCliInteraction);
        let (tx, rx) = mpsc::unbounded_channel::<UiEvent>();
        let ui_handle = spawn_ui_renderer(OutputFormat::Text, rx);

        let opts = OrchestratorOptions {
            plan_only,
            stream: true,
            thinking_override,
            start_phase,
            ..OrchestratorOptions::default()
        };

        let mut orch = if let Some(ref sid) = current_session_id
            && start_phase != Phase::Exec
        {
            Orchestrator::resume(config.clone(), &workdir, sid, approver, interaction, opts).await?
        } else {
            Orchestrator::create_with_runtime(
                config.clone(),
                &workdir,
                approver,
                interaction,
                opts,
                None,
            )
            .await?
        };

        if let Some(ref p) = last_plan
            && start_phase == Phase::Exec
        {
            orch.plan = Some(p.clone());
        }

        match orch.run_task(&prompt, Some(tx)).await {
            Ok(outcome) => {
                current_session_id = Some(outcome.session_id);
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
         /research [--review-plan] <question>   Research the web\n\
         /plan <prompt>          Run read-only PLAN phase only and store todo.md\n\
         /exec                   Execute the last generated /plan\n\
         /new                    Start a fresh session (default continues current session)\n\
         /sessions               List saved sessions\n\
         /resume <session_id>    Switch active session to a saved session\n\
         /steps                  Show current task checklist\n\
         /artifacts              List artifacts written in current session\n\
         /tasks                  List background task logs in current session\n\
         /subagents              Show recent subagent board messages\n\
         /swarm <t1> ;; <t2>     Run parallel subtasks in isolated git worktrees\n\
         /thinking <level>       Override thinking effort (off|low|medium|high|xhigh)\n\
         /mode <safe|workspace>  Switch permission mode\n\
         /status                 Show active session, topology, models, and git branch\n\
         /compact [note|--fast]  Compact active session context (checkpoint + archive)\n\
         /trace [n]              Print last n JSONL trace entries\n\
         /quit                   Exit REPL"
    );
}
