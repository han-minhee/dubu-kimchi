use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Result;
use dubu_kimchi_core::config::{Config, PermissionMode, ThinkingEffort};
use dubu_kimchi_core::orchestrator::state::{Orchestrator, OrchestratorOptions, UiEvent};
use dubu_kimchi_core::orchestrator::swarm::SwarmCoordinator;
use dubu_kimchi_core::runtime::artifacts::{
    SessionSnapshot, export_session_markdown, fork_session, list_sessions_filtered,
};
use dubu_kimchi_core::runtime::checkpoints::RewindMode;
use dubu_kimchi_core::runtime::interaction::HeadlessInteraction;
use dubu_kimchi_core::tools::commands::{
    CommandSource, discover_commands, expand_command_template, expand_file_mentions,
};
use dubu_kimchi_core::tools::git::{git_branch, git_diff, git_repo_root};
use dubu_kimchi_core::tools::registry::SwarmTaskInput;
use dubu_kimchi_core::tools::skills::SkillCatalog;
use dubu_kimchi_core::types::{Phase, PlanArtifact, render_steps_markdown};
use serde_json::json;
use tokio::sync::mpsc;

use crate::render::{OutputFormat, spawn_ui_renderer};
use crate::{parse_compact_command, policy_approver, setup_cli_turn_ui};

enum UndoRequest {
    List,
    Rewind {
        mode: RewindMode,
        target_id: Option<usize>,
    },
}

pub async fn run_repl(mut config: Config, workdir: PathBuf) -> Result<()> {
    println!("Dubu Kimchi REPL (workdir: {})", workdir.display());
    println!("Type a task prompt or /help for commands. End a line with \\ to continue.");

    let mut thinking_override: Option<ThinkingEffort> = None;
    let mut last_plan: Option<PlanArtifact> = None;
    let mut last_trace: Option<PathBuf> = None;
    let mut current_session_id: Option<String> = None;

    let stdin = io::stdin();
    loop {
        let Some(raw_input) = (match read_repl_input(&stdin) {
            Ok(val) => val,
            Err(e) => {
                eprintln!("input error: {e}");
                break;
            }
        }) else {
            break;
        };
        let input = raw_input.trim();
        if input.is_empty() {
            continue;
        }

        if input == "/quit" || input == "/exit" {
            break;
        }
        if let Some((q, review)) = dubu_kimchi_core::research::slash_command(input) {
            if let Err(e) = crate::run_research(&config, &workdir, q, review, false).await {
                eprintln!("{e:#}");
            }
            continue;
        }
        if input == "/help" {
            print_help();
            continue;
        }
        if input == "/commands" {
            let skills = SkillCatalog::discover(&workdir);
            let cmds = discover_commands(&workdir, &skills);
            for cmd in cmds {
                let src = match cmd.source {
                    CommandSource::Builtin => "builtin",
                    CommandSource::Repo => "repo",
                    CommandSource::Global => "global",
                    CommandSource::Skill => "skill",
                };
                println!("  {:<30} [{:<7}] {}", cmd.usage, src, cmd.description);
            }
            continue;
        }
        if input == "/new" {
            current_session_id = None;
            last_plan = None;
            last_trace = None;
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
        if input == "/sessions" || input.starts_with("/sessions ") {
            let query = input
                .strip_prefix("/sessions")
                .map(str::trim)
                .filter(|s| !s.is_empty());
            match list_sessions_filtered(&workdir, query) {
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
        if input == "/resume" {
            println!("usage: /resume <session_id>");
            continue;
        }
        if let Some(id) = input.strip_prefix("/resume ") {
            let sid = id.trim();
            match SessionSnapshot::load(&workdir, sid) {
                Ok(snap) => {
                    if let Some(state) = snap.research {
                        crate::print_saved_research(&snap.session_id, &state, false);
                        continue;
                    }
                    last_trace = Some(session_trace_path(&workdir, &snap.session_id));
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
            print_session_subdir(&workdir, current_session_id.as_deref(), "artifacts");
            continue;
        }
        if input == "/tasks" {
            print_session_subdir(&workdir, current_session_id.as_deref(), "tasks");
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
        if input == "/diff" || input.starts_with("/diff ") {
            let arg = input.strip_prefix("/diff").unwrap_or("").trim();
            let staged = match arg {
                "" => false,
                "--staged" => true,
                other => {
                    println!("usage: /diff [--staged] (got `{other}`)");
                    continue;
                }
            };
            match git_diff(&workdir, staged).await {
                Ok(diff) if diff.trim().is_empty() => println!("(no changes)"),
                Ok(diff) => {
                    print!("{diff}");
                    if !diff.ends_with('\n') {
                        println!();
                    }
                }
                Err(e) => eprintln!("diff error: {e:#}"),
            }
            continue;
        }
        if input == "/undo" || input.starts_with("/undo ") {
            let Some(ref sid) = current_session_id else {
                println!("No active session.");
                continue;
            };
            let arg = input.strip_prefix("/undo").unwrap_or("").trim();
            let req = match parse_undo_args(arg) {
                Ok(r) => r,
                Err(msg) => {
                    println!("{msg}");
                    continue;
                }
            };
            let approver = policy_approver(config.permission_mode, false);
            let mut orch = match Orchestrator::resume(
                config.clone(),
                &workdir,
                sid,
                approver,
                Arc::new(HeadlessInteraction),
                OrchestratorOptions::default(),
            )
            .await
            {
                Ok(o) => o,
                Err(e) => {
                    eprintln!("failed to resume session `{sid}`: {e:#}");
                    continue;
                }
            };
            let checkpoints = orch.list_checkpoints();
            if checkpoints.is_empty() {
                println!("No checkpoints recorded for session `{sid}`.");
                continue;
            }
            match req {
                UndoRequest::List => {
                    for cp in &checkpoints {
                        println!(
                            "  #{} turn={} files={} label={}",
                            cp.id,
                            cp.turn_index,
                            cp.files.len(),
                            cp.label
                        );
                    }
                }
                UndoRequest::Rewind { mode, target_id } => {
                    let Some(id) = target_id.or_else(|| checkpoints.last().map(|cp| cp.id)) else {
                        println!("No checkpoints recorded for session `{sid}`.");
                        continue;
                    };
                    match orch.rewind(mode, id) {
                        Ok(files) => {
                            let mode_name = match mode {
                                RewindMode::FilesOnly => "files",
                                RewindMode::ChatOnly => "chat",
                                RewindMode::Both => "both",
                            };
                            println!(
                                "Rewound session {sid} to checkpoint #{id} (mode={mode_name}, restored {} file(s))",
                                files.len()
                            );
                            for f in files {
                                println!("  - {f}");
                            }
                        }
                        Err(e) => eprintln!("undo error: {e:#}"),
                    }
                }
            }
            continue;
        }
        if input == "/redo" {
            let Some(ref sid) = current_session_id else {
                println!("No active session.");
                continue;
            };
            let approver = policy_approver(config.permission_mode, false);
            let mut orch = match Orchestrator::resume(
                config.clone(),
                &workdir,
                sid,
                approver,
                Arc::new(HeadlessInteraction),
                OrchestratorOptions::default(),
            )
            .await
            {
                Ok(o) => o,
                Err(e) => {
                    eprintln!("failed to resume session `{sid}`: {e:#}");
                    continue;
                }
            };
            match orch.redo() {
                Ok(files) => {
                    println!("Redid session {sid} (restored {} file(s))", files.len());
                    for f in files {
                        println!("  - {f}");
                    }
                }
                Err(e) => eprintln!("redo error: {e:#}"),
            }
            continue;
        }
        if input == "/fork" || input.starts_with("/fork ") {
            let Some(ref sid) = current_session_id else {
                println!("No active session.");
                continue;
            };
            let arg = input.strip_prefix("/fork").unwrap_or("").trim();
            let turn = if arg.is_empty() {
                None
            } else {
                match arg.parse::<usize>() {
                    Ok(n) => Some(n),
                    Err(_) => {
                        println!("usage: /fork [turn]");
                        continue;
                    }
                }
            };
            match fork_session(&workdir, sid, turn) {
                Ok(forked) => {
                    let new_id = forked.session_id;
                    let turns = forked.turns.len();
                    let phase = forked.phase.as_str();
                    println!("Forked {sid} -> {new_id} (turns={turns}, phase={phase})");
                    last_trace = Some(session_trace_path(&workdir, &new_id));
                    last_plan = forked.plan;
                    current_session_id = Some(new_id);
                }
                Err(e) => eprintln!("fork error: {e:#}"),
            }
            continue;
        }
        if input == "/export" || input.starts_with("/export ") {
            let Some(ref sid) = current_session_id else {
                println!("No active session.");
                continue;
            };
            let target_arg = input.strip_prefix("/export").unwrap_or("").trim();
            let snap = match SessionSnapshot::load(&workdir, sid) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("export error: {e:#}");
                    continue;
                }
            };
            if target_arg.is_empty() {
                print!("{}", export_session_markdown(&snap));
                continue;
            }
            let target = {
                let p = Path::new(target_arg);
                if p.is_absolute() {
                    p.to_path_buf()
                } else {
                    workdir.join(p)
                }
            };
            let is_json = target
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("json"));
            let content = if is_json {
                match serde_json::to_string_pretty(&snap) {
                    Ok(s) => s,
                    Err(e) => {
                        eprintln!("export error: {e:#}");
                        continue;
                    }
                }
            } else {
                export_session_markdown(&snap)
            };
            if let Some(parent) = target.parent()
                && !parent.as_os_str().is_empty()
                && let Err(e) = std::fs::create_dir_all(parent)
            {
                eprintln!("export error: {e}");
                continue;
            }
            match std::fs::write(&target, &content) {
                Ok(()) => println!(
                    "Exported session {sid} to {} ({} bytes)",
                    target.display(),
                    content.len()
                ),
                Err(e) => eprintln!("export error: {e}"),
            }
            continue;
        }
        if input == "/thinking" {
            println!("thinking_override={thinking_override:?}");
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
        if input == "/mode" {
            println!("permission_mode={:?}", config.permission_mode);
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
        if input == "/trace" || input.starts_with("/trace ") {
            let tail_n = input
                .split_whitespace()
                .nth(1)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(15);
            let trace_path = current_session_id
                .as_deref()
                .map(|sid| session_trace_path(&workdir, sid))
                .or_else(|| last_trace.clone());
            if let Some(ref p) = trace_path {
                print_trace_tail(p, tail_n);
            } else {
                println!("no session trace recorded yet in this REPL");
            }
            continue;
        }
        if let Some((note, deterministic)) = parse_compact_command(input) {
            let Some(ref sid) = current_session_id else {
                println!("No active session yet. Start or /resume a session first.");
                continue;
            };
            let (approver, interaction, tx, ui_handle) =
                setup_cli_turn_ui(config.permission_mode, OutputFormat::Text);
            let mut orch = match Orchestrator::resume(
                config.clone(),
                &workdir,
                sid,
                approver,
                interaction,
                OrchestratorOptions::default(),
            )
            .await
            {
                Ok(o) => o,
                Err(e) => {
                    eprintln!("failed to resume session `{sid}`: {e:#}");
                    drop(tx);
                    let _ = ui_handle.await;
                    continue;
                }
            };
            match orch
                .compact_context(true, note.as_deref(), deterministic, Some(&tx))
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
        if input == "/swarm" {
            println!("usage: /swarm <task 1> ;; <task 2>");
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
            let approver = policy_approver(config.permission_mode, true);
            let coord = SwarmCoordinator::new(config.clone(), repo_root, approver);
            let (tx, rx) = mpsc::unbounded_channel::<UiEvent>();
            let ui_handle = spawn_ui_renderer(OutputFormat::Text, rx);
            let res = coord.run_tasks(tasks, Some(tx)).await;
            let _ = ui_handle.await;
            match res {
                Ok(rep) => match serde_json::to_string_pretty(&rep) {
                    Ok(s) => println!("{s}"),
                    Err(e) => eprintln!("swarm format error: {e}"),
                },
                Err(e) => eprintln!("swarm error: {e:#}"),
            }
            continue;
        }

        let (raw_prompt, plan_only, start_phase, explicit_phase, turn_thinking) =
            if let Some(p) = input.strip_prefix("/plan ") {
                (p.trim().to_owned(), true, Phase::Plan, true, thinking_override)
            } else if input == "/plan" {
                println!("usage: /plan <prompt>");
                continue;
            } else if input == "/exec" || input.starts_with("/exec ") {
                let extra = input.strip_prefix("/exec").unwrap_or("").trim();
                if extra.is_empty() {
                    let active_plan = last_plan.clone().or_else(|| {
                        current_session_id
                            .as_deref()
                            .and_then(|sid| SessionSnapshot::load(&workdir, sid).ok())
                            .and_then(|s| s.plan)
                    });
                    if let Some(plan) = active_plan {
                        last_plan = Some(plan.clone());
                        (
                            format!(
                                "Execute the previously approved plan:\n{}",
                                plan.to_todo_markdown()
                            ),
                            false,
                            Phase::Exec,
                            true,
                            thinking_override,
                        )
                    } else {
                        println!("no prior /plan artifact available; enter a task prompt first");
                        continue;
                    }
                } else {
                    (extra.to_owned(), false, Phase::Exec, true, thinking_override)
                }
            } else if let Some(rest) = input.strip_prefix('/') {
                let (cmd_name, cmd_args) = rest
                    .split_once(char::is_whitespace)
                    .map_or((rest, ""), |(name, args)| (name, args.trim()));
                let skills = SkillCatalog::discover(&workdir);
                let cmds = discover_commands(&workdir, &skills);
                let Some(spec) = cmds
                    .iter()
                    .find(|c| c.name == cmd_name && c.source != CommandSource::Builtin)
                else {
                    println!("unknown command `/{cmd_name}`; type /help or /commands");
                    continue;
                };
                let expanded_cmd = expand_command_template(spec, cmd_args);
                let (mut phase, mut explicit) = (Phase::Plan, false);
                if let Some(ref p) = spec.phase {
                    match p.trim().to_ascii_lowercase().as_str() {
                        "plan" => {
                            phase = Phase::Plan;
                            explicit = true;
                        }
                        "exec" => {
                            phase = Phase::Exec;
                            explicit = true;
                        }
                        other => {
                            eprintln!(
                                "warning: ignoring unknown phase `{other}` in command `/{cmd_name}`"
                            );
                        }
                    }
                }
                let cmd_thinking = match spec.thinking_effort.as_deref() {
                    Some(raw) => match ThinkingEffort::parse(raw) {
                        Some(eff) => Some(eff),
                        None => {
                            eprintln!(
                                "warning: ignoring invalid thinking_effort `{raw}` in command `/{cmd_name}`"
                            );
                            thinking_override
                        }
                    },
                    None => thinking_override,
                };
                (expanded_cmd, false, phase, explicit, cmd_thinking)
            } else {
                (
                    input.to_owned(),
                    false,
                    Phase::Plan,
                    false,
                    thinking_override,
                )
            };

        let (prompt, attached_files) = expand_file_mentions(&workdir, &raw_prompt);
        if !attached_files.is_empty() {
            eprintln!("[attached] {}", attached_files.join(", "));
        }

        let (approver, interaction, tx, ui_handle) =
            setup_cli_turn_ui(config.permission_mode, OutputFormat::Text);

        let opts = OrchestratorOptions {
            plan_only,
            stream: true,
            thinking_override: turn_thinking,
            start_phase,
            ..OrchestratorOptions::default()
        };

        let mut orch = if let Some(ref sid) = current_session_id {
            match Orchestrator::resume(
                config.clone(),
                &workdir,
                sid,
                approver,
                interaction,
                opts,
            )
            .await
            {
                Ok(mut resumed) => {
                    if explicit_phase {
                        resumed.phase = start_phase;
                    }
                    resumed
                }
                Err(e) => {
                    eprintln!("failed to resume session `{sid}`: {e:#}");
                    drop(tx);
                    let _ = ui_handle.await;
                    continue;
                }
            }
        } else {
            match Orchestrator::create_with_runtime(
                config.clone(),
                &workdir,
                approver,
                interaction,
                opts,
                None,
            )
            .await
            {
                Ok(created) => created,
                Err(e) => {
                    eprintln!("failed to start session: {e:#}");
                    drop(tx);
                    let _ = ui_handle.await;
                    continue;
                }
            }
        };

        if let Some(ref p) = last_plan
            && start_phase == Phase::Exec
            && orch.plan.is_none()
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
                eprintln!("\n[error] {e:#}");
            }
        }
        let _ = ui_handle.await;
    }

    Ok(())
}

fn read_repl_input(stdin: &io::Stdin) -> io::Result<Option<String>> {
    print!("\ndubu-kimchi> ");
    io::stdout().flush()?;

    let mut buf = String::new();
    let mut handle = stdin.lock();
    loop {
        let mut chunk = String::new();
        let bytes = handle.read_line(&mut chunk)?;
        if bytes == 0 {
            return Ok((!buf.is_empty()).then_some(buf));
        }
        let trimmed_nl = chunk.trim_end_matches(['\r', '\n']);
        let trailing_bs = trimmed_nl
            .bytes()
            .rev()
            .take_while(|&b| b == b'\\')
            .count();
        if trailing_bs % 2 == 1 {
            buf.push_str(&trimmed_nl[..trimmed_nl.len() - 1]);
            buf.push('\n');
            print!("... ");
            io::stdout().flush()?;
        } else {
            buf.push_str(trimmed_nl);
            return Ok(Some(buf));
        }
    }
}

fn parse_undo_args(arg: &str) -> std::result::Result<UndoRequest, &'static str> {
    let tokens: Vec<&str> = arg.split_whitespace().collect();
    match tokens.as_slice() {
        [] => Ok(UndoRequest::Rewind {
            mode: RewindMode::Both,
            target_id: None,
        }),
        ["list"] => Ok(UndoRequest::List),
        [one] => {
            if let Some(mode) = parse_rewind_mode(one) {
                Ok(UndoRequest::Rewind {
                    mode,
                    target_id: None,
                })
            } else if let Ok(id) = one.parse::<usize>() {
                Ok(UndoRequest::Rewind {
                    mode: RewindMode::Both,
                    target_id: Some(id),
                })
            } else {
                Err("usage: /undo [list | files|chat|both] [checkpoint_id]")
            }
        }
        [mode_str, id_str] => {
            let mode = parse_rewind_mode(mode_str)
                .ok_or("usage: /undo [list | files|chat|both] [checkpoint_id]")?;
            let id = id_str
                .parse::<usize>()
                .map_err(|_| "usage: /undo [list | files|chat|both] [checkpoint_id]")?;
            Ok(UndoRequest::Rewind {
                mode,
                target_id: Some(id),
            })
        }
        _ => Err("usage: /undo [list | files|chat|both] [checkpoint_id]"),
    }
}

fn parse_rewind_mode(raw: &str) -> Option<RewindMode> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "files" | "files_only" => Some(RewindMode::FilesOnly),
        "chat" | "chat_only" => Some(RewindMode::ChatOnly),
        "both" => Some(RewindMode::Both),
        _ => None,
    }
}

fn session_trace_path(workdir: &Path, session_id: &str) -> PathBuf {
    workdir
        .join(".dubu-kimchi")
        .join("sessions")
        .join(session_id)
        .join("trace.jsonl")
}

fn print_session_subdir(workdir: &Path, session_id: Option<&str>, subdir: &str) {
    let Some(sid) = session_id else {
        println!("No active session.");
        return;
    };
    let dir = workdir
        .join(".dubu-kimchi")
        .join("sessions")
        .join(sid)
        .join(subdir);
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for e in entries.filter_map(Result::ok) {
            println!("{}", e.path().display());
        }
    }
}

pub fn print_trace_tail(path: &Path, tail_n: usize) {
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

pub fn print_trace_tail_json(path: &Path, tail_n: usize) -> Result<()> {
    let content = std::fs::read_to_string(path)
        .map_err(|e| anyhow::anyhow!("failed to read trace {}: {e}", path.display()))?;
    let lines: Vec<&str> = content.lines().collect();
    let start = lines.len().saturating_sub(tail_n);
    let entries: Vec<serde_json::Value> = lines[start..]
        .iter()
        .map(|line| {
            serde_json::from_str::<serde_json::Value>(line)
                .unwrap_or_else(|_| json!({ "raw": line }))
        })
        .collect();
    println!("{}", serde_json::to_string_pretty(&entries)?);
    Ok(())
}

fn print_help() {
    println!(
        "Commands:\n\
         /research [--review-plan] <question>   Research the web\n\
         /plan <prompt>                         Run read-only PLAN phase only and store todo.md\n\
         /exec [prompt]                         Execute the last /plan (or prompt) in the active session\n\
         /new                                   Start a fresh session (default continues current session)\n\
         /sessions [query]                      List saved sessions (optionally filtered)\n\
         /resume <session_id>                   Switch active session to a saved session\n\
         /undo [list|files|chat|both] [id]      Rewind active session to a pre-edit checkpoint\n\
         /redo                                  Re-apply the most recently undone checkpoint\n\
         /fork [turn]                           Fork active session into a new branch\n\
         /diff [--staged]                       Show current git diff\n\
         /export [path]                         Export active session (Markdown, or JSON for *.json)\n\
         /steps                                 Show current task checklist\n\
         /artifacts                             List artifacts written in current session\n\
         /tasks                                 List background task logs in current session\n\
         /subagents                             Show recent subagent board messages\n\
         /swarm <t1> ;; <t2>                    Run parallel subtasks in isolated git worktrees\n\
         /thinking <level>                      Override thinking effort (off|low|medium|high|xhigh)\n\
         /mode <safe|workspace|headless>        Switch permission mode\n\
         /status                                Show active session, topology, models, and git branch\n\
         /compact [note|--fast]                 Compact active session context (checkpoint + archive)\n\
         /trace [n]                             Print last n JSONL trace entries\n\
         /commands                              List built-in, custom, and skill slash commands\n\
         /<command> [args]                      Expand .dubu-kimchi/commands/**/*.md or /skill:<name>\n\
         /quit                                  Exit REPL\n\
         Tips: reference files with @path or @path#L10-L40; end a line with \\ for multiline input."
    );
}
