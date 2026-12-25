use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use crossterm::event::{
    DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture, Event,
    EventStream,
};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use dubu_kimchi_core::config::{Config, PermissionMode, ThinkingEffort};
use dubu_kimchi_core::types::Phase;
use dubu_kimchi_web::client::RemoteClient;
use dubu_kimchi_web::hub::DaemonState;
use dubu_kimchi_web::protocol::{
    CommandSource, CompactSessionReq, ForkSessionReq, RemoteEvent, SessionMode, SettingsReq,
    StartSessionReq, UndoSessionReq,
};
use futures_util::StreamExt;
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use tokio::sync::{broadcast, mpsc};

use crate::tui::app::{TuiAction, TuiApp};
use crate::tui::ui::draw;

enum BackendDriver {
    Local(Arc<DaemonState>),
    Remote(RemoteClient),
}

impl BackendDriver {
    async fn submit(
        &self,
        session_id: Option<String>,
        prompt: String,
        plan_only: bool,
        start_phase: Option<Phase>,
    ) -> Result<String> {
        let research = dubu_kimchi_core::research::slash_command(&prompt);
        if research.is_none()
            && !plan_only
            && start_phase.is_none()
            && let Some(id) = session_id
        {
            return match self {
                Self::Local(d) => d.send_prompt(&id, prompt).await,
                Self::Remote(c) => c.send_prompt(&id, &prompt).await,
            };
        }
        let (question, review_plan) = research.unwrap_or((&prompt, false));
        let req = StartSessionReq {
            prompt: question.into(),
            review_plan,
            mode: if research.is_some() {
                SessionMode::Research
            } else {
                SessionMode::Coding
            },
            plan_only: research.is_none() && plan_only,
            session_id: if research.is_some() {
                None
            } else {
                session_id
            },
            start_phase: if research.is_some() {
                None
            } else {
                start_phase
            },
            images: Vec::new(),
        };
        match self {
            Self::Local(d) => d.start_or_resume_session(req).await,
            Self::Remote(c) => c.start_session(&req).await,
        }
    }
}

struct TerminalGuard;

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(
            io::stdout(),
            LeaveAlternateScreen,
            DisableMouseCapture,
            DisableBracketedPaste
        );
    }
}

pub async fn run_tui(
    config: Config,
    workdir: PathBuf,
    remote_url: Option<String>,
    remote_token: Option<String>,
) -> Result<()> {
    let (driver, mut rx, mut app) = if let Some(url) = remote_url {
        let client = RemoteClient::new(url.clone(), remote_token);
        let rx = client.subscribe_events().await?;
        let mut app = TuiApp::new(format!("REMOTE {url}"));
        let driver = BackendDriver::Remote(client);
        resync_all(&driver, &mut app, false).await;
        (driver, rx, app)
    } else {
        let daemon = DaemonState::new(config, workdir, None);
        let mut b_rx = daemon.subscribe();
        let (tx, rx) = mpsc::unbounded_channel();
        tokio::spawn(async move {
            loop {
                match b_rx.recv().await {
                    Ok(ev) => {
                        if tx.send(ev).is_err() {
                            break;
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
        });
        let mut app = TuiApp::new("LOCAL");
        let driver = BackendDriver::Local(daemon);
        resync_all(&driver, &mut app, false).await;
        (driver, rx, app)
    };

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(
        stdout,
        EnterAlternateScreen,
        EnableMouseCapture,
        EnableBracketedPaste
    )?;
    let _guard = TerminalGuard;

    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;
    let mut events = EventStream::new();
    // Aux state is push-driven via RemoteEvent::AuxUpdated; keep a gentle 5s fallback tick.
    let mut fallback_tick = tokio::time::interval(Duration::from_secs(5));
    let (reconn_tx, mut reconn_rx) =
        mpsc::unbounded_channel::<Result<mpsc::UnboundedReceiver<RemoteEvent>>>();
    let mut reconn_in_flight = false;
    let mut reconn_attempt: u32 = 0;

    loop {
        if let Ok(size) = terminal.size() {
            app.last_width = size.width;
            app.last_height = size.height;
        }
        terminal.draw(|f| draw(f, &app))?;

        tokio::select! {
            _ = fallback_tick.tick() => {
                if app.connected {
                    refresh_status(&driver, &mut app).await;
                }
            }
            maybe_reconn = reconn_rx.recv() => {
                reconn_in_flight = false;
                match maybe_reconn {
                    Some(Ok(new_rx)) => {
                        rx = new_rx;
                        app.connected = true;
                        reconn_attempt = 0;
                        resync_all(&driver, &mut app, true).await;
                    }
                    Some(Err(_)) => {
                        reconn_attempt = reconn_attempt.saturating_add(1);
                        if let BackendDriver::Remote(ref client) = driver {
                            spawn_reconnect(client.clone(), reconn_attempt, reconn_tx.clone());
                            reconn_in_flight = true;
                        }
                    }
                    None => {}
                }
            }
            maybe_ev = rx.recv(), if !reconn_in_flight || matches!(driver, BackendDriver::Local(_)) => {
                let Some(ev) = maybe_ev else {
                    app.connected = false;
                    if let BackendDriver::Remote(ref client) = driver
                        && !reconn_in_flight
                    {
                        spawn_reconnect(client.clone(), reconn_attempt, reconn_tx.clone());
                        reconn_in_flight = true;
                    }
                    continue;
                };
                let refresh_list = matches!(ev, RemoteEvent::SessionStarted { .. });
                app.apply_remote_event(ev);
                if refresh_list {
                    refresh_sessions(&driver, &mut app, None).await;
                }
            }
            maybe_key = events.next() => {
                let action = match maybe_key {
                    Some(Ok(Event::Key(key))) => app.handle_key(key),
                    Some(Ok(Event::Paste(text))) => {
                        app.handle_paste(&text);
                        None
                    }
                    Some(Ok(Event::Mouse(mouse))) => {
                        app.handle_mouse(mouse);
                        None
                    }
                    _ => continue,
                };
                if let Some(q) = app.take_file_query() {
                    refresh_workspace_files(&driver, &mut app, Some(&q)).await;
                }
                if let Some(action) = action
                    && !handle_action(&driver, &mut app, action).await
                {
                    break;
                }
            }
        }
    }

    Ok(())
}

fn spawn_reconnect(
    client: RemoteClient,
    attempt: u32,
    tx: mpsc::UnboundedSender<Result<mpsc::UnboundedReceiver<RemoteEvent>>>,
) {
    let secs = (1u64 << attempt.min(5)).min(30);
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_secs(secs)).await;
        let res = client.subscribe_events().await;
        let _ = tx.send(res);
    });
}

async fn handle_action(driver: &BackendDriver, app: &mut TuiApp, action: TuiAction) -> bool {
    match action {
        TuiAction::Quit => return false,
        TuiAction::NewSession => {}
        TuiAction::SelectSession(sid) => {
            match load_session_detail(driver, &sid).await {
                Ok(detail) => app.apply_session_detail(detail),
                Err(e) => app.push_system("Resume Error", e.to_string()),
            }
        }
        TuiAction::SendPrompt {
            session_id,
            prompt,
            plan_only,
            start_phase,
        } => match driver
            .submit(session_id, prompt, plan_only, start_phase)
            .await
        {
            Ok(sid) => {
                app.active_session_id = Some(sid);
                app.is_running = true;
                refresh_sessions(driver, app, None).await;
            }
            Err(e) => app.push_system("Session Error", e.to_string()),
        },
        TuiAction::CancelSession { session_id } => {
            let res = match driver {
                BackendDriver::Local(d) => d.cancel_session(&session_id).await,
                BackendDriver::Remote(c) => {
                    c.cancel_session(&session_id).await.map(|r| r.cancelled)
                }
            };
            match res {
                Ok(true) => {
                    app.is_running = false;
                    app.push_system("Stop", format!("Cancellation requested for {session_id}."));
                }
                Ok(false) => {
                    app.is_running = false;
                    app.push_system("Stop", format!("Session {session_id} is not running."));
                }
                Err(e) => app.push_system("Stop Error", e.to_string()),
            }
        }
        TuiAction::CompactSession {
            session_id,
            instructions,
            deterministic,
        } => {
            let req = CompactSessionReq {
                instructions,
                deterministic,
            };
            let compact_res = match driver {
                BackendDriver::Local(d) => d.compact_session(&session_id, req).await,
                BackendDriver::Remote(c) => {
                    c.compact_session(&session_id, &req).await.map(|r| r.report)
                }
            };
            match compact_res {
                Ok(Some(_)) => {
                    if let Ok(detail) = load_session_detail(driver, &session_id).await {
                        app.apply_session_detail(detail);
                    }
                }
                Ok(None) => {
                    app.push_system("Compact", "Context already compact (no foldable history).");
                }
                Err(err) => {
                    app.push_system("Compact Error", err.to_string());
                }
            }
        }
        TuiAction::UndoSession {
            session_id,
            mode,
            checkpoint_id,
        } => {
            let res = match driver {
                BackendDriver::Local(d) => {
                    d.undo_session(&session_id, mode, checkpoint_id).await
                }
                BackendDriver::Remote(c) => {
                    c.undo_session(
                        &session_id,
                        &UndoSessionReq {
                            mode,
                            checkpoint_id,
                        },
                    )
                    .await
                }
            };
            match res {
                Ok(resp) => {
                    if let Ok(detail) = load_session_detail(driver, &session_id).await {
                        app.apply_session_detail(detail);
                    }
                    app.push_system(
                        "Undo",
                        format!(
                            "Rewound to checkpoint {:?} ({} file(s) restored).",
                            resp.checkpoint_id,
                            resp.restored_files.len()
                        ),
                    );
                }
                Err(e) => app.push_system("Undo Error", e.to_string()),
            }
        }
        TuiAction::RedoSession { session_id } => {
            let res = match driver {
                BackendDriver::Local(d) => d.redo_session(&session_id).await,
                BackendDriver::Remote(c) => c.redo_session(&session_id).await,
            };
            match res {
                Ok(resp) => {
                    if let Ok(detail) = load_session_detail(driver, &session_id).await {
                        app.apply_session_detail(detail);
                    }
                    app.push_system(
                        "Redo",
                        format!("Restored {} file(s).", resp.restored_files.len()),
                    );
                }
                Err(e) => app.push_system("Redo Error", e.to_string()),
            }
        }
        TuiAction::ForkSession {
            session_id,
            at_turn,
        } => {
            let res = match driver {
                BackendDriver::Local(d) => d
                    .fork_session(&session_id, at_turn)
                    .map(|snap| snap.session_id),
                BackendDriver::Remote(c) => c
                    .fork_session(&session_id, &ForkSessionReq { at_turn })
                    .await
                    .map(|r| r.session_id),
            };
            match res {
                Ok(new_sid) => {
                    refresh_sessions(driver, app, None).await;
                    if let Ok(detail) = load_session_detail(driver, &new_sid).await {
                        app.apply_session_detail(detail);
                    }
                    app.push_system("Fork", format!("Forked {session_id} -> {new_sid}."));
                }
                Err(e) => app.push_system("Fork Error", e.to_string()),
            }
        }
        TuiAction::LoadDiff {
            session_id,
            path,
            staged,
        } => {
            let res = match driver {
                BackendDriver::Local(d) => d.session_diff(&session_id, path.as_deref(), staged).await,
                BackendDriver::Remote(c) => {
                    c.session_diff(&session_id, path.as_deref(), staged).await
                }
            };
            match res {
                Ok(resp) => app.apply_diff_response(resp.diff, resp.files, resp.staged),
                Err(e) => app.push_system("Diff Error", e.to_string()),
            }
        }
        TuiAction::ExportSession {
            session_id,
            format,
            out_path,
        } => {
            let res = match driver {
                BackendDriver::Local(d) => d.export_session(&session_id, &format),
                BackendDriver::Remote(c) => c.export_session(&session_id, &format).await,
            };
            match res {
                Ok(resp) => {
                    if let Some(path) = out_path {
                        match std::fs::write(&path, &resp.content) {
                            Ok(()) => app.push_system(
                                "Export",
                                format!(
                                    "Saved {} export ({} bytes) to {path}.",
                                    resp.format,
                                    resp.content.len()
                                ),
                            ),
                            Err(e) => app.push_system("Export Error", e.to_string()),
                        }
                    } else {
                        let preview: String = resp
                            .content
                            .lines()
                            .take(20)
                            .collect::<Vec<_>>()
                            .join("\n");
                        app.push_system(
                            format!("Export ({}, {} bytes)", resp.format, resp.content.len()),
                            preview,
                        );
                    }
                }
                Err(e) => app.push_system("Export Error", e.to_string()),
            }
        }
        TuiAction::RefreshSessions { query } => {
            refresh_sessions(driver, app, query.as_deref()).await;
        }
        TuiAction::RefreshCommands { print_to_chat } => {
            refresh_commands(driver, app).await;
            if print_to_chat {
                let body = app
                    .commands
                    .iter()
                    .map(|c| {
                        let src = match c.source {
                            CommandSource::Builtin => "builtin",
                            CommandSource::Repo => "repo",
                            CommandSource::Global => "global",
                            CommandSource::Skill => "skill",
                        };
                        format!("{:<26} [{src}] {}", c.usage, c.description)
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                app.push_system("Commands", body);
            }
        }
        TuiAction::ResolveInteraction {
            prompt_id,
            response,
        } => match driver {
            BackendDriver::Local(d) => {
                if let Err(e) = d.resolve_interaction(&prompt_id, response) {
                    app.push_system("Interaction Error", e.to_string());
                }
            }
            BackendDriver::Remote(c) => {
                if let Err(e) = c.resolve_interaction(&prompt_id, &response).await {
                    app.push_system("Interaction Error", e.to_string());
                }
            }
        },
        TuiAction::KillTask {
            session_id,
            task_id,
        } => {
            let res = match driver {
                BackendDriver::Local(d) => d.kill_task(&session_id, &task_id).await,
                BackendDriver::Remote(c) => c.kill_task(&session_id, &task_id).await,
            };
            if let Err(e) = res {
                app.push_system("Kill Task Error", e.to_string());
            }
        }
        TuiAction::CycleThinking => {
            let next = next_thinking(app.thinking_effort);
            let req = SettingsReq {
                thinking_effort: Some(next.as_str().to_owned()),
                permission_mode: None,
            };
            apply_settings_req(driver, req).await;
        }
        TuiAction::CyclePermissionMode => {
            let next = match app.permission_mode {
                PermissionMode::Safe => "workspace",
                PermissionMode::Workspace => "headless_deny_tier3",
                PermissionMode::HeadlessDenyTier3 => "safe",
            };
            let req = SettingsReq {
                thinking_effort: None,
                permission_mode: Some(next.to_owned()),
            };
            apply_settings_req(driver, req).await;
        }
        TuiAction::SetThinking(eff) => {
            let req = SettingsReq {
                thinking_effort: Some(eff.as_str().to_owned()),
                permission_mode: None,
            };
            apply_settings_req(driver, req).await;
        }
        TuiAction::SetPermissionMode(mode) => {
            let mode_s = match mode {
                PermissionMode::Safe => "safe",
                PermissionMode::Workspace => "workspace",
                PermissionMode::HeadlessDenyTier3 => "headless_deny_tier3",
            };
            let req = SettingsReq {
                thinking_effort: None,
                permission_mode: Some(mode_s.to_owned()),
            };
            apply_settings_req(driver, req).await;
        }
        TuiAction::LoadArtifact { session_id, name } => {
            let content = match driver {
                BackendDriver::Local(d) => d.read_artifact(&session_id, &name),
                BackendDriver::Remote(c) => c.read_artifact(&session_id, &name).await,
            };
            match content {
                Ok(txt) => {
                    app.artifact_preview = txt;
                    app.artifact_preview_scroll = 0;
                }
                Err(e) => app.push_system("Artifact Error", e.to_string()),
            }
        }
    }
    true
}

async fn apply_settings_req(driver: &BackendDriver, req: SettingsReq) {
    match driver {
        BackendDriver::Local(d) => {
            let _ = d.update_settings(req);
        }
        BackendDriver::Remote(c) => {
            let _ = c.update_settings(&req).await;
        }
    }
}

async fn resync_all(driver: &BackendDriver, app: &mut TuiApp, preserve_active: bool) {
    refresh_status(driver, app).await;
    refresh_commands(driver, app).await;
    refresh_workspace_files(driver, app, None).await;
    refresh_sessions(driver, app, None).await;

    let target_sid = if preserve_active {
        app.active_session_id.clone()
    } else {
        app.sessions.first().map(|s| s.session_id.clone())
    };
    if let Some(sid) = target_sid
        && let Ok(detail) = load_session_detail(driver, &sid).await
    {
        app.apply_session_detail(detail);
    }

    let pending = match driver {
        BackendDriver::Local(d) => d.list_pending_interactions(),
        BackendDriver::Remote(c) => c.list_interactions().await.unwrap_or_default(),
    };
    for p in pending {
        app.enqueue_interaction(p);
    }
}

async fn refresh_status(driver: &BackendDriver, app: &mut TuiApp) {
    let st = match driver {
        BackendDriver::Local(d) => Some(d.status().await),
        BackendDriver::Remote(c) => c.status().await.ok(),
    };
    if let Some(status) = st {
        app.apply_status(status);
    }
}

async fn refresh_commands(driver: &BackendDriver, app: &mut TuiApp) {
    let cmds = match driver {
        BackendDriver::Local(d) => d.list_commands(),
        BackendDriver::Remote(c) => c
            .list_commands()
            .await
            .map(|r| r.commands)
            .unwrap_or_default(),
    };
    app.set_commands(cmds);
}

async fn refresh_workspace_files(driver: &BackendDriver, app: &mut TuiApp, query: Option<&str>) {
    let files = match driver {
        BackendDriver::Local(d) => d.workspace_files(query, Some(200)).ok(),
        BackendDriver::Remote(c) => c
            .workspace_files(query, Some(200))
            .await
            .ok()
            .map(|r| r.files),
    };
    if let Some(list) = files {
        app.workspace_files_cache = list;
    }
}

async fn refresh_sessions(driver: &BackendDriver, app: &mut TuiApp, query: Option<&str>) {
    let list = match driver {
        BackendDriver::Local(d) => d.list_sessions_filtered(query).ok(),
        BackendDriver::Remote(c) => c
            .list_sessions_filtered(query)
            .await
            .ok()
            .map(|r| r.sessions),
    };
    if let Some(sessions) = list {
        app.sessions = sessions;
        if let Some(ref active) = app.active_session_id
            && let Some(pos) = app.sessions.iter().position(|s| &s.session_id == active)
        {
            app.selected_session_idx = pos;
        } else if app.selected_session_idx >= app.sessions.len() {
            app.selected_session_idx = app.sessions.len().saturating_sub(1);
        }
    }
}

async fn load_session_detail(
    driver: &BackendDriver,
    sid: &str,
) -> Result<dubu_kimchi_web::protocol::SessionDetail> {
    match driver {
        BackendDriver::Local(d) => d.session_detail(sid),
        BackendDriver::Remote(c) => c.get_session(sid).await,
    }
}

fn next_thinking(cur: ThinkingEffort) -> ThinkingEffort {
    match cur {
        ThinkingEffort::Off => ThinkingEffort::Low,
        ThinkingEffort::Low => ThinkingEffort::Medium,
        ThinkingEffort::Medium => ThinkingEffort::High,
        ThinkingEffort::High => ThinkingEffort::XHigh,
        ThinkingEffort::XHigh => ThinkingEffort::Off,
    }
}
