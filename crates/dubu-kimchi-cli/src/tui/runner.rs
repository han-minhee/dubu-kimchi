use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use crossterm::event::{DisableMouseCapture, EnableMouseCapture, Event, EventStream};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use dubu_kimchi_core::config::{Config, PermissionMode, ThinkingEffort};
use dubu_kimchi_web::client::RemoteClient;
use dubu_kimchi_web::hub::DaemonState;
use dubu_kimchi_web::protocol::{CompactSessionReq, RemoteEvent, SettingsReq, StartSessionReq};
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
    ) -> Result<String> {
        use dubu_kimchi_web::protocol::SessionMode;
        let research = dubu_kimchi_core::research::slash_command(&prompt);
        if research.is_none()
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
            session_id: None,
            start_phase: None,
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
        let _ = execute!(io::stdout(), LeaveAlternateScreen, DisableMouseCapture);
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
        if let Ok(st) = client.status().await {
            app.apply_status(st);
        }
        if let Ok(list) = client.list_sessions().await {
            app.sessions = list.sessions;
            if let Some(first) = app.sessions.first().cloned()
                && let Ok(detail) = client.get_session(&first.session_id).await
            {
                app.apply_session_detail(detail);
            }
        }
        if let Ok(pending) = client.list_interactions().await {
            for p in pending {
                app.pending_interactions.push_back(p);
            }
            app.advance_modal();
        }
        (BackendDriver::Remote(client), rx, app)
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
        app.apply_status(daemon.status().await);
        if let Ok(sessions) = daemon.list_sessions() {
            app.sessions = sessions;
            if let Some(first) = app.sessions.first().cloned()
                && let Ok(detail) = daemon.session_detail(&first.session_id)
            {
                app.apply_session_detail(detail);
            }
        }
        (BackendDriver::Local(daemon), rx, app)
    };

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen, EnableMouseCapture)?;
    let _guard = TerminalGuard;

    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;
    let mut events = EventStream::new();
    let mut tick = tokio::time::interval(Duration::from_millis(250));

    loop {
        if let Ok(size) = terminal.size() {
            app.last_width = size.width;
        }
        terminal.draw(|f| draw(f, &app))?;

        tokio::select! {
            _ = tick.tick() => {
                refresh_active_aux(&driver, &mut app).await;
            }
            maybe_ev = rx.recv() => {
                let Some(ev) = maybe_ev else {
                    app.connected = false;
                    continue;
                };
                let refresh_list = matches!(ev, RemoteEvent::SessionStarted { .. });
                app.apply_remote_event(ev);
                if refresh_list {
                    refresh_sessions(&driver, &mut app).await;
                }
            }
            maybe_key = events.next() => {
                let action = match maybe_key {
                    Some(Ok(Event::Key(key))) => app.handle_key(key),
                    Some(Ok(Event::Mouse(mouse))) => {
                        app.handle_mouse(mouse);
                        None
                    }
                    _ => continue,
                };
                if let Some(action) = action {
                    match action {
                        TuiAction::Quit => break,
                        TuiAction::NewSession => {}
                        TuiAction::SelectSession(sid) => {
                            if let Ok(detail) = load_session_detail(&driver, &sid).await {
                                app.apply_session_detail(detail);
                            }
                        }
                        TuiAction::SendPrompt { session_id, prompt, plan_only } => {
                            match driver.submit(session_id, prompt, plan_only).await {
                                Ok(sid) => {
                                    app.active_session_id = Some(sid);
                                    refresh_sessions(&driver, &mut app).await;
                                }
                                Err(e) => app.chat.push(crate::tui::app::ChatItem {
                                    kind: crate::tui::app::ChatItemKind::System,
                                    header: "Session error".into(),
                                    body: e.to_string(),
                                }),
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
                            let compact_res = match &driver {
                                BackendDriver::Local(d) => d.compact_session(&session_id, req).await,
                                BackendDriver::Remote(c) => {
                                    c.compact_session(&session_id, &req).await.map(|r| r.report)
                                }
                            };
                            match compact_res {
                                Ok(Some(_)) => {
                                    if let Ok(detail) = load_session_detail(&driver, &session_id).await {
                                        app.apply_session_detail(detail);
                                    }
                                }
                                Ok(None) => {
                                    app.chat.push(crate::tui::app::ChatItem {
                                        kind: crate::tui::app::ChatItemKind::System,
                                        header: "Compact".to_owned(),
                                        body: "Context already compact (no foldable history).".to_owned(),
                                    });
                                }
                                Err(err) => {
                                    app.chat.push(crate::tui::app::ChatItem {
                                        kind: crate::tui::app::ChatItemKind::System,
                                        header: "Compact Error".to_owned(),
                                        body: err.to_string(),
                                    });
                                }
                            }
                        }
                        TuiAction::ResolveInteraction { prompt_id, response } => {
                            match &driver {
                                BackendDriver::Local(d) => {
                                    let _ = d.resolve_interaction(&prompt_id, response);
                                }
                                BackendDriver::Remote(c) => {
                                    let _ = c.resolve_interaction(&prompt_id, &response).await;
                                }
                            }
                        }
                        TuiAction::KillTask { session_id, task_id } => {
                            match &driver {
                                BackendDriver::Local(d) => {
                                    let _ = d.kill_task(&session_id, &task_id);
                                }
                                BackendDriver::Remote(c) => {
                                    let _ = c.kill_task(&session_id, &task_id).await;
                                }
                            }
                        }
                        TuiAction::CycleThinking => {
                            let next = next_thinking(app.thinking_effort);
                            let req = SettingsReq {
                                thinking_effort: Some(next.as_str().to_owned()),
                                permission_mode: None,
                            };
                            match &driver {
                                BackendDriver::Local(d) => { let _ = d.update_settings(req); }
                                BackendDriver::Remote(c) => { let _ = c.update_settings(&req).await; }
                            }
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
                            match &driver {
                                BackendDriver::Local(d) => { let _ = d.update_settings(req); }
                                BackendDriver::Remote(c) => { let _ = c.update_settings(&req).await; }
                            }
                        }
                        TuiAction::SetThinking(eff) => {
                            let req = SettingsReq {
                                thinking_effort: Some(eff.as_str().to_owned()),
                                permission_mode: None,
                            };
                            match &driver {
                                BackendDriver::Local(d) => { let _ = d.update_settings(req); }
                                BackendDriver::Remote(c) => { let _ = c.update_settings(&req).await; }
                            }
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
                            match &driver {
                                BackendDriver::Local(d) => { let _ = d.update_settings(req); }
                                BackendDriver::Remote(c) => { let _ = c.update_settings(&req).await; }
                            }
                        }
                        TuiAction::LoadArtifact { session_id, name } => {
                            let content = match &driver {
                                BackendDriver::Local(d) => d.read_artifact(&session_id, &name).ok(),
                                BackendDriver::Remote(c) => c.read_artifact(&session_id, &name).await.ok(),
                            };
                            if let Some(txt) = content {
                                app.artifact_preview = txt;
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(())
}

async fn refresh_sessions(driver: &BackendDriver, app: &mut TuiApp) {
    let list = match driver {
        BackendDriver::Local(d) => d.list_sessions().ok(),
        BackendDriver::Remote(c) => c.list_sessions().await.ok().map(|r| r.sessions),
    };
    if let Some(sessions) = list {
        app.sessions = sessions;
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

async fn refresh_active_aux(driver: &BackendDriver, app: &mut TuiApp) {
    let Some(ref sid) = app.active_session_id else {
        return;
    };
    match driver {
        BackendDriver::Local(d) => {
            app.tasks = d.list_tasks(sid);
            app.subagents = d.list_subagents(sid);
            app.artifacts = d.list_artifacts(sid);
        }
        BackendDriver::Remote(c) => {
            if let Ok(t) = c.list_tasks(sid).await {
                app.tasks = t;
            }
            if let Ok(s) = c.list_subagents(sid).await {
                app.subagents = s;
            }
            if let Ok(a) = c.list_artifacts(sid).await {
                app.artifacts = a;
            }
        }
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
