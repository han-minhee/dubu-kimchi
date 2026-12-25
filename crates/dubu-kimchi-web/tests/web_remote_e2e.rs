use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::State;
use axum::http::{Method, Request, StatusCode, header};
use axum::response::IntoResponse;
use axum::response::sse::{Event, Sse};
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::Bytes;
use dubu_kimchi_core::config::Config;
use dubu_kimchi_core::runtime::interaction::{InteractionKind, InteractionResponse};
use dubu_kimchi_core::sandbox::policy::ApprovalScope;
use dubu_kimchi_core::types::QuestionAnswer;
use dubu_kimchi_web::api::build_router;
use dubu_kimchi_web::client::RemoteClient;
use dubu_kimchi_web::hub::DaemonState;
use dubu_kimchi_web::protocol::{
    CompactSessionReq, ForkSessionReq, RemoteEvent, RewindMode, StartSessionReq, UndoSessionReq,
};
use futures_util::stream;
use http_body_util::{BodyExt, Full};
use hyper_util::client::legacy::{Client, connect::HttpConnector};
use hyper_util::rt::TokioExecutor;
use serde_json::{Value, json};
use tempfile::tempdir;

async fn test_git_output(worktree: &std::path::Path, args: &[&str]) -> String {
    let out = tokio::process::Command::new("git")
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env(
            "GIT_CONFIG_GLOBAL",
            if cfg!(windows) { "NUL" } else { "/dev/null" },
        )
        .args(args)
        .current_dir(worktree)
        .output()
        .await
        .unwrap_or_else(|e| panic!("failed to run git {args:?}: {e}"));
    assert!(
        out.status.success(),
        "git {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr).trim()
    );
    String::from_utf8_lossy(&out.stdout).to_string()
}

async fn init_git_repo(dir: &std::path::Path) {
    test_git_output(dir, &["init", "-b", "main"]).await;
    test_git_output(dir, &["config", "user.email", "test@dubu-kimchi.local"]).await;
    test_git_output(dir, &["config", "user.name", "Dubu Kimchi Test"]).await;
    std::fs::write(dir.join("README.md"), "# Test\n").unwrap();
    test_git_output(dir, &["add", "README.md"]).await;
    test_git_output(dir, &["commit", "-m", "chore: init"]).await;
}

async fn start_mock_llm(replies: Vec<String>) -> String {
    start_mock_llm_with_delay(replies, Duration::ZERO).await
}

async fn start_mock_llm_with_delay(replies: Vec<String>, delay: Duration) -> String {
    let queue = Arc::new(Mutex::new(VecDeque::from(replies)));
    let app =
        Router::new()
            .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
            .route("/healthz", get(|| async { Json(json!({"status": "ok"})) }))
            .route(
                "/v1/models",
                get(|| async {
                    Json(json!({
                        "object": "list",
                        "data": [{"id": "mock-model", "max_model_len": 32768}]
                    }))
                }),
            )
            .route(
                "/v1/chat/completions",
                post(
                    move |State(q): State<Arc<Mutex<VecDeque<String>>>>,
                          Json(body): Json<Value>| async move {
                        if !delay.is_zero() {
                            tokio::time::sleep(delay).await;
                        }
                        let text = q
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .pop_front()
                            .unwrap_or_else(|| "done".to_owned());
                        let is_stream =
                            body.get("stream").and_then(Value::as_bool).unwrap_or(false);
                        if is_stream {
                            let events = vec![
                                Ok::<Event, std::convert::Infallible>(
                                    Event::default().data(
                                        json!({
                                            "choices": [{
                                                "index": 0,
                                                "delta": {"content": text},
                                                "finish_reason": "stop",
                                            }],
                                            "usage": {
                                                "prompt_tokens": 500,
                                                "completion_tokens": 20,
                                                "prompt_tokens_details": {"cached_tokens": 350}
                                            }
                                        })
                                        .to_string(),
                                    ),
                                ),
                                Ok(Event::default().data("[DONE]")),
                            ];
                            Sse::new(stream::iter(events)).into_response()
                        } else {
                            Json(json!({
                                "id": "mock",
                                "object": "chat.completion",
                                "choices": [{
                                    "index": 0,
                                    "message": { "role": "assistant", "content": text },
                                    "finish_reason": "stop"
                                }],
                                "usage": {
                                    "prompt_tokens": 500,
                                    "completion_tokens": 20,
                                    "prompt_tokens_details": {"cached_tokens": 350}
                                }
                            }))
                            .into_response()
                        }
                    },
                ),
            )
            .with_state(queue);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    format!("http://{addr}")
}

#[tokio::test]
async fn web_ui_auth_cookies_and_remote_interactive_session() {
    let dir = tempdir().expect("tempdir");
    init_git_repo(dir.path()).await;

    let llm_url = start_mock_llm(vec![
        concat!(
            "<tool_call>\n{\"name\":\"update_focus\",\"arguments\":{\"focus\":\"Clarifying setup\"}}\n</tool_call>\n",
            "<tool_call>\n{\"name\":\"update_steps\",\"arguments\":{\"steps\":[{\"title\":\"Confirm choice\",\"status\":\"in_progress\"}]}}\n</tool_call>\n",
            "<tool_call>\n{\"name\":\"ask_question\",\"arguments\":{\"questions\":[{\"question\":\"Target env?\",\"options\":[\"local\",\"remote\"]}]}}\n</tool_call>"
        ).to_owned(),
        "<tool_call>\n{\"name\":\"artifact_write\",\"arguments\":{\"name\":\"summary.md\",\"content\":\"# Remote Summary\\nApproved.\",\"summary\":\"Summary doc\"}}\n</tool_call>\n<tool_call>\n{\"name\":\"exit_plan_mode\",\"arguments\":{\"plan\":\"Run check\"}}\n</tool_call>".to_owned(),
        // Tier-3 command requires interactive remote approval (`echo .. && curl ..` classified Tier 3)!
        "<tool_call>\n{\"name\":\"shell_exec\",\"arguments\":{\"command\":\"echo checked && curl --version\"}}\n</tool_call>".to_owned(),
        "<tool_call>\n{\"name\":\"task_complete\",\"arguments\":{\"summary\":\"Remote workflow completed.\"}}\n</tool_call>".to_owned(),
    ]).await;

    let mut cfg = Config::default();
    cfg.planner.base_url = llm_url.clone();
    cfg.executor.base_url = llm_url;
    cfg.planner.model = "mock-model".to_owned();
    cfg.executor.model = "mock-model".to_owned();

    let state = DaemonState::new(
        cfg,
        dir.path().to_path_buf(),
        Some("secret-token".to_owned()),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let web_addr = listener.local_addr().unwrap();
    let app = build_router(Arc::clone(&state));
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let web_url = format!("http://{web_addr}");

    // 1. Verify GET / returns embedded Web UI adhering to Modern Web Guidance
    let raw_http = Client::builder(TokioExecutor::new()).build(HttpConnector::new());
    let idx_resp = raw_http
        .request(
            Request::builder()
                .method(Method::GET)
                .uri(format!("{web_url}/"))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(idx_resp.status(), StatusCode::OK);
    let html_bytes = idx_resp.into_body().collect().await.unwrap().to_bytes();
    let html = String::from_utf8_lossy(&html_bytes);
    assert!(html.contains("<meta name=\"color-scheme\" content=\"light dark\">"));
    assert!(html.contains("<dialog"));
    assert!(html.contains("btn-compact"));
    assert!(html.contains("/compact"));
    assert!(!html.contains("innerHTML"));

    // 2. Verify unauthenticated /api/status fails 401, and POST /api/auth/login sets HttpOnly cookie
    let unauth_client = RemoteClient::new(&web_url, None);
    assert!(unauth_client.status().await.is_err());

    let login_resp = raw_http
        .request(
            Request::builder()
                .method(Method::POST)
                .uri(format!("{web_url}/api/auth/login"))
                .header(header::CONTENT_TYPE, "application/json")
                .body(Full::new(Bytes::from_static(
                    br#"{"token":"secret-token"}"#,
                )))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(login_resp.status(), StatusCode::OK);
    let set_cookie = login_resp
        .headers()
        .get(header::SET_COOKIE)
        .unwrap()
        .to_str()
        .unwrap();
    assert!(set_cookie.contains("dk_token=secret-token"));
    assert!(set_cookie.contains("HttpOnly"));
    assert!(set_cookie.contains("SameSite=Strict"));

    // 3. Authenticated RemoteClient drives full interactive remote session via SSE + /api/interactions
    let client = RemoteClient::new(&web_url, Some("secret-token".to_owned()));
    let status = client.status().await.expect("status");
    assert!(status.auth_required);
    assert_eq!(status.git_branch, "main");
    assert!(status.planner_thinking_effort.is_some());
    assert!(status.executor_thinking_effort.is_some());

    let mut events = client.subscribe_events().await.expect("subscribe sse");
    let sid = client
        .start_session(&StartSessionReq {
            mode: Default::default(),
            review_plan: false,
            prompt: "Run remote parity workflow".to_owned(),
            session_id: None,
            plan_only: false,
            start_phase: None,
            images: Vec::new(),
        })
        .await
        .expect("start session");

    let mut saw_focus = false;
    let mut saw_steps = false;
    let mut saw_aux = false;
    let mut saw_done = false;
    let mut resolved_question = false;
    let mut resolved_approval = false;

    let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
    while tokio::time::Instant::now() < deadline {
        let Ok(Some(ev)) = tokio::time::timeout(Duration::from_secs(5), events.recv()).await else {
            break;
        };
        match ev {
            RemoteEvent::InteractionRequired(info) => match &info.request {
                InteractionKind::Questions { questions } => {
                    resolved_question = true;
                    client
                        .resolve_interaction(
                            &info.prompt_id,
                            &InteractionResponse::Questions {
                                answers: vec![QuestionAnswer {
                                    question: questions[0].question.clone(),
                                    selected: vec!["remote".to_owned()],
                                }],
                            },
                        )
                        .await
                        .expect("resolve question");
                }
                InteractionKind::Approval(_) => {
                    resolved_approval = true;
                    // Deny curl so it never invokes network, verifying approval decision flow cleanly!
                    client
                        .resolve_interaction(
                            &info.prompt_id,
                            &InteractionResponse::Approval {
                                allow: false,
                                scope: ApprovalScope::Once,
                            },
                        )
                        .await
                        .expect("resolve approval");
                }
                InteractionKind::ArtifactReview { .. } => {}
            },
            RemoteEvent::AuxUpdated { .. } => saw_aux = true,
            RemoteEvent::Ui { payload, .. } => match payload["kind"].as_str().unwrap_or_default() {
                "focus_updated" => saw_focus = true,
                "steps_updated" => saw_steps = true,
                "done" => {
                    saw_done = true;
                    break;
                }
                _ => {}
            },
            _ => {}
        }
    }

    assert!(saw_focus);
    assert!(saw_steps);
    assert!(saw_aux);
    assert!(resolved_question);
    assert!(resolved_approval);
    assert!(saw_done);

    let arts = client.list_artifacts(&sid).await.expect("list artifacts");
    assert!(arts.iter().any(|a| a.name == "summary.md"));
    let summary_md = client
        .read_artifact(&sid, "summary.md")
        .await
        .expect("read artifact");
    assert!(summary_md.contains("Approved."));

    let compact_resp = client
        .compact_session(
            &sid,
            &CompactSessionReq {
                instructions: Some("keep summary".to_owned()),
                deterministic: true,
            },
        )
        .await
        .expect("compact session");
    assert_eq!(compact_resp.session_id, sid);
    let rep = compact_resp.report.expect("compaction report");
    assert!(rep.manual);
    assert_eq!(rep.strategy, "deterministic_fold");
    assert_eq!(rep.focus_note.as_deref(), Some("keep summary"));

    let detail = client.get_session(&sid).await.expect("session detail");
    assert!(detail.stats.is_some());
    assert!(detail.target_context_tokens > 0);
    assert!(
        detail
            .snapshot
            .turns
            .iter()
            .any(|t| t.is_compaction_checkpoint && t.message.content.contains("keep summary"))
    );
}

#[tokio::test]
async fn coding_cancel_diff_undo_redo_fork_export_search_commands_and_files() {
    let dir = tempdir().expect("tempdir");
    init_git_repo(dir.path()).await;

    std::fs::create_dir_all(dir.path().join("src")).unwrap();
    std::fs::write(dir.path().join("src/lib.rs"), "pub fn alpha() {}\n").unwrap();
    std::fs::create_dir_all(dir.path().join(".dubu-kimchi/commands")).unwrap();
    std::fs::write(
        dir.path().join(".dubu-kimchi/commands/greet.md"),
        "---\ndescription: Greet helper\n---\nSummarize $ARGUMENTS\n",
    )
    .unwrap();

    // 1. Edit README.md via fs_edit search_replace, producing FileDiff + Checkpoint.
    let edit_llm = start_mock_llm(vec![
        "<tool_call>\n{\"name\":\"exit_plan_mode\",\"arguments\":{\"plan\":\"Update README\"}}\n</tool_call>".to_owned(),
        "<tool_call>\n{\"name\":\"fs_edit\",\"arguments\":{\"path\":\"README.md\",\"strategy\":\"search_replace\",\"old_text\":\"# Test\",\"new_text\":\"# Updated\"}}\n</tool_call>".to_owned(),
        "<tool_call>\n{\"name\":\"task_complete\",\"arguments\":{\"summary\":\"README updated.\"}}\n</tool_call>".to_owned(),
    ])
    .await;

    let mut cfg = Config::default();
    cfg.planner.base_url = edit_llm.clone();
    cfg.executor.base_url = edit_llm;
    cfg.planner.model = "mock-model".to_owned();
    cfg.executor.model = "mock-model".to_owned();

    let state = DaemonState::new(cfg, dir.path().to_path_buf(), None);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let web_addr = listener.local_addr().unwrap();
    tokio::spawn(axum::serve(listener, build_router(Arc::clone(&state))).into_future());
    let client = RemoteClient::new(format!("http://{web_addr}"), None);

    // Commands & workspace files
    let cmds = client.list_commands().await.expect("commands").commands;
    assert!(cmds.iter().any(|c| c.name == "greet"));
    assert!(cmds.iter().any(|c| c.name == "undo"));

    let files = client
        .workspace_files(Some("lib"), Some(10))
        .await
        .expect("workspace files")
        .files;
    assert!(files.iter().any(|f| f == "src/lib.rs"));
    assert!(!files.iter().any(|f| f.contains(".dubu-kimchi")));

    // Run edit session via custom command + @file mention
    let mut events = client.subscribe_events().await.expect("sse");
    let sid = client
        .start_session(&StartSessionReq {
            prompt: "/greet @src/lib.rs".to_owned(),
            ..Default::default()
        })
        .await
        .expect("start edit session");

    let mut saw_file_diff = false;
    let mut saw_done = false;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
    while tokio::time::Instant::now() < deadline {
        let Ok(Some(ev)) = tokio::time::timeout(Duration::from_secs(5), events.recv()).await else {
            break;
        };
        if let RemoteEvent::Ui {
            session_id,
            payload,
        } = ev
            && session_id == sid
        {
            match payload["kind"].as_str().unwrap_or_default() {
                "file_diff" => saw_file_diff = true,
                "done" => {
                    saw_done = true;
                    break;
                }
                _ => {}
            }
        }
    }
    assert!(saw_done);
    assert!(saw_file_diff);
    assert_eq!(
        std::fs::read_to_string(dir.path().join("README.md")).unwrap(),
        "# Updated\n"
    );

    // Diff endpoints (full + filtered + traversal guard)
    let full_diff = client
        .session_diff(&sid, None, false)
        .await
        .expect("full diff");
    assert!(full_diff.diff.contains("-# Test"));
    assert!(full_diff.diff.contains("+# Updated"));

    let untracked_diff = client
        .session_diff(&sid, Some("src/lib.rs"), false)
        .await
        .expect("untracked diff");
    assert!(untracked_diff.diff.contains("+pub fn alpha()"));
    assert!(
        client
            .session_diff(&sid, Some("../outside"), false)
            .await
            .is_err()
    );

    // Search sessions (?q=)
    let matches = client
        .list_sessions_filtered(Some("greet"))
        .await
        .expect("filtered sessions")
        .sessions;
    assert_eq!(matches.len(), 1);
    assert_eq!(matches[0].session_id, sid);
    assert!(
        client
            .list_sessions_filtered(Some("no-such-match"))
            .await
            .expect("empty filtered")
            .sessions
            .is_empty()
    );

    // Fork & export (md + json)
    let forked = client
        .fork_session(&sid, &ForkSessionReq { at_turn: None })
        .await
        .expect("fork session");
    assert_eq!(forked.source_session_id, sid);
    assert!(forked.session_id.starts_with("fork-"));

    let export_md = client.export_session(&sid, "md").await.expect("export md");
    assert_eq!(export_md.format, "md");
    assert!(export_md.content.contains("# Session:"));

    let export_json = client
        .export_session(&sid, "json")
        .await
        .expect("export json");
    assert_eq!(export_json.format, "json");
    assert!(serde_json::from_str::<Value>(&export_json.content).is_ok());

    // Undo & redo restore README.md
    let undo_resp = client
        .undo_session(
            &sid,
            &UndoSessionReq {
                mode: RewindMode::FilesOnly,
                checkpoint_id: None,
            },
        )
        .await
        .expect("undo session");
    assert!(undo_resp.restored_files.iter().any(|f| f == "README.md"));
    assert_eq!(
        std::fs::read_to_string(dir.path().join("README.md")).unwrap(),
        "# Test\n"
    );

    let redo_resp = client.redo_session(&sid).await.expect("redo session");
    assert!(redo_resp.restored_files.iter().any(|f| f == "README.md"));
    assert_eq!(
        std::fs::read_to_string(dir.path().join("README.md")).unwrap(),
        "# Updated\n"
    );

    // Delete forked session
    let del_resp = client
        .delete_session(&forked.session_id)
        .await
        .expect("delete forked");
    assert!(del_resp.deleted);
    assert!(client.get_session(&forked.session_id).await.is_err());

    // 2. Cancel active coding session mid-flight
    let slow_llm =
        start_mock_llm_with_delay(vec!["never".to_owned()], Duration::from_secs(10)).await;
    {
        let mut cfg_w = state.config.write().unwrap();
        cfg_w.planner.base_url = slow_llm.clone();
        cfg_w.executor.base_url = slow_llm;
    }
    let mut cancel_events = client.subscribe_events().await.expect("sse cancel");
    let cancel_sid = client
        .start_session(&StartSessionReq {
            prompt: "Wait forever".to_owned(),
            ..Default::default()
        })
        .await
        .expect("start slow session");

    tokio::time::sleep(Duration::from_millis(150)).await;
    let cancel_resp = client
        .cancel_session(&cancel_sid)
        .await
        .expect("cancel session");
    assert!(cancel_resp.cancelled);

    let mut saw_cancel_done = false;
    let cancel_deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while tokio::time::Instant::now() < cancel_deadline {
        let Ok(Some(ev)) = tokio::time::timeout(Duration::from_secs(5), cancel_events.recv()).await
        else {
            break;
        };
        if let RemoteEvent::Ui {
            session_id,
            payload,
        } = ev
            && session_id == cancel_sid
            && payload["kind"].as_str() == Some("done")
        {
            assert_eq!(payload["outcome"]["final_phase"].as_str(), Some("FAILED"));
            saw_cancel_done = true;
            break;
        }
    }
    assert!(saw_cancel_done);
}

#[tokio::test]
async fn research_review_reconnect_and_cancel() {
    let dir = tempdir().unwrap();
    let mut cfg = Config::default();
    cfg.planner.base_url = start_mock_llm(vec![r#"["initial query"]"#.into()]).await;
    cfg.research.searxng_url = "http://127.0.0.1:1".into();
    let state = DaemonState::new(cfg, dir.path().into(), None);
    let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", socket.local_addr().unwrap());
    tokio::spawn(axum::serve(socket, build_router(state.clone())).into_future());
    let client = RemoteClient::new(&url, None);
    let mut events = client.subscribe_events().await.unwrap();
    let req = serde_json::from_value(
        json!({"mode":"research","prompt":"Explore evidence","review_plan":true}),
    )
    .unwrap();
    let id = client.start_session(&req).await.unwrap();
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            if matches!(
                events.recv().await,
                Some(RemoteEvent::InteractionRequired(_))
            ) {
                break;
            }
        }
    })
    .await
    .unwrap();
    drop(events);
    drop(client);
    let reconnected = RemoteClient::new(url, None);
    let snap = reconnected
        .get_session(&id)
        .await
        .unwrap()
        .snapshot
        .research
        .unwrap();
    assert_eq!(snap.plan, ["initial query"]);
    assert!(snap.queries.is_empty());
    assert_eq!(reconnected.list_interactions().await.unwrap().len(), 1);
    let mut events = reconnected.subscribe_events().await.unwrap();
    reconnected.send_prompt(&id, "/stop").await.unwrap();
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            if matches!(
                events.recv().await,
                Some(RemoteEvent::InteractionResolved { .. })
            ) {
                break;
            }
        }
    })
    .await
    .unwrap();
    let restored = reconnected
        .get_session(&id)
        .await
        .unwrap()
        .snapshot
        .research
        .unwrap();
    assert_eq!(restored.status, "stopped");
    assert!(restored.queries.is_empty());
    assert!(reconnected.list_interactions().await.unwrap().is_empty());
}

#[tokio::test]
async fn web_ui_serves_accessible_responsive_html() {
    let dir = tempdir().unwrap();
    let state = DaemonState::new(Config::default(), dir.path().into(), None);
    let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let web_addr = socket.local_addr().unwrap();
    tokio::spawn(axum::serve(socket, build_router(state)).into_future());

    let raw_http = Client::builder(TokioExecutor::new()).build(HttpConnector::new());
    let resp = raw_http
        .request(
            Request::builder()
                .method(Method::GET)
                .uri(format!("http://{web_addr}/"))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let html_bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let html = String::from_utf8_lossy(&html_bytes);

    assert!(html.contains("<meta name=\"color-scheme\" content=\"light dark\">"));
    assert!(html.contains("<dialog"));
    assert!(html.contains("btn-compact"));
    assert!(html.contains("/compact"));
    assert!(html.contains("btn-stop-run"));
    assert!(html.contains("session-search"));
    assert!(html.contains("autocomplete-popup"));
    assert!(!html.contains("innerHTML"));
    // Semantic landmarks, skip link, ARIA live region, tablist/tabpanel, and form labels
    assert!(html.contains("class=\"skip-link\""));
    assert!(html.contains("<header class=\"topbar\">"));
    assert!(html.contains("<main id=\"main-content\""));
    assert!(html.contains("<nav id=\"session-list\""));
    assert!(html.contains("<h1 class=\"brand-title\">"));
    assert!(html.contains("role=\"status\" aria-live=\"polite\""));
    assert!(html.contains("role=\"tablist\""));
    assert!(html.contains("role=\"tab\""));
    assert!(html.contains("role=\"tabpanel\""));
    assert!(html.contains("aria-selected=\"true\""));
    assert!(html.contains("<label for=\"prompt-input\""));
    assert!(html.contains("<label for=\"auth-token-input\""));
    // Accessibility, contrast tokens, motion, tabular numbers, and responsive reflow invariants
    assert!(html.contains(":focus-visible"));
    assert!(html.contains("@media (hover: hover)"));
    assert!(html.contains("prefers-reduced-motion: reduce"));
    assert!(html.contains("font-variant-numeric: tabular-nums"));
    assert!(html.contains("scrollbar-color:"));
    assert!(html.contains("--accent-solid"));
    assert!(html.contains("--accent-fg"));
    assert!(html.contains("--border-control"));
    assert!(html.contains("@media (max-width: 720px)"));
    assert!(html.contains("minmax(0, 1fr)"));
    assert!(html.contains("[hidden] { display: none !important; }"));
    assert!(!html.contains("grid-template-rows: 48px"));
}
