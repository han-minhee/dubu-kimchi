use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;

use anyhow::Result;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::Bytes;
use dubu_kimchi_core::runtime::interaction::InteractionResponse;
use futures_util::{SinkExt, StreamExt};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use tokio::sync::{broadcast, mpsc};

use crate::hub::DaemonState;
use crate::protocol::{
    CancelSessionResp, CommandsListResp, CompactSessionReq, CompactSessionResp, DeleteSessionResp,
    ForkSessionReq, ForkSessionResp, LoginReq, PromptReq, SessionsListResp, SettingsReq,
    StartSessionReq, SwarmReq, UndoSessionReq, WorkspaceFilesResp,
};

const INDEX_HTML: &str = include_str!("../web/index.html");

#[derive(Deserialize)]
pub struct AuthQuery {
    pub token: Option<String>,
}

#[derive(Deserialize)]
pub struct SessionsQuery {
    pub token: Option<String>,
    pub q: Option<String>,
}

#[derive(Deserialize)]
pub struct DiffQuery {
    pub token: Option<String>,
    pub path: Option<String>,
    #[serde(default)]
    pub staged: bool,
}

#[derive(Deserialize)]
pub struct ExportQuery {
    pub token: Option<String>,
    pub format: Option<String>,
}

#[derive(Deserialize)]
pub struct WorkspaceFilesQuery {
    pub token: Option<String>,
    pub q: Option<String>,
    pub limit: Option<usize>,
}

pub fn build_router(state: Arc<DaemonState>) -> Router {
    Router::new()
        .route("/", get(index_handler))
        .route("/api/health", get(health_handler))
        .route("/api/auth/login", post(login_handler))
        .route("/api/status", get(status_handler))
        .route("/api/settings", post(settings_handler))
        .route("/api/commands", get(list_commands_handler))
        .route("/api/workspace/files", get(workspace_files_handler))
        .route(
            "/api/sessions",
            get(list_sessions_handler).post(start_session_handler),
        )
        .route(
            "/api/sessions/{id}",
            get(session_detail_handler).delete(delete_session_handler),
        )
        .route("/api/sessions/{id}/prompt", post(prompt_handler))
        .route("/api/sessions/{id}/cancel", post(cancel_session_handler))
        .route("/api/sessions/{id}/undo", post(undo_session_handler))
        .route("/api/sessions/{id}/redo", post(redo_session_handler))
        .route("/api/sessions/{id}/fork", post(fork_session_handler))
        .route("/api/sessions/{id}/diff", get(session_diff_handler))
        .route("/api/sessions/{id}/export", get(export_session_handler))
        .route("/api/sessions/{id}/compact", post(compact_session_handler))
        .route("/api/sessions/{id}/artifacts", get(list_artifacts_handler))
        .route(
            "/api/sessions/{id}/artifacts/{name}",
            get(read_artifact_handler),
        )
        .route("/api/sessions/{id}/tasks", get(list_tasks_handler))
        .route(
            "/api/sessions/{id}/tasks/{task_id}/kill",
            post(kill_task_handler),
        )
        .route("/api/sessions/{id}/subagents", get(list_subagents_handler))
        .route("/api/sessions/{id}/swarm", post(swarm_handler))
        .route("/api/interactions", get(list_interactions_handler))
        .route(
            "/api/interactions/{prompt_id}",
            post(resolve_interaction_handler),
        )
        .route("/api/events", get(sse_events_handler))
        .route("/api/ws", get(ws_handler))
        .with_state(state)
}

pub async fn serve(state: Arc<DaemonState>, bind_addr: &str) -> Result<SocketAddr> {
    let listener = tokio::net::TcpListener::bind(bind_addr).await?;
    let local_addr = listener.local_addr()?;
    tracing::info!("dubu-kimchi web/remote server listening on http://{local_addr}");
    axum::serve(listener, build_router(state)).await?;
    Ok(local_addr)
}

fn check_auth(
    state: &DaemonState,
    headers: &HeaderMap,
    token_param: Option<&str>,
) -> std::result::Result<(), Response> {
    if state.auth_token.is_none() {
        return Ok(());
    }
    if let Some(auth) = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        && let Some(bearer) = auth.strip_prefix("Bearer ")
        && state.verify_token(bearer.trim())
    {
        return Ok(());
    }
    if let Some(tok) = token_param
        && state.verify_token(tok.trim())
    {
        return Ok(());
    }
    if let Some(cookie_hdr) = headers.get(header::COOKIE).and_then(|v| v.to_str().ok()) {
        for part in cookie_hdr.split(';') {
            if let Some(val) = part.trim().strip_prefix("dk_token=")
                && state.verify_token(val.trim())
            {
                return Ok(());
            }
        }
    }
    Err((
        StatusCode::UNAUTHORIZED,
        Json(json!({"error": "unauthorized: valid bearer token or cookie required"})),
    )
        .into_response())
}

fn parse_optional_json<T: DeserializeOwned + Default>(
    body: &Bytes,
) -> std::result::Result<T, Response> {
    if body.iter().all(|b| b.is_ascii_whitespace()) {
        return Ok(T::default());
    }
    serde_json::from_slice(body).map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": format!("invalid JSON body: {e}")})),
        )
            .into_response()
    })
}

fn map_session_err(err: anyhow::Error) -> Response {
    let msg = err.to_string();
    let status = if msg.contains("not found") {
        StatusCode::NOT_FOUND
    } else if msg.contains("active session") || msg.contains("is running") {
        StatusCode::CONFLICT
    } else {
        StatusCode::BAD_REQUEST
    };
    (status, Json(json!({"error": msg}))).into_response()
}

async fn index_handler() -> Html<&'static str> {
    Html(INDEX_HTML)
}

async fn health_handler() -> Json<Value> {
    Json(json!({"status": "ok"}))
}

async fn login_handler(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<LoginReq>,
) -> Response {
    if !state.verify_token(req.token.trim()) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"success": false, "error": "invalid token"})),
        )
            .into_response();
    }
    let cookie = format!(
        "dk_token={}; HttpOnly; SameSite=Strict; Path=/",
        req.token.trim()
    );
    (
        StatusCode::OK,
        [(header::SET_COOKIE, cookie)],
        Json(json!({"success": true})),
    )
        .into_response()
}

async fn status_handler(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Query(q): Query<AuthQuery>,
) -> Response {
    if let Err(e) = check_auth(&state, &headers, q.token.as_deref()) {
        return e;
    }
    Json(state.status().await).into_response()
}

async fn settings_handler(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(req): Json<SettingsReq>,
) -> Response {
    if let Err(e) = check_auth(&state, &headers, None) {
        return e;
    }
    match state.update_settings(req) {
        Ok((eff, mode)) => Json(json!({
            "thinking_effort": eff,
            "permission_mode": mode,
        }))
        .into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": e.to_string()})),
        )
            .into_response(),
    }
}

async fn list_commands_handler(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Query(q): Query<AuthQuery>,
) -> Response {
    if let Err(e) = check_auth(&state, &headers, q.token.as_deref()) {
        return e;
    }
    Json(CommandsListResp {
        commands: state.list_commands(),
    })
    .into_response()
}

async fn workspace_files_handler(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Query(q): Query<WorkspaceFilesQuery>,
) -> Response {
    if let Err(e) = check_auth(&state, &headers, q.token.as_deref()) {
        return e;
    }
    match state.workspace_files(q.q.as_deref(), q.limit) {
        Ok(files) => Json(WorkspaceFilesResp { files }).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": e.to_string()})),
        )
            .into_response(),
    }
}

async fn list_sessions_handler(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Query(q): Query<SessionsQuery>,
) -> Response {
    if let Err(e) = check_auth(&state, &headers, q.token.as_deref()) {
        return e;
    }
    match state.list_sessions_filtered(q.q.as_deref()) {
        Ok(sessions) => Json(SessionsListResp { sessions }).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": e.to_string()})),
        )
            .into_response(),
    }
}

async fn start_session_handler(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(req): Json<StartSessionReq>,
) -> Response {
    if let Err(e) = check_auth(&state, &headers, None) {
        return e;
    }
    match state.start_or_resume_session(req).await {
        Ok(session_id) => (
            StatusCode::ACCEPTED,
            Json(json!({"session_id": session_id})),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": e.to_string()})),
        )
            .into_response(),
    }
}

async fn session_detail_handler(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Response {
    if let Err(e) = check_auth(&state, &headers, None) {
        return e;
    }
    match state.session_detail(&id) {
        Ok(detail) => Json(detail).into_response(),
        Err(e) => (StatusCode::NOT_FOUND, Json(json!({"error": e.to_string()}))).into_response(),
    }
}

async fn delete_session_handler(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Response {
    if let Err(e) = check_auth(&state, &headers, None) {
        return e;
    }
    match state.delete_session(&id) {
        Ok(()) => Json(DeleteSessionResp {
            session_id: id,
            deleted: true,
        })
        .into_response(),
        Err(e) => map_session_err(e),
    }
}

async fn prompt_handler(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Json(req): Json<PromptReq>,
) -> Response {
    if let Err(e) = check_auth(&state, &headers, None) {
        return e;
    }
    match state
        .send_prompt_with_images(&id, req.prompt, req.images)
        .await
    {
        Ok(session_id) => (
            StatusCode::ACCEPTED,
            Json(json!({"session_id": session_id})),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": e.to_string()})),
        )
            .into_response(),
    }
}

async fn cancel_session_handler(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Response {
    if let Err(e) = check_auth(&state, &headers, None) {
        return e;
    }
    match state.cancel_session(&id).await {
        Ok(cancelled) => Json(CancelSessionResp {
            session_id: id,
            cancelled,
        })
        .into_response(),
        Err(e) => map_session_err(e),
    }
}

async fn undo_session_handler(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    body: Bytes,
) -> Response {
    if let Err(e) = check_auth(&state, &headers, None) {
        return e;
    }
    let req: UndoSessionReq = match parse_optional_json(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    match state.undo_session(&id, req.mode, req.checkpoint_id).await {
        Ok(resp) => Json(resp).into_response(),
        Err(e) => map_session_err(e),
    }
}

async fn redo_session_handler(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Response {
    if let Err(e) = check_auth(&state, &headers, None) {
        return e;
    }
    match state.redo_session(&id).await {
        Ok(resp) => Json(resp).into_response(),
        Err(e) => map_session_err(e),
    }
}

async fn fork_session_handler(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    body: Bytes,
) -> Response {
    if let Err(e) = check_auth(&state, &headers, None) {
        return e;
    }
    let req: ForkSessionReq = match parse_optional_json(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    match state.fork_session(&id, req.at_turn) {
        Ok(forked) => (
            StatusCode::CREATED,
            Json(ForkSessionResp {
                source_session_id: id,
                session_id: forked.session_id,
                forked_from_turn: forked.forked_from_turn,
            }),
        )
            .into_response(),
        Err(e) => map_session_err(e),
    }
}

async fn session_diff_handler(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Query(q): Query<DiffQuery>,
) -> Response {
    if let Err(e) = check_auth(&state, &headers, q.token.as_deref()) {
        return e;
    }
    match state.session_diff(&id, q.path.as_deref(), q.staged).await {
        Ok(resp) => Json(resp).into_response(),
        Err(e) => map_session_err(e),
    }
}

async fn export_session_handler(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Query(q): Query<ExportQuery>,
) -> Response {
    if let Err(e) = check_auth(&state, &headers, q.token.as_deref()) {
        return e;
    }
    match state.export_session(&id, q.format.as_deref().unwrap_or("md")) {
        Ok(resp) => Json(resp).into_response(),
        Err(e) => map_session_err(e),
    }
}

async fn compact_session_handler(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Json(req): Json<CompactSessionReq>,
) -> Response {
    if let Err(e) = check_auth(&state, &headers, None) {
        return e;
    }
    match state.compact_session(&id, req).await {
        Ok(report) => (
            StatusCode::OK,
            Json(CompactSessionResp {
                session_id: id,
                report,
            }),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": e.to_string()})),
        )
            .into_response(),
    }
}

async fn list_artifacts_handler(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Response {
    if let Err(e) = check_auth(&state, &headers, None) {
        return e;
    }
    Json(json!({"artifacts": state.list_artifacts(&id)})).into_response()
}

async fn read_artifact_handler(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    AxumPath((id, name)): AxumPath<(String, String)>,
) -> Response {
    if let Err(e) = check_auth(&state, &headers, None) {
        return e;
    }
    match state.read_artifact(&id, &name) {
        Ok(content) => Json(json!({"name": name, "content": content})).into_response(),
        Err(e) => (StatusCode::NOT_FOUND, Json(json!({"error": e.to_string()}))).into_response(),
    }
}

async fn list_tasks_handler(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Response {
    if let Err(e) = check_auth(&state, &headers, None) {
        return e;
    }
    Json(json!({"tasks": state.list_tasks(&id)})).into_response()
}

async fn kill_task_handler(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    AxumPath((id, task_id)): AxumPath<(String, String)>,
) -> Response {
    if let Err(e) = check_auth(&state, &headers, None) {
        return e;
    }
    match state.kill_task(&id, &task_id).await {
        Ok(()) => Json(json!({"killed": task_id})).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": e.to_string()})),
        )
            .into_response(),
    }
}

async fn list_subagents_handler(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Response {
    if let Err(e) = check_auth(&state, &headers, None) {
        return e;
    }
    Json(json!({"subagents": state.list_subagents(&id)})).into_response()
}

async fn swarm_handler(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Json(req): Json<SwarmReq>,
) -> Response {
    if let Err(e) = check_auth(&state, &headers, None) {
        return e;
    }
    match state.run_swarm(&id, req.tasks).await {
        Ok(report) => Json(report).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": e.to_string()})),
        )
            .into_response(),
    }
}

async fn list_interactions_handler(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> Response {
    if let Err(e) = check_auth(&state, &headers, None) {
        return e;
    }
    Json(json!({"pending": state.list_pending_interactions()})).into_response()
}

async fn resolve_interaction_handler(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    AxumPath(prompt_id): AxumPath<String>,
    Json(resp): Json<InteractionResponse>,
) -> Response {
    if let Err(e) = check_auth(&state, &headers, None) {
        return e;
    }
    match state.resolve_interaction(&prompt_id, resp) {
        Ok(()) => Json(json!({"resolved": prompt_id})).into_response(),
        Err(e) => (StatusCode::NOT_FOUND, Json(json!({"error": e.to_string()}))).into_response(),
    }
}

async fn sse_events_handler(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Query(q): Query<AuthQuery>,
) -> Response {
    if let Err(e) = check_auth(&state, &headers, q.token.as_deref()) {
        return e;
    }
    let rx = state.subscribe();
    let stream = futures_util::stream::unfold(rx, |mut rx| async move {
        loop {
            match rx.recv().await {
                Ok(ev) => {
                    if let Ok(json_str) = serde_json::to_string(&ev) {
                        return Some((
                            Ok::<Event, Infallible>(Event::default().data(json_str)),
                            rx,
                        ));
                    }
                }
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(broadcast::error::RecvError::Closed) => return None,
            }
        }
    });
    Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}

async fn ws_handler(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Query(q): Query<AuthQuery>,
    ws: WebSocketUpgrade,
) -> Response {
    if let Err(e) = check_auth(&state, &headers, q.token.as_deref()) {
        return e;
    }
    ws.on_upgrade(move |socket| handle_ws_socket(state, socket))
}

async fn handle_ws_socket(state: Arc<DaemonState>, socket: WebSocket) {
    let (mut sender, mut receiver) = socket.split();
    let mut rx = state.subscribe();
    let (err_tx, mut err_rx) = mpsc::unbounded_channel::<String>();

    let send_task = tokio::spawn(async move {
        loop {
            let txt = tokio::select! {
                ev = rx.recv() => match ev {
                    Ok(ev) => match serde_json::to_string(&ev) {
                        Ok(s) => s,
                        Err(_) => continue,
                    },
                    Err(broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(broadcast::error::RecvError::Closed) => break,
                },
                msg = err_rx.recv() => match msg {
                    Some(s) => s,
                    None => break,
                },
            };
            if sender.send(Message::Text(txt.into())).await.is_err() {
                break;
            }
        }
    });

    while let Some(Ok(msg)) = receiver.next().await {
        let Message::Text(txt) = msg else {
            continue;
        };
        let val = match serde_json::from_str::<Value>(&txt) {
            Ok(v) => v,
            Err(e) => {
                let _ =
                    err_tx.send(json!({"event": "error", "message": e.to_string()}).to_string());
                continue;
            }
        };
        let action_err = match val.get("action").and_then(Value::as_str) {
            Some("start_session") => {
                match serde_json::from_value::<StartSessionReq>(val["payload"].clone()) {
                    Ok(req) => state
                        .start_or_resume_session(req)
                        .await
                        .err()
                        .map(|e| e.to_string()),
                    Err(e) => Some(e.to_string()),
                }
            }
            Some("send_prompt") => {
                if let (Some(sid), Some(prompt)) =
                    (val["session_id"].as_str(), val["prompt"].as_str())
                {
                    state
                        .send_prompt(sid, prompt.to_owned())
                        .await
                        .err()
                        .map(|e| e.to_string())
                } else {
                    Some("send_prompt requires session_id and prompt".to_owned())
                }
            }
            Some("cancel_session") => {
                if let Some(sid) = val["session_id"].as_str() {
                    state.cancel_session(sid).await.err().map(|e| e.to_string())
                } else {
                    Some("cancel_session requires session_id".to_owned())
                }
            }
            Some("resolve_interaction") => {
                if let Some(pid) = val["prompt_id"].as_str() {
                    match serde_json::from_value::<InteractionResponse>(val["response"].clone()) {
                        Ok(resp) => state
                            .resolve_interaction(pid, resp)
                            .err()
                            .map(|e| e.to_string()),
                        Err(e) => Some(e.to_string()),
                    }
                } else {
                    Some("resolve_interaction requires prompt_id".to_owned())
                }
            }
            Some("update_settings") => {
                match serde_json::from_value::<SettingsReq>(val["payload"].clone()) {
                    Ok(req) => state.update_settings(req).err().map(|e| e.to_string()),
                    Err(e) => Some(e.to_string()),
                }
            }
            other => Some(format!(
                "unknown ws action: {}",
                other.unwrap_or("(missing)")
            )),
        };
        if let Some(message) = action_err {
            let _ = err_tx.send(json!({"event": "error", "message": message}).to_string());
        }
    }

    send_task.abort();
}
