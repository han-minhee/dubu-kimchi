#![allow(dead_code)]

use std::collections::VecDeque;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::{Arc, Mutex};

use axum::extract::{Path as AxumPath, Query, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::oneshot;

#[derive(Debug, Clone)]
pub enum MockReply {
    Json(Value),
    Error(StatusCode, &'static str),
    ErrorJson(StatusCode, Value),
    Text {
        content: String,
        reasoning: Option<String>,
        finish_reason: String,
        prompt_tokens: usize,
        cached_tokens: usize,
        completion_tokens: usize,
    },
    StreamChunks {
        thinking_chunks: Vec<String>,
        content_chunks: Vec<String>,
        finish_reason: String,
        prompt_tokens: usize,
        cached_tokens: usize,
        completion_tokens: usize,
    },
}

#[derive(Debug, Clone)]
pub struct RecordedRequest {
    pub path: String,
    pub body: Value,
}

pub struct MockLlmState {
    pub replies: Mutex<VecDeque<MockReply>>,
    pub recorded: Mutex<Vec<RecordedRequest>>,
    pub reported_n_ctx: Mutex<usize>,
    pub sleeping: Mutex<bool>,
    pub loaded_models: Mutex<Vec<String>>,
    pub sleep_calls: Mutex<Vec<String>>,
    pub wake_calls: Mutex<usize>,
    pub dubu_loads: Mutex<Vec<String>>,
    pub dubu_unloads: Mutex<Vec<String>>,
}

impl MockLlmState {
    #[must_use]
    pub fn new(n_ctx: usize) -> Arc<Self> {
        Arc::new(Self {
            replies: Mutex::new(VecDeque::new()),
            recorded: Mutex::new(Vec::new()),
            reported_n_ctx: Mutex::new(n_ctx),
            sleeping: Mutex::new(false),
            loaded_models: Mutex::new(vec!["mock-model".to_owned()]),
            sleep_calls: Mutex::new(Vec::new()),
            wake_calls: Mutex::new(0),
            dubu_loads: Mutex::new(Vec::new()),
            dubu_unloads: Mutex::new(Vec::new()),
        })
    }

    pub fn push_reply(&self, reply: MockReply) {
        self.replies
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push_back(reply);
    }

    #[must_use]
    pub fn chat_requests(&self) -> Vec<Value> {
        self.recorded
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .filter(|r| r.path == "/v1/chat/completions")
            .map(|r| r.body.clone())
            .collect()
    }
}

pub struct MockServerHandle {
    pub addr: SocketAddr,
    pub base_url: String,
    pub state: Arc<MockLlmState>,
    shutdown_tx: Option<oneshot::Sender<()>>,
}

impl Drop for MockServerHandle {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
    }
}

pub async fn test_git_output(worktree: &Path, args: &[&str]) -> String {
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

pub async fn init_temp_git_repo_with_files(dir: &Path, files: &[(&str, &str)]) {
    test_git_output(dir, &["init", "-b", "main"]).await;
    test_git_output(dir, &["config", "user.email", "test@dubu-kimchi.local"]).await;
    test_git_output(dir, &["config", "user.name", "Dubu Kimchi Test"]).await;
    for (rel_path, content) in files {
        let full = dir.join(rel_path);
        if let Some(parent) = full.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(full, content).unwrap();
    }
    test_git_output(dir, &["add", "."]).await;
    test_git_output(dir, &["commit", "-m", "chore: initial commit"]).await;
}

pub async fn init_temp_git_repo(dir: &Path) {
    init_temp_git_repo_with_files(
        dir,
        &[
            ("AGENTS.md", "Keep edits minimal.\n"),
            ("lib.rs", "pub fn val() -> i32 {\n    1\n}\n"),
        ],
    )
    .await;
}

pub async fn start_mock_server(state: Arc<MockLlmState>) -> MockServerHandle {
    let app = Router::new()
        .route("/health", get(health_handler))
        .route("/healthz", get(health_handler))
        .route("/v1/models", get(v1_models_handler))
        .route("/props", get(llamacpp_props_handler))
        .route("/api/ps", get(ollama_ps_handler))
        .route("/api/show", post(ollama_show_handler))
        .route("/sleep", post(vllm_sleep_handler))
        .route("/wake_up", post(vllm_wake_handler))
        .route("/is_sleeping", get(vllm_is_sleeping_handler))
        .route("/models", get(v1_models_handler))
        .route("/admin/v1/models/{id}/load", post(dubu_admin_load_handler))
        .route(
            "/admin/v1/models/{id}/unload",
            post(dubu_admin_unload_handler),
        )
        .route("/v1/chat/completions", post(chat_completions_handler))
        .with_state(Arc::clone(&state));

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock server");
    let addr = listener.local_addr().expect("local_addr");
    let (tx, rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = rx.await;
            })
            .await;
    });

    MockServerHandle {
        addr,
        base_url: format!("http://{addr}"),
        state,
        shutdown_tx: Some(tx),
    }
}

async fn health_handler() -> Json<Value> {
    Json(json!({"status": "ok"}))
}

async fn v1_models_handler(State(state): State<Arc<MockLlmState>>) -> Json<Value> {
    let ctx = *state
        .reported_n_ctx
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let models = state
        .loaded_models
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    let data: Vec<Value> = models
        .into_iter()
        .map(|id| json!({"id": id, "object": "model", "max_model_len": ctx}))
        .collect();
    Json(json!({"object": "list", "data": data}))
}

async fn llamacpp_props_handler(State(state): State<Arc<MockLlmState>>) -> Json<Value> {
    let ctx = *state
        .reported_n_ctx
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    Json(json!({"default_generation_settings": {"n_ctx": ctx}}))
}

async fn ollama_ps_handler(State(state): State<Arc<MockLlmState>>) -> Json<Value> {
    let ctx = *state
        .reported_n_ctx
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    Json(json!({"models": [{"name": "mock-model", "context_length": ctx}]}))
}

async fn ollama_show_handler(State(state): State<Arc<MockLlmState>>) -> Json<Value> {
    let ctx = *state
        .reported_n_ctx
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    Json(json!({"parameters": format!("num_ctx {ctx}")}))
}

#[derive(Deserialize)]
struct SleepQuery {
    level: Option<u8>,
}

async fn vllm_sleep_handler(
    State(state): State<Arc<MockLlmState>>,
    Query(q): Query<SleepQuery>,
) -> Json<Value> {
    *state
        .sleeping
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = true;
    state
        .sleep_calls
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(format!("level={}", q.level.unwrap_or(1)));
    Json(json!({"status": "sleeping"}))
}

async fn vllm_wake_handler(State(state): State<Arc<MockLlmState>>) -> Json<Value> {
    *state
        .sleeping
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = false;
    *state
        .wake_calls
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) += 1;
    Json(json!({"status": "awake"}))
}

async fn vllm_is_sleeping_handler(State(state): State<Arc<MockLlmState>>) -> Json<Value> {
    let sleeping = *state
        .sleeping
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    Json(json!({"is_sleeping": sleeping}))
}

async fn dubu_load_handler(
    State(state): State<Arc<MockLlmState>>,
    Json(body): Json<Value>,
) -> Json<Value> {
    let m = body["model"].as_str().unwrap_or_default().to_owned();
    state
        .dubu_loads
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(m);
    Json(json!({"success": true}))
}

async fn dubu_unload_handler(
    State(state): State<Arc<MockLlmState>>,
    Json(body): Json<Value>,
) -> Json<Value> {
    let m = body["model"].as_str().unwrap_or_default().to_owned();
    state
        .dubu_unloads
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(m);
    Json(json!({"success": true}))
}

async fn dubu_admin_load_handler(
    State(state): State<Arc<MockLlmState>>,
    AxumPath(id): AxumPath<String>,
) -> Json<Value> {
    state
        .dubu_loads
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(id);
    Json(json!({"success": true}))
}

async fn dubu_admin_unload_handler(
    State(state): State<Arc<MockLlmState>>,
    AxumPath(id): AxumPath<String>,
) -> Json<Value> {
    state
        .dubu_unloads
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(id);
    Json(json!({"success": true}))
}

async fn chat_completions_handler(
    State(state): State<Arc<MockLlmState>>,
    Json(body): Json<Value>,
) -> Response {
    state
        .recorded
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(RecordedRequest {
            path: "/v1/chat/completions".to_owned(),
            body: body.clone(),
        });

    let stream_req = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let reply = state
        .replies
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .pop_front();

    let Some(reply) = reply else {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": "mock reply queue empty"})),
        )
            .into_response();
    };

    match reply {
        MockReply::Json(body) => Json(body).into_response(),
        MockReply::Error(status, message) => {
            (status, Json(json!({"error": message}))).into_response()
        }
        MockReply::ErrorJson(status, body) => (status, Json(body)).into_response(),
        MockReply::Text {
            content,
            reasoning,
            finish_reason,
            prompt_tokens,
            cached_tokens,
            completion_tokens,
        } => {
            if stream_req {
                let events = vec![
                    Ok::<Event, std::convert::Infallible>(
                        Event::default().data(
                            json!({
                                "choices": [{
                                    "index": 0,
                                    "delta": {
                                        "reasoning_content": reasoning.unwrap_or_default(),
                                        "content": content,
                                    },
                                    "finish_reason": finish_reason,
                                }],
                                "usage": {
                                    "prompt_tokens": prompt_tokens,
                                    "completion_tokens": completion_tokens,
                                    "prompt_tokens_details": {"cached_tokens": cached_tokens},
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
                    "id": "chatcmpl-mock",
                    "object": "chat.completion",
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": content,
                            "reasoning_content": reasoning,
                        },
                        "finish_reason": finish_reason,
                    }],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "prompt_tokens_details": {"cached_tokens": cached_tokens},
                    }
                }))
                .into_response()
            }
        }
        MockReply::StreamChunks {
            thinking_chunks,
            content_chunks,
            finish_reason,
            prompt_tokens,
            cached_tokens,
            completion_tokens,
        } => {
            let mut events: Vec<Result<Event, std::convert::Infallible>> = Vec::new();
            for t in thinking_chunks {
                events.push(Ok(Event::default().data(
                    json!({
                        "choices": [{"index": 0, "delta": {"reasoning_content": t}}]
                    })
                    .to_string(),
                )));
            }
            for c in content_chunks {
                events.push(Ok(Event::default().data(
                    json!({
                        "choices": [{"index": 0, "delta": {"content": c}}]
                    })
                    .to_string(),
                )));
            }
            events.push(Ok(Event::default().data(
                json!({
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "prompt_tokens_details": {"cached_tokens": cached_tokens},
                    }
                })
                .to_string(),
            )));
            events.push(Ok(Event::default().data("[DONE]")));
            Sse::new(stream::iter(events)).into_response()
        }
    }
}
