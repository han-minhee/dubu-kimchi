mod common;

use std::sync::{Arc, Mutex};

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use dubu_kimchi_core::config::{BackendKind, CompactionMode, Config, DubuKvCompactionConfig};
use dubu_kimchi_core::orchestrator::state::{Orchestrator, OrchestratorOptions};
use dubu_kimchi_core::runtime::interaction::HeadlessInteraction;
use dubu_kimchi_core::sandbox::policy::AutoPolicyApprover;
use dubu_kimchi_core::tools::git::git_output;
use dubu_kimchi_core::types::Phase;
use serde_json::{Value, json};
use tempfile::tempdir;

use common::{MockLlmState, MockReply, start_mock_server};

async fn init_git_repo(dir: &std::path::Path) {
    git_output(dir, &["init", "-b", "main"]).await.unwrap();
    git_output(dir, &["config", "user.email", "test@dubu-kimchi.local"])
        .await
        .unwrap();
    git_output(dir, &["config", "user.name", "Dubu Kimchi Test"])
        .await
        .unwrap();
    std::fs::write(dir.join("a.txt"), "alpha ".repeat(120)).unwrap();
    std::fs::write(dir.join("b.txt"), "beta ".repeat(120)).unwrap();
    git_output(dir, &["add", "."]).await.unwrap();
    git_output(dir, &["commit", "-m", "chore: init"])
        .await
        .unwrap();
}

fn assert_openai_tool_pairing_valid(messages: &[Value]) {
    let mut expected_ids: Vec<String> = Vec::new();
    for m in messages {
        let role = m["role"].as_str().unwrap_or_default();
        if role == "tool" {
            let id = m["tool_call_id"].as_str().unwrap_or_default();
            assert!(
                expected_ids.iter().any(|e| e == id),
                "orphaned tool message with tool_call_id={id} in {messages:?}"
            );
            expected_ids.retain(|e| e != id);
        } else {
            assert!(
                expected_ids.is_empty(),
                "unanswered tool_calls {expected_ids:?} before role={role}"
            );
            if role == "assistant"
                && let Some(arr) = m.get("tool_calls").and_then(Value::as_array)
            {
                for tc in arr {
                    if let Some(id) = tc.get("id").and_then(Value::as_str) {
                        expected_ids.push(id.to_owned());
                    }
                }
            }
        }
    }
    assert!(
        expected_ids.is_empty(),
        "trailing unanswered tool_calls: {expected_ids:?}"
    );
}

#[tokio::test]
async fn hybrid_llm_summarized_compaction_and_openai_tool_pairing() {
    let dir = tempdir().expect("tempdir");
    init_git_repo(dir.path()).await;

    let state = MockLlmState::new(32768);
    // 1. Plan -> Exec
    state.push_reply(MockReply::Text {
        content: r#"<tool_call>{"name":"exit_plan_mode","arguments":{"plan":"Read files and finish"}}</tool_call>"#.to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 400,
        cached_tokens: 300,
        completion_tokens: 20,
    });
    // 2. Read a.txt
    state.push_reply(MockReply::Text {
        content: r#"<tool_call>{"name":"fs_read","arguments":{"path":"a.txt"}}</tool_call>"#
            .to_owned(),
        reasoning: Some("need to inspect a.txt".to_owned()),
        finish_reason: "stop".to_owned(),
        prompt_tokens: 700,
        cached_tokens: 400,
        completion_tokens: 20,
    });
    // 3. Read b.txt (pushes reported prompt_tokens past semantic threshold)
    state.push_reply(MockReply::Text {
        content: r#"<tool_call>{"name":"fs_read","arguments":{"path":"b.txt"}}</tool_call>"#
            .to_owned(),
        reasoning: Some("need to inspect b.txt".to_owned()),
        finish_reason: "stop".to_owned(),
        prompt_tokens: 8000,
        cached_tokens: 700,
        completion_tokens: 20,
    });
    // 4. LLM summarizer reply (triggered before turn 4!)
    state.push_reply(MockReply::Text {
        content: "## Goal & Constraints\nRead a.txt and b.txt.\n## Completed Work & Modified Files\nInspected a.txt.".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 400,
        cached_tokens: 0,
        completion_tokens: 25,
    });
    // 5. Final task_complete after checkpoint injection
    state.push_reply(MockReply::Text {
        content: r#"<tool_call>{"name":"task_complete","arguments":{"summary":"Read both files cleanly."}}</tool_call>"#.to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 650,
        cached_tokens: 300,
        completion_tokens: 20,
    });

    let srv = start_mock_server(Arc::clone(&state)).await;
    let mut cfg = Config::default();
    cfg.planner.backend = BackendKind::OpenAiCompat;
    cfg.executor.backend = BackendKind::OpenAiCompat;
    cfg.planner.base_url = srv.base_url.clone();
    cfg.executor.base_url = srv.base_url.clone();
    cfg.planner.model = "mock-model".to_owned();
    cfg.executor.model = "mock-model".to_owned();
    cfg.context_budget.epoch_compaction_threshold = 6500;
    cfg.context_budget.semantic_compaction_threshold = 7500;
    cfg.context_budget.compaction_target_tokens = 3000;
    cfg.context_budget.observation_window_m = 4;
    cfg.context_budget.min_observation_window_m = 2;
    cfg.context_budget.compaction_mode = CompactionMode::Hybrid;

    let approver = Arc::new(AutoPolicyApprover {
        mode: cfg.permission_mode,
        interactive_prompt: false,
    });
    let interaction = Arc::new(HeadlessInteraction);
    let mut orch = Orchestrator::create_with_runtime(
        cfg,
        dir.path(),
        approver,
        interaction,
        OrchestratorOptions {
            stream: false,
            ..OrchestratorOptions::default()
        },
        None,
    )
    .await
    .expect("orch");

    let outcome = orch
        .run_task("Inspect a.txt and b.txt", None)
        .await
        .expect("run_task");
    assert_eq!(outcome.final_phase, Phase::Done);
    assert_eq!(outcome.stats.prefix_invariance_violations, 0);
    assert!(outcome.stats.compactions >= 1);

    let reqs = state.chat_requests();
    for req in &reqs {
        let msgs = req["messages"].as_array().unwrap();
        assert_openai_tool_pairing_valid(msgs);
    }

    let saw_summarizer = reqs.iter().any(|r| {
        r["messages"][0]["content"]
            .as_str()
            .is_some_and(|s| s.contains("session state summarizer"))
    });
    assert!(saw_summarizer, "expected LLM summarizer request");

    let last_msgs = reqs.last().unwrap()["messages"].as_array().unwrap();
    let has_checkpoint = last_msgs.iter().any(|m| {
        m["content"]
            .as_str()
            .is_some_and(|s| s.contains("<compaction_checkpoint") && s.contains("llm_checkpoint"))
    });
    assert!(has_checkpoint, "expected llm_checkpoint in final turn");
}

#[tokio::test]
async fn reactive_context_overflow_triggers_emergency_compaction_and_retries() {
    let dir = tempdir().expect("tempdir");
    init_git_repo(dir.path()).await;

    let state = MockLlmState::new(32768);
    state.push_reply(MockReply::Text {
        content: r#"<tool_call>{"name":"exit_plan_mode","arguments":{"plan":"Inspect and finish"}}</tool_call>"#.to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 300,
        cached_tokens: 200,
        completion_tokens: 20,
    });
    state.push_reply(MockReply::Text {
        content: r#"<tool_call>{"name":"fs_read","arguments":{"path":"a.txt"}}</tool_call>"#
            .to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 450,
        cached_tokens: 250,
        completion_tokens: 20,
    });
    // Next request overflows backend context -> reactive compaction triggers!
    state.push_reply(MockReply::Error(
        StatusCode::BAD_REQUEST,
        "prompt length 40000 exceeds max context length 32768",
    ));
    // Emergency compaction LLM summarizer reply:
    state.push_reply(MockReply::Text {
        content: "Emergency summary: read a.txt, proceed to finish.".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 200,
        cached_tokens: 0,
        completion_tokens: 15,
    });
    // Retry after emergency compaction succeeds:
    state.push_reply(MockReply::Text {
        content: r#"<tool_call>{"name":"task_complete","arguments":{"summary":"Recovered from overflow."}}</tool_call>"#.to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 350,
        cached_tokens: 100,
        completion_tokens: 20,
    });

    let srv = start_mock_server(Arc::clone(&state)).await;
    let mut cfg = Config::default();
    cfg.planner.base_url = srv.base_url.clone();
    cfg.executor.base_url = srv.base_url.clone();
    cfg.planner.model = "mock-model".to_owned();
    cfg.executor.model = "mock-model".to_owned();
    // High threshold so proactive compaction doesn't fire before the simulated 400 error:
    cfg.context_budget.epoch_compaction_threshold = 24_000;
    cfg.context_budget.min_observation_window_m = 1;
    cfg.context_budget.max_overflow_retries = 2;

    let approver = Arc::new(AutoPolicyApprover {
        mode: cfg.permission_mode,
        interactive_prompt: false,
    });
    let interaction = Arc::new(HeadlessInteraction);
    let mut orch = Orchestrator::create_with_runtime(
        cfg,
        dir.path(),
        approver,
        interaction,
        OrchestratorOptions {
            stream: false,
            ..OrchestratorOptions::default()
        },
        None,
    )
    .await
    .expect("orch");

    let outcome = orch
        .run_task("Read a.txt and complete", None)
        .await
        .expect("recovered run_task");
    assert_eq!(outcome.final_phase, Phase::Done);
    assert!(outcome.stats.compactions >= 1);
}

#[tokio::test]
async fn deterministic_only_compaction_makes_zero_extra_llm_calls() {
    let dir = tempdir().expect("tempdir");
    init_git_repo(dir.path()).await;

    let state = MockLlmState::new(32768);
    state.push_reply(MockReply::Text {
        content: r#"<tool_call>{"name":"exit_plan_mode","arguments":{"plan":"Inspect files"}}</tool_call>"#.to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 400,
        cached_tokens: 300,
        completion_tokens: 20,
    });
    state.push_reply(MockReply::Text {
        content: r#"<tool_call>{"name":"fs_read","arguments":{"path":"a.txt"}}</tool_call>"#
            .to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 900,
        cached_tokens: 400,
        completion_tokens: 20,
    });
    state.push_reply(MockReply::Text {
        content: r#"<tool_call>{"name":"fs_read","arguments":{"path":"b.txt"}}</tool_call>"#
            .to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 1800,
        cached_tokens: 600,
        completion_tokens: 20,
    });
    state.push_reply(MockReply::Text {
        content: r#"<tool_call>{"name":"task_complete","arguments":{"summary":"Done deterministically."}}</tool_call>"#.to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 600,
        cached_tokens: 300,
        completion_tokens: 20,
    });

    let srv = start_mock_server(Arc::clone(&state)).await;
    let mut cfg = Config::default();
    cfg.planner.base_url = srv.base_url.clone();
    cfg.executor.base_url = srv.base_url.clone();
    cfg.planner.model = "mock-model".to_owned();
    cfg.executor.model = "mock-model".to_owned();
    cfg.context_budget.compaction_mode = CompactionMode::Deterministic;
    cfg.context_budget.epoch_compaction_threshold = 900;
    cfg.context_budget.semantic_compaction_threshold = 1200;
    cfg.context_budget.observation_window_m = 4;
    cfg.context_budget.min_observation_window_m = 2;

    let approver = Arc::new(AutoPolicyApprover {
        mode: cfg.permission_mode,
        interactive_prompt: false,
    });
    let interaction = Arc::new(HeadlessInteraction);
    let mut orch = Orchestrator::create_with_runtime(
        cfg,
        dir.path(),
        approver,
        interaction,
        OrchestratorOptions {
            stream: false,
            ..OrchestratorOptions::default()
        },
        None,
    )
    .await
    .expect("orch");

    let outcome = orch
        .run_task("Inspect a.txt and b.txt", None)
        .await
        .expect("deterministic run_task");
    assert_eq!(outcome.final_phase, Phase::Done);
    assert!(outcome.stats.compactions >= 1);
    assert_eq!(state.chat_requests().len(), 4);
}

#[tokio::test]
async fn dubu_backend_server_compaction_and_404_fallback() {
    let dir = tempdir().expect("tempdir");
    init_git_repo(dir.path()).await;

    #[derive(Default)]
    struct DubuMock {
        compact_calls: usize,
        fail_compact_404: bool,
        chat_reqs: Vec<Value>,
        turn: usize,
    }
    let shared = Arc::new(Mutex::new(DubuMock::default()));

    let app = Router::new()
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .route(
            "/v1/models",
            get(|| async {
                Json(json!({
                    "object": "list",
                    "data": [{
                        "id": "dubu-model",
                        "max_model_len": 32768,
                        "supports_compaction": true
                    }]
                }))
            }),
        )
        .route(
            "/v1/compact",
            post(|State(st): State<Arc<Mutex<DubuMock>>>, Json(_body): Json<Value>| async move {
                let mut g = st.lock().unwrap();
                g.compact_calls += 1;
                if g.fail_compact_404 {
                    return (StatusCode::NOT_FOUND, Json(json!({"error": "not found"})))
                        .into_response();
                }
                Json(json!({
                    "object": "context.compaction",
                    "method": "llm_checkpoint",
                    "checkpoint_summary": "Server summary: read a.txt successfully.",
                    "tokens_before": 1800,
                    "tokens_after": 300,
                    "preserved_recent_messages": 2
                }))
                .into_response()
            }),
        )
        .route(
            "/v1/chat/completions",
            post(|State(st): State<Arc<Mutex<DubuMock>>>, Json(body): Json<Value>| async move {
                let mut g = st.lock().unwrap();
                let is_summarizer = body["messages"][0]["content"]
                    .as_str()
                    .is_some_and(|s| s.contains("session state summarizer"));
                g.chat_reqs.push(body);
                if is_summarizer {
                    return Json(json!({
                        "id": "dubu-mock-sum",
                        "object": "chat.completion",
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": "LLM fallback summary: inspected a.txt and b.txt."},
                            "finish_reason": "stop"
                        }],
                        "usage": {
                            "prompt_tokens": 300,
                            "completion_tokens": 20,
                            "prompt_tokens_details": {"cached_tokens": 0}
                        }
                    }));
                }
                g.turn += 1;
                let content = match g.turn {
                    1 => r#"<tool_call>{"name":"exit_plan_mode","arguments":{"plan":"Read a.txt"}}</tool_call>"#,
                    2 => r#"<tool_call>{"name":"fs_read","arguments":{"path":"a.txt"}}</tool_call>"#,
                    3 => r#"<tool_call>{"name":"fs_read","arguments":{"path":"b.txt"}}</tool_call>"#,
                    _ => r#"<tool_call>{"name":"task_complete","arguments":{"summary":"Completed via dubu server compact."}}</tool_call>"#,
                };
                Json(json!({
                    "id": "dubu-mock",
                    "object": "chat.completion",
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop"
                    }],
                    "usage": {
                        "prompt_tokens": if g.turn == 3 { 8000 } else { 500 },
                        "completion_tokens": 20,
                        "prompt_tokens_details": {"cached_tokens": 200}
                    }
                }))
            }),
        )
        .with_state(Arc::clone(&shared));

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let base_url = format!("http://{addr}");

    let mut cfg = Config::default();
    cfg.planner.backend = BackendKind::Dubu;
    cfg.executor.backend = BackendKind::Dubu;
    cfg.planner.base_url = base_url.clone();
    cfg.executor.base_url = base_url;
    cfg.planner.model = "dubu-model".to_owned();
    cfg.executor.model = "dubu-model".to_owned();
    cfg.context_budget.epoch_compaction_threshold = 6500;
    cfg.context_budget.semantic_compaction_threshold = 7500;
    cfg.context_budget.compaction_target_tokens = 3000;
    cfg.context_budget.observation_window_m = 4;
    cfg.context_budget.min_observation_window_m = 2;
    cfg.context_budget.dubu_kv_compaction = DubuKvCompactionConfig {
        mode: "attention_matching".to_owned(),
        sink_tokens: 16,
        recent_tokens: 64,
        target_tokens: 512,
    };

    let approver = Arc::new(AutoPolicyApprover {
        mode: cfg.permission_mode,
        interactive_prompt: false,
    });
    let interaction = Arc::new(HeadlessInteraction);
    let mut orch = Orchestrator::create_with_runtime(
        cfg,
        dir.path(),
        approver,
        interaction,
        OrchestratorOptions {
            stream: false,
            ..OrchestratorOptions::default()
        },
        None,
    )
    .await
    .expect("orch");

    let outcome = orch
        .run_task("Read a.txt and b.txt", None)
        .await
        .expect("ok");
    assert_eq!(outcome.final_phase, Phase::Done);

    {
        let g = shared.lock().unwrap();
        assert!(g.compact_calls >= 1, "expected /v1/compact to be called");
        assert_eq!(
            g.chat_reqs[0]["kv_compaction"]["mode"],
            "attention_matching"
        );
        let has_server_ckpt = g.chat_reqs.last().unwrap()["messages"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| {
                m["content"]
                    .as_str()
                    .is_some_and(|s| s.contains("server_compact") && s.contains("Server summary"))
            });
        assert!(has_server_ckpt, "expected server_compact checkpoint");
    }

    // Also test graceful fallback to LLM summarization when /v1/compact returns 404.
    {
        let mut g = shared.lock().unwrap();
        g.fail_compact_404 = true;
        g.compact_calls = 0;
    }
    let fallback_rep = orch
        .compact_context(true, Some("fallback test"), false, None)
        .await
        .expect("fallback ok");
    assert!(fallback_rep.is_some());
    assert_eq!(fallback_rep.unwrap().strategy, "llm_checkpoint");
}
