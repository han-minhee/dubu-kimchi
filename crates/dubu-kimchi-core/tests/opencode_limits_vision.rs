mod common;

use std::sync::Arc;

use axum::http::StatusCode;
use common::{MockLlmState, MockReply, start_mock_server};
use dubu_kimchi_core::config::{
    BackendKind, Config, LimitAction, ServingTopology, ThinkingEffort, VisionRouting,
};
use dubu_kimchi_core::llm::client::LlmClient;
use dubu_kimchi_core::llm::limits::ApiLimitTracker;
use dubu_kimchi_core::orchestrator::state::{Orchestrator, OrchestratorOptions};
use dubu_kimchi_core::sandbox::policy::StaticTestApprover;
use dubu_kimchi_core::tools::search::fs_read;
use dubu_kimchi_core::types::Phase;
use serde_json::json;
use tempfile::tempdir;

fn minimal_png_bytes(width: u32, height: u32) -> Vec<u8> {
    let mut png = Vec::from(&b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"[..]);
    png.extend_from_slice(&width.to_be_bytes());
    png.extend_from_slice(&height.to_be_bytes());
    png.extend_from_slice(&[8, 6, 0, 0, 0]);
    png
}

fn opencode_like_config(base_url: &str) -> Config {
    let mut cfg = Config {
        topology: ServingTopology::SleepSwappedDual,
        ..Config::default()
    };

    cfg.planner.backend = BackendKind::OpenAiCompat;
    cfg.planner.base_url = base_url.to_owned();
    cfg.planner.model = "kimi-k3.1-pro".to_owned();
    cfg.planner.send_temperature = false;
    cfg.planner.session_id_header = Some("x-opencode-session".to_owned());
    cfg.planner.thinking_effort = ThinkingEffort::High;
    cfg.planner.supported_thinking_efforts = vec![
        ThinkingEffort::Low,
        ThinkingEffort::High,
        ThinkingEffort::XHigh,
    ];
    cfg.planner.send_reasoning_effort = true;
    cfg.planner.include_stream_usage = true;
    cfg.planner.native_tools = true;
    cfg.planner.use_structural_tags = false;
    cfg.planner.vision.enabled = true;
    cfg.planner.limits.max_context_tokens = Some(1_048_576);
    cfg.planner.limits.target_context_tokens = Some(131_072);
    cfg.planner.limits.max_output_tokens = Some(12_288);
    cfg.planner.limits.input_usd_per_1m = 2.0;
    cfg.planner.limits.output_usd_per_1m = 10.0;

    cfg.executor.backend = BackendKind::OpenAiCompat;
    cfg.executor.base_url = base_url.to_owned();
    cfg.executor.model = "glm-5.3".to_owned();
    cfg.executor.thinking_effort = ThinkingEffort::Low;
    cfg.executor.supported_thinking_efforts = vec![
        ThinkingEffort::Low,
        ThinkingEffort::High,
        ThinkingEffort::XHigh,
    ];
    cfg.executor.send_reasoning_effort = true;
    cfg.executor.include_stream_usage = true;
    cfg.executor.native_tools = true;
    cfg.executor.use_structural_tags = false;
    cfg.executor.vision.enabled = true;
    cfg.executor.limits.max_context_tokens = Some(1_000_000);
    cfg.executor.limits.target_context_tokens = Some(65_536);
    cfg.executor.limits.max_output_tokens = Some(8_192);
    cfg.executor.limits.input_usd_per_1m = 1.4;
    cfg.executor.limits.output_usd_per_1m = 4.4;

    cfg.api_limits.pool_name = "opencode_go".to_owned();
    cfg.api_limits.rolling_5h_usd_limit = Some(2.0);
    cfg.api_limits.weekly_usd_limit = Some(5.0);
    cfg.api_limits.monthly_usd_limit = Some(10.0);
    cfg
}

#[tokio::test]
async fn dual_kimi_orchestrator_and_glm_worker_respect_reasoning_caps_and_vision_attachment() {
    let dir = tempdir().unwrap();
    std::fs::write(dir.path().join("ui.png"), minimal_png_bytes(640, 480)).unwrap();

    // Verify fs_read gives a helpful hint on binary raster images.
    let read_err = fs_read(dir.path(), "ui.png", None, None).unwrap_err();
    assert!(read_err.to_string().contains("fs_read_image"));

    let state = MockLlmState::new(1_048_576);
    *state.loaded_models.lock().unwrap() = vec!["kimi-k3.1-pro".to_owned(), "glm-5.3".to_owned()];

    // Turn 1 (PLAN, kimi-k3.1-pro): exit_plan_mode -> EXEC
    state.push_reply(MockReply::Json(json!({
        "choices": [{
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_plan_1",
                    "type": "function",
                    "function": {
                        "name": "exit_plan_mode",
                        "arguments": serde_json::to_string(&json!({
                            "plan": "Inspect ui.png and finish",
                            "steps": [{"title": "Inspect screenshot", "status": "in_progress"}]
                        })).unwrap()
                    }
                }]
            }
        }],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 100}
    })));
    // Turn 2 (EXEC, glm-5.3): fs_read_image("ui.png")
    state.push_reply(MockReply::Json(json!({
        "choices": [{
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_img_1",
                    "type": "function",
                    "function": {
                        "name": "fs_read_image",
                        "arguments": r#"{"path":"ui.png","detail":"high"}"#
                    }
                }]
            }
        }],
        "usage": {"prompt_tokens": 1200, "completion_tokens": 60}
    })));
    // Turn 3 (EXEC, glm-5.3): receives tool result + paired user image message, calls task_complete
    state.push_reply(MockReply::Json(json!({
        "choices": [{
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_done_1",
                    "type": "function",
                    "function": {
                        "name": "task_complete",
                        "arguments": r#"{"summary":"Inspected ui.png (640x480)."}"#
                    }
                }]
            }
        }],
        "usage": {"prompt_tokens": 2000, "completion_tokens": 50}
    })));

    let server = start_mock_server(Arc::clone(&state)).await;
    let cfg = opencode_like_config(&server.base_url);
    let approver = Arc::new(StaticTestApprover { allow_tier3: false });
    let mut orch = Orchestrator::create(
        cfg.clone(),
        dir.path(),
        approver,
        OrchestratorOptions {
            stream: false,
            ..OrchestratorOptions::default()
        },
    )
    .await
    .unwrap();

    let outcome = orch.run_task("Check ui.png", None).await.unwrap();
    assert_eq!(outcome.final_phase, Phase::Done);
    assert_eq!(outcome.stats.images_sent, 1);
    assert!(outcome.stats.total_estimated_usd > 0.0);

    let reqs = state.chat_requests();
    assert_eq!(reqs.len(), 3);
    assert_eq!(reqs[0]["model"], "kimi-k3.1-pro");
    assert!(reqs[0].get("temperature").is_none());
    assert_eq!(reqs[0]["reasoning_effort"], "high");
    assert_eq!(reqs[0]["max_tokens"], 8192);

    assert_eq!(reqs[1]["model"], "glm-5.3");
    assert!(reqs[1].get("temperature").is_some());
    assert_eq!(reqs[1]["reasoning_effort"], "low");
    assert_eq!(reqs[1]["max_tokens"], 8192);

    // Verify tool call -> tool result -> user multimodal image ordering on turn 3
    let msgs3 = reqs[2]["messages"].as_array().unwrap();
    let tool_idx = msgs3
        .iter()
        .position(|m| m["role"] == "tool" && m["tool_call_id"] == "call_img_1")
        .expect("tool result message");
    assert_eq!(msgs3[tool_idx - 1]["role"], "assistant");
    assert_eq!(msgs3[tool_idx + 1]["role"], "user");
    let parts = msgs3[tool_idx + 1]["content"].as_array().unwrap();
    assert!(
        parts[1]["image_url"]["url"]
            .as_str()
            .unwrap()
            .starts_with("data:image/png;base64,")
    );

    // Verify ledger persisted on disk and reloads cleanly
    let tracker2 = ApiLimitTracker::new(cfg.api_limits, dir.path());
    let snap = tracker2.snapshot();
    assert_eq!(snap.rolling_5h_requests, 3);
}

#[tokio::test]
async fn delegated_vision_inspects_when_worker_vision_is_disabled() {
    let dir = tempdir().unwrap();
    std::fs::write(dir.path().join("screen.png"), minimal_png_bytes(320, 240)).unwrap();

    let state = MockLlmState::new(1_048_576);
    // 1) EXEC worker (vision disabled) calls fs_read_image
    state.push_reply(MockReply::Json(json!({
        "choices": [{
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_img_delegated",
                    "type": "function",
                    "function": {
                        "name": "fs_read_image",
                        "arguments": r#"{"path":"screen.png","question":"What text is visible?"}"#
                    }
                }]
            }
        }],
        "usage": {"prompt_tokens": 500, "completion_tokens": 40}
    })));
    // 2) Delegated planner vision call inspects the image
    state.push_reply(MockReply::Json(json!({
        "choices": [{
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "Header reads: Login Failed"}
        }],
        "usage": {"prompt_tokens": 900, "completion_tokens": 20}
    })));
    // 3) Worker sees "[vision analysis (kimi-k3.1-pro)]" in tool output and completes
    state.push_reply(MockReply::Json(json!({
        "choices": [{
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_done_2",
                    "type": "function",
                    "function": {
                        "name": "task_complete",
                        "arguments": r#"{"summary":"Found Login Failed via delegated vision."}"#
                    }
                }]
            }
        }],
        "usage": {"prompt_tokens": 700, "completion_tokens": 30}
    })));

    let server = start_mock_server(Arc::clone(&state)).await;
    let mut cfg = opencode_like_config(&server.base_url);
    cfg.executor.vision.enabled = false;
    cfg.vision.routing = VisionRouting::ActiveEndpoint;

    let approver = Arc::new(StaticTestApprover { allow_tier3: false });
    let mut orch = Orchestrator::create(
        cfg,
        dir.path(),
        approver,
        OrchestratorOptions {
            start_phase: Phase::Exec,
            stream: false,
            ..OrchestratorOptions::default()
        },
    )
    .await
    .unwrap();

    let outcome = orch.run_task("Inspect screen.png", None).await.unwrap();
    assert_eq!(outcome.final_phase, Phase::Done);

    let reqs = state.chat_requests();
    assert_eq!(reqs.len(), 3);
    // Request 1: delegated call to kimi-k3.1-pro with image_url
    assert_eq!(reqs[1]["model"], "kimi-k3.1-pro");
    assert_eq!(reqs[1]["messages"][1]["content"][1]["type"], "image_url");
    // Request 2: worker glm-5.3 receives the textual vision analysis in tool output
    let tool_msg = reqs[2]["messages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["role"] == "tool")
        .unwrap();
    assert!(
        tool_msg["content"]
            .as_str()
            .unwrap()
            .contains("Header reads: Login Failed")
    );
}

#[tokio::test]
async fn budget_downgrade_and_fail_stop_cleanly() {
    let dir = tempdir().unwrap();
    let state = MockLlmState::new(1_048_576);
    state.push_reply(MockReply::Json(json!({
        "choices": [{
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "Answered via downgraded executor."}
        }],
        "usage": {"prompt_tokens": 500, "completion_tokens": 20}
    })));

    let server = start_mock_server(Arc::clone(&state)).await;
    let mut cfg = opencode_like_config(&server.base_url);
    cfg.planner.limits.max_requests_per_session = Some(0);
    cfg.api_limits.on_limit_reached = LimitAction::DowngradeToExecutor;

    let approver = Arc::new(StaticTestApprover { allow_tier3: false });
    let mut orch = Orchestrator::create(
        cfg.clone(),
        dir.path(),
        approver.clone(),
        OrchestratorOptions {
            stream: false,
            ..OrchestratorOptions::default()
        },
    )
    .await
    .unwrap();
    let outcome = orch.run_task("Quick question", None).await.unwrap();
    assert_eq!(outcome.final_phase, Phase::Done);
    assert_eq!(state.chat_requests()[0]["model"], "glm-5.3");

    // Now verify LimitAction::Fail stops before sending an LLM request when 5h USD cap is exceeded
    cfg.planner.limits.max_requests_per_session = Some(10);
    cfg.api_limits.on_limit_reached = LimitAction::Fail;
    cfg.api_limits.rolling_5h_usd_limit = Some(0.0001);
    let mut orch_fail = Orchestrator::create(
        cfg,
        dir.path(),
        approver,
        OrchestratorOptions {
            stream: false,
            ..OrchestratorOptions::default()
        },
    )
    .await
    .unwrap();
    let fail_outcome = orch_fail
        .run_task("Should fail budget", None)
        .await
        .unwrap();
    assert_eq!(fail_outcome.final_phase, Phase::Failed);
    assert!(
        fail_outcome.summary.contains("rolling_5h_usd_limit"),
        "unexpected summary: {}",
        fail_outcome.summary
    );
    assert_eq!(state.chat_requests().len(), 1);
}

#[tokio::test]
async fn hosted_openai_compat_preflight_allows_missing_health_endpoint() {
    use axum::{Router, routing::get};
    let app = Router::new()
        .route("/health", get(|| async { StatusCode::NOT_FOUND }))
        .route(
            "/v1/models",
            get(|| async {
                axum::Json(json!({
                    "object": "list",
                    "data": [{"id": "kimi-k3.1-pro", "context_length": 1048576}]
                }))
            }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let cfg = opencode_like_config(&format!("http://{addr}"));
    let client = LlmClient::new();
    let rep = client
        .preflight(&cfg.planner, &cfg.context_budget)
        .await
        .expect("preflight succeeds without /health");
    assert_eq!(rep.reported_context_len, Some(1_048_576));
    assert_eq!(rep.target_context_tokens, 131_072);
}

#[tokio::test]
async fn opencode_go_preflight_falls_back_to_parent_models_catalog_and_limit_context() {
    use axum::{Router, routing::get};
    let app = Router::new()
        .route(
            "/inference/go/openai/v1/health",
            get(|| async { StatusCode::NOT_FOUND }),
        )
        .route(
            "/inference/go/openai/v1/models",
            get(|| async { StatusCode::NOT_FOUND }),
        )
        .route(
            "/inference/go/v1/models",
            get(|| async {
                axum::Json(json!({
                    "object": "list",
                    "data": [
                        {"id": "glm-5.3", "limit": {"context": 1_000_000}},
                        {"id": "kimi-k3.1-pro", "limit": {"context": 1_048_576}}
                    ]
                }))
            }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let cfg = opencode_like_config(&format!("http://{addr}/inference/go/openai/v1"));
    let client = LlmClient::new();
    let p_rep = client
        .preflight(&cfg.planner, &cfg.context_budget)
        .await
        .expect("planner preflight succeeds via parent /v1/models fallback");
    assert_eq!(p_rep.reported_context_len, Some(1_048_576));

    let e_rep = client
        .preflight(&cfg.executor, &cfg.context_budget)
        .await
        .expect("executor preflight succeeds via parent /v1/models fallback");
    assert_eq!(e_rep.reported_context_len, Some(1_000_000));
}
