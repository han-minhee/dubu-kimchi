mod common;

use std::sync::Arc;

use common::{MockLlmState, MockReply, start_mock_server};
use dubu_kimchi_core::bench::{BenchProfile, BenchSuite, BenchTask, run_benchmark_suite};
use dubu_kimchi_core::config::{
    BackendKind, Config, PermissionMode, ServingTopology, SleepModeConfig,
};
use dubu_kimchi_core::llm::client::LlmClient;
use dubu_kimchi_core::orchestrator::state::{Orchestrator, OrchestratorOptions};
use dubu_kimchi_core::orchestrator::swarm::{SwarmCoordinator, SwarmSpec};
use dubu_kimchi_core::orchestrator::trace::TraceEntry;
use dubu_kimchi_core::sandbox::policy::StaticTestApprover;
use dubu_kimchi_core::tools::git::git_output;
use dubu_kimchi_core::tools::hashline::line_hash4;
use dubu_kimchi_core::tools::registry::SwarmTaskInput;
use dubu_kimchi_core::types::Phase;
use serde_json::json;
use tempfile::tempdir;

async fn init_temp_git_repo(dir: &std::path::Path) {
    git_output(dir, &["init", "-b", "main"]).await.unwrap();
    git_output(dir, &["config", "user.email", "test@dubu-kimchi.local"])
        .await
        .unwrap();
    git_output(dir, &["config", "user.name", "Dubu Kimchi Test"])
        .await
        .unwrap();
    std::fs::write(dir.join("AGENTS.md"), "Keep edits minimal.\n").unwrap();
    std::fs::write(dir.join("lib.rs"), "pub fn val() -> i32 {\n    1\n}\n").unwrap();
    git_output(dir, &["add", "AGENTS.md", "lib.rs"])
        .await
        .unwrap();
    git_output(dir, &["commit", "-m", "chore: initial commit"])
        .await
        .unwrap();
}

#[tokio::test]
async fn preflight_rejects_under_budget_context_window() {
    let state = MockLlmState::new(4096);
    let server = start_mock_server(state).await;

    let mut cfg = Config::default();
    cfg.planner.backend = BackendKind::Ollama;
    cfg.planner.base_url = server.base_url.clone();
    cfg.context_budget.target_context_tokens = 32768;

    let client = LlmClient::new();
    let err = client
        .preflight(&cfg.planner, &cfg.context_budget)
        .await
        .expect_err("4096 ctx must fail preflight");
    assert!(err.to_string().contains("4096"));
}

#[tokio::test]
async fn openai_compat_replays_executed_native_and_tagged_calls_with_results() {
    let dir = tempdir().unwrap();
    init_temp_git_repo(dir.path()).await;
    let state = MockLlmState::new(32768);
    let tagged_read =
        r#"<tool_call>{"name":"fs_read","arguments":{"path":"AGENTS.md"}}</tool_call>"#;
    state.push_reply(MockReply::Json(json!({
        "choices": [{
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": format!("Inspecting files.\n{tagged_read}"),
                "tool_calls": [{
                    "id": "call_provider_123",
                    "type": "function",
                    "function": {"name": "fs_read", "arguments": r#"{"path":"lib.rs"}"#},
                }],
            },
        }],
    })));
    state.push_reply(MockReply::Json(json!({
        "choices": [{"finish_reason": "stop", "message": {"content": tagged_read}}],
    })));
    state.push_reply(MockReply::Json(json!({
        "choices": [{
            "finish_reason": "stop",
            "message": {
                "content": r#"<tool_call>{"name":"task_complete","arguments":{"summary":"Read files."}}</tool_call>"#,
            },
        }],
    })));

    let server = start_mock_server(Arc::clone(&state)).await;
    let mut config = Config::default();
    for endpoint in [&mut config.planner, &mut config.executor] {
        endpoint.backend = BackendKind::OpenAiCompat;
        endpoint.base_url.clone_from(&server.base_url);
    }
    let options = OrchestratorOptions {
        start_phase: Phase::Exec,
        stream: false,
        ..OrchestratorOptions::default()
    };
    let approver = Arc::new(StaticTestApprover { allow_tier3: false });
    let mut orch = Orchestrator::create(config, dir.path(), approver, options)
        .await
        .unwrap();
    let outcome = orch.run_task("Read both files.", None).await.unwrap();
    assert_eq!(outcome.final_phase, Phase::Done);
    assert_eq!(outcome.stats.prefix_invariance_violations, 0);

    let requests = state.chat_requests();
    assert_eq!(requests.len(), 3);
    let second = requests[1]["messages"].as_array().unwrap();
    let first_batch_index = second
        .iter()
        .position(|message| message.get("tool_calls").is_some())
        .unwrap();
    let first_batch = &second[first_batch_index];
    assert_eq!(first_batch["role"], "assistant");
    assert_eq!(first_batch["content"], "Inspecting files.");
    let calls = first_batch["tool_calls"].as_array().unwrap();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0]["id"], "call_provider_123");
    for (offset, (call, path)) in calls.iter().zip(["lib.rs", "AGENTS.md"]).enumerate() {
        assert_eq!(call["type"], "function");
        assert_eq!(call["function"]["name"], "fs_read");
        let arguments: serde_json::Value =
            serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(arguments["path"], path);
        let result = &second[first_batch_index + 1 + offset];
        assert_eq!(result["role"], "tool");
        assert_eq!(result["tool_call_id"], call["id"]);
        assert!(result["content"].as_str().unwrap().contains(path));
    }

    let third = requests[2]["messages"].as_array().unwrap();
    assert_eq!(third[first_batch_index], *first_batch);
    let second_batch_index = third
        .iter()
        .enumerate()
        .skip(first_batch_index + 3)
        .find(|(_, message)| message.get("tool_calls").is_some())
        .map(|(index, _)| index)
        .unwrap();
    let repeated_id = &third[second_batch_index]["tool_calls"][0]["id"];
    assert_ne!(repeated_id, &calls[1]["id"]);
    assert_eq!(third[second_batch_index + 1]["tool_call_id"], *repeated_id);
}

#[tokio::test]
async fn orchestrator_plan_exec_done_with_sse_and_prefix_invariance() {
    let dir = tempdir().expect("tempdir");
    init_temp_git_repo(dir.path()).await;

    let state = MockLlmState::new(32768);
    let l2_hash = line_hash4("    1");

    // Turn 1 (PLAN): read file
    state.push_reply(MockReply::StreamChunks {
        thinking_chunks: vec!["Inspecting lib.rs ".to_owned()],
        content_chunks: vec![
            "<tool_call>\n{\"name\":\"fs_read\",\"arguments\":{\"path\":\"lib.rs\"}}\n</tool_call>"
                .to_owned(),
        ],
        finish_reason: "stop".to_owned(),
        prompt_tokens: 1000,
        cached_tokens: 0,
        completion_tokens: 40,
    });
    // Turn 2 (PLAN): submit plan -> EXEC
    state.push_reply(MockReply::StreamChunks {
        thinking_chunks: vec!["Planning change ".to_owned()],
        content_chunks: vec![
            "<tool_call>\n{\"name\":\"plan_submit\",\"arguments\":{\"goal\":\"Change 1 to 2\",\"summary\":\"Update val()\",\"steps\":[{\"title\":\"Patch lib.rs\",\"status\":\"pending\",\"target_files\":[\"lib.rs\"]}]}}\n</tool_call>".to_owned(),
        ],
        finish_reason: "stop".to_owned(),
        prompt_tokens: 1200,
        cached_tokens: 950,
        completion_tokens: 60,
    });
    // Turn 3 (EXEC): hashline edit
    state.push_reply(MockReply::StreamChunks {
        thinking_chunks: vec![],
        content_chunks: vec![format!(
            "<tool_call>\n{{\"name\":\"fs_edit\",\"arguments\":{{\"path\":\"lib.rs\",\"edits\":[{{\"op\":\"replace_range\",\"start_anchor\":\"2:{l2_hash}\",\"end_anchor\":\"2:{l2_hash}\",\"new_lines\":[\"    2\"]}}]}}}}\n</tool_call>"
        )],
        finish_reason: "stop".to_owned(),
        prompt_tokens: 1400,
        cached_tokens: 1150,
        completion_tokens: 55,
    });
    // Turn 4 (EXEC): task_complete
    state.push_reply(MockReply::StreamChunks {
        thinking_chunks: vec![],
        content_chunks: vec![
            "<tool_call>\n{\"name\":\"task_complete\",\"arguments\":{\"summary\":\"Updated val() to 2.\"}}\n</tool_call>"
                .to_owned(),
        ],
        finish_reason: "stop".to_owned(),
        prompt_tokens: 1550,
        cached_tokens: 1350,
        completion_tokens: 30,
    });

    let server = start_mock_server(Arc::clone(&state)).await;
    let mut cfg = Config::default();
    cfg.planner.base_url = server.base_url.clone();
    cfg.executor.base_url = server.base_url.clone();

    let approver = Arc::new(StaticTestApprover { allow_tier3: false });
    let mut orch = Orchestrator::create(cfg, dir.path(), approver, OrchestratorOptions::default())
        .await
        .expect("create orch");

    let outcome = orch
        .run_task("Change val() from 1 to 2", None)
        .await
        .expect("run task");
    assert_eq!(outcome.final_phase, Phase::Done);
    assert_eq!(outcome.stats.prefix_invariance_violations, 0);
    assert!(outcome.stats.kv_cache_hit_ratio > 0.5);
    assert_eq!(outcome.stats.edit_attempts, 1);
    assert_eq!(outcome.stats.edit_rejections, 0);
    assert!(outcome.trace_path.exists());

    let lib_content = std::fs::read_to_string(dir.path().join("lib.rs")).unwrap();
    assert!(lib_content.contains("    2\n"));

    // Verify system prompt byte-for-byte invariance across all 4 LLM requests.
    let reqs = state.chat_requests();
    assert_eq!(reqs.len(), 4);
    let sys0 = reqs[0]["messages"][0]["content"].as_str().unwrap();
    for r in &reqs[1..] {
        assert_eq!(r["messages"][0]["content"].as_str().unwrap(), sys0);
    }
    // Verify structural tags enforced PLAN -> EXEC restrictions
    let plan_tags = serde_json::to_string(&reqs[0]["structured_outputs"]).unwrap();
    assert!(plan_tags.contains("plan_submit"));
    assert!(!plan_tags.contains("fs_edit"));
    let exec_tags = serde_json::to_string(&reqs[2]["structured_outputs"]).unwrap();
    assert!(exec_tags.contains("fs_edit"));
    assert!(!exec_tags.contains("plan_submit"));
}

#[tokio::test]
async fn orchestrator_escalates_to_recover_and_swaps_models() {
    let dir = tempdir().expect("tempdir");
    init_temp_git_repo(dir.path()).await;

    let planner_state = MockLlmState::new(32768);
    let exec_state = MockLlmState::new(32768);
    let l2_hash = line_hash4("    1");

    // Planner Turn 1: initial plan
    planner_state.push_reply(MockReply::Text {
        content: "<tool_call>\n{\"name\":\"plan_submit\",\"arguments\":{\"summary\":\"Plan 1\",\"steps\":[{\"title\":\"Edit\",\"status\":\"pending\"}]}}\n</tool_call>".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 800,
        cached_tokens: 0,
        completion_tokens: 30,
    });
    // Executor Turn 1 & 2: two consecutive stale-hash rejections trigger RECOVER (threshold=2)
    exec_state.push_reply(MockReply::Text {
        content: "<tool_call>\n{\"name\":\"fs_edit\",\"arguments\":{\"path\":\"lib.rs\",\"edits\":[{\"op\":\"replace_range\",\"start_anchor\":\"2:0000\",\"end_anchor\":\"2:0000\",\"new_lines\":[\"    9\"]}]}}\n</tool_call>".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 900,
        cached_tokens: 0,
        completion_tokens: 30,
    });
    exec_state.push_reply(MockReply::Text {
        content: "<tool_call>\n{\"name\":\"fs_edit\",\"arguments\":{\"path\":\"lib.rs\",\"edits\":[{\"op\":\"replace_range\",\"start_anchor\":\"2:0000\",\"end_anchor\":\"2:0000\",\"new_lines\":[\"    9\"]}]}}\n</tool_call>".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 1000,
        cached_tokens: 700,
        completion_tokens: 30,
    });
    // Planner RECOVER turn: submits revised plan -> EXEC
    planner_state.push_reply(MockReply::Text {
        content: "<tool_call>\n{\"name\":\"plan_submit\",\"arguments\":{\"summary\":\"Recovered plan\",\"steps\":[{\"title\":\"Use exact hash\",\"status\":\"pending\"}]}}\n</tool_call>".to_owned(),
        reasoning: Some("Stale hash detected; re-anchoring".to_owned()),
        finish_reason: "stop".to_owned(),
        prompt_tokens: 1100,
        cached_tokens: 500,
        completion_tokens: 30,
    });
    // Executor Turn 3: correct hash edit
    exec_state.push_reply(MockReply::Text {
        content: format!("<tool_call>\n{{\"name\":\"fs_edit\",\"arguments\":{{\"path\":\"lib.rs\",\"edits\":[{{\"op\":\"replace_range\",\"start_anchor\":\"2:{l2_hash}\",\"end_anchor\":\"2:{l2_hash}\",\"new_lines\":[\"    7\"]}}]}}}}\n</tool_call>"),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 1200,
        cached_tokens: 900,
        completion_tokens: 30,
    });
    // Executor Turn 4: complete
    exec_state.push_reply(MockReply::Text {
        content: "<tool_call>\n{\"name\":\"task_complete\",\"arguments\":{\"summary\":\"Recovered and applied.\"}}\n</tool_call>".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 1300,
        cached_tokens: 1100,
        completion_tokens: 20,
    });

    let planner_srv = start_mock_server(Arc::clone(&planner_state)).await;
    let exec_srv = start_mock_server(Arc::clone(&exec_state)).await;

    let mut cfg = Config {
        topology: ServingTopology::SleepSwappedDual,
        sleep_mode: SleepModeConfig::VllmSleep { level: 1 },
        ..Config::default()
    };
    cfg.escalation.max_consecutive_edit_rejections = 2;
    cfg.planner.base_url = planner_srv.base_url.clone();
    cfg.planner.model = "planner-35b".to_owned();
    cfg.executor.base_url = exec_srv.base_url.clone();
    cfg.executor.model = "exec-12b".to_owned();

    let approver = Arc::new(StaticTestApprover { allow_tier3: false });
    let mut orch = Orchestrator::create(
        cfg,
        dir.path(),
        approver,
        OrchestratorOptions {
            stream: false,
            ..OrchestratorOptions::default()
        },
    )
    .await
    .expect("create");

    let outcome = orch.run_task("Change val() to 7", None).await.expect("run");
    assert_eq!(outcome.final_phase, Phase::Done);
    assert_eq!(outcome.stats.recoveries, 1);
    assert_eq!(outcome.stats.edit_rejections, 2);
    assert!(outcome.stats.model_swaps >= 3);
    assert!(!planner_state.sleep_calls.lock().unwrap().is_empty());
    assert!(!exec_state.sleep_calls.lock().unwrap().is_empty());
    assert!(
        std::fs::read_to_string(dir.path().join("lib.rs"))
            .unwrap()
            .contains("    7\n")
    );
}

#[tokio::test]
async fn dubu_residency_swap_calls_load_and_unload() {
    let dir = tempdir().expect("tempdir");
    init_temp_git_repo(dir.path()).await;

    let state = MockLlmState::new(32768);
    state.push_reply(MockReply::Text {
        content: "<tool_call>\n{\"name\":\"plan_submit\",\"arguments\":{\"summary\":\"Dubu plan\",\"steps\":[{\"title\":\"Done\",\"status\":\"pending\"}]}}\n</tool_call>".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 500,
        cached_tokens: 0,
        completion_tokens: 20,
    });
    state.push_reply(MockReply::Text {
        content: "<tool_call>\n{\"name\":\"task_complete\",\"arguments\":{\"summary\":\"Dubu done.\"}}\n</tool_call>".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 600,
        cached_tokens: 400,
        completion_tokens: 20,
    });

    let srv = start_mock_server(Arc::clone(&state)).await;
    let mut cfg = Config {
        topology: ServingTopology::SleepSwappedDual,
        sleep_mode: SleepModeConfig::DubuResidency,
        ..Config::default()
    };
    cfg.planner.backend = BackendKind::Dubu;
    cfg.planner.base_url = srv.base_url.clone();
    cfg.planner.model = "dubu-planner".to_owned();
    cfg.executor.backend = BackendKind::Dubu;
    cfg.executor.base_url = srv.base_url.clone();
    cfg.executor.model = "dubu-exec".to_owned();

    let approver = Arc::new(StaticTestApprover { allow_tier3: false });
    let mut orch = Orchestrator::create(
        cfg,
        dir.path(),
        approver,
        OrchestratorOptions {
            stream: false,
            ..OrchestratorOptions::default()
        },
    )
    .await
    .expect("create");
    let out = orch.run_task("Test dubu swap", None).await.expect("run");
    assert_eq!(out.final_phase, Phase::Done);

    let loads = state.dubu_loads.lock().unwrap().clone();
    let unloads = state.dubu_unloads.lock().unwrap().clone();
    assert!(loads.contains(&"dubu-planner".to_owned()));
    assert!(loads.contains(&"dubu-exec".to_owned()));
    assert!(unloads.contains(&"dubu-planner".to_owned()));
}

#[tokio::test]
async fn swarm_runs_parallel_git_worktrees_and_validates_schema() {
    let dir = tempdir().expect("tempdir");
    init_temp_git_repo(dir.path()).await;

    let state = MockLlmState::new(32768);
    // Worker 1 & Worker 2 replies (note concurrency=1 for deterministic mock reply queue, or two independent valid submit_results replies)
    state.push_reply(MockReply::Text {
        content: "<tool_call>\n{\"name\":\"submit_results\",\"arguments\":{\"results\":{\"module\":\"a\",\"passed\":true}}}\n</tool_call>".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 700,
        cached_tokens: 0,
        completion_tokens: 20,
    });
    state.push_reply(MockReply::Text {
        content: "<tool_call>\n{\"name\":\"submit_results\",\"arguments\":{\"results\":{\"module\":\"b\",\"passed\":true}}}\n</tool_call>".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 700,
        cached_tokens: 500,
        completion_tokens: 20,
    });

    let srv = start_mock_server(Arc::clone(&state)).await;
    let mut cfg = Config::default();
    cfg.planner.base_url = srv.base_url.clone();
    cfg.executor.base_url = srv.base_url.clone();
    cfg.swarm.max_concurrency = 2;
    cfg.swarm.cleanup_worktrees = true;

    let spec = SwarmSpec {
        base_ref: Some("HEAD".to_owned()),
        tasks: vec![
            SwarmTaskInput {
                id: "w1".to_owned(),
                prompt: "Audit module A".to_owned(),
                output_schema: json!({
                    "type": "object",
                    "required": ["module", "passed"],
                    "properties": {
                        "module": {"type": "string"},
                        "passed": {"type": "boolean"}
                    }
                }),
            },
            SwarmTaskInput {
                id: "w2".to_owned(),
                prompt: "Audit module B".to_owned(),
                output_schema: json!({
                    "type": "object",
                    "required": ["module", "passed"],
                    "properties": {
                        "module": {"type": "string"},
                        "passed": {"type": "boolean"}
                    }
                }),
            },
        ],
    };

    let approver = Arc::new(StaticTestApprover { allow_tier3: false });
    let coord = SwarmCoordinator::new(cfg, dir.path().to_path_buf(), approver);
    let report = coord.run_spec(spec, None).await.expect("swarm run");
    assert_eq!(report.workers.len(), 2);
    assert!(report.workers.iter().all(|w| w.final_phase == Phase::Done));
    assert!(report.workers.iter().all(|w| w.submitted_results.is_some()));
    // Both workers share identical Token-0 prefix hash!
    assert_eq!(
        report.workers[0].stats.prefix_sha256,
        report.workers[1].stats.prefix_sha256
    );
}

#[tokio::test]
async fn swarm_keeps_edited_worktrees_and_complete_results_after_provider_error() {
    let dir = tempdir().expect("tempdir");
    init_temp_git_repo(dir.path()).await;
    std::fs::write(dir.path().join(".gitignore"), "/.dubu-kimchi/\n").unwrap();
    git_output(dir.path(), &["add", ".gitignore"])
        .await
        .unwrap();
    git_output(dir.path(), &["commit", "-m", "chore: ignore session files"])
        .await
        .unwrap();

    let state = MockLlmState::new(32768);
    let tool = |name, arguments| MockReply::Text {
        content: format!(
            "<tool_call>{}</tool_call>",
            json!({"name": name, "arguments": arguments})
        ),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 200,
        cached_tokens: 0,
        completion_tokens: 20,
    };
    state.push_reply(tool(
        "fs_edit",
        json!({"path":"done.txt","strategy":"full_rewrite","content":"Completed work"}),
    ));
    state.push_reply(tool("submit_results", json!({"results":{"passed":true}})));
    state.push_reply(tool("fs_glob", json!({"pattern":"*"})));
    state.push_reply(tool(
        "fs_edit",
        json!({"path":"partial.txt","strategy":"full_rewrite","content":"Keep this partial work"}),
    ));
    state.push_reply(MockReply::Error(
        axum::http::StatusCode::TOO_MANY_REQUESTS,
        "Daily quota",
    ));
    state.push_reply(tool("submit_results", json!({"results":{"passed":true}})));

    let server = start_mock_server(Arc::clone(&state)).await;
    let mut cfg = Config::default();
    cfg.planner.base_url = server.base_url.clone();
    cfg.executor.base_url = server.base_url.clone();
    cfg.swarm.max_concurrency = 1;
    cfg.swarm.worker_tools = Some(vec!["fs_edit".to_owned()]);
    let tasks = ["completed", "interrupted", "last"]
        .into_iter()
        .map(|id| SwarmTaskInput {
            id: id.to_owned(),
            prompt: "Run the synthetic worker task.".to_owned(),
            output_schema: json!({
                "type": "object",
                "required": ["passed"],
                "properties": {"passed": {"type": "boolean"}}
            }),
        })
        .collect();

    let approver = Arc::new(StaticTestApprover { allow_tier3: false });
    let swarm = SwarmCoordinator::new(cfg, dir.path().to_path_buf(), approver);
    let report = swarm.run_tasks(tasks, None).await.expect("partial report");
    assert!(report.has_failures());
    assert_eq!(report.workers.len(), 3);
    let [completed, interrupted, last] = &report.workers[..] else {
        panic!("expected three ordered results");
    };
    assert_eq!(completed.final_phase, Phase::Done);
    assert_eq!(completed.submitted_results, Some(json!({"passed": true})));
    assert_eq!(
        std::fs::read_to_string(completed.worktree_path.join("done.txt")).unwrap(),
        "Completed work"
    );
    assert!(completed.diff_stat.contains("done.txt"));

    assert_eq!(interrupted.final_phase, Phase::Failed);
    assert!(interrupted.summary.contains("429"));
    assert!(interrupted.submitted_results.is_none());
    assert_eq!(
        std::fs::read_to_string(interrupted.worktree_path.join("partial.txt")).unwrap(),
        "Keep this partial work"
    );
    let trace_path = interrupted
        .worktree_path
        .join(".dubu-kimchi")
        .join("sessions")
        .join(format!("swarm-{}-interrupted", report.swarm_id))
        .join("trace.jsonl");
    let trace: Vec<TraceEntry> = std::fs::read_to_string(trace_path)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert!(trace.iter().any(|event| {
        event.event_type == "tool_result"
            && event.detail["tool"] == "fs_glob"
            && event.detail["is_error"] == true
    }));
    let end = trace.last().expect("failed worker completion");
    assert_eq!(end.event_type, "session_end");
    assert_eq!(end.phase, Phase::Failed);

    assert_eq!(last.final_phase, Phase::Done);
    assert!(
        !last.worktree_path.exists(),
        "clean worktree was not removed"
    );
    assert!(report.workers.iter().all(|worker| {
        !worker.stats.prefix_sha256.is_empty() && worker.stats.prefix_sha256 == report.prefix_sha256
    }));
    let requests = state.chat_requests();
    let prefix = requests[0]["messages"][0]["content"].as_str().unwrap();
    assert!(prefix.contains(r#""name":"fs_edit""#));
    assert!(prefix.contains(r#""name":"submit_results""#));
    assert!(!prefix.contains("fs_glob"));
    assert!(!prefix.contains("shell_exec"));
}

#[tokio::test]
async fn stage6_benchmark_alternates_profiles_and_computes_metrics() {
    let dir = tempdir().expect("tempdir");
    let repo_dir = dir.path().join("repo");
    std::fs::create_dir_all(&repo_dir).unwrap();
    init_temp_git_repo(&repo_dir).await;

    let state = MockLlmState::new(32768);
    // 2 tasks x 2 profiles = 4 runs x 2 turns (plan_submit + task_complete) = 8 replies
    for _ in 0..4 {
        state.push_reply(MockReply::Text {
            content: "<tool_call>\n{\"name\":\"plan_submit\",\"arguments\":{\"summary\":\"Bench plan\",\"steps\":[{\"title\":\"Complete\",\"status\":\"pending\"}]}}\n</tool_call>".to_owned(),
            reasoning: None,
            finish_reason: "stop".to_owned(),
            prompt_tokens: 800,
            cached_tokens: 0,
            completion_tokens: 20,
        });
        state.push_reply(MockReply::Text {
            content: "<tool_call>\n{\"name\":\"task_complete\",\"arguments\":{\"summary\":\"Bench done.\"}}\n</tool_call>".to_owned(),
            reasoning: None,
            finish_reason: "stop".to_owned(),
            prompt_tokens: 900,
            cached_tokens: 750,
            completion_tokens: 20,
        });
    }

    let srv = start_mock_server(Arc::clone(&state)).await;
    let p1_path = dir.path().join("p1.toml");
    let p2_path = dir.path().join("p2.toml");
    let cfg_body = format!(
        "topology = \"single_model_adaptive\"\npermission_mode = \"{}\"\n[planner]\nbackend = \"vllm\"\nbase_url = \"{}\"\nmodel = \"m1\"\n[executor]\nbackend = \"vllm\"\nbase_url = \"{}\"\nmodel = \"m1\"\n",
        match PermissionMode::HeadlessDenyTier3 {
            PermissionMode::HeadlessDenyTier3 => "headless_deny_tier3",
            _ => "workspace",
        },
        srv.base_url,
        srv.base_url
    );
    std::fs::write(&p1_path, &cfg_body).unwrap();
    std::fs::write(&p2_path, &cfg_body).unwrap();

    let suite = BenchSuite {
        tasks: vec![
            BenchTask {
                id: "t1".to_owned(),
                repo_path: repo_dir.clone(),
                commit_ref: Some("HEAD".to_owned()),
                prompt: "Task 1".to_owned(),
                verify_command: "echo ok".to_owned(),
            },
            BenchTask {
                id: "t2".to_owned(),
                repo_path: repo_dir,
                commit_ref: Some("HEAD".to_owned()),
                prompt: "Task 2".to_owned(),
                verify_command: "echo ok".to_owned(),
            },
        ],
        profiles: vec![
            BenchProfile {
                name: "single_adaptive".to_owned(),
                config_path: p1_path,
            },
            BenchProfile {
                name: "baseline".to_owned(),
                config_path: p2_path,
            },
        ],
    };

    let approver = Arc::new(StaticTestApprover { allow_tier3: false });
    let report = run_benchmark_suite(&suite, approver).await.expect("bench");
    assert_eq!(report.runs.len(), 4);
    // Task 0 runs single_adaptive then baseline; Task 1 alternates to baseline then single_adaptive
    assert_eq!(report.runs[0].profile, "single_adaptive");
    assert_eq!(report.runs[1].profile, "baseline");
    assert_eq!(report.runs[2].profile, "baseline");
    assert_eq!(report.runs[3].profile, "single_adaptive");
    assert!(report.runs.iter().all(|r| r.verify_passed));
    let md = report.to_markdown();
    assert!(md.contains("single_adaptive"));
    assert!(md.contains("baseline"));
}

#[tokio::test]
async fn openai_compat_retries_transient_429_and_fails_fast_on_daily_quota() {
    let dir = tempdir().expect("tempdir");
    init_temp_git_repo(dir.path()).await;

    let transient_state = MockLlmState::new(32768);
    transient_state.push_reply(MockReply::ErrorJson(
        axum::http::StatusCode::TOO_MANY_REQUESTS,
        json!({
            "error": {
                "code": 429,
                "metadata": {
                    "limit_source": "upstream_provider_shared_pool",
                    "retry_after_seconds": 60
                }
            }
        }),
    ));
    transient_state.push_reply(MockReply::Text {
        content: r#"<tool_call>{"name":"task_complete","arguments":{"summary":"Recovered after transient 429."}}</tool_call>"#.to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 200,
        cached_tokens: 0,
        completion_tokens: 15,
    });

    let srv_ok = start_mock_server(Arc::clone(&transient_state)).await;
    let mut cfg = Config::default();
    cfg.planner.backend = BackendKind::OpenAiCompat;
    cfg.planner.base_url = srv_ok.base_url.clone();
    cfg.planner.max_rate_limit_retries = 2;
    cfg.planner.max_retry_delay_secs = 0;
    cfg.executor = cfg.planner.clone();

    let mut orch = Orchestrator::create(
        cfg,
        dir.path(),
        Arc::new(StaticTestApprover { allow_tier3: false }),
        OrchestratorOptions {
            start_phase: Phase::Exec,
            stream: false,
            ..OrchestratorOptions::default()
        },
    )
    .await
    .unwrap();
    let outcome = orch
        .run_task("Complete after transient 429", None)
        .await
        .unwrap();
    assert_eq!(outcome.final_phase, Phase::Done);
    assert_eq!(transient_state.chat_requests().len(), 2);

    let daily_state = MockLlmState::new(32768);
    daily_state.push_reply(MockReply::ErrorJson(
        axum::http::StatusCode::TOO_MANY_REQUESTS,
        json!({
            "error": {
                "message": "Rate limit exceeded: free-models-per-day",
                "code": 429,
                "metadata": {
                    "limit_source": "openrouter_free_tier_daily"
                }
            }
        }),
    ));
    daily_state.push_reply(MockReply::Text {
        content: r#"<tool_call>{"name":"task_complete","arguments":{"summary":"Should not be reached."}}</tool_call>"#.to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 200,
        cached_tokens: 0,
        completion_tokens: 15,
    });

    let srv_daily = start_mock_server(Arc::clone(&daily_state)).await;
    let mut daily_cfg = Config::default();
    daily_cfg.planner.backend = BackendKind::OpenAiCompat;
    daily_cfg.planner.base_url = srv_daily.base_url.clone();
    daily_cfg.planner.max_rate_limit_retries = 2;
    daily_cfg.planner.max_retry_delay_secs = 0;
    daily_cfg.executor = daily_cfg.planner.clone();

    let mut daily_orch = Orchestrator::create(
        daily_cfg,
        dir.path(),
        Arc::new(StaticTestApprover { allow_tier3: false }),
        OrchestratorOptions {
            start_phase: Phase::Exec,
            stream: false,
            ..OrchestratorOptions::default()
        },
    )
    .await
    .unwrap();
    let err = daily_orch
        .run_task("Should fail fast on daily limit", None)
        .await
        .expect_err("daily quota 429 must fail fast");
    assert!(err.to_string().contains("429"));
    assert_eq!(daily_state.chat_requests().len(), 1);
}

#[tokio::test]
async fn openai_compat_native_tools_sends_tools_schema_and_executes_native_calls() {
    let dir = tempdir().expect("tempdir");
    init_temp_git_repo(dir.path()).await;

    let state = MockLlmState::new(32768);
    state.push_reply(MockReply::Json(json!({
        "choices": [{
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_native_edit",
                    "type": "function",
                    "function": {
                        "name": "fs_edit",
                        "arguments": r#"{"path":"note.txt","strategy":"full_rewrite","content":"hello native\n"}"#
                    }
                }]
            }
        }]
    })));
    state.push_reply(MockReply::Json(json!({
        "choices": [{
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_native_done",
                    "type": "function",
                    "function": {
                        "name": "task_complete",
                        "arguments": r#"{"summary":"Wrote note.txt via native tool call."}"#
                    }
                }]
            }
        }]
    })));

    let srv = start_mock_server(Arc::clone(&state)).await;
    let mut cfg = Config::default();
    cfg.planner.backend = BackendKind::OpenAiCompat;
    cfg.planner.base_url = srv.base_url.clone();
    cfg.planner.native_tools = true;
    cfg.executor = cfg.planner.clone();

    let mut orch = Orchestrator::create(
        cfg,
        dir.path(),
        Arc::new(StaticTestApprover { allow_tier3: false }),
        OrchestratorOptions {
            start_phase: Phase::Exec,
            stream: false,
            ..OrchestratorOptions::default()
        },
    )
    .await
    .unwrap();
    let outcome = orch.run_task("Write note.txt", None).await.unwrap();
    assert_eq!(outcome.final_phase, Phase::Done);
    assert_eq!(
        std::fs::read_to_string(dir.path().join("note.txt")).unwrap(),
        "hello native\n"
    );

    let reqs = state.chat_requests();
    let tools = reqs[0]["tools"].as_array().expect("native tools array");
    assert!(tools.iter().any(|t| t["function"]["name"] == "fs_edit"));
    assert!(
        tools
            .iter()
            .any(|t| t["function"]["name"] == "task_complete")
    );
}

#[tokio::test]
async fn empty_length_turn_warns_about_reasoning_budget_before_recovery() {
    let dir = tempdir().expect("tempdir");
    init_temp_git_repo(dir.path()).await;

    let state = MockLlmState::new(32768);
    state.push_reply(MockReply::Text {
        content: String::new(),
        reasoning: Some(
            "Very long internal reasoning that consumed all output tokens...".to_owned(),
        ),
        finish_reason: "length".to_owned(),
        prompt_tokens: 400,
        cached_tokens: 0,
        completion_tokens: 4096,
    });
    state.push_reply(MockReply::Text {
        content: r#"<tool_call>{"name":"task_complete","arguments":{"summary":"Recovered concisely."}}</tool_call>"#.to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 500,
        cached_tokens: 300,
        completion_tokens: 20,
    });

    let srv = start_mock_server(Arc::clone(&state)).await;
    let mut cfg = Config::default();
    cfg.planner.backend = BackendKind::OpenAiCompat;
    cfg.planner.base_url = srv.base_url.clone();
    cfg.executor = cfg.planner.clone();
    cfg.context_budget.max_turns = 4;

    let mut orch = Orchestrator::create(
        cfg,
        dir.path(),
        Arc::new(StaticTestApprover { allow_tier3: false }),
        OrchestratorOptions {
            start_phase: Phase::Exec,
            stream: false,
            ..OrchestratorOptions::default()
        },
    )
    .await
    .unwrap();
    let outcome = orch.run_task("Finish cleanly", None).await.unwrap();
    assert_eq!(outcome.final_phase, Phase::Done);
    assert_eq!(outcome.stats.empty_turns, 1);

    let reqs = state.chat_requests();
    assert_eq!(reqs.len(), 2);
    let second_msgs = reqs[1]["messages"].as_array().unwrap();
    assert!(second_msgs.iter().any(|m| {
        m["role"] == "user"
            && m["content"]
                .as_str()
                .is_some_and(|c| c.contains("exhausted the output token limit during reasoning"))
    }));
}

#[tokio::test]
async fn orchestrator_executes_flint_arg_key_tool_calls() {
    let dir = tempdir().expect("tempdir");
    init_temp_git_repo(dir.path()).await;

    let state = MockLlmState::new(32768);
    state.push_reply(MockReply::Text {
        content: r#"<tool_call>fs_edit<arg_key>arguments</arg_key><arg_value>{"path":"flint.txt","strategy":"full_rewrite","content":"from flint\n"}</arg_value></tool_call>"#.to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 300,
        cached_tokens: 0,
        completion_tokens: 25,
    });
    state.push_reply(MockReply::Text {
        content: "<tool_call>task_complete<arg_key>summary</arg_key><arg_value>Flint done</arg_value></tool_call>".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 350,
        cached_tokens: 250,
        completion_tokens: 15,
    });

    let srv = start_mock_server(Arc::clone(&state)).await;
    let mut cfg = Config::default();
    cfg.planner.backend = BackendKind::OpenAiCompat;
    cfg.planner.base_url = srv.base_url.clone();
    cfg.executor = cfg.planner.clone();

    let mut orch = Orchestrator::create(
        cfg,
        dir.path(),
        Arc::new(StaticTestApprover { allow_tier3: false }),
        OrchestratorOptions {
            start_phase: Phase::Exec,
            stream: false,
            ..OrchestratorOptions::default()
        },
    )
    .await
    .unwrap();
    let outcome = orch.run_task("Write flint.txt", None).await.unwrap();
    assert_eq!(outcome.final_phase, Phase::Done);
    assert_eq!(
        std::fs::read_to_string(dir.path().join("flint.txt")).unwrap(),
        "from flint\n"
    );
}
