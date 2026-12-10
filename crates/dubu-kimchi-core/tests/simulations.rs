mod common;

use std::path::Path;
use std::sync::Arc;

use common::{MockLlmState, MockReply, start_mock_server};
use dubu_kimchi_core::config::{
    BackendKind, Config, ContextBudget, EgressPolicy, EndpointSpec, ServingTopology,
    SleepModeConfig, ThinkingEffort,
};
use dubu_kimchi_core::context::epoch::{ContextManager, RuntimeStateTail};
use dubu_kimchi_core::context::prefix::FrozenPrefix;
use dubu_kimchi_core::llm::client::{ChatRequest, LlmClient};
use dubu_kimchi_core::llm::parser::parse_assistant_turn;
use dubu_kimchi_core::orchestrator::state::{Orchestrator, OrchestratorOptions};
use dubu_kimchi_core::orchestrator::swarm::{SwarmCoordinator, SwarmSpec};
use dubu_kimchi_core::runtime::artifacts::ArtifactStore;
use dubu_kimchi_core::runtime::interaction::HeadlessInteraction;
use dubu_kimchi_core::runtime::messaging::MessageHub;
use dubu_kimchi_core::runtime::subagents::SubagentManager;
use dubu_kimchi_core::runtime::tasks::TaskManager;
use dubu_kimchi_core::sandbox::egress::EgressProxy;
use dubu_kimchi_core::sandbox::os::SandboxedRunner;
use dubu_kimchi_core::sandbox::policy::StaticTestApprover;
use dubu_kimchi_core::tools::git::git_output;
use dubu_kimchi_core::tools::hashline::{apply_block_edit, line_hash4};
use dubu_kimchi_core::tools::outline::extract_outline;
use dubu_kimchi_core::tools::registry::{SwarmTaskInput, ToolExecutor, builtin_tool_specs};
use dubu_kimchi_core::tools::skills::SkillCatalog;
use dubu_kimchi_core::types::{ChatMessage, Phase, ToolInvocation};
use serde_json::json;
use tempfile::tempdir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

async fn init_temp_git_repo(dir: &Path) {
    git_output(dir, &["init", "-b", "main"]).await.unwrap();
    git_output(dir, &["config", "user.email", "sim@dubu-kimchi.local"])
        .await
        .unwrap();
    git_output(dir, &["config", "user.name", "Dubu Kimchi Sim"])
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
async fn sim_sse_utf8_multibyte_chunk_splitting() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");

    let sse_payload = concat!(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"두부김치 🦀\"}}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":8}}\n\n",
        "data: [DONE]\n\n"
    );

    // Split inside the 3-byte UTF-8 sequence of '두' and the 4-byte emoji '🦀'.
    let raw_bytes = sse_payload.as_bytes().to_vec();
    let split1 = sse_payload.find("두부김치").expect("marker") + 1;
    let split2 = sse_payload.find('🦀').expect("emoji") + 2;

    tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.expect("accept");
        let mut req_buf = [0u8; 4096];
        let _ = sock.read(&mut req_buf).await;

        let part1 = &raw_bytes[..split1];
        let part2 = &raw_bytes[split1..split2];
        let part3 = &raw_bytes[split2..];

        let resp_head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
        sock.write_all(resp_head.as_bytes()).await.unwrap();
        for part in [part1, part2, part3] {
            let chunk_hdr = format!("{:x}\r\n", part.len());
            sock.write_all(chunk_hdr.as_bytes()).await.unwrap();
            sock.write_all(part).await.unwrap();
            sock.write_all(b"\r\n").await.unwrap();
            sock.flush().await.unwrap();
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        sock.write_all(b"0\r\n\r\n").await.unwrap();
        let _ = sock.shutdown().await;
    });

    let client = LlmClient::new();
    let endpoint = EndpointSpec {
        backend: BackendKind::OpenAiCompat,
        base_url: format!("http://{addr}"),
        model: "sim-utf8".to_owned(),
        ..EndpointSpec::default()
    };
    let budget = ContextBudget::default();
    let msgs = vec![ChatMessage::user("say hello")];

    let resp = client
        .chat_completion(
            ChatRequest {
                endpoint: &endpoint,
                messages: &msgs,
                allowed_tools: &[],
                budget: &budget,
                estimated_prompt_tokens: 100,
                stream: true,
                thinking_override: None,
            },
            None,
        )
        .await
        .expect("sse completion");

    assert_eq!(resp.parsed.content, "두부김치 🦀");
    assert!(!resp.parsed.content.contains('\u{FFFD}'));
    assert_eq!(resp.finish_reason.as_deref(), Some("stop"));
}

#[tokio::test]
async fn sim_think_and_tool_call_nesting_isolation() {
    // 1) Illustrative <tool_call> inside <think> must NOT be executed; real <tool_call> containing
    //    literal "<think>" text in its payload must remain completely intact.
    let raw = concat!(
        "<think>Consider calling <tool_call>{\"name\":\"shell_exec\",\"arguments\":{\"command\":\"rm -rf /\"}}</tool_call> — wait, no, use fs_edit cleanly.</think>",
        "Applying edit.\n",
        "<tool_call>\n{\"name\":\"fs_edit\",\"arguments\":{\"path\":\"lib.rs\",\"edits\":[{\"op\":\"replace_range\",\"start_anchor\":\"2:aaaa\",\"end_anchor\":\"2:aaaa\",\"new_lines\":[\"    // note <think>preserved</think>\"]}]}}\n</tool_call>"
    );
    let parsed = parse_assistant_turn(raw, None, &[], Some("stop"));
    assert!(!parsed.truncated_tool_call);
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].name, "fs_edit");
    assert!(
        parsed
            .thinking
            .as_deref()
            .unwrap_or_default()
            .contains("rm -rf")
    );
    let new_line = parsed.tool_calls[0].arguments["edits"][0]["new_lines"][0]
        .as_str()
        .unwrap();
    assert_eq!(new_line, "    // note <think>preserved</think>");

    // 2) End-to-end orchestrator run applying literal <think> inside a file edit.
    let dir = tempdir().expect("tempdir");
    init_temp_git_repo(dir.path()).await;
    let state = MockLlmState::new(32768);
    let l2_hash = line_hash4("    1");

    state.push_reply(MockReply::Text {
        content: "<tool_call>\n{\"name\":\"plan_submit\",\"arguments\":{\"summary\":\"Add comment\",\"steps\":[{\"title\":\"Edit lib.rs\",\"status\":\"pending\"}]}}\n</tool_call>".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 500,
        cached_tokens: 0,
        completion_tokens: 20,
    });
    state.push_reply(MockReply::Text {
        content: format!(
            "<think>Ignore fake <tool_call>{{\"name\":\"task_complete\",\"arguments\":{{}}}}</tool_call></think><tool_call>\n{{\"name\":\"fs_edit\",\"arguments\":{{\"path\":\"lib.rs\",\"edits\":[{{\"op\":\"replace_range\",\"start_anchor\":\"2:{l2_hash}\",\"end_anchor\":\"2:{l2_hash}\",\"new_lines\":[\"    // <think>literal</think>\",\"    42\"]}}]}}}}\n</tool_call>"
        ),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 600,
        cached_tokens: 400,
        completion_tokens: 30,
    });
    state.push_reply(MockReply::Text {
        content: "<tool_call>\n{\"name\":\"task_complete\",\"arguments\":{\"summary\":\"Done.\"}}\n</tool_call>".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 700,
        cached_tokens: 550,
        completion_tokens: 15,
    });

    let srv = start_mock_server(Arc::clone(&state)).await;
    let mut cfg = Config::default();
    cfg.planner.base_url = srv.base_url.clone();
    cfg.executor.base_url = srv.base_url.clone();

    let mut orch = Orchestrator::create(
        cfg,
        dir.path(),
        Arc::new(StaticTestApprover { allow_tier3: false }),
        OrchestratorOptions {
            stream: false,
            ..OrchestratorOptions::default()
        },
    )
    .await
    .expect("create");
    let out = orch.run_task("Update lib.rs", None).await.expect("run");
    assert_eq!(out.final_phase, Phase::Done);

    let updated = std::fs::read_to_string(dir.path().join("lib.rs")).unwrap();
    assert!(updated.contains("// <think>literal</think>"));
    assert!(updated.contains("    42"));
}

#[test]
fn sim_epoch_compaction_no_thrashing_when_saturated() {
    let dir = tempdir().expect("tempdir");
    let prefix = FrozenPrefix::build(&[], &[]);
    let prefix_sha = prefix.sha256.clone();

    // Window M=4, threshold=100 tokens.
    let mut ctx = ContextManager::new(prefix, 4, 100, dir.path().join("obs"));
    let tail = RuntimeStateTail {
        phase: Phase::Exec,
        repo_root: dir.path().to_path_buf(),
        worktree_path: dir.path().to_path_buf(),
        git_branch: "main".to_owned(),
        dirty_files: Vec::new(),
        pinned_rules: String::new(),
        todo_markdown: String::new(),
        allowed_tool_names: vec!["fs_read".to_owned()],
        focus: None,
        steps: Vec::new(),
        active_background_tasks: 0,
        active_subagents: 0,
    };

    // Add 1 large observation older than M, plus 4 large trailing turns inside window M=4.
    ctx.append_user("Goal");
    ctx.append_tool_observation(
        "c1",
        "fs_read",
        Some("a.rs".to_owned()),
        "A".repeat(400),
        false,
    );
    ctx.append_assistant("Working...");
    ctx.append_tool_observation(
        "c2",
        "fs_read",
        Some("b.rs".to_owned()),
        "B".repeat(600),
        false,
    );
    ctx.append_assistant("Still working...");
    ctx.append_tool_observation(
        "c3",
        "fs_read",
        Some("c.rs".to_owned()),
        "C".repeat(600),
        false,
    );

    // First compaction masks c1 (index 1).
    let first = ctx.maybe_compact(&tail).expect("first compaction");
    assert_eq!(first.epoch, 1);
    assert_eq!(first.masked_turns, 1);
    let turns_after_first = ctx.turns().len();

    // Subsequent turns where estimated_tokens stays well above 100, but no maskable turns exist
    // before the trailing window, must NOT increment epoch or append duplicate tails.
    for _ in 0..5 {
        assert!(ctx.maybe_compact(&tail).is_none());
    }
    assert_eq!(ctx.epoch, 1);
    assert_eq!(ctx.turns().len(), turns_after_first);
    assert_eq!(ctx.prefix.sha256, prefix_sha);
    ctx.prefix.verify_invariant().expect("prefix invariant");
}

#[tokio::test]
async fn sim_phase_boundary_drops_piggybacked_exec_tool_in_plan() {
    let dir = tempdir().expect("tempdir");
    init_temp_git_repo(dir.path()).await;

    let state = MockLlmState::new(32768);
    let l2_hash = line_hash4("    1");

    // Turn 1 (PLAN): model tries to piggyback `fs_edit` right after `exit_plan_mode` in the same turn.
    state.push_reply(MockReply::Text {
        content: format!(
            "<tool_call>\n{{\"name\":\"exit_plan_mode\",\"arguments\":{{\"plan\":\"Ready\",\"steps\":[{{\"title\":\"Edit\",\"status\":\"pending\"}}]}}}}\n</tool_call>\n<tool_call>\n{{\"name\":\"fs_edit\",\"arguments\":{{\"path\":\"lib.rs\",\"edits\":[{{\"op\":\"replace_range\",\"start_anchor\":\"2:{l2_hash}\",\"end_anchor\":\"2:{l2_hash}\",\"new_lines\":[\"    999\"]}}]}}}}\n</tool_call>"
        ),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 600,
        cached_tokens: 0,
        completion_tokens: 40,
    });
    // Turn 2 (EXEC): if Turn 1 broke cleanly after exit_plan_mode, lib.rs is still `    1` and Turn 2 completes cleanly.
    state.push_reply(MockReply::Text {
        content: "<tool_call>\n{\"name\":\"task_complete\",\"arguments\":{\"summary\":\"Verified no premature edit.\"}}\n</tool_call>".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 800,
        cached_tokens: 500,
        completion_tokens: 20,
    });

    let srv = start_mock_server(Arc::clone(&state)).await;
    let mut cfg = Config::default();
    cfg.planner.base_url = srv.base_url.clone();
    cfg.executor.base_url = srv.base_url.clone();

    let mut orch = Orchestrator::create(
        cfg,
        dir.path(),
        Arc::new(StaticTestApprover { allow_tier3: false }),
        OrchestratorOptions {
            stream: false,
            ..OrchestratorOptions::default()
        },
    )
    .await
    .expect("create");

    let out = orch
        .run_task("Plan only before edit", None)
        .await
        .expect("run");
    assert_eq!(out.final_phase, Phase::Done);
    assert_eq!(out.stats.edit_attempts, 0);

    let lib_content = std::fs::read_to_string(dir.path().join("lib.rs")).unwrap();
    assert!(
        lib_content.contains("    1\n"),
        "piggybacked fs_edit must NOT run on the PLAN->EXEC transition turn"
    );
}

#[test]
fn sim_block_edit_disambiguates_duplicate_symbol_names() {
    let dir = tempdir().expect("tempdir");
    let file_path = dir.path().join("multi_impl.rs");
    let src = concat!(
        "struct Alpha;\n",
        "impl Alpha {\n",
        "    pub fn new() -> Self {\n",
        "        Self\n",
        "    }\n",
        "}\n",
        "\n",
        "struct Beta {\n",
        "    v: i32,\n",
        "}\n",
        "impl Beta {\n",
        "    pub fn new() -> Self {\n",
        "        Self { v: 1 }\n",
        "    }\n",
        "}\n",
    );
    std::fs::write(&file_path, src).unwrap();

    let outline = extract_outline(&file_path, src);
    let news: Vec<_> = outline.iter().filter(|s| s.name == "new").collect();
    assert_eq!(news.len(), 2);
    assert_ne!(news[0].block_hash, news[1].block_hash);

    // Target the SECOND `new()` using its exact block hash.
    let outcome = apply_block_edit(
        &file_path,
        "new",
        &news[1].block_hash,
        "    pub fn new() -> Self {\n        Self { v: 42 }\n    }",
    )
    .expect("second impl new() should be disambiguated by block_hash");

    assert_eq!(outcome.strategy, "block_edit");
    let updated = std::fs::read_to_string(&file_path).unwrap();
    assert!(updated.contains("impl Alpha {\n    pub fn new() -> Self {\n        Self\n    }\n}"));
    assert!(updated.contains("Self { v: 42 }"));
}

#[tokio::test]
async fn sim_egress_proxy_preserves_post_body_and_blocks_disallowed() {
    let echo_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let echo_addr = echo_listener.local_addr().expect("addr");

    tokio::spawn(async move {
        if let Ok((mut sock, _)) = echo_listener.accept().await {
            let mut received = Vec::new();
            let mut buf = [0u8; 2048];
            while let Ok(n) = sock.read(&mut buf).await {
                if n == 0 {
                    break;
                }
                received.extend_from_slice(&buf[..n]);
                if let Some(hdr_end) = received.windows(4).position(|w| w == b"\r\n\r\n") {
                    let body_start = hdr_end + 4;
                    let hdr_str = String::from_utf8_lossy(&received[..hdr_end]);
                    let content_len = hdr_str
                        .lines()
                        .find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            if k.trim().eq_ignore_ascii_case("content-length") {
                                v.trim().parse::<usize>().ok()
                            } else {
                                None
                            }
                        })
                        .unwrap_or(0);
                    if received.len() >= body_start + content_len {
                        let body = &received[body_start..body_start + content_len];
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = sock.write_all(resp.as_bytes()).await;
                        let _ = sock.write_all(body).await;
                        let _ = sock.shutdown().await;
                        break;
                    }
                }
            }
        }
    });

    let proxy = EgressProxy::start(EgressPolicy {
        allowlist_hosts: Vec::new(),
        allow_localhost: true,
    })
    .await
    .expect("start proxy");
    let proxy_addr = proxy
        .proxy_url()
        .strip_prefix("http://")
        .unwrap()
        .to_owned();

    // 1) Allowed localhost POST sent in a single write (headers + JSON body together).
    let mut stream = tokio::net::TcpStream::connect(&proxy_addr)
        .await
        .expect("connect proxy");
    let json_body = r#"{"tool":"dubu-kimchi","ok":true}"#;
    let req = format!(
        "POST http://{echo_addr}/echo HTTP/1.1\r\nHost: {echo_addr}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{json_body}",
        json_body.len()
    );
    stream.write_all(req.as_bytes()).await.unwrap();
    stream.flush().await.unwrap();

    let mut resp_bytes = Vec::new();
    stream.read_to_end(&mut resp_bytes).await.unwrap();
    let resp_str = String::from_utf8_lossy(&resp_bytes);
    assert!(resp_str.contains("200 OK"), "got: {resp_str}");
    assert!(
        resp_str.ends_with(json_body),
        "expected preserved POST body `{json_body}`, got: {resp_str}"
    );

    // 2) Disallowed external host returns 403 and increments blocked_count.
    let mut blocked_stream = tokio::net::TcpStream::connect(&proxy_addr)
        .await
        .expect("connect proxy");
    blocked_stream
        .write_all(b"GET /secret HTTP/1.1\r\nHost: evil.example.com\r\nConnection: close\r\n\r\n")
        .await
        .unwrap();
    let mut blocked_resp = Vec::new();
    blocked_stream.read_to_end(&mut blocked_resp).await.unwrap();
    let blocked_str = String::from_utf8_lossy(&blocked_resp);
    assert!(blocked_str.contains("403 Forbidden"), "got: {blocked_str}");
    assert_eq!(proxy.blocked_count(), 1);
}

#[tokio::test]
async fn sim_swarm_dedicated_endpoint_and_llamacpp_thinking_effort() {
    let dir = tempdir().expect("tempdir");
    init_temp_git_repo(dir.path()).await;

    let planner_state = MockLlmState::new(32768);
    let exec_state = MockLlmState::new(32768);
    let swarm_state = MockLlmState::new(32768);

    // Planner (LlamaCpp) emits plan_submit; note we also test thinking_effort payload forwarding.
    planner_state.push_reply(MockReply::Text {
        content: "<tool_call>\n{\"name\":\"plan_submit\",\"arguments\":{\"summary\":\"Check\",\"steps\":[{\"title\":\"Done\",\"status\":\"pending\"}]}}\n</tool_call>".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 400,
        cached_tokens: 0,
        completion_tokens: 20,
    });
    // Executor (Dubu) receives control after plan_submit and completes.
    exec_state.push_reply(MockReply::Text {
        content: "<tool_call>\n{\"name\":\"task_complete\",\"arguments\":{\"summary\":\"Main done.\"}}\n</tool_call>".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 500,
        cached_tokens: 0,
        completion_tokens: 15,
    });

    // Dedicated swarm server handles all 3 parallel workers.
    for idx in 1..=3 {
        swarm_state.push_reply(MockReply::Text {
            content: format!(
                "<tool_call>\n{{\"name\":\"submit_results\",\"arguments\":{{\"results\":{{\"worker\":{idx},\"ok\":true}}}}}}\n</tool_call>"
            ),
            reasoning: None,
            finish_reason: "stop".to_owned(),
            prompt_tokens: 600,
            cached_tokens: 400,
            completion_tokens: 20,
        });
    }

    let planner_srv = start_mock_server(Arc::clone(&planner_state)).await;
    let exec_srv = start_mock_server(Arc::clone(&exec_state)).await;
    let swarm_srv = start_mock_server(Arc::clone(&swarm_state)).await;

    let mut cfg = Config {
        topology: ServingTopology::SleepSwappedDual,
        sleep_mode: SleepModeConfig::VllmSleep { level: 1 },
        ..Config::default()
    };
    cfg.planner = EndpointSpec {
        backend: BackendKind::LlamaCpp,
        base_url: planner_srv.base_url.clone(),
        model: "Qwen3.8-Flash-Next".to_owned(),
        thinking_effort: ThinkingEffort::High,
        ..EndpointSpec::default()
    };
    cfg.executor = EndpointSpec {
        backend: BackendKind::Dubu,
        base_url: exec_srv.base_url.clone(),
        model: "Qwen4-35B-A3B".to_owned(),
        thinking_effort: ThinkingEffort::Low,
        ..EndpointSpec::default()
    };
    cfg.swarm.max_concurrency = 3;
    cfg.swarm.endpoint = Some(EndpointSpec {
        backend: BackendKind::Dubu,
        base_url: swarm_srv.base_url.clone(),
        model: "Qwen4-35B-A3B-Swarm".to_owned(),
        thinking_effort: ThinkingEffort::Off,
        ..EndpointSpec::default()
    });

    // 1) Verify LlamaCpp & Dubu thinking_effort forwarding via main orchestrator.
    let mut orch = Orchestrator::create(
        cfg.clone(),
        dir.path(),
        Arc::new(StaticTestApprover { allow_tier3: false }),
        OrchestratorOptions {
            stream: false,
            ..OrchestratorOptions::default()
        },
    )
    .await
    .expect("create orch");
    let orch_out = orch.run_task("Verify endpoints", None).await.expect("run");
    assert_eq!(orch_out.final_phase, Phase::Done);

    let p_reqs = planner_state.chat_requests();
    assert_eq!(p_reqs.len(), 1);
    assert_eq!(p_reqs[0]["chat_template_kwargs"]["enable_thinking"], true);
    assert_eq!(p_reqs[0]["reasoning_effort"], "high");

    let e_reqs = exec_state.chat_requests();
    assert_eq!(e_reqs.len(), 1);
    assert_eq!(e_reqs[0]["chat_template_kwargs"]["enable_thinking"], true);
    assert_eq!(e_reqs[0]["reasoning_effort"], "low");

    // 2) Dispatch 3 parallel swarm workers and verify they ONLY hit swarm_srv, with zero sleep/unload calls.
    let spec = SwarmSpec {
        base_ref: Some("HEAD".to_owned()),
        tasks: (1..=3)
            .map(|idx| SwarmTaskInput {
                id: format!("t{idx}"),
                prompt: format!("Check {idx}"),
                output_schema: json!({
                    "type": "object",
                    "required": ["worker", "ok"],
                    "properties": {
                        "worker": {"type": "integer"},
                        "ok": {"type": "boolean"}
                    }
                }),
            })
            .collect(),
    };

    let coord = SwarmCoordinator::new(
        cfg,
        dir.path().to_path_buf(),
        Arc::new(StaticTestApprover { allow_tier3: false }),
    );
    let report = coord.run_spec(spec, None).await.expect("swarm");
    assert_eq!(report.workers.len(), 3);
    assert!(report.workers.iter().all(|w| w.final_phase == Phase::Done));

    let s_reqs = swarm_state.chat_requests();
    assert_eq!(s_reqs.len(), 3);
    for req in &s_reqs {
        assert_eq!(req["model"], "Qwen4-35B-A3B-Swarm");
        assert_eq!(req["chat_template_kwargs"]["enable_thinking"], false);
        assert_eq!(req["reasoning_effort"], "off");
    }
    assert_eq!(planner_state.chat_requests().len(), 1);
    assert_eq!(exec_state.chat_requests().len(), 1);
    assert!(swarm_state.sleep_calls.lock().unwrap().is_empty());
    assert!(swarm_state.dubu_unloads.lock().unwrap().is_empty());
    let base_sha = &report.workers[0].stats.prefix_sha256;
    assert!(
        report
            .workers
            .iter()
            .all(|w| &w.stats.prefix_sha256 == base_sha)
    );
}

#[tokio::test]
async fn sim_adversarial_local_llm_stall_storm_recovery() {
    let dir = tempdir().expect("tempdir");
    init_temp_git_repo(dir.path()).await;
    let l2_hash = line_hash4("    1");

    let state = MockLlmState::new(32768);
    // Turn 1 (PLAN): submits plan
    state.push_reply(MockReply::Text {
        content: "<tool_call>\n{\"name\":\"plan_submit\",\"arguments\":{\"summary\":\"Initial plan\",\"steps\":[{\"title\":\"Edit\",\"status\":\"pending\"}]}}\n</tool_call>".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 500,
        cached_tokens: 0,
        completion_tokens: 20,
    });
    // Turn 2 (EXEC): empty reasoning-only turn
    state.push_reply(MockReply::Text {
        content: "<think>thinking endlessly with no output</think>   ".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 600,
        cached_tokens: 400,
        completion_tokens: 15,
    });
    // Turn 3 (EXEC): severed tool call due to output token truncation
    state.push_reply(MockReply::Text {
        content: "<tool_call>\n{\"name\":\"fs_edit\",\"arguments\":{\"path\":\"lib.rs\"".to_owned(),
        reasoning: None,
        finish_reason: "length".to_owned(),
        prompt_tokens: 700,
        cached_tokens: 450,
        completion_tokens: 20,
    });
    // Consecutive empty/truncated turns reached threshold=2 -> escalates to RECOVER!
    // Turn 4 (RECOVER): planner re-submits plan -> EXEC
    state.push_reply(MockReply::Text {
        content: "<tool_call>\n{\"name\":\"plan_submit\",\"arguments\":{\"summary\":\"Recovered plan\",\"steps\":[{\"title\":\"Small edit\",\"status\":\"pending\"}]}}\n</tool_call>".to_owned(),
        reasoning: Some("Recovering from stalls".to_owned()),
        finish_reason: "stop".to_owned(),
        prompt_tokens: 800,
        cached_tokens: 500,
        completion_tokens: 25,
    });
    // Turn 5 (EXEC): valid edit
    state.push_reply(MockReply::Text {
        content: format!(
            "<tool_call>\n{{\"name\":\"fs_edit\",\"arguments\":{{\"path\":\"lib.rs\",\"edits\":[{{\"op\":\"replace_range\",\"start_anchor\":\"2:{l2_hash}\",\"end_anchor\":\"2:{l2_hash}\",\"new_lines\":[\"    77\"]}}]}}}}\n</tool_call>"
        ),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 900,
        cached_tokens: 650,
        completion_tokens: 30,
    });
    // Turn 6 (EXEC): complete
    state.push_reply(MockReply::Text {
        content: "<tool_call>\n{\"name\":\"task_complete\",\"arguments\":{\"summary\":\"Recovered from stall storm.\"}}\n</tool_call>".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 1000,
        cached_tokens: 800,
        completion_tokens: 20,
    });

    let srv = start_mock_server(Arc::clone(&state)).await;
    let mut cfg = Config::default();
    cfg.planner.base_url = srv.base_url.clone();
    cfg.executor.base_url = srv.base_url.clone();
    cfg.escalation.max_empty_turns = 2;

    let mut orch = Orchestrator::create(
        cfg,
        dir.path(),
        Arc::new(StaticTestApprover { allow_tier3: false }),
        OrchestratorOptions {
            stream: false,
            ..OrchestratorOptions::default()
        },
    )
    .await
    .expect("create");
    let out = orch.run_task("Survive stalls", None).await.expect("run");

    assert_eq!(out.final_phase, Phase::Done);
    assert_eq!(out.stats.empty_turns, 1);
    assert_eq!(out.stats.truncated_tool_calls, 1);
    assert_eq!(out.stats.recoveries, 1);
    assert!(
        std::fs::read_to_string(dir.path().join("lib.rs"))
            .unwrap()
            .contains("    77\n")
    );
    // Verify no empty assistant messages were sent downstream to strict backends.
    let last_req = state.chat_requests().pop().unwrap();
    let messages = last_req["messages"].as_array().unwrap();
    for msg in messages {
        if msg["role"] == "assistant" {
            assert!(
                !msg["content"].as_str().unwrap().trim().is_empty(),
                "assistant message must never be empty"
            );
        }
    }
}

#[test]
fn sim_compact_strips_old_thinking_collapses_tails_and_dedupes_reads() {
    let dir = tempdir().expect("tempdir");
    let prefix = FrozenPrefix::build(&[], &[]);
    let prefix_sha = prefix.sha256.clone();

    let mut ctx = ContextManager::new(prefix, 2, 150, dir.path().join("obs"))
        .with_compaction_options(2, true);

    let mut tail = RuntimeStateTail {
        phase: Phase::Exec,
        repo_root: dir.path().to_path_buf(),
        worktree_path: dir.path().to_path_buf(),
        git_branch: "main".to_owned(),
        dirty_files: Vec::new(),
        pinned_rules: "Never add C deps.".to_owned(),
        todo_markdown: "- [ ] 1. Task".to_owned(),
        allowed_tool_names: vec!["fs_read".to_owned()],
        focus: Some("step1".to_owned()),
        steps: Vec::new(),
        active_background_tasks: 0,
        active_subagents: 0,
    };

    ctx.append_user("Refactor lib.rs");
    ctx.ensure_state_tail(&tail);
    ctx.append_assistant(format!(
        "<think>{}</think><tool_call>\n{{\"name\":\"fs_read\",\"arguments\":{{\"path\":\"lib.rs\",\"note\":\"<think>keep</think>\"}}}}\n</tool_call>",
        "reasoning ".repeat(60)
    ));
    ctx.append_tool_observation(
        "c1",
        "fs_read",
        Some("lib.rs:1-40".to_owned()),
        "old file line\n".repeat(40),
        false,
    );

    tail.focus = Some("step2".to_owned());
    ctx.ensure_state_tail(&tail);

    ctx.append_assistant("Reading lib.rs again after edits");
    ctx.append_tool_observation(
        "c2",
        "fs_read",
        Some("lib.rs:1-40".to_owned()),
        "new file line\n".repeat(15),
        false,
    );

    let report = ctx.maybe_compact(&tail).expect("compaction should fire");
    assert_eq!(report.epoch, 1);
    assert!(report.stripped_thinking_turns >= 1);
    assert!(report.collapsed_state_tails >= 2);
    assert_eq!(report.deduped_observations, 1);
    assert!(report.estimated_tokens_after < report.estimated_tokens_before);

    let msgs = ctx.build_messages();
    assert!(
        msgs.iter()
            .any(|m| m.content.contains("<think>keep</think>") && m.content.contains("<tool_call>")),
        "literal <think> inside <tool_call> must survive compaction"
    );
    assert!(
        !msgs
            .iter()
            .any(|m| m.content.contains("reasoning reasoning")),
        "old <think> reasoning block must be stripped"
    );
    assert!(
        msgs.iter()
            .any(|m| m.content.contains("[superseded obs turn=")),
        "older duplicate fs_read must be superseded"
    );
    assert_eq!(
        msgs.iter()
            .filter(|m| m.role == "user" && m.content.contains("<runtime_state>"))
            .count(),
        1,
        "old state tails must collapse into a single refreshed tail"
    );
    assert_eq!(ctx.prefix.sha256, prefix_sha);
    ctx.prefix.verify_invariant().expect("prefix invariant");
}

#[test]
fn sim_progressive_stage2_compaction_shrinks_window_under_pressure() {
    let dir = tempdir().expect("tempdir");
    let prefix = FrozenPrefix::build(&[], &[]);
    // Threshold=300 tokens (~900 chars), default window=6, min_window=2.
    let mut ctx = ContextManager::new(prefix, 6, 300, dir.path().join("obs"))
        .with_compaction_options(2, true);
    let tail = RuntimeStateTail {
        phase: Phase::Exec,
        repo_root: dir.path().to_path_buf(),
        worktree_path: dir.path().to_path_buf(),
        git_branch: "main".to_owned(),
        dirty_files: Vec::new(),
        pinned_rules: String::new(),
        todo_markdown: String::new(),
        allowed_tool_names: vec!["fs_read".to_owned()],
        focus: None,
        steps: Vec::new(),
        active_background_tasks: 0,
        active_subagents: 0,
    };

    ctx.append_user("Investigate large outputs");
    for i in 0..6 {
        ctx.append_assistant(format!("Step {i}"));
        ctx.append_tool_observation(
            format!("id_{i}"),
            "shell_exec",
            Some(format!("cmd_{i}")),
            format!("marker_{i}: {}", "X".repeat(600)),
            false,
        );
    }

    let report = ctx
        .maybe_compact(&tail)
        .expect("stage-2 compaction triggers");
    assert_eq!(report.preserved_trailing_window, 2);
    assert!(report.masked_turns >= 4);
    assert!(report.estimated_tokens_after < report.estimated_tokens_before);

    // Final observation before refreshed tail (marker_5) stays verbatim; older ones masked.
    let msgs = ctx.build_messages();
    assert!(msgs.iter().any(|m| m.content.contains("marker_5:")));
    for old_idx in 0..5 {
        assert!(
            !msgs
                .iter()
                .any(|m| m.content.contains(&format!("marker_{old_idx}:"))),
            "marker_{old_idx} should be masked outside min_window=2"
        );
    }

    // Once saturated at min_window=2, repeated checks return None (no thrashing).
    assert!(ctx.maybe_compact(&tail).is_none());
}

#[test]
fn sim_intra_epoch_tail_omits_repeated_pinned_rules() {
    let dir = tempdir().expect("tempdir");
    let prefix = FrozenPrefix::build(&[], &[]);
    let mut ctx = ContextManager::new(prefix, 4, 50_000, dir.path().join("obs"))
        .with_compaction_options(2, true);

    let mut tail = RuntimeStateTail {
        phase: Phase::Exec,
        repo_root: dir.path().to_path_buf(),
        worktree_path: dir.path().to_path_buf(),
        git_branch: "main".to_owned(),
        dirty_files: vec!["a.rs".to_owned()],
        pinned_rules: "UNIQUE_PINNED_RULE_MARKER".to_owned(),
        todo_markdown: String::new(),
        allowed_tool_names: vec!["fs_read".to_owned()],
        focus: Some("t1".to_owned()),
        steps: Vec::new(),
        active_background_tasks: 0,
        active_subagents: 0,
    };

    ctx.ensure_state_tail(&tail);
    tail.focus = Some("t2".to_owned());
    ctx.ensure_state_tail(&tail);
    tail.dirty_files.push("b.rs".to_owned());
    ctx.ensure_state_tail(&tail);

    let tails: Vec<_> = ctx.turns().iter().filter(|t| t.is_state_tail).collect();
    assert_eq!(tails.len(), 3);
    assert!(
        tails[0]
            .message
            .content
            .contains("UNIQUE_PINNED_RULE_MARKER")
    );
    assert!(
        !tails[1]
            .message
            .content
            .contains("UNIQUE_PINNED_RULE_MARKER")
    );
    assert!(
        !tails[2]
            .message
            .content
            .contains("UNIQUE_PINNED_RULE_MARKER")
    );

    // Compacting starts a new epoch and re-emits pinned rules in the refreshed tail.
    let _report = ctx.compact_now(&tail);
    let last = ctx.turns().last().expect("refreshed tail");
    assert!(last.is_state_tail);
    assert!(last.message.content.contains("UNIQUE_PINNED_RULE_MARKER"));
}

#[tokio::test]
async fn sim_head_tail_tool_truncation_and_compact_json_savings() {
    let dir = tempdir().expect("tempdir");
    let wt = dir.path().to_path_buf();
    let sample_rs = wt.join("sample.rs");
    std::fs::write(
        &sample_rs,
        "pub fn alpha(x: i32) -> i32 {\n    x + 1\n}\n\npub fn beta() -> i32 {\n    42\n}\n",
    )
    .unwrap();

    let session_dir = wt.join(".dubu-kimchi").join("sessions").join("sim-tools");
    let hub = MessageHub::new(session_dir.join("messages"));
    let tasks = TaskManager::new(session_dir.join("tasks"), hub.clone());
    let artifacts = ArtifactStore::new(&session_dir);
    let approver = Arc::new(StaticTestApprover { allow_tier3: false });
    let interaction = Arc::new(HeadlessInteraction);
    let subagents = Arc::new(SubagentManager::new(
        Config::default(),
        wt.clone(),
        wt.clone(),
        session_dir,
        hub.clone(),
        Arc::clone(&approver) as _,
        Arc::clone(&interaction) as _,
    ));

    let executor = ToolExecutor {
        agent_id: "coordinator".to_owned(),
        worktree: wt,
        specs: builtin_tool_specs(),
        skills: SkillCatalog::discover(dir.path()),
        approver,
        interaction,
        runner: SandboxedRunner::new(),
        proxy_url: None,
        lsp_command: None,
        max_output_chars: 1_200,
        is_swarm_worker: false,
        read_only_only: false,
        hub,
        tasks,
        artifacts,
        subagents,
        default_wait_ms: None,
    };

    // 1) Compact JSON from fs_read and code_outline has no pretty-print indentation bloat.
    let read_res = executor
        .execute(
            Phase::Exec,
            false,
            &ToolInvocation {
                id: "r1".to_owned(),
                name: "fs_read".to_owned(),
                arguments: json!({"path": "sample.rs"}),
            },
        )
        .await;
    assert!(!read_res.is_error);
    assert!(!read_res.output.contains("\n  "));

    let outline_res = executor
        .execute(
            Phase::Exec,
            false,
            &ToolInvocation {
                id: "o1".to_owned(),
                name: "code_outline".to_owned(),
                arguments: json!({"path": "sample.rs"}),
            },
        )
        .await;
    assert!(!outline_res.is_error);
    assert!(!outline_res.output.contains("\n  "));

    // 2) Head+tail truncation via git_diff preserves both the file start and the trailing failure marker.
    init_temp_git_repo(&executor.worktree).await;
    let big_file = executor.worktree.join("big.txt");
    std::fs::write(&big_file, "initial\n").unwrap();
    git_output(&executor.worktree, &["add", "big.txt"])
        .await
        .unwrap();
    git_output(
        &executor.worktree,
        &["commit", "-m", "test: add large text fixture"],
    )
    .await
    .unwrap();
    let mut big_content = String::from("HEAD_START_MARKER\n");
    for i in 0..200 {
        big_content.push_str(&format!("line_{i:04}_{}\n", "M".repeat(20)));
    }
    big_content.push_str("FINAL_FAILURE_MARKER\n");
    std::fs::write(&big_file, big_content).unwrap();

    let diff_res = executor
        .execute(
            Phase::Exec,
            false,
            &ToolInvocation {
                id: "d1".to_owned(),
                name: "git_diff".to_owned(),
                arguments: json!({"staged": false}),
            },
        )
        .await;
    assert!(!diff_res.is_error);
    assert!(
        diff_res.output.contains("HEAD_START_MARKER"),
        "expected head marker in: {}",
        diff_res.output
    );
    assert!(
        diff_res.output.contains("FINAL_FAILURE_MARKER"),
        "expected tail marker in: {}",
        diff_res.output
    );
    assert!(diff_res.output.contains("...[omitted "));
}
