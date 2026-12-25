mod common;

use std::sync::Arc;
use std::time::Duration;

use axum::routing::post;
use axum::{Json, Router};
use common::{
    MockLlmState, MockReply, init_temp_git_repo, init_temp_git_repo_with_files, start_mock_server,
};
use dubu_kimchi_core::config::{BackendKind, Config, PlanReviewPolicy};
use dubu_kimchi_core::context::epoch::ContextManager;
use dubu_kimchi_core::context::prefix::FrozenPrefix;
use dubu_kimchi_core::llm::client::{ChatRequest, LlmClient};
use dubu_kimchi_core::orchestrator::state::{Orchestrator, OrchestratorOptions, UiEvent};
use dubu_kimchi_core::orchestrator::swarm::{SwarmCoordinator, SwarmSpec};
use dubu_kimchi_core::runtime::artifacts::SessionSnapshot;
use dubu_kimchi_core::runtime::checkpoints::RewindMode;
#[cfg(unix)]
use dubu_kimchi_core::runtime::hooks::{HookEvent, HookSpec};
use dubu_kimchi_core::runtime::interaction::{
    ArtifactFeedbackDecision, HeadlessInteraction, ScriptedTestInteraction,
};
#[cfg(unix)]
use dubu_kimchi_core::sandbox::policy::PermissionRulesConfig;
use dubu_kimchi_core::sandbox::policy::StaticTestApprover;
use dubu_kimchi_core::tools::registry::{SwarmTaskInput, builtin_tool_specs};
use dubu_kimchi_core::types::{ChatMessage, ImageAttachment, ImageDetail, Phase, ToolInvocation};
use serde_json::{Value, json};
use tempfile::tempdir;
use tokio::sync::{mpsc, watch};

#[tokio::test]
async fn openai_tool_call_pairing_holds_across_enter_plan_mode_and_escalate_recover() {
    let dir = tempdir().expect("tempdir");
    init_temp_git_repo(dir.path()).await;

    let state = MockLlmState::new(32_768);
    // Turn 1 (EXEC): call enter_plan_mode (must append tool result BEFORE [plan review] user message).
    state.push_reply(MockReply::Json(json!({
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_enter_1",
                    "type": "function",
                    "function": {
                        "name": "enter_plan_mode",
                        "arguments": "{\"reason\":\"rethink architecture\"}"
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }],
        "usage": {"prompt_tokens": 200, "completion_tokens": 12}
    })));
    // Turn 2 (PLAN): exit back to EXEC.
    state.push_reply(MockReply::Json(json!({
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_exit_2",
                    "type": "function",
                    "function": {
                        "name": "exit_plan_mode",
                        "arguments": "{\"plan\":\"Escalate next\"}"
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }],
        "usage": {"prompt_tokens": 240, "completion_tokens": 12}
    })));
    // Turn 3 (EXEC): call escalate_recover (must append tool result BEFORE RECOVER user message).
    state.push_reply(MockReply::Json(json!({
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_esc_3",
                    "type": "function",
                    "function": {
                        "name": "escalate_recover",
                        "arguments": "{\"reason\":\"test invariant broken\"}"
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }],
        "usage": {"prompt_tokens": 280, "completion_tokens": 12}
    })));
    // Turn 4 (RECOVER): submit revised plan, then complete.
    state.push_reply(MockReply::Json(json!({
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_exit_4",
                    "type": "function",
                    "function": {
                        "name": "exit_plan_mode",
                        "arguments": "{\"plan\":\"Finish cleanly\"}"
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }],
        "usage": {"prompt_tokens": 320, "completion_tokens": 12}
    })));
    state.push_reply(MockReply::Json(json!({
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_done_5",
                    "type": "function",
                    "function": {
                        "name": "task_complete",
                        "arguments": "{\"summary\":\"pairing ok\"}"
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }],
        "usage": {"prompt_tokens": 350, "completion_tokens": 10}
    })));

    let srv = start_mock_server(Arc::clone(&state)).await;
    let mut cfg = Config::default();
    for ep in [&mut cfg.planner, &mut cfg.executor] {
        ep.backend = BackendKind::OpenAiCompat;
        ep.base_url = srv.base_url.clone();
        ep.model = "mock-openai".to_owned();
        ep.native_tools = true;
    }

    let approver = Arc::new(StaticTestApprover { allow_tier3: false });
    let mut orch = Orchestrator::create(
        cfg,
        dir.path(),
        approver,
        OrchestratorOptions {
            stream: false,
            start_phase: Phase::Exec,
            ..OrchestratorOptions::default()
        },
    )
    .await
    .expect("create");
    let prefix_before = orch.ctx.prefix.sha256.clone();
    let outcome = orch.run_task("Check pairing", None).await.expect("run");
    assert_eq!(outcome.final_phase, Phase::Done);
    assert_eq!(orch.ctx.prefix.sha256, prefix_before);
    assert_eq!(orch.plan_reviews_done, 1);

    // Inspect the last recorded OpenAI request: every assistant tool_calls must be immediately
    // followed by matching `role: "tool"` messages before any `role: "user"` message!
    let reqs = state.chat_requests();
    let last_msgs = reqs.last().expect("at least one request")["messages"]
        .as_array()
        .expect("messages array");
    for (i, msg) in last_msgs.iter().enumerate() {
        if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
            for (offset, tc) in tcs.iter().enumerate() {
                let expected_id = tc["id"].as_str().expect("id");
                let follow = &last_msgs[i + 1 + offset];
                assert_eq!(
                    follow["role"],
                    "tool",
                    "expected tool result at {}",
                    i + 1 + offset
                );
                assert_eq!(follow["tool_call_id"], expected_id);
            }
        }
    }

    // Also confirm [plan review] and RECOVER messages appeared AFTER their tool responses.
    let enter_tool_pos = last_msgs
        .iter()
        .position(|m| m["role"] == "tool" && m["tool_call_id"] == "call_enter_1")
        .expect("enter tool result");
    let plan_review_pos = last_msgs
        .iter()
        .position(|m| {
            m["role"] == "user"
                && m["content"]
                    .as_str()
                    .is_some_and(|s| s.contains("[plan review]"))
        })
        .expect("plan review user msg");
    assert!(enter_tool_pos < plan_review_pos);

    let esc_tool_pos = last_msgs
        .iter()
        .position(|m| m["role"] == "tool" && m["tool_call_id"] == "call_esc_3")
        .expect("escalate tool result");
    let recover_pos = last_msgs
        .iter()
        .position(|m| {
            m["role"] == "user"
                && m["content"]
                    .as_str()
                    .is_some_and(|s| s.contains("RECOVER MODE TRIGGERED"))
        })
        .expect("recover user msg");
    assert!(esc_tool_pos < recover_pos);
}

#[tokio::test]
async fn parallel_read_only_batch_preserves_order_hints_and_lazy_subdir_rules() {
    let dir = tempdir().expect("tempdir");
    init_temp_git_repo_with_files(
        dir.path(),
        &[
            ("AGENTS.md", "Root invariant.\n"),
            ("sub/AGENTS.md", "Subdir special rule.\n"),
            ("sub/a.txt", "alpha content\n"),
            ("sub/b.txt", "beta content\n"),
        ],
    )
    .await;

    let state = MockLlmState::new(32_768);
    // Single turn with 4 consecutive Tier1ReadOnly calls (including two reads in sub/ so rules inject only ONCE).
    state.push_reply(MockReply::Json(json!({
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [
                    {"id": "r1", "type": "function", "function": {"name": "fs_read", "arguments": "{\"path\":\"sub/a.txt\"}"}},
                    {"id": "r2", "type": "function", "function": {"name": "fs_read", "arguments": "{\"path\":\"sub/b.txt\"}"}},
                    {"id": "g1", "type": "function", "function": {"name": "fs_grep", "arguments": "{\"pattern\":\"content\",\"glob\":\"*.txt\"}"}},
                    {"id": "d1", "type": "function", "function": {"name": "git_diff", "arguments": "{\"staged\":true}"}},
                    {"id": "d2", "type": "function", "function": {"name": "git_diff", "arguments": "{\"staged\":false}"}}
                ]
            },
            "finish_reason": "tool_calls"
        }],
        "usage": {"prompt_tokens": 200, "completion_tokens": 25}
    })));
    state.push_reply(MockReply::Text {
        content: "<tool_call>\n{\"name\":\"task_complete\",\"arguments\":{\"summary\":\"reads ok\"}}\n</tool_call>".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 300,
        cached_tokens: 200,
        completion_tokens: 12,
    });

    let srv = start_mock_server(Arc::clone(&state)).await;
    let mut cfg = Config::default();
    for ep in [&mut cfg.planner, &mut cfg.executor] {
        ep.backend = BackendKind::OpenAiCompat;
        ep.base_url = srv.base_url.clone();
        ep.model = "mock-openai".to_owned();
        ep.native_tools = true;
    }

    let approver = Arc::new(StaticTestApprover { allow_tier3: false });
    let mut orch = Orchestrator::create(
        cfg,
        dir.path(),
        approver,
        OrchestratorOptions {
            stream: false,
            start_phase: Phase::Exec,
            ..OrchestratorOptions::default()
        },
    )
    .await
    .expect("create");
    let prefix_sha = orch.ctx.prefix.sha256.clone();

    let outcome = orch.run_task("Parallel reads", None).await.expect("run");
    assert_eq!(outcome.final_phase, Phase::Done);
    assert_eq!(orch.ctx.prefix.sha256, prefix_sha);

    let tool_turns: Vec<_> = orch
        .ctx
        .turns()
        .iter()
        .filter(|t| t.is_tool_observation)
        .collect();
    assert_eq!(tool_turns.len(), 6);
    assert_eq!(tool_turns[0].message.tool_call_id.as_deref(), Some("r1"));
    assert_eq!(tool_turns[1].message.tool_call_id.as_deref(), Some("r2"));
    assert_eq!(tool_turns[2].message.tool_call_id.as_deref(), Some("g1"));
    assert_eq!(tool_turns[3].message.tool_call_id.as_deref(), Some("d1"));
    assert_eq!(tool_turns[4].message.tool_call_id.as_deref(), Some("d2"));
    assert_eq!(tool_turns[5].tool_name.as_deref(), Some("task_complete"));

    assert_eq!(
        tool_turns[2].target_hint.as_deref(),
        Some("fs_grep:content|*.txt")
    );
    assert_eq!(
        tool_turns[3].target_hint.as_deref(),
        Some("git_diff:staged")
    );
    assert_eq!(
        tool_turns[4].target_hint.as_deref(),
        Some("git_diff:unstaged")
    );

    // Subdir rule injected strictly once across the concurrent reads in sub/.
    let rule_injections = tool_turns
        .iter()
        .filter(|t| t.message.content.contains("Subdir special rule."))
        .count();
    assert_eq!(rule_injections, 1);
    assert!(!orch.ctx.active_subdir_rules().is_empty());

    // Epoch compaction clears active_subdir_rules so rules re-inject cleanly next epoch.
    orch.compact_context(true, Some("reset epoch"), true, None)
        .await
        .expect("compact");
    assert!(orch.ctx.active_subdir_rules().is_empty());
    assert_eq!(orch.ctx.prefix.sha256, prefix_sha);

    // walkthrough.md auto-written on Phase::Done.
    assert!(orch.session_dir.join("artifacts/walkthrough.md").is_file());
}

#[tokio::test]
async fn fs_edit_search_replace_emits_file_diff_and_checkpoint_rewind_redo() {
    let dir = tempdir().expect("tempdir");
    init_temp_git_repo(dir.path()).await;

    let state = MockLlmState::new(32_768);
    state.push_reply(MockReply::Text {
        content: r#"<tool_call>
{"name":"fs_edit","arguments":{"path":"lib.rs","strategy":"search_replace","old_text":"    1","new_text":"    42"}}
</tool_call>"#
            .to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 180,
        cached_tokens: 100,
        completion_tokens: 15,
    });
    state.push_reply(MockReply::Text {
        content: "<tool_call>\n{\"name\":\"task_complete\",\"arguments\":{\"summary\":\"edited\"}}\n</tool_call>".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 220,
        cached_tokens: 180,
        completion_tokens: 10,
    });

    let srv = start_mock_server(Arc::clone(&state)).await;
    let mut cfg = Config::default();
    cfg.planner.base_url = srv.base_url.clone();
    cfg.executor.base_url = srv.base_url.clone();

    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
    let approver = Arc::new(StaticTestApprover { allow_tier3: false });
    let mut orch = Orchestrator::create(
        cfg,
        dir.path(),
        approver,
        OrchestratorOptions {
            stream: false,
            start_phase: Phase::Exec,
            ..OrchestratorOptions::default()
        },
    )
    .await
    .expect("create");
    let prefix_sha = orch.ctx.prefix.sha256.clone();

    let out = orch
        .run_task("Change return value to 42", Some(ev_tx))
        .await
        .expect("run");
    assert_eq!(out.final_phase, Phase::Done);
    assert_eq!(orch.ctx.prefix.sha256, prefix_sha);
    assert!(
        std::fs::read_to_string(dir.path().join("lib.rs"))
            .unwrap()
            .contains("42")
    );

    let mut saw_diff = false;
    while let Ok(ev) = ev_rx.try_recv() {
        if let UiEvent::FileDiff {
            path,
            strategy,
            diff,
        } = ev
        {
            assert_eq!(path, "lib.rs");
            assert_eq!(strategy, "search_replace");
            assert!(diff.contains("-    1"));
            assert!(diff.contains("+    42"));
            saw_diff = true;
        }
    }
    assert!(saw_diff, "expected UiEvent::FileDiff on fs_edit success");

    let cps = orch.list_checkpoints();
    assert_eq!(cps.len(), 1);
    let cp_id = cps[0].id;

    let rewound = orch.rewind(RewindMode::FilesOnly, cp_id).expect("rewind");
    assert_eq!(rewound, vec!["lib.rs"]);
    assert!(
        std::fs::read_to_string(dir.path().join("lib.rs"))
            .unwrap()
            .contains("    1")
    );

    let redone = orch.redo().expect("redo");
    assert_eq!(redone, vec!["lib.rs"]);
    assert!(
        std::fs::read_to_string(dir.path().join("lib.rs"))
            .unwrap()
            .contains("    42")
    );

    // ChatOnly rewind truncates turns back to before user turn.
    let turns_before = orch.ctx.turns().len();
    assert!(turns_before > 1);
    orch.rewind(RewindMode::ChatOnly, cp_id)
        .expect("chat rewind");
    assert!(orch.ctx.turns().len() < turns_before);
}

#[cfg(unix)]
#[tokio::test]
async fn permissions_and_hooks_enforce_precedence_and_append_post_notes() {
    let dir = tempdir().expect("tempdir");
    init_temp_git_repo_with_files(
        dir.path(),
        &[("a.txt", "hello\n"), ("secret.txt", "top-secret\n")],
    )
    .await;

    let cfg = Config {
        permissions: PermissionRulesConfig {
            allow: vec!["fs_read(a.txt)".to_owned()],
            ask: vec!["fs_read(secret.txt)".to_owned()],
            deny: vec!["fs_read(secret.txt)".to_owned()],
        },
        hooks: vec![
            HookSpec {
                event: HookEvent::PreToolUse,
                matcher: Some("fs_glob".to_owned()),
                command: vec![
                    "sh".to_owned(),
                    "-c".to_owned(),
                    "printf '{\"decision\":\"block\",\"reason\":\"glob forbidden\"}'".to_owned(),
                ],
                timeout_secs: 5,
                fail_closed: false,
            },
            HookSpec {
                event: HookEvent::PreToolUse,
                matcher: Some("git_status".to_owned()),
                command: vec![
                    "sh".to_owned(),
                    "-c".to_owned(),
                    "printf '{\"decision\":\"ask\",\"reason\":\"confirm status\"}'".to_owned(),
                ],
                timeout_secs: 5,
                fail_closed: false,
            },
            HookSpec {
                event: HookEvent::PostToolUse,
                matcher: Some("fs_read".to_owned()),
                command: vec![
                    "sh".to_owned(),
                    "-c".to_owned(),
                    "printf '{\"decision\":\"allow\",\"note\":\"post-note-ok\"}'".to_owned(),
                ],
                timeout_secs: 5,
                fail_closed: false,
            },
        ],
        skip_preflight: true,
        ..Config::default()
    };

    // Deny-by-default approver (Safe mode, non-interactive) verifies hook-ask is denied!
    let approver = Arc::new(dubu_kimchi_core::sandbox::policy::AutoPolicyApprover {
        mode: dubu_kimchi_core::config::PermissionMode::Safe,
        interactive_prompt: false,
    });
    let orch = Orchestrator::create(cfg, dir.path(), approver, OrchestratorOptions::default())
        .await
        .expect("create");

    // 1. deny > ask: secret.txt denied immediately by permission rule.
    let deny_res = orch
        .executor
        .execute(
            Phase::Exec,
            false,
            &ToolInvocation {
                id: "1".to_owned(),
                name: "fs_read".to_owned(),
                arguments: json!({"path": "secret.txt"}),
            },
        )
        .await;
    assert!(deny_res.is_error);
    assert!(deny_res.output.contains("denied by permission rule"));

    // 2. PreToolUse block: fs_glob blocked.
    let block_res = orch
        .executor
        .execute(
            Phase::Exec,
            false,
            &ToolInvocation {
                id: "2".to_owned(),
                name: "fs_glob".to_owned(),
                arguments: json!({"pattern": "*.txt"}),
            },
        )
        .await;
    assert!(block_res.is_error);
    assert!(
        block_res
            .output
            .contains("blocked by PreToolUse hook: glob forbidden")
    );

    // 3. PreToolUse ask: escalated to approver (denied under non-interactive Safe mode).
    let ask_res = orch
        .executor
        .execute(
            Phase::Exec,
            false,
            &ToolInvocation {
                id: "3".to_owned(),
                name: "git_status".to_owned(),
                arguments: json!({}),
            },
        )
        .await;
    assert!(ask_res.is_error);
    assert!(ask_res.output.contains("denied after approval prompt"));

    // 4. Allowed fs_read runs PostToolUse hook and appends sanitized note.
    let ok_res = orch
        .executor
        .execute(
            Phase::Exec,
            false,
            &ToolInvocation {
                id: "4".to_owned(),
                name: "fs_read".to_owned(),
                arguments: json!({"path": "a.txt"}),
            },
        )
        .await;
    assert!(!ok_res.is_error);
    assert!(ok_res.output.contains("hello"));
    assert!(ok_res.output.contains("post-note-ok"));
}

#[tokio::test]
async fn cancellation_mid_llm_call_saves_snapshot_and_warns() {
    let dir = tempdir().expect("tempdir");
    init_temp_git_repo(dir.path()).await;

    let app = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            tokio::time::sleep(Duration::from_secs(10)).await;
            Json(json!({"choices": [{"index": 0, "message": {"role": "assistant", "content": "late"}}]}))
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("addr");
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let mut cfg = Config {
        skip_preflight: true,
        ..Config::default()
    };
    cfg.planner.base_url = format!("http://{addr}");
    cfg.executor.base_url = format!("http://{addr}");

    let (cancel_tx, cancel_rx) = watch::channel(false);
    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
    let approver = Arc::new(StaticTestApprover { allow_tier3: false });
    let mut orch = Orchestrator::create(
        cfg,
        dir.path(),
        approver,
        OrchestratorOptions {
            stream: false,
            cancel_rx: Some(cancel_rx),
            ..OrchestratorOptions::default()
        },
    )
    .await
    .expect("create");
    let sid = orch.session_id.clone();

    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(80)).await;
        let _ = cancel_tx.send(true);
    });

    let started = std::time::Instant::now();
    let out = orch.run_task("Long task", Some(ev_tx)).await.expect("run");
    assert!(started.elapsed() < Duration::from_secs(3));
    assert_eq!(out.final_phase, Phase::Failed);
    assert_eq!(out.summary, "Cancelled by user.");

    let mut warned = false;
    while let Ok(ev) = ev_rx.try_recv() {
        if matches!(ev, UiEvent::Warning(ref msg) if msg == "Cancelled by user.") {
            warned = true;
        }
    }
    assert!(warned, "expected Cancelled by user. warning event");

    let snap = SessionSnapshot::load(dir.path(), &sid).expect("saved snapshot");
    assert_eq!(snap.goal, "Long task");
    assert_eq!(snap.phase, Phase::Failed);
    assert_eq!(
        snap.prefix_sha256.as_deref(),
        Some(orch.ctx.prefix.sha256.as_str())
    );
}

#[tokio::test]
async fn plan_review_policy_gates_exit_plan_mode_and_resume_preserves_state() {
    let dir = tempdir().expect("tempdir");
    init_temp_git_repo(dir.path()).await;

    let state = MockLlmState::new(32_768);
    // Turn 1: exit_plan_mode rejected by user feedback -> stays in PLAN!
    state.push_reply(MockReply::Text {
        content: "<tool_call>\n{\"name\":\"exit_plan_mode\",\"arguments\":{\"plan\":\"v1 plan\"}}\n</tool_call>".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 150,
        cached_tokens: 0,
        completion_tokens: 12,
    });
    // Turn 2: revised exit_plan_mode approved -> transitions to EXEC!
    state.push_reply(MockReply::Text {
        content: "<tool_call>\n{\"name\":\"exit_plan_mode\",\"arguments\":{\"plan\":\"v2 plan\"}}\n</tool_call>".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 200,
        cached_tokens: 150,
        completion_tokens: 12,
    });
    state.push_reply(MockReply::Text {
        content: "<tool_call>\n{\"name\":\"task_complete\",\"arguments\":{\"summary\":\"approved\"}}\n</tool_call>".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 220,
        cached_tokens: 200,
        completion_tokens: 10,
    });

    let srv = start_mock_server(Arc::clone(&state)).await;
    let mut cfg = Config::default();
    cfg.planner.base_url = srv.base_url.clone();
    cfg.executor.base_url = srv.base_url.clone();
    cfg.orchestrator.plan_review_policy = PlanReviewPolicy::RequestReview;

    let interaction = Arc::new(ScriptedTestInteraction::new(
        vec![],
        vec![
            ArtifactFeedbackDecision::Feedback("Add unit tests".to_owned()),
            ArtifactFeedbackDecision::Proceed,
        ],
    ));
    let approver = Arc::new(StaticTestApprover { allow_tier3: false });
    let mut orch = Orchestrator::create_with_runtime(
        cfg.clone(),
        dir.path(),
        Arc::clone(&approver) as _,
        interaction,
        OrchestratorOptions {
            stream: false,
            ..OrchestratorOptions::default()
        },
        None,
    )
    .await
    .expect("create");
    let out = orch.run_task("Build feature", None).await.expect("run");
    assert_eq!(out.final_phase, Phase::Done);
    assert!(
        orch.session_dir
            .join("artifacts/implementation_plan.md")
            .is_file()
    );
    assert!(
        orch.ctx
            .turns()
            .iter()
            .any(|t| t.message.content.contains("Add unit tests"))
    );

    // Save a non-terminal Exec snapshot with stats, plan_reviews_done, agent_id, prefix_sha256.
    let mut snap = SessionSnapshot::load(dir.path(), &out.session_id).expect("load");
    snap.phase = Phase::Exec;
    snap.plan_reviews_done = 3;
    snap.agent_id = Some("custom-agent".to_owned());
    snap.prefix_sha256 = Some("0000drift".to_owned());
    snap.save_atomic(&orch.session_dir).expect("save");

    let resumed = Orchestrator::resume(
        cfg,
        dir.path(),
        &out.session_id,
        approver,
        Arc::new(HeadlessInteraction),
        OrchestratorOptions {
            stream: false,
            ..OrchestratorOptions::default()
        },
    )
    .await
    .expect("resume");
    assert_eq!(resumed.phase, Phase::Exec);
    assert_eq!(resumed.plan_reviews_done, 3);
    assert_eq!(resumed.agent_id, "custom-agent");
    assert_eq!(resumed.executor.agent_id, "custom-agent");
    assert_eq!(resumed.trace.stats.turns, out.stats.turns);
    resumed.shutdown().await;
}

#[tokio::test]
async fn bound_output_spills_to_obs_dir_and_swarm_filters_worker_done() {
    let dir = tempdir().expect("tempdir");
    init_temp_git_repo_with_files(dir.path(), &[("big.txt", &"line-of-text\n".repeat(400))]).await;

    let mut cfg = Config {
        skip_preflight: true,
        ..Config::default()
    };
    cfg.context_budget.max_tool_output_chars = 1024;
    let approver = Arc::new(StaticTestApprover { allow_tier3: false });
    let orch = Orchestrator::create(
        cfg,
        dir.path(),
        Arc::clone(&approver) as _,
        OrchestratorOptions::default(),
    )
    .await
    .expect("create");
    let read = orch
        .executor
        .execute(
            Phase::Exec,
            false,
            &ToolInvocation {
                id: "b1".to_owned(),
                name: "fs_read".to_owned(),
                arguments: json!({"path": "big.txt"}),
            },
        )
        .await;
    assert!(!read.is_error);
    assert!(read.output.contains("full output saved to"));
    assert!(read.output.contains("bytes total"));
    assert!(orch.session_dir.join("obs/tool-1.txt").is_file());

    // Compact code_outline fallback includes block_hash.
    let mut big_rs = String::new();
    for i in 0..80 {
        big_rs.push_str(&format!("pub fn func_{i}() -> i32 {{ {i} }}\n"));
    }
    std::fs::write(dir.path().join("many.rs"), big_rs).unwrap();
    let outline = orch
        .executor
        .execute(
            Phase::Exec,
            false,
            &ToolInvocation {
                id: "ol1".to_owned(),
                name: "code_outline".to_owned(),
                arguments: json!({"path": "many.rs"}),
            },
        )
        .await;
    assert!(!outline.is_error);
    assert!(outline.output.contains("outline compact:"));
    assert!(outline.output.contains("hash="));

    // Swarm worker Done events must NOT leak onto the coordinator event stream.
    let state = MockLlmState::new(32_768);
    state.push_reply(MockReply::Text {
        content: "<tool_call>\n{\"name\":\"submit_results\",\"arguments\":{\"results\":{\"ok\":true}}}\n</tool_call>".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 100,
        cached_tokens: 0,
        completion_tokens: 10,
    });
    let srv = start_mock_server(state).await;
    let mut swarm_cfg = Config {
        skip_preflight: true,
        ..Config::default()
    };
    swarm_cfg.planner.base_url = srv.base_url.clone();
    swarm_cfg.executor.base_url = srv.base_url.clone();
    let coord = SwarmCoordinator::new(swarm_cfg, dir.path().to_path_buf(), approver);
    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
    let report = coord
        .run_spec(
            SwarmSpec {
                base_ref: None,
                tasks: vec![SwarmTaskInput {
                    id: "w1".to_owned(),
                    prompt: "return ok".to_owned(),
                    output_schema: json!({"type": "object", "required": ["ok"]}),
                }],
            },
            Some(ev_tx),
        )
        .await
        .expect("swarm");
    assert!(!report.has_failures());

    let mut leaked_done = false;
    let mut saw_notification = false;
    while let Ok(ev) = ev_rx.try_recv() {
        match ev {
            UiEvent::Done(_) => leaked_done = true,
            UiEvent::SystemNotification { sender, .. } if sender == "swarm:w1" => {
                saw_notification = true;
            }
            _ => {}
        }
    }
    assert!(
        !leaked_done,
        "worker UiEvent::Done leaked onto coordinator stream"
    );
    assert!(saw_notification);
}

#[test]
fn config_discovery_wire_fields_and_vision_ema_guard() {
    let dir = tempdir().expect("tempdir");
    let wt = dir.path().join("repo");
    std::fs::create_dir_all(wt.join(".dubu-kimchi")).unwrap();
    std::fs::write(
        wt.join(".dubu-kimchi/config.toml"),
        r#"
sandbox_require_isolation = true

[orchestrator]
plan_review_policy = "request_review"

[planner]
backend = "llamacpp"
cache_prompt = true
api_key_env = "MY_CUSTOM_KEY"

[executor]
backend = "ollama"
keep_alive = "5m"
prompt_cache_key = true

[egress]
blocked_localhost_ports = [11434, 8000]
"#,
    )
    .unwrap();
    let mut cfg = Config::load_with_discovery(None, &wt).expect("discover");
    assert!(cfg.sandbox_require_isolation);
    assert_eq!(
        cfg.orchestrator.plan_review_policy,
        PlanReviewPolicy::RequestReview
    );
    assert_eq!(cfg.planner.cache_prompt, Some(true));
    assert_eq!(cfg.executor.keep_alive.as_deref(), Some("5m"));
    assert_eq!(cfg.egress.blocked_localhost_ports, vec![11434, 8000]);

    cfg.apply_set("orchestrator.plan_review_policy=always_proceed")
        .unwrap();
    cfg.apply_set("sandbox_require_isolation=false").unwrap();
    cfg.apply_set("planner.native_tools=true").unwrap();
    cfg.apply_set("executor.native_tools=true").unwrap();
    cfg.apply_set("planner.cache_prompt=false").unwrap();
    cfg.apply_set("executor.keep_alive=10m").unwrap();
    assert_eq!(
        cfg.orchestrator.plan_review_policy,
        PlanReviewPolicy::AlwaysProceed
    );
    assert!(!cfg.sandbox_require_isolation);
    assert!(cfg.planner.native_tools && cfg.executor.native_tools);
    assert_eq!(cfg.planner.cache_prompt, Some(false));
    assert_eq!(cfg.executor.keep_alive.as_deref(), Some("10m"));

    // Vision EMA guard: live images must not distort text chars_per_token_x100 estimate.
    let prefix = FrozenPrefix::build(&[], &builtin_tool_specs());
    let mut ctx = ContextManager::new(prefix, 4, 100_000, dir.path().join("obs"));
    ctx.append_user("short");
    let before = ctx.char_estimated_tokens();
    ctx.append_user_with_images(
        "look",
        vec![ImageAttachment {
            path: "img.png".to_owned(),
            mime_type: "image/png".to_owned(),
            width: Some(1024),
            height: Some(1024),
            bytes: 1000,
            sha256: "abc".to_owned(),
            detail: ImageDetail::High,
            data_base64: Some("AQID".to_owned()),
        }],
    );
    let with_img_before = ctx.char_estimated_tokens();
    ctx.record_reported_prompt_tokens(50_000);
    assert_eq!(ctx.char_estimated_tokens(), with_img_before);
    assert!(with_img_before >= before);
    let _ = ChatRequest {
        endpoint: &cfg.planner,
        messages: &[ChatMessage::user("hi")],
        allowed_tools: &[],
        budget: &cfg.context_budget,
        estimated_prompt_tokens: 10,
        stream: false,
        thinking_override: None,
        session_id: None,
    };
    let _ = LlmClient::new();
}
