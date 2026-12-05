mod common;

use std::sync::Arc;
use std::time::Duration;

use common::{MockLlmState, MockReply, start_mock_server};
use dubu_kimchi_core::config::Config;
use dubu_kimchi_core::orchestrator::state::{Orchestrator, OrchestratorOptions, UiEvent};
use dubu_kimchi_core::runtime::artifacts::list_sessions;
use dubu_kimchi_core::runtime::interaction::{
    ArtifactFeedbackDecision, HeadlessInteraction, ScriptedTestInteraction,
};
use dubu_kimchi_core::runtime::messaging::{AgentMessage, MessageHub, MessagePriority};
use dubu_kimchi_core::runtime::tasks::TaskManager;
use dubu_kimchi_core::sandbox::policy::StaticTestApprover;
use dubu_kimchi_core::tools::git::git_output;
use dubu_kimchi_core::tools::hashline::line_hash4;
use dubu_kimchi_core::types::{Phase, QuestionAnswer};
use tempfile::tempdir;
use tokio::sync::mpsc;

async fn init_temp_git_repo(dir: &std::path::Path) {
    git_output(dir, &["init", "-b", "main"]).await.unwrap();
    git_output(dir, &["config", "user.email", "test@dubu-kimchi.local"])
        .await
        .unwrap();
    git_output(dir, &["config", "user.name", "Dubu Kimchi Test"])
        .await
        .unwrap();
    std::fs::write(dir.join("AGENTS.md"), "Follow parity rules.\n").unwrap();
    std::fs::write(dir.join("lib.rs"), "pub fn val() -> i32 {\n    1\n}\n").unwrap();
    git_output(dir, &["add", "AGENTS.md", "lib.rs"])
        .await
        .unwrap();
    git_output(dir, &["commit", "-m", "chore: initial commit"])
        .await
        .unwrap();
}

#[tokio::test]
async fn plan_execute_periodic_review_and_handback_cycle() {
    let dir = tempdir().expect("tempdir");
    init_temp_git_repo(dir.path()).await;

    let state = MockLlmState::new(32768);
    let l2_hash = line_hash4("    1");

    // Turn 1 (PLAN): exit_plan_mode -> EXEC
    state.push_reply(MockReply::Text {
        content: "<tool_call>\n{\"name\":\"exit_plan_mode\",\"arguments\":{\"plan\":\"Update lib.rs to return 9\",\"steps\":[{\"title\":\"Patch lib.rs\",\"status\":\"pending\"}]}}\n</tool_call>".to_owned(),
        reasoning: Some("Planning initial change".to_owned()),
        finish_reason: "stop".to_owned(),
        prompt_tokens: 900,
        cached_tokens: 0,
        completion_tokens: 40,
    });
    // Turn 2 (EXEC #1): update_steps
    state.push_reply(MockReply::Text {
        content: "<tool_call>\n{\"name\":\"update_steps\",\"arguments\":{\"steps\":[{\"title\":\"Patch lib.rs\",\"status\":\"in_progress\"}]}}\n</tool_call>".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 1100,
        cached_tokens: 800,
        completion_tokens: 30,
    });
    // Turn 3 (EXEC #2): fs_edit -> hits plan_review_cadence = 2!
    state.push_reply(MockReply::Text {
        content: format!("<tool_call>\n{{\"name\":\"fs_edit\",\"arguments\":{{\"path\":\"lib.rs\",\"edits\":[{{\"op\":\"replace_range\",\"start_anchor\":\"2:{l2_hash}\",\"end_anchor\":\"2:{l2_hash}\",\"new_lines\":[\"    9\"]}}]}}}}\n</tool_call>"),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 1250,
        cached_tokens: 950,
        completion_tokens: 40,
    });
    // Turn 4 (EXEC with plan_review_due): calls enter_plan_mode -> PLAN
    state.push_reply(MockReply::Text {
        content: "<tool_call>\n{\"name\":\"enter_plan_mode\",\"arguments\":{\"reason\":\"[plan review due] Edited lib.rs; ready for review.\"}}\n</tool_call>".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 1400,
        cached_tokens: 1100,
        completion_tokens: 30,
    });
    // Turn 5 (PLAN): direct answer completes cleanly without requiring exit_plan_mode
    state.push_reply(MockReply::Text {
        content: "All planned edits are applied and verified.".to_owned(),
        reasoning: Some("Reviewing completed diff".to_owned()),
        finish_reason: "stop".to_owned(),
        prompt_tokens: 1500,
        cached_tokens: 1150,
        completion_tokens: 20,
    });

    let server = start_mock_server(Arc::clone(&state)).await;
    let mut cfg = Config::default();
    cfg.planner.base_url = server.base_url.clone();
    cfg.executor.base_url = server.base_url.clone();
    cfg.orchestrator.plan_review_cadence = 2;

    let (tx, mut rx) = mpsc::unbounded_channel::<UiEvent>();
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

    let outcome = orch
        .run_task("Change lib.rs val() to 9", Some(tx))
        .await
        .expect("run");

    assert_eq!(outcome.final_phase, Phase::Done);
    assert_eq!(
        outcome.summary,
        "All planned edits are applied and verified."
    );
    assert_eq!(outcome.stats.prefix_invariance_violations, 0);

    let mut saw_review_due = false;
    while let Ok(ev) = rx.try_recv() {
        if matches!(ev, UiEvent::PlanReviewTriggered { invocations: 2 }) {
            saw_review_due = true;
        }
    }
    assert!(saw_review_due, "expected PlanReviewTriggered event");

    // Verify cadence forced only enter_plan_mode / escalate_recover on Turn 4!
    let reqs = state.chat_requests();
    assert_eq!(reqs.len(), 5);
    let review_tags = serde_json::to_string(&reqs[3]["structured_outputs"]).unwrap();
    assert!(review_tags.contains("enter_plan_mode"));
    assert!(!review_tags.contains("fs_edit"));

    // Verify Antigravity-compatible session layout on disk
    assert!(orch.session_dir.join("steps.json").is_file());
    assert!(orch.session_dir.join("artifacts").join("plan.md").is_file());
    assert!(
        orch.session_dir
            .join("logs")
            .join("transcript.jsonl")
            .is_file()
    );
    assert!(
        orch.session_dir
            .join("logs")
            .join("transcript_full.jsonl")
            .is_file()
    );
    assert!(orch.session_dir.join("state.json").is_file());
    assert!(
        std::fs::read_to_string(dir.path().join("lib.rs"))
            .unwrap()
            .contains("    9\n")
    );
}

#[tokio::test]
async fn live_steps_focus_artifacts_and_ask_question() {
    let dir = tempdir().expect("tempdir");
    init_temp_git_repo(dir.path()).await;

    let state = MockLlmState::new(32768);
    // Turn 1 (PLAN): update_focus + update_steps + ask_question
    state.push_reply(MockReply::Text {
        content: concat!(
            "<tool_call>\n{\"name\":\"update_focus\",\"arguments\":{\"focus\":\"Clarifying output format\"}}\n</tool_call>\n",
            "<tool_call>\n{\"name\":\"update_steps\",\"arguments\":{\"steps\":[{\"title\":\"Ask user\",\"status\":\"in_progress\"},{\"title\":\"Write spec\",\"status\":\"pending\"},{\"title\":\"Legacy cleanup\",\"status\":\"skipped\"}]}}\n</tool_call>\n",
            "<tool_call>\n{\"name\":\"ask_question\",\"arguments\":{\"questions\":[{\"question\":\"Which format?\",\"options\":[\"JSON\",\"TOML\"]}]}}\n</tool_call>"
        ).to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 700,
        cached_tokens: 0,
        completion_tokens: 50,
    });
    // Turn 2 (PLAN): artifact_write with request_feedback = true -> receives Feedback("Add examples")
    state.push_reply(MockReply::Text {
        content: "<tool_call>\n{\"name\":\"artifact_write\",\"arguments\":{\"name\":\"design.md\",\"content\":\"# Design v1\",\"summary\":\"Initial design\",\"user_facing\":true,\"request_feedback\":true}}\n</tool_call>".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 900,
        cached_tokens: 600,
        completion_tokens: 40,
    });
    // Turn 3 (PLAN): artifact_write v2 -> Proceed, plus update_steps done + direct answer
    state.push_reply(MockReply::Text {
        content: concat!(
            "<tool_call>\n{\"name\":\"artifact_write\",\"arguments\":{\"name\":\"design.md\",\"content\":\"# Design v2\\nExamples included.\",\"summary\":\"Updated design\",\"user_facing\":true,\"request_feedback\":true}}\n</tool_call>\n",
            "<tool_call>\n{\"name\":\"update_steps\",\"arguments\":{\"steps\":[{\"title\":\"Ask user\",\"status\":\"done\"},{\"title\":\"Write spec\",\"status\":\"done\"},{\"title\":\"Legacy cleanup\",\"status\":\"skipped\"}]}}\n</tool_call>"
        ).to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 1100,
        cached_tokens: 800,
        completion_tokens: 50,
    });
    // Turn 4 (PLAN): direct answer
    state.push_reply(MockReply::Text {
        content: "Design approved with TOML format and examples.".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 1200,
        cached_tokens: 950,
        completion_tokens: 20,
    });

    let server = start_mock_server(Arc::clone(&state)).await;
    let mut cfg = Config::default();
    cfg.planner.base_url = server.base_url.clone();
    cfg.executor.base_url = server.base_url.clone();

    let interaction = Arc::new(ScriptedTestInteraction::new(
        vec![vec![QuestionAnswer {
            question: "Which format?".to_owned(),
            selected: vec!["TOML".to_owned()],
        }]],
        vec![
            ArtifactFeedbackDecision::Feedback("Add examples".to_owned()),
            ArtifactFeedbackDecision::Proceed,
        ],
    ));
    let approver = Arc::new(StaticTestApprover { allow_tier3: false });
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
    .expect("create");

    let out = orch
        .run_task("Design config spec", None)
        .await
        .expect("run");
    assert_eq!(out.final_phase, Phase::Done);
    assert_eq!(orch.focus.as_deref(), Some("Clarifying output format"));

    let todo = std::fs::read_to_string(orch.session_dir.join("todo.md")).unwrap();
    assert!(todo.contains("[x] 1. Ask user (done)"));
    assert!(todo.contains("[x] 2. Write spec (done)"));
    assert!(todo.contains("[-] 3. Legacy cleanup (skipped)"));

    let art =
        std::fs::read_to_string(orch.session_dir.join("artifacts").join("design.md")).unwrap();
    assert!(art.contains("Examples included."));
}

#[tokio::test]
async fn async_background_task_manage_task_and_reactive_wakeup() {
    let dir = tempdir().expect("tempdir");
    init_temp_git_repo(dir.path()).await;

    let state = MockLlmState::new(32768);
    // Turn 1 (PLAN): exit_plan_mode -> EXEC
    state.push_reply(MockReply::Text {
        content: "<tool_call>\n{\"name\":\"exit_plan_mode\",\"arguments\":{\"plan\":\"Run background check\"}}\n</tool_call>".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 700,
        cached_tokens: 0,
        completion_tokens: 20,
    });
    // Turn 2 (EXEC): background shell_exec with wait_ms = 50
    #[cfg(windows)]
    let bg_cmd = "ping -n 2 127.0.0.1 >nul & echo bg_job_done";
    #[cfg(not(windows))]
    let bg_cmd = "sleep 0.3; echo bg_job_done";
    state.push_reply(MockReply::Text {
        content: format!("<tool_call>\n{{\"name\":\"shell_exec\",\"arguments\":{{\"command\":\"{bg_cmd}\",\"wait_ms\":50,\"summary\":\"bg echo\"}}}}\n</tool_call>"),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 800,
        cached_tokens: 500,
        completion_tokens: 30,
    });
    // Turn 3 (EXEC): end turn with no tool calls -> orchestrator waits reactively for background task wakeup!
    state.push_reply(MockReply::Text {
        content: "Waiting for background task notification.".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 900,
        cached_tokens: 650,
        completion_tokens: 15,
    });
    // Turn 4 (EXEC after wakeup): check manage_task list and finish
    state.push_reply(MockReply::Text {
        content: "<tool_call>\n{\"name\":\"manage_task\",\"arguments\":{\"action\":\"list\"}}\n</tool_call>\n<tool_call>\n{\"name\":\"task_complete\",\"arguments\":{\"summary\":\"Background task completed reactively.\"}}\n</tool_call>".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 1050,
        cached_tokens: 800,
        completion_tokens: 30,
    });

    let server = start_mock_server(Arc::clone(&state)).await;
    let mut cfg = Config::default();
    cfg.planner.base_url = server.base_url.clone();
    cfg.executor.base_url = server.base_url.clone();

    let (tx, mut rx) = mpsc::unbounded_channel::<UiEvent>();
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

    let out = orch
        .run_task("Run background echo task", Some(tx))
        .await
        .expect("run");
    assert_eq!(out.final_phase, Phase::Done);

    let mut saw_notif = false;
    while let Ok(ev) = rx.try_recv() {
        if let UiEvent::SystemNotification { title, .. } = ev
            && title.contains("task-1")
        {
            saw_notif = true;
        }
    }
    assert!(saw_notif, "expected reactive task completion notification");

    // Verify the wakeup <SYSTEM_MESSAGE> delivered bg_job_done to the LLM on Turn 4!
    let reqs = state.chat_requests();
    let last_msgs = serde_json::to_string(&reqs[3]["messages"]).unwrap();
    assert!(last_msgs.contains("bg_job_done"));
}

#[tokio::test]
async fn schedule_timer_early_cancel_and_status_kill() {
    let dir = tempdir().expect("tempdir");
    let hub = MessageHub::new(dir.path().join("messages"));
    hub.register_inbox("coord");
    let tm = TaskManager::new(dir.path().join("tasks"), hub.clone());

    // 1. Timer with timer_condition="any" cancels early when another message arrives.
    let timer_id = tm.schedule_timer(30, "should not fire".to_owned(), "any", "coord");
    tokio::time::sleep(Duration::from_millis(40)).await;
    hub.post(AgentMessage::new(
        "sub-1",
        "coord",
        MessagePriority::High,
        "early wakeup",
        "done",
        false,
    ));
    tokio::time::sleep(Duration::from_millis(80)).await;
    let (info, _) = tm.status(&timer_id).expect("status");
    assert_ne!(
        info.state,
        dubu_kimchi_core::runtime::tasks::TaskState::Running
    );

    // 2. One-shot timer with timer_condition="never" fires and delivers prompt.
    let _ = hub.drain_pending("coord").await;
    let timer2 = tm.schedule_timer(1, "wake now".to_owned(), "never", "coord");
    let msg = hub
        .wait_next("coord", Duration::from_secs(3))
        .await
        .expect("timer2 must fire");
    assert_eq!(msg.sender, timer2);
    assert_eq!(msg.content, "wake now");

    // 3. Long-running background command can be killed via TaskManager::kill.
    #[cfg(windows)]
    let long_cmd = "ping -n 20 127.0.0.1 >nul";
    #[cfg(not(windows))]
    let long_cmd = "sleep 20";
    let res = tm
        .spawn_or_run(
            long_cmd,
            Some("long"),
            dir.path(),
            Duration::from_secs(30),
            None,
            Some(50),
            false,
            None,
            "coord",
        )
        .await
        .expect("spawn");
    let task_id = match res {
        dubu_kimchi_core::runtime::tasks::SpawnCommandResult::Backgrounded { task_id, .. } => {
            task_id
        }
        _ => panic!("expected backgrounded"),
    };
    tm.kill(&task_id).expect("kill");
    tokio::time::sleep(Duration::from_millis(80)).await;
    let (kinfo, _) = tm.status(&task_id).expect("status");
    assert_eq!(
        kinfo.state,
        dubu_kimchi_core::runtime::tasks::TaskState::Killed
    );
}

#[tokio::test]
async fn persistent_subagents_research_readonly_and_messaging() {
    let dir = tempdir().expect("tempdir");
    init_temp_git_repo(dir.path()).await;

    let sub_state = MockLlmState::new(32768);
    // Subagent initial prompt: tries fs_edit (refused in read-only!) then fs_read, then answers directly.
    sub_state.push_reply(MockReply::Text {
        content: "<tool_call>\n{\"name\":\"fs_edit\",\"arguments\":{\"path\":\"lib.rs\",\"content\":\"hacked\"}}\n</tool_call>".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 500,
        cached_tokens: 0,
        completion_tokens: 20,
    });
    sub_state.push_reply(MockReply::Text {
        content:
            "<tool_call>\n{\"name\":\"fs_read\",\"arguments\":{\"path\":\"lib.rs\"}}\n</tool_call>"
                .to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 600,
        cached_tokens: 400,
        completion_tokens: 20,
    });
    sub_state.push_reply(MockReply::Text {
        content: "lib.rs defines val() returning 1.".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 700,
        cached_tokens: 550,
        completion_tokens: 20,
    });
    // Subagent follow-up message reply (reusing same conversationId):
    sub_state.push_reply(MockReply::Text {
        content: "Follow-up confirmed: return type is i32.".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 800,
        cached_tokens: 650,
        completion_tokens: 20,
    });

    let parent_state = MockLlmState::new(32768);
    // Parent Turn 1 (PLAN): invoke research subagent
    parent_state.push_reply(MockReply::Text {
        content: "<tool_call>\n{\"name\":\"subagent_invoke\",\"arguments\":{\"type_name\":\"research\",\"role\":\"Code Researcher\",\"prompt\":\"Inspect lib.rs\"}}\n</tool_call>".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 600,
        cached_tokens: 0,
        completion_tokens: 30,
    });
    // Parent Turn 2 (PLAN): wait reactively for subagent completion
    parent_state.push_reply(MockReply::Text {
        content: "Waiting for researcher.".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 700,
        cached_tokens: 500,
        completion_tokens: 15,
    });
    // Parent Turn 3 (PLAN after wakeup): list subagents & kill_all, then answer directly!
    parent_state.push_reply(MockReply::Text {
        content: "<tool_call>\n{\"name\":\"subagent_manage\",\"arguments\":{\"action\":\"list\"}}\n</tool_call>\n<tool_call>\n{\"name\":\"subagent_manage\",\"arguments\":{\"action\":\"kill_all\"}}\n</tool_call>".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 900,
        cached_tokens: 700,
        completion_tokens: 25,
    });
    parent_state.push_reply(MockReply::Text {
        content: "Researcher reported val() returning 1 and read-only guard held.".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 1000,
        cached_tokens: 800,
        completion_tokens: 20,
    });

    let sub_srv = start_mock_server(Arc::clone(&sub_state)).await;
    let parent_srv = start_mock_server(Arc::clone(&parent_state)).await;

    let mut cfg = Config::default();
    cfg.planner.base_url = parent_srv.base_url.clone();
    cfg.executor.base_url = parent_srv.base_url.clone();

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

    // Point subagent manager's sub-orchestrator config at sub_srv by overriding orch.subagents via a dedicated config:
    let mut sub_cfg = orch.config.clone();
    sub_cfg.planner.base_url = sub_srv.base_url.clone();
    sub_cfg.executor.base_url = sub_srv.base_url.clone();
    orch.executor.subagents = Arc::new(dubu_kimchi_core::runtime::subagents::SubagentManager::new(
        sub_cfg,
        orch.worktree.clone(),
        orch.repo_root.clone(),
        orch.session_dir.clone(),
        orch.hub.clone(),
        Arc::clone(&orch.executor.approver),
        Arc::clone(&orch.executor.interaction),
    ));
    orch.subagents = Arc::clone(&orch.executor.subagents);

    let out = orch
        .run_task("Research lib.rs safely", None)
        .await
        .expect("run");
    assert_eq!(out.final_phase, Phase::Done);
    // Ensure read-only research subagent did NOT overwrite lib.rs!
    assert_eq!(
        std::fs::read_to_string(dir.path().join("lib.rs")).unwrap(),
        "pub fn val() -> i32 {\n    1\n}\n"
    );
}

#[tokio::test]
async fn session_persistence_and_resume() {
    let dir = tempdir().expect("tempdir");
    init_temp_git_repo(dir.path()).await;

    let state = MockLlmState::new(32768);
    // Session 1: update_steps + direct answer
    state.push_reply(MockReply::Text {
        content: "<tool_call>\n{\"name\":\"update_steps\",\"arguments\":{\"steps\":[{\"title\":\"Step 1\",\"status\":\"done\"},{\"title\":\"Step 2\",\"status\":\"pending\"}]}}\n</tool_call>".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 600,
        cached_tokens: 0,
        completion_tokens: 20,
    });
    state.push_reply(MockReply::Text {
        content: "Step 1 complete.".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 700,
        cached_tokens: 500,
        completion_tokens: 10,
    });
    // Resumed session: updates Step 2 to done + finishes
    state.push_reply(MockReply::Text {
        content: "<tool_call>\n{\"name\":\"update_steps\",\"arguments\":{\"steps\":[{\"title\":\"Step 1\",\"status\":\"done\"},{\"title\":\"Step 2\",\"status\":\"done\"}]}}\n</tool_call>".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 900,
        cached_tokens: 700,
        completion_tokens: 20,
    });
    state.push_reply(MockReply::Text {
        content: "Step 2 also complete.".to_owned(),
        reasoning: None,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 1000,
        cached_tokens: 850,
        completion_tokens: 10,
    });

    let srv = start_mock_server(Arc::clone(&state)).await;
    let mut cfg = Config::default();
    cfg.planner.base_url = srv.base_url.clone();
    cfg.executor.base_url = srv.base_url.clone();

    let approver: dubu_kimchi_core::sandbox::policy::SharedApprover =
        Arc::new(StaticTestApprover { allow_tier3: false });
    let mut orch1 = Orchestrator::create(
        cfg.clone(),
        dir.path(),
        Arc::clone(&approver),
        OrchestratorOptions {
            stream: false,
            ..OrchestratorOptions::default()
        },
    )
    .await
    .expect("create");
    let out1 = orch1.run_task("Run step 1", None).await.expect("run 1");
    let sid = out1.session_id.clone();

    let sessions = list_sessions(dir.path()).expect("list_sessions");
    assert_eq!(sessions.len(), 1);
    assert_eq!(sessions[0].session_id, sid);
    assert_eq!(sessions[0].steps_done, 1);
    assert_eq!(sessions[0].steps_total, 2);

    let mut orch2 = Orchestrator::resume(
        cfg,
        dir.path(),
        &sid,
        approver,
        Arc::new(HeadlessInteraction),
        OrchestratorOptions {
            stream: false,
            ..OrchestratorOptions::default()
        },
    )
    .await
    .expect("resume");
    assert_eq!(orch2.steps.len(), 2);
    let out2 = orch2.run_task("Finish step 2", None).await.expect("run 2");
    assert_eq!(out2.final_phase, Phase::Done);

    let sessions_after = list_sessions(dir.path()).expect("list_sessions");
    assert_eq!(sessions_after[0].steps_done, 2);
}
