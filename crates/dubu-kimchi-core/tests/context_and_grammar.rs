use dubu_kimchi_core::context::epoch::{ContextManager, RuntimeStateTail};
use dubu_kimchi_core::context::prefix::{FrozenPrefix, SkillIndexEntry};
use dubu_kimchi_core::context::sanitize::sanitize_untrusted_text;
use dubu_kimchi_core::llm::canonical::to_canonical_json;
use dubu_kimchi_core::llm::grammar::{build_llamacpp_gbnf, build_vllm_structural_tags};
use dubu_kimchi_core::llm::parser::parse_assistant_turn;
use dubu_kimchi_core::tools::registry::{builtin_tool_specs, tools_for_phase};
use dubu_kimchi_core::types::Phase;
use serde_json::json;
use tempfile::tempdir;

#[test]
fn canonical_json_and_frozen_prefix_invariant_across_phases() {
    let a = json!({"z": [1, {"b": 2, "a": 1}], "a": true});
    let b = json!({"a": true, "z": [1, {"a": 1, "b": 2}]});
    assert_eq!(to_canonical_json(&a), to_canonical_json(&b));

    let specs = builtin_tool_specs();
    let skills = vec![SkillIndexEntry {
        name: "rust-test".to_owned(),
        description: "Run cargo tests".to_owned(),
    }];
    let p1 = FrozenPrefix::build(&skills, &specs);
    let p2 = FrozenPrefix::build(&skills, &specs);
    assert_eq!(p1.sha256, p2.sha256);
    p1.verify_invariant().expect("prefix invariant");
}

#[test]
fn epoch_observation_masking_preserves_trailing_window_and_appends_tail() {
    let dir = tempdir().expect("tempdir");
    let specs = builtin_tool_specs();
    let prefix = FrozenPrefix::build(&[], &specs);
    let initial_sha = prefix.sha256.clone();
    let mut ctx = ContextManager::new(prefix, 2, 100, dir.path().join("obs"));

    let tail = RuntimeStateTail {
        phase: Phase::Exec,
        repo_root: dir.path().to_path_buf(),
        worktree_path: dir.path().to_path_buf(),
        git_branch: "feat/initial-harness".to_owned(),
        dirty_files: vec!["src/main.rs".to_owned()],
        pinned_rules: "Do not add C dependencies.".to_owned(),
        todo_markdown: "- [~] 1. Update parser".to_owned(),
        allowed_tool_names: vec!["fs_read".to_owned(), "fs_edit".to_owned()],
        focus: None,
        steps: Vec::new(),
        active_background_tasks: 0,
        active_subagents: 0,
    };

    ctx.append_user("Implement feature X");
    ctx.append_assistant("Reading file");
    ctx.append_tool_observation(
        "t1",
        "fs_read",
        Some("src/main.rs:1-50".to_owned()),
        "line\n".repeat(120),
        false,
    );
    ctx.append_assistant("Running tests");
    ctx.append_tool_observation(
        "t2",
        "shell_exec",
        Some("cargo test".to_owned()),
        format!("error[E0308]: mismatched types\n{}", "detail ".repeat(40)),
        true,
    );

    let report = ctx.maybe_compact(&tail).expect("compacts above 100 tokens");
    assert_eq!(report.epoch, 1);
    assert_eq!(report.masked_turns, 1);
    assert_eq!(ctx.prefix.sha256, initial_sha);

    let msgs = ctx.build_messages();
    assert_eq!(msgs[0].role, "system");
    // Older observation masked & spilled
    assert!(msgs[3].content.contains("[masked obs turn=2 tool=fs_read"));
    // Recent trailing observation & error trace preserved verbatim
    assert!(msgs[5].content.contains("error[E0308]: mismatched types"));
    // Refreshed state tail appended at end
    let tail_msg = msgs.last().expect("tail");
    assert!(tail_msg.content.contains("Do not add C dependencies."));
    assert!(tail_msg.content.contains("- [~] 1. Update parser"));
    assert!(tail_msg.content.contains("feat/initial-harness"));
}

#[test]
fn sanitizer_and_structural_grammars_enforce_phase_and_safety() {
    let dirty = "normal text\u{E0020}\u{E0069}\u{202E}hidden";
    let san = sanitize_untrusted_text(dirty);
    assert_eq!(san.clean, "normal texthidden");
    assert_eq!(san.stripped_count, 3);

    let specs = builtin_tool_specs();
    let plan_tools = tools_for_phase(&specs, Phase::Plan, false);
    let tags = build_vllm_structural_tags(&plan_tools);
    let tags_str = serde_json::to_string(&tags).unwrap();
    assert!(tags_str.contains("plan_submit"));
    assert!(!tags_str.contains("fs_edit"));
    assert!(!tags_str.contains("shell_exec"));

    let gbnf = build_llamacpp_gbnf(&plan_tools);
    assert!(gbnf.contains("plan_submit"));
    assert!(!gbnf.contains("shell_exec"));

    let parsed = parse_assistant_turn(
        "<think>reasoning</think><tool_call>\n{\"name\":\"plan_submit\",\"arguments\":{\"summary\":\"ok\",\"steps\":[]}}\n</tool_call>",
        None,
        &[],
        Some("stop"),
    );
    assert_eq!(parsed.thinking.as_deref(), Some("reasoning"));
    assert_eq!(parsed.tool_calls.len(), 1);
    assert!(!parsed.truncated_tool_call);
    assert!(!parsed.is_empty);

    let severed = parse_assistant_turn(
        "<tool_call>\n{\"name\":\"fs_edit\"",
        None,
        &[],
        Some("length"),
    );
    assert!(severed.truncated_tool_call);

    let empty = parse_assistant_turn("<think>hmm</think>   ", None, &[], Some("stop"));
    assert!(empty.is_empty);
}
