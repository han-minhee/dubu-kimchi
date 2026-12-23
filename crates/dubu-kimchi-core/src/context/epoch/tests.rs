use tempfile::tempdir;

use super::*;

#[test]
fn epoch_compaction_masks_old_observations_and_appends_refreshed_tail() {
    let dir = tempdir().expect("tempdir");
    let prefix = FrozenPrefix::build(&[], &[]);
    let mut ctx = ContextManager::new(prefix, 2, 100, dir.path().join("obs"));

    let tail = RuntimeStateTail {
        phase: Phase::Exec,
        repo_root: dir.path().to_path_buf(),
        worktree_path: dir.path().to_path_buf(),
        git_branch: "feat/test".to_owned(),
        dirty_files: vec!["src/lib.rs".to_owned()],
        pinned_rules: "Always keep pure Rust.".to_owned(),
        todo_markdown: "- [ ] 1. Edit lib.rs".to_owned(),
        allowed_tool_names: vec!["fs_read".to_owned(), "fs_edit".to_owned()],
        focus: None,
        steps: Vec::new(),
        active_background_tasks: 0,
        active_subagents: 0,
    };

    ctx.append_user("Fix lib.rs");
    ctx.append_assistant("Reading lib.rs");
    ctx.append_tool_observation(
        "c1",
        "fs_read",
        Some("src/lib.rs:1-40".to_owned()),
        "x".repeat(400),
        false,
    );
    ctx.append_assistant("Got it");
    // Within trailing window M=2:
    ctx.append_tool_observation(
        "c2",
        "shell_exec",
        Some("cargo test".to_owned()),
        format!("FAILED error trace: {}", "e".repeat(250)),
        true,
    );

    let report = ctx.compact_now(&tail);
    assert_eq!(report.epoch, 1);
    assert_eq!(report.masked_turns, 1);

    let msgs = ctx.build_messages();
    // System prompt at index 0 stays untouched
    assert_eq!(msgs[0].role, "system");
    // Old observation at index 3 (1 user, 2 assistant, 3 tool obs) was masked and spilled
    assert!(
        msgs[3]
            .content
            .starts_with("[masked obs turn=2 tool=fs_read")
    );
    let spilled = dir.path().join("obs").join("turn-0002.txt");
    assert!(spilled.exists());
    // Trailing observation at index 5 stays verbatim with error trace!
    assert!(msgs[5].content.contains("FAILED error trace"));
    // Refreshed <runtime_state> tail appended at the very end (never prepended!)
    let last = msgs.last().expect("tail message");
    assert!(last.content.contains("<runtime_state>"));
    assert!(last.content.contains("Always keep pure Rust."));
    assert!(last.content.contains("feat/test"));
}

#[test]
fn compaction_accounts_for_refreshed_tail_and_skips_lone_tail_noop() {
    let dir = tempdir().expect("tempdir");
    let prefix = FrozenPrefix::build(&[], &[]);
    // Threshold where initial turns + a lone tail shouldn't thrash, and once oversized
    // with large observations, Pass C must shrink window from 10 down to 2 even with tail cost.
    let mut ctx = ContextManager::new(prefix, 10, 600, dir.path().join("obs"))
        .with_compaction_options(2, true);
    let tail = RuntimeStateTail {
        phase: Phase::Plan,
        repo_root: dir.path().to_path_buf(),
        worktree_path: dir.path().to_path_buf(),
        git_branch: "feat/test".to_owned(),
        dirty_files: Vec::new(),
        pinned_rules: "Pinned rules stay constant.".repeat(10),
        todo_markdown: String::new(),
        allowed_tool_names: vec!["fs_read".to_owned()],
        focus: None,
        steps: Vec::new(),
        active_background_tasks: 0,
        active_subagents: 0,
    };

    ctx.append_user("Goal");
    ctx.ensure_state_tail(&tail);
    ctx.append_assistant("Too brief");
    // Push estimated tokens over threshold using a small message below 160 chars + short tail.
    ctx.last_reported_prompt_tokens = 700;
    // A lone state tail with no maskable observations or think blocks must NOT trigger no-op compaction.
    assert!(ctx.maybe_compact(&tail).is_none());

    // Now add oversized tool observations so total fits within 10 turns (< observation_window_m=10)
    // and crosses threshold; Pass C must shrink trailing window toward min_win=2 accounting for tail.
    ctx.append_tool_observation(
        "t1",
        "fs_read",
        Some("a.rs".to_owned()),
        "A".repeat(1200),
        false,
    );
    ctx.append_assistant("Next");
    ctx.append_tool_observation(
        "t2",
        "fs_read",
        Some("b.rs".to_owned()),
        "B".repeat(1200),
        false,
    );
    ctx.append_assistant("More");
    ctx.append_tool_observation(
        "t3",
        "fs_read",
        Some("c.rs".to_owned()),
        "C".repeat(400),
        false,
    );

    let report = ctx
        .maybe_compact(&tail)
        .expect("should compact by shrinking window");
    assert!(report.preserved_trailing_window < 10);
    assert!(report.masked_turns >= 1);
    assert!(report.estimated_tokens_after < report.estimated_tokens_before);
}

#[test]
fn dedups_subsumed_fs_read_ranges_within_same_file() {
    let dir = tempdir().expect("tempdir");
    let prefix = FrozenPrefix::build(&[], &[]);
    let mut ctx = ContextManager::new(prefix, 10, 100, dir.path().join("obs"));
    let tail = RuntimeStateTail {
        phase: Phase::Exec,
        repo_root: dir.path().to_path_buf(),
        worktree_path: dir.path().to_path_buf(),
        git_branch: "feat/test".to_owned(),
        dirty_files: Vec::new(),
        pinned_rules: String::new(),
        todo_markdown: String::new(),
        allowed_tool_names: vec!["fs_read".to_owned()],
        focus: None,
        steps: Vec::new(),
        active_background_tasks: 0,
        active_subagents: 0,
    };

    ctx.append_user("Inspect quantize.rs");
    ctx.append_tool_observation(
        "c1",
        "fs_read",
        Some("crates/dubu-cli/src/quantize.rs:1-60".to_owned()),
        "L".repeat(400),
        false,
    );
    ctx.append_tool_observation(
        "c2",
        "fs_read",
        Some("crates/dubu-cli/src/quantize.rs:1-90".to_owned()),
        "W".repeat(500),
        false,
    );

    let report = ctx.maybe_compact(&tail).expect("subsumed range dedup");
    assert_eq!(report.deduped_observations, 1);
    let msgs = ctx.build_messages();
    assert!(msgs[2].content.contains("[superseded obs"));
    assert!(msgs[3].content.contains("WWWW"));
}

#[test]
fn calibrated_tokens_safe_split_and_deterministic_fold_preserve_invariants() {
    let dir = tempdir().expect("tempdir");
    let prefix = FrozenPrefix::build(&[], &[]);
    let initial_sha = prefix.sha256.clone();
    let mut ctx = ContextManager::new(prefix, 4, 200, dir.path().join("obs"));
    let tail = RuntimeStateTail {
        phase: Phase::Exec,
        repo_root: dir.path().to_path_buf(),
        worktree_path: dir.path().to_path_buf(),
        git_branch: "feat/compact".to_owned(),
        dirty_files: Vec::new(),
        pinned_rules: "Pure Rust only.".to_owned(),
        todo_markdown: String::new(),
        allowed_tool_names: vec!["fs_read".to_owned(), "code_outline".to_owned()],
        focus: None,
        steps: Vec::new(),
        active_background_tasks: 0,
        active_subagents: 0,
    };

    ctx.append_user("Refactor parser");
    ctx.append_tool_observation(
        "c1",
        "code_outline",
        Some("src/parser.rs".to_owned()),
        "fn parse_a()\n".repeat(30),
        false,
    );
    ctx.append_tool_observation(
        "c2",
        "code_outline",
        Some("src/parser.rs".to_owned()),
        "fn parse_a()\nfn parse_b()\n".repeat(20),
        false,
    );
    ctx.append_assistant("Calling fs_read");
    ctx.append_tool_observation(
        "c3",
        "fs_read",
        Some("src/lib.rs:1-10".to_owned()),
        "fn main() {}".to_owned(),
        false,
    );

    // Calibrate from reported prompt tokens.
    ctx.record_reported_prompt_tokens(200);
    assert!(ctx.char_estimated_tokens() > 0);

    // safe_compaction_split_index must NOT split between assistant and its tool observation.
    let split = safe_compaction_split_index(ctx.turns(), 1);
    assert_eq!(ctx.turns()[split].message.role, "assistant");

    let report = ctx
        .compact_deterministic_fold(&tail, 1, true, Some("focus on parser"))
        .expect("should fold older turns");
    assert_eq!(report.strategy, "deterministic_fold");
    assert!(report.folded_turns >= 2);
    assert!(report.manual);
    assert_eq!(report.focus_note.as_deref(), Some("focus on parser"));
    assert_eq!(ctx.prefix.sha256, initial_sha);

    let msgs = ctx.build_messages();
    assert_eq!(msgs[0].role, "system");
    assert!(msgs[1].content.contains("<compaction_checkpoint"));
    assert!(msgs[1].content.contains("focus on parser"));
    assert_eq!(msgs[2].role, "assistant");
    assert_eq!(msgs[3].role, "tool");
    assert!(msgs.last().unwrap().content.contains("<runtime_state>"));
    assert!(
        dir.path()
            .join("obs")
            .join("epoch-0001-archive.txt")
            .exists()
    );
}

#[test]
fn compact_now_never_splits_parallel_tool_batch_mid_turn() {
    let dir = tempdir().expect("tempdir");
    let prefix = FrozenPrefix::build(&[], &[]);
    let mut ctx = ContextManager::new(prefix, 2, 100, dir.path().join("obs"));
    let tail = RuntimeStateTail {
        phase: Phase::Exec,
        repo_root: dir.path().to_path_buf(),
        worktree_path: dir.path().to_path_buf(),
        git_branch: "feat/test".to_owned(),
        dirty_files: Vec::new(),
        pinned_rules: String::new(),
        todo_markdown: String::new(),
        allowed_tool_names: vec!["fs_read".to_owned()],
        focus: None,
        steps: Vec::new(),
        active_background_tasks: 0,
        active_subagents: 0,
    };

    ctx.append_user("Read files");
    ctx.append_assistant("Old read");
    ctx.append_tool_observation(
        "old1",
        "fs_read",
        Some("old.rs".into()),
        "x".repeat(300),
        false,
    );
    ctx.append_assistant("Reading batch");
    ctx.append_tool_observation(
        "c1",
        "fs_read",
        Some("retry.rs".into()),
        "retry_body_".repeat(30),
        false,
    );
    ctx.append_tool_observation(
        "c2",
        "fs_read",
        Some("notes.md".into()),
        "notes_body_".repeat(30),
        false,
    );
    ctx.append_tool_observation(
        "c3",
        "fs_read",
        Some("main.rs".into()),
        "main_body_".repeat(30),
        false,
    );

    let report = ctx.compact_now(&tail);
    assert_eq!(report.masked_turns, 1);
    let msgs = ctx.build_messages();
    // Old read (msg 3: system=0, user=1, old_asst=2, old_tool=3) must be masked,
    // while ALL three parallel tool results from the latest batch must remain unmasked.
    assert!(msgs[3].content.starts_with("[masked obs turn=2"));
    assert!(msgs[5].content.contains("retry_body_"));
    assert!(msgs[6].content.contains("notes_body_"));
    assert!(msgs[7].content.contains("main_body_"));
}
