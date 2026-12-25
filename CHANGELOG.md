# Changelog

All notable changes to `dubu-kimchi` are documented in this file.

## [Unreleased]

### Added

- **Granular permissions & persistent grants**: Added `[permissions]` `allow`/`ask`/`deny` rules (`deny > ask > allow`, boundary-checked shell prefixes and metacharacter guards), `ApprovalScope` (`once`/`session`/`persist_pattern`) saved to `.dubu-kimchi/permissions.local.toml`, fail-closed `sandbox_require_isolation`, and `egress.blocked_localhost_ports`.
- **Lifecycle hooks**: Added argv-direct `[[hooks]]` (plus `.dubu-kimchi/hooks.toml`) for `pre_tool_use`, `post_tool_use`, `pre_compact`, and `stop` with canonical JSON stdin, bounded timeout/output, and `fail_closed` control.
- **Edit ergonomics & unified diffs**: Added `search_replace` fallback (`old_text`/`new_text`) to `fs_edit`, pure-Rust unified diff computation (`EditOutcome.diff` and `UiEvent::FileDiff`), tool-output spillover to session `obs/`, and parallel read-only tool batching.
- **Turn checkpoints & session branching**: Added content-addressed pre-edit file checkpoints (`checkpoints/`), `Orchestrator::{list_checkpoints, rewind, redo}`, `sessions list -q`, `sessions export`, `sessions fork`, and `sessions delete`, plus REPL `/undo`, `/redo`, `/fork`, `/diff`, and `/export`.
- **Hierarchical rules, custom commands & `@file` mentions**: Added global rule/skill discovery, `AGENTS.override.md` precedence, lazy per-epoch nested subdirectory rules, custom `.dubu-kimchi/commands/**/*.md` (and global `commands/**/*.md`) recipes with `$ARGUMENTS`/`$1`..`$9`, `/skill:<name>` invocation, and worktree-confined `@path[:start-end]` expansion.
- **Cancellation, plan review & prompt-cache hints**: Wired `watch::Receiver<bool>` cancellation into `Orchestrator`, CLI `run` / `sessions resume`, and daemon/UI controls; added `orchestrator.plan_review_policy` (`request_review`), automatic `walkthrough.md` artifacts, and endpoint `cache_prompt` / `keep_alive` / `prompt_cache_key` hints.
- **CLI, REPL, TUI & Web parity**: Enabled hierarchical config auto-discovery (`Config::load_with_discovery`), validated `--thinking`, added `--plan-only`/`--exec`/`--thinking`/`--image` to `sessions resume`, honored `--json` in `sessions trace` and `bench`, streamed live `UiEvent`s for `swarm` / `/swarm`, rendered `UiEvent::FileDiff` and cost/token/compaction/edit/shell summaries in CLI `Done` output, added `\` multiline continuation in the REPL, and brought diff/checkpoint/stats/modal/cancellation parity to the TUI and Web UI.

### Fixed

- **REPL session continuity & error handling**: Fixed `/exec` to resume the active session instead of dropping `/plan` turns/artifacts, fixed `/trace` to inspect the active resumed session, and made REPL resume/command errors non-fatal.
- **Tool-call pairing & safety**: Preserved strict OpenAI tool-call/result ordering before deferred user messages, persisted `TraceStats`/`prefix_sha256`/`plan_reviews_done` on resume, kept swarm worker `Done` events isolated from the coordinator stream, ignored tags inside fenced code blocks in the parser, and avoided holding concurrency semaphore slots during RPM pacing sleeps.

## [0.1.0] - 2026-12-23

### Highlights

- **Interfaces**: 3-pane TUI (`tui`), Web UI and API server (`web` / `serve`), streaming REPL (`repl`), and single-task headless runner (`run`) with persisted session resume and JSONL trace inspection.
- **Multi-agent & research workflows**: Parallel isolated worktree swarm (`swarm`), cited deep web research (`research`), endpoint preflight checks (`preflight`), rolling API limit tracking (`limits`), and controlled benchmark suite runner (`bench`).
- **Security & cross-platform sandboxing**: Constant-time token auth (`subtle::ConstantTimeEq`), Linux `bwrap` userns probe with `/tmp` mount ordering before worktree binds, and aligned `ratatui 0.30` / `crossterm 0.29` dependencies.
- **OpenAI-compatible & OpenCode Go support**: Dual-model configuration, rolling usage ledger, and image/vision attachments (`dubu-kimchi.opencode-go.example.toml`).
