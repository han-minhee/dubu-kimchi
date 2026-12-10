# Dubu Kimchi

Pure-Rust, Antigravity-class coding agent harness optimized for local LLMs (`vLLM`, `llama.cpp`, `Ollama`, `dubu-server`, and OpenAI-compatible endpoints).

## Architecture

- **Deterministic State Machine**: `PLAN` (read-only inspection) -> `EXEC` (Hashline edits, sandboxed execution, `/swarm` dispatch) -> `RECOVER` (automatic escalation on consecutive edit rejections, test failures, or empty/truncated stalls).
- **Serving Topologies**:
  - `single_model_adaptive`: keeps one hybrid MoE / reasoning model resident, switching thinking effort across `PLAN`/`EXEC`/`RECOVER` while preserving Token-0 KV prefix cache.
  - `sleep_swapped_dual`: swaps planner and executor models via vLLM Sleep Mode (`/sleep`, `/wake_up`) or `dubu-server` residency endpoints (`/models/unload`, `/models/load`).
- **Five Local-Efficiency Pillars**:
  1. **Hashline + Structure-Aware Editing**: `line:hash4|` anchors with deterministic indentation recovery, AdaEdit symbol `block_edit`, and small-file `full_rewrite`.
  2. **KV-Cache-First Epoch Observation Masking**: frozen SHA-256-verified prefix, append-only intra-epoch turns, trailing `M`-turn verbatim window, disk-backed observation spillover, and tail-injected `AGENTS.md` / `todo.md` / worktree context.
  3. **Structural Tag Decoding & Preflight**: XGrammar 2 `structural_tag` descriptors (vLLM), GBNF grammars (`llama.cpp`), active `n_ctx` / `max_model_len` preflight checks, output-token headroom reservation, and severed/empty-turn detection.
  4. **Hardware-Aware Context Caps**: configurable `target_context_tokens`, `min_output_headroom`, and `epoch_compaction_threshold`.
  5. **OS Sandboxing & Egress Proxy**: Windows Job Objects / Linux `bwrap` / macOS `sandbox-exec`, 3-tier risk classification, Unicode tag/BiDi sanitization, and loopback HTTP/CONNECT egress allowlist proxy.
- **Parallel `/swarm`**: isolates subtasks in `git worktree` checkouts and validates worker completion against planner-defined JSON Schemas via `submit_results`.

## Quick Start

```bash
cp dubu-kimchi.example.toml dubu-kimchi.toml
cargo run -p dubu-kimchi-cli -- preflight --config dubu-kimchi.toml

# Full 3-pane Antigravity-style TUI (local)
cargo run -p dubu-kimchi-cli -- tui --config dubu-kimchi.toml

# Remote Web UI + API daemon (also supports `serve` alias)
cargo run -p dubu-kimchi-cli -- web --bind 127.0.0.1:7842 --open

# Attach TUI remotely to a running Web UI daemon
cargo run -p dubu-kimchi-cli -- tui --remote http://127.0.0.1:7842 --token <token>

# Classic streaming line REPL or headless NDJSON run
cargo run -p dubu-kimchi-cli -- repl --config dubu-kimchi.toml
cargo run -p dubu-kimchi-cli -- run "Add unit tests for parser" --format json
```

### Parallel workers

Use a TOML spec to assign independent tasks to separate Git worktrees.

```toml
[[tasks]]
id = "notes"
prompt = "Create release-notes.txt with a one-line summary and submit its path as file."
output_schema = {type = "object", required = ["file"], properties = {file = {type = "string"}}}
```

```sh
cargo run -p dubu-kimchi-cli -- swarm --spec swarm.toml --format json
```

Kimchi prints every worker outcome and exits with status 1 if any worker
fails. Use each reported `worktree_path` to review or recover its edits.
With `cleanup_worktrees = true`, Kimchi removes clean successful worktrees.
Failed worktrees and worktrees with Git changes stay on disk.

Set `[swarm] worker_tools = ["fs_read", "fs_edit"]` in your Kimchi config
to give small local models a narrower frozen tool catalog. Workers also
receive `enter_plan_mode`, `exit_plan_mode`, and `submit_results`.
Omit `worker_tools` to use the default worker catalog.

### OpenAI-compatible tool history

With the `open_ai_compat` backend, Kimchi replays executed native and tagged
calls in an assistant message followed by their matching tool results.
Compaction keeps each replayed call with its result. Results saved by older
versions without call arguments replay as labeled text.

Set `native_tools = true` on an `open_ai_compat` endpoint to forward canonical
OpenAI function `tools` schemas to providers that require them, and configure
`max_rate_limit_retries` / `max_retry_delay_secs` to bound automatic retries on
transient `429` / `5xx` responses (while failing fast on hard quota errors).

### TUI Keybindings

- `Tab`: Cycle focus (`Prompt` -> `Sessions` -> `Chat` -> `Auxiliary`)
- `F2`..`F6`: Switch Auxiliary pane tabs (`Steps`, `Tasks`, `Subagents`, `Artifacts`, `Trace`)
- `Ctrl+N`: New session | `Ctrl+T`: Toggle `<think>` blocks | `Ctrl+E`: Cycle thinking effort | `Ctrl+P`: Cycle permission mode | `F1`: Help | `Ctrl+Q`: Quit

Verify the workspace:

```bash
bash scripts/check.sh
```

## License

Dual-licensed under the [MIT License](LICENSE-MIT) or the [Apache License, Version 2.0](LICENSE-APACHE) (`MIT OR Apache-2.0`), at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.

The `DUBU` and `Dubu` marks, `Dubu Kimchi`, and official logo/icon artwork are reserved trademarks of Han, Minhee; see [TRADEMARKS.md](TRADEMARKS.md) and [NOTICE](NOTICE).
