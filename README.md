# Dubu Kimchi

Pure-Rust, Antigravity-class coding agent harness optimized for local LLMs (`vLLM`, `llama.cpp`, `Ollama`, `dubu-server`, and OpenAI-compatible endpoints).

## Architecture

- **Deterministic State Machine**: `PLAN` (read-only inspection) -> `EXEC` (Hashline edits, sandboxed execution, `/swarm` dispatch) -> `RECOVER` (automatic escalation on consecutive edit rejections, test failures, or empty/truncated stalls).
- **Serving Topologies**:
  - `single_model_adaptive`: keeps one hybrid MoE / reasoning model resident, switching thinking effort across `PLAN`/`EXEC`/`RECOVER` while preserving Token-0 KV prefix cache.
  - `sleep_swapped_dual`: swaps planner and executor models via vLLM Sleep Mode (`/sleep`, `/wake_up`) or `dubu-server` residency endpoints (`/admin/v1/models/{id}/unload`, `/admin/v1/models/{id}/load`).
- **Five Local-Efficiency Pillars**:
  1. **Hashline + Structure-Aware Editing**: `line:hash4|` anchors with deterministic indentation recovery, AdaEdit symbol `block_edit`, and small-file `full_rewrite`.
  2. **KV-Cache-First Epoch Observation Masking**: frozen SHA-256-verified prefix, append-only intra-epoch turns, trailing `M`-turn verbatim window, disk-backed observation spillover, and tail-injected `AGENTS.md` / `todo.md` / worktree context.
  3. **Structural Tag Decoding & Preflight**: XGrammar 2 `structural_tag` descriptors (vLLM), GBNF grammars (`llama.cpp`), active `n_ctx` / `max_model_len` preflight checks, output-token headroom reservation, and severed/empty-turn detection.
  4. **Hardware-Aware Context Caps**: configurable `target_context_tokens`, `min_output_headroom`, and `epoch_compaction_threshold`.
  5. **OS Sandboxing & Egress Proxy**: Windows Job Objects / Linux `bwrap` / macOS `sandbox-exec`, 3-tier risk classification, Unicode tag/BiDi sanitization, and loopback HTTP/CONNECT egress allowlist proxy.
- **Parallel `/swarm`**: isolates subtasks in `git worktree` checkouts and validates worker completion against planner-defined JSON Schemas via `submit_results`.

## Quick Start

```bash
# Responsive TUI (auto-defaults to local dubu serve at http://127.0.0.1:13828)
cargo run -p dubu-kimchi-cli

# Line-based streaming REPL
cargo run -p dubu-kimchi-cli -- --plain

# Override any setting with -s/--set or a TOML file (-c/--config)
cargo run -p dubu-kimchi-cli -- -c dubu-kimchi.toml doctor

# Remote Web UI + API daemon
cargo run -p dubu-kimchi-cli -- serve --bind 127.0.0.1:7842 --open

# Attach TUI remotely to a running Web UI daemon
cargo run -p dubu-kimchi-cli -- --remote http://127.0.0.1:7842 --token <token>

# Headless NDJSON single task
cargo run -p dubu-kimchi-cli -- --json run "Add unit tests for parser"
```

Set `native_tools = true` on an `open_ai_compat` endpoint to forward canonical
OpenAI function `tools` schemas to providers that require them, and configure
`max_rate_limit_retries` / `max_retry_delay_secs` to bound automatic retries on
transient `429` / `5xx` responses (while failing fast on hard quota errors).

## OpenCode Go, API Limits, and Vision

Use [dubu-kimchi.opencode-go.example.toml](dubu-kimchi.opencode-go.example.toml) to run `kimi-k3.1-pro` (`send_temperature = false`) as the `PLAN`/`RECOVER` orchestrator and `glm-5.3` (text-only) as the `EXEC`, research-subagent, and `/swarm` worker over `https://opencode.ai/inference/go/openai/v1` with `x-opencode-session` and custom `User-Agent` headers:

```bash
export OPENCODE_API_KEY="oc_..."
cargo run -p dubu-kimchi-cli -- -c dubu-kimchi.opencode-go.example.toml doctor --preflight-only
cargo run -p dubu-kimchi-cli -- -c dubu-kimchi.opencode-go.example.toml doctor --limits-only
cargo run -p dubu-kimchi-cli -- -c dubu-kimchi.opencode-go.example.toml run --image ui.png "Inspect the layout issue and fix it"
```

- **Shared Pool & Per-Model Limits (`[api_limits]`, `[*.limits]`)**: Tracks session and rolling 5-hour / Monday-00:00-UTC weekly / monthly USD & request budgets in `.dubu-kimchi/api-usage-ledger.jsonl`, queries optional live remote meters via `api_limits.usage_url` (`https://opencode.ai/inference/go/v1/usage`) in `dubu-kimchi limits`, enforces shared and per-role concurrency / RPM / `min_delay_ms` pacing, clamps thinking effort (`supported_thinking_efforts`, e.g., GLM-5.3's `low` / `high` / `max`), caps `max_output_tokens` and `target_context_tokens`, and routes compaction (`compaction_use_executor = true`) and read-only research subagents (`research_subagents_use_executor = true`) to the cheaper worker model. `on_limit_reached` supports `fail`, `warn`, or `downgrade_to_executor`.
- **Multimodal Vision (`[vision]`, `[*.vision]`, `fs_read_image`)**: Supports PNG, JPEG, GIF, and WebP images via `--image`, Web `images`, and the `fs_read_image` tool with size limits (`max_image_bytes`), per-request image caps (`max_images_per_request`), automatic epoch compaction masking of old images, and `routing` (`active_endpoint`, `planner`, `executor`, `dedicated`) so text-only workers like `glm-5.3` automatically delegate visual inspection to `kimi-k3.1-pro` (or an optional dedicated `glm-5.3-flash` helper).

## Deep Research

Configure your SearXNG instance in `dubu-kimchi.toml`. Enable `json` in its `search.formats` and put system curl 7.70 or newer on PATH. Kimchi sends queries to this instance and reads public HTTP(S) HTML and plain-text pages. The configured planner receives extracted passages and writes the report.

```toml
[research]
searxng_url = "http://127.0.0.1:8888"
max_rounds = 3
max_queries = 12
max_pages = 20
max_passage_chars = 4000
review_windows_tokens = [512, 1536]
```

```bash
dubu-kimchi research "How do sodium-ion and lithium-ion batteries compare for stationary storage?"
dubu-kimchi research --review-plan "Which findings have been independently replicated?"
dubu-kimchi --json research "What changed in the latest trials?"
```

Select **Deep Research** in the browser, or enter `/research [--review-plan] <question>` in the local TUI, remote TUI, or REPL. Research starts immediately by default. With plan review enabled, approve the proposed queries, replace them with queries separated by `|`, or stop. The CLI review option requires a terminal.

For llama.cpp, set the planner backend to `llama_cpp` to constrain research responses to JSON. Lower `max_passage_chars` on slow local models to limit how much text from each page reaches the planner.

After searching, the runner reviews the sources once per entry in `review_windows_tokens`. Each entry caps the estimated source text tokens for that pass, subject to the planner's context budget. A pass carries forward compact, cited findings and ranks new excerpts using the prior pass's open questions. The final report checks those notes against the sources. Session detail records completed reviews. Set `review_windows_tokens = []` for a single synthesis call.

The runner reserves part of the query and page budgets for later rounds. When it finds gaps, it schedules focused follow-up searches. It stops when the question is covered, a configured limit is reached, or the session times out. PDFs and pages requiring JavaScript are skipped. The browser shows source links and offers a Markdown download. Find the saved report at `.dubu-kimchi/sessions/<id>/artifacts/research-report.md`. Reopen the result with `dubu-kimchi sessions resume <id>` or `/resume <id>` in the REPL. Session details include the plan, queries, source passages, and progress.

Browser and remote TUI clients can disconnect and reopen a daemon-owned session. Use **Stop research** in the browser, `/stop` in the TUI, or Ctrl+C during a CLI or REPL run. Stopping preserves the evidence gathered so far.

API clients start a session with `POST /api/sessions` and `{"mode":"research","prompt":"Your question","review_plan":false}`. Follow `research` UI events on the existing event stream or read `snapshot.research` from session detail. Send `{"prompt":"/stop"}` to the session prompt endpoint to cancel.

### OpenRouter orchestration smoke test

The [smoke profile](dubu-kimchi.openrouter.example.toml) uses Flint 1.1
for PLAN and RECOVER, Particle-1 for EXEC, and Gemma 4 31B for swarm workers.
All three IDs select OpenRouter's free variants. Switch the executor and
swarm model IDs in a copy of the profile to try Gemma in EXEC.

Set `OPENROUTER_API_KEY` in the adapter's environment, then start the
loopback HTTPS adapter with Python 3.11 or newer. The adapter checks the
model IDs and pricing against OpenRouter's catalog at startup.

```sh
python scripts/openrouter-smoke-proxy.py dubu-kimchi.openrouter.example.toml
```

In another terminal, run the CLI against a scratch directory with a
synthetic `marker.txt`. Use the same config file for the adapter and CLI.

```sh
cargo run -p dubu-kimchi-cli -- -c dubu-kimchi.openrouter.example.toml doctor --preflight-only
cargo run -p dubu-kimchi-cli -- -c dubu-kimchi.openrouter.example.toml --workdir <scratch-dir> run "In PLAN, read marker.txt and submit its token in the plan. In EXEC, call task_complete with that token."
```

Inspect the `PLAN -> EXEC` event and the final summary for the marker.
Free-tier provider limits can return HTTP 429.

To test a swarm worker, use a synthetic Git repository with an initial commit.
Save this specification as `smoke-swarm.toml`.

```toml
[[tasks]]
id = "schema-check"
prompt = "Call submit_results with a results object containing marker = KIMCHI_SWARM."
output_schema = { type = "object", required = ["marker"], properties = { marker = { type = "string", enum = ["KIMCHI_SWARM"] } } }
```

```sh
cargo run -p dubu-kimchi-cli -- -c dubu-kimchi.openrouter.example.toml --workdir <scratch-git-repo> swarm smoke-swarm.toml
```

### TUI Keybindings

- `Tab`: Cycle focus across visible panes (`Prompt`, `Sessions`, `Chat`, `Inspector`)
- `Ctrl+B` / `Ctrl+I`: Toggle Sessions sidebar / Inspector pane
- `Alt+1`..`Alt+3` (or `[` / `]` outside Prompt): Switch Inspector tabs (`Plan`, `Activity`, `Stats`)
- `Ctrl+N`: New session | `Ctrl+T`: Toggle `<think>` blocks | `Ctrl+E`: Cycle thinking effort | `Ctrl+P`: Cycle permission mode | `Ctrl+H` / `?`: Help | `Ctrl+Q`: Quit

Verify the workspace:

```bash
bash scripts/check.sh
```

## License

Dual-licensed under the [MIT License](LICENSE-MIT) or the [Apache License, Version 2.0](LICENSE-APACHE) (`MIT OR Apache-2.0`), at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.

The `DUBU` and `Dubu` marks, `Dubu Kimchi`, and official logo/icon artwork are reserved trademarks of Han, Minhee; see [TRADEMARKS.md](TRADEMARKS.md) and [NOTICE](NOTICE).
