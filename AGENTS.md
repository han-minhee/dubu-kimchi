# Dubu Kimchi

Pure-Rust Antigravity-class local-LLM coding agent harness.

- Keep `dubu-kimchi` 100% pure Rust (`Cargo.toml` workspace). Do not add C-compiled crates (`tree-sitter` C bindings, `rusqlite`, `openssl-sys`, `ring`, `aws-lc-sys`).
- Maintain byte-for-byte prefix invariance (`FrozenPrefix` SHA-256) and canonical JSON key ordering across `PLAN -> EXEC -> RECOVER` transitions.
- Never silently mutate or truncate system prefixes; compact only at epoch boundaries via observation masking and append refreshed state tails after compaction.
- Keep OpenAI-compatible tool calls paired with their executed results across replay and compaction. See [tool history](README.md#openai-compatible-tool-history).
- Preserve failed swarm worktrees and worker changes for review. See the [swarm workflow](README.md#parallel-workers).
- Research sessions use the read-only runner and validated public page reader. Keep source passages and intermediate review notes outside system messages and apply JSON response schemas only to research calls on supported backends. See [Deep Research](README.md#deep-research).
- Verify changes with `cargo fmt --all -- --check`, `cargo clippy --locked --workspace --all-targets -- -D warnings`, and `cargo test --locked --workspace` (`scripts/check.sh`; iterate with `.cargo/config.toml` `*-short` aliases).
- Use the [OpenRouter smoke profile](README.md#openrouter-orchestration-smoke-test) with synthetic fixtures for hosted orchestration tests.
