# Contributing

1. Keep `dubu-kimchi` 100% pure Rust (no C-compiled crates).
2. Read [AGENTS.md](AGENTS.md) and [llms.txt](llms.txt) before modifying core orchestration or sandbox rules.
3. Run `scripts/check.sh` (or `cargo fmt --all -- --check`, `cargo clippy --locked --workspace --all-targets -- -D warnings`, and `cargo test --locked --workspace`).
4. Use Conventional Commits (`type(scope): summary`). Keep credentials and private host state out of Git.
