# Changelog

All notable changes to `dubu-kimchi` are documented in this file.

## [0.1.0] - 2026-12-23

### Highlights

- **Interfaces**: 3-pane TUI (`tui`), Web UI and API server (`web` / `serve`), streaming REPL (`repl`), and single-task headless runner (`run`) with persisted session resume and JSONL trace inspection.
- **Multi-agent & research workflows**: Parallel isolated worktree swarm (`swarm`), cited deep web research (`research`), endpoint preflight checks (`preflight`), rolling API limit tracking (`limits`), and controlled benchmark suite runner (`bench`).
- **Security & cross-platform sandboxing**: Constant-time token auth (`subtle::ConstantTimeEq`), Linux `bwrap` userns probe with `/tmp` mount ordering before worktree binds, and aligned `ratatui 0.30` / `crossterm 0.29` dependencies.
- **OpenAI-compatible & OpenCode Go support**: Dual-model configuration, rolling usage ledger, and image/vision attachments (`dubu-kimchi.opencode-go.example.toml`).
