use std::path::Path;
use std::process::Stdio;
use std::time::Duration;

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;

use crate::context::sanitize::sanitize_untrusted_text;
use crate::llm::canonical::to_canonical_json;

const MAX_HOOK_OUTPUT_BYTES: usize = 16 * 1024;
const MAX_NOTE_CHARS: usize = 2000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HookEvent {
    PreToolUse,
    PostToolUse,
    PreCompact,
    Stop,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HookSpec {
    pub event: HookEvent,
    #[serde(default)]
    pub matcher: Option<String>,
    pub command: Vec<String>,
    #[serde(default = "default_timeout")]
    pub timeout_secs: u64,
    #[serde(default)]
    pub fail_closed: bool,
}

fn default_timeout() -> u64 {
    10
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum HookDecision {
    #[default]
    Allow,
    Ask(String),
    Block(String),
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HookOutcome {
    pub decision: HookDecision,
    pub notes: Vec<String>,
}

#[derive(Debug, Default, Deserialize)]
struct HooksFile {
    #[serde(default)]
    hooks: Vec<HookSpec>,
}

#[derive(Debug, Deserialize)]
struct HookStdoutJson {
    #[serde(default)]
    decision: Option<String>,
    #[serde(default)]
    reason: Option<String>,
    #[serde(default)]
    note: Option<String>,
}

/// Runs argv-direct lifecycle hooks configured via base specs and optional
/// `<worktree>/.dubu-kimchi/hooks.toml` (`[[hooks]]`).
#[derive(Debug, Clone, Default)]
pub struct HookRunner {
    hooks: Vec<HookSpec>,
}

impl HookRunner {
    #[must_use]
    pub fn load(worktree: &Path, base: &[HookSpec]) -> Self {
        let mut hooks = base.to_vec();
        let file_path = worktree.join(".dubu-kimchi").join("hooks.toml");
        if file_path.is_file()
            && let Ok(raw) = std::fs::read_to_string(&file_path)
            && let Ok(parsed) = toml::from_str::<HooksFile>(&raw)
        {
            hooks.extend(parsed.hooks);
        }
        Self { hooks }
    }

    pub async fn run(
        &self,
        event: HookEvent,
        matcher_subject: Option<&str>,
        payload: &Value,
        worktree: &Path,
    ) -> HookOutcome {
        let matching: Vec<&HookSpec> = self
            .hooks
            .iter()
            .filter(|h| h.event == event && matcher_matches(h.matcher.as_deref(), matcher_subject))
            .collect();
        if matching.is_empty() {
            return HookOutcome::default();
        }

        let stdin_json = to_canonical_json(payload);
        let mut outcome = HookOutcome::default();

        for spec in matching {
            let single = run_single_hook(spec, &stdin_json, worktree).await;
            outcome.notes.extend(single.notes);
            match single.decision {
                HookDecision::Block(reason) => {
                    outcome.decision = HookDecision::Block(reason);
                    break;
                }
                HookDecision::Ask(reason) => {
                    if matches!(outcome.decision, HookDecision::Allow) {
                        outcome.decision = HookDecision::Ask(reason);
                    }
                }
                HookDecision::Allow => {}
            }
        }

        outcome
    }
}

fn matcher_matches(matcher: Option<&str>, subject: Option<&str>) -> bool {
    let Some(pattern) = matcher.map(str::trim).filter(|p| !p.is_empty()) else {
        return true;
    };
    if pattern == "*" {
        return true;
    }
    let subj = subject.unwrap_or("");
    if pattern == subj {
        return true;
    }
    let is_literal = pattern
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | ':'));
    if is_literal {
        return false;
    }
    Regex::new(pattern).is_ok_and(|re| re.is_match(subj))
}

async fn run_single_hook(spec: &HookSpec, stdin_json: &str, worktree: &Path) -> HookOutcome {
    if spec.command.is_empty() {
        return handle_hook_error(spec.fail_closed, "hook command is empty");
    }

    let mut cmd = Command::new(&spec.command[0]);
    cmd.args(&spec.command[1..])
        .current_dir(worktree)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return handle_hook_error(
                spec.fail_closed,
                &format!("failed to spawn hook `{}`: {e}", spec.command[0]),
            );
        }
    };

    let mut stdin = child.stdin.take();
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let payload_bytes = stdin_json.as_bytes().to_vec();

    let timeout_dur = Duration::from_secs(spec.timeout_secs.max(1));
    let exec_res = tokio::time::timeout(timeout_dur, async {
        let write_fut = async move {
            if let Some(ref mut s) = stdin {
                let _ = s.write_all(&payload_bytes).await;
                let _ = s.shutdown().await;
            }
        };
        let out_fut = read_bounded(stdout, MAX_HOOK_OUTPUT_BYTES);
        let err_fut = read_bounded(stderr, MAX_HOOK_OUTPUT_BYTES);

        let (_, stdout_bytes, stderr_bytes, status_res) =
            tokio::join!(write_fut, out_fut, err_fut, child.wait());
        (stdout_bytes, stderr_bytes, status_res)
    })
    .await;

    let (stdout_bytes, stderr_bytes, status_res) = match exec_res {
        Ok(res) => res,
        Err(_) => {
            let _ = child.kill().await;
            return handle_hook_error(
                spec.fail_closed,
                &format!(
                    "hook `{}` timed out after {}s",
                    spec.command[0],
                    timeout_dur.as_secs()
                ),
            );
        }
    };

    let status = match status_res {
        Ok(s) => s,
        Err(e) => {
            return handle_hook_error(
                spec.fail_closed,
                &format!("hook `{}` wait failed: {e}", spec.command[0]),
            );
        }
    };

    let stdout_clean = sanitize_and_bound(&stdout_bytes);
    let stderr_clean = sanitize_and_bound(&stderr_bytes);
    let exit_code = status.code().unwrap_or(-1);

    let parsed = if !stdout_clean.is_empty() {
        serde_json::from_str::<HookStdoutJson>(&stdout_clean).ok()
    } else {
        None
    };

    let mut notes = Vec::new();
    if let Some(ref p) = parsed
        && let Some(ref note) = p.note
    {
        let clean_note = bound_chars(&sanitize_untrusted_text(note).clean, MAX_NOTE_CHARS);
        if !clean_note.is_empty() {
            notes.push(clean_note);
        }
    }

    if exit_code == 2 {
        let reason = parsed
            .and_then(|p| p.reason)
            .filter(|r| !r.trim().is_empty())
            .map(|r| bound_chars(&sanitize_untrusted_text(&r).clean, MAX_NOTE_CHARS))
            .or_else(|| (!stderr_clean.is_empty()).then_some(stderr_clean))
            .or_else(|| (!stdout_clean.is_empty()).then_some(stdout_clean))
            .unwrap_or_else(|| "blocked by hook (exit 2)".to_owned());
        return HookOutcome {
            decision: HookDecision::Block(reason),
            notes,
        };
    }

    if exit_code != 0 {
        let detail = if stderr_clean.is_empty() {
            format!("hook `{}` exited with code {exit_code}", spec.command[0])
        } else {
            format!(
                "hook `{}` exited with code {exit_code}: {stderr_clean}",
                spec.command[0]
            )
        };
        let mut outcome = handle_hook_error(spec.fail_closed, &detail);
        outcome.notes.extend(notes);
        return outcome;
    }

    if let Some(p) = parsed {
        let reason = p
            .reason
            .filter(|r| !r.trim().is_empty())
            .map(|r| bound_chars(&sanitize_untrusted_text(&r).clean, MAX_NOTE_CHARS))
            .unwrap_or_else(|| "hook requested review".to_owned());
        let decision = match p
            .decision
            .as_deref()
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("block" | "deny") => HookDecision::Block(reason),
            Some("ask") => HookDecision::Ask(reason),
            Some("allow") | None => HookDecision::Allow,
            Some(other) => {
                let msg = format!("unknown hook decision `{other}`");
                if spec.fail_closed {
                    HookDecision::Block(msg)
                } else {
                    notes.push(msg);
                    HookDecision::Allow
                }
            }
        };
        return HookOutcome { decision, notes };
    }

    if !stdout_clean.is_empty() {
        notes.push(stdout_clean);
    }
    HookOutcome {
        decision: HookDecision::Allow,
        notes,
    }
}

fn handle_hook_error(fail_closed: bool, message: &str) -> HookOutcome {
    let clean = bound_chars(&sanitize_untrusted_text(message).clean, MAX_NOTE_CHARS);
    if fail_closed {
        HookOutcome {
            decision: HookDecision::Block(clean),
            notes: Vec::new(),
        }
    } else {
        HookOutcome {
            decision: HookDecision::Allow,
            notes: vec![clean],
        }
    }
}

async fn read_bounded<R: tokio::io::AsyncRead + Unpin>(
    pipe: Option<R>,
    max_bytes: usize,
) -> Vec<u8> {
    let Some(mut reader) = pipe else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        match reader.read(&mut chunk).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                let remaining = max_bytes.saturating_sub(out.len());
                if remaining > 0 {
                    out.extend_from_slice(&chunk[..n.min(remaining)]);
                }
                if out.len() >= max_bytes {
                    // Drain remaining bytes briefly to avoid blocking child stdout writes.
                    let mut sink = [0u8; 4096];
                    while let Ok(read) = reader.read(&mut sink).await {
                        if read == 0 {
                            break;
                        }
                    }
                    break;
                }
            }
        }
    }
    out
}

fn sanitize_and_bound(bytes: &[u8]) -> String {
    let lossy = String::from_utf8_lossy(bytes);
    let clean = sanitize_untrusted_text(&lossy).clean;
    bound_chars(clean.trim(), MAX_NOTE_CHARS)
}

fn bound_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_owned();
    }
    text.chars().take(max_chars).collect()
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use serde_json::json;
    use tempfile::tempdir;

    #[tokio::test]
    async fn allow_note_capture_and_canonical_stdin() {
        let dir = tempdir().expect("tempdir");
        let hooks = [HookSpec {
            event: HookEvent::PostToolUse,
            matcher: Some("fs_edit".to_owned()),
            command: vec![
                "sh".to_owned(),
                "-c".to_owned(),
                "input=$(cat | tr '\"' \"'\"); printf '{\"decision\":\"allow\",\"note\":\"saw %s\"}' \"$input\""
                    .to_owned(),
            ],
            timeout_secs: 5,
            fail_closed: false,
        }];
        let runner = HookRunner::load(dir.path(), &hooks);

        // Non-matching matcher skips hook.
        let skipped = runner
            .run(
                HookEvent::PostToolUse,
                Some("fs_read"),
                &json!({"b": 1, "a": 2}),
                dir.path(),
            )
            .await;
        assert_eq!(skipped.decision, HookDecision::Allow);
        assert!(skipped.notes.is_empty());

        // Matching tool receives canonical key-sorted JSON payload and captures note.
        let outcome = runner
            .run(
                HookEvent::PostToolUse,
                Some("fs_edit"),
                &json!({"b": 1, "a": 2}),
                dir.path(),
            )
            .await;
        assert_eq!(outcome.decision, HookDecision::Allow);
        assert_eq!(outcome.notes, vec!["saw {'a':2,'b':1}"]);
    }

    #[tokio::test]
    async fn block_via_json_exit_two_and_toml_loading() {
        let dir = tempdir().expect("tempdir");
        let cfg_dir = dir.path().join(".dubu-kimchi");
        std::fs::create_dir_all(&cfg_dir).expect("mkdir");
        std::fs::write(
            cfg_dir.join("hooks.toml"),
            r#"
[[hooks]]
event = "pre_tool_use"
matcher = "shell_.*"
command = ["sh", "-c", "printf '{\"decision\":\"block\",\"reason\":\"denied by policy\",\"note\":\"audit\"}'"]

[[hooks]]
event = "pre_compact"
command = ["sh", "-c", "printf 'blocked compact' >&2; exit 2"]
"#,
        )
        .expect("write hooks.toml");

        let runner = HookRunner::load(dir.path(), &[]);
        let pre_tool = runner
            .run(
                HookEvent::PreToolUse,
                Some("shell_exec"),
                &json!({}),
                dir.path(),
            )
            .await;
        assert_eq!(
            pre_tool.decision,
            HookDecision::Block("denied by policy".to_owned())
        );
        assert_eq!(pre_tool.notes, vec!["audit"]);

        let pre_compact = runner
            .run(HookEvent::PreCompact, None, &json!({}), dir.path())
            .await;
        assert_eq!(
            pre_compact.decision,
            HookDecision::Block("blocked compact".to_owned())
        );
    }

    #[tokio::test]
    async fn timeout_respects_fail_closed() {
        let dir = tempdir().expect("tempdir");
        let hooks = [
            HookSpec {
                event: HookEvent::PreToolUse,
                matcher: None,
                command: vec!["sh".to_owned(), "-c".to_owned(), "sleep 5".to_owned()],
                timeout_secs: 1,
                fail_closed: false,
            },
            HookSpec {
                event: HookEvent::Stop,
                matcher: None,
                command: vec!["sh".to_owned(), "-c".to_owned(), "sleep 5".to_owned()],
                timeout_secs: 1,
                fail_closed: true,
            },
        ];
        let runner = HookRunner::load(dir.path(), &hooks);

        let open_outcome = runner
            .run(
                HookEvent::PreToolUse,
                Some("fs_edit"),
                &json!({}),
                dir.path(),
            )
            .await;
        assert_eq!(open_outcome.decision, HookDecision::Allow);
        assert!(open_outcome.notes[0].contains("timed out"));

        let closed_outcome = runner
            .run(HookEvent::Stop, None, &json!({}), dir.path())
            .await;
        assert!(
            matches!(closed_outcome.decision, HookDecision::Block(ref msg) if msg.contains("timed out"))
        );
    }
}
