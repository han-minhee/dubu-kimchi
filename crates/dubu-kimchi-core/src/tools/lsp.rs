use std::path::Path;
use std::process::Stdio;
use std::time::Duration;

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;

use crate::path_util::display_path_slash;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiagnosticItem {
    pub file: String,
    pub line: usize,
    pub severity: String,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiagnosticsReport {
    pub source: String,
    pub diagnostics: Vec<DiagnosticItem>,
}

/// Collect diagnostics via a configured JSON-RPC 2.0 stdio LSP server if provided,
/// falling back gracefully to `cargo check --message-format=json` on Rust repositories.
pub async fn code_diagnostics(
    worktree: &Path,
    target_rel_path: Option<&str>,
    lsp_command: Option<&[String]>,
) -> Result<DiagnosticsReport> {
    if let Some(cmd) = lsp_command
        && !cmd.is_empty()
        && let Some(rel) = target_rel_path
        && let Ok(items) = query_stdio_lsp(worktree, rel, cmd).await
    {
        return Ok(DiagnosticsReport {
            source: format!("lsp:{}", cmd[0]),
            diagnostics: items,
        });
    }

    if worktree.join("Cargo.toml").exists() {
        return run_cargo_check_json(worktree).await;
    }

    Ok(DiagnosticsReport {
        source: "none".to_owned(),
        diagnostics: Vec::new(),
    })
}

async fn run_cargo_check_json(worktree: &Path) -> Result<DiagnosticsReport> {
    let out = tokio::time::timeout(
        Duration::from_secs(60),
        Command::new("cargo")
            .args(["check", "--message-format=json", "--all-targets"])
            .current_dir(worktree)
            .output(),
    )
    .await??;

    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut items = Vec::new();
    for line in stdout.lines() {
        let Ok(val) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        if val.get("reason").and_then(Value::as_str) != Some("compiler-message") {
            continue;
        }
        let msg = &val["message"];
        let severity = msg["level"].as_str().unwrap_or("info").to_owned();
        if severity != "error" && severity != "warning" {
            continue;
        }
        let text = msg["message"].as_str().unwrap_or_default().to_owned();
        let (file, line_no) = msg["spans"].as_array().and_then(|s| s.first()).map_or_else(
            || ("<unknown>".to_owned(), 0),
            |sp| {
                (
                    sp["file_name"].as_str().unwrap_or("<unknown>").to_owned(),
                    sp["line_start"].as_u64().unwrap_or(0) as usize,
                )
            },
        );
        items.push(DiagnosticItem {
            file,
            line: line_no,
            severity,
            message: text,
        });
        if items.len() >= 50 {
            break;
        }
    }

    Ok(DiagnosticsReport {
        source: "cargo_check".to_owned(),
        diagnostics: items,
    })
}

async fn query_stdio_lsp(
    worktree: &Path,
    rel_path: &str,
    cmd: &[String],
) -> Result<Vec<DiagnosticItem>> {
    let mut child = Command::new(&cmd[0])
        .args(&cmd[1..])
        .current_dir(worktree)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()?;

    let mut stdin = child.stdin.take().expect("piped stdin");
    let stdout = child.stdout.take().expect("piped stdout");
    let mut reader = BufReader::new(stdout);

    let root_uri = format!(
        "file:///{}",
        display_path_slash(worktree).trim_start_matches('/')
    );
    let file_path = worktree.join(rel_path);
    let file_uri = format!(
        "file:///{}",
        display_path_slash(&file_path).trim_start_matches('/')
    );
    let text = std::fs::read_to_string(&file_path).unwrap_or_default();

    send_lsp_msg(
        &mut stdin,
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "processId": std::process::id(),
                "rootUri": root_uri,
                "capabilities": {}
            }
        }),
    )
    .await?;

    let _ = tokio::time::timeout(Duration::from_secs(3), read_lsp_msg(&mut reader)).await;

    send_lsp_msg(
        &mut stdin,
        &json!({"jsonrpc": "2.0", "method": "initialized", "params": {}}),
    )
    .await?;

    send_lsp_msg(
        &mut stdin,
        &json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": {
                "textDocument": {
                    "uri": file_uri,
                    "languageId": "rust",
                    "version": 1,
                    "text": text,
                }
            }
        }),
    )
    .await?;

    let mut items = Vec::new();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
    while tokio::time::Instant::now() < deadline {
        let Ok(Ok(msg)) = tokio::time::timeout_at(deadline, read_lsp_msg(&mut reader)).await else {
            break;
        };
        if msg.get("method").and_then(Value::as_str) == Some("textDocument/publishDiagnostics") {
            if let Some(diags) = msg["params"]["diagnostics"].as_array() {
                for d in diags {
                    let sev = match d["severity"].as_u64() {
                        Some(1) => "error",
                        Some(2) => "warning",
                        _ => "info",
                    };
                    items.push(DiagnosticItem {
                        file: rel_path.to_owned(),
                        line: d["range"]["start"]["line"].as_u64().unwrap_or(0) as usize + 1,
                        severity: sev.to_owned(),
                        message: d["message"].as_str().unwrap_or_default().to_owned(),
                    });
                }
            }
            break;
        }
    }

    let _ = child.kill().await;
    Ok(items)
}

async fn send_lsp_msg(stdin: &mut tokio::process::ChildStdin, val: &Value) -> Result<()> {
    let body = serde_json::to_string(val)?;
    let frame = format!("Content-Length: {}\r\n\r\n{}", body.len(), body);
    stdin.write_all(frame.as_bytes()).await?;
    stdin.flush().await?;
    Ok(())
}

async fn read_lsp_msg(reader: &mut BufReader<tokio::process::ChildStdout>) -> Result<Value> {
    let mut content_len = 0usize;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).await?;
        if n == 0 {
            anyhow::bail!("LSP EOF");
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some(len_str) = trimmed.strip_prefix("Content-Length:") {
            content_len = len_str.trim().parse()?;
        }
    }
    let mut buf = vec![0u8; content_len];
    reader.read_exact(&mut buf).await?;
    Ok(serde_json::from_slice(&buf)?)
}
