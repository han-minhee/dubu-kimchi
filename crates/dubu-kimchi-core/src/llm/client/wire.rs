use std::collections::{BTreeMap, HashSet};
use std::io::Write;
use std::path::Path;
use std::process::Stdio;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use bytes::Bytes;
use http::{HeaderMap, Method, StatusCode};
use serde_json::{Map, Value, json};
use tempfile::NamedTempFile;
use tokio::io::AsyncReadExt;
use tokio::process::Command;
use tokio::sync::mpsc;

use super::stream::SseAccumulator;
use super::{ChatRequest, ChatResponse, StreamDelta, UsageStats};
use crate::config::{BackendKind, EndpointSpec, ThinkingEffort};
use crate::llm::canonical::{canonicalize_value, sha256_hex};
use crate::llm::grammar::{build_llamacpp_gbnf, build_vllm_structural_tags};
use crate::llm::parser::{RawNativeToolCall, parse_assistant_turn};
use crate::types::{ChatMessage, ToolSpec};

pub(super) fn build_request_headers(
    api_key: Option<&str>,
    extra_headers: &BTreeMap<String, String>,
    stream: bool,
    session_header: Option<(&str, &str)>,
) -> Result<Vec<(String, String)>> {
    let mut headers = Vec::new();
    headers.push(("content-type".to_owned(), "application/json".to_owned()));
    headers.push((
        "accept".to_owned(),
        if stream {
            "text/event-stream".to_owned()
        } else {
            "application/json".to_owned()
        },
    ));
    if !extra_headers
        .keys()
        .any(|k| k.trim().eq_ignore_ascii_case("user-agent"))
    {
        headers.push((
            "user-agent".to_owned(),
            format!("dubu-kimchi/{}", env!("CARGO_PKG_VERSION")),
        ));
    }
    if let Some(key) = api_key {
        let clean = key.trim();
        if !clean.is_empty() {
            if clean.contains(['\r', '\n', '\0']) {
                bail!("API key contains invalid control characters");
            }
            headers.push(("authorization".to_owned(), format!("Bearer {clean}")));
        }
    }
    if let Some((raw_name, raw_val)) = session_header {
        let name = raw_name.trim();
        let val = raw_val.trim();
        if !name.is_empty()
            && !val.is_empty()
            && !extra_headers
                .keys()
                .any(|k| k.trim().eq_ignore_ascii_case(name))
        {
            if name.contains(['\r', '\n', '\0', ':']) {
                bail!("invalid session_id_header name `{raw_name}`");
            }
            if val.contains(['\r', '\n', '\0']) {
                bail!("session_id_header value contains invalid control characters");
            }
            headers.push((name.to_owned(), val.to_owned()));
        }
    }
    for (k, v) in extra_headers {
        let key = k.trim();
        if key.is_empty() || key.contains(['\r', '\n', '\0', ':']) {
            bail!("invalid extra_header name `{k}`");
        }
        if v.contains(['\r', '\n', '\0']) {
            bail!("extra_header `{k}` value contains invalid control characters");
        }
        headers.push((key.to_owned(), v.clone()));
    }
    Ok(headers)
}

pub(super) fn extract_rate_limit_headers_from_http(
    headers: &HeaderMap,
) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for (name, val) in headers {
        let lower = name.as_str().to_ascii_lowercase();
        if (lower == "retry-after" || lower.starts_with("x-ratelimit-"))
            && let Ok(s) = val.to_str()
        {
            out.insert(lower, s.trim().to_owned());
        }
    }
    out
}

pub(super) fn curl_quote(s: &str) -> Result<String> {
    if s.contains(['\r', '\n', '\0']) {
        bail!("curl config value contains invalid control characters");
    }
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            c => out.push(c),
        }
    }
    out.push('"');
    Ok(out)
}

pub(crate) fn format_curl_config(
    method: &Method,
    url: &str,
    headers: &[(String, String)],
    body_file_path: Option<&Path>,
) -> Result<String> {
    let mut cfg = String::new();
    cfg.push_str(&format!("url = {}\n", curl_quote(url)?));
    cfg.push_str(&format!("request = {}\n", curl_quote(method.as_str())?));
    for (k, v) in headers {
        cfg.push_str(&format!("header = {}\n", curl_quote(&format!("{k}: {v}"))?));
    }
    if let Some(path) = body_file_path {
        let normalized = path.to_string_lossy().replace('\\', "/");
        cfg.push_str(&format!(
            "data-binary = {}\n",
            curl_quote(&format!("@{normalized}"))?
        ));
    }
    Ok(cfg)
}

fn find_header_end(buf: &[u8]) -> Option<(usize, usize)> {
    for i in 0..buf.len() {
        if i + 3 < buf.len() && &buf[i..i + 4] == b"\r\n\r\n" {
            return Some((i, i + 4));
        }
        if i + 1 < buf.len() && &buf[i..i + 2] == b"\n\n" {
            return Some((i, i + 2));
        }
    }
    None
}

fn parse_http_header_block(block: &[u8]) -> Result<(StatusCode, BTreeMap<String, String>, bool)> {
    let text = String::from_utf8_lossy(block);
    let mut lines = text.lines();
    let status_line = lines
        .next()
        .context("missing HTTP status line from curl response")?
        .trim();
    let mut parts = status_line.split_whitespace();
    let proto = parts.next().unwrap_or_default();
    if !proto.starts_with("HTTP/") {
        bail!("unexpected HTTP response line `{status_line}`");
    }
    let code: u16 = parts
        .next()
        .and_then(|c| c.parse::<u16>().ok())
        .with_context(|| format!("invalid HTTP status code in `{status_line}`"))?;
    let status = StatusCode::from_u16(code)?;
    let is_intermediate = (100..200).contains(&code)
        || (code == 200
            && status_line
                .to_ascii_lowercase()
                .contains("connection established"));

    let mut rl = BTreeMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let lower = k.trim().to_ascii_lowercase();
            if lower == "retry-after" || lower.starts_with("x-ratelimit-") {
                rl.insert(lower, v.trim().to_owned());
            }
        }
    }
    Ok((status, rl, is_intermediate))
}

fn spawn_curl_with_config(
    config_text: &str,
    timeout: Duration,
    streaming: bool,
) -> Result<tokio::process::Child> {
    let max_secs = timeout.as_secs().max(5).to_string();
    let mut cmd = Command::new("curl");
    cmd.kill_on_drop(true).args([
        "-q",
        "--silent",
        "--show-error",
        "--include",
        "--globoff",
        "--proto",
        "=https",
        "--connect-timeout",
        "15",
        "--max-time",
        &max_secs,
    ]);
    if streaming {
        cmd.arg("--no-buffer");
    }
    cmd.arg("--config").arg("-");
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("HTTPS endpoints require system `curl` on PATH")?;
    if let Some(mut stdin) = child.stdin.take() {
        use tokio::io::AsyncWriteExt;
        let cfg_bytes = config_text.as_bytes().to_vec();
        tokio::spawn(async move {
            let _ = stdin.write_all(&cfg_bytes).await;
            let _ = stdin.shutdown().await;
        });
    }
    Ok(child)
}

pub(super) fn write_temp_body(body: Option<&[u8]>) -> Result<Option<NamedTempFile>> {
    let Some(bytes) = body else {
        return Ok(None);
    };
    let mut tmp = NamedTempFile::new().context("failed to create temp request file for curl")?;
    tmp.write_all(bytes)?;
    tmp.flush()?;
    Ok(Some(tmp))
}

pub(super) async fn send_raw_https(
    method: &Method,
    url: &str,
    body: Option<&[u8]>,
    headers: &[(String, String)],
    timeout: Duration,
) -> Result<(StatusCode, BTreeMap<String, String>, Bytes)> {
    let tmp = write_temp_body(body)?;
    let cfg = format_curl_config(method, url, headers, tmp.as_ref().map(NamedTempFile::path))?;
    let mut child = spawn_curl_with_config(&cfg, timeout, false)?;
    let mut stdout = child.stdout.take().context("curl stdout missing")?;
    let mut stderr = child.stderr.take().context("curl stderr missing")?;

    let read_fut = async {
        let mut out = Vec::new();
        let mut err = Vec::new();
        let (r1, r2) = tokio::join!(stdout.read_to_end(&mut out), stderr.read_to_end(&mut err));
        r1?;
        r2?;
        let status = child.wait().await?;
        Ok::<_, anyhow::Error>((out, err, status))
    };
    let (out, err, exit) = tokio::time::timeout(timeout, read_fut)
        .await
        .with_context(|| format!("HTTPS request timed out for {url}"))??;
    drop(tmp);

    if out.is_empty() {
        let err_msg = String::from_utf8_lossy(&err);
        bail!(
            "curl failed for {url} (exit {:?}): {}",
            exit.code(),
            err_msg.trim()
        );
    }

    let mut offset = 0usize;
    loop {
        let Some((hdr_end, body_start)) = find_header_end(&out[offset..]) else {
            let err_msg = String::from_utf8_lossy(&err);
            bail!(
                "incomplete HTTP response from {url} ({}): {}",
                out.len(),
                err_msg.trim()
            );
        };
        let (status, rl, is_intermediate) =
            parse_http_header_block(&out[offset..offset + hdr_end])?;
        offset += body_start;
        if is_intermediate {
            continue;
        }
        return Ok((status, rl, Bytes::copy_from_slice(&out[offset..])));
    }
}

pub(super) enum HttpsStreamOutcome {
    Ok(ChatResponse),
    HttpError {
        status: StatusCode,
        headers: BTreeMap<String, String>,
        body: Bytes,
    },
}

pub(super) async fn chat_completion_https_stream(
    url: &str,
    body: &[u8],
    headers: &[(String, String)],
    started: Instant,
    timeout: Duration,
    on_delta: Option<mpsc::UnboundedSender<StreamDelta>>,
    images_sent: usize,
) -> Result<HttpsStreamOutcome> {
    let tmp = write_temp_body(Some(body))?;
    let cfg = format_curl_config(
        &Method::POST,
        url,
        headers,
        tmp.as_ref().map(NamedTempFile::path),
    )?;
    let mut child = spawn_curl_with_config(&cfg, timeout, true)?;
    let mut stdout = child.stdout.take().context("curl stdout missing")?;
    let mut stderr = child.stderr.take().context("curl stderr missing")?;
    let deadline = tokio::time::Instant::from_std(started + timeout);

    let mut raw_buf: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        while let Some((hdr_end, body_start)) = find_header_end(&raw_buf) {
            let (st, rl, is_intermediate) = parse_http_header_block(&raw_buf[..hdr_end])?;
            raw_buf.drain(..body_start);
            if !is_intermediate {
                if !st.is_success() {
                    let mut rest = raw_buf;
                    let _ = tokio::time::timeout_at(deadline, stdout.read_to_end(&mut rest)).await;
                    let _ = tokio::time::timeout_at(deadline, child.wait()).await;
                    drop(tmp);
                    return Ok(HttpsStreamOutcome::HttpError {
                        status: st,
                        headers: rl,
                        body: Bytes::from(rest),
                    });
                }

                let mut acc = SseAccumulator::new(started, on_delta);
                let mut read_offset = 0usize;
                while let Some(rel_pos) = raw_buf[read_offset..].iter().position(|&b| b == b'\n') {
                    let end = read_offset + rel_pos;
                    acc.process_line(&raw_buf[read_offset..end]);
                    read_offset = end + 1;
                }
                if read_offset > 0 {
                    raw_buf.drain(..read_offset);
                }

                loop {
                    let n = tokio::time::timeout_at(deadline, stdout.read(&mut chunk))
                        .await
                        .map_err(|_| anyhow!("HTTPS SSE stream exceeded turn timeout"))??;
                    if n == 0 {
                        break;
                    }
                    raw_buf.extend_from_slice(&chunk[..n]);
                    let mut off = 0usize;
                    while let Some(rel_pos) = raw_buf[off..].iter().position(|&b| b == b'\n') {
                        let end = off + rel_pos;
                        acc.process_line(&raw_buf[off..end]);
                        off = end + 1;
                    }
                    if off > 0 {
                        raw_buf.drain(..off);
                    }
                }
                if !raw_buf.is_empty() {
                    acc.process_line(&raw_buf);
                }
                let mut err_buf = Vec::new();
                let _ = stderr.read_to_end(&mut err_buf).await;
                let exit = child.wait().await?;
                drop(tmp);
                let resp = acc.finish(images_sent, rl);
                if !exit.success() && resp.raw_content.is_empty() && resp.parsed.is_empty {
                    let err_msg = String::from_utf8_lossy(&err_buf);
                    bail!(
                        "curl HTTPS stream failed for {url} (exit {:?}): {}",
                        exit.code(),
                        err_msg.trim()
                    );
                }
                return Ok(HttpsStreamOutcome::Ok(resp));
            }
        }

        let n = tokio::time::timeout_at(deadline, stdout.read(&mut chunk))
            .await
            .map_err(|_| anyhow!("HTTPS stream timed out reading response headers from {url}"))??;
        if n == 0 {
            let mut err_buf = Vec::new();
            let _ = stderr.read_to_end(&mut err_buf).await;
            let exit = child.wait().await?;
            drop(tmp);
            let err_msg = String::from_utf8_lossy(&err_buf);
            bail!(
                "curl closed before HTTP headers from {url} (exit {:?}): {}",
                exit.code(),
                err_msg.trim()
            );
        }
        raw_buf.extend_from_slice(&chunk[..n]);
    }
}

fn format_message_with_vision_policy(
    message: &ChatMessage,
    endpoint: &EndpointSpec,
    keep_images_remaining: &mut usize,
) -> (Value, usize) {
    let mut text = message.content.clone();
    let mut kept_parts: Vec<Value> = Vec::new();
    let mut sent = 0usize;

    for att in &message.attachments {
        let Some(ref b64) = att.data_base64 else {
            continue;
        };
        if !endpoint.vision.enabled {
            if !text.is_empty() {
                text.push('\n');
            }
            text.push_str(&format!(
                "[image omitted (vision disabled on {}): {} ({})]",
                endpoint.model, att.path, att.mime_type
            ));
        } else if *keep_images_remaining == 0 {
            if !text.is_empty() {
                text.push('\n');
            }
            text.push_str(&format!(
                "[older image omitted (max_images_per_request): {}]",
                att.path
            ));
        } else {
            *keep_images_remaining -= 1;
            sent += 1;
            let detail = match att.detail {
                crate::types::ImageDetail::Auto => endpoint.vision.detail.as_str(),
                other => other.as_str(),
            };
            kept_parts.push(json!({
                "type": "image_url",
                "image_url": {
                    "url": format!("data:{};base64,{b64}", att.mime_type),
                    "detail": detail,
                }
            }));
        }
    }

    let mut value = if kept_parts.is_empty() {
        json!({"role": message.role, "content": text})
    } else {
        let mut parts = Vec::with_capacity(1 + kept_parts.len());
        if !text.is_empty() {
            parts.push(json!({"type": "text", "text": text}));
        }
        parts.extend(kept_parts);
        json!({"role": message.role, "content": parts})
    };

    if let Some(name) = &message.name {
        value["name"] = json!(name);
    }
    if let Some(id) = &message.tool_call_id {
        value["tool_call_id"] = json!(id);
    }
    (value, sent)
}

pub(super) fn format_messages_for_endpoint(
    history: &[ChatMessage],
    endpoint: &EndpointSpec,
) -> (Vec<Value>, usize) {
    let total_live_images: usize = history
        .iter()
        .flat_map(|m| m.attachments.iter())
        .filter(|att| att.data_base64.is_some())
        .count();
    let max_images = if endpoint.vision.enabled {
        endpoint.vision.max_images_per_request
    } else {
        0
    };
    let mut skip_oldest = total_live_images.saturating_sub(max_images);
    let mut total_sent = 0usize;

    let mut formatted_with_image_flags = |message: &ChatMessage| -> Value {
        let live_in_msg = message
            .attachments
            .iter()
            .filter(|att| att.data_base64.is_some())
            .count();
        let mut keep_in_msg = if !endpoint.vision.enabled {
            0
        } else if skip_oldest >= live_in_msg {
            skip_oldest -= live_in_msg;
            0
        } else {
            let keep = live_in_msg - skip_oldest;
            skip_oldest = 0;
            keep
        };
        let (val, sent) = format_message_with_vision_policy(message, endpoint, &mut keep_in_msg);
        total_sent += sent;
        val
    };

    if endpoint.backend != BackendKind::OpenAiCompat {
        let msgs = history.iter().map(formatted_with_image_flags).collect();
        return (msgs, total_sent);
    }

    let mut messages = Vec::with_capacity(history.len());
    let mut used_ids = HashSet::new();
    let mut remaining = history.iter().enumerate().peekable();
    while let Some((index, message)) = remaining.next() {
        if message.role != "tool" {
            messages.push(formatted_with_image_flags(message));
            continue;
        }

        if message.tool_arguments.is_none() {
            // Snapshots written before structured replay only stored the result.
            let name = message.name.as_deref().unwrap_or("tool");
            messages.push(json!({
                "role": "user",
                "content": format!("[Previous result from {name}]\n{}", message.content),
            }));
            continue;
        }

        let mut calls = Vec::new();
        let mut results = Vec::new();
        let following_results = std::iter::from_fn(|| {
            remaining
                .next_if(|(_, message)| message.role == "tool" && message.tool_arguments.is_some())
        });
        for (index, result) in std::iter::once((index, message)).chain(following_results) {
            let arguments = result
                .tool_arguments
                .as_ref()
                .expect("executed tool arguments");
            let original = result.tool_call_id.as_deref().filter(|id| !id.is_empty());
            let id = match original {
                Some(id) if used_ids.insert(id.to_owned()) => id.to_owned(),
                _ => {
                    let mut id = format!("call_kimchi_{index}");
                    while !used_ids.insert(id.clone()) {
                        id.push('_');
                    }
                    id
                }
            };
            calls.push(json!({
                "id": id,
                "type": "function",
                "function": {
                    "name": result.name.as_deref().unwrap_or("tool"),
                    "arguments": arguments,
                },
            }));
            results.push(json!({
                "role": "tool",
                "tool_call_id": id,
                "content": result.content,
            }));
        }

        if let Some(assistant) = messages.last_mut().filter(|m| m["role"] == "assistant") {
            assistant["tool_calls"] = Value::Array(calls);
        } else {
            messages.push(json!({"role": "assistant", "content": null, "tool_calls": calls}));
        }
        messages.extend(results);
    }
    messages.retain(|message| {
        message["role"] != "assistant"
            || message.get("tool_calls").is_some()
            || message["content"]
                .as_str()
                .is_some_and(|content| !content.is_empty())
            || message["content"].is_array()
    });
    (messages, total_sent)
}

#[cfg(test)]
pub(super) fn build_chat_payload(req: &ChatRequest<'_>, max_tokens: usize) -> Value {
    build_chat_payload_with_images(req, max_tokens).0
}

pub(super) fn build_chat_payload_with_images(
    req: &ChatRequest<'_>,
    max_tokens: usize,
) -> (Value, usize) {
    let raw_effort = req
        .thinking_override
        .unwrap_or(req.endpoint.thinking_effort);
    let effort = req.endpoint.effective_thinking_effort(raw_effort);

    let (messages, images_sent) = format_messages_for_endpoint(req.messages, req.endpoint);

    let mut root = Map::new();
    root.insert(
        "model".to_owned(),
        Value::String(req.endpoint.model.clone()),
    );
    root.insert("messages".to_owned(), Value::Array(messages));
    root.insert("max_tokens".to_owned(), json!(max_tokens));
    if req.endpoint.send_temperature {
        root.insert("temperature".to_owned(), json!(req.endpoint.temperature));
    }
    root.insert("stream".to_owned(), Value::Bool(req.stream));

    match req.endpoint.backend {
        BackendKind::Vllm => {
            if req.stream {
                root.insert("stream_options".to_owned(), json!({"include_usage": true}));
            }
            if req.endpoint.prompt_cache_key
                && let Some(key) = derive_prompt_cache_key(req.messages)
            {
                root.insert("prompt_cache_key".to_owned(), Value::String(key));
            }
            if req.endpoint.use_structural_tags && !req.allowed_tools.is_empty() {
                root.insert(
                    "structured_outputs".to_owned(),
                    build_vllm_structural_tags(req.allowed_tools),
                );
            }
            let enable_thinking = effort != ThinkingEffort::Off;
            root.insert(
                "chat_template_kwargs".to_owned(),
                json!({
                    "enable_thinking": enable_thinking,
                    "reasoning_effort": effort.as_str(),
                }),
            );
        }
        BackendKind::LlamaCpp => {
            if let Some(cache_prompt) = req.endpoint.cache_prompt {
                root.insert("cache_prompt".to_owned(), Value::Bool(cache_prompt));
            }
            if req.endpoint.use_structural_tags && !req.allowed_tools.is_empty() {
                root.insert(
                    "grammar".to_owned(),
                    Value::String(build_llamacpp_gbnf(req.allowed_tools)),
                );
            }
            let enable_thinking = effort != ThinkingEffort::Off;
            root.insert(
                "chat_template_kwargs".to_owned(),
                json!({
                    "enable_thinking": enable_thinking,
                    "reasoning_effort": effort.as_str(),
                }),
            );
            root.insert(
                "reasoning_effort".to_owned(),
                Value::String(effort.as_str().to_owned()),
            );
            if req.budget.dubu_kv_compaction.mode != "off" {
                root.insert(
                    "kv_compaction".to_owned(),
                    json!({
                        "mode": req.budget.dubu_kv_compaction.mode,
                        "sink_tokens": req.budget.dubu_kv_compaction.sink_tokens,
                        "recent_tokens": req.budget.dubu_kv_compaction.recent_tokens,
                        "target_tokens": req.budget.dubu_kv_compaction.target_tokens,
                    }),
                );
            }
        }
        BackendKind::Ollama => {
            let mut opts = Map::new();
            opts.insert(
                "num_ctx".to_owned(),
                json!(req.budget.target_context_tokens),
            );
            if req.endpoint.send_temperature {
                opts.insert("temperature".to_owned(), json!(req.endpoint.temperature));
            }
            root.insert("options".to_owned(), Value::Object(opts));
            root.insert(
                "think".to_owned(),
                Value::Bool(effort != ThinkingEffort::Off),
            );
            if let Some(ref keep_alive) = req.endpoint.keep_alive
                && !keep_alive.trim().is_empty()
            {
                root.insert("keep_alive".to_owned(), Value::String(keep_alive.clone()));
            }
        }
        BackendKind::Dubu => {
            root.insert("top_k".to_owned(), json!(40));
            root.insert("top_p".to_owned(), json!(0.95));
            let enable_thinking = effort != ThinkingEffort::Off;
            root.insert(
                "chat_template_kwargs".to_owned(),
                json!({
                    "enable_thinking": enable_thinking,
                    "reasoning_effort": effort.as_str(),
                }),
            );
            root.insert(
                "reasoning_effort".to_owned(),
                Value::String(effort.as_str().to_owned()),
            );
            if req.budget.dubu_kv_compaction.mode != "off" {
                root.insert(
                    "kv_compaction".to_owned(),
                    json!({
                        "mode": req.budget.dubu_kv_compaction.mode,
                        "sink_tokens": req.budget.dubu_kv_compaction.sink_tokens,
                        "recent_tokens": req.budget.dubu_kv_compaction.recent_tokens,
                        "target_tokens": req.budget.dubu_kv_compaction.target_tokens,
                    }),
                );
            }
        }
        BackendKind::OpenAiCompat => {
            if req.endpoint.include_stream_usage && req.stream {
                root.insert("stream_options".to_owned(), json!({"include_usage": true}));
            }
            if req.endpoint.prompt_cache_key
                && let Some(key) = derive_prompt_cache_key(req.messages)
            {
                root.insert("prompt_cache_key".to_owned(), Value::String(key));
            }
            if req.endpoint.send_reasoning_effort {
                root.insert(
                    "reasoning_effort".to_owned(),
                    Value::String(effort.openai_wire_str().to_owned()),
                );
            }
            if req.endpoint.native_tools && !req.allowed_tools.is_empty() {
                let mut tools: Vec<&ToolSpec> = req.allowed_tools.to_vec();
                tools.sort_by(|a, b| a.name.cmp(&b.name));
                let openai_tools: Vec<Value> = tools
                    .into_iter()
                    .map(|spec| {
                        json!({
                            "type": "function",
                            "function": {
                                "name": spec.name,
                                "description": spec.description,
                                "parameters": canonicalize_value(&spec.parameters),
                            }
                        })
                    })
                    .collect();
                root.insert("tools".to_owned(), Value::Array(openai_tools));
            }
        }
    }

    (Value::Object(root), images_sent)
}

fn derive_prompt_cache_key(messages: &[ChatMessage]) -> Option<String> {
    let sys = messages.iter().find(|m| m.role == "system")?;
    if sys.content.is_empty() {
        return None;
    }
    Some(sha256_hex(&sys.content))
}

fn parse_duration_header(raw: &str) -> Option<u64> {
    let s = raw.trim().to_ascii_lowercase();
    if let Some(ms) = s.strip_suffix("ms") {
        let val = ms.trim().parse::<f64>().ok()?;
        return Some((val / 1000.0).ceil().max(1.0) as u64);
    }
    if let Some(secs) = s.strip_suffix('s') {
        let val = secs.trim().parse::<f64>().ok()?;
        return Some(val.ceil().max(0.0) as u64);
    }
    if let Ok(secs) = s.parse::<u64>() {
        return Some(secs);
    }
    s.parse::<f64>().ok().map(|f| f.ceil().max(0.0) as u64)
}

pub(super) fn classify_http_retry_headers(
    status: StatusCode,
    headers: &BTreeMap<String, String>,
    body: &str,
    attempt: usize,
    max_delay_secs: u64,
) -> Option<Duration> {
    if status == StatusCode::TOO_MANY_REQUESTS {
        let lower = body.to_ascii_lowercase();
        if lower.contains("openrouter_free_tier_daily")
            || lower.contains("free-models-per-day")
            || lower.contains("insufficient_quota")
            || lower.contains("daily quota")
            || lower.contains("quota exceeded")
            || lower.contains("freeusagelimiterror")
            || lower.contains("monthly limit")
            || lower.contains("weekly limit")
            || lower.contains("5-hour limit")
            || lower.contains("5h limit")
            || lower.contains("allowance exceeded")
            || lower.contains("credit balance")
            || lower.contains("budget exceeded")
        {
            return None;
        }
        let header_secs = headers
            .get("retry-after")
            .or_else(|| headers.get("x-ratelimit-reset-requests"))
            .or_else(|| headers.get("x-ratelimit-reset-tokens"))
            .and_then(|s| parse_duration_header(s));
        let body_secs = serde_json::from_str::<Value>(body).ok().and_then(|v| {
            let err = v.get("error")?;
            let meta = err.get("metadata").unwrap_or(err);
            meta.get("retry_after_seconds")
                .or_else(|| meta.get("retry_after"))
                .and_then(|val| {
                    val.as_u64()
                        .or_else(|| val.as_f64().map(|f| f.ceil().max(0.0) as u64))
                })
        });
        let backoff_secs = 1u64 << (attempt.min(4) + 1);
        let secs = header_secs.or(body_secs).unwrap_or(backoff_secs);
        return Some(Duration::from_secs(secs.min(max_delay_secs)));
    }
    if matches!(status.as_u16(), 502 | 503 | 529) {
        let backoff_secs = 1u64 << (attempt.min(4) + 1);
        return Some(Duration::from_secs(backoff_secs.min(max_delay_secs)));
    }
    None
}

#[cfg(test)]
pub(super) fn classify_http_retry(
    status: StatusCode,
    retry_after_header: Option<&str>,
    body: &str,
    attempt: usize,
    max_delay_secs: u64,
) -> Option<Duration> {
    let mut map = BTreeMap::new();
    if let Some(ra) = retry_after_header {
        map.insert("retry-after".to_owned(), ra.to_owned());
    }
    classify_http_retry_headers(status, &map, body, attempt, max_delay_secs)
}

pub(super) fn parse_non_streaming_response(
    val: &Value,
    latency_ms: u64,
    images_sent: usize,
    rate_limit_headers: BTreeMap<String, String>,
) -> Result<ChatResponse> {
    let mut usage = UsageStats::default();
    extract_usage_into(val, &mut usage);

    let choice = val
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .context("missing choices[0] in chat completion response")?;
    let finish_reason = choice
        .get("finish_reason")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let msg = choice
        .get("message")
        .context("missing choices[0].message in chat completion response")?;
    let raw_content = msg
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let raw_reasoning = msg
        .get("reasoning_content")
        .or_else(|| msg.get("reasoning"))
        .and_then(Value::as_str);

    let mut native_calls = Vec::new();
    if let Some(arr) = msg.get("tool_calls").and_then(Value::as_array) {
        for tc in arr {
            let id = tc.get("id").and_then(Value::as_str).map(str::to_owned);
            let func = tc.get("function");
            let name = func
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let arguments = func
                .and_then(|f| f.get("arguments"))
                .and_then(Value::as_str)
                .unwrap_or("{}")
                .to_owned();
            native_calls.push(RawNativeToolCall {
                id,
                name,
                arguments,
            });
        }
    }

    let parsed = parse_assistant_turn(
        &raw_content,
        raw_reasoning,
        &native_calls,
        finish_reason.as_deref(),
    );
    Ok(ChatResponse {
        parsed,
        raw_content,
        finish_reason,
        usage,
        ttft_ms: Some(latency_ms),
        latency_ms,
        images_sent,
        rate_limit_headers,
    })
}

pub(super) fn extract_usage_into(val: &Value, usage: &mut UsageStats) {
    if let Some(u) = val.get("usage") {
        if let Some(p) = u.get("prompt_tokens").and_then(Value::as_u64) {
            usage.prompt_tokens = p as usize;
        }
        if let Some(c) = u.get("completion_tokens").and_then(Value::as_u64) {
            usage.completion_tokens = c as usize;
        }
        if let Some(cached) = u
            .get("prompt_tokens_details")
            .and_then(|d| d.get("cached_tokens"))
            .and_then(Value::as_u64)
        {
            usage.cached_tokens = cached as usize;
        }
    }
    if let Some(timings) = val.get("timings")
        && let Some(cache_n) = timings.get("cache_n").and_then(Value::as_u64)
    {
        usage.cached_tokens = usage.cached_tokens.max(cache_n as usize);
    }
}

pub(super) fn extract_ollama_num_ctx(show_val: &Value) -> Option<usize> {
    if let Some(params) = show_val.get("parameters").and_then(Value::as_str) {
        for line in params.lines() {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() >= 2
                && parts[0] == "num_ctx"
                && let Ok(v) = parts[1].parse::<usize>()
            {
                return Some(v);
            }
        }
    }
    if let Some(info) = show_val.get("model_info").and_then(Value::as_object) {
        for (k, v) in info {
            if k.ends_with(".context_length")
                && let Some(n) = v.as_u64()
            {
                return Some(n as usize);
            }
        }
    }
    None
}

#[cfg(test)]
mod wire_tests {
    use super::*;
    use crate::config::ContextBudget;

    #[test]
    fn emits_cache_prompt_keep_alive_and_prompt_cache_key() {
        let msgs = vec![
            ChatMessage::system("frozen system prefix"),
            ChatMessage::user("hi"),
        ];
        let budget = ContextBudget::default();
        let expected_key = sha256_hex("frozen system prefix");

        let llama_ep = EndpointSpec {
            backend: BackendKind::LlamaCpp,
            cache_prompt: Some(true),
            ..EndpointSpec::default()
        };
        let llama_payload = build_chat_payload(
            &ChatRequest {
                endpoint: &llama_ep,
                messages: &msgs,
                allowed_tools: &[],
                budget: &budget,
                estimated_prompt_tokens: 10,
                stream: false,
                thinking_override: None,
                session_id: None,
            },
            128,
        );
        assert_eq!(llama_payload["cache_prompt"], json!(true));

        let ollama_ep = EndpointSpec {
            backend: BackendKind::Ollama,
            keep_alive: Some("10m".to_owned()),
            ..EndpointSpec::default()
        };
        let ollama_payload = build_chat_payload(
            &ChatRequest {
                endpoint: &ollama_ep,
                messages: &msgs,
                allowed_tools: &[],
                budget: &budget,
                estimated_prompt_tokens: 10,
                stream: false,
                thinking_override: None,
                session_id: None,
            },
            128,
        );
        assert_eq!(ollama_payload["keep_alive"], json!("10m"));

        for backend in [BackendKind::Vllm, BackendKind::OpenAiCompat] {
            let ep = EndpointSpec {
                backend,
                prompt_cache_key: true,
                ..EndpointSpec::default()
            };
            let payload = build_chat_payload(
                &ChatRequest {
                    endpoint: &ep,
                    messages: &msgs,
                    allowed_tools: &[],
                    budget: &budget,
                    estimated_prompt_tokens: 10,
                    stream: false,
                    thinking_override: None,
                    session_id: None,
                },
                128,
            );
            assert_eq!(payload["prompt_cache_key"], json!(expected_key));
        }
    }
}
