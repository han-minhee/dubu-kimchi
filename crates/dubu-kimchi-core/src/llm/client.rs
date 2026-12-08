use std::collections::HashSet;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use bytes::Bytes;
use http::{Method, Request, StatusCode};
use http_body_util::{BodyExt, Full};
use hyper_util::client::legacy::{Client, connect::HttpConnector};
use hyper_util::rt::TokioExecutor;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokio::sync::mpsc;

use crate::config::{BackendKind, ContextBudget, EndpointSpec, ThinkingEffort};
use crate::llm::grammar::{build_llamacpp_gbnf, build_vllm_structural_tags};
use crate::llm::parser::{ParsedTurn, RawNativeToolCall, parse_assistant_turn};
use crate::types::{ChatMessage, ToolSpec};

pub type HttpClient = Client<HttpConnector, Full<Bytes>>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreflightReport {
    pub backend: BackendKind,
    pub model: String,
    pub base_url: String,
    pub healthy: bool,
    pub reported_context_len: Option<usize>,
    pub target_context_tokens: usize,
    pub min_output_headroom: usize,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone)]
pub enum StreamDelta {
    Thinking(String),
    Content(String),
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UsageStats {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub cached_tokens: usize,
}

#[derive(Debug, Clone)]
pub struct ChatRequest<'a> {
    pub endpoint: &'a EndpointSpec,
    pub messages: &'a [ChatMessage],
    pub allowed_tools: &'a [&'a ToolSpec],
    pub budget: &'a ContextBudget,
    pub estimated_prompt_tokens: usize,
    pub stream: bool,
    pub thinking_override: Option<ThinkingEffort>,
}

#[derive(Debug, Clone)]
pub struct ChatResponse {
    pub parsed: ParsedTurn,
    pub raw_content: String,
    pub finish_reason: Option<String>,
    pub usage: UsageStats,
    pub ttft_ms: Option<u64>,
    pub latency_ms: u64,
}

#[derive(Clone)]
pub struct LlmClient {
    http: HttpClient,
}

impl Default for LlmClient {
    fn default() -> Self {
        Self::new()
    }
}

impl LlmClient {
    #[must_use]
    pub fn new() -> Self {
        let connector = HttpConnector::new();
        let http = Client::builder(TokioExecutor::new()).build(connector);
        Self { http }
    }

    pub(crate) async fn get_json(
        &self,
        url: &str,
        api_key: Option<&str>,
        timeout: Duration,
    ) -> Result<(StatusCode, Value)> {
        let (status, body) = self
            .send_raw(Method::GET, url, None, api_key, timeout)
            .await?;
        let val = serde_json::from_slice(&body).unwrap_or(Value::Null);
        Ok((status, val))
    }

    pub(crate) async fn post_json(
        &self,
        url: &str,
        payload: &Value,
        api_key: Option<&str>,
        timeout: Duration,
    ) -> Result<(StatusCode, Value)> {
        let bytes = serde_json::to_vec(payload)?;
        let (status, body) = self
            .send_raw(
                Method::POST,
                url,
                Some(Bytes::from(bytes)),
                api_key,
                timeout,
            )
            .await?;
        let val = serde_json::from_slice(&body).unwrap_or(Value::Null);
        Ok((status, val))
    }

    async fn send_raw(
        &self,
        method: Method,
        url: &str,
        body: Option<Bytes>,
        api_key: Option<&str>,
        timeout: Duration,
    ) -> Result<(StatusCode, Bytes)> {
        let mut builder = Request::builder()
            .method(method)
            .uri(url)
            .header("content-type", "application/json")
            .header("accept", "application/json");
        if let Some(key) = api_key {
            builder = builder.header("authorization", format!("Bearer {key}"));
        }
        let req = builder.body(Full::new(body.unwrap_or_default()))?;
        let resp = tokio::time::timeout(timeout, self.http.request(req))
            .await
            .with_context(|| format!("HTTP request timed out for {url}"))??;
        let status = resp.status();
        let collected = tokio::time::timeout(timeout, resp.into_body().collect())
            .await
            .with_context(|| format!("HTTP body read timed out for {url}"))??;
        Ok((status, collected.to_bytes()))
    }

    /// Preflight-verify server health and active `n_ctx` / `max_model_len` before starting a loop.
    pub async fn preflight(
        &self,
        endpoint: &EndpointSpec,
        budget: &ContextBudget,
    ) -> Result<PreflightReport> {
        let base = endpoint.base_url.trim_end_matches('/');
        let timeout = Duration::from_secs(15);
        let api_key = endpoint.api_key.as_deref();
        let mut warnings = Vec::new();
        let mut reported_ctx: Option<usize> = None;

        match endpoint.backend {
            BackendKind::Vllm | BackendKind::Dubu | BackendKind::OpenAiCompat => {
                let (h_status, _) = self
                    .get_json(&format!("{base}/health"), api_key, timeout)
                    .await
                    .with_context(|| format!("preflight /health failed for {base}"))?;
                if !h_status.is_success() {
                    bail!("preflight /health returned HTTP {h_status} for {base}");
                }

                let (m_status, models_val) = self
                    .get_json(&format!("{base}/v1/models"), api_key, timeout)
                    .await?;
                if m_status.is_success()
                    && let Some(arr) = models_val.get("data").and_then(Value::as_array)
                {
                    let matched = arr
                        .iter()
                        .find(|m| m.get("id").and_then(Value::as_str) == Some(&endpoint.model))
                        .or_else(|| arr.first());
                    if let Some(entry) = matched {
                        reported_ctx = entry
                            .get("max_model_len")
                            .or_else(|| entry.get("context_length"))
                            .and_then(Value::as_u64)
                            .map(|v| v as usize);
                    }
                }
            }
            BackendKind::LlamaCpp => {
                let (status, props) = self
                    .get_json(&format!("{base}/props"), api_key, timeout)
                    .await
                    .with_context(|| format!("preflight /props failed for llama.cpp at {base}"))?;
                if !status.is_success() {
                    bail!("llama.cpp /props returned HTTP {status}");
                }
                reported_ctx = props
                    .get("default_generation_settings")
                    .and_then(|s| s.get("n_ctx"))
                    .or_else(|| props.get("n_ctx"))
                    .and_then(Value::as_u64)
                    .map(|v| v as usize);
            }
            BackendKind::Ollama => {
                let (ps_status, ps_val) = self
                    .get_json(&format!("{base}/api/ps"), api_key, timeout)
                    .await
                    .with_context(|| format!("preflight /api/ps failed for Ollama at {base}"))?;
                if !ps_status.is_success() {
                    bail!("Ollama /api/ps returned HTTP {ps_status}");
                }
                if let Some(models) = ps_val.get("models").and_then(Value::as_array)
                    && let Some(entry) = models
                        .iter()
                        .find(|m| m.get("name").and_then(Value::as_str) == Some(&endpoint.model))
                        .or_else(|| models.first())
                {
                    reported_ctx = entry
                        .get("context_length")
                        .and_then(Value::as_u64)
                        .map(|v| v as usize);
                }
                if reported_ctx.is_none() {
                    let (show_status, show_val) = self
                        .post_json(
                            &format!("{base}/api/show"),
                            &json!({"model": endpoint.model}),
                            api_key,
                            timeout,
                        )
                        .await?;
                    if show_status.is_success() {
                        reported_ctx = extract_ollama_num_ctx(&show_val);
                    }
                }
            }
        }

        if let Some(ctx) = reported_ctx {
            if ctx < 8192 {
                bail!(
                    "preflight failed for {} ({}): active context length {} is below safe minimum 8192 (silent prefix truncation risk)",
                    endpoint.model,
                    endpoint.backend.as_str(),
                    ctx
                );
            }
            if ctx < budget.target_context_tokens {
                bail!(
                    "preflight failed for {} ({}): active context length {} < configured target_context_tokens {}",
                    endpoint.model,
                    endpoint.backend.as_str(),
                    ctx,
                    budget.target_context_tokens
                );
            }
            if ctx < budget.target_context_tokens + budget.min_output_headroom {
                warnings.push(format!(
                    "active context {} leaves less than min_output_headroom {} beyond target {}",
                    ctx, budget.min_output_headroom, budget.target_context_tokens
                ));
            }
        } else {
            warnings.push(format!(
                "endpoint {} did not report max_model_len/n_ctx; verify server context >= {}",
                base, budget.target_context_tokens
            ));
        }

        Ok(PreflightReport {
            backend: endpoint.backend,
            model: endpoint.model.clone(),
            base_url: endpoint.base_url.clone(),
            healthy: true,
            reported_context_len: reported_ctx,
            target_context_tokens: budget.target_context_tokens,
            min_output_headroom: budget.min_output_headroom,
            warnings,
        })
    }

    /// Execute a chat completion request (streaming SSE or blocking) with structural tag / GBNF
    /// grammar binding and guaranteed output-token headroom.
    pub async fn chat_completion(
        &self,
        req: ChatRequest<'_>,
        on_delta: Option<mpsc::UnboundedSender<StreamDelta>>,
    ) -> Result<ChatResponse> {
        let base = req.endpoint.base_url.trim_end_matches('/');
        let url = format!("{base}/v1/chat/completions");
        let timeout = Duration::from_secs(req.budget.turn_timeout_secs.max(10));

        let remaining_ctx = req
            .budget
            .target_context_tokens
            .saturating_sub(req.estimated_prompt_tokens);
        let max_tokens = req
            .budget
            .min_output_headroom
            .max(remaining_ctx.min(req.budget.min_output_headroom.saturating_mul(2)));
        let max_tokens = max_tokens.min(req.budget.target_context_tokens.max(1024));

        let payload = build_chat_payload(&req, max_tokens);
        let body_bytes = Bytes::from(serde_json::to_vec(&payload)?);

        let mut builder = Request::builder()
            .method(Method::POST)
            .uri(&url)
            .header("content-type", "application/json")
            .header(
                "accept",
                if req.stream {
                    "text/event-stream"
                } else {
                    "application/json"
                },
            );
        if let Some(ref key) = req.endpoint.api_key {
            builder = builder.header("authorization", format!("Bearer {key}"));
        }
        let http_req = builder.body(Full::new(body_bytes))?;

        let started = Instant::now();
        let resp = tokio::time::timeout(timeout, self.http.request(http_req))
            .await
            .with_context(|| format!("chat_completion timed out connecting to {url}"))??;
        let status = resp.status();
        if !status.is_success() {
            let err_bytes = resp.into_body().collect().await?.to_bytes();
            let err_text = String::from_utf8_lossy(&err_bytes);
            bail!("LLM endpoint {url} returned HTTP {status}: {err_text}");
        }

        if req.stream {
            self.consume_sse_response(resp, started, timeout, on_delta)
                .await
        } else {
            let body = tokio::time::timeout(timeout, resp.into_body().collect())
                .await
                .with_context(|| format!("chat_completion body read timed out for {url}"))??
                .to_bytes();
            let val: Value = serde_json::from_slice(&body)
                .with_context(|| "invalid JSON from /v1/chat/completions")?;
            parse_non_streaming_response(&val, started.elapsed().as_millis() as u64)
        }
    }

    async fn consume_sse_response(
        &self,
        resp: http::Response<hyper::body::Incoming>,
        started: Instant,
        timeout: Duration,
        on_delta: Option<mpsc::UnboundedSender<StreamDelta>>,
    ) -> Result<ChatResponse> {
        let mut body_stream = resp.into_body();
        let mut raw_buf: Vec<u8> = Vec::new();
        let mut full_content = String::new();
        let mut full_reasoning = String::new();
        let mut finish_reason: Option<String> = None;
        let mut usage = UsageStats::default();
        let mut ttft_ms: Option<u64> = None;
        let mut native_calls: Vec<RawNativeToolCall> = Vec::new();

        let deadline = tokio::time::Instant::from_std(started + timeout);

        let mut process_sse_line = |line_bytes: &[u8]| {
            let trimmed = line_bytes.strip_suffix(b"\r").unwrap_or(line_bytes);
            let line = String::from_utf8_lossy(trimmed);
            let Some(data) = line.strip_prefix("data:") else {
                return;
            };
            let data = data.trim();
            if data.is_empty() || data == "[DONE]" {
                return;
            }
            let Ok(val) = serde_json::from_str::<Value>(data) else {
                return;
            };
            extract_usage_into(&val, &mut usage);

            if let Some(choice) = val
                .get("choices")
                .and_then(Value::as_array)
                .and_then(|a| a.first())
            {
                if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
                    finish_reason = Some(fr.to_owned());
                }
                if let Some(delta) = choice.get("delta") {
                    if let Some(r) = delta
                        .get("reasoning_content")
                        .or_else(|| delta.get("reasoning"))
                        .and_then(Value::as_str)
                        && !r.is_empty()
                    {
                        if ttft_ms.is_none() {
                            ttft_ms = Some(started.elapsed().as_millis() as u64);
                        }
                        full_reasoning.push_str(r);
                        if let Some(ref tx) = on_delta {
                            let _ = tx.send(StreamDelta::Thinking(r.to_owned()));
                        }
                    }
                    if let Some(c) = delta.get("content").and_then(Value::as_str)
                        && !c.is_empty()
                    {
                        if ttft_ms.is_none() {
                            ttft_ms = Some(started.elapsed().as_millis() as u64);
                        }
                        full_content.push_str(c);
                        if let Some(ref tx) = on_delta {
                            let _ = tx.send(StreamDelta::Content(c.to_owned()));
                        }
                    }
                    if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                        for tc in tcs {
                            let idx = tc.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                            while native_calls.len() <= idx {
                                native_calls.push(RawNativeToolCall {
                                    id: None,
                                    name: String::new(),
                                    arguments: String::new(),
                                });
                            }
                            if let Some(id) = tc.get("id").and_then(Value::as_str) {
                                native_calls[idx].id = Some(id.to_owned());
                            }
                            if let Some(func) = tc.get("function") {
                                if let Some(name) = func.get("name").and_then(Value::as_str) {
                                    native_calls[idx].name.push_str(name);
                                }
                                if let Some(args) = func.get("arguments").and_then(Value::as_str) {
                                    native_calls[idx].arguments.push_str(args);
                                }
                            }
                        }
                    }
                }
            }
        };

        loop {
            let frame_opt = tokio::time::timeout_at(deadline, body_stream.frame())
                .await
                .map_err(|_| anyhow!("SSE stream exceeded turn timeout"))?;
            let Some(frame_res) = frame_opt else {
                break;
            };
            let frame = frame_res?;
            let Some(chunk) = frame.data_ref() else {
                continue;
            };
            raw_buf.extend_from_slice(chunk);

            let mut read_offset = 0usize;
            while let Some(rel_pos) = raw_buf[read_offset..].iter().position(|&b| b == b'\n') {
                let end = read_offset + rel_pos;
                process_sse_line(&raw_buf[read_offset..end]);
                read_offset = end + 1;
            }
            if read_offset > 0 {
                raw_buf.drain(..read_offset);
            }
        }
        if !raw_buf.is_empty() {
            process_sse_line(&raw_buf);
        }

        let reasoning_opt = if full_reasoning.is_empty() {
            None
        } else {
            Some(full_reasoning.as_str())
        };
        let parsed = parse_assistant_turn(
            &full_content,
            reasoning_opt,
            &native_calls,
            finish_reason.as_deref(),
        );
        Ok(ChatResponse {
            parsed,
            raw_content: full_content,
            finish_reason,
            usage,
            ttft_ms,
            latency_ms: started.elapsed().as_millis() as u64,
        })
    }
}

fn chat_message_json(message: &ChatMessage) -> Value {
    let mut value = json!({"role": message.role, "content": message.content});
    if let Some(name) = &message.name {
        value["name"] = json!(name);
    }
    if let Some(id) = &message.tool_call_id {
        value["tool_call_id"] = json!(id);
    }
    value
}

/// Replays only calls with an executed result. Compaction can remove either
/// an entire observation or its text, and control tools can cut a turn short.
fn openai_messages(history: &[ChatMessage]) -> Vec<Value> {
    let mut messages = Vec::with_capacity(history.len());
    let mut used_ids = HashSet::new();
    let mut remaining = history.iter().enumerate().peekable();
    while let Some((index, message)) = remaining.next() {
        if message.role != "tool" {
            messages.push(chat_message_json(message));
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
    });
    messages
}

fn build_chat_payload(req: &ChatRequest<'_>, max_tokens: usize) -> Value {
    let effort = req
        .thinking_override
        .unwrap_or(req.endpoint.thinking_effort);

    let messages = if req.endpoint.backend == BackendKind::OpenAiCompat {
        openai_messages(req.messages)
    } else {
        req.messages.iter().map(chat_message_json).collect()
    };

    let mut root = Map::new();
    root.insert(
        "model".to_owned(),
        Value::String(req.endpoint.model.clone()),
    );
    root.insert("messages".to_owned(), Value::Array(messages));
    root.insert("max_tokens".to_owned(), json!(max_tokens));
    root.insert("temperature".to_owned(), json!(req.endpoint.temperature));
    root.insert("stream".to_owned(), Value::Bool(req.stream));

    match req.endpoint.backend {
        BackendKind::Vllm => {
            if req.stream {
                root.insert("stream_options".to_owned(), json!({"include_usage": true}));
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
        }
        BackendKind::Ollama => {
            root.insert(
                "options".to_owned(),
                json!({
                    "num_ctx": req.budget.target_context_tokens,
                    "temperature": req.endpoint.temperature,
                }),
            );
            root.insert(
                "think".to_owned(),
                Value::Bool(effort != ThinkingEffort::Off),
            );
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
        }
        BackendKind::OpenAiCompat => {}
    }

    Value::Object(root)
}

fn parse_non_streaming_response(val: &Value, latency_ms: u64) -> Result<ChatResponse> {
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
    })
}

fn extract_usage_into(val: &Value, usage: &mut UsageStats) {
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

fn extract_ollama_num_ctx(show_val: &Value) -> Option<usize> {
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
