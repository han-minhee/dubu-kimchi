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
use crate::context::epoch::CheckpointCandidate;
use crate::llm::canonical::canonicalize_value;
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
    #[serde(default)]
    pub supports_server_compaction: bool,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ServerCompactResponse {
    #[serde(default)]
    pub method: String,
    #[serde(default)]
    pub checkpoint_summary: Option<String>,
    #[serde(default)]
    pub tokens_before: usize,
    #[serde(default)]
    pub tokens_after: usize,
    #[serde(default)]
    pub preserved_recent_messages: usize,
}

#[must_use]
pub fn is_context_overflow_error(err: &anyhow::Error) -> bool {
    let lower = format!("{err:#}").to_ascii_lowercase();
    lower.contains("exceeds max context length")
        || lower.contains("maximum context length")
        || lower.contains("context_length_exceeded")
        || lower.contains("context length exceeded")
        || lower.contains("prompt is too long")
        || lower.contains("too many tokens")
        || lower.contains("kv cache out of physical blocks")
        || (lower.contains("n_ctx") && (lower.contains("exceed") || lower.contains("overflow")))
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
        let mut supports_server_compaction = false;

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
                        if endpoint.backend == BackendKind::Dubu {
                            supports_server_compaction = entry
                                .get("supports_compaction")
                                .and_then(Value::as_bool)
                                .unwrap_or(false);
                        }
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
            supports_server_compaction,
            warnings,
        })
    }

    pub async fn compact_context_server(
        &self,
        endpoint: &EndpointSpec,
        budget: &ContextBudget,
        messages: &[ChatMessage],
        preserve_recent: usize,
        target_tokens: usize,
        instructions: Option<&str>,
    ) -> Result<ServerCompactResponse> {
        let base = endpoint.base_url.trim_end_matches('/');
        let url = format!("{base}/v1/compact");
        let timeout = Duration::from_secs(budget.turn_timeout_secs.max(15));
        let formatted_msgs: Vec<Value> = if endpoint.backend == BackendKind::OpenAiCompat {
            openai_messages(messages)
        } else {
            messages.iter().map(chat_message_json).collect()
        };
        let payload = json!({
            "model": endpoint.model,
            "messages": formatted_msgs,
            "target_tokens": target_tokens,
            "preserve_recent": preserve_recent,
            "strategy": "summarize",
            "instructions": instructions,
            "max_summary_tokens": budget.max_summary_tokens,
        });
        let (status, val) = self
            .post_json(&url, &payload, endpoint.api_key.as_deref(), timeout)
            .await?;
        if !status.is_success() {
            bail!("server compact endpoint {url} returned HTTP {status}: {val}");
        }
        Ok(serde_json::from_value(val)?)
    }

    pub async fn summarize_for_compaction(
        &self,
        endpoint: &EndpointSpec,
        budget: &ContextBudget,
        candidate: &CheckpointCandidate,
        focus_instructions: Option<&str>,
    ) -> Result<String> {
        let system_msg = ChatMessage::system(
            "You are a precise session state summarizer. Produce a concise, factual checkpoint of the coding session below using these exact headings:\n\
             ## Goal & Constraints\n\
             ## Completed Work & Modified Files\n\
             ## Key Decisions & Findings\n\
             ## Active Errors / Open Issues\n\
             ## Immediate Next Steps\n\
             Preserve exact file paths, symbol names, command outcomes, and unresolved errors. Do not invent facts.",
        );
        let mut user_body = String::new();
        if let Some(ref prior) = candidate.prior_checkpoint {
            user_body.push_str("### Prior Checkpoint\n");
            user_body.push_str(prior);
            user_body.push_str("\n\n");
        }
        if let Some(inst) = focus_instructions
            && !inst.trim().is_empty()
        {
            user_body.push_str(&format!("### Focus Instructions\n{}\n\n", inst.trim()));
        }
        user_body.push_str("### Transcript to Compact\n");
        user_body.push_str(&candidate.formatted_transcript);

        let msgs = [system_msg, ChatMessage::user(user_body)];
        let sum_out_cap = budget
            .max_summary_tokens
            .clamp(128, (budget.target_context_tokens / 2).max(128));
        let sum_budget = ContextBudget {
            min_output_headroom: sum_out_cap,
            ..budget.clone()
        };
        let est = (msgs[0].content.len() + msgs[1].content.len()).div_ceil(3);
        let resp = self
            .chat_completion(
                ChatRequest {
                    endpoint,
                    messages: &msgs,
                    allowed_tools: &[],
                    budget: &sum_budget,
                    estimated_prompt_tokens: est,
                    stream: false,
                    thinking_override: Some(ThinkingEffort::Off),
                },
                None,
            )
            .await?;
        let text = resp.parsed.content.trim().to_owned();
        if text.is_empty() {
            bail!("summarizer returned empty checkpoint");
        }
        Ok(text)
    }

    /// Execute a chat completion request (streaming SSE or blocking) with structural tag / GBNF
    /// grammar binding and guaranteed output-token headroom.
    pub async fn chat_completion(
        &self,
        req: ChatRequest<'_>,
        on_delta: Option<mpsc::UnboundedSender<StreamDelta>>,
    ) -> Result<ChatResponse> {
        self.chat_completion_with_schema(req, on_delta, None).await
    }

    pub(crate) async fn chat_completion_with_schema(
        &self,
        req: ChatRequest<'_>,
        on_delta: Option<mpsc::UnboundedSender<StreamDelta>>,
        schema: Option<Value>,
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

        let mut payload = build_chat_payload(&req, max_tokens);
        if let Some(schema) = schema {
            // llama.cpp must treat constrained output as the answer, including on
            // chat templates that normally separate a reasoning prefix.
            payload["reasoning_format"] = json!("none");
            payload["response_format"] = json!({
                "type": "json_schema",
                "json_schema": {"name": "research", "schema": schema, "strict": true}
            });
        }
        let body_bytes = Bytes::from(serde_json::to_vec(&payload)?);

        let started = Instant::now();
        let max_attempts = req.endpoint.max_rate_limit_retries.saturating_add(1);
        for attempt in 0..max_attempts {
            let remaining = timeout.saturating_sub(started.elapsed());
            if remaining.is_zero() {
                bail!(
                    "chat_completion timed out before attempt {} to {url}",
                    attempt + 1
                );
            }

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
            let http_req = builder.body(Full::new(body_bytes.clone()))?;

            let resp = tokio::time::timeout(remaining, self.http.request(http_req))
                .await
                .with_context(|| format!("chat_completion timed out connecting to {url}"))??;
            let status = resp.status();
            if !status.is_success() {
                let retry_after = resp
                    .headers()
                    .get("retry-after")
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_owned);
                let err_bytes = tokio::time::timeout(
                    timeout
                        .saturating_sub(started.elapsed())
                        .max(Duration::from_secs(1)),
                    resp.into_body().collect(),
                )
                .await
                .with_context(|| format!("chat_completion error body read timed out for {url}"))??
                .to_bytes();
                let err_text = String::from_utf8_lossy(&err_bytes);
                if attempt + 1 < max_attempts
                    && let Some(delay) = classify_http_retry(
                        status,
                        retry_after.as_deref(),
                        &err_text,
                        attempt,
                        req.endpoint.max_retry_delay_secs,
                    )
                    && started.elapsed() + delay < timeout
                {
                    if !delay.is_zero() {
                        tokio::time::sleep(delay).await;
                    }
                    continue;
                }
                bail!("LLM endpoint {url} returned HTTP {status}: {err_text}");
            }

            if req.stream {
                return self
                    .consume_sse_response(resp, started, timeout, on_delta)
                    .await;
            }
            let remaining_after = timeout
                .saturating_sub(started.elapsed())
                .max(Duration::from_secs(1));
            let body = tokio::time::timeout(remaining_after, resp.into_body().collect())
                .await
                .with_context(|| format!("chat_completion body read timed out for {url}"))??
                .to_bytes();
            let val: Value = serde_json::from_slice(&body)
                .with_context(|| "invalid JSON from /v1/chat/completions")?;
            return parse_non_streaming_response(&val, started.elapsed().as_millis() as u64);
        }

        unreachable!("chat_completion retry loop always returns or bails")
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

    Value::Object(root)
}

fn classify_http_retry(
    status: StatusCode,
    retry_after_header: Option<&str>,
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
        {
            return None;
        }
        let header_secs = retry_after_header
            .map(str::trim)
            .and_then(|s| s.parse::<u64>().ok());
        let body_secs = serde_json::from_str::<Value>(body).ok().and_then(|v| {
            let meta = v.get("error").and_then(|e| e.get("metadata"))?;
            meta.get("retry_after_seconds")
                .and_then(Value::as_u64)
                .or_else(|| {
                    meta.get("retry_after_seconds")
                        .and_then(Value::as_f64)
                        .map(|f| f.ceil().max(0.0) as u64)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::RiskTier;

    #[test]
    fn classify_http_retry_distinguishes_transient_429_from_daily_quota() {
        let upstream_429 = r#"{"error":{"code":429,"metadata":{"limit_source":"upstream_provider_shared_pool","retry_after_seconds":60}}}"#;
        assert_eq!(
            classify_http_retry(StatusCode::TOO_MANY_REQUESTS, None, upstream_429, 0, 15),
            Some(Duration::from_secs(15))
        );
        assert_eq!(
            classify_http_retry(StatusCode::TOO_MANY_REQUESTS, Some("4"), "{}", 0, 15),
            Some(Duration::from_secs(4))
        );
        assert_eq!(
            classify_http_retry(StatusCode::TOO_MANY_REQUESTS, None, "{}", 1, 15),
            Some(Duration::from_secs(4))
        );

        let daily_429 = r#"{"error":{"message":"Rate limit exceeded: free-models-per-day.","code":429,"metadata":{"limit_source":"openrouter_free_tier_daily"}}}"#;
        assert_eq!(
            classify_http_retry(StatusCode::TOO_MANY_REQUESTS, None, daily_429, 0, 15),
            None
        );

        assert_eq!(
            classify_http_retry(StatusCode::BAD_GATEWAY, None, "bad gateway", 0, 15),
            Some(Duration::from_secs(2))
        );
        assert_eq!(
            classify_http_retry(StatusCode::BAD_REQUEST, None, "bad request", 0, 15),
            None
        );
    }

    #[test]
    fn openai_compat_payload_includes_tools_only_when_native_tools_enabled() {
        let spec_b = ToolSpec {
            name: "z_tool".to_owned(),
            description: "Second".to_owned(),
            parameters: json!({"type": "object", "properties": {"b": {"type": "string"}, "a": {"type": "number"}}}),
            risk_tier: RiskTier::Tier1ReadOnly,
            allowed_phases: vec![crate::types::Phase::Exec],
        };
        let spec_a = ToolSpec {
            name: "a_tool".to_owned(),
            description: "First".to_owned(),
            parameters: json!({"type": "object", "properties": {}}),
            risk_tier: RiskTier::Tier1ReadOnly,
            allowed_phases: vec![crate::types::Phase::Exec],
        };
        let allowed = vec![&spec_b, &spec_a];
        let budget = ContextBudget::default();
        let msgs = vec![ChatMessage::user("hi")];

        let mut endpoint = EndpointSpec {
            backend: BackendKind::OpenAiCompat,
            native_tools: false,
            ..EndpointSpec::default()
        };
        let payload_off = build_chat_payload(
            &ChatRequest {
                endpoint: &endpoint,
                messages: &msgs,
                allowed_tools: &allowed,
                budget: &budget,
                estimated_prompt_tokens: 100,
                stream: false,
                thinking_override: None,
            },
            1024,
        );
        assert!(payload_off.get("tools").is_none());

        endpoint.native_tools = true;
        let payload_on = build_chat_payload(
            &ChatRequest {
                endpoint: &endpoint,
                messages: &msgs,
                allowed_tools: &allowed,
                budget: &budget,
                estimated_prompt_tokens: 100,
                stream: false,
                thinking_override: None,
            },
            1024,
        );
        let tools = payload_on["tools"].as_array().expect("tools array");
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0]["function"]["name"], "a_tool");
        assert_eq!(tools[1]["function"]["name"], "z_tool");
    }
}
