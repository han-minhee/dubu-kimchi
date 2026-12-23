use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use bytes::Bytes;
use http::{Method, Request, StatusCode};
use http_body_util::{BodyExt, Full};
use hyper_util::client::legacy::{Client, connect::HttpConnector};
use hyper_util::rt::TokioExecutor;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::config::{BackendKind, ContextBudget, EndpointSpec, ThinkingEffort};
use crate::context::epoch::CheckpointCandidate;
use crate::llm::limits::ApiLimitTracker;
use crate::llm::parser::ParsedTurn;
use crate::types::{ChatMessage, ImageAttachment, ToolSpec};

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
    pub session_id: Option<&'a str>,
}

#[derive(Debug, Clone)]
pub struct ChatResponse {
    pub parsed: ParsedTurn,
    pub raw_content: String,
    pub finish_reason: Option<String>,
    pub usage: UsageStats,
    pub ttft_ms: Option<u64>,
    pub latency_ms: u64,
    pub images_sent: usize,
    pub rate_limit_headers: BTreeMap<String, String>,
}

#[derive(Clone)]
pub struct LlmClient {
    http: HttpClient,
    limits: Option<Arc<ApiLimitTracker>>,
}

impl Default for LlmClient {
    fn default() -> Self {
        Self::new()
    }
}

#[must_use]
pub fn endpoint_v1_url(base_url: &str, suffix: &str) -> String {
    let base = base_url.trim().trim_end_matches('/');
    let suffix = suffix.trim_start_matches('/');
    if base.ends_with("/v1") {
        format!("{base}/{suffix}")
    } else {
        format!("{base}/v1/{suffix}")
    }
}

#[must_use]
pub fn endpoint_root_url(base_url: &str, suffix: &str) -> String {
    let base = base_url.trim().trim_end_matches('/');
    let root = base
        .strip_suffix("/v1")
        .map(|s| s.trim_end_matches('/'))
        .unwrap_or(base);
    let suffix = suffix.trim_start_matches('/');
    format!("{root}/{suffix}")
}

#[must_use]
pub(crate) fn is_https_url(url: &str) -> bool {
    url.trim_start()
        .to_ascii_lowercase()
        .starts_with("https://")
}

impl LlmClient {
    #[must_use]
    pub fn new() -> Self {
        let connector = HttpConnector::new();
        let http = Client::builder(TokioExecutor::new()).build(connector);
        Self { http, limits: None }
    }

    #[must_use]
    pub fn with_limits(limits: Arc<ApiLimitTracker>) -> Self {
        let mut client = Self::new();
        client.limits = Some(limits);
        client
    }

    #[must_use]
    pub fn limit_tracker(&self) -> Option<&Arc<ApiLimitTracker>> {
        self.limits.as_ref()
    }

    pub(crate) async fn get_json(
        &self,
        url: &str,
        api_key: Option<&str>,
        timeout: Duration,
    ) -> Result<(StatusCode, Value)> {
        self.get_json_with_headers(url, api_key, &BTreeMap::new(), timeout)
            .await
    }

    pub(crate) async fn get_json_with_headers(
        &self,
        url: &str,
        api_key: Option<&str>,
        extra_headers: &BTreeMap<String, String>,
        timeout: Duration,
    ) -> Result<(StatusCode, Value)> {
        let (status, _, body) = self
            .send_raw(Method::GET, url, None, api_key, extra_headers, timeout)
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
        let (status, _, body) = self
            .send_raw(
                Method::POST,
                url,
                Some(Bytes::from(bytes)),
                api_key,
                &BTreeMap::new(),
                timeout,
            )
            .await?;
        let val = serde_json::from_slice(&body).unwrap_or(Value::Null);
        Ok((status, val))
    }

    pub async fn fetch_remote_usage(
        &self,
        url: &str,
        api_key: Option<&str>,
        extra_headers: &BTreeMap<String, String>,
    ) -> Result<Value> {
        let (status, val) = self
            .get_json_with_headers(url, api_key, extra_headers, Duration::from_secs(10))
            .await
            .with_context(|| format!("failed to fetch remote usage from {url}"))?;
        if !status.is_success() {
            bail!("remote usage endpoint {url} returned HTTP {status}: {val}");
        }
        Ok(val)
    }

    async fn send_raw(
        &self,
        method: Method,
        url: &str,
        body: Option<Bytes>,
        api_key: Option<&str>,
        extra_headers: &BTreeMap<String, String>,
        timeout: Duration,
    ) -> Result<(StatusCode, BTreeMap<String, String>, Bytes)> {
        let headers = build_request_headers(api_key, extra_headers, false, None)?;
        if is_https_url(url) {
            return send_raw_https(&method, url, body.as_deref(), &headers, timeout).await;
        }
        let mut builder = Request::builder().method(method).uri(url);
        for (k, v) in &headers {
            builder = builder.header(k.as_str(), v.as_str());
        }
        let req = builder.body(Full::new(body.unwrap_or_default()))?;
        let resp = tokio::time::timeout(timeout, self.http.request(req))
            .await
            .with_context(|| format!("HTTP request timed out for {url}"))??;
        let status = resp.status();
        let rl_headers = extract_rate_limit_headers_from_http(resp.headers());
        let collected = tokio::time::timeout(timeout, resp.into_body().collect())
            .await
            .with_context(|| format!("HTTP body read timed out for {url}"))??;
        Ok((status, rl_headers, collected.to_bytes()))
    }

    /// Preflight-verify server health and active `n_ctx` / `max_model_len` before starting a loop.
    pub async fn preflight(
        &self,
        endpoint: &EndpointSpec,
        budget: &ContextBudget,
    ) -> Result<PreflightReport> {
        let base = endpoint.base_url.trim_end_matches('/');
        let timeout = Duration::from_secs(15);
        let resolved_key = endpoint.resolved_api_key();
        let api_key = resolved_key.as_deref();
        let eff_budget = endpoint.effective_budget(budget);
        let mut warnings = Vec::new();
        let mut reported_ctx: Option<usize> = None;
        let mut supports_server_compaction = false;

        if let Some(ref env_name) = endpoint.api_key_env
            && !env_name.trim().is_empty()
            && resolved_key.is_none()
        {
            warnings.push(format!(
                "env var `{env_name}` for {} ({}) is not set or empty",
                endpoint.model,
                endpoint.backend.as_str()
            ));
        }

        match endpoint.backend {
            BackendKind::Vllm | BackendKind::Dubu => {
                if endpoint.backend == BackendKind::Dubu {
                    let healthz_url = endpoint_root_url(base, "healthz");
                    let (h_status, _) = self
                        .get_json(&healthz_url, api_key, timeout)
                        .await
                        .with_context(|| format!("preflight /healthz failed for {base}"))?;
                    if !h_status.is_success() {
                        bail!("preflight /healthz returned HTTP {h_status} for {base}");
                    }
                } else {
                    let (h_status, _) = self
                        .get_json(&format!("{base}/health"), api_key, timeout)
                        .await
                        .with_context(|| format!("preflight /health failed for {base}"))?;
                    if !h_status.is_success() {
                        bail!("preflight /health returned HTTP {h_status} for {base}");
                    }
                }

                let (m_status, models_val) = self
                    .get_json_with_headers(
                        &endpoint_v1_url(base, "models"),
                        api_key,
                        &endpoint.extra_headers,
                        timeout,
                    )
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
            BackendKind::OpenAiCompat => {
                if !is_https_url(base) {
                    let (h_status, _) = self
                        .get_json_with_headers(
                            &format!("{base}/health"),
                            api_key,
                            &endpoint.extra_headers,
                            timeout,
                        )
                        .await
                        .with_context(|| format!("preflight /health failed for {base}"))?;
                    if !h_status.is_success()
                        && !matches!(
                            h_status,
                            StatusCode::NOT_FOUND | StatusCode::METHOD_NOT_ALLOWED
                        )
                    {
                        bail!("preflight /health returned HTTP {h_status} for {base}");
                    }
                }

                let mut models_url = endpoint_v1_url(base, "models");
                let (mut m_status, mut models_val) = self
                    .get_json_with_headers(&models_url, api_key, &endpoint.extra_headers, timeout)
                    .await
                    .with_context(|| format!("preflight {models_url} failed"))?;
                if matches!(
                    m_status,
                    StatusCode::NOT_FOUND | StatusCode::METHOD_NOT_ALLOWED
                ) && let Some(root_prefix) = base.strip_suffix("/openai/v1")
                {
                    let fallback_url = format!("{root_prefix}/v1/models");
                    if let Ok((fb_status, fb_val)) = self
                        .get_json_with_headers(
                            &fallback_url,
                            api_key,
                            &endpoint.extra_headers,
                            timeout,
                        )
                        .await
                    {
                        models_url = fallback_url;
                        m_status = fb_status;
                        models_val = fb_val;
                    }
                }
                if matches!(m_status, StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN) {
                    let hint = endpoint
                        .api_key_env
                        .as_deref()
                        .map(|e| format!(" (check env `{e}` or `api_key`)"))
                        .unwrap_or_default();
                    bail!(
                        "authentication failed ({m_status}) at {models_url} for {}{hint}",
                        endpoint.model
                    );
                }
                if m_status.is_success() {
                    if let Some(arr) = models_val.get("data").and_then(Value::as_array) {
                        let matched = arr
                            .iter()
                            .find(|m| m.get("id").and_then(Value::as_str) == Some(&endpoint.model));
                        if let Some(entry) = matched {
                            reported_ctx = entry
                                .get("max_model_len")
                                .or_else(|| entry.get("context_length"))
                                .or_else(|| entry.get("limit").and_then(|l| l.get("context")))
                                .and_then(Value::as_u64)
                                .map(|v| v as usize);
                        } else if !arr.is_empty() {
                            warnings.push(format!(
                                "model `{}` not found in catalog at {models_url}",
                                endpoint.model
                            ));
                        }
                    }
                } else if matches!(
                    m_status,
                    StatusCode::NOT_FOUND | StatusCode::METHOD_NOT_ALLOWED
                ) {
                    warnings.push(format!(
                        "endpoint {models_url} returned HTTP {m_status}; skipping model catalog check"
                    ));
                } else {
                    warnings.push(format!(
                        "endpoint {models_url} returned HTTP {m_status}; continuing with configured limits"
                    ));
                }
                if reported_ctx.is_none() {
                    reported_ctx = endpoint.limits.max_context_tokens;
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
            if ctx < eff_budget.target_context_tokens {
                bail!(
                    "preflight failed for {} ({}): active context length {} < configured target_context_tokens {}",
                    endpoint.model,
                    endpoint.backend.as_str(),
                    ctx,
                    eff_budget.target_context_tokens
                );
            }
            if ctx < eff_budget.target_context_tokens + eff_budget.min_output_headroom {
                warnings.push(format!(
                    "active context {} leaves less than min_output_headroom {} beyond target {}",
                    ctx, eff_budget.min_output_headroom, eff_budget.target_context_tokens
                ));
            }
        } else {
            warnings.push(format!(
                "endpoint {} did not report max_model_len/n_ctx; verify server context >= {}",
                base, eff_budget.target_context_tokens
            ));
        }

        Ok(PreflightReport {
            backend: endpoint.backend,
            model: endpoint.model.clone(),
            base_url: endpoint.base_url.clone(),
            healthy: true,
            reported_context_len: reported_ctx,
            target_context_tokens: eff_budget.target_context_tokens,
            min_output_headroom: eff_budget.min_output_headroom,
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
        let url = endpoint_root_url(&endpoint.base_url, "admin/v1/kv/compact");
        let timeout = Duration::from_secs(budget.turn_timeout_secs.max(15));
        let (formatted_msgs, _) = format_messages_for_endpoint(messages, endpoint);
        let payload = json!({
            "model": endpoint.model,
            "messages": formatted_msgs,
            "target_tokens": target_tokens,
            "preserve_recent": preserve_recent,
            "strategy": "summarize",
            "instructions": instructions,
            "max_summary_tokens": budget.max_summary_tokens,
        });
        let resolved_key = endpoint.resolved_api_key();
        let (status, val) = self
            .post_json(&url, &payload, resolved_key.as_deref(), timeout)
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
        let (text, _usage) = self
            .summarize_for_compaction_with_usage(
                endpoint,
                budget,
                candidate,
                focus_instructions,
                None,
            )
            .await?;
        Ok(text)
    }

    pub async fn summarize_for_compaction_with_usage(
        &self,
        endpoint: &EndpointSpec,
        budget: &ContextBudget,
        candidate: &CheckpointCandidate,
        focus_instructions: Option<&str>,
        session_id: Option<&str>,
    ) -> Result<(String, UsageStats)> {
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
                    session_id,
                },
                None,
            )
            .await?;
        let text = resp.parsed.content.trim().to_owned();
        if text.is_empty() {
            bail!("summarizer returned empty checkpoint");
        }
        Ok((text, resp.usage))
    }

    /// Inspect a single image via a vision-capable endpoint and return its textual analysis + usage.
    pub async fn inspect_image(
        &self,
        endpoint: &EndpointSpec,
        budget: &ContextBudget,
        attachment: &ImageAttachment,
        question: Option<&str>,
        session_id: Option<&str>,
    ) -> Result<ChatResponse> {
        let system_msg = ChatMessage::system(
            "You are a precise visual code & UI inspector. Describe relevant text, layout, errors, \
             colors, and structural details directly observed in the attached image without inventing facts.",
        );
        let prompt = match question.map(str::trim).filter(|q| !q.is_empty()) {
            Some(q) => format!("Inspect `{}` and answer: {q}", attachment.path),
            None => format!(
                "Inspect `{}` and summarize all relevant UI elements, text, errors, and layout details.",
                attachment.path
            ),
        };
        let user_msg = ChatMessage::user_with_images(prompt, vec![attachment.clone()]);
        let msgs = [system_msg, user_msg];
        let eff_budget = endpoint.effective_budget(budget);
        self.chat_completion(
            ChatRequest {
                endpoint,
                messages: &msgs,
                allowed_tools: &[],
                budget: &eff_budget,
                estimated_prompt_tokens: 1024,
                stream: false,
                thinking_override: Some(ThinkingEffort::Low),
                session_id,
            },
            None,
        )
        .await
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
        let url = endpoint_v1_url(&req.endpoint.base_url, "chat/completions");
        let eff_budget = req.endpoint.effective_budget(req.budget);
        let timeout = Duration::from_secs(eff_budget.turn_timeout_secs.max(10));

        let remaining_ctx = eff_budget
            .target_context_tokens
            .saturating_sub(req.estimated_prompt_tokens);
        let mut max_tokens = eff_budget
            .min_output_headroom
            .max(remaining_ctx.min(eff_budget.min_output_headroom.saturating_mul(2)))
            .min(eff_budget.target_context_tokens.max(1024));
        if let Some(cap) = req.endpoint.limits.max_output_tokens.filter(|&c| c > 0) {
            max_tokens = max_tokens.min(cap).max(1);
        }

        let (mut payload, images_sent) = build_chat_payload_with_images(&req, max_tokens);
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
        let resolved_key = req.endpoint.resolved_api_key();
        let session_header = req
            .endpoint
            .session_id_header
            .as_deref()
            .zip(req.session_id);
        let headers = build_request_headers(
            resolved_key.as_deref(),
            &req.endpoint.extra_headers,
            req.stream,
            session_header,
        )?;
        let use_https = is_https_url(&url);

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

            if use_https {
                if req.stream {
                    match chat_completion_https_stream(
                        &url,
                        &body_bytes,
                        &headers,
                        started,
                        remaining,
                        on_delta.clone(),
                        images_sent,
                    )
                    .await?
                    {
                        HttpsStreamOutcome::Ok(chat_resp) => return Ok(chat_resp),
                        HttpsStreamOutcome::HttpError {
                            status,
                            headers: rl_headers,
                            body: err_bytes,
                        } => {
                            let err_text = String::from_utf8_lossy(&err_bytes);
                            if attempt + 1 < max_attempts
                                && let Some(delay) = classify_http_retry_headers(
                                    status,
                                    &rl_headers,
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
                    }
                } else {
                    let (status, rl_headers, body) =
                        send_raw_https(&Method::POST, &url, Some(&body_bytes), &headers, remaining)
                            .await?;
                    if !status.is_success() {
                        let err_text = String::from_utf8_lossy(&body);
                        if attempt + 1 < max_attempts
                            && let Some(delay) = classify_http_retry_headers(
                                status,
                                &rl_headers,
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
                    let val: Value = serde_json::from_slice(&body)
                        .with_context(|| "invalid JSON from /v1/chat/completions")?;
                    return parse_non_streaming_response(
                        &val,
                        started.elapsed().as_millis() as u64,
                        images_sent,
                        rl_headers,
                    );
                }
            }

            let mut builder = Request::builder().method(Method::POST).uri(&url);
            for (k, v) in &headers {
                builder = builder.header(k.as_str(), v.as_str());
            }
            let http_req = builder.body(Full::new(body_bytes.clone()))?;

            let resp = tokio::time::timeout(remaining, self.http.request(http_req))
                .await
                .with_context(|| format!("chat_completion timed out connecting to {url}"))??;
            let status = resp.status();
            let rl_headers = extract_rate_limit_headers_from_http(resp.headers());
            if !status.is_success() {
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
                    && let Some(delay) = classify_http_retry_headers(
                        status,
                        &rl_headers,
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
                    .consume_sse_response(resp, started, timeout, on_delta, images_sent, rl_headers)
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
            return parse_non_streaming_response(
                &val,
                started.elapsed().as_millis() as u64,
                images_sent,
                rl_headers,
            );
        }

        unreachable!("chat_completion retry loop always returns or bails")
    }

    async fn consume_sse_response(
        &self,
        resp: http::Response<hyper::body::Incoming>,
        started: Instant,
        timeout: Duration,
        on_delta: Option<mpsc::UnboundedSender<StreamDelta>>,
        images_sent: usize,
        rate_limit_headers: BTreeMap<String, String>,
    ) -> Result<ChatResponse> {
        let mut body_stream = resp.into_body();
        let mut raw_buf: Vec<u8> = Vec::new();
        let mut acc = SseAccumulator::new(started, on_delta);
        let deadline = tokio::time::Instant::from_std(started + timeout);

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
                acc.process_line(&raw_buf[read_offset..end]);
                read_offset = end + 1;
            }
            if read_offset > 0 {
                raw_buf.drain(..read_offset);
            }
        }
        if !raw_buf.is_empty() {
            acc.process_line(&raw_buf);
        }

        Ok(acc.finish(images_sent, rate_limit_headers))
    }
}

mod stream;
mod wire;

use stream::SseAccumulator;
use wire::{
    HttpsStreamOutcome, build_chat_payload_with_images, build_request_headers,
    chat_completion_https_stream, classify_http_retry_headers, extract_ollama_num_ctx,
    extract_rate_limit_headers_from_http, format_messages_for_endpoint,
    parse_non_streaming_response, send_raw_https,
};
#[cfg(test)]
use wire::{build_chat_payload, classify_http_retry, format_curl_config};

#[cfg(test)]
mod tests;
