use std::collections::{BTreeMap, HashSet};
use std::io::Write;
use std::path::Path;
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use bytes::Bytes;
use http::{HeaderMap, Method, Request, StatusCode};
use http_body_util::{BodyExt, Full};
use hyper_util::client::legacy::{Client, connect::HttpConnector};
use hyper_util::rt::TokioExecutor;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tempfile::NamedTempFile;
use tokio::io::AsyncReadExt;
use tokio::process::Command;
use tokio::sync::mpsc;

use crate::config::{BackendKind, ContextBudget, EndpointSpec, ThinkingEffort};
use crate::context::epoch::CheckpointCandidate;
use crate::llm::canonical::canonicalize_value;
use crate::llm::grammar::{build_llamacpp_gbnf, build_vllm_structural_tags};
use crate::llm::limits::ApiLimitTracker;
use crate::llm::parser::{ParsedTurn, RawNativeToolCall, parse_assistant_turn};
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
                    let (mut h_status, _) = self
                        .get_json(&healthz_url, api_key, timeout)
                        .await
                        .with_context(|| format!("preflight /healthz failed for {base}"))?;
                    let mut probed = "/healthz";
                    if matches!(
                        h_status,
                        StatusCode::NOT_FOUND | StatusCode::METHOD_NOT_ALLOWED
                    ) {
                        let legacy_url = endpoint_root_url(base, "health");
                        let (fb_status, _) = self
                            .get_json(&legacy_url, api_key, timeout)
                            .await
                            .with_context(|| format!("preflight /health failed for {base}"))?;
                        h_status = fb_status;
                        probed = "/health";
                    }
                    if !h_status.is_success() {
                        bail!("preflight {probed} returned HTTP {h_status} for {base}");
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
        let mut url = endpoint_root_url(&endpoint.base_url, "admin/v1/kv/compact");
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
        let (mut status, mut val) = self
            .post_json(&url, &payload, resolved_key.as_deref(), timeout)
            .await?;
        if matches!(
            status,
            StatusCode::NOT_FOUND | StatusCode::METHOD_NOT_ALLOWED
        ) {
            let legacy_url = endpoint_v1_url(&endpoint.base_url, "compact");
            let (fb_status, fb_val) = self
                .post_json(&legacy_url, &payload, resolved_key.as_deref(), timeout)
                .await?;
            url = legacy_url;
            status = fb_status;
            val = fb_val;
        }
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

struct SseAccumulator {
    started: Instant,
    on_delta: Option<mpsc::UnboundedSender<StreamDelta>>,
    full_content: String,
    full_reasoning: String,
    finish_reason: Option<String>,
    usage: UsageStats,
    ttft_ms: Option<u64>,
    native_calls: Vec<RawNativeToolCall>,
}

impl SseAccumulator {
    fn new(started: Instant, on_delta: Option<mpsc::UnboundedSender<StreamDelta>>) -> Self {
        Self {
            started,
            on_delta,
            full_content: String::new(),
            full_reasoning: String::new(),
            finish_reason: None,
            usage: UsageStats::default(),
            ttft_ms: None,
            native_calls: Vec::new(),
        }
    }

    fn process_line(&mut self, line_bytes: &[u8]) {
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
        extract_usage_into(&val, &mut self.usage);

        if let Some(choice) = val
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
        {
            if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
                self.finish_reason = Some(fr.to_owned());
            }
            if let Some(delta) = choice.get("delta") {
                if let Some(r) = delta
                    .get("reasoning_content")
                    .or_else(|| delta.get("reasoning"))
                    .and_then(Value::as_str)
                    && !r.is_empty()
                {
                    if self.ttft_ms.is_none() {
                        self.ttft_ms = Some(self.started.elapsed().as_millis() as u64);
                    }
                    self.full_reasoning.push_str(r);
                    if let Some(ref tx) = self.on_delta {
                        let _ = tx.send(StreamDelta::Thinking(r.to_owned()));
                    }
                }
                if let Some(c) = delta.get("content").and_then(Value::as_str)
                    && !c.is_empty()
                {
                    if self.ttft_ms.is_none() {
                        self.ttft_ms = Some(self.started.elapsed().as_millis() as u64);
                    }
                    self.full_content.push_str(c);
                    if let Some(ref tx) = self.on_delta {
                        let _ = tx.send(StreamDelta::Content(c.to_owned()));
                    }
                }
                if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                    for tc in tcs {
                        let idx = tc.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                        while self.native_calls.len() <= idx {
                            self.native_calls.push(RawNativeToolCall {
                                id: None,
                                name: String::new(),
                                arguments: String::new(),
                            });
                        }
                        if let Some(id) = tc.get("id").and_then(Value::as_str) {
                            self.native_calls[idx].id = Some(id.to_owned());
                        }
                        if let Some(func) = tc.get("function") {
                            if let Some(name) = func.get("name").and_then(Value::as_str) {
                                self.native_calls[idx].name.push_str(name);
                            }
                            if let Some(args) = func.get("arguments").and_then(Value::as_str) {
                                self.native_calls[idx].arguments.push_str(args);
                            }
                        }
                    }
                }
            }
        }
    }

    fn finish(
        self,
        images_sent: usize,
        rate_limit_headers: BTreeMap<String, String>,
    ) -> ChatResponse {
        let reasoning_opt = if self.full_reasoning.is_empty() {
            None
        } else {
            Some(self.full_reasoning.as_str())
        };
        let parsed = parse_assistant_turn(
            &self.full_content,
            reasoning_opt,
            &self.native_calls,
            self.finish_reason.as_deref(),
        );
        ChatResponse {
            parsed,
            raw_content: self.full_content,
            finish_reason: self.finish_reason,
            usage: self.usage,
            ttft_ms: self.ttft_ms,
            latency_ms: self.started.elapsed().as_millis() as u64,
            images_sent,
            rate_limit_headers,
        }
    }
}

fn build_request_headers(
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

fn extract_rate_limit_headers_from_http(headers: &HeaderMap) -> BTreeMap<String, String> {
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

fn curl_quote(s: &str) -> Result<String> {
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

fn write_temp_body(body: Option<&[u8]>) -> Result<Option<NamedTempFile>> {
    let Some(bytes) = body else {
        return Ok(None);
    };
    let mut tmp = NamedTempFile::new().context("failed to create temp request file for curl")?;
    tmp.write_all(bytes)?;
    tmp.flush()?;
    Ok(Some(tmp))
}

async fn send_raw_https(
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

enum HttpsStreamOutcome {
    Ok(ChatResponse),
    HttpError {
        status: StatusCode,
        headers: BTreeMap<String, String>,
        body: Bytes,
    },
}

async fn chat_completion_https_stream(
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

fn format_messages_for_endpoint(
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
fn build_chat_payload(req: &ChatRequest<'_>, max_tokens: usize) -> Value {
    build_chat_payload_with_images(req, max_tokens).0
}

fn build_chat_payload_with_images(req: &ChatRequest<'_>, max_tokens: usize) -> (Value, usize) {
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

fn classify_http_retry_headers(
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
fn classify_http_retry(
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

fn parse_non_streaming_response(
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
                session_id: None,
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
                session_id: None,
            },
            1024,
        );
        let tools = payload_on["tools"].as_array().expect("tools array");
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0]["function"]["name"], "a_tool");
        assert_eq!(tools[1]["function"]["name"], "z_tool");
        assert!(payload_off.get("reasoning_effort").is_none());
        assert!(payload_off.get("stream_options").is_none());
    }

    #[test]
    fn endpoint_v1_url_avoids_duplicate_v1() {
        assert_eq!(
            endpoint_v1_url(
                "https://opencode.ai/inference/go/openai/v1",
                "chat/completions"
            ),
            "https://opencode.ai/inference/go/openai/v1/chat/completions"
        );
        assert_eq!(
            endpoint_v1_url("https://opencode.ai/inference/go/v1/", "/models"),
            "https://opencode.ai/inference/go/v1/models"
        );
        assert_eq!(
            endpoint_v1_url("http://127.0.0.1:8000", "chat/completions"),
            "http://127.0.0.1:8000/v1/chat/completions"
        );
    }

    #[test]
    fn curl_config_escapes_quotes_and_rejects_newlines() {
        let headers = vec![("authorization".to_owned(), "Bearer tok\"en".to_owned())];
        let cfg = format_curl_config(
            &Method::POST,
            "https://opencode.ai/inference/go/openai/v1/chat/completions",
            &headers,
            Some(Path::new(r"C:\tmp\body.json")),
        )
        .unwrap();
        assert!(cfg.contains(r#"header = "authorization: Bearer tok\"en""#));
        assert!(cfg.contains(r#"data-binary = "@C:/tmp/body.json""#));

        let bad = vec![("x-bad".to_owned(), "val\ninjected".to_owned())];
        assert!(
            format_curl_config(
                &Method::GET,
                "https://opencode.ai/inference/go/v1/models",
                &bad,
                None
            )
            .is_err()
        );
    }

    #[test]
    fn opencode_go_429_quota_and_reset_headers_classified() {
        let free_limit = r#"{"type":"error","error":{"type":"FreeUsageLimitError","message":"Rate limit exceeded"}}"#;
        assert_eq!(
            classify_http_retry(StatusCode::TOO_MANY_REQUESTS, None, free_limit, 0, 30),
            None
        );

        let weekly_limit = r#"{"error":{"message":"Weekly limit reached for your Go plan"}}"#;
        assert_eq!(
            classify_http_retry(StatusCode::TOO_MANY_REQUESTS, None, weekly_limit, 0, 30),
            None
        );

        let mut hdrs = BTreeMap::new();
        hdrs.insert("x-ratelimit-reset-requests".to_owned(), "7s".to_owned());
        assert_eq!(
            classify_http_retry_headers(
                StatusCode::TOO_MANY_REQUESTS,
                &hdrs,
                r#"{"error":{"message":"rate limited"}}"#,
                0,
                30
            ),
            Some(Duration::from_secs(7))
        );
    }

    #[test]
    fn multimodal_payload_respects_vision_enable_and_image_cap() {
        let mk_img = |name: &str| ImageAttachment {
            path: name.to_owned(),
            mime_type: "image/png".to_owned(),
            width: Some(64),
            height: Some(64),
            bytes: 128,
            sha256: "abc".to_owned(),
            detail: crate::types::ImageDetail::High,
            data_base64: Some("AQID".to_owned()),
        };
        let msgs = vec![
            ChatMessage::user_with_images("first", vec![mk_img("a.png")]),
            ChatMessage::user_with_images("second", vec![mk_img("b.png")]),
        ];
        let budget = ContextBudget::default();

        let mut ep_off = EndpointSpec {
            backend: BackendKind::OpenAiCompat,
            model: "glm-text".to_owned(),
            ..EndpointSpec::default()
        };
        ep_off.vision.enabled = false;
        let (p_off, sent_off) = build_chat_payload_with_images(
            &ChatRequest {
                endpoint: &ep_off,
                messages: &msgs,
                allowed_tools: &[],
                budget: &budget,
                estimated_prompt_tokens: 100,
                stream: false,
                thinking_override: None,
                session_id: None,
            },
            512,
        );
        assert_eq!(sent_off, 0);
        assert!(p_off.get("temperature").is_some());
        assert!(
            p_off["messages"][0]["content"]
                .as_str()
                .unwrap()
                .contains("vision disabled on glm-text")
        );

        let mut ep_on = EndpointSpec {
            backend: BackendKind::OpenAiCompat,
            model: "kimi-k3.1-pro".to_owned(),
            send_temperature: false,
            send_reasoning_effort: true,
            include_stream_usage: true,
            supported_thinking_efforts: vec![
                ThinkingEffort::Low,
                ThinkingEffort::High,
                ThinkingEffort::XHigh,
            ],
            ..EndpointSpec::default()
        };
        ep_on.vision.enabled = true;
        ep_on.vision.max_images_per_request = 1;
        let (p_on, sent_on) = build_chat_payload_with_images(
            &ChatRequest {
                endpoint: &ep_on,
                messages: &msgs,
                allowed_tools: &[],
                budget: &budget,
                estimated_prompt_tokens: 100,
                stream: true,
                thinking_override: Some(ThinkingEffort::Medium),
                session_id: Some("sess_abc"),
            },
            512,
        );
        assert_eq!(sent_on, 1);
        assert!(p_on.get("temperature").is_none());
        // Medium snaps down to Low in [Low, High, XHigh]
        assert_eq!(p_on["reasoning_effort"], "low");
        assert_eq!(p_on["stream_options"]["include_usage"], true);
        // First image omitted due to max_images_per_request=1; second sent as image_url
        assert!(
            p_on["messages"][0]["content"]
                .as_str()
                .unwrap()
                .contains("max_images_per_request")
        );
        assert_eq!(
            p_on["messages"][1]["content"][1]["image_url"]["url"],
            "data:image/png;base64,AQID"
        );
    }

    #[test]
    fn request_headers_inject_default_user_agent_and_session_header() {
        let extra = BTreeMap::new();
        let hdrs = build_request_headers(
            Some("secret_tok"),
            &extra,
            true,
            Some(("x-opencode-session", "sess_123")),
        )
        .unwrap();
        assert!(
            hdrs.iter()
                .any(|(k, v)| k == "user-agent" && v.starts_with("dubu-kimchi/"))
        );
        assert!(
            hdrs.iter()
                .any(|(k, v)| k == "x-opencode-session" && v == "sess_123")
        );
        assert!(
            hdrs.iter()
                .any(|(k, v)| k == "authorization" && v == "Bearer secret_tok")
        );

        let mut custom = BTreeMap::new();
        custom.insert("User-Agent".to_owned(), "custom-agent/2.0".to_owned());
        custom.insert("x-opencode-session".to_owned(), "override".to_owned());
        let hdrs2 = build_request_headers(
            None,
            &custom,
            false,
            Some(("x-opencode-session", "sess_123")),
        )
        .unwrap();
        assert_eq!(
            hdrs2
                .iter()
                .filter(|(k, _)| k.eq_ignore_ascii_case("user-agent"))
                .count(),
            1
        );
        assert_eq!(
            hdrs2
                .iter()
                .filter(|(k, _)| k.eq_ignore_ascii_case("x-opencode-session"))
                .count(),
            1
        );
    }

    #[test]
    fn endpoint_root_url_normalizes_v1_and_slashes() {
        assert_eq!(
            endpoint_root_url("http://127.0.0.1:8080", "healthz"),
            "http://127.0.0.1:8080/healthz"
        );
        assert_eq!(
            endpoint_root_url("http://127.0.0.1:8080/", "/healthz"),
            "http://127.0.0.1:8080/healthz"
        );
        assert_eq!(
            endpoint_root_url("http://127.0.0.1:8080/v1", "admin/v1/kv/compact"),
            "http://127.0.0.1:8080/admin/v1/kv/compact"
        );
        assert_eq!(
            endpoint_root_url("http://127.0.0.1:8080/proxy/v1/", "/admin/v1/models/m/load"),
            "http://127.0.0.1:8080/proxy/admin/v1/models/m/load"
        );
    }
}
