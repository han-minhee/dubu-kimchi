use std::collections::BTreeMap;
use std::time::Instant;

use serde_json::Value;
use tokio::sync::mpsc;

use super::wire::extract_usage_into;
use super::{ChatResponse, StreamDelta, UsageStats};
use crate::llm::parser::{RawNativeToolCall, parse_assistant_turn};

pub(super) struct SseAccumulator {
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
    pub(super) fn new(
        started: Instant,
        on_delta: Option<mpsc::UnboundedSender<StreamDelta>>,
    ) -> Self {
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

    pub(super) fn process_line(&mut self, line_bytes: &[u8]) {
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

    pub(super) fn finish(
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
