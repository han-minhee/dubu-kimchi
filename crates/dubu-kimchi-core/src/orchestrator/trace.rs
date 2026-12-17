use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::llm::client::UsageStats;
use crate::types::Phase;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TraceStats {
    pub turns: usize,
    pub phase_transitions: usize,
    pub recoveries: usize,
    pub model_swaps: usize,
    pub total_swap_ms: u64,
    pub total_prompt_tokens: usize,
    pub total_cached_tokens: usize,
    pub total_completion_tokens: usize,
    pub kv_cache_hit_ratio: f64,
    pub prefix_sha256: String,
    pub prefix_invariance_checks: usize,
    pub prefix_invariance_violations: usize,
    pub edit_attempts: usize,
    pub edit_rejections: usize,
    pub shell_runs: usize,
    pub shell_failures: usize,
    pub empty_turns: usize,
    pub truncated_tool_calls: usize,
    pub compactions: usize,
    pub egress_blocked: usize,
    #[serde(default)]
    pub total_estimated_usd: f64,
    #[serde(default)]
    pub images_sent: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceEntry {
    pub timestamp_ms: u128,
    pub event_type: String,
    pub phase: Phase,
    pub model: Option<String>,
    pub thinking: Option<String>,
    pub detail: Value,
}

pub struct TraceLogger {
    path: PathBuf,
    file: File,
    pub stats: TraceStats,
}

impl TraceLogger {
    pub fn create(session_dir: &Path, prefix_sha256: String) -> Result<Self> {
        std::fs::create_dir_all(session_dir)?;
        let path = session_dir.join("trace.jsonl");
        let file = OpenOptions::new().create(true).append(true).open(&path)?;
        Ok(Self {
            path,
            file,
            stats: TraceStats {
                prefix_sha256,
                ..TraceStats::default()
            },
        })
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn log(
        &mut self,
        event_type: &str,
        phase: Phase,
        model: Option<&str>,
        thinking: Option<&str>,
        detail: Value,
    ) {
        let entry = TraceEntry {
            timestamp_ms: now_ms(),
            event_type: event_type.to_owned(),
            phase,
            model: model.map(str::to_owned),
            thinking: thinking.map(str::to_owned),
            detail,
        };
        if let Ok(line) = serde_json::to_string(&entry) {
            let _ = writeln!(self.file, "{line}");
            let _ = self.file.flush();
        }
    }

    pub fn record_usage(&mut self, usage: &UsageStats) {
        self.stats.total_prompt_tokens += usage.prompt_tokens;
        self.stats.total_cached_tokens += usage.cached_tokens;
        self.stats.total_completion_tokens += usage.completion_tokens;
        if self.stats.total_prompt_tokens > 0 {
            self.stats.kv_cache_hit_ratio =
                self.stats.total_cached_tokens as f64 / self.stats.total_prompt_tokens as f64;
        }
    }

    pub fn log_phase_transition(
        &mut self,
        from: Phase,
        to: Phase,
        model: &str,
        thinking: &str,
        swap_ms: u64,
        reason: &str,
    ) {
        self.stats.phase_transitions += 1;
        if to == Phase::Recover {
            self.stats.recoveries += 1;
        }
        self.log(
            "phase_transition",
            to,
            Some(model),
            Some(thinking),
            json!({
                "from": from.as_str(),
                "to": to.as_str(),
                "swap_ms": swap_ms,
                "reason": reason,
            }),
        );
    }
}

fn now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis())
}
