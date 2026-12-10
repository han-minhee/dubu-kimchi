use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendKind {
    Vllm,
    #[serde(alias = "llama_cpp")]
    LlamaCpp,
    Ollama,
    Dubu,
    OpenAiCompat,
}

impl BackendKind {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Vllm => "vllm",
            Self::LlamaCpp => "llamacpp",
            Self::Ollama => "ollama",
            Self::Dubu => "dubu",
            Self::OpenAiCompat => "openai_compat",
        }
    }

    fn from_env_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "vllm" => Some(Self::Vllm),
            "llamacpp" | "llama_cpp" | "llama.cpp" => Some(Self::LlamaCpp),
            "ollama" => Some(Self::Ollama),
            "dubu" | "dubu-server" => Some(Self::Dubu),
            "openai_compat" | "openai" => Some(Self::OpenAiCompat),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ServingTopology {
    SingleModelAdaptive,
    SleepSwappedDual,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThinkingEffort {
    Off,
    Low,
    Medium,
    High,
    #[serde(rename = "xhigh", alias = "x_high")]
    XHigh,
}

impl ThinkingEffort {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" => Some(Self::Off),
            "low" => Some(Self::Low),
            "medium" | "med" => Some(Self::Medium),
            "high" => Some(Self::High),
            "xhigh" | "x-high" => Some(Self::XHigh),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct EndpointSpec {
    pub backend: BackendKind,
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub thinking_effort: ThinkingEffort,
    pub use_structural_tags: bool,
    pub native_tools: bool,
    pub max_rate_limit_retries: usize,
    pub max_retry_delay_secs: u64,
    pub temperature: f32,
}

impl Default for EndpointSpec {
    fn default() -> Self {
        Self {
            backend: BackendKind::Vllm,
            base_url: "http://127.0.0.1:8000".to_owned(),
            model: "Qwen/Qwen3.5-35B-A3B".to_owned(),
            api_key: None,
            thinking_effort: ThinkingEffort::High,
            use_structural_tags: true,
            native_tools: false,
            max_rate_limit_retries: 2,
            max_retry_delay_secs: 15,
            temperature: 0.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SleepModeConfig {
    #[default]
    None,
    VllmSleep {
        #[serde(default = "default_sleep_level")]
        level: u8,
    },
    DubuResidency,
}

fn default_sleep_level() -> u8 {
    1
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompactionMode {
    #[default]
    Hybrid,
    Deterministic,
    Semantic,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DubuKvCompactionConfig {
    pub mode: String,
    pub sink_tokens: usize,
    pub recent_tokens: usize,
    pub target_tokens: usize,
}

impl Default for DubuKvCompactionConfig {
    fn default() -> Self {
        Self {
            mode: "off".to_owned(),
            sink_tokens: 64,
            recent_tokens: 256,
            target_tokens: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ContextBudget {
    pub target_context_tokens: usize,
    pub min_output_headroom: usize,
    pub epoch_compaction_threshold: usize,
    pub observation_window_m: usize,
    pub min_observation_window_m: usize,
    pub max_tool_output_chars: usize,
    pub strip_old_thinking_on_compact: bool,
    pub compaction_mode: CompactionMode,
    pub compaction_target_tokens: usize,
    pub semantic_compaction_threshold: usize,
    pub max_summary_tokens: usize,
    pub use_server_compaction: bool,
    pub max_overflow_retries: usize,
    pub dubu_kv_compaction: DubuKvCompactionConfig,
    pub max_turns: usize,
    pub turn_timeout_secs: u64,
    pub session_timeout_secs: u64,
}

impl Default for ContextBudget {
    fn default() -> Self {
        Self {
            target_context_tokens: 32_768,
            min_output_headroom: 4_096,
            epoch_compaction_threshold: 24_576,
            observation_window_m: 10,
            min_observation_window_m: 2,
            max_tool_output_chars: 8_000,
            strip_old_thinking_on_compact: true,
            compaction_mode: CompactionMode::Hybrid,
            compaction_target_tokens: 0,
            semantic_compaction_threshold: 0,
            max_summary_tokens: 1_024,
            use_server_compaction: true,
            max_overflow_retries: 2,
            dubu_kv_compaction: DubuKvCompactionConfig::default(),
            max_turns: 48,
            turn_timeout_secs: 120,
            session_timeout_secs: 1800,
        }
    }
}

impl ContextBudget {
    #[must_use]
    pub fn effective_compaction_target(&self) -> usize {
        if self.compaction_target_tokens > 0 {
            self.compaction_target_tokens
        } else {
            ((self.epoch_compaction_threshold * 3) / 5).max(1)
        }
    }

    #[must_use]
    pub fn effective_semantic_threshold(&self) -> usize {
        if self.semantic_compaction_threshold > 0 {
            self.semantic_compaction_threshold
        } else {
            self.target_context_tokens
                .saturating_sub(self.min_output_headroom)
                .max(self.epoch_compaction_threshold)
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct EscalationPolicy {
    pub max_consecutive_edit_rejections: usize,
    pub max_consecutive_test_failures: usize,
    pub max_empty_turns: usize,
    pub max_recoveries: usize,
}

impl Default for EscalationPolicy {
    fn default() -> Self {
        Self {
            max_consecutive_edit_rejections: 3,
            max_consecutive_test_failures: 3,
            max_empty_turns: 2,
            max_recoveries: 3,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionMode {
    Safe,
    Workspace,
    HeadlessDenyTier3,
}

impl PermissionMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "safe" => Some(Self::Safe),
            "workspace" => Some(Self::Workspace),
            "headless_deny_tier3" | "headless" => Some(Self::HeadlessDenyTier3),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct EgressPolicy {
    pub allowlist_hosts: Vec<String>,
    pub allow_localhost: bool,
}

impl Default for EgressPolicy {
    fn default() -> Self {
        Self {
            allowlist_hosts: Vec::new(),
            allow_localhost: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SwarmConfig {
    pub max_concurrency: usize,
    pub cleanup_worktrees: bool,
    pub worker_tools: Option<Vec<String>>,
    pub endpoint: Option<EndpointSpec>,
}

impl Default for SwarmConfig {
    fn default() -> Self {
        Self {
            max_concurrency: 4,
            cleanup_worktrees: true,
            worker_tools: None,
            endpoint: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct OrchestratorPolicy {
    pub plan_review_cadence: usize,
    pub allow_direct_plan_answer: bool,
    pub skip_initial_plan: bool,
    pub max_plan_reviews: usize,
    pub default_wait_ms_before_async: Option<u64>,
}

impl Default for OrchestratorPolicy {
    fn default() -> Self {
        Self {
            plan_review_cadence: 30,
            allow_direct_plan_answer: true,
            skip_initial_plan: false,
            max_plan_reviews: 10,
            default_wait_ms_before_async: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub topology: ServingTopology,
    pub planner: EndpointSpec,
    pub executor: EndpointSpec,
    pub sleep_mode: SleepModeConfig,
    pub context_budget: ContextBudget,
    pub escalation: EscalationPolicy,
    pub orchestrator: OrchestratorPolicy,
    pub permission_mode: PermissionMode,
    pub egress: EgressPolicy,
    pub swarm: SwarmConfig,
    pub research: crate::research::ResearchConfig,
    pub skip_preflight: bool,
    pub lsp_command: Option<Vec<String>>,
}

impl Default for Config {
    fn default() -> Self {
        let planner = EndpointSpec {
            thinking_effort: ThinkingEffort::High,
            ..EndpointSpec::default()
        };
        let executor = EndpointSpec {
            thinking_effort: ThinkingEffort::Low,
            ..EndpointSpec::default()
        };
        Self {
            topology: ServingTopology::SingleModelAdaptive,
            planner,
            executor,
            sleep_mode: SleepModeConfig::None,
            context_budget: ContextBudget::default(),
            escalation: EscalationPolicy::default(),
            orchestrator: OrchestratorPolicy::default(),
            permission_mode: PermissionMode::Workspace,
            egress: EgressPolicy::default(),
            swarm: SwarmConfig::default(),
            research: Default::default(),
            skip_preflight: false,
            lsp_command: None,
        }
    }
}

impl Config {
    /// Load configuration merging defaults -> optional TOML file -> `DUBU_KIMCHI_*` env overrides.
    pub fn load(path_opt: Option<&Path>) -> Result<Self> {
        let mut cfg = if let Some(path) = path_opt {
            let text = std::fs::read_to_string(path)
                .with_context(|| format!("failed to read config file {}", path.display()))?;
            toml::from_str::<Self>(&text)
                .with_context(|| format!("failed to parse TOML config {}", path.display()))?
        } else {
            Self::default()
        };
        cfg.apply_env_overrides();
        Ok(cfg)
    }

    pub fn apply_env_overrides(&mut self) {
        if let Ok(val) = std::env::var("DUBU_KIMCHI_TOPOLOGY") {
            match val.trim().to_ascii_lowercase().as_str() {
                "single" | "single_model_adaptive" => {
                    self.topology = ServingTopology::SingleModelAdaptive;
                }
                "dual" | "sleep_swapped_dual" => {
                    self.topology = ServingTopology::SleepSwappedDual;
                }
                _ => {}
            }
        }
        if let Ok(val) = std::env::var("DUBU_KIMCHI_PLANNER_URL") {
            self.planner.base_url = val;
        }
        if let Ok(val) = std::env::var("DUBU_KIMCHI_PLANNER_MODEL") {
            self.planner.model = val;
        }
        if let Ok(val) = std::env::var("DUBU_KIMCHI_PLANNER_BACKEND")
            && let Some(kind) = BackendKind::from_env_str(&val)
        {
            self.planner.backend = kind;
        }
        if let Ok(val) = std::env::var("DUBU_KIMCHI_EXECUTOR_URL") {
            self.executor.base_url = val;
        }
        if let Ok(val) = std::env::var("DUBU_KIMCHI_EXECUTOR_MODEL") {
            self.executor.model = val;
        }
        if let Ok(val) = std::env::var("DUBU_KIMCHI_EXECUTOR_BACKEND")
            && let Some(kind) = BackendKind::from_env_str(&val)
        {
            self.executor.backend = kind;
        }
        if let Ok(val) = std::env::var("DUBU_KIMCHI_API_KEY") {
            self.planner.api_key = Some(val.clone());
            self.executor.api_key = Some(val.clone());
            if let Some(ref mut swarm_ep) = self.swarm.endpoint {
                swarm_ep.api_key = Some(val);
            }
        }
        if let Ok(val) = std::env::var("DUBU_KIMCHI_SWARM_URL") {
            let ep = self
                .swarm
                .endpoint
                .get_or_insert_with(|| self.executor.clone());
            ep.base_url = val;
        }
        if let Ok(val) = std::env::var("DUBU_KIMCHI_SWARM_MODEL") {
            let ep = self
                .swarm
                .endpoint
                .get_or_insert_with(|| self.executor.clone());
            ep.model = val;
        }
        if let Ok(val) = std::env::var("DUBU_KIMCHI_SWARM_BACKEND")
            && let Some(kind) = BackendKind::from_env_str(&val)
        {
            let ep = self
                .swarm
                .endpoint
                .get_or_insert_with(|| self.executor.clone());
            ep.backend = kind;
        }
        if let Ok(val) = std::env::var("DUBU_KIMCHI_PERMISSION_MODE")
            && let Some(mode) = PermissionMode::parse(&val)
        {
            self.permission_mode = mode;
        }
        if let Ok(val) = std::env::var("DUBU_KIMCHI_TARGET_CONTEXT")
            && let Ok(parsed) = val.parse::<usize>()
        {
            self.context_budget.target_context_tokens = parsed;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_toml_with_sleep_mode_and_endpoints() {
        let raw = r#"
topology = "sleep_swapped_dual"
permission_mode = "safe"

[planner]
backend = "vllm"
base_url = "http://127.0.0.1:8001"
model = "planner-35b"
thinking_effort = "xhigh"

[executor]
backend = "dubu"
base_url = "http://127.0.0.1:8002"
model = "exec-12b"
thinking_effort = "off"

[sleep_mode]
kind = "vllm_sleep"
level = 2

[context_budget]
target_context_tokens = 65536
observation_window_m = 12
"#;
        let cfg: Config = toml::from_str(raw).expect("valid TOML");
        assert_eq!(cfg.topology, ServingTopology::SleepSwappedDual);
        assert_eq!(cfg.permission_mode, PermissionMode::Safe);
        assert_eq!(cfg.planner.backend, BackendKind::Vllm);
        assert_eq!(cfg.planner.thinking_effort, ThinkingEffort::XHigh);
        assert_eq!(cfg.executor.backend, BackendKind::Dubu);
        assert_eq!(cfg.executor.thinking_effort, ThinkingEffort::Off);
        assert_eq!(cfg.sleep_mode, SleepModeConfig::VllmSleep { level: 2 });
        assert_eq!(cfg.context_budget.target_context_tokens, 65536);
        assert_eq!(cfg.context_budget.observation_window_m, 12);
    }
}
