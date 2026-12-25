use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::runtime::hooks::HookSpec;
use crate::sandbox::policy::PermissionRulesConfig;
use crate::types::ImageDetail;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendKind {
    Vllm,
    #[serde(rename = "llamacpp")]
    LlamaCpp,
    Ollama,
    Dubu,
    #[serde(rename = "openai_compat")]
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
            "llamacpp" => Some(Self::LlamaCpp),
            "ollama" => Some(Self::Ollama),
            "dubu" => Some(Self::Dubu),
            "openai_compat" => Some(Self::OpenAiCompat),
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
    #[serde(rename = "xhigh")]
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

    #[must_use]
    pub fn rank(self) -> u8 {
        match self {
            Self::Off => 0,
            Self::Low => 1,
            Self::Medium => 2,
            Self::High => 3,
            Self::XHigh => 4,
        }
    }

    #[must_use]
    pub fn openai_wire_str(self) -> &'static str {
        match self {
            Self::Off => "none",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "max",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" => Some(Self::Off),
            "low" => Some(Self::Low),
            "medium" | "med" => Some(Self::Medium),
            "high" => Some(Self::High),
            "xhigh" | "x-high" | "x_high" | "max" => Some(Self::XHigh),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelLimits {
    pub max_context_tokens: Option<usize>,
    pub target_context_tokens: Option<usize>,
    pub epoch_compaction_threshold: Option<usize>,
    pub max_output_tokens: Option<usize>,
    pub max_requests_per_session: Option<usize>,
    pub max_input_tokens_per_session: Option<usize>,
    pub max_output_tokens_per_session: Option<usize>,
    pub max_rpm: Option<u32>,
    pub max_concurrency: Option<usize>,
    pub min_delay_ms: Option<u64>,
    pub input_usd_per_1m: f64,
    pub cached_input_usd_per_1m: Option<f64>,
    pub output_usd_per_1m: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct EndpointVisionConfig {
    pub enabled: bool,
    pub detail: ImageDetail,
    pub max_images_per_request: usize,
    pub max_image_bytes: usize,
    pub estimated_tokens_per_image: usize,
}

impl Default for EndpointVisionConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            detail: ImageDetail::Auto,
            max_images_per_request: 4,
            max_image_bytes: 4 * 1024 * 1024,
            estimated_tokens_per_image: 0,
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
    pub api_key_env: Option<String>,
    pub extra_headers: BTreeMap<String, String>,
    pub thinking_effort: ThinkingEffort,
    pub min_thinking_effort: Option<ThinkingEffort>,
    pub max_thinking_effort: Option<ThinkingEffort>,
    pub supported_thinking_efforts: Vec<ThinkingEffort>,
    pub send_reasoning_effort: bool,
    pub include_stream_usage: bool,
    pub use_structural_tags: bool,
    pub native_tools: bool,
    pub max_rate_limit_retries: usize,
    pub max_retry_delay_secs: u64,
    pub temperature: f32,
    pub send_temperature: bool,
    pub session_id_header: Option<String>,
    #[serde(default)]
    pub cache_prompt: Option<bool>,
    #[serde(default)]
    pub keep_alive: Option<String>,
    #[serde(default)]
    pub prompt_cache_key: bool,
    pub limits: ModelLimits,
    pub vision: EndpointVisionConfig,
}

impl Default for EndpointSpec {
    fn default() -> Self {
        Self {
            backend: BackendKind::Dubu,
            base_url: "http://127.0.0.1:13828".to_owned(),
            model: "default".to_owned(),
            api_key: None,
            api_key_env: None,
            extra_headers: BTreeMap::new(),
            thinking_effort: ThinkingEffort::High,
            min_thinking_effort: None,
            max_thinking_effort: None,
            supported_thinking_efforts: Vec::new(),
            send_reasoning_effort: false,
            include_stream_usage: false,
            use_structural_tags: true,
            native_tools: false,
            max_rate_limit_retries: 2,
            max_retry_delay_secs: 15,
            temperature: 0.0,
            send_temperature: true,
            session_id_header: None,
            cache_prompt: None,
            keep_alive: None,
            prompt_cache_key: false,
            limits: ModelLimits::default(),
            vision: EndpointVisionConfig::default(),
        }
    }
}

impl EndpointSpec {
    /// Resolve the active API key from inline `api_key` or `api_key_env` without storing secrets.
    #[must_use]
    pub fn resolved_api_key(&self) -> Option<String> {
        if let Some(ref key) = self.api_key
            && !key.trim().is_empty()
        {
            return Some(key.clone());
        }
        self.api_key_env
            .as_deref()
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .and_then(|name| std::env::var(name).ok())
            .filter(|val| !val.trim().is_empty())
    }

    /// Clamp `requested` thinking effort to `[min_thinking_effort, max_thinking_effort]`
    /// and snap to `supported_thinking_efforts` when configured.
    #[must_use]
    pub fn effective_thinking_effort(&self, requested: ThinkingEffort) -> ThinkingEffort {
        let mut clamped = requested;
        if let Some(min_eff) = self.min_thinking_effort
            && clamped.rank() < min_eff.rank()
        {
            clamped = min_eff;
        }
        if let Some(max_eff) = self.max_thinking_effort
            && clamped.rank() > max_eff.rank()
        {
            clamped = max_eff;
        }
        if self.supported_thinking_efforts.is_empty() {
            return clamped;
        }

        // Filter supported list by [min, max] if any overlap, else use full supported list.
        let bounded: Vec<ThinkingEffort> = self
            .supported_thinking_efforts
            .iter()
            .copied()
            .filter(|e| {
                self.min_thinking_effort
                    .is_none_or(|min_e| e.rank() >= min_e.rank())
                    && self
                        .max_thinking_effort
                        .is_none_or(|max_e| e.rank() <= max_e.rank())
            })
            .collect();
        let candidates = if bounded.is_empty() {
            &self.supported_thinking_efforts
        } else {
            &bounded
        };

        if let Some(at_or_below) = candidates
            .iter()
            .copied()
            .filter(|e| e.rank() <= clamped.rank())
            .max_by_key(|e| e.rank())
        {
            return at_or_below;
        }
        candidates
            .iter()
            .copied()
            .min_by_key(|e| e.rank())
            .unwrap_or(clamped)
    }

    /// Compute the effective `ContextBudget` for this endpoint, applying per-model context and
    /// compaction threshold overrides while preserving `threshold < target_context_tokens`.
    #[must_use]
    pub fn effective_budget(&self, base: &ContextBudget) -> ContextBudget {
        let mut out = base.clone();
        let mut target_changed = false;

        if let Some(target) = self.limits.target_context_tokens
            && target > 0
        {
            out.target_context_tokens = target;
            target_changed = true;
        }
        if let Some(max_ctx) = self.limits.max_context_tokens
            && max_ctx > 0
            && out.target_context_tokens > max_ctx
        {
            out.target_context_tokens = max_ctx;
            target_changed = true;
        }

        if let Some(threshold) = self.limits.epoch_compaction_threshold
            && threshold > 0
        {
            out.epoch_compaction_threshold = threshold;
        } else if target_changed && base.target_context_tokens > 0 {
            let scaled = out
                .target_context_tokens
                .saturating_mul(base.epoch_compaction_threshold)
                / base.target_context_tokens;
            out.epoch_compaction_threshold = scaled.max(1024);
        }

        let max_safe_threshold = out
            .target_context_tokens
            .saturating_sub(out.min_output_headroom)
            .max((out.target_context_tokens * 3) / 4);
        if out.epoch_compaction_threshold >= out.target_context_tokens {
            out.epoch_compaction_threshold = max_safe_threshold.max(1);
        }
        out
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
    pub compaction_use_executor: bool,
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
            compaction_use_executor: false,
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
    #[serde(default)]
    pub blocked_localhost_ports: Vec<u16>,
}

impl Default for EgressPolicy {
    fn default() -> Self {
        Self {
            allowlist_hosts: Vec::new(),
            allow_localhost: true,
            blocked_localhost_ports: Vec::new(),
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LimitAction {
    #[default]
    Fail,
    Warn,
    DowngradeToExecutor,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ApiLimitsConfig {
    pub pool_name: String,
    pub usage_url: Option<String>,
    pub ledger_path: Option<PathBuf>,
    pub rolling_5h_usd_limit: Option<f64>,
    pub rolling_5h_requests_limit: Option<usize>,
    pub weekly_usd_limit: Option<f64>,
    pub monthly_usd_limit: Option<f64>,
    pub session_usd_limit: Option<f64>,
    pub shared_max_concurrency: Option<usize>,
    pub shared_max_rpm: Option<u32>,
    pub warn_at_fraction: f64,
    pub on_limit_reached: LimitAction,
}

impl Default for ApiLimitsConfig {
    fn default() -> Self {
        Self {
            pool_name: String::new(),
            usage_url: None,
            ledger_path: None,
            rolling_5h_usd_limit: None,
            rolling_5h_requests_limit: None,
            weekly_usd_limit: None,
            monthly_usd_limit: None,
            session_usd_limit: None,
            shared_max_concurrency: None,
            shared_max_rpm: None,
            warn_at_fraction: 0.80,
            on_limit_reached: LimitAction::Fail,
        }
    }
}

impl ApiLimitsConfig {
    #[must_use]
    pub fn has_any_limit(&self) -> bool {
        self.rolling_5h_usd_limit.is_some()
            || self.rolling_5h_requests_limit.is_some()
            || self.weekly_usd_limit.is_some()
            || self.monthly_usd_limit.is_some()
            || self.session_usd_limit.is_some()
            || self.shared_max_concurrency.is_some()
            || self.shared_max_rpm.is_some()
            || !self.pool_name.trim().is_empty()
            || self.ledger_path.is_some()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisionRouting {
    #[default]
    ActiveEndpoint,
    Planner,
    Executor,
    Dedicated,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct VisionPolicyConfig {
    pub routing: VisionRouting,
    pub endpoint: Option<EndpointSpec>,
    pub max_images_in_context: usize,
    pub max_image_bytes: usize,
    pub default_detail: ImageDetail,
}

impl Default for VisionPolicyConfig {
    fn default() -> Self {
        Self {
            routing: VisionRouting::ActiveEndpoint,
            endpoint: None,
            max_images_in_context: 4,
            max_image_bytes: 4 * 1024 * 1024,
            default_detail: ImageDetail::Auto,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanReviewPolicy {
    #[default]
    AlwaysProceed,
    RequestReview,
}

impl PlanReviewPolicy {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "always_proceed" | "proceed" => Some(Self::AlwaysProceed),
            "request_review" | "review" => Some(Self::RequestReview),
            _ => None,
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
    pub research_subagents_use_executor: bool,
    #[serde(default)]
    pub plan_review_policy: PlanReviewPolicy,
}

impl Default for OrchestratorPolicy {
    fn default() -> Self {
        Self {
            plan_review_cadence: 30,
            allow_direct_plan_answer: true,
            skip_initial_plan: false,
            max_plan_reviews: 10,
            default_wait_ms_before_async: None,
            research_subagents_use_executor: false,
            plan_review_policy: PlanReviewPolicy::AlwaysProceed,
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
    #[serde(default)]
    pub permissions: PermissionRulesConfig,
    #[serde(default)]
    pub hooks: Vec<HookSpec>,
    #[serde(default)]
    pub sandbox_require_isolation: bool,
    pub egress: EgressPolicy,
    pub swarm: SwarmConfig,
    pub research: crate::research::ResearchConfig,
    pub api_limits: ApiLimitsConfig,
    pub vision: VisionPolicyConfig,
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
            permissions: PermissionRulesConfig::default(),
            hooks: Vec::new(),
            sandbox_require_isolation: false,
            egress: EgressPolicy::default(),
            swarm: SwarmConfig::default(),
            research: Default::default(),
            api_limits: ApiLimitsConfig::default(),
            vision: VisionPolicyConfig::default(),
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

    /// Load configuration with hierarchical discovery: explicit path ->
    /// `<worktree>/.dubu-kimchi/config.toml` -> `<worktree>/dubu-kimchi.toml` ->
    /// `$XDG_CONFIG_HOME/dubu-kimchi/config.toml` (or `~/.config/dubu-kimchi/config.toml`) ->
    /// defaults, then apply `DUBU_KIMCHI_*` env overrides.
    pub fn load_with_discovery(explicit: Option<&Path>, worktree: &Path) -> Result<Self> {
        if explicit.is_some() {
            return Self::load(explicit);
        }
        let mut candidates = vec![
            worktree.join(".dubu-kimchi").join("config.toml"),
            worktree.join("dubu-kimchi.toml"),
        ];
        if let Some(global_dir) = crate::tools::skills::default_global_dir() {
            candidates.push(global_dir.join("config.toml"));
        }
        let discovered = candidates.into_iter().find(|p| p.is_file());
        Self::load(discovered.as_deref())
    }

    /// Apply a dotted `key=value` CLI override (e.g. `-s planner.model=qwen3-0.6b`).
    pub fn apply_set(&mut self, expr: &str) -> Result<()> {
        let (raw_key, raw_val) = expr
            .split_once('=')
            .with_context(|| format!("invalid --set expression '{expr}' (expected key=value)"))?;
        let key = raw_key.trim();
        let val = raw_val.trim();
        match key {
            "topology" => match val.to_ascii_lowercase().as_str() {
                "single_model_adaptive" | "single" => {
                    self.topology = ServingTopology::SingleModelAdaptive;
                }
                "sleep_swapped_dual" | "dual" => {
                    self.topology = ServingTopology::SleepSwappedDual;
                }
                other => anyhow::bail!("invalid topology '{other}'"),
            },
            "permission_mode" | "mode" => {
                self.permission_mode = PermissionMode::parse(val)
                    .with_context(|| format!("invalid permission_mode '{val}'"))?;
            }
            "planner.backend" => {
                self.planner.backend = BackendKind::from_env_str(val)
                    .with_context(|| format!("invalid backend '{val}'"))?;
            }
            "planner.base_url" | "planner.url" => self.planner.base_url = val.to_owned(),
            "planner.model" => self.planner.model = val.to_owned(),
            "planner.thinking_effort" | "planner.thinking" => {
                self.planner.thinking_effort = ThinkingEffort::parse(val)
                    .with_context(|| format!("invalid thinking effort '{val}'"))?;
            }
            "planner.api_key" => {
                self.planner.api_key = (!val.is_empty()).then(|| val.to_owned());
            }
            "planner.native_tools" => {
                self.planner.native_tools = val
                    .parse::<bool>()
                    .with_context(|| format!("invalid bool '{val}' for {key}"))?;
            }
            "planner.cache_prompt" => {
                self.planner.cache_prompt = parse_opt_bool(val, key)?;
            }
            "planner.keep_alive" => {
                self.planner.keep_alive = (!val.is_empty()).then(|| val.to_owned());
            }
            "executor.backend" => {
                self.executor.backend = BackendKind::from_env_str(val)
                    .with_context(|| format!("invalid backend '{val}'"))?;
            }
            "executor.base_url" | "executor.url" => self.executor.base_url = val.to_owned(),
            "executor.model" => self.executor.model = val.to_owned(),
            "executor.thinking_effort" | "executor.thinking" => {
                self.executor.thinking_effort = ThinkingEffort::parse(val)
                    .with_context(|| format!("invalid thinking effort '{val}'"))?;
            }
            "executor.api_key" => {
                self.executor.api_key = (!val.is_empty()).then(|| val.to_owned());
            }
            "executor.native_tools" => {
                self.executor.native_tools = val
                    .parse::<bool>()
                    .with_context(|| format!("invalid bool '{val}' for {key}"))?;
            }
            "executor.cache_prompt" => {
                self.executor.cache_prompt = parse_opt_bool(val, key)?;
            }
            "executor.keep_alive" => {
                self.executor.keep_alive = (!val.is_empty()).then(|| val.to_owned());
            }
            "context_budget.target_context_tokens" | "context_tokens" => {
                self.context_budget.target_context_tokens = val
                    .parse::<usize>()
                    .with_context(|| format!("invalid integer '{val}' for {key}"))?;
            }
            "orchestrator.skip_initial_plan" => {
                self.orchestrator.skip_initial_plan = val
                    .parse::<bool>()
                    .with_context(|| format!("invalid bool '{val}' for {key}"))?;
            }
            "orchestrator.plan_review_policy" => {
                self.orchestrator.plan_review_policy = PlanReviewPolicy::parse(val)
                    .with_context(|| format!("invalid plan_review_policy '{val}'"))?;
            }
            "sandbox_require_isolation" => {
                self.sandbox_require_isolation = val
                    .parse::<bool>()
                    .with_context(|| format!("invalid bool '{val}' for {key}"))?;
            }
            "research.searxng_url" => self.research.searxng_url = val.to_owned(),
            "skip_preflight" => {
                self.skip_preflight = val
                    .parse::<bool>()
                    .with_context(|| format!("invalid bool '{val}' for {key}"))?;
            }
            other => anyhow::bail!("unknown config key '{other}'"),
        }
        Ok(())
    }

    pub fn apply_env_overrides(&mut self) {
        if let Ok(val) = std::env::var("DUBU_KIMCHI_TOPOLOGY") {
            match val.trim().to_ascii_lowercase().as_str() {
                "single_model_adaptive" => {
                    self.topology = ServingTopology::SingleModelAdaptive;
                }
                "sleep_swapped_dual" => {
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
            fill_api_key_if_unset(&mut self.planner, &val);
            fill_api_key_if_unset(&mut self.executor, &val);
            if let Some(ref mut swarm_ep) = self.swarm.endpoint {
                fill_api_key_if_unset(swarm_ep, &val);
            }
            if let Some(ref mut vision_ep) = self.vision.endpoint {
                fill_api_key_if_unset(vision_ep, &val);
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

fn fill_api_key_if_unset(endpoint: &mut EndpointSpec, val: &str) {
    let key_unset = endpoint
        .api_key
        .as_deref()
        .is_none_or(|s| s.trim().is_empty());
    let env_unset = endpoint
        .api_key_env
        .as_deref()
        .is_none_or(|s| s.trim().is_empty());
    if key_unset && env_unset {
        endpoint.api_key = Some(val.to_owned());
    }
}

fn parse_opt_bool(val: &str, key: &str) -> Result<Option<bool>> {
    if val.is_empty() || val.eq_ignore_ascii_case("none") {
        return Ok(None);
    }
    let parsed = val
        .parse::<bool>()
        .with_context(|| format!("invalid bool '{val}' for {key}"))?;
    Ok(Some(parsed))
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

    #[test]
    fn parses_opencode_go_profile_and_clamps_efforts() {
        let raw = include_str!("../../../dubu-kimchi.opencode-go.example.toml");
        let cfg: Config = toml::from_str(raw).expect("valid OpenCode Go TOML");
        assert_eq!(cfg.topology, ServingTopology::SleepSwappedDual);
        assert_eq!(
            cfg.planner.base_url,
            "https://opencode.ai/inference/go/openai/v1"
        );
        assert_eq!(cfg.planner.model, "kimi-k3.1-pro");
        assert!(!cfg.planner.send_temperature);
        assert_eq!(
            cfg.planner.session_id_header.as_deref(),
            Some("x-opencode-session")
        );
        assert_eq!(cfg.executor.model, "glm-5.3");
        assert!(cfg.executor.send_temperature);
        assert_eq!(
            cfg.executor.session_id_header.as_deref(),
            Some("x-opencode-session")
        );
        assert_eq!(
            cfg.swarm.endpoint.as_ref().map(|e| e.model.as_str()),
            Some("glm-5.3")
        );
        assert!(cfg.planner.vision.enabled);
        assert!(!cfg.executor.vision.enabled);
        assert!(!cfg.swarm.endpoint.as_ref().unwrap().vision.enabled);
        assert!(cfg.context_budget.compaction_use_executor);
        assert!(cfg.orchestrator.research_subagents_use_executor);
        assert_eq!(cfg.api_limits.pool_name, "opencode_go");
        assert_eq!(
            cfg.api_limits.usage_url.as_deref(),
            Some("https://opencode.ai/inference/go/v1/usage")
        );
        assert_eq!(cfg.api_limits.rolling_5h_usd_limit, Some(12.0));
        assert_eq!(cfg.api_limits.weekly_usd_limit, Some(30.0));
        assert_eq!(cfg.api_limits.monthly_usd_limit, Some(60.0));

        // GLM-5.3 supports [low, high, xhigh] with min=low, max=high on executor
        assert_eq!(
            cfg.executor.effective_thinking_effort(ThinkingEffort::Off),
            ThinkingEffort::Low
        );
        assert_eq!(
            cfg.executor
                .effective_thinking_effort(ThinkingEffort::Medium),
            ThinkingEffort::Low
        );
        assert_eq!(
            cfg.executor.effective_thinking_effort(ThinkingEffort::High),
            ThinkingEffort::High
        );
        assert_eq!(
            cfg.executor
                .effective_thinking_effort(ThinkingEffort::XHigh),
            ThinkingEffort::High
        );

        // Planner clamps XHigh -> "max" wire string and uses 131072 context budget
        assert_eq!(
            cfg.planner
                .effective_thinking_effort(ThinkingEffort::XHigh)
                .openai_wire_str(),
            "max"
        );
        let p_budget = cfg.planner.effective_budget(&cfg.context_budget);
        assert_eq!(p_budget.target_context_tokens, 131_072);
        assert_eq!(p_budget.epoch_compaction_threshold, 98_304);
    }

    #[test]
    fn all_example_tomls_deserialize_without_aliases() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        for name in [
            "dubu-kimchi.example.toml",
            "dubu-kimchi.opencode-go.example.toml",
            "dubu-kimchi.openrouter.example.toml",
        ] {
            let path = root.join(name);
            let raw = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("failed to read {name}: {e}"));
            let cfg: Config =
                toml::from_str(&raw).unwrap_or_else(|e| panic!("failed to parse {name}: {e}"));
            assert!(!cfg.planner.model.is_empty(), "{name}: empty planner model");
        }
    }

    #[test]
    fn fill_api_key_only_fills_when_api_key_and_env_are_unset() {
        let mut unset = EndpointSpec::default();
        fill_api_key_if_unset(&mut unset, "fallback");
        assert_eq!(unset.api_key.as_deref(), Some("fallback"));

        let mut has_key = EndpointSpec {
            api_key: Some("explicit".to_owned()),
            ..EndpointSpec::default()
        };
        fill_api_key_if_unset(&mut has_key, "fallback");
        assert_eq!(has_key.api_key.as_deref(), Some("explicit"));

        let mut has_env = EndpointSpec {
            api_key_env: Some("OPENROUTER_API_KEY".to_owned()),
            ..EndpointSpec::default()
        };
        fill_api_key_if_unset(&mut has_env, "fallback");
        assert!(has_env.api_key.is_none());
    }
}
