use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::config::{ApiLimitsConfig, EndpointSpec, LimitAction, ModelLimits};
use crate::llm::client::UsageStats;

const MS_PER_SEC: u128 = 1_000;
const SECS_PER_DAY: i64 = 86_400;
const FIVE_HOURS_MS: u128 = 5 * 3_600 * MS_PER_SEC;
const THIRTY_FIVE_DAYS_MS: u128 = 35 * (SECS_PER_DAY as u128) * MS_PER_SEC;

#[must_use]
pub fn current_epoch_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis())
}

#[must_use]
pub fn rolling_5h_start_ms(now_ms: u128) -> u128 {
    now_ms.saturating_sub(FIVE_HOURS_MS)
}

/// Start of the current ISO UTC week (Monday 00:00:00 UTC) in epoch milliseconds.
#[must_use]
pub fn utc_week_start_ms(now_ms: u128) -> u128 {
    let secs = (now_ms / MS_PER_SEC) as i64;
    let days = secs.div_euclid(SECS_PER_DAY);
    // 1970-01-01 was Thursday (index 3 in Mon=0..Sun=6).
    let weekday_mon0 = (days + 3).rem_euclid(7);
    let monday_days = days - weekday_mon0;
    (monday_days.max(0) as u128) * (SECS_PER_DAY as u128) * MS_PER_SEC
}

/// Start of the current UTC calendar month (1st day 00:00:00 UTC) in epoch milliseconds.
#[must_use]
pub fn utc_month_start_ms(now_ms: u128) -> u128 {
    let secs = (now_ms / MS_PER_SEC) as i64;
    let days = secs.div_euclid(SECS_PER_DAY);
    let (year, month, _day) = civil_from_days(days);
    let first_days = days_from_civil(year, month, 1);
    (first_days.max(0) as u128) * (SECS_PER_DAY as u128) * MS_PER_SEC
}

/// Howard Hinnant's civil-from-days algorithm (Gregorian proleptic calendar).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    (year, m as u32, d as u32)
}

/// Howard Hinnant's days-from-civil algorithm.
fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = y - if m <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m_adj = if m > 2 { m - 3 } else { m + 9 } as u64;
    let doy = (153 * m_adj + 2) / 5 + (d as u64) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + (doe as i64) - 719_468
}

#[must_use]
pub fn estimate_usage_usd(limits: &ModelLimits, usage: &UsageStats) -> f64 {
    let uncached_prompt = usage.prompt_tokens.saturating_sub(usage.cached_tokens);
    let cached_rate = limits
        .cached_input_usd_per_1m
        .unwrap_or(limits.input_usd_per_1m);
    let cost = (uncached_prompt as f64) * limits.input_usd_per_1m
        + (usage.cached_tokens as f64) * cached_rate
        + (usage.completion_tokens as f64) * limits.output_usd_per_1m;
    cost / 1_000_000.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UsageLedgerEntry {
    pub timestamp_ms: u128,
    pub pool: String,
    pub role: String,
    pub model: String,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    #[serde(default)]
    pub images: usize,
    pub estimated_usd: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RoleUsageTotals {
    pub requests: usize,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub images: usize,
    pub estimated_usd: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UsageBudgetSnapshot {
    pub pool_name: String,
    pub ledger_path: Option<PathBuf>,
    pub session_requests: usize,
    pub session_usd: f64,
    pub rolling_5h_requests: usize,
    pub rolling_5h_usd: f64,
    pub weekly_usd: f64,
    pub monthly_usd: f64,
    pub rolling_5h_usd_limit: Option<f64>,
    pub rolling_5h_requests_limit: Option<usize>,
    pub weekly_usd_limit: Option<f64>,
    pub monthly_usd_limit: Option<f64>,
    pub session_usd_limit: Option<f64>,
    pub by_role: BTreeMap<String, RoleUsageTotals>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BudgetCheckOutcome {
    Proceed { warnings: Vec<String> },
    DowngradeToExecutor { reason: String },
}

pub struct RateLimitPermit {
    _shared: Option<OwnedSemaphorePermit>,
    _role: Option<OwnedSemaphorePermit>,
}

#[derive(Default)]
struct TrackerState {
    history: Vec<UsageLedgerEntry>,
    session_by_role: BTreeMap<String, RoleUsageTotals>,
    session_requests: usize,
    session_usd: f64,
    warned_keys: HashSet<String>,
}

#[derive(Default)]
struct RatePacerState {
    shared_timestamps: VecDeque<Instant>,
    role_timestamps: HashMap<String, VecDeque<Instant>>,
    role_last_call: HashMap<String, Instant>,
    shared_sem: Option<Arc<Semaphore>>,
    role_sems: HashMap<String, (usize, Arc<Semaphore>)>,
}

/// Shared, thread-safe API budget & rate-limit tracker for OpenCode Go and hosted endpoints.
/// Tracks per-session role budgets and rolling 5h / weekly (Mon 00:00 UTC) / monthly pools.
pub struct ApiLimitTracker {
    config: ApiLimitsConfig,
    ledger_path: Option<PathBuf>,
    state: Mutex<TrackerState>,
    pacer: tokio::sync::Mutex<RatePacerState>,
}

impl ApiLimitTracker {
    #[must_use]
    pub fn new(config: ApiLimitsConfig, workdir: &Path) -> Arc<Self> {
        Self::new_at(config, workdir, current_epoch_ms())
    }

    pub(crate) fn new_at(config: ApiLimitsConfig, workdir: &Path, now_ms: u128) -> Arc<Self> {
        let ledger_path = resolve_ledger_path(&config, workdir);
        let history = ledger_path
            .as_deref()
            .map(|p| load_recent_ledger(p, &config.pool_name, now_ms))
            .unwrap_or_default();

        let shared_sem = config
            .shared_max_concurrency
            .filter(|&c| c > 0)
            .map(|c| Arc::new(Semaphore::new(c)));

        Arc::new(Self {
            config,
            ledger_path,
            state: Mutex::new(TrackerState {
                history,
                ..TrackerState::default()
            }),
            pacer: tokio::sync::Mutex::new(RatePacerState {
                shared_sem,
                ..RatePacerState::default()
            }),
        })
    }

    #[must_use]
    pub fn ledger_path(&self) -> Option<&Path> {
        self.ledger_path.as_deref()
    }

    #[must_use]
    pub fn snapshot(&self) -> UsageBudgetSnapshot {
        self.snapshot_at(current_epoch_ms())
    }

    #[must_use]
    pub fn snapshot_at(&self, now_ms: u128) -> UsageBudgetSnapshot {
        let guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.compute_snapshot_locked(&guard, now_ms)
    }

    fn compute_snapshot_locked(&self, state: &TrackerState, now_ms: u128) -> UsageBudgetSnapshot {
        let w5h = rolling_5h_start_ms(now_ms);
        let wweek = utc_week_start_ms(now_ms);
        let wmonth = utc_month_start_ms(now_ms);

        let mut rolling_5h_requests = 0usize;
        let mut rolling_5h_usd = 0.0f64;
        let mut weekly_usd = 0.0f64;
        let mut monthly_usd = 0.0f64;

        for entry in &state.history {
            if entry.timestamp_ms >= w5h {
                rolling_5h_requests += 1;
                rolling_5h_usd += entry.estimated_usd;
            }
            if entry.timestamp_ms >= wweek {
                weekly_usd += entry.estimated_usd;
            }
            if entry.timestamp_ms >= wmonth {
                monthly_usd += entry.estimated_usd;
            }
        }

        UsageBudgetSnapshot {
            pool_name: self.config.pool_name.clone(),
            ledger_path: self.ledger_path.clone(),
            session_requests: state.session_requests,
            session_usd: state.session_usd,
            rolling_5h_requests,
            rolling_5h_usd,
            weekly_usd,
            monthly_usd,
            rolling_5h_usd_limit: self.config.rolling_5h_usd_limit,
            rolling_5h_requests_limit: self.config.rolling_5h_requests_limit,
            weekly_usd_limit: self.config.weekly_usd_limit,
            monthly_usd_limit: self.config.monthly_usd_limit,
            session_usd_limit: self.config.session_usd_limit,
            by_role: state.session_by_role.clone(),
        }
    }

    pub fn check_budget(&self, role: &str, endpoint: &EndpointSpec) -> Result<BudgetCheckOutcome> {
        self.check_budget_at(role, endpoint, current_epoch_ms())
    }

    pub fn check_budget_at(
        &self,
        role: &str,
        endpoint: &EndpointSpec,
        now_ms: u128,
    ) -> Result<BudgetCheckOutcome> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let snap = self.compute_snapshot_locked(&guard, now_ms);
        let role_totals = guard.session_by_role.get(role).cloned().unwrap_or_default();

        let warn_frac = self.config.warn_at_fraction.clamp(0.01, 1.0);
        let mut warnings = Vec::new();
        let mut exceeded_reason: Option<(String, bool)> = None; // (reason, role_only)

        // 1. Per-role session limits
        if let Some(max_req) = endpoint.limits.max_requests_per_session {
            if role_totals.requests >= max_req {
                exceeded_reason = Some((
                    format!(
                        "{role} ({}) reached max_requests_per_session ({}/{max_req})",
                        endpoint.model, role_totals.requests
                    ),
                    true,
                ));
            } else if (role_totals.requests as f64) >= (max_req as f64) * warn_frac
                && guard
                    .warned_keys
                    .insert(format!("role_req:{role}:{max_req}"))
            {
                warnings.push(format!(
                    "{role} requests at {}/{max_req}",
                    role_totals.requests
                ));
            }
        }
        if exceeded_reason.is_none()
            && let Some(max_in) = endpoint.limits.max_input_tokens_per_session
        {
            if role_totals.prompt_tokens >= max_in {
                exceeded_reason = Some((
                    format!(
                        "{role} ({}) reached max_input_tokens_per_session ({}/{max_in})",
                        endpoint.model, role_totals.prompt_tokens
                    ),
                    true,
                ));
            } else if (role_totals.prompt_tokens as f64) >= (max_in as f64) * warn_frac
                && guard.warned_keys.insert(format!("role_in:{role}:{max_in}"))
            {
                warnings.push(format!(
                    "{role} input tokens at {}/{max_in}",
                    role_totals.prompt_tokens
                ));
            }
        }
        if exceeded_reason.is_none()
            && let Some(max_out) = endpoint.limits.max_output_tokens_per_session
        {
            if role_totals.completion_tokens >= max_out {
                exceeded_reason = Some((
                    format!(
                        "{role} ({}) reached max_output_tokens_per_session ({}/{max_out})",
                        endpoint.model, role_totals.completion_tokens
                    ),
                    true,
                ));
            } else if (role_totals.completion_tokens as f64) >= (max_out as f64) * warn_frac
                && guard
                    .warned_keys
                    .insert(format!("role_out:{role}:{max_out}"))
            {
                warnings.push(format!(
                    "{role} output tokens at {}/{max_out}",
                    role_totals.completion_tokens
                ));
            }
        }

        // 2. Shared pool limits
        if exceeded_reason.is_none()
            && let Some(lim) = self.config.session_usd_limit
        {
            if snap.session_usd >= lim {
                exceeded_reason = Some((
                    format!(
                        "session_usd_limit reached (${:.4} / ${lim:.4})",
                        snap.session_usd
                    ),
                    false,
                ));
            } else if snap.session_usd >= lim * warn_frac
                && guard.warned_keys.insert("pool:session_usd".to_owned())
            {
                warnings.push(format!(
                    "session API usage at ${:.4} / ${lim:.4} ({:.0}%)",
                    snap.session_usd,
                    (snap.session_usd / lim) * 100.0
                ));
            }
        }
        if exceeded_reason.is_none()
            && let Some(lim) = self.config.rolling_5h_requests_limit
        {
            if snap.rolling_5h_requests >= lim {
                exceeded_reason = Some((
                    format!(
                        "rolling_5h_requests_limit reached ({}/{lim})",
                        snap.rolling_5h_requests
                    ),
                    false,
                ));
            } else if (snap.rolling_5h_requests as f64) >= (lim as f64) * warn_frac
                && guard.warned_keys.insert("pool:5h_req".to_owned())
            {
                warnings.push(format!(
                    "5h rolling requests at {}/{lim}",
                    snap.rolling_5h_requests
                ));
            }
        }
        if exceeded_reason.is_none()
            && let Some(lim) = self.config.rolling_5h_usd_limit
        {
            if snap.rolling_5h_usd >= lim {
                exceeded_reason = Some((
                    format!(
                        "rolling_5h_usd_limit reached (${:.4} / ${lim:.4})",
                        snap.rolling_5h_usd
                    ),
                    false,
                ));
            } else if snap.rolling_5h_usd >= lim * warn_frac
                && guard.warned_keys.insert("pool:5h_usd".to_owned())
            {
                warnings.push(format!(
                    "5h rolling usage at ${:.4} / ${lim:.4} ({:.0}%)",
                    snap.rolling_5h_usd,
                    (snap.rolling_5h_usd / lim) * 100.0
                ));
            }
        }
        if exceeded_reason.is_none()
            && let Some(lim) = self.config.weekly_usd_limit
        {
            if snap.weekly_usd >= lim {
                exceeded_reason = Some((
                    format!(
                        "weekly_usd_limit reached (${:.4} / ${lim:.4})",
                        snap.weekly_usd
                    ),
                    false,
                ));
            } else if snap.weekly_usd >= lim * warn_frac
                && guard.warned_keys.insert("pool:weekly_usd".to_owned())
            {
                warnings.push(format!(
                    "weekly API usage at ${:.4} / ${lim:.4} ({:.0}%)",
                    snap.weekly_usd,
                    (snap.weekly_usd / lim) * 100.0
                ));
            }
        }
        if exceeded_reason.is_none()
            && let Some(lim) = self.config.monthly_usd_limit
        {
            if snap.monthly_usd >= lim {
                exceeded_reason = Some((
                    format!(
                        "monthly_usd_limit reached (${:.4} / ${lim:.4})",
                        snap.monthly_usd
                    ),
                    false,
                ));
            } else if snap.monthly_usd >= lim * warn_frac
                && guard.warned_keys.insert("pool:monthly_usd".to_owned())
            {
                warnings.push(format!(
                    "monthly API usage at ${:.4} / ${lim:.4} ({:.0}%)",
                    snap.monthly_usd,
                    (snap.monthly_usd / lim) * 100.0
                ));
            }
        }

        if let Some((reason, role_only)) = exceeded_reason {
            match self.config.on_limit_reached {
                LimitAction::Fail => bail!("API budget limit exceeded: {reason}"),
                LimitAction::Warn => {
                    if guard.warned_keys.insert(format!("exceeded:{reason}")) {
                        warnings.push(format!("API budget limit exceeded (continuing): {reason}"));
                    }
                    return Ok(BudgetCheckOutcome::Proceed { warnings });
                }
                LimitAction::DowngradeToExecutor => {
                    if role == "planner" {
                        return Ok(BudgetCheckOutcome::DowngradeToExecutor { reason });
                    }
                    if !role_only {
                        bail!("API budget limit exceeded: {reason}");
                    }
                    if guard.warned_keys.insert(format!("exceeded:{reason}")) {
                        warnings.push(format!("API budget limit exceeded (continuing): {reason}"));
                    }
                    return Ok(BudgetCheckOutcome::Proceed { warnings });
                }
            }
        }

        Ok(BudgetCheckOutcome::Proceed { warnings })
    }

    pub async fn acquire_permit(
        &self,
        role: &str,
        endpoint: &EndpointSpec,
        timeout: Duration,
    ) -> Result<RateLimitPermit> {
        let deadline = Instant::now() + timeout;

        // Enforce RPM and min_delay_ms sliding windows *before* taking concurrency slots so
        // pacing sleeps never starve other roles or requests.
        loop {
            let sleep_dur = {
                let mut pacer = self.pacer.lock().await;
                let now = Instant::now();
                let window = Duration::from_secs(60);
                let mut wait = Duration::ZERO;

                if let Some(shared_rpm) = self.config.shared_max_rpm.filter(|&r| r > 0) {
                    prune_old_timestamps(&mut pacer.shared_timestamps, now, window);
                    if pacer.shared_timestamps.len() >= shared_rpm as usize
                        && let Some(&oldest) = pacer.shared_timestamps.front()
                    {
                        wait = wait.max((oldest + window).saturating_duration_since(now));
                    }
                }

                if let Some(role_rpm) = endpoint.limits.max_rpm.filter(|&r| r > 0) {
                    let q = pacer.role_timestamps.entry(role.to_owned()).or_default();
                    prune_old_timestamps(q, now, window);
                    if q.len() >= role_rpm as usize
                        && let Some(&oldest) = q.front()
                    {
                        wait = wait.max((oldest + window).saturating_duration_since(now));
                    }
                }

                if let Some(min_ms) = endpoint.limits.min_delay_ms.filter(|&d| d > 0)
                    && let Some(&last) = pacer.role_last_call.get(role)
                {
                    let min_dur = Duration::from_millis(min_ms);
                    wait = wait.max((last + min_dur).saturating_duration_since(now));
                }

                if wait.is_zero() {
                    if self.config.shared_max_rpm.is_some_and(|r| r > 0) {
                        pacer.shared_timestamps.push_back(now);
                    }
                    if endpoint.limits.max_rpm.is_some_and(|r| r > 0) {
                        pacer
                            .role_timestamps
                            .entry(role.to_owned())
                            .or_default()
                            .push_back(now);
                    }
                    if endpoint.limits.min_delay_ms.is_some_and(|d| d > 0) {
                        pacer.role_last_call.insert(role.to_owned(), now);
                    }
                    None
                } else {
                    Some(wait)
                }
            };

            let Some(wait) = sleep_dur else {
                break;
            };
            let rem = deadline.saturating_duration_since(Instant::now());
            if wait > rem {
                bail!("rate-limit pacing wait ({wait:?}) exceeds turn timeout ({rem:?})");
            }
            tokio::time::sleep(wait).await;
        }

        let (shared_sem, role_sem) = {
            let mut pacer = self.pacer.lock().await;
            let shared_sem = pacer.shared_sem.clone();
            let role_sem = endpoint.limits.max_concurrency.filter(|&c| c > 0).map(|c| {
                let entry = pacer
                    .role_sems
                    .entry(role.to_owned())
                    .or_insert_with(|| (c, Arc::new(Semaphore::new(c))));
                if entry.0 != c {
                    *entry = (c, Arc::new(Semaphore::new(c)));
                }
                Arc::clone(&entry.1)
            });
            (shared_sem, role_sem)
        };

        let shared_permit = match shared_sem {
            Some(sem) => {
                let rem = deadline.saturating_duration_since(Instant::now());
                let permit = tokio::time::timeout(rem, sem.acquire_owned())
                    .await
                    .map_err(|_| anyhow::anyhow!("timed out waiting for shared API concurrency"))?
                    .map_err(|_| anyhow::anyhow!("shared concurrency semaphore closed"))?;
                Some(permit)
            }
            None => None,
        };

        let role_permit = match role_sem {
            Some(sem) => {
                let rem = deadline.saturating_duration_since(Instant::now());
                let permit = tokio::time::timeout(rem, sem.acquire_owned())
                    .await
                    .map_err(|_| anyhow::anyhow!("timed out waiting for {role} API concurrency"))?
                    .map_err(|_| anyhow::anyhow!("{role} concurrency semaphore closed"))?;
                Some(permit)
            }
            None => None,
        };

        Ok(RateLimitPermit {
            _shared: shared_permit,
            _role: role_permit,
        })
    }

    pub fn record_call(
        &self,
        role: &str,
        endpoint: &EndpointSpec,
        usage: &UsageStats,
        images: usize,
    ) -> UsageBudgetSnapshot {
        self.record_call_at(role, endpoint, usage, images, current_epoch_ms())
    }

    pub fn record_call_at(
        &self,
        role: &str,
        endpoint: &EndpointSpec,
        usage: &UsageStats,
        images: usize,
        now_ms: u128,
    ) -> UsageBudgetSnapshot {
        let estimated_usd = estimate_usage_usd(&endpoint.limits, usage);
        let entry = UsageLedgerEntry {
            timestamp_ms: now_ms,
            pool: self.config.pool_name.clone(),
            role: role.to_owned(),
            model: endpoint.model.clone(),
            prompt_tokens: usage.prompt_tokens,
            cached_tokens: usage.cached_tokens,
            completion_tokens: usage.completion_tokens,
            images,
            estimated_usd,
        };

        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.session_requests += 1;
        guard.session_usd += estimated_usd;
        let role_entry = guard.session_by_role.entry(role.to_owned()).or_default();
        role_entry.requests += 1;
        role_entry.prompt_tokens += usage.prompt_tokens;
        role_entry.cached_tokens += usage.cached_tokens;
        role_entry.completion_tokens += usage.completion_tokens;
        role_entry.images += images;
        role_entry.estimated_usd += estimated_usd;

        if self.config.has_any_limit() {
            guard.history.push(entry.clone());
        }
        let snap = self.compute_snapshot_locked(&guard, now_ms);
        drop(guard);

        if let Some(ref path) = self.ledger_path {
            append_ledger_entry(path, &entry);
        }
        snap
    }
}

fn prune_old_timestamps(q: &mut VecDeque<Instant>, now: Instant, window: Duration) {
    while let Some(&front) = q.front() {
        if now.saturating_duration_since(front) >= window {
            q.pop_front();
        } else {
            break;
        }
    }
}

fn resolve_ledger_path(config: &ApiLimitsConfig, workdir: &Path) -> Option<PathBuf> {
    if let Some(ref p) = config.ledger_path {
        if p.is_absolute() {
            return Some(p.clone());
        }
        return Some(workdir.join(p));
    }
    if config.has_any_limit() {
        Some(workdir.join(".dubu-kimchi").join("api-usage-ledger.jsonl"))
    } else {
        None
    }
}

fn load_recent_ledger(path: &Path, pool_name: &str, now_ms: u128) -> Vec<UsageLedgerEntry> {
    let Ok(file) = File::open(path) else {
        return Vec::new();
    };
    let cutoff = now_ms.saturating_sub(THIRTY_FIVE_DAYS_MS);
    let mut entries = Vec::new();
    for line in BufReader::new(file).lines().map_while(Result::ok) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(entry) = serde_json::from_str::<UsageLedgerEntry>(trimmed) else {
            continue;
        };
        if entry.timestamp_ms < cutoff {
            continue;
        }
        if !pool_name.is_empty() && entry.pool != pool_name {
            continue;
        }
        entries.push(entry);
    }
    entries
}

fn append_ledger_entry(path: &Path, entry: &UsageLedgerEntry) {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(line) = serde_json::to_string(entry)
        && let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path)
    {
        let _ = writeln!(file, "{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn utc_windows_compute_monday_and_first_of_month_correctly() {
        // 2026-03-01T12:00:00Z is a Sunday.
        // days_from_civil(2026, 3, 1) -> 20513
        let sun_mar_1_ms = (days_from_civil(2026, 3, 1) as u128 * 86_400 + 12 * 3_600) * 1_000;
        // Week started Monday 2026-02-23T00:00:00Z
        let expected_mon_ms = (days_from_civil(2026, 2, 23) as u128 * 86_400) * 1_000;
        assert_eq!(utc_week_start_ms(sun_mar_1_ms), expected_mon_ms);

        // Month started 2026-03-01T00:00:00Z
        let expected_month_ms = (days_from_civil(2026, 3, 1) as u128 * 86_400) * 1_000;
        assert_eq!(utc_month_start_ms(sun_mar_1_ms), expected_month_ms);

        // Leap year check: 2024-02-29T23:59:00Z stays in Feb 2024
        let leap_ms = (days_from_civil(2024, 2, 29) as u128 * 86_400 + 23 * 3_600) * 1_000;
        assert_eq!(
            utc_month_start_ms(leap_ms),
            (days_from_civil(2024, 2, 1) as u128 * 86_400) * 1_000
        );
    }

    #[test]
    fn estimate_usd_uses_cached_rate_when_present() {
        let limits = ModelLimits {
            input_usd_per_1m: 2.0,
            cached_input_usd_per_1m: Some(0.5),
            output_usd_per_1m: 10.0,
            ..ModelLimits::default()
        };
        let usage = UsageStats {
            prompt_tokens: 1_000_000,
            cached_tokens: 600_000,
            completion_tokens: 100_000,
        };
        // 400k uncached * $2/1M = $0.80; 600k cached * $0.50/1M = $0.30; 100k out * $10/1M = $1.00 -> $2.10
        let usd = estimate_usage_usd(&limits, &usage);
        assert!((usd - 2.10).abs() < 1e-9);
    }

    #[test]
    fn ledger_persists_and_enforces_actions_across_reloads() {
        let dir = tempdir().unwrap();
        let cfg = ApiLimitsConfig {
            pool_name: "opencode_go".to_owned(),
            rolling_5h_usd_limit: Some(2.0),
            weekly_usd_limit: Some(5.0),
            monthly_usd_limit: Some(10.0),
            warn_at_fraction: 0.75,
            on_limit_reached: LimitAction::DowngradeToExecutor,
            ..ApiLimitsConfig::default()
        };
        let mut planner = EndpointSpec {
            model: "kimi-k3.1-pro".to_owned(),
            ..EndpointSpec::default()
        };
        planner.limits.input_usd_per_1m = 2.0;
        planner.limits.output_usd_per_1m = 10.0;

        let now = (days_from_civil(2026, 6, 10) as u128 * 86_400 + 10 * 3_600) * 1_000;
        let tracker = ApiLimitTracker::new_at(cfg.clone(), dir.path(), now);
        tracker.record_call_at(
            "planner",
            &planner,
            &UsageStats {
                prompt_tokens: 500_000,
                cached_tokens: 0,
                completion_tokens: 60_000,
            },
            0,
            now - 3_600 * 1_000,
        );
        // 0.5M * $2 + 0.06M * $10 = $1.60 -> 80% of $2.00 5h cap -> warns!
        let check = tracker.check_budget_at("planner", &planner, now).unwrap();
        match check {
            BudgetCheckOutcome::Proceed { warnings } => {
                assert!(warnings.iter().any(|w| w.contains("5h rolling usage")));
            }
            other => panic!("expected Proceed with warning, got {other:?}"),
        }

        // Reload from disk in a fresh tracker and add another $0.50 -> $2.10 (> $2.00)
        let tracker2 = ApiLimitTracker::new_at(cfg, dir.path(), now);
        tracker2.record_call_at(
            "planner",
            &planner,
            &UsageStats {
                prompt_tokens: 250_000,
                cached_tokens: 0,
                completion_tokens: 0,
            },
            0,
            now - 1_000,
        );

        let downgrade = tracker2.check_budget_at("planner", &planner, now).unwrap();
        assert!(matches!(
            downgrade,
            BudgetCheckOutcome::DowngradeToExecutor { .. }
        ));

        // 6 hours later, rolling 5h window cleared ($0), while weekly/monthly retain $2.10!
        let later = now + 6 * 3_600 * 1_000;
        let snap_later = tracker2.snapshot_at(later);
        assert!((snap_later.rolling_5h_usd - 0.0).abs() < 1e-9);
        assert!((snap_later.weekly_usd - 2.10).abs() < 1e-9);
        assert!(matches!(
            tracker2
                .check_budget_at("planner", &planner, later)
                .unwrap(),
            BudgetCheckOutcome::Proceed { .. }
        ));
    }

    #[test]
    fn fail_and_warn_actions_behave_as_configured() {
        let dir = tempdir().unwrap();
        let mut planner = EndpointSpec {
            model: "kimi-k3.1-pro".to_owned(),
            ..EndpointSpec::default()
        };
        planner.limits.max_requests_per_session = Some(1);

        let fail_tracker = ApiLimitTracker::new(
            ApiLimitsConfig {
                on_limit_reached: LimitAction::Fail,
                ..ApiLimitsConfig::default()
            },
            dir.path(),
        );
        fail_tracker.record_call("planner", &planner, &UsageStats::default(), 0);
        assert!(fail_tracker.check_budget("planner", &planner).is_err());

        let warn_tracker = ApiLimitTracker::new(
            ApiLimitsConfig {
                on_limit_reached: LimitAction::Warn,
                ..ApiLimitsConfig::default()
            },
            dir.path(),
        );
        warn_tracker.record_call("planner", &planner, &UsageStats::default(), 0);
        let res = warn_tracker.check_budget("planner", &planner).unwrap();
        assert!(matches!(
            res,
            BudgetCheckOutcome::Proceed { warnings } if !warnings.is_empty()
        ));
    }

    #[tokio::test]
    async fn rpm_pacing_enforces_minimum_delay_and_timeout() {
        let dir = tempdir().unwrap();
        let tracker = ApiLimitTracker::new(ApiLimitsConfig::default(), dir.path());
        let mut ep = EndpointSpec::default();
        ep.limits.min_delay_ms = Some(60);

        let _p1 = tracker
            .acquire_permit("executor", &ep, Duration::from_secs(1))
            .await
            .unwrap();
        drop(_p1);

        // Immediate second call with tiny timeout must reject because 60ms > 10ms.
        let err = tracker
            .acquire_permit("executor", &ep, Duration::from_millis(10))
            .await;
        assert!(err.is_err());

        // With sufficient timeout, it sleeps and succeeds.
        let started = Instant::now();
        let _p2 = tracker
            .acquire_permit("executor", &ep, Duration::from_secs(1))
            .await
            .unwrap();
        assert!(started.elapsed() >= Duration::from_millis(45));
    }

    #[tokio::test]
    async fn pacing_sleep_does_not_hold_concurrency_semaphore_slots() {
        let dir = tempdir().unwrap();
        let tracker = ApiLimitTracker::new(
            ApiLimitsConfig {
                shared_max_concurrency: Some(1),
                ..ApiLimitsConfig::default()
            },
            dir.path(),
        );
        let mut ep_paced = EndpointSpec::default();
        ep_paced.limits.min_delay_ms = Some(200);
        let ep_fast = EndpointSpec::default();

        // Prime pacing window for role "slow", then release concurrency immediately.
        let p0 = tracker
            .acquire_permit("slow", &ep_paced, Duration::from_secs(1))
            .await
            .unwrap();
        drop(p0);

        let tracker_bg = Arc::clone(&tracker);
        let slow_task = tokio::spawn(async move {
            let started = Instant::now();
            let permit = tracker_bg
                .acquire_permit("slow", &ep_paced, Duration::from_secs(2))
                .await
                .unwrap();
            let elapsed = started.elapsed();
            drop(permit);
            elapsed
        });

        // Give slow_task time to enter its pacing sleep.
        tokio::time::sleep(Duration::from_millis(30)).await;

        // Role "fast" must acquire the single shared concurrency slot without waiting for "slow".
        let fast_permit = tracker
            .acquire_permit("fast", &ep_fast, Duration::from_millis(60))
            .await
            .expect("shared concurrency slot must remain free during pacing sleep");
        drop(fast_permit);

        let slow_elapsed = slow_task.await.unwrap();
        assert!(slow_elapsed >= Duration::from_millis(150));
    }
}
