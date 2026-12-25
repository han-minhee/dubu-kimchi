use std::collections::{BTreeMap, BTreeSet};
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::ChildStdin;
use tokio::sync::{Mutex as AsyncMutex, oneshot};

use crate::context::sanitize::sanitize_untrusted_text;
use crate::runtime::messaging::{AgentMessage, MessageHub, MessagePriority, now_ms};
use crate::sandbox::os::{CommandOutput, spawn_managed_command};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskKind {
    Command,
    Timer,
    Cron,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum TaskState {
    Running,
    Completed { exit_code: i32 },
    Killed,
    TimedOut,
    Fired,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackgroundTaskInfo {
    pub task_id: String,
    pub kind: TaskKind,
    pub summary: String,
    pub is_daemon: bool,
    pub state: TaskState,
    pub log_path: Option<PathBuf>,
    pub started_ms: u128,
    pub finished_ms: Option<u128>,
}

#[derive(Debug, Clone)]
pub enum SpawnCommandResult {
    Finished(CommandOutput),
    Backgrounded {
        task_id: String,
        log_path: PathBuf,
        initial_log: String,
    },
}

struct TaskRecord {
    info: BackgroundTaskInfo,
    log_tail: Arc<Mutex<String>>,
    stdin: Option<Arc<AsyncMutex<ChildStdin>>>,
    kill_tx: Option<oneshot::Sender<()>>,
}

/// Manages asynchronous background shell processes, one-shot timers with early cancellation,
/// and 5-field UTC cron schedules, posting reactive notifications into `MessageHub`.
#[derive(Clone)]
pub struct TaskManager {
    tasks_dir: PathBuf,
    hub: MessageHub,
    counter: Arc<AtomicUsize>,
    tasks: Arc<Mutex<BTreeMap<String, TaskRecord>>>,
}

impl TaskManager {
    #[must_use]
    pub fn new(tasks_dir: PathBuf, hub: MessageHub) -> Self {
        let _ = std::fs::create_dir_all(&tasks_dir);
        Self {
            tasks_dir,
            hub,
            counter: Arc::new(AtomicUsize::new(1)),
            tasks: Arc::new(Mutex::new(BTreeMap::new())),
        }
    }

    /// Execute a sandboxed command either synchronously (when `wait_ms` is `None` and `!is_daemon`)
    /// or with Antigravity-style backgrounding after `wait_ms` milliseconds.
    #[allow(clippy::too_many_arguments)]
    pub async fn spawn_or_run(
        &self,
        cmd: &str,
        summary: Option<&str>,
        worktree: &Path,
        timeout: Duration,
        proxy_url: Option<&str>,
        wait_ms: Option<u64>,
        is_daemon: bool,
        notification_timeout_secs: Option<u64>,
        parent_id: &str,
    ) -> Result<SpawnCommandResult> {
        let num = self.counter.fetch_add(1, Ordering::SeqCst);
        let task_id = format!("task-{num}");
        let log_path = self.tasks_dir.join(format!("{task_id}.log"));
        let _ = std::fs::create_dir_all(&self.tasks_dir);

        let started = Instant::now();
        let mut managed = spawn_managed_command(cmd, worktree, proxy_url, true).await?;
        let sandbox_backend = managed.sandbox_backend.clone();

        let stdin = managed
            .child
            .stdin
            .take()
            .map(|s| Arc::new(AsyncMutex::new(s)));
        let stdout = managed.child.stdout.take();
        let stderr = managed.child.stderr.take();

        let log_buf = Arc::new(Mutex::new(String::new()));
        let stdout_buf = Arc::new(Mutex::new(String::new()));
        let stderr_buf = Arc::new(Mutex::new(String::new()));
        let out_handle = stdout.map(|s| {
            let buf = Arc::clone(&log_buf);
            let sep = Arc::clone(&stdout_buf);
            let lp = log_path.clone();
            tokio::spawn(async move { pump_stream(s, buf, Some(sep), lp, "").await })
        });
        let err_handle = stderr.map(|s| {
            let buf = Arc::clone(&log_buf);
            let sep = Arc::clone(&stderr_buf);
            let lp = log_path.clone();
            tokio::spawn(async move { pump_stream(s, buf, Some(sep), lp, "[stderr] ").await })
        });

        let (done_tx, mut done_rx) = oneshot::channel::<Result<i32>>();
        let (kill_tx, mut kill_rx) = oneshot::channel::<()>();

        let tasks_map = Arc::clone(&self.tasks);
        let tid_cl = task_id.clone();
        let hub_cl = self.hub.clone();
        let parent_cl = parent_id.to_owned();
        let lp_cl = log_path.clone();
        let summary_str = summary
            .map(str::to_owned)
            .unwrap_or_else(|| cmd.chars().take(80).collect());

        {
            let mut guard = self
                .tasks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.insert(
                task_id.clone(),
                TaskRecord {
                    info: BackgroundTaskInfo {
                        task_id: task_id.clone(),
                        kind: TaskKind::Command,
                        summary: summary_str.clone(),
                        is_daemon,
                        state: TaskState::Running,
                        log_path: Some(log_path.clone()),
                        started_ms: now_ms(),
                        finished_ms: None,
                    },
                    log_tail: Arc::clone(&log_buf),
                    stdin: stdin.clone(),
                    kill_tx: Some(kill_tx),
                },
            );
        }

        let log_buf_watch = Arc::clone(&log_buf);
        let kill_timeout = if is_daemon { None } else { Some(timeout) };
        let notify_after = if is_daemon {
            None
        } else {
            notification_timeout_secs.map(Duration::from_secs)
        };
        let sync_mode = wait_ms.is_none() && !is_daemon;

        tokio::spawn(async move {
            let mut child = managed.child;
            let job_guard = managed.job_guard;
            let mut timed_out = false;
            let mut killed = false;
            let mut notified_still_running = false;

            let kill_sleep = kill_timeout.map(|d| Box::pin(tokio::time::sleep(d)));
            let notify_sleep = notify_after.map(|d| Box::pin(tokio::time::sleep(d)));
            let mut kill_sleep = kill_sleep;
            let mut notify_sleep = notify_sleep;

            let exit_code = loop {
                tokio::select! {
                    _ = &mut kill_rx => {
                        killed = true;
                        if let Some(ref g) = job_guard { g.terminate_now(); }
                        let _ = child.kill().await;
                        break -1;
                    }
                    _ = async {
                        if let Some(ref mut s) = kill_sleep {
                            s.await;
                        }
                    }, if kill_sleep.is_some() => {
                        timed_out = true;
                        if let Some(ref g) = job_guard { g.terminate_now(); }
                        let _ = child.kill().await;
                        break -1;
                    }
                    _ = async {
                        if let Some(ref mut s) = notify_sleep {
                            s.await;
                        }
                    }, if notify_sleep.is_some() && !notified_still_running => {
                        notified_still_running = true;
                        notify_sleep = None;
                        let tail = tail_str(
                            &log_buf_watch
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner),
                            2000,
                        );
                        let after_secs = notify_after.map_or(0, |d| d.as_secs());
                        hub_cl.post(AgentMessage::new(
                            tid_cl.clone(),
                            parent_cl.clone(),
                            MessagePriority::High,
                            format!("Background task `{tid_cl}` still running"),
                            format!(
                                "Task `{tid_cl}` ({summary_str}) is still running after {after_secs}s.\nLog: {}\nTail output:\n{tail}",
                                lp_cl.display()
                            ),
                            true,
                        ));
                    }
                    status = child.wait() => {
                        break status.ok().and_then(|s| s.code()).unwrap_or(-1);
                    }
                }
            };

            if let Some(h) = out_handle {
                let _ = h.await;
            }
            if let Some(h) = err_handle {
                let _ = h.await;
            }
            #[allow(clippy::drop_non_drop)]
            drop(job_guard);

            let new_state = if killed {
                TaskState::Killed
            } else if timed_out {
                TaskState::TimedOut
            } else {
                TaskState::Completed { exit_code }
            };

            {
                let mut guard = tasks_map
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(rec) = guard.get_mut(&tid_cl) {
                    rec.info.state = new_state.clone();
                    rec.info.finished_ms = Some(now_ms());
                    rec.stdin = None;
                    rec.kill_tx = None;
                }
            }

            let tail = tail_str(
                &log_buf_watch
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
                2000,
            );
            let _ = done_tx.send(Ok(exit_code));

            if !sync_mode {
                let priority = if killed {
                    MessagePriority::Low
                } else {
                    MessagePriority::High
                };
                let status_label = match new_state {
                    TaskState::Completed { exit_code } => {
                        format!("completed (exit_code={exit_code})")
                    }
                    TaskState::Killed => "killed".to_owned(),
                    TaskState::TimedOut => "timed out".to_owned(),
                    _ => "finished".to_owned(),
                };
                hub_cl.post(AgentMessage::new(
                    tid_cl.clone(),
                    parent_cl,
                    priority,
                    format!("Background task `{tid_cl}` {status_label}"),
                    format!(
                        "Task `{tid_cl}` ({summary_str}) {status_label}.\nLog: {}\nTail output:\n{tail}",
                        lp_cl.display()
                    ),
                    true,
                ));
            }
        });

        let wait_dur = if sync_mode {
            timeout + Duration::from_secs(1)
        } else {
            Duration::from_millis(wait_ms.unwrap_or(500).clamp(50, 10_000))
        };

        if let Ok(res) = tokio::time::timeout(wait_dur, &mut done_rx).await {
            let exit_code = res.unwrap_or(Ok(-1))?;
            let timed_out = {
                let guard = self
                    .tasks
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard
                    .get(&task_id)
                    .is_some_and(|r| r.info.state == TaskState::TimedOut)
            };
            let full_stdout = stdout_buf
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            let full_stderr = stderr_buf
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            return Ok(SpawnCommandResult::Finished(CommandOutput {
                exit_code,
                stdout: full_stdout,
                stderr: full_stderr,
                timed_out,
                duration_ms: started.elapsed().as_millis() as u64,
                sandbox_backend,
            }));
        }

        let initial_log = tail_str(
            &log_buf
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            1200,
        );
        Ok(SpawnCommandResult::Backgrounded {
            task_id,
            log_path,
            initial_log,
        })
    }

    pub fn schedule_timer(
        &self,
        duration_secs: u64,
        prompt: String,
        timer_condition: &str,
        parent_id: &str,
    ) -> String {
        let num = self.counter.fetch_add(1, Ordering::SeqCst);
        let task_id = format!("sched-{num}");
        let (kill_tx, mut kill_rx) = oneshot::channel::<()>();

        {
            let mut guard = self
                .tasks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.insert(
                task_id.clone(),
                TaskRecord {
                    info: BackgroundTaskInfo {
                        task_id: task_id.clone(),
                        kind: TaskKind::Timer,
                        summary: format!(
                            "timer({duration_secs}s): {}",
                            prompt.chars().take(50).collect::<String>()
                        ),
                        is_daemon: false,
                        state: TaskState::Running,
                        log_path: None,
                        started_ms: now_ms(),
                        finished_ms: None,
                    },
                    log_tail: Arc::new(Mutex::new(String::new())),
                    stdin: None,
                    kill_tx: Some(kill_tx),
                },
            );
        }

        let hub = self.hub.clone();
        let mut rx_events = hub.subscribe_events();
        let cond = timer_condition.trim().to_owned();
        let tid = task_id.clone();
        let parent = parent_id.to_owned();
        let tasks = Arc::clone(&self.tasks);

        tokio::spawn(async move {
            let sleep_fut = tokio::time::sleep(Duration::from_secs(duration_secs));
            tokio::pin!(sleep_fut);

            let mut fired = false;
            loop {
                tokio::select! {
                    _ = &mut kill_rx => {
                        break;
                    }
                    _ = &mut sleep_fut => {
                        fired = true;
                        break;
                    }
                    ev = rx_events.recv(), if cond != "never" => {
                        if let Ok(msg) = ev
                            && msg.recipient == parent
                            && msg.sender != tid
                            && (cond == "any" || cond == msg.sender)
                        {
                            // Early cancellation because matching message is itself the wakeup.
                            break;
                        }
                    }
                }
            }

            {
                let mut guard = tasks
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(rec) = guard.get_mut(&tid) {
                    rec.info.state = if fired {
                        TaskState::Fired
                    } else {
                        TaskState::Killed
                    };
                    rec.info.finished_ms = Some(now_ms());
                    rec.kill_tx = None;
                }
            }

            if fired {
                hub.post(AgentMessage::new(
                    tid.clone(),
                    parent,
                    MessagePriority::High,
                    format!("Timer `{tid}` fired"),
                    prompt,
                    false,
                ));
            }
        });

        task_id
    }

    pub fn schedule_cron(
        &self,
        cron_expr: &str,
        prompt: String,
        max_iterations: Option<usize>,
        is_daemon: bool,
        parent_id: &str,
    ) -> Result<String> {
        let sched = CronSchedule::parse(cron_expr)?;
        let num = self.counter.fetch_add(1, Ordering::SeqCst);
        let task_id = format!("cron-{num}");
        let (kill_tx, mut kill_rx) = oneshot::channel::<()>();

        {
            let mut guard = self
                .tasks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.insert(
                task_id.clone(),
                TaskRecord {
                    info: BackgroundTaskInfo {
                        task_id: task_id.clone(),
                        kind: TaskKind::Cron,
                        summary: format!(
                            "cron `{cron_expr}`: {}",
                            prompt.chars().take(40).collect::<String>()
                        ),
                        is_daemon,
                        state: TaskState::Running,
                        log_path: None,
                        started_ms: now_ms(),
                        finished_ms: None,
                    },
                    log_tail: Arc::new(Mutex::new(String::new())),
                    stdin: None,
                    kill_tx: Some(kill_tx),
                },
            );
        }

        let hub = self.hub.clone();
        let tid = task_id.clone();
        let parent = parent_id.to_owned();
        let tasks = Arc::clone(&self.tasks);

        tokio::spawn(async move {
            let mut count = 0usize;
            let mut last_minute_bucket: Option<u64> = None;

            loop {
                tokio::select! {
                    _ = &mut kill_rx => break,
                    _ = tokio::time::sleep(Duration::from_secs(1)) => {
                        let secs = SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .map_or(0, |d| d.as_secs());
                        let bucket = secs / 60;
                        if last_minute_bucket == Some(bucket) {
                            continue;
                        }
                        if sched.matches_utc(secs) {
                            last_minute_bucket = Some(bucket);
                            count += 1;
                            hub.post(AgentMessage::new(
                                tid.clone(),
                                parent.clone(),
                                MessagePriority::High,
                                format!("Cron `{tid}` trigger #{count}"),
                                prompt.clone(),
                                false,
                            ));
                            if max_iterations.is_some_and(|m| count >= m) {
                                break;
                            }
                        }
                    }
                }
            }

            let mut guard = tasks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(rec) = guard.get_mut(&tid) {
                rec.info.state = TaskState::Fired;
                rec.info.finished_ms = Some(now_ms());
                rec.kill_tx = None;
            }
        });

        Ok(task_id)
    }

    #[must_use]
    pub fn list(&self) -> Vec<BackgroundTaskInfo> {
        self.tasks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .map(|r| r.info.clone())
            .collect()
    }

    #[must_use]
    pub fn active_non_daemon_count(&self) -> usize {
        self.tasks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .filter(|r| r.info.state == TaskState::Running && !r.info.is_daemon)
            .count()
    }

    pub fn status(&self, task_id: &str) -> Result<(BackgroundTaskInfo, String)> {
        let guard = self
            .tasks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let rec = guard
            .get(task_id)
            .with_context(|| format!("unknown task `{task_id}`"))?;
        let tail = tail_str(
            &rec.log_tail
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            4000,
        );
        Ok((rec.info.clone(), tail))
    }

    pub async fn send_input(&self, task_id: &str, input: &str) -> Result<()> {
        let stdin_arc = {
            let guard = self
                .tasks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let rec = guard
                .get(task_id)
                .with_context(|| format!("unknown task `{task_id}`"))?;
            rec.stdin
                .clone()
                .with_context(|| format!("task `{task_id}` is not accepting stdin"))?
        };
        let mut stdin = stdin_arc.lock().await;
        stdin.write_all(input.as_bytes()).await?;
        stdin.flush().await?;
        Ok(())
    }

    pub fn kill(&self, task_id: &str) -> Result<()> {
        let kill_tx = {
            let mut guard = self
                .tasks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let rec = guard
                .get_mut(task_id)
                .with_context(|| format!("unknown task `{task_id}`"))?;
            rec.info.state = TaskState::Killed;
            rec.info.finished_ms = Some(now_ms());
            rec.kill_tx.take()
        };
        if let Some(tx) = kill_tx {
            let _ = tx.send(());
        }
        Ok(())
    }

    pub fn kill_all(&self) {
        let senders: Vec<oneshot::Sender<()>> = {
            let mut guard = self
                .tasks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard
                .values_mut()
                .filter_map(|rec| {
                    if rec.info.state == TaskState::Running {
                        rec.info.state = TaskState::Killed;
                        rec.info.finished_ms = Some(now_ms());
                    }
                    rec.kill_tx.take()
                })
                .collect()
        };
        for tx in senders {
            let _ = tx.send(());
        }
    }
}

async fn pump_stream<R: tokio::io::AsyncRead + Unpin>(
    reader: R,
    buf: Arc<Mutex<String>>,
    separate_buf: Option<Arc<Mutex<String>>>,
    log_path: PathBuf,
    prefix: &str,
) {
    let mut writer: Option<BufWriter<File>> = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .ok()
        .map(BufWriter::new);
    let mut lines_since_flush = 0usize;
    let mut buf_reader = BufReader::new(reader);
    let mut raw_line = Vec::new();

    loop {
        raw_line.clear();
        let n = match buf_reader.read_until(b'\n', &mut raw_line).await {
            Ok(n) => n,
            Err(_) => break,
        };
        if n == 0 {
            break;
        }
        if raw_line.last() == Some(&b'\n') {
            raw_line.pop();
            if raw_line.last() == Some(&b'\r') {
                raw_line.pop();
            }
        }
        let lossy = String::from_utf8_lossy(&raw_line);
        let clean = sanitize_untrusted_text(&lossy).clean;
        let formatted = format!("{prefix}{clean}\n");
        if let Some(ref mut w) = writer {
            let _ = w.write_all(formatted.as_bytes());
            lines_since_flush += 1;
            if lines_since_flush >= 32 {
                let _ = w.flush();
                lines_since_flush = 0;
            }
        }
        append_bounded(&buf, &formatted);
        if let Some(ref sep) = separate_buf {
            let raw_formatted = format!("{clean}\n");
            append_bounded(sep, &raw_formatted);
        }
    }
    if let Some(ref mut w) = writer {
        let _ = w.flush();
    }
}

fn append_bounded(buf: &Arc<Mutex<String>>, text: &str) {
    let mut guard = buf
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.push_str(text);
    if guard.len() > 64_000 {
        let drain_to = guard.len() - 32_000;
        let mut safe = drain_to;
        while !guard.is_char_boundary(safe) && safe < guard.len() {
            safe += 1;
        }
        guard.drain(..safe);
    }
}

fn tail_str(s: &str, max_chars: usize) -> String {
    let len = s.chars().count();
    if len <= max_chars {
        return s.to_owned();
    }
    s.chars().skip(len - max_chars).collect()
}

/// Pure-Rust 5-field cron schedule (`minute hour dom month dow`).
#[derive(Debug, Clone)]
pub struct CronSchedule {
    minutes: BTreeSet<u32>,
    hours: BTreeSet<u32>,
    days: BTreeSet<u32>,
    months: BTreeSet<u32>,
    weekdays: BTreeSet<u32>,
}

impl CronSchedule {
    pub fn parse(expr: &str) -> Result<Self> {
        let fields: Vec<&str> = expr.split_whitespace().collect();
        if fields.len() != 5 {
            bail!("cron expression must have 5 fields (`min hour dom month dow`), got `{expr}`");
        }
        Ok(Self {
            minutes: parse_cron_field(fields[0], 0, 59)?,
            hours: parse_cron_field(fields[1], 0, 23)?,
            days: parse_cron_field(fields[2], 1, 31)?,
            months: parse_cron_field(fields[3], 1, 12)?,
            weekdays: parse_cron_field(fields[4], 0, 6)?,
        })
    }

    #[must_use]
    pub fn matches_utc(&self, unix_secs: u64) -> bool {
        let total_mins = unix_secs / 60;
        let minute = (total_mins % 60) as u32;
        let total_hours = total_mins / 60;
        let hour = (total_hours % 24) as u32;
        let days_since_epoch = (total_hours / 24) as i64;
        // 1970-01-01 was Thursday (4, where Sunday=0).
        let weekday = ((days_since_epoch + 4).rem_euclid(7)) as u32;
        let (_year, month, day) = civil_from_days(days_since_epoch);

        self.minutes.contains(&minute)
            && self.hours.contains(&hour)
            && self.days.contains(&day)
            && self.months.contains(&month)
            && self.weekdays.contains(&weekday)
    }
}

fn parse_cron_field(field: &str, min: u32, max: u32) -> Result<BTreeSet<u32>> {
    let mut set = BTreeSet::new();
    for part in field.split(',') {
        let (range_part, step) = if let Some((l, r)) = part.split_once('/') {
            let s: u32 = r.parse().context("invalid cron step")?;
            if s == 0 {
                bail!("cron step cannot be 0");
            }
            (l, s)
        } else {
            (part, 1)
        };

        let (start, end) = if range_part == "*" {
            (min, max)
        } else if let Some((a, b)) = range_part.split_once('-') {
            (a.parse()?, b.parse()?)
        } else {
            let v: u32 = range_part.parse()?;
            (v, v)
        };

        if start < min || end > max || start > end {
            bail!("cron field `{part}` out of range {min}..={max}");
        }
        let mut cur = start;
        while cur <= end {
            set.insert(cur);
            cur += step;
        }
    }
    Ok(set)
}

/// Howard Hinnant's civil-from-days algorithm returning `(year, month 1..=12, day 1..=31)`.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u32;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    (year, m, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cron_schedule_parses_and_matches_utc() {
        let cron = CronSchedule::parse("*/15 9 * * 1-5").expect("valid cron");
        // 2026-12-07 is Monday (dow=1). Calculate unix timestamp for 2026-12-07 09:30:00 UTC.
        // Using known epoch: 2026-12-05 00:00:00 UTC is Saturday; 2026-12-07 09:30:00 UTC:
        // Let's verify civil_from_days roundtrip at day 20794 (2026-12-07)
        let mut target_day = 20_790i64;
        while civil_from_days(target_day) != (2026, 12, 7) {
            target_day += 1;
        }
        let ts_match = (target_day as u64) * 86_400 + 9 * 3600 + 30 * 60;
        let ts_no_match = (target_day as u64) * 86_400 + 9 * 3600 + 31 * 60;
        assert!(cron.matches_utc(ts_match));
        assert!(!cron.matches_utc(ts_no_match));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn notification_timeout_notifies_without_killing_and_separates_stderr() {
        let dir = tempfile::tempdir().expect("tempdir");
        let hub = MessageHub::new(dir.path().join("messages"));
        hub.register_inbox("coord");
        let tm = TaskManager::new(dir.path().join("tasks"), hub.clone());

        let res = tm
            .spawn_or_run(
                "echo out_line; echo err_line >&2; sleep 2; echo done_line",
                Some("notify test"),
                dir.path(),
                Duration::from_secs(10),
                None,
                Some(200),
                false,
                Some(1),
                "coord",
            )
            .await
            .expect("spawn");

        let task_id = match res {
            SpawnCommandResult::Backgrounded { task_id, .. } => task_id,
            other => panic!("expected backgrounded, got {other:?}"),
        };

        let msg1 = hub
            .wait_next("coord", Duration::from_secs(3))
            .await
            .expect("still running notification");
        assert!(msg1.title.contains("still running"));
        let (mid_info, live_log) = tm.status(&task_id).expect("status");
        assert_eq!(mid_info.state, TaskState::Running);
        assert!(live_log.contains("[stderr] err_line"));

        let msg2 = hub
            .wait_next("coord", Duration::from_secs(5))
            .await
            .expect("completion notification");
        assert!(msg2.title.contains("completed (exit_code=0)"));
        let (done_info, _) = tm.status(&task_id).expect("status");
        assert_eq!(done_info.state, TaskState::Completed { exit_code: 0 });
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn finished_output_keeps_stderr_distinct_and_handles_non_utf8() {
        let dir = tempfile::tempdir().expect("tempdir");
        let hub = MessageHub::new(dir.path().join("messages"));
        let tm = TaskManager::new(dir.path().join("tasks"), hub);

        let res = tm
            .spawn_or_run(
                "printf 'alpha\\377\\nomega\\n'; printf 'err_msg\\n' >&2",
                Some("utf8 and stderr"),
                dir.path(),
                Duration::from_secs(5),
                None,
                None,
                false,
                None,
                "coord",
            )
            .await
            .expect("run");

        let out = match res {
            SpawnCommandResult::Finished(o) => o,
            other => panic!("expected finished, got {other:?}"),
        };
        assert_eq!(out.exit_code, 0);
        assert!(out.stdout.contains("alpha"));
        assert!(out.stdout.contains("omega"));
        assert!(!out.stdout.contains("err_msg"));
        assert!(out.stderr.contains("err_msg"));
    }
}
