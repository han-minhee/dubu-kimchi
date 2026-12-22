use std::path::Path;
use std::process::Stdio;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use tokio::process::{Child, Command};

use crate::path_util::display_path_slash;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommandOutput {
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
    pub timed_out: bool,
    pub duration_ms: u64,
    pub sandbox_backend: String,
}

#[cfg(windows)]
pub struct ProcessJobGuard(windows_sys::Win32::Foundation::HANDLE);

// SAFETY: Windows Job Object `HANDLE`s are kernel handles safe to send/share across threads.
#[cfg(windows)]
unsafe impl Send for ProcessJobGuard {}
// SAFETY: Operations on the job handle (`TerminateJobObject`, `CloseHandle` on drop) are thread-safe.
#[cfg(windows)]
unsafe impl Sync for ProcessJobGuard {}

#[cfg(windows)]
impl ProcessJobGuard {
    pub fn terminate_now(&self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` is a non-null Job Object handle owned by this guard until drop.
            unsafe {
                windows_sys::Win32::System::JobObjects::TerminateJobObject(self.0, 1);
            }
        }
    }
}

#[cfg(windows)]
impl Drop for ProcessJobGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` is a non-null Job Object handle owned exclusively by this guard.
            unsafe {
                windows_sys::Win32::System::JobObjects::TerminateJobObject(self.0, 1);
                windows_sys::Win32::Foundation::CloseHandle(self.0);
            }
        }
    }
}

#[cfg(not(windows))]
pub struct ProcessJobGuard;

#[cfg(not(windows))]
impl ProcessJobGuard {
    pub fn terminate_now(&self) {}
}

pub struct ManagedChild {
    pub child: Child,
    pub job_guard: Option<ProcessJobGuard>,
    pub sandbox_backend: String,
}

#[derive(Debug, Clone, Default)]
pub struct SandboxedRunner;

impl SandboxedRunner {
    #[must_use]
    pub fn new() -> Self {
        Self
    }

    pub async fn run_command(
        &self,
        cmd: &str,
        worktree: &Path,
        timeout: Duration,
        proxy_url: Option<&str>,
    ) -> Result<CommandOutput> {
        let started = Instant::now();
        let mut managed = spawn_managed_command(cmd, worktree, proxy_url, false).await?;

        let mut stdout_pipe = managed.child.stdout.take();
        let mut stderr_pipe = managed.child.stderr.take();
        let out_task = tokio::spawn(async move {
            let mut buf = Vec::new();
            if let Some(ref mut s) = stdout_pipe {
                let _ = tokio::io::AsyncReadExt::read_to_end(s, &mut buf).await;
            }
            buf
        });
        let err_task = tokio::spawn(async move {
            let mut buf = Vec::new();
            if let Some(ref mut s) = stderr_pipe {
                let _ = tokio::io::AsyncReadExt::read_to_end(s, &mut buf).await;
            }
            buf
        });

        let wait_res = tokio::time::timeout(timeout, managed.child.wait()).await;
        let (exit_code, timed_out) = match wait_res {
            Ok(Ok(status)) => (status.code().unwrap_or(-1), false),
            Ok(Err(e)) => return Err(e.into()),
            Err(_) => {
                managed.job_guard = None;
                let _ = managed.child.kill().await;
                (-1, true)
            }
        };

        let stdout_bytes = out_task.await.unwrap_or_default();
        let stderr_bytes = err_task.await.unwrap_or_default();

        Ok(CommandOutput {
            exit_code,
            stdout: String::from_utf8_lossy(&stdout_bytes).into_owned(),
            stderr: String::from_utf8_lossy(&stderr_bytes).into_owned(),
            timed_out,
            duration_ms: started.elapsed().as_millis() as u64,
            sandbox_backend: managed.sandbox_backend,
        })
    }
}

pub async fn spawn_managed_command(
    cmd: &str,
    worktree: &Path,
    proxy_url: Option<&str>,
    pipe_stdin: bool,
) -> Result<ManagedChild> {
    let stdin_cfg = || {
        if pipe_stdin {
            Stdio::piped()
        } else {
            Stdio::null()
        }
    };

    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
        use windows_sys::Win32::System::JobObjects::{
            AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_ACTIVE_PROCESS,
            JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
            JobObjectExtendedLimitInformation, SetInformationJobObject,
        };

        let mut command = Command::new("cmd");
        command
            .args(["/C", cmd])
            .current_dir(worktree)
            .stdin(stdin_cfg())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        apply_proxy_env(&mut command, proxy_url);

        let child = command
            .spawn()
            .with_context(|| format!("failed to spawn sandboxed cmd `{cmd}`"))?;

        let job_guard = if let Some(proc_handle) = child.raw_handle() {
            // SAFETY: Creating an unnamed default-security Job Object with null pointers is valid.
            let job = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
            if !job.is_null() {
                // SAFETY: `JOBOBJECT_EXTENDED_LIMIT_INFORMATION` is a plain-old-data Win32 struct.
                let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
                info.BasicLimitInformation.LimitFlags =
                    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_ACTIVE_PROCESS;
                info.BasicLimitInformation.ActiveProcessLimit = 64;
                // SAFETY: `job` is non-null and `info` has exact struct size for the call.
                let ok_set = unsafe {
                    SetInformationJobObject(
                        job,
                        JobObjectExtendedLimitInformation,
                        (&raw const info).cast(),
                        std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                    )
                };
                let ok_assign = if ok_set != 0 {
                    // SAFETY: `job` is a valid Job Object and `proc_handle` is a live child process handle.
                    unsafe { AssignProcessToJobObject(job, proc_handle as HANDLE) }
                } else {
                    0
                };
                if ok_assign == 0 {
                    // SAFETY: Assignment failed; close the unowned `job` handle once.
                    unsafe { CloseHandle(job) };
                    None
                } else {
                    Some(ProcessJobGuard(job))
                }
            } else {
                None
            }
        } else {
            None
        };

        Ok(ManagedChild {
            child,
            job_guard,
            sandbox_backend: "windows_job_object".to_owned(),
        })
    }

    #[cfg(target_os = "linux")]
    {
        if bwrap_usable().await {
            let args = build_linux_bwrap_args(cmd, worktree, proxy_url.is_some());
            let mut command = Command::new("bwrap");
            command
                .args(&args)
                .stdin(stdin_cfg())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            apply_proxy_env(&mut command, proxy_url);
            let child = command
                .spawn()
                .with_context(|| format!("failed to spawn bwrap `{cmd}`"))?;
            return Ok(ManagedChild {
                child,
                job_guard: None,
                sandbox_backend: "linux_bubblewrap".to_owned(),
            });
        }
        let mut command = Command::new("/bin/sh");
        command
            .args(["-c", cmd])
            .current_dir(worktree)
            .stdin(stdin_cfg())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        apply_proxy_env(&mut command, proxy_url);
        let child = command.spawn()?;
        Ok(ManagedChild {
            child,
            job_guard: None,
            sandbox_backend: "linux_unboxed_fallback".to_owned(),
        })
    }

    #[cfg(target_os = "macos")]
    {
        let profile = build_macos_seatbelt_profile(worktree, proxy_url.is_some());
        let mut command = Command::new("sandbox-exec");
        command
            .args(["-p", &profile, "/bin/sh", "-c", cmd])
            .current_dir(worktree)
            .stdin(stdin_cfg())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        apply_proxy_env(&mut command, proxy_url);
        let child = command.spawn()?;
        return Ok(ManagedChild {
            child,
            job_guard: None,
            sandbox_backend: "macos_seatbelt".to_owned(),
        });
    }

    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    {
        let mut command = Command::new("/bin/sh");
        command
            .args(["-c", cmd])
            .current_dir(worktree)
            .stdin(stdin_cfg())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        apply_proxy_env(&mut command, proxy_url);
        let child = command.spawn()?;
        Ok(ManagedChild {
            child,
            job_guard: None,
            sandbox_backend: "basic_scoped".to_owned(),
        })
    }
}

/// Build `bubblewrap` arguments for Linux isolation (`bwrap --unshare-all`, read-only `/`,
/// read-write bind restricted strictly to `worktree`, `--die-with-parent`, `--new-session`).
#[must_use]
pub fn build_linux_bwrap_args(
    cmd: &str,
    worktree: &Path,
    allow_loopback_proxy: bool,
) -> Vec<String> {
    let wt = display_path_slash(worktree);
    let mut args = vec![
        "--unshare-user".to_owned(),
        "--unshare-ipc".to_owned(),
        "--unshare-pid".to_owned(),
        "--unshare-uts".to_owned(),
        "--unshare-cgroup".to_owned(),
    ];
    if !allow_loopback_proxy {
        args.push("--unshare-net".to_owned());
    }
    args.extend([
        "--ro-bind".to_owned(),
        "/".to_owned(),
        "/".to_owned(),
        "--tmpfs".to_owned(),
        "/tmp".to_owned(),
        "--bind".to_owned(),
        wt.clone(),
        wt.clone(),
        "--proc".to_owned(),
        "/proc".to_owned(),
        "--dev".to_owned(),
        "/dev".to_owned(),
        "--chdir".to_owned(),
        wt,
        "--die-with-parent".to_owned(),
        "--new-session".to_owned(),
        "--".to_owned(),
        "/bin/sh".to_owned(),
        "-c".to_owned(),
        cmd.to_owned(),
    ]);
    args
}

/// Build macOS Seatbelt `.sb` profile restricting filesystem writes to `worktree` and `/tmp`
/// and permitting network only to the loopback egress proxy when configured.
#[must_use]
pub fn build_macos_seatbelt_profile(worktree: &Path, allow_loopback_proxy: bool) -> String {
    let wt = display_path_slash(worktree).replace('"', "");
    let net_rule = if allow_loopback_proxy {
        "(allow network-outbound (remote ip \"localhost:*\"))"
    } else {
        "(deny network*)"
    };
    format!(
        "(version 1)\n\
         (deny default)\n\
         (allow process-exec)\n\
         (allow process-fork)\n\
         (allow file-read*)\n\
         (allow file-write* (subpath \"{wt}\") (subpath \"/private/tmp\") (subpath \"/tmp\"))\n\
         {net_rule}\n"
    )
}

#[cfg(target_os = "linux")]
async fn bwrap_usable() -> bool {
    static USABLE: tokio::sync::OnceCell<bool> = tokio::sync::OnceCell::const_new();
    *USABLE
        .get_or_init(|| async {
            if !which_exists("bwrap").await {
                return false;
            }
            Command::new("bwrap")
                .args([
                    "--unshare-user",
                    "--unshare-ipc",
                    "--unshare-pid",
                    "--unshare-uts",
                    "--unshare-cgroup",
                    "--ro-bind",
                    "/",
                    "/",
                    "--tmpfs",
                    "/tmp",
                    "--proc",
                    "/proc",
                    "--dev",
                    "/dev",
                    "--",
                    "/bin/true",
                ])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .await
                .is_ok_and(|s| s.success())
        })
        .await
}

#[cfg(target_os = "linux")]
async fn which_exists(bin: &str) -> bool {
    Command::new("which")
        .arg(bin)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .await
        .is_ok_and(|s| s.success())
}

fn apply_proxy_env(command: &mut Command, proxy_url: Option<&str>) {
    if let Some(url) = proxy_url {
        command
            .env("HTTP_PROXY", url)
            .env("HTTPS_PROXY", url)
            .env("ALL_PROXY", url)
            .env("http_proxy", url)
            .env("https_proxy", url)
            .env("all_proxy", url);
    }
}
