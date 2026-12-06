use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, LazyLock};

use anyhow::{Result, bail};
use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::config::PermissionMode;
use crate::path_util::{display_path_slash, normalize_path};
use crate::types::RiskTier;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommandRisk {
    pub tier: RiskTier,
    pub reasons: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApprovalRequest {
    pub tool_name: String,
    pub tier: RiskTier,
    pub summary: String,
    pub reasons: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApprovalDecision {
    Allow,
    Deny,
}

#[allow(async_fn_in_trait)]
pub trait ApprovalHandler: Send + Sync {
    fn decide(
        &self,
        req: ApprovalRequest,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ApprovalDecision> + Send + '_>>;
}

pub struct AutoPolicyApprover {
    pub mode: PermissionMode,
    pub interactive_prompt: bool,
}

impl ApprovalHandler for AutoPolicyApprover {
    fn decide(
        &self,
        req: ApprovalRequest,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ApprovalDecision> + Send + '_>> {
        Box::pin(async move {
            match req.tier {
                RiskTier::Tier1ReadOnly => ApprovalDecision::Allow,
                RiskTier::Tier2ScopedWrite => match self.mode {
                    PermissionMode::Safe => {
                        if self.interactive_prompt {
                            prompt_stdin(&req)
                        } else {
                            ApprovalDecision::Deny
                        }
                    }
                    PermissionMode::Workspace | PermissionMode::HeadlessDenyTier3 => {
                        ApprovalDecision::Allow
                    }
                },
                RiskTier::Tier3Privileged => match self.mode {
                    PermissionMode::HeadlessDenyTier3 => ApprovalDecision::Deny,
                    PermissionMode::Safe | PermissionMode::Workspace => {
                        if self.interactive_prompt {
                            prompt_stdin(&req)
                        } else {
                            ApprovalDecision::Deny
                        }
                    }
                },
            }
        })
    }
}

fn prompt_stdin(req: &ApprovalRequest) -> ApprovalDecision {
    use std::io::{BufRead, Write};
    eprintln!(
        "\n[APPROVAL REQUIRED - {:?}] tool={} | {}",
        req.tier, req.tool_name, req.summary
    );
    if !req.reasons.is_empty() {
        eprintln!("  reasons: {}", req.reasons.join("; "));
    }
    eprint!("  Allow? [y/N]: ");
    let _ = std::io::stderr().flush();
    let mut line = String::new();
    let stdin = std::io::stdin();
    if stdin.lock().read_line(&mut line).is_ok() {
        let trimmed = line.trim().to_ascii_lowercase();
        if trimmed == "y" || trimmed == "yes" {
            return ApprovalDecision::Allow;
        }
    }
    ApprovalDecision::Deny
}

pub struct StaticTestApprover {
    pub allow_tier3: bool,
}

impl ApprovalHandler for StaticTestApprover {
    fn decide(
        &self,
        req: ApprovalRequest,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ApprovalDecision> + Send + '_>> {
        let allow = self.allow_tier3 || req.tier != RiskTier::Tier3Privileged;
        Box::pin(async move {
            if allow {
                ApprovalDecision::Allow
            } else {
                ApprovalDecision::Deny
            }
        })
    }
}

pub type SharedApprover = Arc<dyn ApprovalHandler>;

/// Resolve `candidate` relative to `worktree` and verify that neither lexical traversal
/// nor symlink resolution escapes `worktree`. Supports non-existent target files by
/// canonicalizing the nearest existing ancestor.
pub fn ensure_within_worktree(worktree: &Path, candidate: &Path) -> Result<PathBuf> {
    let norm_root =
        normalize_path(&std::fs::canonicalize(worktree).unwrap_or_else(|_| worktree.to_path_buf()));

    let combined = if candidate.is_absolute() {
        normalize_path(candidate)
    } else {
        norm_root.join(candidate)
    };

    let mut existing_ancestor = combined.clone();
    let mut tail_parts: Vec<std::ffi::OsString> = Vec::new();
    while !existing_ancestor.exists() {
        if let Some(name) = existing_ancestor.file_name() {
            tail_parts.push(name.to_os_string());
            if !existing_ancestor.pop() {
                break;
            }
        } else {
            break;
        }
    }

    let resolved_base = if existing_ancestor.exists() {
        normalize_path(&std::fs::canonicalize(&existing_ancestor)?)
    } else {
        norm_root.clone()
    };

    let mut resolved = resolved_base;
    for part in tail_parts.into_iter().rev() {
        let p = Path::new(&part);
        for comp in p.components() {
            if matches!(comp, Component::ParentDir) {
                bail!("path traversal `..` is not permitted outside worktree");
            }
        }
        resolved.push(part);
    }

    if !resolved.starts_with(&norm_root) {
        bail!(
            "path `{}` escapes active worktree `{}`",
            display_path_slash(&resolved),
            display_path_slash(&norm_root)
        );
    }
    Ok(resolved)
}

static DESTRUCTIVE_PATTERNS: LazyLock<Vec<(Regex, &'static str)>> = LazyLock::new(|| {
    let specs: &[(&str, &str)] = &[
        (r"\brm\s+-[a-z]*[rf]", "recursive/force rm deletion"),
        (r"\brmdir\s+/[sq]", "Windows rmdir /s or /q wipe"),
        (r"\bdel\s+/[sqf]", "Windows del /s /q /f wipe"),
        (
            r"remove-item\b.*-recurse",
            "PowerShell recursive Remove-Item",
        ),
        (r"\bformat\s+[a-z]:", "disk format command"),
        (r"\bmkfs\b", "filesystem format command"),
        (r"\bdd\s+if=", "raw disk dd write"),
        (r"\bgit\s+reset\s+--hard", "destructive git reset --hard"),
        (r"\bgit\s+clean\s+-[a-z]*f", "destructive git clean -f"),
        (r"\bgit\s+push\s+.*--force", "force git push"),
    ];
    specs
        .iter()
        .map(|(pat, msg)| (Regex::new(pat).expect("valid pattern"), *msg))
        .collect()
});

static NETWORK_RX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b(curl|wget|invoke-webrequest|iwr|ssh|scp|nc|ncat)\b").expect("valid")
});

static DRIVE_RX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"(?i)([a-z]:[/\\][^\s"']+)"#).expect("valid"));

static UNIX_ABS_RX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?:^|\s)(/(?:etc|usr|var|root|home|opt|bin|sbin)/[^\s"']*)"#).expect("valid")
});

/// Classify shell commands for 3-tier permission gating.
#[must_use]
pub fn classify_shell_command(cmd: &str, worktree: &Path) -> CommandRisk {
    let lower = cmd.to_ascii_lowercase();
    let mut reasons = Vec::new();

    for (rx, msg) in DESTRUCTIVE_PATTERNS.iter() {
        if rx.is_match(&lower) {
            reasons.push((*msg).to_owned());
        }
    }

    if NETWORK_RX.is_match(&lower) {
        reasons.push("outbound network utility invocation".to_owned());
    }

    if cmd.contains("..\\") || cmd.contains("../") {
        reasons.push("relative parent directory traversal in shell command".to_owned());
    }

    // Detect explicit Windows drive paths or Unix system paths outside the worktree.
    let norm_wt_lower = display_path_slash(worktree).to_ascii_lowercase();
    for cap in DRIVE_RX.captures_iter(cmd) {
        let found = cap[1].replace('\\', "/").to_ascii_lowercase();
        if !found.starts_with(&norm_wt_lower) {
            reasons.push(format!("references path outside worktree: {}", &cap[1]));
        }
    }
    for cap in UNIX_ABS_RX.captures_iter(cmd) {
        let found = &cap[1];
        if !found.to_ascii_lowercase().starts_with(&norm_wt_lower) {
            reasons.push(format!("references system path outside worktree: {found}"));
        }
    }

    if !reasons.is_empty() {
        return CommandRisk {
            tier: RiskTier::Tier3Privileged,
            reasons,
        };
    }

    CommandRisk {
        tier: RiskTier::Tier2ScopedWrite,
        reasons: Vec::new(),
    }
}
