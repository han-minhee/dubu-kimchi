use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, LazyLock};

use anyhow::{Result, bail};
use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::config::PermissionMode;
use crate::path_util::{display_path_slash, normalize_path};
use crate::types::RiskTier;

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PermissionRulesConfig {
    pub allow: Vec<String>,
    pub ask: Vec<String>,
    pub deny: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionVerdict {
    Allow,
    Ask,
    Deny,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind", content = "pattern")]
pub enum ApprovalScope {
    #[default]
    Once,
    Session,
    PersistPattern(String),
}

#[derive(Debug, Clone)]
struct ParsedRule {
    tool: String,
    pattern: Option<String>,
    has_glob: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RuleMatchKind {
    ToolWide,
    Literal,
    Glob,
    Prefix,
}

impl ParsedRule {
    fn parse(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        if let Some(open) = trimmed.find('(')
            && trimmed.ends_with(')')
        {
            let tool = trimmed[..open].trim();
            if tool.is_empty() {
                return None;
            }
            let pattern = trimmed[open + 1..trimmed.len() - 1].trim().to_owned();
            let has_glob = pattern.contains(['*', '?']);
            return Some(Self {
                tool: tool.to_owned(),
                pattern: Some(pattern),
                has_glob,
            });
        }
        Some(Self {
            tool: trimmed.to_owned(),
            pattern: None,
            has_glob: false,
        })
    }

    fn match_kind(&self, tool_name: &str, subject: &str) -> Option<RuleMatchKind> {
        if self.tool != "*" && !self.tool.eq_ignore_ascii_case(tool_name) {
            return None;
        }
        let Some(ref pat) = self.pattern else {
            return Some(RuleMatchKind::ToolWide);
        };
        if subject == pat {
            return Some(RuleMatchKind::Literal);
        }
        if self.has_glob {
            return glob_match(pat, subject).then_some(RuleMatchKind::Glob);
        }
        is_boundary_prefix(subject, pat).then_some(RuleMatchKind::Prefix)
    }
}

fn is_boundary_prefix(subject: &str, prefix: &str) -> bool {
    if prefix.is_empty() {
        return false;
    }
    let Some(rest) = subject.strip_prefix(prefix) else {
        return false;
    };
    if rest.is_empty()
        || prefix.ends_with('/')
        || prefix.ends_with('\\')
        || prefix.ends_with(':')
        || prefix.ends_with(' ')
    {
        return true;
    }
    rest.starts_with(|c: char| c.is_ascii_whitespace() || c == '/' || c == '\\')
}

fn glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0usize;

    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_pi = Some(pi);
            star_ti = ti;
            pi += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }

    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn has_shell_metachar(cmd: &str) -> bool {
    cmd.contains('|')
        || cmd.contains("&&")
        || cmd.contains(';')
        || cmd.contains("$(")
        || cmd.contains('`')
        || cmd.contains('\n')
        || cmd.contains('\r')
}

fn format_permission_rule(tool_name: &str, pattern: &str) -> String {
    let tool = tool_name.trim();
    let pat = pattern.trim();
    if pat.is_empty() {
        tool.to_owned()
    } else {
        format!("{tool}({pat})")
    }
}

/// Evaluates granular `ToolName` and `ToolName(pattern)` permission rules with
/// strict `deny > ask > allow` precedence and a shell-metacharacter guard for
/// prefix-only `shell_exec` allow rules.
#[derive(Debug, Clone, Default)]
pub struct PermissionMatcher {
    allow: Vec<ParsedRule>,
    ask: Vec<ParsedRule>,
    deny: Vec<ParsedRule>,
}

impl PermissionMatcher {
    #[must_use]
    pub fn from_config(cfg: &PermissionRulesConfig) -> Self {
        Self {
            allow: cfg
                .allow
                .iter()
                .filter_map(|r| ParsedRule::parse(r))
                .collect(),
            ask: cfg
                .ask
                .iter()
                .filter_map(|r| ParsedRule::parse(r))
                .collect(),
            deny: cfg
                .deny
                .iter()
                .filter_map(|r| ParsedRule::parse(r))
                .collect(),
        }
    }

    #[must_use]
    pub fn evaluate(&self, tool_name: &str, subject: &str) -> Option<PermissionVerdict> {
        if self
            .deny
            .iter()
            .any(|rule| rule.match_kind(tool_name, subject).is_some())
        {
            return Some(PermissionVerdict::Deny);
        }
        if self
            .ask
            .iter()
            .any(|rule| rule.match_kind(tool_name, subject).is_some())
        {
            return Some(PermissionVerdict::Ask);
        }
        let is_shell_chaining =
            tool_name.eq_ignore_ascii_case("shell_exec") && has_shell_metachar(subject);
        if self
            .allow
            .iter()
            .any(|rule| match rule.match_kind(tool_name, subject) {
                Some(RuleMatchKind::Prefix) if is_shell_chaining => false,
                Some(_) => true,
                None => false,
            })
        {
            return Some(PermissionVerdict::Allow);
        }
        None
    }
}

/// Combines base config rules, gitignored worktree-local persisted rules
/// (`<worktree>/.dubu-kimchi/permissions.local.toml`), and ephemeral session grants.
#[derive(Debug, Clone)]
pub struct PermissionStore {
    local_path: PathBuf,
    base: PermissionRulesConfig,
    local: PermissionRulesConfig,
    session_allow: Vec<String>,
    matcher: PermissionMatcher,
}

impl PermissionStore {
    #[must_use]
    pub fn load(worktree: &Path, base: &PermissionRulesConfig) -> Self {
        let local_path = worktree.join(".dubu-kimchi").join("permissions.local.toml");
        let local = std::fs::read_to_string(&local_path)
            .ok()
            .and_then(|raw| toml::from_str::<PermissionRulesConfig>(&raw).ok())
            .unwrap_or_default();
        let mut store = Self {
            local_path,
            base: base.clone(),
            local,
            session_allow: Vec::new(),
            matcher: PermissionMatcher::default(),
        };
        store.rebuild_matcher();
        store
    }

    #[must_use]
    pub fn evaluate(&self, tool_name: &str, subject: &str) -> Option<PermissionVerdict> {
        self.matcher.evaluate(tool_name, subject)
    }

    pub fn allow_session(&mut self, tool_name: &str, pattern: &str) {
        let rule = format_permission_rule(tool_name, pattern);
        if !rule.is_empty() && !self.session_allow.contains(&rule) {
            self.session_allow.push(rule);
            self.rebuild_matcher();
        }
    }

    pub fn persist_allow(&mut self, tool_name: &str, pattern: &str) -> Result<()> {
        let rule = format_permission_rule(tool_name, pattern);
        if rule.is_empty() {
            bail!("cannot persist empty permission rule");
        }
        if self.local.allow.contains(&rule) {
            return Ok(());
        }
        let mut updated = self.local.clone();
        updated.allow.push(rule);

        if let Some(parent) = self.local_path.parent() {
            std::fs::create_dir_all(parent)?;
            let serialized = toml::to_string_pretty(&updated)?;
            let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
            std::io::Write::write_all(&mut tmp, serialized.as_bytes())?;
            tmp.as_file().sync_all()?;
            tmp.persist(&self.local_path)
                .map_err(|e| anyhow::anyhow!("failed to persist permission store: {}", e.error))?;
        }
        self.local = updated;
        self.rebuild_matcher();
        Ok(())
    }

    fn rebuild_matcher(&mut self) {
        let mut merged = PermissionRulesConfig {
            allow: Vec::with_capacity(
                self.base.allow.len() + self.local.allow.len() + self.session_allow.len(),
            ),
            ask: Vec::with_capacity(self.base.ask.len() + self.local.ask.len()),
            deny: Vec::with_capacity(self.base.deny.len() + self.local.deny.len()),
        };
        merged.deny.extend(self.base.deny.iter().cloned());
        merged.deny.extend(self.local.deny.iter().cloned());
        merged.ask.extend(self.base.ask.iter().cloned());
        merged.ask.extend(self.local.ask.iter().cloned());
        merged.allow.extend(self.base.allow.iter().cloned());
        merged.allow.extend(self.local.allow.iter().cloned());
        merged.allow.extend(self.session_allow.iter().cloned());
        self.matcher = PermissionMatcher::from_config(&merged);
    }
}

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
        (
            r"\brm\s+(?:[^;&|\n]*\s)?(?:-[a-z]*[rf]|--recursive|--force)\b",
            "recursive/force rm deletion",
        ),
        (r"\brmdir\s+/[sq]", "Windows rmdir /s or /q wipe"),
        (r"\bdel\s+/[sqf]", "Windows del /s /q /f wipe"),
        (
            r"remove-item\b.*-recurse",
            "PowerShell recursive Remove-Item",
        ),
        (r"\bfind\b[^;&|\n]*\s-delete\b", "destructive find -delete"),
        (r"\bsudo\b", "privileged sudo invocation"),
        (r"\bformat\s+[a-z]:", "disk format command"),
        (r"\bmkfs\b", "filesystem format command"),
        (r"\bdd\s+if=", "raw disk dd write"),
        (r"\bgit\s+reset\s+--hard", "destructive git reset --hard"),
        (r"\bgit\s+clean\s+-[a-z]*f", "destructive git clean -f"),
        (
            r"\bgit\s+push\s+(?:[^;&|\n]*\s)?(?:--force(?:-with-lease)?|-[a-z]*f\b)",
            "force git push",
        ),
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
    Regex::new(r#"(?:^|[\s"'=])(/(?:etc|usr|var|root|home|opt|bin|sbin)/[^\s"']*)"#).expect("valid")
});

fn path_within_prefix(candidate_lower: &str, root_lower: &str) -> bool {
    if root_lower == "/" {
        return candidate_lower.starts_with('/');
    }
    let root = root_lower.trim_end_matches('/');
    if root.is_empty() {
        return false;
    }
    match candidate_lower.strip_prefix(root) {
        Some("") => true,
        Some(rest) => rest.starts_with('/'),
        None => false,
    }
}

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
        if !path_within_prefix(&found, &norm_wt_lower) {
            reasons.push(format!("references path outside worktree: {}", &cap[1]));
        }
    }
    for cap in UNIX_ABS_RX.captures_iter(cmd) {
        let found = &cap[1];
        if !path_within_prefix(&found.to_ascii_lowercase(), &norm_wt_lower) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn permission_matcher_precedence_and_patterns() {
        let cfg = PermissionRulesConfig {
            allow: vec![
                "fs_read".to_owned(),
                "fs_edit(src/*.rs)".to_owned(),
                "shell_exec(cargo test)".to_owned(),
                "shell_exec(git status)".to_owned(),
            ],
            ask: vec![
                "fs_edit(src/secret.rs)".to_owned(),
                "shell_exec(cargo test --ignored)".to_owned(),
            ],
            deny: vec![
                "fs_edit(src/blocked.rs)".to_owned(),
                "shell_exec(rm -rf)".to_owned(),
                "fs_read(.env*)".to_owned(),
            ],
        };
        let matcher = PermissionMatcher::from_config(&cfg);

        assert_eq!(
            matcher.evaluate("fs_read", "src/lib.rs"),
            Some(PermissionVerdict::Allow)
        );
        // deny > allow
        assert_eq!(
            matcher.evaluate("fs_read", ".env.local"),
            Some(PermissionVerdict::Deny)
        );
        assert_eq!(
            matcher.evaluate("fs_edit", "src/main.rs"),
            Some(PermissionVerdict::Allow)
        );
        // ask > allow
        assert_eq!(
            matcher.evaluate("fs_edit", "src/secret.rs"),
            Some(PermissionVerdict::Ask)
        );
        // deny > allow
        assert_eq!(
            matcher.evaluate("fs_edit", "src/blocked.rs"),
            Some(PermissionVerdict::Deny)
        );
        assert_eq!(
            matcher.evaluate("shell_exec", "cargo test --lib"),
            Some(PermissionVerdict::Allow)
        );
        assert_eq!(
            matcher.evaluate("shell_exec", "cargo test --ignored"),
            Some(PermissionVerdict::Ask)
        );
        // Prefix boundary: `cargo tester` must not match `cargo test`
        assert_eq!(matcher.evaluate("shell_exec", "cargo tester"), None);
        assert_eq!(
            matcher.evaluate("shell_exec", "rm -rf /tmp/x"),
            Some(PermissionVerdict::Deny)
        );
        assert_eq!(matcher.evaluate("unknown_tool", "anything"), None);
    }

    #[test]
    fn permission_matcher_blocks_shell_chaining_on_prefix_allow() {
        let cfg = PermissionRulesConfig {
            allow: vec![
                "shell_exec(cargo test)".to_owned(),
                "shell_exec(echo ok; echo fine)".to_owned(),
                "shell_exec(printf * | wc -c)".to_owned(),
            ],
            ask: Vec::new(),
            deny: Vec::new(),
        };
        let matcher = PermissionMatcher::from_config(&cfg);

        for chained in [
            "cargo test | cat",
            "cargo test && whoami",
            "cargo test || whoami",
            "cargo test; rm -rf /",
            "cargo test $(id)",
            "cargo test `id`",
            "cargo test\nwhoami",
        ] {
            assert_eq!(
                matcher.evaluate("shell_exec", chained),
                None,
                "prefix allow must not auto-allow chained command `{chained}`"
            );
        }

        // Literal and glob full matches are still permitted.
        assert_eq!(
            matcher.evaluate("shell_exec", "echo ok; echo fine"),
            Some(PermissionVerdict::Allow)
        );
        assert_eq!(
            matcher.evaluate("shell_exec", "printf hello | wc -c"),
            Some(PermissionVerdict::Allow)
        );
    }

    #[test]
    fn permission_store_persists_atomically_and_respects_base_deny() {
        let dir = tempdir().expect("tempdir");
        let base = PermissionRulesConfig {
            deny: vec!["shell_exec(sudo)".to_owned()],
            ..Default::default()
        };
        let mut store = PermissionStore::load(dir.path(), &base);

        store.allow_session("shell_exec", "cargo check");
        assert_eq!(
            store.evaluate("shell_exec", "cargo check --all-targets"),
            Some(PermissionVerdict::Allow)
        );
        // Session grant cannot override base deny.
        store.allow_session("shell_exec", "sudo ls");
        assert_eq!(
            store.evaluate("shell_exec", "sudo ls"),
            Some(PermissionVerdict::Deny)
        );

        store
            .persist_allow("shell_exec", "cargo test")
            .expect("persist allow");
        // Idempotent duplicate persist.
        store
            .persist_allow("shell_exec", "cargo test")
            .expect("persist duplicate");

        let reloaded = PermissionStore::load(dir.path(), &base);
        assert_eq!(
            reloaded.evaluate("shell_exec", "cargo test --lib"),
            Some(PermissionVerdict::Allow)
        );
        // Session-only grant does not survive reload.
        assert_eq!(reloaded.evaluate("shell_exec", "cargo check"), None);
        assert_eq!(
            reloaded.evaluate("shell_exec", "sudo ls"),
            Some(PermissionVerdict::Deny)
        );

        let raw = std::fs::read_to_string(
            dir.path()
                .join(".dubu-kimchi")
                .join("permissions.local.toml"),
        )
        .expect("read local store");
        let parsed: PermissionRulesConfig = toml::from_str(&raw).expect("parse toml");
        assert_eq!(parsed.allow, vec!["shell_exec(cargo test)".to_owned()]);
    }

    #[test]
    fn approval_scope_serde_roundtrip() {
        assert_eq!(
            serde_json::to_string(&ApprovalScope::Once).expect("ser"),
            r#"{"kind":"once"}"#
        );
        assert_eq!(
            serde_json::to_string(&ApprovalScope::Session).expect("ser"),
            r#"{"kind":"session"}"#
        );
        let pat = ApprovalScope::PersistPattern("cargo test".to_owned());
        let json = serde_json::to_string(&pat).expect("ser");
        assert_eq!(json, r#"{"kind":"persist_pattern","pattern":"cargo test"}"#);
        assert_eq!(
            serde_json::from_str::<ApprovalScope>(&json).expect("de"),
            pat
        );
    }

    #[test]
    fn classify_shell_command_catches_prefix_collisions_and_flags() {
        let wt = Path::new("/home/user/wt");

        assert_eq!(
            classify_shell_command("cat /home/user/wt/src/lib.rs", wt).tier,
            RiskTier::Tier2ScopedWrite
        );
        assert_eq!(
            classify_shell_command("cat /home/user/wt-evil/secret.txt", wt).tier,
            RiskTier::Tier3Privileged
        );
        assert_eq!(
            classify_shell_command(r#"cat "/etc/passwd""#, wt).tier,
            RiskTier::Tier3Privileged
        );
        assert_eq!(
            classify_shell_command("git push origin main -f", wt).tier,
            RiskTier::Tier3Privileged
        );
        assert_eq!(
            classify_shell_command("git push -f", wt).tier,
            RiskTier::Tier3Privileged
        );
        assert_eq!(
            classify_shell_command("git push origin feature-fix", wt).tier,
            RiskTier::Tier2ScopedWrite
        );
        assert_eq!(
            classify_shell_command("rm -r -f build", wt).tier,
            RiskTier::Tier3Privileged
        );
        assert_eq!(
            classify_shell_command("rm -f -r build", wt).tier,
            RiskTier::Tier3Privileged
        );
        assert_eq!(
            classify_shell_command("rm build -r -f", wt).tier,
            RiskTier::Tier3Privileged
        );
        assert_eq!(
            classify_shell_command("find . -name '*.log' -delete", wt).tier,
            RiskTier::Tier3Privileged
        );
        assert_eq!(
            classify_shell_command("sudo cargo test", wt).tier,
            RiskTier::Tier3Privileged
        );
        assert_eq!(
            classify_shell_command("rm foo.txt && echo -f", wt).tier,
            RiskTier::Tier2ScopedWrite
        );
    }
}
