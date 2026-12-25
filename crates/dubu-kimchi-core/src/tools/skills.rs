use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::context::prefix::SkillIndexEntry;
use crate::context::sanitize::sanitize_untrusted_text;
use crate::path_util::normalize_path;
use crate::sandbox::policy::ensure_within_worktree;

#[derive(Debug, Clone)]
pub struct LoadedSkill {
    pub name: String,
    pub description: String,
    pub path: PathBuf,
    pub body: String,
}

#[derive(Debug, Clone, Default)]
pub struct SkillCatalog {
    skills: BTreeMap<String, LoadedSkill>,
    pub pinned_rules: String,
    pub sanitizer_findings: Vec<String>,
}

const RULE_FILES: [&str; 3] = ["AGENTS.md", "CLAUDE.md", "CONTEXT.md"];

/// Resolve `$XDG_CONFIG_HOME/dubu-kimchi` or `~/.config/dubu-kimchi` when present.
#[must_use]
pub(crate) fn default_global_dir() -> Option<PathBuf> {
    if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME")
        && !xdg.is_empty()
    {
        return Some(PathBuf::from(xdg).join("dubu-kimchi"));
    }
    if let Some(home) = std::env::var_os("HOME")
        && !home.is_empty()
    {
        return Some(PathBuf::from(home).join(".config").join("dubu-kimchi"));
    }
    #[cfg(windows)]
    if let Some(profile) = std::env::var_os("USERPROFILE")
        && !profile.is_empty()
    {
        return Some(PathBuf::from(profile).join(".config").join("dubu-kimchi"));
    }
    None
}

impl SkillCatalog {
    /// Discover global (`$XDG_CONFIG_HOME/dubu-kimchi` or `~/.config/dubu-kimchi`) and
    /// repository rule files (`AGENTS.override.md` taking precedence over `AGENTS.md`,
    /// `CLAUDE.md`, `CONTEXT.md` per directory) plus `SKILL.md` specifications under
    /// `.dubu-kimchi/skills/` and `.agents/skills/`, sanitizing all untrusted text.
    #[must_use]
    pub fn discover(worktree: &Path) -> Self {
        Self::discover_with_global_dir(worktree, default_global_dir().as_deref())
    }

    /// Deterministic discovery variant accepting an explicit optional global config directory.
    #[must_use]
    pub fn discover_with_global_dir(worktree: &Path, global_dir: Option<&Path>) -> Self {
        let mut catalog = Self::default();
        let mut rule_sections = Vec::new();

        if let Some(gdir) = global_dir
            && gdir.is_dir()
        {
            for (rule_path, body) in load_dir_rules(gdir, &mut catalog.sanitizer_findings) {
                let name = rule_path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("rules.md");
                rule_sections.push(format!("## global/{name}\n{body}"));
            }
            for rel_dir in ["skills", ".dubu-kimchi/skills", ".agents/skills"] {
                let dir = gdir.join(rel_dir);
                if dir.is_dir() {
                    catalog.scan_skill_dir(&dir);
                }
            }
        }

        for (rule_path, body) in load_dir_rules(worktree, &mut catalog.sanitizer_findings) {
            let name = rule_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("rules.md");
            rule_sections.push(format!("## {name}\n{body}"));
        }
        catalog.pinned_rules = rule_sections.join("\n\n");

        for rel_dir in [".dubu-kimchi/skills", ".agents/skills"] {
            let dir = worktree.join(rel_dir);
            if dir.is_dir() {
                catalog.scan_skill_dir(&dir);
            }
        }
        catalog
    }

    fn scan_skill_dir(&mut self, dir: &Path) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        let mut paths: Vec<PathBuf> = entries.filter_map(Result::ok).map(|e| e.path()).collect();
        paths.sort();
        for path in paths {
            let skill_file = if path.is_dir() {
                path.join("SKILL.md")
            } else if path.file_name().and_then(|n| n.to_str()) == Some("SKILL.md") {
                path
            } else {
                continue;
            };
            if !skill_file.is_file() {
                continue;
            }
            if let Ok(raw) = std::fs::read_to_string(&skill_file) {
                let san = sanitize_untrusted_text(&raw);
                self.sanitizer_findings.extend(san.findings);
                if let Some(skill) = parse_skill_markdown(&skill_file, &san.clean) {
                    self.skills.insert(skill.name.clone(), skill);
                }
            }
        }
    }

    #[must_use]
    pub fn index_entries(&self) -> Vec<SkillIndexEntry> {
        self.skills
            .values()
            .map(|s| SkillIndexEntry {
                name: s.name.clone(),
                description: s.description.clone(),
            })
            .collect()
    }

    #[must_use]
    pub fn get(&self, name: &str) -> Option<&LoadedSkill> {
        self.skills.get(name)
    }
}

/// Walk subdirectories strictly below `worktree` down to `target_path.parent()`, returning
/// sanitized rule files (`AGENTS.override.md` taking precedence over `AGENTS.md`, `CLAUDE.md`,
/// and `CONTEXT.md` per directory) for lazy per-epoch injection without touching `FrozenPrefix`.
#[must_use]
pub fn discover_subdir_rules(worktree: &Path, target_path: &Path) -> Vec<(PathBuf, String)> {
    let norm_root =
        normalize_path(&std::fs::canonicalize(worktree).unwrap_or_else(|_| worktree.to_path_buf()));
    let Ok(resolved_target) = ensure_within_worktree(&norm_root, target_path) else {
        return Vec::new();
    };
    let Some(parent) = resolved_target.parent() else {
        return Vec::new();
    };
    let Ok(rel_parent) = parent.strip_prefix(&norm_root) else {
        return Vec::new();
    };

    let mut out = Vec::new();
    let mut current = norm_root;
    let mut findings = Vec::new();
    for comp in rel_parent.components() {
        current.push(comp);
        for (rule_path, body) in load_dir_rules(&current, &mut findings) {
            out.push((rule_path, body));
        }
    }
    out
}

fn load_dir_rules(dir: &Path, findings: &mut Vec<String>) -> Vec<(PathBuf, String)> {
    let override_path = dir.join("AGENTS.override.md");
    if override_path.is_file()
        && let Ok(raw) = std::fs::read_to_string(&override_path)
    {
        let san = sanitize_untrusted_text(&raw);
        findings.extend(san.findings);
        let trimmed = san.clean.trim();
        if !trimmed.is_empty() {
            return vec![(override_path, trimmed.to_owned())];
        }
    }

    let mut rules = Vec::new();
    for filename in RULE_FILES {
        let p = dir.join(filename);
        if p.is_file()
            && let Ok(raw) = std::fs::read_to_string(&p)
        {
            let san = sanitize_untrusted_text(&raw);
            findings.extend(san.findings);
            let trimmed = san.clean.trim();
            if !trimmed.is_empty() {
                rules.push((p, trimmed.to_owned()));
            }
        }
    }
    rules
}

/// Split optional YAML frontmatter (`--- ... ---`) into key/value pairs and markdown body.
pub(crate) fn parse_markdown_frontmatter(content: &str) -> (BTreeMap<String, String>, String) {
    let trimmed = content.trim_start();
    if let Some(after_start) = trimmed.strip_prefix("---")
        && let Some(end_idx) = after_start.find("\n---")
    {
        let fm = &after_start[..end_idx];
        let body = after_start[end_idx + 4..].trim().to_owned();
        let mut fields = BTreeMap::new();
        for line in fm.lines() {
            if let Some((k, v)) = line.split_once(':') {
                let key = k.trim().to_owned();
                let val = v.trim().trim_matches('"').trim_matches('\'').to_owned();
                if !key.is_empty() {
                    fields.insert(key, val);
                }
            }
        }
        return (fields, body);
    }
    (BTreeMap::new(), content.trim().to_owned())
}

fn parse_skill_markdown(path: &Path, content: &str) -> Option<LoadedSkill> {
    let (fields, body) = parse_markdown_frontmatter(content);
    let name = fields.get("name")?.clone();
    Some(LoadedSkill {
        name,
        description: fields.get("description").cloned().unwrap_or_default(),
        path: path.to_path_buf(),
        body,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn global_and_repo_rules_respect_override_precedence_and_skills() {
        let global = tempfile::tempdir().expect("global tempdir");
        let wt = tempfile::tempdir().expect("wt tempdir");

        std::fs::write(global.path().join("AGENTS.md"), "global rule").unwrap();
        std::fs::create_dir_all(global.path().join("skills/shared")).unwrap();
        std::fs::write(
            global.path().join("skills/shared/SKILL.md"),
            "---\nname: shared\ndescription: global version\n---\nGlobal body\n",
        )
        .unwrap();
        std::fs::create_dir_all(global.path().join("skills/gonly")).unwrap();
        std::fs::write(
            global.path().join("skills/gonly/SKILL.md"),
            "---\nname: gonly\ndescription: global only\n---\nOnly global\n",
        )
        .unwrap();

        std::fs::write(wt.path().join("AGENTS.md"), "ignored root").unwrap();
        std::fs::write(wt.path().join("CLAUDE.md"), "ignored claude").unwrap();
        std::fs::write(wt.path().join("AGENTS.override.md"), "override root").unwrap();
        std::fs::create_dir_all(wt.path().join(".dubu-kimchi/skills/shared")).unwrap();
        std::fs::write(
            wt.path().join(".dubu-kimchi/skills/shared/SKILL.md"),
            "---\nname: shared\ndescription: repo version\n---\nRepo body\n",
        )
        .unwrap();

        let catalog = SkillCatalog::discover_with_global_dir(wt.path(), Some(global.path()));
        assert!(
            catalog
                .pinned_rules
                .contains("## global/AGENTS.md\nglobal rule")
        );
        assert!(
            catalog
                .pinned_rules
                .contains("## AGENTS.override.md\noverride root")
        );
        assert!(!catalog.pinned_rules.contains("ignored root"));
        assert!(!catalog.pinned_rules.contains("ignored claude"));
        assert_eq!(catalog.get("shared").unwrap().description, "repo version");
        assert_eq!(catalog.get("gonly").unwrap().description, "global only");
    }

    #[test]
    fn discover_subdir_rules_walks_strictly_below_worktree_with_override() {
        let wt = tempfile::tempdir().expect("wt tempdir");
        std::fs::write(wt.path().join("AGENTS.md"), "root rule").unwrap();
        let pkg = wt.path().join("crates/pkg");
        let sub = pkg.join("src/nested");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(pkg.join("AGENTS.md"), "pkg base").unwrap();
        std::fs::write(pkg.join("AGENTS.override.md"), "pkg override").unwrap();
        std::fs::write(sub.join("CLAUDE.md"), "nested \u{200B}claude").unwrap();

        let target = sub.join("lib.rs");
        let rules = discover_subdir_rules(wt.path(), &target);
        assert_eq!(rules.len(), 2);
        assert!(rules[0].0.ends_with("crates/pkg/AGENTS.override.md"));
        assert_eq!(rules[0].1, "pkg override");
        assert!(rules[1].0.ends_with("crates/pkg/src/nested/CLAUDE.md"));
        assert_eq!(rules[1].1, "nested claude");

        // Root-level file returns no subdir rules; escaping path returns empty.
        assert!(discover_subdir_rules(wt.path(), Path::new("README.md")).is_empty());
        assert!(discover_subdir_rules(wt.path(), Path::new("../outside.rs")).is_empty());
    }
}
