use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::context::prefix::SkillIndexEntry;
use crate::context::sanitize::sanitize_untrusted_text;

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

impl SkillCatalog {
    /// Discover repository rule files (`AGENTS.md`, `CLAUDE.md`, `CONTEXT.md`) and `SKILL.md`
    /// specifications under `.dubu-kimchi/skills/` and `.agents/skills/`, sanitizing all untrusted text.
    #[must_use]
    pub fn discover(worktree: &Path) -> Self {
        let mut catalog = Self::default();
        let mut rule_sections = Vec::new();

        for filename in ["AGENTS.md", "CLAUDE.md", "CONTEXT.md"] {
            let p = worktree.join(filename);
            if p.is_file()
                && let Ok(raw) = std::fs::read_to_string(&p)
            {
                let san = sanitize_untrusted_text(&raw);
                catalog.sanitizer_findings.extend(san.findings);
                if !san.clean.trim().is_empty() {
                    rule_sections.push(format!("## {filename}\n{}", san.clean.trim()));
                }
            }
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
        for entry in entries.filter_map(Result::ok) {
            let path = entry.path();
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

fn parse_skill_markdown(path: &Path, content: &str) -> Option<LoadedSkill> {
    let trimmed = content.trim_start();
    if let Some(after_start) = trimmed.strip_prefix("---")
        && let Some(end_idx) = after_start.find("\n---")
    {
        let fm = &after_start[..end_idx];
        let body = after_start[end_idx + 4..].trim().to_owned();
        let mut name = None;
        let mut description = None;
        for line in fm.lines() {
            if let Some((k, v)) = line.split_once(':') {
                let key = k.trim();
                let val = v.trim().trim_matches('"').trim_matches('\'').to_owned();
                if key == "name" {
                    name = Some(val);
                } else if key == "description" {
                    description = Some(val);
                }
            }
        }
        if let Some(name) = name {
            return Some(LoadedSkill {
                name,
                description: description.unwrap_or_default(),
                path: path.to_path_buf(),
                body,
            });
        }
    }
    None
}
