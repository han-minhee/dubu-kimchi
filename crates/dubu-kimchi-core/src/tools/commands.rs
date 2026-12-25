use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::context::sanitize::sanitize_untrusted_text;
use crate::path_util::display_path_slash;
use crate::sandbox::policy::ensure_within_worktree;
use crate::tools::search::fs_read;
use crate::tools::skills::{SkillCatalog, default_global_dir, parse_markdown_frontmatter};

const MAX_FILE_MENTIONS: usize = 8;
const MAX_MENTION_DEFAULT_LINES: usize = 120;
const MAX_MENTION_RANGE_LINES: usize = 200;
const MAX_MENTION_TOTAL_BYTES: usize = 24 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommandSource {
    Builtin,
    Repo,
    Global,
    Skill,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommandSpec {
    pub name: String,
    pub usage: String,
    pub description: String,
    pub source: CommandSource,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub template: Option<String>,
}

fn builtin(name: &str, usage: &str, description: &str) -> CommandSpec {
    CommandSpec {
        name: name.to_owned(),
        usage: usage.to_owned(),
        description: description.to_owned(),
        source: CommandSource::Builtin,
        phase: None,
        thinking_effort: None,
        template: None,
    }
}

/// Built-in slash command specifications shared by CLI, TUI, and Web UI surfaces.
#[must_use]
pub fn builtin_command_specs() -> Vec<CommandSpec> {
    vec![
        builtin("help", "/help", "Show available slash commands"),
        builtin("new", "/new", "Start a fresh session"),
        builtin(
            "status",
            "/status",
            "Show session phase, budget, and runtime status",
        ),
        builtin("plan", "/plan [prompt]", "Switch to PLAN phase"),
        builtin("exec", "/exec [prompt]", "Switch to EXEC phase"),
        builtin("stop", "/stop", "Interrupt the active run"),
        builtin("compact", "/compact", "Compact conversation context now"),
        builtin("undo", "/undo", "Undo the last checkpointed turn"),
        builtin("redo", "/redo", "Redo a previously undone turn"),
        builtin("fork", "/fork [turn]", "Fork the session into a new branch"),
        builtin("diff", "/diff", "Show current workspace diff"),
        builtin("export", "/export [path]", "Export the session transcript"),
        builtin(
            "thinking",
            "/thinking [level]",
            "Get or set thinking effort",
        ),
        builtin("mode", "/mode [permission]", "Get or set permission mode"),
        builtin(
            "research",
            "/research <query>",
            "Run a read-only research query",
        ),
        builtin("sessions", "/sessions", "List saved sessions"),
        builtin("resume", "/resume [session_id]", "Resume a saved session"),
        builtin("steps", "/steps", "Show current plan steps"),
        builtin("artifacts", "/artifacts", "List session artifacts"),
        builtin("tasks", "/tasks", "List background tasks"),
        builtin(
            "subagents",
            "/subagents",
            "List active and completed subagents",
        ),
        builtin(
            "swarm",
            "/swarm <task>",
            "Dispatch a coordinated swarm task",
        ),
        builtin("trace", "/trace", "Show trace and token usage summary"),
        builtin(
            "commands",
            "/commands",
            "List built-in, custom, and skill commands",
        ),
    ]
}

/// Discover built-in, global (`commands/**/*.md`), repo (`.dubu-kimchi/commands/**/*.md`),
/// and `/skill:<name>` slash commands.
#[must_use]
pub fn discover_commands(worktree: &Path, skills: &SkillCatalog) -> Vec<CommandSpec> {
    discover_commands_with_global_dir(worktree, default_global_dir().as_deref(), skills)
}

/// Deterministic command discovery accepting an explicit optional global config directory.
#[must_use]
pub fn discover_commands_with_global_dir(
    worktree: &Path,
    global_dir: Option<&Path>,
    skills: &SkillCatalog,
) -> Vec<CommandSpec> {
    let mut specs: BTreeMap<String, CommandSpec> = BTreeMap::new();
    for spec in builtin_command_specs() {
        specs.insert(spec.name.clone(), spec);
    }

    if let Some(gdir) = global_dir {
        let cmd_dir = gdir.join("commands");
        if cmd_dir.is_dir() {
            for spec in load_command_dir(&cmd_dir, CommandSource::Global) {
                specs.insert(spec.name.clone(), spec);
            }
        }
    }

    let repo_cmd_dir = worktree.join(".dubu-kimchi").join("commands");
    if repo_cmd_dir.is_dir() {
        for spec in load_command_dir(&repo_cmd_dir, CommandSource::Repo) {
            specs.insert(spec.name.clone(), spec);
        }
    }

    for entry in skills.index_entries() {
        let body = skills
            .get(&entry.name)
            .map(|s| s.body.clone())
            .unwrap_or_default();
        let name = format!("skill:{}", entry.name);
        specs.insert(
            name.clone(),
            CommandSpec {
                name: name.clone(),
                usage: format!("/{name} [args]"),
                description: entry.description,
                source: CommandSource::Skill,
                phase: None,
                thinking_effort: None,
                template: Some(body),
            },
        );
    }

    specs.into_values().collect()
}

fn load_command_dir(root: &Path, source: CommandSource) -> Vec<CommandSpec> {
    let mut files = Vec::new();
    collect_markdown_files(root, &mut files);
    files.sort();

    let mut out = Vec::new();
    for path in files {
        let Ok(rel) = path.strip_prefix(root) else {
            continue;
        };
        let rel_str = display_path_slash(rel);
        let Some(name) = rel_str
            .strip_suffix(".md")
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
        else {
            continue;
        };
        let Ok(raw) = std::fs::read_to_string(&path) else {
            continue;
        };
        let san = sanitize_untrusted_text(&raw);
        let (fields, body) = parse_markdown_frontmatter(&san.clean);
        let description = fields.get("description").cloned().unwrap_or_default();
        let phase = fields.get("phase").filter(|s| !s.is_empty()).cloned();
        let thinking_effort = fields
            .get("thinking_effort")
            .filter(|s| !s.is_empty())
            .cloned();
        out.push(CommandSpec {
            usage: format!("/{name} [args]"),
            name,
            description,
            source,
            phase,
            thinking_effort,
            template: Some(body),
        });
    }
    out
}

fn collect_markdown_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut items: Vec<PathBuf> = entries.filter_map(Result::ok).map(|e| e.path()).collect();
    items.sort();
    for p in items {
        if p.is_dir() {
            collect_markdown_files(&p, out);
        } else if p.is_file()
            && p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("md"))
        {
            out.push(p);
        }
    }
}

/// Expand `$ARGUMENTS` and `$1`..`$9` placeholders in a command template in a single pass.
#[must_use]
pub fn expand_command_template(spec: &CommandSpec, args: &str) -> String {
    let template = spec.template.as_deref().unwrap_or("");
    let trimmed_args = args.trim();
    let positional = split_command_args(trimmed_args);
    let bytes = template.as_bytes();
    let mut out = String::with_capacity(template.len() + trimmed_args.len());
    let mut saw_placeholder = false;
    let mut i = 0usize;

    while i < bytes.len() {
        if bytes[i] == b'$' {
            if template[i..].starts_with("$ARGUMENTS") {
                out.push_str(trimmed_args);
                saw_placeholder = true;
                i += "$ARGUMENTS".len();
                continue;
            }
            if i + 1 < bytes.len() && (b'1'..=b'9').contains(&bytes[i + 1]) {
                let next_is_ident = i + 2 < bytes.len()
                    && (bytes[i + 2].is_ascii_alphanumeric() || bytes[i + 2] == b'_');
                if !next_is_ident {
                    let idx = (bytes[i + 1] - b'1') as usize;
                    if let Some(val) = positional.get(idx) {
                        out.push_str(val);
                    }
                    saw_placeholder = true;
                    i += 2;
                    continue;
                }
            }
        }
        let ch = template[i..].chars().next().expect("valid utf8 boundary");
        out.push(ch);
        i += ch.len_utf8();
    }

    if !saw_placeholder && !trimmed_args.is_empty() {
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        out.push_str(trimmed_args);
    }
    out
}

fn split_command_args(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    let mut in_token = false;
    let mut chars = input.chars().peekable();

    while let Some(ch) = chars.next() {
        if let Some(q) = quote {
            if ch == '\\'
                && q == '"'
                && let Some(next) = chars.next()
            {
                current.push(next);
            } else if ch == q {
                quote = None;
            } else {
                current.push(ch);
            }
        } else if ch == '"' || ch == '\'' {
            quote = Some(ch);
            in_token = true;
        } else if ch.is_whitespace() {
            if in_token {
                out.push(std::mem::take(&mut current));
                in_token = false;
            }
        } else {
            current.push(ch);
            in_token = true;
        }
    }
    if in_token {
        out.push(current);
    }
    out
}

/// Resolve worktree-confined `@path`, `@path#L10-L40`, or `@path:10-40` mentions into
/// bounded, sanitized Hashline slices appended below `prompt`. Emails, missing files,
/// fenced code blocks, and any path traversal outside `worktree` are ignored.
#[must_use]
pub fn expand_file_mentions(worktree: &Path, prompt: &str) -> (String, Vec<String>) {
    let mut seen: HashSet<(String, usize, usize)> = HashSet::new();
    let mut sections: Vec<String> = Vec::new();
    let mut attached: Vec<String> = Vec::new();
    let mut total_bytes = 0usize;
    let mut open_fence: Option<usize> = None;

    for line in prompt.split_inclusive('\n') {
        if let Some(fence_len) = open_fence {
            if is_closing_fence(line, fence_len) {
                open_fence = None;
            }
            continue;
        }
        if let Some(fence_len) = opening_fence_len(line) {
            open_fence = Some(fence_len);
            continue;
        }

        let mut i = 0usize;
        while i < line.len() {
            if sections.len() >= MAX_FILE_MENTIONS || total_bytes >= MAX_MENTION_TOTAL_BYTES {
                break;
            }
            let ch = line[i..].chars().next().expect("valid utf8 boundary");
            if ch == '@' {
                let prev = line[..i].chars().next_back();
                if is_valid_mention_boundary(prev) {
                    let rest = &line[i + 1..];
                    let raw_len = rest
                        .find(|c: char| {
                            c.is_whitespace()
                                || matches!(
                                    c,
                                    ',' | ';' | ')' | ']' | '}' | '"' | '\'' | '`' | '?' | '!'
                                )
                        })
                        .unwrap_or(rest.len());
                    let token = rest[..raw_len].trim_end_matches(['.', ':']);
                    if let Some((path_part, req_start, req_end)) = parse_mention_token(token)
                        && let Ok(target) = ensure_within_worktree(worktree, Path::new(path_part))
                        && target.is_file()
                    {
                        let start = req_start.unwrap_or(1).max(1);
                        let end = match req_end {
                            Some(e) => e.max(start).min(start + MAX_MENTION_RANGE_LINES - 1),
                            None => start + MAX_MENTION_DEFAULT_LINES - 1,
                        };
                        if let Ok(res) = fs_read(worktree, path_part, Some(start), Some(end)) {
                            let key = (res.path.clone(), res.start_line, res.end_line);
                            if seen.insert(key) {
                                let mut block = String::new();
                                if res.start_line == 0 && res.end_line == 0 {
                                    let _ = writeln!(
                                        block,
                                        "### @{} (total={})",
                                        res.path, res.total_lines
                                    );
                                } else {
                                    let _ = writeln!(
                                        block,
                                        "### @{} (lines={}-{}, total={})",
                                        res.path, res.start_line, res.end_line, res.total_lines
                                    );
                                }
                                block.push_str(&res.content_hashline);
                                if !block.ends_with('\n') {
                                    block.push('\n');
                                }
                                if total_bytes + block.len() <= MAX_MENTION_TOTAL_BYTES {
                                    total_bytes += block.len();
                                    sections.push(block);
                                    if !attached.contains(&res.path) {
                                        attached.push(res.path);
                                    }
                                }
                            }
                        }
                    }
                    i += 1 + raw_len;
                    continue;
                }
            }
            i += ch.len_utf8();
        }
    }

    if sections.is_empty() {
        return (prompt.to_owned(), Vec::new());
    }

    let mut expanded = prompt.to_owned();
    if !expanded.ends_with('\n') {
        expanded.push('\n');
    }
    expanded.push_str("\n<attached_files>\n");
    expanded.push_str(&sections.join("\n"));
    expanded.push_str("</attached_files>");
    (expanded, attached)
}

fn is_valid_mention_boundary(prev: Option<char>) -> bool {
    match prev {
        None => true,
        Some(c) => c.is_whitespace() || matches!(c, '(' | '[' | '{' | '"' | '\'' | '`' | ',' | ';'),
    }
}

fn parse_mention_token(token: &str) -> Option<(&str, Option<usize>, Option<usize>)> {
    if token.is_empty() {
        return None;
    }
    if let Some((path, frag)) = token.split_once("#L") {
        if path.is_empty() {
            return None;
        }
        let (s, e) = parse_line_range(frag)?;
        return Some((path, Some(s), Some(e)));
    }
    if let Some((path, tail)) = token.rsplit_once(':')
        && !path.is_empty()
        && tail.chars().next().is_some_and(|c| c.is_ascii_digit())
        && let Some((s, e)) = parse_line_range(tail)
    {
        return Some((path, Some(s), Some(e)));
    }
    Some((token, None, None))
}

fn parse_line_range(raw: &str) -> Option<(usize, usize)> {
    let cleaned = raw.trim();
    if let Some((a, b)) = cleaned.split_once('-') {
        let start = a.strip_prefix('L').unwrap_or(a).parse::<usize>().ok()?;
        let end = b.strip_prefix('L').unwrap_or(b).parse::<usize>().ok()?;
        if start == 0 || end == 0 {
            return None;
        }
        Some((start, end.max(start)))
    } else {
        let line = cleaned
            .strip_prefix('L')
            .unwrap_or(cleaned)
            .parse::<usize>()
            .ok()?;
        if line == 0 {
            return None;
        }
        Some((line, line))
    }
}

fn opening_fence_len(line: &str) -> Option<usize> {
    let trimmed = trim_up_to_3_spaces(line);
    let ticks = trimmed.bytes().take_while(|&b| b == b'`').count();
    (ticks >= 3).then_some(ticks)
}

fn is_closing_fence(line: &str, min_ticks: usize) -> bool {
    let trimmed = trim_up_to_3_spaces(line);
    let ticks = trimmed.bytes().take_while(|&b| b == b'`').count();
    ticks >= min_ticks && trimmed[ticks..].trim().is_empty()
}

fn trim_up_to_3_spaces(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut n = 0usize;
    while n < 3 && n < bytes.len() && bytes[n] == b' ' {
        n += 1;
    }
    &s[n..]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovers_builtin_global_repo_and_skill_commands() {
        let global = tempfile::tempdir().expect("global tempdir");
        let wt = tempfile::tempdir().expect("wt tempdir");

        std::fs::create_dir_all(global.path().join("commands/team")).unwrap();
        std::fs::write(
            global.path().join("commands/team/review.md"),
            "---\ndescription: Global review\nphase: PLAN\n---\nGlobal $ARGUMENTS\n",
        )
        .unwrap();
        std::fs::write(
            global.path().join("commands/deploy.md"),
            "---\ndescription: Global deploy\nthinking_effort: high\n---\nDeploy $1\n",
        )
        .unwrap();

        std::fs::create_dir_all(wt.path().join(".dubu-kimchi/commands/team")).unwrap();
        std::fs::write(
            wt.path().join(".dubu-kimchi/commands/team/review.md"),
            "---\ndescription: Repo review\nphase: EXEC\n---\nReview $1: $ARGUMENTS\n",
        )
        .unwrap();
        std::fs::create_dir_all(wt.path().join(".dubu-kimchi/skills/lint")).unwrap();
        std::fs::write(
            wt.path().join(".dubu-kimchi/skills/lint/SKILL.md"),
            "---\nname: lint\ndescription: Run lint rules\n---\nLint $1\n",
        )
        .unwrap();

        let skills = SkillCatalog::discover_with_global_dir(wt.path(), Some(global.path()));
        let cmds = discover_commands_with_global_dir(wt.path(), Some(global.path()), &skills);

        let builtins = builtin_command_specs();
        assert_eq!(builtins.len(), 24);
        assert!(cmds.iter().any(|c| c.name == "commands"));

        let review = cmds.iter().find(|c| c.name == "team/review").unwrap();
        assert_eq!(review.source, CommandSource::Repo);
        assert_eq!(review.description, "Repo review");
        assert_eq!(review.phase.as_deref(), Some("EXEC"));

        let deploy = cmds.iter().find(|c| c.name == "deploy").unwrap();
        assert_eq!(deploy.source, CommandSource::Global);
        assert_eq!(deploy.thinking_effort.as_deref(), Some("high"));

        let skill_cmd = cmds.iter().find(|c| c.name == "skill:lint").unwrap();
        assert_eq!(skill_cmd.source, CommandSource::Skill);
        assert_eq!(skill_cmd.usage, "/skill:lint [args]");
    }

    #[test]
    fn expands_arguments_and_positional_placeholders_without_double_expansion() {
        let spec = CommandSpec {
            name: "review".to_owned(),
            usage: "/review [args]".to_owned(),
            description: String::new(),
            source: CommandSource::Repo,
            phase: None,
            thinking_effort: None,
            template: Some("First=$1 Second=$2 Missing=$3 All=$ARGUMENTS".to_owned()),
        };
        assert_eq!(
            expand_command_template(&spec, "$2 \"hello world\""),
            "First=$2 Second=hello world Missing= All=$2 \"hello world\""
        );
    }

    #[test]
    fn expands_file_mentions_and_rejects_traversal_and_emails() {
        let parent = tempfile::tempdir().expect("parent tempdir");
        let wt = parent.path().join("wt");
        std::fs::create_dir_all(wt.join("src")).unwrap();
        std::fs::write(parent.path().join("secret.txt"), "TOP_SECRET").unwrap();
        std::fs::write(wt.join("b.com"), "EMAIL_DOMAIN_BODY").unwrap();
        std::fs::write(wt.join("src/lib.rs"), "line1\nline2\nline3\nline4\nline5\n").unwrap();

        let prompt = "Mail a@b.com, check @src/lib.rs#L2-L4 and @src/lib.rs:5 plus @missing.rs and @../secret.txt";
        let (expanded, attached) = expand_file_mentions(&wt, prompt);
        assert_eq!(attached, vec!["src/lib.rs"]);
        assert!(expanded.contains("2:"));
        assert!(expanded.contains("| line2"));
        assert!(expanded.contains("| line4"));
        assert!(expanded.contains("| line5"));
        assert!(!expanded.contains("TOP_SECRET"));
        assert!(!expanded.contains("missing.rs\n"));
        assert!(!expanded.contains("EMAIL_DOMAIN_BODY"));
        assert!(!expanded.contains("### @b.com"));

        let no_hits = "Email dev@example.com about @nope.rs";
        let (same, empty) = expand_file_mentions(&wt, no_hits);
        assert_eq!(same, no_hits);
        assert!(empty.is_empty());
    }
}
