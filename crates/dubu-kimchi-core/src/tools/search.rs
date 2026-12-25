use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use anyhow::{Context, Result};
use regex::Regex;
use serde::{Deserialize, Serialize};
use tokio::process::Command;

use crate::context::sanitize::sanitize_untrusted_text;
use crate::llm::canonical::sha256_hex;
use crate::path_util::display_path_slash;
use crate::sandbox::policy::ensure_within_worktree;
use crate::tools::hashline::format_hashline_slice;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadResult {
    pub path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub total_lines: usize,
    pub file_sha256: String,
    pub sanitized_findings: Vec<String>,
    pub content_hashline: String,
}

const MAX_FS_READ_BYTES: u64 = 4 * 1024 * 1024;

pub fn fs_read(
    worktree: &Path,
    rel_path: &str,
    start_line: Option<usize>,
    end_line: Option<usize>,
) -> Result<ReadResult> {
    let target = ensure_within_worktree(worktree, Path::new(rel_path))?;
    let meta = std::fs::metadata(&target)
        .with_context(|| format!("failed to stat {}", target.display()))?;
    if meta.len() > MAX_FS_READ_BYTES {
        anyhow::bail!(
            "{rel_path} is {} bytes (exceeds {MAX_FS_READ_BYTES}-byte safety limit); use `fs_grep` or shell slicing to inspect it",
            meta.len()
        );
    }
    let raw = match std::fs::read_to_string(&target) {
        Ok(text) => text,
        Err(err) => {
            if let Some(mime) = crate::llm::vision::sniff_image_mime(&target) {
                anyhow::bail!(
                    "{rel_path} is a {mime} image; use `fs_read_image` to inspect it visually"
                );
            }
            return Err(err).with_context(|| format!("failed to read {}", target.display()));
        }
    };
    let sanitized = sanitize_untrusted_text(&raw);
    let file_sha256 = sha256_hex(&sanitized.clean);
    let total_lines = sanitized.clean.lines().count().max(1);
    let requested_start = start_line.unwrap_or(1).max(1);
    let (start, end, content_hashline) = if requested_start > total_lines {
        (
            0,
            0,
            format!(
                "(empty slice: requested start_line {requested_start} exceeds total_lines {total_lines})\n"
            ),
        )
    } else {
        let end = end_line
            .unwrap_or(requested_start + 89)
            .min(total_lines)
            .max(requested_start);
        (
            requested_start,
            end,
            format_hashline_slice(&sanitized.clean, requested_start, end),
        )
    };

    let rel_display = target
        .strip_prefix(worktree)
        .map_or_else(|_| display_path_slash(&target), display_path_slash);

    Ok(ReadResult {
        path: rel_display,
        start_line: start,
        end_line: end,
        total_lines,
        file_sha256,
        sanitized_findings: sanitized.findings,
        content_hashline,
    })
}

pub fn fs_glob(worktree: &Path, pattern: &str, max_results: usize) -> Result<Vec<String>> {
    if max_results == 0 {
        return Ok(Vec::new());
    }
    let regex = glob_to_regex(pattern)?;
    let mut out = Vec::new();
    let _ = walk_files(worktree, worktree, &mut |rel| {
        if regex.is_match(rel) {
            out.push(rel.to_owned());
            if out.len() >= max_results {
                return false;
            }
        }
        true
    })?;
    out.sort();
    Ok(out)
}

/// List workspace files using the standard ignore filter (`.git`, `.dubu-kimchi`, `target`,
/// `node_modules`, `.bare`), optionally filtered by case-insensitive substring `query`.
pub fn list_workspace_files(
    worktree: &Path,
    query: Option<&str>,
    limit: usize,
) -> Result<Vec<String>> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let needle = query
        .map(str::trim)
        .filter(|q| !q.is_empty())
        .map(str::to_ascii_lowercase);
    let mut files = Vec::new();
    let _ = walk_files(worktree, worktree, &mut |rel| {
        if let Some(ref q) = needle {
            if rel.to_ascii_lowercase().contains(q) {
                files.push(rel.to_owned());
            }
        } else {
            files.push(rel.to_owned());
        }
        true
    })?;
    if let Some(ref q) = needle {
        files.sort_by(|a, b| {
            let a_base = a
                .rsplit('/')
                .next()
                .unwrap_or(a)
                .to_ascii_lowercase()
                .contains(q);
            let b_base = b
                .rsplit('/')
                .next()
                .unwrap_or(b)
                .to_ascii_lowercase()
                .contains(q);
            b_base
                .cmp(&a_base)
                .then_with(|| a.len().cmp(&b.len()))
                .then_with(|| a.cmp(b))
        });
    } else {
        files.sort();
    }
    files.truncate(limit);
    Ok(files)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GrepMatch {
    pub path: String,
    pub line_number: usize,
    pub line_text: String,
}

pub async fn fs_grep(
    worktree: &Path,
    pattern: &str,
    glob_filter: Option<&str>,
    max_matches: usize,
) -> Result<Vec<GrepMatch>> {
    // Prefer ripgrep (`rg --json`) when installed, falling back to pure-Rust regex walker.
    if let Ok(matches) = run_ripgrep(worktree, pattern, glob_filter, max_matches).await {
        return Ok(matches);
    }

    let re = Regex::new(pattern).with_context(|| format!("invalid regex pattern `{pattern}`"))?;
    let glob_re = glob_filter.map(glob_to_regex).transpose()?;
    let mut matches = Vec::new();

    let mut files = Vec::new();
    let _ = walk_files(worktree, worktree, &mut |rel| {
        if glob_re.as_ref().is_none_or(|g| g.is_match(rel)) {
            files.push(rel.to_owned());
        }
        true
    })?;
    files.sort();

    for rel in files {
        if matches.len() >= max_matches {
            break;
        }
        let abs = worktree.join(&rel);
        let Ok(raw) = std::fs::read_to_string(&abs) else {
            continue;
        };
        for (idx, line) in raw.lines().enumerate() {
            if re.is_match(line) {
                let clean = sanitize_untrusted_text(line).clean;
                matches.push(GrepMatch {
                    path: rel.clone(),
                    line_number: idx + 1,
                    line_text: clean.chars().take(240).collect(),
                });
                if matches.len() >= max_matches {
                    break;
                }
            }
        }
    }

    Ok(matches)
}

async fn run_ripgrep(
    worktree: &Path,
    pattern: &str,
    glob_filter: Option<&str>,
    max_matches: usize,
) -> Result<Vec<GrepMatch>> {
    let mut cmd = Command::new("rg");
    cmd.stdin(Stdio::null())
        .kill_on_drop(true)
        .arg("--json")
        .arg("--max-count")
        .arg("50")
        .current_dir(worktree);

    // If `glob_filter` names an existing relative file/dir (no wildcards), pass it directly
    // as the target path; otherwise search `.` with explicit exclusions + `--glob` so `rg`
    // never attempts to read from piped stdin.
    let explicit_target = glob_filter.filter(|&g| {
        !g.contains('*')
            && !g.contains('?')
            && ensure_within_worktree(worktree, Path::new(g)).is_ok()
    });
    if explicit_target.is_none() {
        for excl in ["!.git/**", "!target/**", "!.dubu-kimchi/**", "!.bare/**"] {
            cmd.arg("--glob").arg(excl);
        }
        if let Some(g) = glob_filter {
            cmd.arg("--glob").arg(g);
        }
    }
    cmd.arg("--").arg(pattern);
    if let Some(target) = explicit_target {
        cmd.arg(target);
    } else {
        cmd.arg(".");
    }

    let output = tokio::time::timeout(Duration::from_secs(15), cmd.output())
        .await
        .context("rg timed out after 15s")??;
    if !output.status.success() && output.status.code() != Some(1) {
        anyhow::bail!("rg failed with status {}", output.status);
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut matches = Vec::new();
    for line in stdout.lines() {
        if matches.len() >= max_matches {
            break;
        }
        let Ok(val) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        if val.get("type").and_then(|v| v.as_str()) != Some("match") {
            continue;
        }
        let data = &val["data"];
        let raw_path = data["path"]["text"].as_str().unwrap_or_default();
        let path = raw_path
            .strip_prefix("./")
            .or_else(|| raw_path.strip_prefix(".\\"))
            .unwrap_or(raw_path)
            .replace('\\', "/");
        let line_number = data["line_number"].as_u64().unwrap_or(0) as usize;
        let line_text = data["lines"]["text"]
            .as_str()
            .unwrap_or_default()
            .trim_end_matches(&['\r', '\n'][..])
            .to_owned();
        let clean = sanitize_untrusted_text(&line_text).clean;
        matches.push(GrepMatch {
            path,
            line_number,
            line_text: clean,
        });
    }
    Ok(matches)
}

fn walk_files(root: &Path, dir: &Path, on_file: &mut impl FnMut(&str) -> bool) -> Result<bool> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Ok(true);
    };
    let mut items: Vec<(PathBuf, std::fs::FileType)> = Vec::new();
    for entry in entries.filter_map(Result::ok) {
        if let Ok(ft) = entry.file_type() {
            items.push((entry.path(), ft));
        }
    }
    items.sort_by(|a, b| a.0.cmp(&b.0));

    for (p, ft) in items {
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        if matches!(
            name,
            ".git" | ".dubu-kimchi" | "target" | "node_modules" | ".bare"
        ) {
            continue;
        }
        if ft.is_dir() {
            if !walk_files(root, &p, on_file)? {
                return Ok(false);
            }
        } else if ft.is_file()
            && let Ok(rel) = p.strip_prefix(root)
            && !on_file(&display_path_slash(rel))
        {
            return Ok(false);
        }
    }
    Ok(true)
}

fn glob_to_regex(pattern: &str) -> Result<Regex> {
    let pat = pattern.replace('\\', "/");
    let mut rx = String::from("^");
    let chars: Vec<char> = pat.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '*' {
            if i + 1 < chars.len() && chars[i + 1] == '*' {
                if i + 2 < chars.len() && chars[i + 2] == '/' {
                    rx.push_str("(?:.*/)?");
                    i += 3;
                    continue;
                }
                rx.push_str(".*");
                i += 2;
                continue;
            }
            rx.push_str("[^/]*");
        } else if chars[i] == '?' {
            rx.push_str("[^/]");
        } else {
            rx.push_str(&regex::escape(&chars[i].to_string()));
        }
        i += 1;
    }
    rx.push('$');
    Ok(Regex::new(&rx)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn fs_grep_with_explicit_relative_file_glob_completes_quickly() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::create_dir_all(dir.path().join("src")).unwrap();
        std::fs::write(
            dir.path().join("src/lib.rs"),
            "pub fn est_matrix_bytes() {}\n#[cfg(test)]\nmod tests {}\n",
        )
        .unwrap();

        let hits = fs_grep(
            dir.path(),
            r"fn est_matrix_bytes|mod tests",
            Some("src/lib.rs"),
            20,
        )
        .await
        .expect("fs_grep");
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].path, "src/lib.rs");
    }

    #[test]
    fn fs_read_clamps_out_of_range_and_guards_max_bytes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let small = dir.path().join("small.txt");
        std::fs::write(&small, "a\nb\nc\n").unwrap();

        let res = fs_read(dir.path(), "small.txt", Some(500), Some(100)).expect("fs_read");
        assert_eq!(res.start_line, 0);
        assert_eq!(res.end_line, 0);
        assert_eq!(res.total_lines, 3);
        assert!(res.content_hashline.contains("empty slice"));
        assert!(res.content_hashline.contains("500"));

        let huge = dir.path().join("huge.bin");
        let f = std::fs::File::create(&huge).unwrap();
        f.set_len(MAX_FS_READ_BYTES + 1).unwrap();
        let err = fs_read(dir.path(), "huge.bin", None, None).unwrap_err();
        assert!(err.to_string().contains("safety limit"));
    }

    #[test]
    fn list_workspace_files_filters_ignored_dirs_and_matches_query() {
        let dir = tempfile::tempdir().expect("tempdir");
        for rel in [
            "src/lib.rs",
            "src/commands.rs",
            "docs/commands.md",
            ".git/config",
            "target/debug/app",
            ".dubu-kimchi/state.json",
            "node_modules/pkg/index.js",
        ] {
            let p = dir.path().join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, "x").unwrap();
        }

        let all = list_workspace_files(dir.path(), None, 50).expect("list all");
        assert_eq!(
            all,
            vec!["docs/commands.md", "src/commands.rs", "src/lib.rs"]
        );

        let filtered = list_workspace_files(dir.path(), Some("COMMAND"), 1).expect("filtered");
        assert_eq!(filtered, vec!["src/commands.rs"]);
    }
}
