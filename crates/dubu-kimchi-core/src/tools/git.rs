use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use tokio::process::Command;

use crate::path_util::normalize_path;

pub async fn git_output(worktree: &Path, args: &[&str]) -> Result<String> {
    let out = Command::new("git")
        .args(args)
        .current_dir(worktree)
        .output()
        .await
        .with_context(|| format!("failed to run git {:?}", args))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        bail!("git {:?} failed: {}", args, stderr.trim());
    }
    Ok(String::from_utf8_lossy(&out.stdout).to_string())
}

pub async fn git_status_lines(worktree: &Path) -> Result<Vec<String>> {
    let out = git_output(worktree, &["status", "--short"]).await?;
    Ok(out
        .lines()
        .map(str::trim_end)
        .filter(|l| !l.is_empty())
        .map(str::to_owned)
        .collect())
}

pub async fn git_branch(worktree: &Path) -> String {
    git_output(worktree, &["rev-parse", "--abbrev-ref", "HEAD"])
        .await
        .map_or_else(|_| "(no-git)".to_owned(), |s| s.trim().to_owned())
}

pub async fn git_repo_root(worktree: &Path) -> PathBuf {
    git_output(worktree, &["rev-parse", "--show-toplevel"])
        .await
        .map_or_else(
            |_| normalize_path(worktree),
            |s| normalize_path(Path::new(s.trim())),
        )
}

pub async fn git_diff(worktree: &Path, staged: bool) -> Result<String> {
    if staged {
        git_output(worktree, &["diff", "--staged"]).await
    } else {
        git_output(worktree, &["diff"]).await
    }
}

pub async fn git_log(worktree: &Path, limit: usize) -> Result<String> {
    let n = format!("-n{}", limit.clamp(1, 50));
    git_output(worktree, &["log", "--oneline", &n]).await
}

pub async fn create_worktree(
    repo_root: &Path,
    worktree_path: &Path,
    branch_name: &str,
    base_ref: &str,
) -> Result<()> {
    if let Some(parent) = worktree_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let wt_str = worktree_path.to_string_lossy().to_string();
    git_output(
        repo_root,
        &["worktree", "add", "-b", branch_name, &wt_str, base_ref],
    )
    .await?;
    Ok(())
}

pub async fn remove_worktree(repo_root: &Path, worktree_path: &Path) -> Result<()> {
    let wt_str = worktree_path.to_string_lossy().to_string();
    git_output(repo_root, &["worktree", "remove", "--force", &wt_str]).await?;
    Ok(())
}

pub(crate) async fn remove_clean_worktree(repo_root: &Path, worktree_path: &Path) -> Result<()> {
    let path = worktree_path.to_string_lossy();
    git_output(repo_root, &["worktree", "remove", "--", &path]).await?;
    Ok(())
}

pub async fn worktree_diff_stat(worktree: &Path) -> Result<String> {
    let diff_stat = git_output(worktree, &["diff", "--stat", "HEAD"]).await?;
    let status = git_output(worktree, &["status", "--short"]).await?;
    Ok(format!("{diff_stat}\n{status}").trim().to_owned())
}
