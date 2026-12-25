use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tempfile::NamedTempFile;

use crate::runtime::messaging::now_ms;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RewindMode {
    FilesOnly,
    ChatOnly,
    Both,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum FileState {
    Present {
        sha256: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mode: Option<u32>,
    },
    Absent,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointEntry {
    pub id: usize,
    pub turn_index: usize,
    pub label: String,
    pub created_ms: u128,
    pub files: BTreeMap<String, FileState>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct CheckpointIndex {
    #[serde(default)]
    next_id: usize,
    #[serde(default)]
    entries: Vec<CheckpointEntry>,
    #[serde(default)]
    redo_stack: Vec<CheckpointEntry>,
}

/// Pure-Rust content-addressed pre-edit file checkpoint store under `<session_dir>/checkpoints/`.
/// Stores immutable file blobs in `blobs/<sha256>` and metadata in `index.json` without touching Git.
pub struct CheckpointStore {
    dir: PathBuf,
    blobs_dir: PathBuf,
    index_path: PathBuf,
    next_id: usize,
    entries: Vec<CheckpointEntry>,
    redo_stack: Vec<CheckpointEntry>,
}

impl CheckpointStore {
    #[must_use]
    pub fn load_or_new(session_dir: &Path) -> Self {
        let dir = session_dir.join("checkpoints");
        let blobs_dir = dir.join("blobs");
        let index_path = dir.join("index.json");
        let _ = std::fs::create_dir_all(&blobs_dir);

        let index: CheckpointIndex = if index_path.is_file() {
            std::fs::read_to_string(&index_path)
                .ok()
                .and_then(|raw| serde_json::from_str(&raw).ok())
                .unwrap_or_default()
        } else {
            CheckpointIndex::default()
        };

        let next_id = index
            .next_id
            .max(index.entries.iter().map(|e| e.id + 1).max().unwrap_or(0));

        Self {
            dir,
            blobs_dir,
            index_path,
            next_id,
            entries: index.entries,
            redo_stack: index.redo_stack,
        }
    }

    pub fn begin_turn(&mut self, turn_index: usize, label: &str) -> usize {
        let id = self.next_id;
        self.next_id += 1;
        self.redo_stack.clear();
        self.entries.push(CheckpointEntry {
            id,
            turn_index,
            label: label.to_owned(),
            created_ms: now_ms(),
            files: BTreeMap::new(),
        });
        let _ = self.save_index();
        id
    }

    /// Record the pre-edit state of `rel_path` in the current checkpoint turn.
    /// Only the first observed state per path per checkpoint entry is stored so rewinding
    /// restores the file to its state before the turn began.
    pub fn record_pre_edit(&mut self, worktree: &Path, rel_path: &str) -> Result<()> {
        let (norm_rel, full_path) = resolve_safe_rel_path(worktree, rel_path)?;
        if self.entries.is_empty() {
            let _ = self.begin_turn(0, "implicit");
        }
        if self
            .entries
            .last()
            .is_some_and(|e| e.files.contains_key(&norm_rel))
        {
            return Ok(());
        }

        let state = self.snapshot_file(&full_path)?;
        if let Some(last) = self.entries.last_mut() {
            last.files.insert(norm_rel, state);
        }
        self.save_index()?;
        Ok(())
    }

    #[must_use]
    pub fn list(&self) -> &[CheckpointEntry] {
        &self.entries
    }

    /// Restore workspace files to the pre-edit state recorded at `target_id`,
    /// pushing the current disk state onto the redo stack before mutating files.
    pub fn rewind_files(&mut self, worktree: &Path, target_id: usize) -> Result<Vec<String>> {
        let Some(pos) = self.entries.iter().position(|e| e.id == target_id) else {
            bail!("unknown checkpoint id {target_id}");
        };

        let mut target_states: BTreeMap<String, FileState> = BTreeMap::new();
        for entry in &self.entries[pos..] {
            for (rel, state) in &entry.files {
                target_states
                    .entry(rel.clone())
                    .or_insert_with(|| state.clone());
            }
        }

        let mut resolved: Vec<(String, PathBuf, FileState)> =
            Vec::with_capacity(target_states.len());
        let mut current_states: BTreeMap<String, FileState> = BTreeMap::new();
        for (rel, state) in target_states {
            let (norm, full) = resolve_safe_rel_path(worktree, &rel)?;
            let current = self.snapshot_file(&full)?;
            current_states.insert(norm.clone(), current);
            resolved.push((norm, full, state));
        }

        let mut restored = Vec::with_capacity(resolved.len());
        for (norm, full, state) in resolved {
            self.restore_file(&full, &state)?;
            restored.push(norm);
        }

        let target_entry = &self.entries[pos];
        self.redo_stack.push(CheckpointEntry {
            id: target_entry.id,
            turn_index: target_entry.turn_index,
            label: format!("redo:{}", target_entry.label),
            created_ms: now_ms(),
            files: current_states,
        });
        self.save_index()?;
        Ok(restored)
    }

    /// Re-apply the most recently rewound file state from the redo stack.
    pub fn redo_files(&mut self, worktree: &Path) -> Result<Vec<String>> {
        let Some(redo_entry) = self.redo_stack.last() else {
            bail!("nothing to redo");
        };

        let mut resolved: Vec<(String, PathBuf, FileState)> =
            Vec::with_capacity(redo_entry.files.len());
        for (rel, state) in &redo_entry.files {
            let (norm, full) = resolve_safe_rel_path(worktree, rel)?;
            resolved.push((norm, full, state.clone()));
        }

        let mut restored = Vec::with_capacity(resolved.len());
        for (norm, full, state) in resolved {
            self.restore_file(&full, &state)?;
            restored.push(norm);
        }

        self.redo_stack.pop();
        self.save_index()?;
        Ok(restored)
    }

    fn snapshot_file(&self, full_path: &Path) -> Result<FileState> {
        let meta = match std::fs::symlink_metadata(full_path) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(FileState::Absent),
            Err(e) => {
                return Err(e).with_context(|| format!("failed to stat {}", full_path.display()));
            }
        };
        if meta.file_type().is_dir() {
            bail!("cannot checkpoint directory {}", full_path.display());
        }
        let bytes = std::fs::read(full_path)
            .with_context(|| format!("failed to read {}", full_path.display()))?;
        let sha256 = sha256_bytes(&bytes);
        self.write_blob(&sha256, &bytes)?;

        #[cfg(unix)]
        let mode = {
            use std::os::unix::fs::PermissionsExt;
            Some(meta.permissions().mode() & 0o7777)
        };
        #[cfg(not(unix))]
        let mode = None;

        Ok(FileState::Present { sha256, mode })
    }

    fn write_blob(&self, sha256: &str, bytes: &[u8]) -> Result<()> {
        validate_sha256_hex(sha256)?;
        std::fs::create_dir_all(&self.blobs_dir)?;
        let blob_path = self.blobs_dir.join(sha256);
        if blob_path.exists() {
            return Ok(());
        }
        let mut tmp = NamedTempFile::new_in(&self.blobs_dir)?;
        tmp.write_all(bytes)?;
        tmp.flush()?;
        tmp.persist(&blob_path).map_err(|e| e.error)?;
        Ok(())
    }

    fn restore_file(&self, full_path: &Path, state: &FileState) -> Result<()> {
        match state {
            FileState::Absent => {
                match std::fs::symlink_metadata(full_path) {
                    Ok(_) => {
                        std::fs::remove_file(full_path)
                            .with_context(|| format!("failed to remove {}", full_path.display()))?;
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => {
                        return Err(e)
                            .with_context(|| format!("failed to stat {}", full_path.display()));
                    }
                }
                Ok(())
            }
            FileState::Present { sha256, mode } => {
                validate_sha256_hex(sha256)?;
                let blob_path = self.blobs_dir.join(sha256);
                let bytes = std::fs::read(&blob_path)
                    .with_context(|| format!("missing checkpoint blob {sha256}"))?;
                let parent = full_path
                    .parent()
                    .context("checkpoint target path has no parent directory")?;
                std::fs::create_dir_all(parent)?;

                let mut tmp = NamedTempFile::new_in(parent)?;
                tmp.write_all(&bytes)?;
                tmp.flush()?;
                #[cfg(unix)]
                if let Some(m) = mode {
                    use std::os::unix::fs::PermissionsExt;
                    tmp.as_file()
                        .set_permissions(std::fs::Permissions::from_mode(*m))?;
                }
                #[cfg(not(unix))]
                let _ = mode;
                tmp.persist(full_path).map_err(|e| e.error)?;
                Ok(())
            }
        }
    }

    fn save_index(&self) -> Result<()> {
        std::fs::create_dir_all(&self.dir)?;
        let index = CheckpointIndex {
            next_id: self.next_id,
            entries: self.entries.clone(),
            redo_stack: self.redo_stack.clone(),
        };
        let bytes = serde_json::to_vec_pretty(&index)?;
        let mut tmp = NamedTempFile::new_in(&self.dir)?;
        tmp.write_all(&bytes)?;
        tmp.flush()?;
        tmp.persist(&self.index_path).map_err(|e| e.error)?;
        Ok(())
    }
}

fn sha256_bytes(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

fn validate_sha256_hex(sha: &str) -> Result<()> {
    if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!("invalid checkpoint blob sha256 `{sha}`");
    }
    Ok(())
}

fn resolve_safe_rel_path(worktree: &Path, rel_path: &str) -> Result<(String, PathBuf)> {
    if rel_path.is_empty() || rel_path.contains('\0') {
        bail!("invalid checkpoint path `{rel_path}`");
    }
    let slash = rel_path.replace('\\', "/");
    let bytes = slash.as_bytes();
    let has_drive_prefix = bytes.len() >= 2 && bytes[1] == b':' && bytes[0].is_ascii_alphabetic();
    if slash.starts_with('/') || Path::new(rel_path).is_absolute() || has_drive_prefix {
        bail!("checkpoint path must be relative to worktree: `{rel_path}`");
    }

    let mut parts: Vec<&str> = Vec::new();
    for seg in slash.split('/') {
        match seg {
            "" | "." => {}
            ".." => bail!("checkpoint path escapes worktree: `{rel_path}`"),
            other => parts.push(other),
        }
    }
    if parts.is_empty() {
        bail!("invalid empty checkpoint path `{rel_path}`");
    }

    let norm = parts.join("/");
    let mut full = worktree.to_path_buf();
    for seg in &parts {
        full.push(seg);
    }

    let canon_wt = std::fs::canonicalize(worktree).unwrap_or_else(|_| worktree.to_path_buf());
    let mut ancestor = full.as_path();
    while !ancestor.exists() {
        match ancestor.parent() {
            Some(p) => ancestor = p,
            None => break,
        }
    }
    if ancestor.exists() {
        let canon_ancestor = std::fs::canonicalize(ancestor)
            .with_context(|| format!("failed to canonicalize {}", ancestor.display()))?;
        if !canon_ancestor.starts_with(&canon_wt) {
            bail!("checkpoint path resolves outside worktree: `{rel_path}`");
        }
    }
    if let Ok(meta) = std::fs::symlink_metadata(&full)
        && meta.file_type().is_symlink()
        && let Ok(canon_target) = std::fs::canonicalize(&full)
        && !canon_target.starts_with(&canon_wt)
    {
        bail!("checkpoint symlink resolves outside worktree: `{rel_path}`");
    }

    Ok((norm, full))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn rollback_create_modify_delete_and_redo() {
        let dir = tempdir().expect("tempdir");
        let worktree = dir.path().join("wt");
        let session = dir.path().join("session");
        std::fs::create_dir_all(worktree.join("sub")).expect("mkdir");
        std::fs::write(worktree.join("modify.txt"), "v1").expect("write modify");
        std::fs::write(worktree.join("delete.txt"), "keep me").expect("write delete");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(
                worktree.join("modify.txt"),
                std::fs::Permissions::from_mode(0o751),
            )
            .expect("chmod");
        }

        let mut store = CheckpointStore::load_or_new(&session);
        let cp0 = store.begin_turn(0, "turn 0");
        store
            .record_pre_edit(&worktree, "sub/create.txt")
            .expect("record create");
        store
            .record_pre_edit(&worktree, "modify.txt")
            .expect("record modify");
        store
            .record_pre_edit(&worktree, "delete.txt")
            .expect("record delete");

        // Apply mutations; a second record_pre_edit in the same turn must keep the original snapshot.
        std::fs::write(worktree.join("sub/create.txt"), "created").expect("create");
        std::fs::write(worktree.join("modify.txt"), "v2").expect("modify");
        store
            .record_pre_edit(&worktree, "modify.txt")
            .expect("second record ignored");
        std::fs::write(worktree.join("modify.txt"), "v3").expect("modify again");
        std::fs::remove_file(worktree.join("delete.txt")).expect("delete");

        // Reload store from disk to verify persistence before rewind.
        let mut reloaded = CheckpointStore::load_or_new(&session);
        assert_eq!(reloaded.list().len(), 1);
        assert_eq!(reloaded.list()[0].id, cp0);

        let rewound = reloaded.rewind_files(&worktree, cp0).expect("rewind");
        assert_eq!(rewound, vec!["delete.txt", "modify.txt", "sub/create.txt"]);
        assert!(!worktree.join("sub/create.txt").exists());
        assert_eq!(
            std::fs::read_to_string(worktree.join("modify.txt")).expect("read"),
            "v1"
        );
        assert_eq!(
            std::fs::read_to_string(worktree.join("delete.txt")).expect("read"),
            "keep me"
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(worktree.join("modify.txt"))
                .expect("meta")
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o751);
        }

        // Reload again to confirm redo stack persisted across reload.
        let mut reloaded_redo = CheckpointStore::load_or_new(&session);
        let redone = reloaded_redo.redo_files(&worktree).expect("redo");
        assert_eq!(redone, vec!["delete.txt", "modify.txt", "sub/create.txt"]);
        assert_eq!(
            std::fs::read_to_string(worktree.join("sub/create.txt")).expect("read"),
            "created"
        );
        assert_eq!(
            std::fs::read_to_string(worktree.join("modify.txt")).expect("read"),
            "v3"
        );
        assert!(!worktree.join("delete.txt").exists());
    }

    #[test]
    fn multi_turn_rewind_and_path_traversal_rejection() {
        let dir = tempdir().expect("tempdir");
        let worktree = dir.path().join("wt");
        let session = dir.path().join("session");
        std::fs::create_dir_all(&worktree).expect("mkdir");
        std::fs::write(worktree.join("a.txt"), "v0").expect("write");

        let mut store = CheckpointStore::load_or_new(&session);
        assert!(store.record_pre_edit(&worktree, "../escape.txt").is_err());
        assert!(store.record_pre_edit(&worktree, "/etc/passwd").is_err());
        assert!(store.record_pre_edit(&worktree, "a\\..\\b.txt").is_err());
        assert!(store.record_pre_edit(&worktree, "bad\0name").is_err());
        assert!(
            store
                .record_pre_edit(&worktree, "C:/Windows/win.ini")
                .is_err()
        );

        let cp0 = store.begin_turn(0, "t0");
        store.record_pre_edit(&worktree, "a.txt").expect("r0");
        std::fs::write(worktree.join("a.txt"), "v1").expect("w1");

        let cp1 = store.begin_turn(1, "t1");
        store.record_pre_edit(&worktree, "a.txt").expect("r1");
        std::fs::write(worktree.join("a.txt"), "v2").expect("w2");

        store.rewind_files(&worktree, cp1).expect("rewind t1");
        assert_eq!(
            std::fs::read_to_string(worktree.join("a.txt")).expect("read"),
            "v1"
        );
        store.rewind_files(&worktree, cp0).expect("rewind t0");
        assert_eq!(
            std::fs::read_to_string(worktree.join("a.txt")).expect("read"),
            "v0"
        );
        store.redo_files(&worktree).expect("redo to v1");
        assert_eq!(
            std::fs::read_to_string(worktree.join("a.txt")).expect("read"),
            "v1"
        );
        store.redo_files(&worktree).expect("redo to v2");
        assert_eq!(
            std::fs::read_to_string(worktree.join("a.txt")).expect("read"),
            "v2"
        );
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlink_escaping_worktree() {
        let dir = tempdir().expect("tempdir");
        let worktree = dir.path().join("wt");
        let outside = dir.path().join("outside");
        let session = dir.path().join("session");
        std::fs::create_dir_all(&worktree).expect("wt");
        std::fs::create_dir_all(&outside).expect("outside");
        std::os::unix::fs::symlink(&outside, worktree.join("link")).expect("symlink");

        let mut store = CheckpointStore::load_or_new(&session);
        assert!(store.record_pre_edit(&worktree, "link/secret.txt").is_err());
    }
}
