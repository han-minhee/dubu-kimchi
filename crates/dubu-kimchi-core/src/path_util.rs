use std::path::{Path, PathBuf};

/// Strip Windows verbatim prefix (`\\?\`) and normalize UNC/device path display.
#[must_use]
pub fn normalize_path(path: &Path) -> PathBuf {
    let raw = path.to_string_lossy();
    if let Some(stripped) = raw.strip_prefix(r"\\?\UNC\") {
        PathBuf::from(format!(r"\\{stripped}"))
    } else if let Some(stripped) = raw.strip_prefix(r"\\?\") {
        PathBuf::from(stripped)
    } else {
        path.to_path_buf()
    }
}

/// Format a path cleanly using forward slashes for cross-platform prompt & trace consistency.
#[must_use]
pub fn display_path_slash(path: &Path) -> String {
    normalize_path(path).to_string_lossy().replace('\\', "/")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_windows_verbatim_prefix() {
        let p = Path::new(r"\\?\C:\Users\dev\repo");
        assert_eq!(normalize_path(p), PathBuf::from(r"C:\Users\dev\repo"));
        assert_eq!(display_path_slash(p), "C:/Users/dev/repo");
    }

    #[test]
    fn preserves_regular_paths() {
        let p = Path::new("/tmp/worktree/src/main.rs");
        assert_eq!(
            normalize_path(p),
            PathBuf::from("/tmp/worktree/src/main.rs")
        );
    }
}
