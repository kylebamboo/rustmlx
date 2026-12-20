//! A scratch file or directory under `$TMPDIR` that is deleted when it goes out of scope, so a
//! test leaves nothing behind whether it passes or panics (unwinding runs `Drop`). The one temp
//! guard of the workspace's tests: integration tests, unit tests and the other crates include
//! this file with `#[path]`.
//!
//! Every guard owns a fresh directory `$TMPDIR/<prefix>-<pid>-<n>` (`n` counts guards in the
//! process) holding its path `<name>`, and removes that whole directory: the path keeps the
//! file name a test asked for, anything written next to it goes too, and two guards never share
//! (or delete) each other's files, however tests run in parallel.
#![allow(dead_code, clippy::unwrap_used)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Debug)]
pub struct TmpPath {
    path: PathBuf,
    /// What `Drop` removes: the guard's own directory, or the path itself ([`TmpPath::named`]).
    owned: PathBuf,
}

/// The same guard under the name the MoE fixtures use.
pub type TmpDir = TmpPath;

impl TmpPath {
    /// `$TMPDIR/<prefix>-<pid>-<n>/<name>`: the directory is created, `name` is not.
    pub fn new(prefix: &str, name: &str) -> Self {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let owned = std::env::temp_dir().join(format!("{prefix}-{}-{n}", std::process::id()));
        remove(&owned);
        std::fs::create_dir_all(&owned).unwrap();
        TmpPath { path: owned.join(name), owned }
    }

    /// [`TmpPath::new`] with `name` created as an empty directory.
    pub fn dir(prefix: &str, name: &str) -> Self {
        let p = Self::new(prefix, name);
        std::fs::create_dir_all(&p.path).unwrap();
        p
    }

    /// `$TMPDIR/<name>` exactly (the caller makes it unique), any stale entry removed; nothing is
    /// created.
    pub fn named(name: &str) -> Self {
        let p = std::env::temp_dir().join(name);
        remove(&p);
        TmpPath { path: p.clone(), owned: p }
    }
}

fn remove(p: &Path) {
    if p.is_dir() {
        let _ = std::fs::remove_dir_all(p);
    } else {
        let _ = std::fs::remove_file(p);
    }
}

impl Drop for TmpPath {
    fn drop(&mut self) {
        remove(&self.owned);
    }
}

impl std::ops::Deref for TmpPath {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.path
    }
}

impl AsRef<Path> for TmpPath {
    fn as_ref(&self) -> &Path {
        &self.path
    }
}

impl AsRef<std::ffi::OsStr> for TmpPath {
    fn as_ref(&self) -> &std::ffi::OsStr {
        self.path.as_os_str()
    }
}
