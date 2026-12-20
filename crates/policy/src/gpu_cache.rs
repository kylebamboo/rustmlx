//! Size check and pruning for the macOS GPU shader archive cache.
//!
//! Why: every process that creates a Metal device makes macOS write a `gpuarchiver-<hex>` folder
//! (about 7 MB) under `$(getconf DARWIN_USER_CACHE_DIR)com.apple.gpuarchiver`, and nothing ever
//! removes them. Test runs start thousands of processes a week and the folder once reached 171 GB.
//! `make lint` runs the `gpu_cache` binary (`src/bin/gpu_cache.rs`, never plain `cargo test`):
//! above a soft limit it deletes `gpuarchiver-*` folders with nothing written in the last hour,
//! oldest first, down to half the limit, and fails only when recent folders alone keep the cache
//! above the hard limit.
//!
//! The size is an estimate: `gpuarchiver-*` folders are sampled evenly until [`SCAN_BUDGET`] runs
//! out (at least [`MIN_SAMPLES`]) and the average is scaled to their count; everything else is
//! measured exactly. Deletion measures exactly what it removes, re-measures at checkpoints and
//! decides pass/fail on a fresh measurement, so an overestimate cannot empty the folder.
//! Deletion safety: only direct children of the cache dir, named `gpuarchiver-*`, that are real
//! directories (re-checked just before removal) and have no entry newer than the cutoff anywhere
//! in their tree are removed, always by the path read from the directory listing.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant, SystemTime};

/// Override for the cache folder (tests, other machines). Must be named `com.apple.gpuarchiver`
/// unless [`PRUNE_ENV`] is `1`.
pub const DIR_ENV: &str = "RUSTMLX_GPU_CACHE_DIR";
/// Explicit opt-in to prune an overridden folder that is not named `com.apple.gpuarchiver`.
pub const PRUNE_ENV: &str = "RUSTMLX_GPU_CACHE_PRUNE";
/// Override for the soft limit in GB (fractions allowed); the hard limit is twice this.
pub const LIMIT_ENV: &str = "RUSTMLX_GPU_CACHE_LIMIT_GB";
const DEFAULT_SOFT_GB: f64 = 20.0;
const PREFIX: &str = "gpuarchiver-";
const CACHE_NAME: &str = "com.apple.gpuarchiver";
/// Folders with anything written more recently than this are never deleted: live processes use them.
pub const MIN_AGE: Duration = Duration::from_secs(60 * 60);
/// Time allowed for a size scan before extrapolating.
pub const SCAN_BUDGET: Duration = Duration::from_millis(1500);
/// Folders always measured exactly, however short the budget.
pub const MIN_SAMPLES: usize = 16;
/// Entries visited per folder when looking for recent writes; more counts as recent (conservative).
const WALK_CAP: usize = 20_000;

/// Limits and paths for one run.
pub struct Config {
    pub dir: PathBuf,
    pub soft: u64,
    pub hard: u64,
    pub min_age: Duration,
    pub scan_budget: Duration,
}

/// Size estimate, split by what the pruner may delete.
#[derive(Debug, Default, Clone, Copy)]
pub struct Size {
    /// Bytes in `gpuarchiver-*` folders (extrapolated when the budget ran out).
    pub prunable: u64,
    /// Bytes in every other entry (never deleted).
    pub other: u64,
}

impl Size {
    pub fn total(&self) -> u64 {
        self.prunable + self.other
    }
}

/// What a run did.
#[derive(Debug, Default)]
pub struct Report {
    pub before: u64,
    pub freed: u64,
    pub removed: usize,
    /// Fresh measurement after pruning.
    pub after: u64,
    /// Bytes in entries this check never deletes (not `gpuarchiver-*` folders).
    pub other: u64,
    pub errors: Vec<String>,
    /// Old-looking folders left alone, by reason.
    pub skips: Skips,
    /// Set when a fresh measurement is still above the hard limit.
    pub failure: Option<String>,
}

/// Why folders that looked old enough were not deleted.
#[derive(Debug, Default)]
pub struct Skips {
    /// Something inside was written within the age limit (or the folder itself is that young).
    pub young: usize,
    /// Tree too large to check for recent writes within the walk cap.
    pub walk_cap: usize,
    /// An entry inside could not be inspected, so a live writer is assumed.
    pub unreadable: usize,
    /// No longer a real directory at removal time (swapped for a symlink or file).
    pub swapped: usize,
}

/// Why a tree counts as busy.
enum Busy {
    Recent,
    WalkCap,
    Unreadable,
}

/// Accept an override folder only if it looks like the GPU cache (or the user opted in) and is deep enough.
pub fn validate_override(p: &Path, opt_in: bool) -> Option<PathBuf> {
    let c = p.canonicalize().ok().filter(|c| c.is_dir())?;
    let depth = c.components().count(); // "/" is 1, "/a/b" is 3
    let home = std::env::var_os("HOME").and_then(|h| Path::new(&h).canonicalize().ok());
    if depth < 3 || home.as_deref() == Some(c.as_path()) {
        return None;
    }
    (opt_in || c.file_name().is_some_and(|n| n == CACHE_NAME)).then_some(c)
}

/// Resolve the cache folder; `None` when it does not apply (not macOS, no getconf, absent, bad override).
pub fn locate() -> Option<PathBuf> {
    if let Some(d) = std::env::var_os(DIR_ENV) {
        let opt_in = std::env::var(PRUNE_ENV).is_ok_and(|v| v == "1");
        return validate_override(Path::new(&d), opt_in);
    }
    if !cfg!(target_os = "macos") {
        return None;
    }
    let out = Command::new("getconf").arg("DARWIN_USER_CACHE_DIR").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let base = String::from_utf8(out.stdout).ok()?;
    let p = Path::new(base.trim()).join(CACHE_NAME);
    Some(p).filter(|p| p.is_dir())
}

/// Default configuration for `dir`, honouring [`LIMIT_ENV`].
pub fn config_for(dir: PathBuf) -> Config {
    let gb = std::env::var(LIMIT_ENV)
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|g| g.is_finite() && *g > 0.0)
        .unwrap_or(DEFAULT_SOFT_GB);
    let soft = (gb * 1e9) as u64;
    Config { dir, soft, hard: soft.saturating_mul(2), min_age: MIN_AGE, scan_budget: SCAN_BUDGET }
}

/// Bytes of regular files under `p`, not following symlinks; stops early past `deadline`.
fn tree_size(p: &Path, deadline: Option<Instant>) -> u64 {
    let Ok(rd) = fs::read_dir(p) else { return 0 };
    let mut total = 0u64;
    for e in rd.flatten() {
        if deadline.is_some_and(|d| Instant::now() >= d) {
            break;
        }
        let Ok(md) = fs::symlink_metadata(e.path()) else { continue };
        if md.is_dir() {
            total += tree_size(&e.path(), deadline);
        } else if md.is_file() {
            total += md.len();
        }
    }
    total
}

/// `Some(why)` if `p` or anything below it (symlinks not followed) was modified after `cutoff`, the
/// tree is too large to check within [`WALK_CAP`] entries, or an entry cannot be inspected (a live
/// writer is assumed). Entries that vanished meanwhile are ignored.
fn written_since(p: &Path, cutoff: SystemTime, seen: &mut usize) -> Option<Busy> {
    let md = match fs::symlink_metadata(p) {
        Ok(md) => md,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
        Err(_) => return Some(Busy::Unreadable),
    };
    if md.modified().map_or(true, |m| m > cutoff) {
        return Some(Busy::Recent);
    }
    if !md.is_dir() {
        return None;
    }
    let rd = match fs::read_dir(p) {
        Ok(rd) => rd,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
        Err(_) => return Some(Busy::Unreadable),
    };
    for e in rd {
        let Ok(e) = e else { return Some(Busy::Unreadable) };
        *seen += 1;
        if *seen > WALK_CAP {
            return Some(Busy::WalkCap);
        }
        if let Some(b) = written_since(&e.path(), cutoff, seen) {
            return Some(b);
        }
    }
    None
}

/// Estimated size of the folder (see the module docs for the approximation).
pub fn estimate_size(dir: &Path, budget: Duration) -> Size {
    let Ok(rd) = fs::read_dir(dir) else { return Size::default() };
    let deadline = Instant::now() + budget;
    let (mut other, mut dirs) = (0u64, Vec::new());
    for e in rd.flatten() {
        let Ok(md) = fs::symlink_metadata(e.path()) else { continue };
        if md.is_dir() && e.file_name().to_string_lossy().starts_with(PREFIX) {
            dirs.push(e.path());
        } else if md.is_dir() {
            other += tree_size(&e.path(), None);
        } else if md.is_file() {
            other += md.len();
        }
    }
    let n = dirs.len();
    let (mut measured, mut sum) = (0u64, 0u64);
    // Bit-reversed visiting order: every prefix of the sequence is spread evenly over the listing.
    let bits = usize::BITS - n.saturating_sub(1).leading_zeros();
    for j in 0..(1usize << bits) {
        let i = if bits == 0 { 0 } else { j.reverse_bits() >> (usize::BITS - bits) };
        if i >= n {
            continue;
        }
        if measured as usize >= MIN_SAMPLES.min(n) && Instant::now() >= deadline {
            break;
        }
        sum += tree_size(&dirs[i], None);
        measured += 1;
    }
    let prunable = if measured == 0 { 0 } else { (sum as u128 * n as u128 / measured as u128) as u64 };
    Size { prunable, other }
}

/// Prune when above the soft limit. `Err` only when a fresh measurement is still above the hard limit.
pub fn run(cfg: &Config) -> Result<Report, String> {
    let mut rep = prune(cfg);
    match rep.failure.take() {
        Some(msg) => Err(msg),
        None => Ok(rep),
    }
}

/// Like [`run`] but always returns the report; a hard-limit failure is in `failure`.
pub fn prune(cfg: &Config) -> Report {
    let first = estimate_size(&cfg.dir, cfg.scan_budget);
    let mut rep = Report { before: first.total(), after: first.total(), other: first.other, ..Report::default() };
    if rep.before <= cfg.soft {
        return rep;
    }
    let cutoff = SystemTime::now() - cfg.min_age;
    let mut old: Vec<(SystemTime, PathBuf)> = Vec::new();
    let rd = match fs::read_dir(&cfg.dir) {
        Ok(rd) => rd,
        Err(e) => {
            rep.errors.push(format!("{}: {e}", cfg.dir.display()));
            return rep;
        }
    };
    for e in rd.flatten() {
        let Ok(md) = fs::symlink_metadata(e.path()) else { continue };
        // symlink_metadata does not follow links, so symlinks are not directories here.
        if !e.file_name().to_string_lossy().starts_with(PREFIX) || !md.is_dir() {
            continue;
        }
        match md.modified() {
            Ok(mtime) if mtime <= cutoff => old.push((mtime, e.path())),
            _ => rep.skips.young += 1,
        }
    }
    old.sort();
    // Entries this check never deletes count against the goal: when they alone reach half the
    // soft limit, deleting everything old would still not get there, so only aim for the hard limit.
    let half = cfg.soft / 2;
    let target = if first.other >= half { cfg.hard } else { half };
    let mut current = rep.before; // estimate, rebased on each fresh measurement
    let mut next_check = 1usize;
    for (_, p) in old {
        if current <= target {
            let fresh = estimate_size(&cfg.dir, cfg.scan_budget).total();
            if fresh <= target {
                break;
            }
            current = fresh; // the estimate was too optimistic; keep going
        }
        if p.parent() != Some(cfg.dir.as_path()) {
            rep.skips.swapped += 1;
            continue;
        }
        // Re-check right before removal: still a real directory (not swapped for a symlink), nothing recent inside.
        if !fs::symlink_metadata(&p).is_ok_and(|m| m.is_dir()) {
            rep.skips.swapped += 1;
            continue;
        }
        match written_since(&p, cutoff, &mut 0) {
            Some(Busy::Recent) => {
                rep.skips.young += 1;
                continue;
            }
            Some(Busy::WalkCap) => {
                rep.skips.walk_cap += 1;
                continue;
            }
            Some(Busy::Unreadable) => {
                rep.skips.unreadable += 1;
                continue;
            }
            None => {}
        }
        let size = tree_size(&p, None);
        match fs::remove_dir_all(&p) {
            Ok(()) => {
                current = current.saturating_sub(size);
                rep.freed += size;
                rep.removed += 1;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                let gone = size.saturating_sub(tree_size(&p, None));
                current = current.saturating_sub(gone);
                rep.freed += gone;
                rep.errors.push(format!("{}: {e}", p.display()));
            }
        }
        if rep.removed >= next_check {
            // Geometric checkpoints: rebase on a fresh measurement so an overestimate cannot run away.
            next_check *= 2;
            current = estimate_size(&cfg.dir, cfg.scan_budget).total();
        }
    }
    let now = estimate_size(&cfg.dir, cfg.scan_budget);
    rep.after = now.total();
    rep.other = now.other;
    if rep.after > cfg.hard {
        let sk = &rep.skips;
        rep.failure = Some(format!(
            "GPU shader cache {} is {:.1} GB (hard limit {:.1} GB): {:.1} GB is in {PREFIX}* folders and {:.1} GB \
             in other entries this check never deletes. Left alone: {} folders written within the last {} min \
             (something is still launching GPU processes there: test runs, agents, `rustmlx serve`, oracle \
             launches; stop them and re-run `make lint`), {} too large to check, {} with unreadable entries, \
             {} no longer plain directories, {} failed removals.",
            cfg.dir.display(),
            rep.after as f64 / 1e9,
            cfg.hard as f64 / 1e9,
            now.prunable as f64 / 1e9,
            now.other as f64 / 1e9,
            sk.young,
            cfg.min_age.as_secs() / 60,
            sk.walk_cap,
            sk.unreadable,
            sk.swapped,
            rep.errors.len()
        ));
    }
    rep
}
