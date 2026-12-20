//! Replacing an output file only once its new contents are complete.
//!
//! [`ReplacingFile::create`] resolves and checks the output path up front (before any model is
//! read) and creates this run's own partial file beside the target; [`ReplacingFile::finish`]
//! writes it and renames it over the target. Until then an existing output is untouched, and an
//! error or a panic removes the partial file (a drop guard). Concurrent runs to one output each
//! write their own partial file; the last rename wins, and the output is always one complete file.
//!
//! - The target is the output with symlinks resolved, so a link keeps pointing at the new contents.
//! - The partial file is `.rxq-<tag>-<rand>-<pid>-<n>.partial` in the target's directory: `<tag>`
//!   is 16 hex digits of the SHA-256 of the target's file name (so its length does not depend on
//!   the output name), `<rand>` 16 hex digits from `/dev/urandom` (no clash with another machine
//!   or a reused pid), `<pid>` this process, `<n>` a counter. It is created with `create_new` and
//!   `O_NOFOLLOW` (never through an existing file or link: a taken name moves on to the next `<n>`)
//!   with the replaced file's permission bits from the start, so a private output is never
//!   readable by others while it is written. Its descriptor is kept until after the rename.
//! - Before the rename and before removing it, the path must still name this run's file (the
//!   device and inode of the open descriptor, both read at that moment: some file systems, e.g.
//!   exFAT, change an empty file's id once data is written): if it was replaced meanwhile, nothing
//!   is renamed or removed. This is best-effort: a swap between the check and the rename is still
//!   possible, so an output directory writable by untrusted users without the sticky bit remains
//!   unsafe to share (they can rename or replace any file in it).
//! - Nothing else is ever deleted. With the CLI's interrupt handler ([`install_interrupt_handler`])
//!   Ctrl-C stops between tensors and the drop guard runs ([`check_interrupt`]); each quantise or
//!   convert run ends by clearing a programmatic request ([`request_interrupt`]), so one made
//!   before the call is honoured and none outlives its run. Known limit: a
//!   hard-killed run (SIGKILL, a second Ctrl-C, a crash) leaves its hidden partial file, which
//!   must be deleted by hand; the next run to the same output names any it finds.
//! - An existing target must be a regular file this process may write (refused otherwise, as
//!   opening it for writing would be).

use crate::{Error, Result};
use std::fs::{File, OpenOptions, Permissions};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::sync::atomic::{AtomicU64, Ordering};
use std::path::{Path, PathBuf};

/// Symlinks followed when resolving an output path before giving up (the usual `MAXSYMLINKS`).
const MAX_LINKS: usize = 32;

fn bad(output: &Path, why: &str) -> Error {
    Error::InvalidArgument(format!("output {}: {why}", output.display()))
}

fn io(path: &Path, e: std::io::Error) -> Error {
    Error::Io(format!("{}: {e}", path.display()))
}

/// The file `output` names, symlinks resolved (canonical when it exists; for a new file, its
/// canonical directory and its name), and the existing file's permissions. Refuses a directory,
/// a path ending in a separator, a missing directory, a target that is not a regular file and one
/// this process may not write. Changes nothing.
fn resolve(output: &Path) -> Result<(PathBuf, Option<Permissions>)> {
    if output.as_os_str().as_encoded_bytes().last() == Some(&b'/') {
        return Err(bad(output, "names a directory (ends with '/')"));
    }
    let mut p = output.to_path_buf();
    for _ in 0..MAX_LINKS {
        let Ok(md) = std::fs::symlink_metadata(&p) else {
            // a new file (or a dangling link's target): its directory must exist
            let name = p.file_name().ok_or_else(|| bad(output, "has no file name"))?.to_os_string();
            let dir = match p.parent() {
                Some(d) if !d.as_os_str().is_empty() => d,
                _ => Path::new("."),
            };
            let dir = std::fs::canonicalize(dir).map_err(|e| io(dir, e))?;
            return Ok((dir.join(name), None));
        };
        if md.file_type().is_symlink() {
            let link = std::fs::read_link(&p).map_err(|e| io(&p, e))?;
            p = match p.parent() {
                Some(d) if link.is_relative() => d.join(link),
                _ => link,
            };
            continue;
        }
        if md.is_dir() {
            return Err(bad(output, "is a directory"));
        }
        if !md.is_file() {
            return Err(bad(output, "is not a regular file"));
        }
        // the old in-place write's permission check, without truncating anything
        OpenOptions::new().write(true).open(&p).map_err(|e| io(output, e))?;
        let target = std::fs::canonicalize(&p).map_err(|e| io(&p, e))?;
        return Ok((target, Some(md.permissions())));
    }
    Err(bad(output, "has too many levels of symbolic links"))
}

/// Check that `output` can be written as [`ReplacingFile`] will (see the module docs) and return
/// the file it names, symlinks resolved. Changes nothing; for refusing a bad `--output` before
/// any work.
pub fn check_output(output: &Path) -> Result<PathBuf> {
    resolve(output).map(|(t, _)| t)
}

fn hex(bytes: &[u8], n: usize) -> String {
    crate::sha256::sha256(bytes)[..n].iter().map(|b| format!("{b:02x}")).collect()
}

/// `.rxq-<tag>-`: the partial-file prefix of target file name `name`.
fn prefix(name: &std::ffi::OsStr) -> String {
    format!(".rxq-{}-", hex(name.as_encoded_bytes(), 8))
}

/// Partial files of target `target` already in its directory (left by interrupted runs, or being
/// written by a concurrent one), sorted.
pub(crate) fn leftover_partials(target: &Path) -> Vec<PathBuf> {
    let (Some(dir), Some(name)) = (target.parent(), target.file_name()) else { return vec![] };
    let prefix = prefix(name);
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|es| es.flatten().filter(|e| e.file_name().to_str().is_some_and(|n| n.starts_with(&prefix) && n.ends_with(".partial"))).map(|e| e.path()).collect())
        .unwrap_or_default();
    v.sort();
    v
}

// <fcntl.h> (macOS)
const O_NOFOLLOW: i32 = 0x0100;

/// Make the first SIGINT / SIGTERM request a stop that [`check_interrupt`] reports (a second one
/// ends the process). Only command-line tools install it; library callers are unaffected.
pub fn install_interrupt_handler() {
    kernels::metal::sys::install_interrupt_handler();
}

/// Request a stop as the first SIGINT would (for tests and programmatic cancellation): the
/// quantiser and converter stop at their next tensor. A request made before
/// [`crate::gguf_quantize::quantize`] / [`crate::hf_to_gguf::convert_hf_dir`] is called stops that
/// run at its first tensor; the request is forgotten when a run ends (success, error or stop), so it
/// never stops a later one. With no run in progress it stays until [`clear_interrupt`] or the
/// next run's end. A recorded signal is never replaced or cleared by a programmatic request.
pub fn request_interrupt() {
    kernels::metal::sys::request_interrupt();
}

/// Forget an earlier stop request and its signal (for a long-lived process that handled it).
pub fn clear_interrupt() {
    kernels::metal::sys::clear_interrupt();
}

/// Number of quantise / convert runs in progress ([`InterruptScope`]s alive).
static ACTIVE_RUNS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Marks a quantise / convert run. When the last run in the process ends (success, error or stop
/// alike) it forgets a programmatic stop request ([`request_interrupt`]), so a cancelled run does
/// not stop later ones; while several runs overlap, the request stays until all have ended, so it
/// stops each of them. One from a signal is kept (the CLI is on its way out, and a second Ctrl-C
/// would no longer be caught).
pub(crate) struct InterruptScope;

impl InterruptScope {
    pub(crate) fn enter() -> InterruptScope {
        ACTIVE_RUNS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        InterruptScope
    }
}

impl Drop for InterruptScope {
    fn drop(&mut self) {
        if ACTIVE_RUNS.fetch_sub(1, std::sync::atomic::Ordering::SeqCst) == 1 {
            kernels::metal::sys::clear_programmatic_interrupt();
        }
    }
}

/// After an `Error::Interrupted` caused by a signal, end the process by that signal (so a shell
/// loop or `make` sees it); returns if the stop was not a signal.
pub fn reraise_interrupt_signal() {
    kernels::metal::sys::reraise_interrupt_signal();
}

/// `Err(Error::Interrupted)` once a stop was requested; the quantiser and converter call it
/// between tensors.
pub(crate) fn check_interrupt() -> Result<()> {
    if kernels::metal::sys::interrupt_requested() { Err(Error::Interrupted) } else { Ok(()) }
}

/// 16 hex digits from `/dev/urandom` (the clock if it cannot be read).
fn random_hex() -> String {
    use std::io::Read;
    let mut b = [0u8; 8];
    if File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut b)).is_err() {
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        b = (t as u64 ^ (u64::from(std::process::id()) << 32)).to_le_bytes();
    }
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// Create `<prefix><rand>-<pid>-<n>.partial` in `dir` with `create_new` + `O_NOFOLLOW` and `mode`
/// (less the umask), `n` from `counter`, moving on to the next `n` while the name is taken.
fn open_new(dir: &Path, prefix: &str, rand: &str, counter: &AtomicU64, mode: u32) -> Result<(PathBuf, File)> {
    for _ in 0..64 {
        let n = counter.fetch_add(1, Ordering::Relaxed);
        let partial = dir.join(format!("{prefix}{rand}-{}-{n}.partial", std::process::id()));
        match OpenOptions::new().write(true).create_new(true).mode(mode).custom_flags(O_NOFOLLOW).open(&partial) {
            Ok(file) => return Ok((partial, file)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(io(&partial, e)),
        }
    }
    Err(Error::Io(format!("{}: no free partial file name", dir.display())))
}

/// Whether two `stat` results name the same file (device and inode).
fn same_file(a: &std::fs::Metadata, b: &std::fs::Metadata) -> bool {
    (a.dev(), a.ino()) == (b.dev(), b.ino())
}

/// A new file that replaces an output when complete (module docs). Dropped without
/// [`ReplacingFile::finish`] succeeding, it removes its partial file.
pub(crate) struct ReplacingFile {
    target: PathBuf,
    partial: PathBuf,
    /// Kept open until after the rename.
    file: File,
    done: bool,
}

impl ReplacingFile {
    /// Resolve and check `output` ([`check_output`]), name any leftover partial files of it, and
    /// create this run's partial file with the replaced file's permission bits.
    pub(crate) fn create(output: &Path) -> Result<ReplacingFile> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let (target, permissions) = resolve(output)?;
        let (Some(dir), Some(name)) = (target.parent(), target.file_name()) else { return Err(bad(output, "has no file name")) };
        let left = leftover_partials(&target);
        if !left.is_empty() {
            let names: Vec<String> = left.iter().map(|p| p.display().to_string()).collect();
            eprintln!(
                "rustmlx: found leftover partial file(s) from interrupted runs: {}; delete them if no other quantize to this output is running",
                names.join(", ")
            );
        }
        let (partial, file) = open_new(dir, &prefix(name), &random_hex(), &COUNTER, permissions.as_ref().map_or(0o666, |p| p.mode() & 0o7777))?;
        let r = ReplacingFile { target, partial, file, done: false };
        if let Some(p) = permissions {
            // the exact bits (creation applied the umask), before any data
            r.file.set_permissions(p).map_err(|e| io(&r.partial, e))?;
        }
        Ok(r)
    }

    /// The file that will be replaced: the output with symlinks resolved.
    pub(crate) fn target(&self) -> &Path {
        &self.target
    }

    /// Whether the partial path still names this run's file (not a file swapped in meanwhile):
    /// both ids read now.
    fn still_ours(&self) -> bool {
        match (self.file.metadata(), std::fs::symlink_metadata(&self.partial)) {
            (Ok(open), Ok(path)) => same_file(&open, &path),
            _ => false,
        }
    }

    /// Write the partial file with `write` (given a descriptor of it) and rename it over the
    /// target. On any error the partial file is removed and the target left as it was.
    pub(crate) fn finish<T>(mut self, write: impl FnOnce(File) -> Result<T>) -> Result<T> {
        let file = self.file.try_clone().map_err(|e| io(&self.partial, e))?;
        let v = write(file)?;
        if !self.still_ours() {
            self.done = true; // not ours to remove either
            return Err(Error::Io(format!("{}: the partial file was replaced during the run; output left unchanged", self.partial.display())));
        }
        std::fs::rename(&self.partial, &self.target).map_err(|e| Error::Io(format!("{} -> {}: {e}", self.partial.display(), self.target.display())))?;
        self.done = true;
        Ok(v)
    }
}

impl Drop for ReplacingFile {
    fn drop(&mut self) {
        if !self.done && self.still_ours() {
            let _ = std::fs::remove_file(&self.partial);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tmp_path::TmpPath;

    fn listing(d: &Path) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(d).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        v.sort();
        v
    }

    fn write_all(r: ReplacingFile, bytes: &[u8]) -> Result<()> {
        r.finish(|mut f| {
            use std::io::Write;
            f.write_all(bytes).map_err(|e| Error::Io(e.to_string()))
        })
    }

    #[test]
    fn replaces_on_success_and_keeps_the_output_on_error_or_panic() {
        let d = TmpPath::dir("rustmlx-replace", "basic");
        let out = d.join("out.gguf");
        write_all(ReplacingFile::create(&out).unwrap(), b"one").unwrap();
        assert_eq!(std::fs::read(&out).unwrap(), b"one");
        let r = ReplacingFile::create(&out).unwrap().finish(|_| -> Result<()> { Err(Error::Format("midway".into())) });
        assert!(r.is_err());
        assert_eq!(std::fs::read(&out).unwrap(), b"one");
        assert_eq!(listing(&d), ["out.gguf"]);
        let p = std::panic::catch_unwind(|| ReplacingFile::create(&out).unwrap().finish(|_| -> Result<()> { panic!("midway") }));
        assert!(p.is_err());
        assert_eq!(std::fs::read(&out).unwrap(), b"one");
        assert_eq!(listing(&d), ["out.gguf"], "a panic left the partial file");
        // dropped before writing (e.g. an input-as-output refusal after creating it)
        drop(ReplacingFile::create(&out).unwrap());
        assert_eq!(listing(&d), ["out.gguf"]);
    }

    #[test]
    fn refuses_bad_outputs_before_creating_anything() {
        let d = TmpPath::dir("rustmlx-replace", "bad");
        std::fs::create_dir(d.join("sub")).unwrap();
        for p in [d.join("sub"), PathBuf::from(format!("{}/", d.join("new").display())), d.join("missing-dir/out.gguf")] {
            assert!(check_output(&p).is_err(), "{}", p.display());
            assert!(ReplacingFile::create(&p).is_err(), "{}", p.display());
        }
        let ro = d.join("ro.gguf");
        std::fs::write(&ro, b"keep").unwrap();
        std::fs::set_permissions(&ro, Permissions::from_mode(0o444)).unwrap();
        let e = check_output(&ro).unwrap_err();
        assert!(e.to_string().contains("ermission denied"), "{e}");
        assert!(ReplacingFile::create(&ro).is_err());
        assert_eq!(listing(&d), ["ro.gguf", "sub"]);
        assert_eq!(std::fs::read(&ro).unwrap(), b"keep");
    }

    #[test]
    fn keeps_permissions_and_symlinks_and_takes_long_names() {
        let d = TmpPath::dir("rustmlx-replace", "links");
        let target = d.join("real.gguf");
        std::fs::write(&target, b"old").unwrap();
        std::fs::set_permissions(&target, Permissions::from_mode(0o640)).unwrap();
        std::os::unix::fs::symlink("real.gguf", d.join("link.gguf")).unwrap();
        let r = ReplacingFile::create(&d.join("link.gguf")).unwrap();
        assert_eq!(r.target(), std::fs::canonicalize(&target).unwrap());
        write_all(r, b"new").unwrap();
        assert!(std::fs::symlink_metadata(d.join("link.gguf")).unwrap().file_type().is_symlink());
        assert_eq!(std::fs::read(d.join("link.gguf")).unwrap(), b"new");
        assert_eq!(std::fs::metadata(&target).unwrap().permissions().mode() & 0o777, 0o640);
        // a dangling link: its target is created
        std::os::unix::fs::symlink("later.gguf", d.join("dangling.gguf")).unwrap();
        write_all(ReplacingFile::create(&d.join("dangling.gguf")).unwrap(), b"x").unwrap();
        assert_eq!(std::fs::read(d.join("later.gguf")).unwrap(), b"x");
        // a 255-byte name (the longest a file system takes) still works
        let long = d.join("q".repeat(250) + ".gguf");
        write_all(ReplacingFile::create(&long).unwrap(), b"long").unwrap();
        assert_eq!(std::fs::read(&long).unwrap(), b"long");
    }

    #[test]
    fn same_file_compares_device_and_inode() {
        let d = TmpPath::dir("rustmlx-replace", "same");
        let (a, b) = (d.join("a"), d.join("b"));
        std::fs::write(&a, b"").unwrap();
        std::fs::write(&b, b"").unwrap();
        let fa = File::open(&a).unwrap();
        let md = |p: &Path| std::fs::symlink_metadata(p).unwrap();
        assert!(same_file(&fa.metadata().unwrap(), &md(&a)));
        assert!(!same_file(&fa.metadata().unwrap(), &md(&b)));
        // ids are read when checking, after the data is written (exFAT gives an empty file
        // another id than the same file with data)
        std::fs::write(&a, b"data").unwrap();
        assert!(same_file(&fa.metadata().unwrap(), &md(&a)));
    }

    #[test]
    fn the_partial_file_has_the_replaced_files_mode_from_creation() {
        let d = TmpPath::dir("rustmlx-replace", "mode");
        let out = d.join("private.gguf");
        std::fs::write(&out, b"secret").unwrap();
        std::fs::set_permissions(&out, Permissions::from_mode(0o600)).unwrap();
        let r = ReplacingFile::create(&out).unwrap();
        let md = std::fs::metadata(&r.partial).unwrap();
        assert_eq!((md.permissions().mode() & 0o777, md.len()), (0o600, 0));
        write_all(r, b"new").unwrap();
        assert_eq!(std::fs::metadata(&out).unwrap().permissions().mode() & 0o777, 0o600);
    }

    #[test]
    fn concurrent_runs_write_their_own_partials_and_the_last_rename_wins() {
        let d = TmpPath::dir("rustmlx-replace", "concurrent");
        let out = d.join("out.gguf");
        let (a, b) = (ReplacingFile::create(&out).unwrap(), ReplacingFile::create(&out).unwrap());
        assert_ne!(a.partial, b.partial);
        let dir = std::fs::canonicalize(&*d).unwrap();
        assert!(a.partial.parent() == Some(&*dir) && b.partial.parent() == Some(&*dir));
        write_all(a, &[1u8; 5000]).unwrap();
        assert_eq!(std::fs::read(&out).unwrap(), [1u8; 5000]);
        write_all(b, &[2u8; 3]).unwrap();
        assert_eq!(std::fs::read(&out).unwrap(), [2u8; 3]);
        assert_eq!(listing(&d), ["out.gguf"]);
    }

    #[test]
    fn a_taken_name_is_skipped_never_written_through() {
        let d = TmpPath::dir("rustmlx-replace", "taken");
        let pre = prefix(std::ffi::OsStr::new("out.gguf"));
        let pid = std::process::id();
        std::fs::write(d.join("victim"), b"precious").unwrap();
        let r = "0123456789abcdef";
        // name 0: a link planted towards another file; name 1: someone else's file
        std::os::unix::fs::symlink(d.join("victim"), d.join(format!("{pre}{r}-{pid}-0.partial"))).unwrap();
        std::fs::write(d.join(format!("{pre}{r}-{pid}-1.partial")), b"other").unwrap();
        let (p, _) = open_new(&d, &pre, r, &AtomicU64::new(0), 0o666).unwrap();
        assert_eq!(p, d.join(format!("{pre}{r}-{pid}-2.partial")));
        assert_eq!(std::fs::read(d.join("victim")).unwrap(), b"precious");
        assert_eq!(std::fs::read(d.join(format!("{pre}{r}-{pid}-1.partial"))).unwrap(), b"other");
        // the random part differs per run
        assert_ne!(random_hex(), random_hex());
        assert_eq!(random_hex().len(), 16);
    }

    #[test]
    fn leftovers_of_killed_runs_are_listed_not_deleted() {
        let d = TmpPath::dir("rustmlx-replace", "leftover");
        let out = d.join("out.gguf");
        std::fs::write(&out, b"old").unwrap();
        // a run killed without its drop guard: its partial file stays
        let killed = ReplacingFile::create(&out).unwrap();
        let left = killed.partial.clone();
        std::mem::forget(killed);
        std::fs::write(d.join(".rxq-0000000000000000-1-0.partial"), b"another output's").unwrap();
        assert_eq!(leftover_partials(&std::fs::canonicalize(&out).unwrap()), std::slice::from_ref(&left));
        write_all(ReplacingFile::create(&out).unwrap(), b"new").unwrap();
        assert_eq!(std::fs::read(&out).unwrap(), b"new");
        assert!(left.exists(), "a leftover was deleted");
        assert_eq!(listing(&d).len(), 3);
    }

    #[test]
    fn a_partial_file_swapped_during_the_run_is_neither_renamed_nor_removed() {
        let d = TmpPath::dir("rustmlx-replace", "swap");
        let out = d.join("out.gguf");
        std::fs::write(&out, b"old").unwrap();
        let r = ReplacingFile::create(&out).unwrap();
        let partial = r.partial.clone();
        let e = r
            .finish(|_| {
                // someone replaces the partial file while it is written
                std::fs::remove_file(&partial).unwrap();
                std::fs::write(&partial, b"planted").unwrap();
                Ok(())
            })
            .unwrap_err();
        assert!(e.to_string().contains("replaced during the run"), "{e}");
        assert_eq!(std::fs::read(&out).unwrap(), b"old");
        assert_eq!(std::fs::read(&partial).unwrap(), b"planted", "someone else's file was removed");
        // and on the error path: the drop guard leaves a swapped-in file alone
        let r = ReplacingFile::create(&out).unwrap();
        let p2 = r.partial.clone();
        std::fs::remove_file(&p2).unwrap();
        std::fs::write(&p2, b"planted").unwrap();
        drop(r);
        assert_eq!(std::fs::read(&p2).unwrap(), b"planted");
    }

    #[test]
    fn partial_names_have_a_fixed_length() {
        let p = prefix(std::ffi::OsStr::new(&("q".repeat(250) + ".gguf")));
        assert_eq!(p.len(), ".rxq-".len() + 16 + 1);
        assert_ne!(p, prefix(std::ffi::OsStr::new("out.gguf")));
    }
}
