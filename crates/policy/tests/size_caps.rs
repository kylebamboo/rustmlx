#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! File size policy (docs/FILE_SIZES.md), split from `policy.rs`: the hard caps per class, the
//! `OVERSIZED` ratchet and the scanner check. std only.

use std::fs;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

fn files(dir: &Path, ext: &str, out: &mut Vec<PathBuf>) {
    for e in fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            if p.file_name().is_some_and(|n| n == "target" || n == ".git") {
                continue;
            }
            files(&p, ext, out);
        } else if p.extension().is_some_and(|x| x == ext) {
            out.push(p);
        }
    }
}

fn rel(p: &Path) -> String {
    p.strip_prefix(root()).unwrap().to_string_lossy().replace('\\', "/")
}

fn report(violations: Vec<String>, rule: &str) {
    assert!(violations.is_empty(), "{rule}:\n  {}", violations.join("\n  "));
}

// ---- file sizes (docs/FILE_SIZES.md) ------------------------------------------------------

/// Size limits for one class of file. Hard caps, not targets: docs/FILE_SIZES.md gives the
/// targets (about 600 lines / 25 KB for source) and the reasons.
struct Cap {
    class: &'static str,
    lines: usize,
    bytes: usize,
}

/// Runtime, kernel, example and script sources (`.rs`, `.py`, `.sh`, `.c`): kept below the
/// 800-line / 46 KB single-read tool boundary (~10.3k tokens at 3.5 bytes per token).
const SOURCE_CAP: Cap = Cap { class: "source", lines: 750, bytes: 36_000 };
/// Metal shader files (`crates/kernels/src/msl/*.metal`): ~9.7k tokens max.
const METAL_CAP: Cap = Cap { class: "metal", lines: 650, bytes: 34_000 };
/// Integration and unit test modules (`crates/*/tests/`, `**/tests.rs`, `**/region_tests.rs`).
const TEST_CAP: Cap = Cap { class: "test", lines: 800, bytes: 44_000 };
/// Markdown documentation (`README.md`, `docs/**/*.md`): single-read cap (~10.5k tokens).
const DOC_CAP: Cap = Cap { class: "doc", lines: 750, bytes: 42_000 };
/// A file-reading tool truncates longer lines (fixtures and generated files are exempt).
const MAX_LINE_BYTES: usize = 2000;

/// The ratchet: emptied now that every historical monolith (`eval.rs`, `array.rs`, `FP_CONTRACT.md`,
/// `ROADMAP.md`, etc.) has been split below the single-read caps. Keep empty (`&[]`).
const OVERSIZED: &[(&str, usize, usize)] = &[];

/// Slack before a shrunken ceiling must be lowered (so routine edits need not touch this file).
const RATCHET_SLACK: (usize, usize) = (50, 2048);

/// Every file the size policy covers, with its cap; `None` for exempt files: test fixtures
/// (data, searched rather than read) and generated files (a `@generated` marker in the first
/// three lines, e.g. the tokenizer's Unicode and GGUF reference tables).
fn sized_files() -> Vec<(PathBuf, Option<&'static Cap>)> {
    let mut paths = vec![root().join("README.md")];
    for (dir, exts) in [("crates", &["rs", "metal", "py", "sh", "c"][..]), ("docs", &["md"][..]), ("scripts", &["py", "sh", "c", "rs"][..])] {
        for ext in exts {
            files(&root().join(dir), ext, &mut paths);
        }
    }
    paths
        .into_iter()
        .map(|p| {
            let r = rel(&p);
            let text = fs::read_to_string(&p).unwrap_or_default();
            let generated = text.lines().take(3).any(|l| l.contains("@generated"));
            let is_unit_test_file = p.file_name().is_some_and(|n| n == "tests.rs" || n == "region_tests.rs");
            let cap = if r.contains("/tests/fixtures/") || generated {
                None
            } else if r.ends_with(".md") {
                Some(&DOC_CAP)
            } else if r.ends_with(".metal") {
                Some(&METAL_CAP)
            } else if (r.starts_with("crates/") && r.contains("/tests/")) || is_unit_test_file {
                Some(&TEST_CAP)
            } else {
                Some(&SOURCE_CAP)
            };
            (p, cap)
        })
        .collect()
}

/// (lines, bytes, longest line in bytes)
fn measure(p: &Path) -> (usize, usize, usize) {
    let text = fs::read_to_string(p).unwrap();
    (text.lines().count(), text.len(), text.lines().map(str::len).max().unwrap_or(0))
}

/// Keeps every file small enough for an LLM (or a person) to read whole: new files stay under
/// the hard cap of their class, files already over it may only shrink (the `OVERSIZED`
/// ratchet), and no line is too long to read. docs/FILE_SIZES.md has the numbers, the reasons
/// and a split plan for each oversized file.
#[test]
fn files_stay_within_size_caps() {
    let all = sized_files();
    let mut v = vec![];
    for (p, cap) in &all {
        let Some(cap) = cap else { continue };
        let r = rel(p);
        let (lines, bytes, longest) = measure(p);
        if longest > MAX_LINE_BYTES {
            v.push(format!("{r}: a line of {longest} bytes (max {MAX_LINE_BYTES}); wrap it"));
        }
        match OVERSIZED.iter().find(|(f, ..)| *f == r) {
            Some(&(_, max_lines, max_bytes)) => {
                if lines > max_lines || bytes > max_bytes {
                    v.push(format!(
                        "{r}: {lines} lines / {bytes} bytes, past its ratchet ceiling of {max_lines} / {max_bytes}: \
                         split it (docs/FILE_SIZES.md) instead of growing it"
                    ));
                } else if lines <= cap.lines && bytes <= cap.bytes {
                    v.push(format!("{r}: now within the {} cap; remove it from OVERSIZED", cap.class));
                } else if lines + RATCHET_SLACK.0 < max_lines || bytes + RATCHET_SLACK.1 < max_bytes {
                    v.push(format!("{r}: shrank to {lines} lines / {bytes} bytes; lower its OVERSIZED ceiling to that"));
                }
            }
            None if lines > cap.lines || bytes > cap.bytes => v.push(format!(
                "{r}: {lines} lines / {bytes} bytes (~{}k tokens) exceeds the {} cap of {} lines / {} bytes; \
                 split it by topic (docs/FILE_SIZES.md)",
                bytes * 2 / 7 / 1000,
                cap.class,
                cap.lines,
                cap.bytes
            )),
            None => {}
        }
    }
    for (f, ..) in OVERSIZED {
        if !all.iter().any(|(p, cap)| rel(p) == *f && cap.is_some()) {
            v.push(format!("{f}: listed in OVERSIZED but missing (or exempt); remove the entry"));
        }
    }
    report(v, "file size policy (docs/FILE_SIZES.md)");
}

/// The size scan is not vacuous: it sees every class, exempts the generated tables and the
/// fixtures, and the ratchet list is sorted out of real files.
#[test]
fn size_scanner_sees_the_workspace() {
    let all = sized_files();
    let class = |f: &str| all.iter().find(|(p, _)| rel(p) == f).map(|(_, c)| c.map(|c| c.class));
    assert_eq!(class("crates/rustmlx/src/eval.rs"), Some(Some("source")));
    assert_eq!(class("crates/kernels/src/msl/attention.metal"), Some(Some("metal")));
    assert_eq!(class("crates/rustmlx/tests/lora/main.rs"), Some(Some("test")));
    assert_eq!(class("crates/rustmlx/src/linear/tests.rs"), Some(Some("test")));
    assert_eq!(class("docs/FP_CONTRACT.md"), Some(Some("doc")));
    assert_eq!(class("README.md"), Some(Some("doc")));
    assert_eq!(class("scripts/gen_unicode_tables.py"), Some(Some("source")));
    assert_eq!(class("crates/rustmlx/src/tokenizer/unicode_tables.rs"), Some(None));
    assert!(all.iter().filter(|(_, c)| c.is_some()).count() > 120, "expected the workspace files");
}
