#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Source-level policy checks (std only). Each test names the rule it guards.
//! Comments are stripped before matching, so docs may mention forbidden names.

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

/// Code with `//` line comments removed (naive: good enough for this codebase, which
/// never puts `//` inside string literals on lines these checks care about).
fn code_lines(p: &Path) -> Vec<(usize, String)> {
    fs::read_to_string(p)
        .unwrap()
        .lines()
        .enumerate()
        .map(|(i, l)| (i + 1, l.split("//").next().unwrap_or("").to_string()))
        .collect()
}

/// Code before the first `#[cfg(test)]` (unit tests are exempt from some rules).
fn non_test_lines(p: &Path) -> Vec<(usize, String)> {
    let mut v = vec![];
    for (n, l) in code_lines(p) {
        if l.contains("#[cfg(test)]") {
            break;
        }
        v.push((n, l));
    }
    v
}

/// All workspace Rust sources except this policy crate (whose string literals name the
/// forbidden patterns).
fn rust_files() -> Vec<PathBuf> {
    let mut v = vec![];
    files(&root().join("crates"), "rs", &mut v);
    v.retain(|f| !rel(f).starts_with("crates/policy/"));
    v
}

fn report(violations: Vec<String>, rule: &str) {
    assert!(violations.is_empty(), "{rule}:\n  {}", violations.join("\n  "));
}

/// Rule 1: zero external crates. Every dependency is a path dependency and the lockfile
/// references no registry or git source.
#[test]
fn no_external_dependencies() {
    let mut v = vec![];
    let mut tomls = vec![root().join("Cargo.toml")];
    files(&root().join("crates"), "toml", &mut tomls);
    for t in tomls {
        let mut in_deps = false;
        for (n, line) in fs::read_to_string(&t).unwrap().lines().enumerate() {
            let l = line.trim();
            if l.starts_with('[') {
                in_deps = l.contains("dependencies");
                continue;
            }
            if in_deps && !l.is_empty() && !l.starts_with('#') && !l.contains("path =") {
                v.push(format!("{}:{}: non-path dependency `{l}`", rel(&t), n + 1));
            }
        }
    }
    let lock = fs::read_to_string(root().join("Cargo.lock")).unwrap();
    for (n, l) in lock.lines().enumerate() {
        if l.trim_start().starts_with("source =") {
            v.push(format!("Cargo.lock:{}: external source `{}`", n + 1, l.trim()));
        }
    }
    report(v, "external dependencies are not allowed");
}

/// Rule 2: raw message sending is reinterpreted in exactly one private file.
#[test]
fn objc_msgsend_confined_to_private_objc_module() {
    let allowed = "crates/metal/src/objc.rs";
    let mut v = vec![];
    for f in rust_files() {
        if rel(&f) == allowed {
            continue;
        }
        for (n, l) in code_lines(&f) {
            for needle in ["objc_msgSend", "msg_send_fn", "transmute"] {
                if l.contains(needle) {
                    v.push(format!("{}:{n}: `{needle}` outside {allowed}", rel(&f)));
                }
            }
        }
    }
    report(v, "raw objc_msgSend/transmute must stay in the private objc module");
}

/// Rule 6: `unsafe` exists only in the metal crate, which is the only crate that may opt
/// out of the workspace `unsafe_code` lint (and only at its root).
#[test]
fn unsafe_confined_to_metal_crate() {
    let mut v = vec![];
    for f in rust_files() {
        let r = rel(&f);
        let in_metal_src = r.starts_with("crates/metal/src/");
        for (n, l) in code_lines(&f) {
            if l.contains("allow(unsafe_code)") && r != "crates/metal/src/lib.rs" {
                v.push(format!("{r}:{n}: unsafe_code opt-out outside crates/metal/src/lib.rs"));
            }
            let has_unsafe = ["unsafe {", "unsafe fn", "unsafe impl", "unsafe extern", "unsafe trait"].iter().any(|k| l.contains(k));
            if has_unsafe && !in_metal_src {
                v.push(format!("{r}:{n}: `unsafe` outside crates/metal/src"));
            }
        }
    }
    report(v, "unsafe code is confined to the metal crate");
}

/// Every crate inherits the workspace lints (deny unsafe_code / unwrap / expect /
/// undocumented unsafe blocks).
#[test]
fn every_crate_uses_workspace_lints() {
    let mut tomls = vec![];
    files(&root().join("crates"), "toml", &mut tomls);
    let v: Vec<String> = tomls
        .iter()
        .filter(|t| t.file_name().is_some_and(|n| n == "Cargo.toml"))
        .filter(|t| !fs::read_to_string(t).unwrap().replace(' ', "").contains("[lints]\nworkspace=true"))
        .map(|t| format!("{} lacks `[lints] workspace = true`", rel(t)))
        .collect();
    report(v, "all crates must inherit workspace lints");
}

/// Rule 4: reference functions compute only through `reference::ops`: no direct calls
/// to f32 math methods outside ops.rs (non-test code).
#[test]
fn reference_math_goes_through_ops() {
    let dir = root().join("crates/reference/src");
    let mut v = vec![];
    let mut fs_ = vec![];
    files(&dir, "rs", &mut fs_);
    for f in fs_ {
        if f.file_name().is_some_and(|n| n == "ops.rs") {
            continue;
        }
        for (n, l) in non_test_lines(&f) {
            for m in [".mul_add(", ".sqrt()", ".exp()", ".ln()", ".powf(", ".powi(", ".recip()", ".round_ties_even()"] {
                if l.contains(m) {
                    v.push(format!("{}:{n}: `{m}` outside reference::ops", rel(&f)));
                }
            }
        }
    }
    report(v, "reference arithmetic must use reference::ops");
}

/// FP contract: kernels never call the Metal math library for transcendentals, never
/// use fast/precise namespaces, and the prelude keeps both pragmas.
#[test]
fn msl_uses_owned_transcendentals_and_contract_pragmas() {
    let mut msl = vec![];
    files(&root().join("crates/kernels/src/msl"), "metal", &mut msl);
    let banned = ["exp", "exp2", "log", "log2", "tanh", "pow", "powr", "sin", "cos", "erf", "sigmoid"];
    let mut v = vec![];
    for f in &msl {
        for (n, l) in code_lines(f) {
            for ns in ["fast::", "precise::", "metal::exp", "metal::log"] {
                if l.contains(ns) {
                    v.push(format!("{}:{n}: `{ns}` (Metal math library)", rel(f)));
                }
            }
            // bare calls like `exp(` not preceded by an identifier char (so rx_exp( is fine)
            let b = l.as_bytes();
            for name in banned {
                let pat = format!("{name}(");
                let mut start = 0;
                while let Some(i) = l[start..].find(&pat) {
                    let at = start + i;
                    let prev_ok = at == 0 || !(b[at - 1].is_ascii_alphanumeric() || b[at - 1] == b'_');
                    if prev_ok {
                        v.push(format!("{}:{n}: Metal library `{name}(`; use the owned rx_ version", rel(f)));
                    }
                    start = at + pat.len();
                }
            }
        }
    }
    let prelude = fs::read_to_string(root().join("crates/kernels/src/msl/prelude.metal")).unwrap();
    for p in ["#pragma METAL fp math_mode(safe)", "#pragma METAL fp contract(off)"] {
        if !prelude.contains(p) {
            v.push(format!("prelude.metal is missing `{p}`"));
        }
    }
    report(v, "MSL must follow the FP contract");
}

/// The policy checks themselves must be able to fail (guards against a vacuous scan).
#[test]
fn scanner_sees_the_workspace() {
    let rs = rust_files();
    assert!(rs.iter().any(|f| rel(f) == "crates/metal/src/objc.rs"));
    assert!(rs.len() > 15, "expected the workspace sources, found {}", rs.len());
    assert!(code_lines(&root().join("crates/metal/src/objc.rs")).iter().any(|(_, l)| l.contains("objc_msgSend")));
}

/// The raw Metal compute encoder is confined to eval.rs's batch/node encoders. Every GPU
/// dispatch in the runtime goes through `eval::NodeEncoder`, which inserts the barrier between
/// one node's dispatches under the concurrent scheduler; a function taking `&ComputeEncoder`
/// would skip it (this happened once: flash attention gave NaN at merge). Allowed in
/// eval.rs only on the lines that define `OpenBatch`'s encoder and `NodeEncoder` itself.
#[test]
fn raw_compute_encoder_confined_to_the_scheduler() {
    let allowed_eval_lines = [
        "use kernels::metal::{",
        "enc: Option<ComputeEncoder>,",
        "fn encoder(&self) -> Result<&ComputeEncoder> {",
        "enc: &'a ComputeEncoder,",
        "fn new(enc: &'a ComputeEncoder) -> NodeEncoder<'a> {",
    ];
    let mut v = vec![];
    let mut src = vec![];
    files(&root().join("crates/rustmlx/src"), "rs", &mut src);
    for f in src {
        let r = rel(&f);
        for (n, l) in non_test_lines(&f) {
            if !l.contains("ComputeEncoder") {
                continue;
            }
            let ok = r == "crates/rustmlx/src/eval.rs" && allowed_eval_lines.iter().any(|a| l.trim_start().starts_with(a));
            if !ok {
                v.push(format!("{r}:{n}: {}", l.trim()));
            }
        }
    }
    report(v, "the raw ComputeEncoder may only be used by eval.rs's OpenBatch/NodeEncoder (dispatch through NodeEncoder)");
}

/// The node encoder has no trait impl at all (no Deref, AsRef, Borrow, From/Into to the raw
/// encoder, nothing): the only way to reach the raw encoder from a node's encoder would be
/// such an impl, which is exactly how the flash-attention bug compiled. Only inherent
/// `impl NodeEncoder` blocks are allowed.
#[test]
fn node_encoder_has_no_trait_impls() {
    let f = root().join("crates/rustmlx/src/eval.rs");
    let v: Vec<String> = non_test_lines(&f)
        .into_iter()
        .filter(|(_, l)| {
            let t = l.trim_start();
            t.starts_with("impl") && t.contains(" for NodeEncoder")
        })
        .map(|(n, l)| format!("crates/rustmlx/src/eval.rs:{n}: {}", l.trim()))
        .collect();
    report(v, "NodeEncoder must have no trait impls (in particular no Deref/AsRef/Borrow to ComputeEncoder)");
}
