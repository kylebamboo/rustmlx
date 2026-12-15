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

/// Strip Rust / C / MSL line (`//`) and block (`/* ... */`) comments while preserving string
/// literals (`"..."` and raw `r#"..."#`) and line numbering (1-based). Block comments become spaces
/// so `#/* */define RX_MUTANT` cannot glue or split tokens silently.
fn strip_comments(text: &str) -> Vec<(usize, String)> {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            out.push(' ');
            i += 2;
            while i < bytes.len() {
                if bytes[i] == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                    i += 2;
                    break;
                }
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            continue;
        }
        if b == b'r' && i + 1 < bytes.len() && (bytes[i + 1] == b'"' || bytes[i + 1] == b'#') {
            let mut j = i + 1;
            let mut hashes = 0usize;
            while j < bytes.len() && bytes[j] == b'#' {
                hashes += 1;
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'"' {
                out.push_str(&text[i..=j]);
                i = j + 1;
                while i < bytes.len() {
                    out.push(bytes[i] as char);
                    if bytes[i] == b'"' && i + hashes < bytes.len() && bytes[i + 1..=i + hashes].iter().all(|&c| c == b'#') {
                        for _ in 0..hashes {
                            i += 1;
                            out.push('#');
                        }
                        i += 1;
                        break;
                    }
                    i += 1;
                }
                continue;
            }
        }
        if b == b'"' {
            out.push('"');
            i += 1;
            while i < bytes.len() {
                let c = bytes[i];
                out.push(c as char);
                i += 1;
                if c == b'\\' && i < bytes.len() {
                    out.push(bytes[i] as char);
                    i += 1;
                } else if c == b'"' {
                    break;
                }
            }
            continue;
        }
        out.push(b as char);
        i += 1;
    }
    out.lines().enumerate().map(|(idx, l)| (idx + 1, l.to_string())).collect()
}

/// Code with `//` and `/* ... */` comments removed while preserving string literals.
fn code_lines(p: &Path) -> Vec<(usize, String)> {
    strip_comments(&fs::read_to_string(p).unwrap())
}

/// Non-test production lines: skips dedicated unit-test files (`tests.rs`, `region_tests.rs`) and
/// skips ONLY the specific item/block annotated with `#[cfg(test)]` (resuming on subsequent
/// production items in the same file, e.g. `NodeEncoder` in `eval/schedule.rs` or `gguf_quant.rs`
/// after `#[cfg(test)] mod tests;`).
fn non_test_lines(p: &Path) -> Vec<(usize, String)> {
    if p.file_name().is_some_and(|n| n == "tests.rs" || n == "region_tests.rs") {
        return vec![];
    }
    let lines = code_lines(p);
    let mut v = vec![];
    #[derive(Copy, Clone, PartialEq)]
    enum Skip {
        None,
        WaitItem { attr_brackets: i32 },
        InBraces { depth: i32 },
    }
    let mut state = Skip::None;
    for (n, l) in lines {
        if state == Skip::None && !l.contains("#[cfg(test)]") {
            v.push((n, l));
            continue;
        }
        let bytes = l.as_bytes();
        let mut keep = String::new();
        let mut i = 0;
        while i < bytes.len() {
            match state {
                Skip::None => {
                    if l[i..].starts_with("#[cfg(test)]") {
                        i += "#[cfg(test)]".len();
                        state = Skip::WaitItem { attr_brackets: 0 };
                    } else {
                        keep.push(bytes[i] as char);
                        i += 1;
                    }
                }
                Skip::WaitItem { mut attr_brackets } => {
                    let c = bytes[i];
                    if c == b'"' {
                        i += 1;
                        while i < bytes.len() {
                            let sc = bytes[i];
                            i += 1;
                            if sc == b'\\' && i < bytes.len() {
                                i += 1;
                            } else if sc == b'"' {
                                break;
                            }
                        }
                        continue;
                    }
                    if attr_brackets > 0 {
                        if c == b'[' {
                            attr_brackets += 1;
                        } else if c == b']' {
                            attr_brackets -= 1;
                        }
                        i += 1;
                    } else if c == b'#' && i + 1 < bytes.len() && bytes[i + 1] == b'[' {
                        attr_brackets = 1;
                        i += 2;
                    } else if c == b';' {
                        state = Skip::None;
                        i += 1;
                    } else if c == b'{' {
                        state = Skip::InBraces { depth: 1 };
                        i += 1;
                    } else {
                        i += 1;
                    }
                    if let Skip::WaitItem { attr_brackets: ab } = &mut state {
                        *ab = attr_brackets;
                    }
                }
                Skip::InBraces { mut depth } => {
                    let c = bytes[i];
                    if c == b'"' {
                        i += 1;
                        while i < bytes.len() {
                            let sc = bytes[i];
                            i += 1;
                            if sc == b'\\' && i < bytes.len() {
                                i += 1;
                            } else if sc == b'"' {
                                break;
                            }
                        }
                        continue;
                    }
                    if c == b'{' {
                        depth += 1;
                    } else if c == b'}' {
                        depth -= 1;
                    }
                    i += 1;
                    state = if depth <= 0 { Skip::None } else { Skip::InBraces { depth } };
                }
            }
        }
        if !keep.trim().is_empty() {
            v.push((n, keep));
        }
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

/// Rule 6: `unsafe` exists only in the two FFI boundary crates (`crates/metal` for Objective-C /
/// Metal runtime calls, and `crates/capi` for exported `extern "C"` ABI entry points), which may
/// opt out of the workspace `unsafe_code` lint only at their crate root (`src/lib.rs`).
#[test]
fn unsafe_confined_to_metal_crate() {
    let mut v = vec![];
    for f in rust_files() {
        let r = rel(&f);
        let in_ffi_src = r.starts_with("crates/metal/src/") || r.starts_with("crates/capi/src/");
        let is_ffi_root = r == "crates/metal/src/lib.rs" || r == "crates/capi/src/lib.rs";
        for (n, l) in code_lines(&f) {
            if l.contains("allow(unsafe_code)") && !is_ffi_root {
                v.push(format!("{r}:{n}: unsafe_code opt-out outside crates/{{metal,capi}}/src/lib.rs"));
            }
            let has_unsafe = ["unsafe {", "unsafe fn", "unsafe impl", "unsafe extern", "unsafe trait", "unsafe("].iter().any(|k| l.contains(k));
            if has_unsafe && !in_ffi_src {
                v.push(format!("{r}:{n}: `unsafe` outside crates/{{metal,capi}}/src"));
            }
        }
    }
    report(v, "unsafe code is confined to the metal and capi FFI boundary crates");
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
    // T1 fast shaders (`msl/fast/`) are isolated from T2 and checked by `t1_isolation.rs`.
    msl.retain(|f| !f.components().any(|c| c.as_os_str() == "fast"));
    // Also scan runtime-generated fused MSL emitter sources.
    for gen_rs in ["crates/rustmlx/src/fuse/msl.rs", "crates/rustmlx/src/fuse/rope.rs"] {
        let p = root().join(gen_rs);
        if p.exists() {
            msl.push(p);
        }
    }
    let banned = [
        "exp", "exp2", "exp10", "log", "log2", "log10", "tanh", "tan", "pow", "powr",
        "sin", "cos", "sincos", "asin", "acos", "atan", "atan2", "sinh", "cosh", "erf", "sigmoid",
    ];
    let mut v = vec![];
    for f in &msl {
        let is_rs = f.extension().is_some_and(|e| e == "rs");
        let lines = if is_rs {
            fs::read_to_string(f)
                .unwrap()
                .lines()
                .enumerate()
                .map(|(i, l)| (i + 1, l.split("//").next().unwrap_or("").to_string()))
                .collect()
        } else {
            code_lines(f)
        };
        for (n, l) in lines {
            for ns in ["fast::", "precise::", "metal::exp", "metal::log", "metal::sin", "metal::cos", "metal::tanh"] {
                if l.contains(ns) {
                    v.push(format!("{}:{n}: `{ns}` (Metal math library)", rel(f)));
                }
            }
            // bare calls like `exp(` or `exp (` not preceded by an identifier char (so rx_exp( is fine)
            let b = l.as_bytes();
            for name in banned {
                let mut start = 0;
                while let Some(i) = l[start..].find(name) {
                    let at = start + i;
                    let after = at + name.len();
                    let prev_ok = at == 0 || !(b[at - 1].is_ascii_alphanumeric() || b[at - 1] == b'_');
                    let next_non_ws = b[after..].iter().copied().find(|c| !c.is_ascii_whitespace());
                    let word_end = after == b.len() || !(b[after].is_ascii_alphanumeric() || b[after] == b'_');
                    if prev_ok && word_end && next_non_ws == Some(b'(') {
                        v.push(format!("{}:{n}: Metal library `{name}(`; use the owned rx_ version", rel(f)));
                    }
                    start = after;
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

/// `text` with `//` and `/* ... */` comments removed, numbered from 1 (as [`code_lines`]).
fn code_of(text: &str) -> Vec<(usize, String)> {
    strip_comments(text)
}

/// Violations of the fold-mutant isolation rules in Rust and MSL sources, each given as
/// (workspace-relative path, text). A pure function, so the rule itself is mutation-checked
/// (`fold_mutant_policy_catches_each_forbidden_form`):
/// - `RX_MUTANT` appears in Rust only in integration tests and inside the body of
///   `kernels::Context::new_fold_mutant` (so never in `full_source`, `generated_source`,
///   `Context::new` or anything else that builds the process library), and that body has it;
/// - the hooks are called only from integration tests;
/// - MSL has exactly one `#define RX_MUTANT 0` (whitespace normalised, `#  define` included),
///   no other `#define` of it and no `#undef` of it.
fn fold_mutant_violations(rust: &[(String, String)], msl: &[(String, String)]) -> Vec<String> {
    const HOOK_FILE: &str = "crates/kernels/src/lib.rs";
    let mut v = vec![];
    let mut in_hook_seen = false;
    for (r, text) in rust {
        let test = r.contains("/tests/");
        let (mut depth, mut in_hook) = (0i64, false);
        for (n, l) in code_of(text) {
            if r == HOOK_FILE && l.contains("fn new_fold_mutant(") {
                (in_hook, depth) = (true, 0);
            }
            if l.contains("RX_MUTANT") && !test {
                if r == HOOK_FILE && in_hook {
                    in_hook_seen = true;
                } else {
                    v.push(format!("{r}:{n}: `RX_MUTANT` outside `Context::new_fold_mutant`'s body"));
                }
            }
            if in_hook {
                depth += l.matches('{').count() as i64 - l.matches('}').count() as i64;
                if depth <= 0 && l.contains('}') {
                    in_hook = false;
                }
            }
            for hook in ["new_fold_mutant", "eval_with_fold_mutant"] {
                let is_def = l.contains(&format!("fn {hook}"))
                    || (r == "crates/rustmlx/src/lib.rs" && l.contains("\"eval_with_fold_mutant: not a fold-mutant context\""));
                if l.contains(hook) && !test && !is_def {
                    v.push(format!("{r}:{n}: `{hook}` referenced outside an integration test"));
                }
            }
        }
    }
    if !in_hook_seen {
        v.push(format!("{HOOK_FILE}: `new_fold_mutant` no longer defines `RX_MUTANT` (stale rule?)"));
    }
    let mut defaults = 0;
    for (r, text) in msl {
        for (n, l) in code_of(text) {
            let Some(d) = l.trim_start().strip_prefix('#') else { continue };
            let words: Vec<&str> = d.split_whitespace().collect();
            match words.as_slice() {
                ["define", "RX_MUTANT", "0"] => defaults += 1,
                ["define", "RX_MUTANT", ..] => v.push(format!("{r}:{n}: `{}` (only the default 0 may be defined in MSL)", l.trim())),
                ["undef", "RX_MUTANT", ..] => v.push(format!("{r}:{n}: `{}` (RX_MUTANT may not be undefined)", l.trim())),
                _ => {}
            }
        }
    }
    if defaults != 1 {
        v.push(format!("expected exactly one `#define RX_MUTANT 0` default in MSL, found {defaults}"));
    }
    v
}

/// (workspace-relative path, text) of each source file.
type Sources = Vec<(String, String)>;

fn fold_mutant_sources() -> (Sources, Sources) {
    let rust = rust_files().iter().map(|f| (rel(f), fs::read_to_string(f).unwrap())).collect();
    let mut msl = vec![];
    files(&root().join("crates/kernels/src/msl"), "metal", &mut msl);
    // T1 fast shaders (`msl/fast/`) are isolated from T2 and checked by `t1_isolation.rs`.
    msl.retain(|f| !f.components().any(|c| c.as_os_str() == "fast"));
    (rust, msl.iter().map(|f| (rel(f), fs::read_to_string(f).unwrap())).collect())
}

/// Mutation-testing hooks stay test-only (docs/MUTATION.md): the MSL fold mutants are `#if`
/// branches that only a `kernels::Context::new_fold_mutant` library enables.
#[test]
fn fold_mutant_hooks_are_test_only() {
    let (rust, msl) = fold_mutant_sources();
    report(fold_mutant_violations(&rust, &msl), "fold-mutant hooks are test-only");
}

/// The rule above catches each forbidden form, injected into the real sources.
#[test]
fn fold_mutant_policy_catches_each_forbidden_form() {
    let (rust, msl) = fold_mutant_sources();
    assert!(fold_mutant_violations(&rust, &msl).is_empty());
    let patch = |files: &[(String, String)], path: &str, anchor: &str, insert: &str| -> Vec<(String, String)> {
        let mut out = files.to_vec();
        let f = out.iter_mut().find(|(r, _)| r == path).unwrap();
        assert_eq!(f.1.matches(anchor).count(), 1, "{path}: anchor `{anchor}`");
        f.1 = f.1.replace(anchor, &format!("{anchor}\n{insert}"));
        out
    };
    let lib = "crates/kernels/src/lib.rs";
    let rust_cases = [
        (lib, "pub fn full_source() -> String {", "    let _ = \"#define RX_MUTANT 1\";"),
        (lib, "pub fn generated_source() -> String {", "    let _ = \"#define RX_MUTANT 1\";"),
        (lib, "    pub fn new() -> Result<Self> {", "        let _ = \"RX_MUTANT\";"),
        (lib, "    pub fn fold_mutant(&self) -> u32 {", "        let _ = \"RX_MUTANT\";"),
        ("crates/rustmlx/src/eval.rs", "use std::sync::Arc;", "const _: &str = \"RX_MUTANT\";"),
        ("crates/rustmlx/src/lib.rs", "use std::sync::OnceLock;", "fn _m() { let _ = kernels::Context::new_fold_mutant(1); }"),
        ("crates/rustmlx/src/moe/dispatch.rs", "use std::sync::Arc;", "fn _e(c: &kernels::Context) { let _ = crate::eval_with_fold_mutant(c, &[]); }"),
    ];
    for (path, anchor, insert) in rust_cases {
        assert!(!fold_mutant_violations(&patch(&rust, path, anchor, insert), &msl).is_empty(), "not caught: {insert} in {path}");
    }
    let mm = "crates/kernels/src/msl/matmul.metal";
    let msl_cases = ["#define RX_MUTANT 3", "#  define   RX_MUTANT 3", "\t#define\tRX_MUTANT\t2", "#/* */define RX_MUTANT 2", "#undef RX_MUTANT", "# undef  RX_MUTANT", "#/* */undef RX_MUTANT", "#define RX_MUTANT 0"];
    for insert in msl_cases {
        assert!(!fold_mutant_violations(&rust, &patch(&msl, mm, "#define RX_QSEG 256u", insert)).is_empty(), "not caught: {insert:?}");
    }
    let mut no_default = msl.clone();
    no_default.iter_mut().for_each(|f| f.1 = f.1.replace("#define RX_MUTANT 0", ""));
    assert!(!fold_mutant_violations(&rust, &no_default).is_empty(), "a missing default not caught");
    // the hook's own define is allowed; removing it is reported as a stale rule
    let mut no_hook = rust.clone();
    no_hook.iter_mut().filter(|f| f.0 == lib).for_each(|f| f.1 = f.1.replace("#define RX_MUTANT {mutant}", "{mutant}"));
    assert!(!fold_mutant_violations(&no_hook, &msl).is_empty(), "a hook without the define not reported");
}

/// The policy checks themselves must be able to fail (guards against a vacuous scan).
#[test]
fn scanner_sees_the_workspace() {
    let rs = rust_files();
    assert!(rs.iter().any(|f| rel(f) == "crates/metal/src/objc.rs"));
    assert!(rs.len() > 15, "expected the workspace sources, found {}", rs.len());
    assert!(code_lines(&root().join("crates/metal/src/objc.rs")).iter().any(|(_, l)| l.contains("objc_msgSend")));
    // Verify non_test_lines resumes after inline #[cfg(test)] items instead of blinding the rest of the file.
    let sched = non_test_lines(&root().join("crates/rustmlx/src/eval/schedule.rs"));
    assert!(sched.iter().any(|(_, l)| l.contains("struct NodeEncoder")), "non_test_lines missed NodeEncoder in schedule.rs");
    let gq = non_test_lines(&root().join("crates/reference/src/gguf_quant.rs"));
    assert!(gq.len() > 300, "non_test_lines truncated gguf_quant.rs after #[cfg(test)] mod tests; (got {})", gq.len());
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
            // eval.rs, or its submodules once it is split (docs/FILE_SIZES.md)
            let in_eval = r == "crates/rustmlx/src/eval.rs" || r.starts_with("crates/rustmlx/src/eval/");
            let no_alias = !l.contains("ComputeEncoder as");
            let ok = in_eval && no_alias && allowed_eval_lines.iter().any(|a| l.trim_start().starts_with(a));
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
    // every runtime source, so the check follows NodeEncoder when eval.rs is split
    let mut src = vec![];
    files(&root().join("crates/rustmlx/src"), "rs", &mut src);
    assert!(src.iter().any(|f| fs::read_to_string(f).unwrap().contains("struct NodeEncoder")));
    let mut v = vec![];
    for f in src {
        let joined: String = non_test_lines(&f).into_iter().map(|(_, l)| l).collect::<Vec<_>>().join(" ");
        let collapsed: String = joined.split_whitespace().collect::<Vec<_>>().join(" ");
        if collapsed.contains(" for NodeEncoder") {
            v.push(format!("{}: trait impl `for NodeEncoder` found", rel(&f)));
        }
    }
    report(v, "NodeEncoder must have no trait impls (in particular no Deref/AsRef/Borrow to ComputeEncoder)");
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
/// three lines, e.g. the tokenizer's Unicode and llama.cpp tables).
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

/// docs/FP_CONTRACT_LINEAR_ATTENTION.md: the gated delta rule's recurrence is the only schedule
/// allowed to run. `linear_attention.metal` holds exactly one kernel (the recurrence, one
/// instantiation per number of state elements per lane), so a second schedule, e.g. a chunkwise
/// prefill, cannot appear without changing this check and the contract. The one other entry
/// point is `gdr_params_layout`, which only echoes the parameter struct for a layout test.
#[test]
fn gated_delta_rule_has_one_schedule() {
    let f = root().join("crates/kernels/src/msl/linear_attention.metal");
    let code: Vec<(usize, String)> = code_lines(&f);
    let kernels = code.iter().filter(|(_, l)| l.contains("[[kernel]]")).count();
    assert_eq!(kernels, 1, "linear_attention.metal must have exactly one kernel (the recurrence)");
    let plain: Vec<&String> = code.iter().map(|(_, l)| l).filter(|l| l.contains("kernel void")).collect();
    assert!(
        plain.len() == 1 && plain[0].contains("kernel void gdr_params_layout("),
        "linear_attention.metal: the only plain `kernel void` is the layout echo: {plain:?}"
    );
    for (n, l) in code.iter().filter(|(_, l)| l.contains("RX_INSTANTIATE(")) {
        assert!(l.contains("\"gdr_f32_e") && l.contains(", rx_gdr_f32,"), "line {n}: only the recurrence may be instantiated: {l}");
    }
}

/// Every text `model_type` the loaders name (the dense, MoE and hybrid config parsers and the
/// GGUF/HF architecture maps) has a default partial RoPE factor in `rope::DEFAULT_PARTIAL_FACTORS`,
/// unless the loader only names it to refuse it: a new architecture cannot be added without
/// deciding how much of each head it rotates.
#[test]
fn model_types_the_loaders_accept_have_a_partial_factor() {
    let rope = fs::read_to_string(root().join("crates/rustmlx/src/rope.rs")).unwrap();
    let table = &rope[rope.find("pub const DEFAULT_PARTIAL_FACTORS").unwrap()..];
    let table = &table[..table.find("];").unwrap()];
    let quoted = |s: &str| -> Vec<String> { s.split('"').skip(1).step_by(2).map(str::to_string).collect() };
    let known = quoted(table);
    assert!(known.contains(&"qwen3".to_string()) && known.contains(&"qwen3_5_text".to_string()), "table parse: {known:?}");
    // named by a loader only to be refused (docs/LINEAR_ATTENTION.md, hf_to_gguf/tensors.rs)
    let refused = ["qwen3_next", "qwen4", "qwen3-reranker", "qwen3-vl-reranker"];
    let mut v = vec![];
    let mut src = vec![];
    files(&root().join("crates/rustmlx/src"), "rs", &mut src);
    for p in src {
        let r = rel(&p);
        if r == "crates/rustmlx/src/rope.rs"
            || r.starts_with("crates/rustmlx/src/bin/")
            || r.starts_with("crates/rustmlx/src/tokenizer/")
            || r == "crates/rustmlx/src/hf_to_gguf/tokenizer.rs"
        {
            continue;
        }
        for (n, l) in non_test_lines(&p) {
            for q in quoted(&l) {
                if q.ends_with('_') {
                    continue;
                }
                let model_type = ["qwen", "llama", "mistral", "mixtral", "phi", "bert", "nomic", "inkling", "muse", "gemma"].iter().any(|px| q.starts_with(px))
                    && q.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-');
                if model_type && !known.contains(&q) && !refused.contains(&q.as_str()) {
                    v.push(format!("{r}:{n}: model_type {q:?} has no entry in rope::DEFAULT_PARTIAL_FACTORS"));
                }
            }
        }
    }
    report(v, "every model_type a loader accepts needs a default partial RoPE factor");
}
