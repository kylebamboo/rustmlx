//! Static Metal shader hygiene policy for `crates/kernels/src/msl/`.
//!
//! Runs automatically in `cargo test -p policy` (`make check` and pre-commit hook) with zero
//! external dependencies. Prevents regressions into scalar cast/vector anti-patterns, unclamped
//! `fast::tanh` NaN overflows, raw `metal::` transcendentals, and `volatile` qualifiers.
//!
//! Any intentional exception can be annotated inline with `// lint: allow-<rule>`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn collect_metal(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else { return };
    let mut paths: Vec<_> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
    paths.sort();
    for p in paths {
        if p.is_dir() {
            collect_metal(&p, out);
        } else if p.extension().is_some_and(|e| e == "metal") {
            out.push(p);
        }
    }
}

fn strip_comments(line: &str, in_block: &mut bool) -> String {
    let mut code = String::with_capacity(line.len());
    let bytes = line.as_bytes();
    let mut j = 0;
    while j < bytes.len() {
        if *in_block {
            if j + 1 < bytes.len() && bytes[j] == b'*' && bytes[j + 1] == b'/' {
                *in_block = false;
                j += 2;
            } else {
                j += 1;
            }
        } else if j + 1 < bytes.len() && bytes[j] == b'/' && bytes[j + 1] == b'/' {
            break;
        } else if j + 1 < bytes.len() && bytes[j] == b'/' && bytes[j + 1] == b'*' {
            *in_block = true;
            j += 2;
        } else {
            code.push(bytes[j] as char);
            j += 1;
        }
    }
    code
}

fn lint_source(rel: &str, text: &str, is_fast: bool) -> Vec<String> {
    let mut hits = Vec::new();
    let mut in_block = false;
    let banned_metal_math = ["metal::exp(", "metal::log(", "metal::pow(", "metal::tanh(", "metal::erf("];

    for (idx, line) in text.lines().enumerate() {
        let code = strip_comments(line, &mut in_block);
        let lineno = idx + 1;

        for pat in banned_metal_math {
            if code.contains(pat) && !line.contains("lint: allow-metal-math") {
                hits.push(format!(
                    "{rel}:{lineno}: `{pat}` forbidden (use owned `rx_*` in T2 or `fast::*` in T1)"
                ));
            }
        }

        if !is_fast {
            continue;
        }

        // 1. Scalar unpacking of a 4-wide vector via `t1_to_f32(v[0])` inside `float4(...)`
        //    instead of native vector `float4(v)`.
        if code.contains("float4(")
            && code.contains("t1_to_f32(")
            && code.contains("[0]")
            && !line.contains("lint: allow-scalar-cast")
        {
            hits.push(format!(
                "{rel}:{lineno}: scalar `float4(t1_to_f32(...[0]), ...)` cast; use native `float4(vec)`"
            ));
        }

        // 2. C++ `static_cast<float|half>` in T1 shaders (prefer native Metal vector/scalar casts).
        if (code.contains("static_cast<float") || code.contains("static_cast<half"))
            && !line.contains("lint: allow-static-cast")
        {
            hits.push(format!(
                "{rel}:{lineno}: `static_cast<float|half>` in T1 shader; use native Metal conversion"
            ));
        }

        // 3. Unclamped `fast::tanh(...)` overflows to NaN for |x| > 44.36 under MathMode::Fast.
        if code.contains("fast::tanh(")
            && !code.contains("fast::tanh(clamp(")
            && !line.contains("lint: allow-unclamped-tanh")
        {
            hits.push(format!(
                "{rel}:{lineno}: unclamped `fast::tanh(...)` overflows to NaN under MathMode::Fast; wrap input in `clamp(..., -15.0f, 15.0f)`"
            ));
        }

        // 4. `volatile` in T1 compute kernels (never needed on thread-private data).
        if code.contains("volatile ") && !line.contains("lint: allow-volatile") {
            hits.push(format!("{rel}:{lineno}: `volatile` qualifier forbidden in T1 shader"));
        }
    }
    hits
}

#[test]
fn msl_shaders_pass_hygiene_lints() {
    let root = root();
    let msl_dir = root.join("crates/kernels/src/msl");
    let mut files = Vec::new();
    collect_metal(&msl_dir, &mut files);
    assert!(!files.is_empty(), "shader scanner found no .metal files");

    let mut violations = Vec::new();
    for f in &files {
        let is_fast = f.components().any(|c| c.as_os_str() == "fast");
        let rel = f.strip_prefix(&root).unwrap_or(f).display().to_string();
        let text = fs::read_to_string(f).unwrap();
        violations.extend(lint_source(&rel, &text, is_fast));
    }

    assert!(
        violations.is_empty(),
        "Metal shader lint violations ({}):\n{}",
        violations.len(),
        violations.join("\n")
    );
}

#[test]
fn shader_lint_catches_each_forbidden_pattern() {
    let bad = r#"
        float4 a = float4(t1_to_f32(v[0]), t1_to_f32(v[1]), t1_to_f32(v[2]), t1_to_f32(v[3]));
        float b = static_cast<float>(x);
        float c = fast::tanh(inner);
        float d = metal::exp(x);
        volatile float e = 1.0f;
    "#;
    let hits = lint_source("synthetic.metal", bad, true);
    assert_eq!(hits.len(), 5, "expected 5 lint hits, got: {hits:?}");

    let suppressed = r#"
        float4 a = float4(t1_to_f32(v[0]), t1_to_f32(v[1]), t1_to_f32(v[2]), t1_to_f32(v[3])); // lint: allow-scalar-cast
        float b = static_cast<float>(x); // lint: allow-static-cast
        float c = fast::tanh(inner); // lint: allow-unclamped-tanh
        float d = metal::exp(x); // lint: allow-metal-math
        volatile float e = 1.0f; // lint: allow-volatile
    "#;
    let sup_hits = lint_source("synthetic.metal", suppressed, true);
    assert!(sup_hits.is_empty(), "suppressions failed: {sup_hits:?}");
}
