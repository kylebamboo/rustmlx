#![allow(clippy::unwrap_used, clippy::expect_used, dead_code)]
//! Shared fixtures for the `crates/capi` C / Python ABI integration tests.

use rustmlx::gguf::{GgmlType, Value};
use rustmlx::gguf_write::{GgufWriter, TensorSpec};
use std::path::{Path, PathBuf};
use std::process::Command;

pub fn gt_f32(name: &str, v: &[f32], shape: &[usize]) -> (TensorSpec, Vec<u8>) {
    assert_eq!(v.len(), shape.iter().product::<usize>(), "{name}");
    (
        TensorSpec {
            name: name.into(),
            ty: GgmlType::F32,
            dims: shape.iter().rev().copied().collect(),
        },
        v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    )
}

pub fn write_gguf(path: &Path, md: &[(String, Value)], ts: &[(TensorSpec, Vec<u8>)]) {
    let specs: Vec<TensorSpec> = ts.iter().map(|(s, _)| s.clone()).collect();
    let f = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    let mut w = GgufWriter::new(f, md, specs).unwrap();
    for (_, data) in ts {
        w.write_tensor(data).unwrap();
    }
    w.finish().unwrap();
}

pub fn find_or_build_cdylib(manifest_dir: &Path) -> PathBuf {
    let repo_root = manifest_dir.join("../..").canonicalize().unwrap();
    let dylib_name = if cfg!(target_os = "macos") {
        "librustmlx_capi.dylib"
    } else if cfg!(target_os = "windows") {
        "rustmlx_capi.dll"
    } else {
        "librustmlx_capi.so"
    };
    let is_release = !cfg!(debug_assertions);
    let mut build_cmd = Command::new(env!("CARGO"));
    build_cmd
        .args(["build", "--manifest-path"])
        .arg(repo_root.join("Cargo.toml"))
        .args(["-p", "rustmlx-capi", "--lib"]);
    if is_release {
        build_cmd.arg("--release");
    }
    let status = build_cmd.status().unwrap();
    assert!(status.success(), "cargo build -p rustmlx-capi --lib failed");
    let profiles = if is_release {
        ["release", "debug"]
    } else {
        ["debug", "release"]
    };
    // the target directory: CARGO_TARGET_DIR if set, else cargo's own answer, else `<repo>/target`
    let mut targets = Vec::new();
    if let Some(t) = std::env::var_os("CARGO_TARGET_DIR") {
        targets.push(PathBuf::from(t));
    }
    if let Ok(out) = Command::new(env!("CARGO")).args(["metadata", "--format-version", "1", "--no-deps", "--manifest-path"]).arg(repo_root.join("Cargo.toml")).output() {
        let json = String::from_utf8_lossy(&out.stdout);
        if let Some(dir) = json.split("\"target_directory\":\"").nth(1).and_then(|r| r.split('"').next()) {
            targets.push(PathBuf::from(dir));
        }
    }
    targets.push(repo_root.join("target"));
    for profile in profiles {
        for t in &targets {
            let p = t.join(profile).join(dylib_name);
            if p.is_file() {
                return p;
            }
        }
    }
    panic!("could not locate built {dylib_name}");
}

/// A Q8_0 GGUF tensor of row-major `shape` (last dim a multiple of 32).
pub fn gt_q8(name: &str, v: &[f32], shape: &[usize]) -> (TensorSpec, Vec<u8>) {
    let k = *shape.last().unwrap();
    (
        TensorSpec {
            name: name.into(),
            ty: GgmlType::Q8_0,
            dims: shape.iter().rev().copied().collect(),
        },
        rustmlx::gguf_quantize::encode(GgmlType::Q8_0, v, k, 1, None).unwrap(),
    )
}

/// Deterministic LCG values uniform in `[-scale, scale)`.
pub fn lcg_vec(state: &mut u64, n: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((*state >> 40) as f32) / ((1u64 << 24) as f32);
            (2.0 * u - 1.0) * scale
        })
        .collect()
}

/// A one-layer synthetic Phi-4 (`phi3`) GGUF (vocab 16, hidden 32, Q8_0 block projections so
/// `ExecMode::Fast` takes the T1 kernels) and a GGUF LoRA adapter for it on `attn_output` and
/// `ffn_down` (rank 4, alpha 8).
pub fn write_phi4_and_lora(model: &Path, lora: &Path, seed: u64) {
    let mut st = seed;
    let (v, d, h, kv, hd, inter, r) = (16usize, 32, 4, 2, 8, 64, 4);
    let qkv = h * hd + 2 * kv * hd;
    let md = vec![
        ("general.architecture".into(), Value::String("phi3".into())),
        ("phi3.embedding_length".into(), Value::U32(d as u32)),
        ("phi3.feed_forward_length".into(), Value::U32(inter as u32)),
        ("phi3.block_count".into(), Value::U32(1)),
        ("phi3.attention.head_count".into(), Value::U32(h as u32)),
        ("phi3.attention.head_count_kv".into(), Value::U32(kv as u32)),
        (
            "phi3.attention.layer_norm_rms_epsilon".into(),
            Value::F32(1e-5),
        ),
        ("phi3.rope.freq_base".into(), Value::F32(250_000.0)),
        ("phi3.vocab_size".into(), Value::U32(v as u32)),
    ];
    let ts = vec![
        gt_f32("token_embd.weight", &lcg_vec(&mut st, v * d, 0.5), &[v, d]),
        gt_f32("output_norm.weight", &vec![1.0; d], &[d]),
        gt_f32("output.weight", &lcg_vec(&mut st, v * d, 0.5), &[v, d]),
        gt_f32("blk.0.attn_norm.weight", &vec![1.0; d], &[d]),
        gt_f32("blk.0.ffn_norm.weight", &vec![1.0; d], &[d]),
        gt_q8(
            "blk.0.attn_qkv.weight",
            &lcg_vec(&mut st, qkv * d, 0.2),
            &[qkv, d],
        ),
        gt_q8(
            "blk.0.attn_output.weight",
            &lcg_vec(&mut st, d * d, 0.2),
            &[d, d],
        ),
        gt_q8(
            "blk.0.ffn_up.weight",
            &lcg_vec(&mut st, 2 * inter * d, 0.2),
            &[2 * inter, d],
        ),
        gt_q8(
            "blk.0.ffn_down.weight",
            &lcg_vec(&mut st, d * inter, 0.2),
            &[d, inter],
        ),
    ];
    write_gguf(model, &md, &ts);
    let lmd = vec![
        ("general.architecture".into(), Value::String("phi3".into())),
        ("general.type".into(), Value::String("adapter".into())),
        ("adapter.type".into(), Value::String("lora".into())),
        ("adapter.lora.alpha".into(), Value::F32(8.0)),
    ];
    // PEFT `A [r, in]` / `B [out, r]`.
    let lts = vec![
        gt_f32(
            "blk.0.attn_output.weight.lora_a",
            &lcg_vec(&mut st, r * d, 0.3),
            &[r, d],
        ),
        gt_f32(
            "blk.0.attn_output.weight.lora_b",
            &lcg_vec(&mut st, d * r, 0.3),
            &[d, r],
        ),
        gt_f32(
            "blk.0.ffn_down.weight.lora_a",
            &lcg_vec(&mut st, r * inter, 0.3),
            &[r, inter],
        ),
        gt_f32(
            "blk.0.ffn_down.weight.lora_b",
            &lcg_vec(&mut st, d * r, 0.3),
            &[d, r],
        ),
    ];
    write_gguf(lora, &lmd, &lts);
}

/// Compile `src` as strict C11 against `include/rustmlx.h`, link the cdylib, and return the binary.
pub fn compile_c(manifest_dir: &Path, dylib_dir: &Path, src: &Path, bin: &Path) -> PathBuf {
    let out = Command::new("cc")
        .args(["-std=c11", "-Wall", "-Wextra", "-Werror", "-I"])
        .arg(manifest_dir.join("include"))
        .arg(src)
        .arg("-L")
        .arg(dylib_dir)
        .arg("-lrustmlx_capi")
        .arg(format!("-Wl,-rpath,{}", dylib_dir.display()))
        .arg("-o")
        .arg(bin)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "C11 compile failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    bin.to_path_buf()
}
