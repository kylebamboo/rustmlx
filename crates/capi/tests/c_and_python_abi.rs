#![allow(clippy::unwrap_used, clippy::expect_used)]
//! End-to-end integration test for `crates/capi`:
//! 1. Builds the `cdylib` (`librustmlx_capi.dylib`),
//! 2. Compiles and runs a C11 consumer against `crates/capi/include/rustmlx.h` with
//!    `cc -std=c11 -Wall -Wextra -Werror`,
//! 3. Runs a zero-dependency `python3` `ctypes` consumer importing `crates/capi/python/rustmlx`
//!    and verifying `0`-ULP `GPU == CPU` parity on `Array`, `Tokenizer` (WordPiece), `LlamaModel`
//!    (Phi-4 GGUF + KV cache + greedy decode), and `BertModel` (`nomic-bert` GGUF embeddings).

use rustmlx::gguf::{ArrayValue, GgmlType, Value};
use rustmlx::gguf_write::{GgufWriter, TensorSpec};
use std::path::{Path, PathBuf};
use std::process::Command;

fn gt_f32(name: &str, v: &[f32], shape: &[usize]) -> (TensorSpec, Vec<u8>) {
    assert_eq!(v.len(), shape.iter().product::<usize>(), "{name}");
    (
        TensorSpec { name: name.into(), ty: GgmlType::F32, dims: shape.iter().rev().copied().collect() },
        v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    )
}

fn write_gguf(path: &Path, md: &[(String, Value)], ts: &[(TensorSpec, Vec<u8>)]) {
    let specs: Vec<TensorSpec> = ts.iter().map(|(s, _)| s.clone()).collect();
    let f = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    let mut w = GgufWriter::new(f, md, specs).unwrap();
    for (_, data) in ts {
        w.write_tensor(data).unwrap();
    }
    w.finish().unwrap();
}

fn find_or_build_cdylib(manifest_dir: &Path) -> PathBuf {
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
    let profiles = if is_release { ["release", "debug"] } else { ["debug", "release"] };
    for profile in profiles {
        let p = repo_root.join("target").join(profile).join(dylib_name);
        if p.is_file() {
            return p;
        }
    }
    panic!("could not locate built {dylib_name}");
}

#[test]
fn c11_header_and_python_ctypes_bindings_are_bit_exact() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dylib = find_or_build_cdylib(&manifest_dir);
    let dylib_dir = dylib.parent().unwrap();

    let work = std::env::temp_dir().join(format!("rustmlx-capi-e2e-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(&work).unwrap();

    // 1. Write synthetic Phi-4 (`phi3`) GGUF and `nomic-bert` + WordPiece GGUF fixtures
    let mut state = 0x4341_5049_5445_5354u64;
    let mut rand_vec = |n: usize, scale: f32| -> Vec<f32> {
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((state >> 40) as f32) / ((1u64 << 24) as f32);
                (2.0 * u - 1.0) * scale
            })
            .collect()
    };

    let (v, d, h, kv, hd, inter) = (16usize, 32, 4, 2, 8, 64);
    let qkv = h * hd + 2 * kv * hd;
    let phi_gguf = work.join("phi4.gguf");
    let phi_md = vec![
        ("general.architecture".into(), Value::String("phi3".into())),
        ("phi3.embedding_length".into(), Value::U32(d as u32)),
        ("phi3.feed_forward_length".into(), Value::U32(inter as u32)),
        ("phi3.block_count".into(), Value::U32(1)),
        ("phi3.attention.head_count".into(), Value::U32(h as u32)),
        ("phi3.attention.head_count_kv".into(), Value::U32(kv as u32)),
        ("phi3.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
        ("phi3.rope.freq_base".into(), Value::F32(250_000.0)),
        ("phi3.vocab_size".into(), Value::U32(v as u32)),
    ];
    let phi_ts = vec![
        gt_f32("token_embd.weight", &rand_vec(v * d, 0.1), &[v, d]),
        gt_f32("output_norm.weight", &vec![1.0; d], &[d]),
        gt_f32("output.weight", &rand_vec(v * d, 0.1), &[v, d]),
        gt_f32("blk.0.attn_norm.weight", &vec![1.0; d], &[d]),
        gt_f32("blk.0.ffn_norm.weight", &vec![1.0; d], &[d]),
        gt_f32("blk.0.attn_qkv.weight", &rand_vec(qkv * d, 0.1), &[qkv, d]),
        gt_f32("blk.0.attn_output.weight", &rand_vec(d * d, 0.1), &[d, d]),
        gt_f32("blk.0.ffn_up.weight", &rand_vec(2 * inter * d, 0.1), &[2 * inter, d]),
        gt_f32("blk.0.ffn_down.weight", &rand_vec(d * inter, 0.1), &[d, inter]),
    ];
    write_gguf(&phi_gguf, &phi_md, &phi_ts);

    let nomic_gguf = work.join("nomic_bert.gguf");
    let wp_tokens = vec![
        "[PAD]".into(),
        "[UNK]".into(),
        "[CLS]".into(),
        "[SEP]".into(),
        "\u{2581}rust".into(),
        "mlx".into(),
        "\u{2581}fast".into(),
        "\u{2581}!".into(),
    ];
    let wp_types = vec![3, 3, 3, 3, 1, 1, 1, 1];
    let nomic_md = vec![
        ("general.architecture".into(), Value::String("nomic-bert".into())),
        ("nomic-bert.embedding_length".into(), Value::U32(d as u32)),
        ("nomic-bert.block_count".into(), Value::U32(1)),
        ("nomic-bert.attention.head_count".into(), Value::U32(h as u32)),
        ("nomic-bert.attention.layer_norm_epsilon".into(), Value::F32(1e-12)),
        ("nomic-bert.feed_forward_length".into(), Value::U32(inter as u32)),
        ("nomic-bert.context_length".into(), Value::U32(64)),
        ("nomic-bert.rope.freq_base".into(), Value::F32(1000.0)),
        ("nomic-bert.pooling_type".into(), Value::U32(1)),
        ("tokenizer.ggml.model".into(), Value::String("bert".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(wp_tokens))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(wp_types))),
        ("tokenizer.ggml.bos_token_id".into(), Value::U32(2)),
        ("tokenizer.ggml.seperator_token_id".into(), Value::U32(3)),
        ("tokenizer.ggml.unknown_token_id".into(), Value::U32(1)),
        ("tokenizer.ggml.token_type_count".into(), Value::U32(2)),
    ];
    let nomic_ts = vec![
        gt_f32("token_embd.weight", &rand_vec(8 * d, 0.1), &[8, d]),
        gt_f32("token_types.weight", &rand_vec(2 * d, 0.05), &[2, d]),
        gt_f32("token_embd_norm.weight", &vec![1.0; d], &[d]),
        gt_f32("token_embd_norm.bias", &vec![0.0; d], &[d]),
        gt_f32("blk.0.attn_qkv.weight", &rand_vec(3 * d * d, 0.1), &[3 * d, d]),
        gt_f32("blk.0.attn_output.weight", &rand_vec(d * d, 0.1), &[d, d]),
        gt_f32("blk.0.attn_output_norm.weight", &vec![1.0; d], &[d]),
        gt_f32("blk.0.attn_output_norm.bias", &vec![0.0; d], &[d]),
        gt_f32("blk.0.ffn_up.weight", &rand_vec(inter * d, 0.1), &[inter, d]),
        gt_f32("blk.0.ffn_gate.weight", &rand_vec(inter * d, 0.1), &[inter, d]),
        gt_f32("blk.0.ffn_down.weight", &rand_vec(d * inter, 0.1), &[d, inter]),
        gt_f32("blk.0.layer_output_norm.weight", &vec![1.0; d], &[d]),
        gt_f32("blk.0.layer_output_norm.bias", &vec![0.0; d], &[d]),
    ];
    write_gguf(&nomic_gguf, &nomic_md, &nomic_ts);

    // 2. Compile and run a strict C11 program against `crates/capi/include/rustmlx.h`
    let c_src = work.join("consumer.c");
    let c_bin = work.join("consumer");
    std::fs::write(
        &c_src,
        r#"
#include "rustmlx.h"
#include <assert.h>
#include <string.h>

int main(void) {
    assert(strcmp(rx_version(), "0.3.1") == 0);
    assert(rx_array_eval(0) == RX_ERR_INVALID_HANDLE);

    const float vals[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const size_t shape[2] = {2, 2};
    rx_array_handle g1 = 0, g2 = 0, c1 = 0, c2 = 0;
    assert(rx_array_from_f32(vals, 4, shape, 2, RX_DEVICE_GPU, &g1) == RX_OK);
    assert(rx_array_matmul(g1, g1, &g2) == RX_OK);
    assert(rx_array_from_f32(vals, 4, shape, 2, RX_DEVICE_CPU, &c1) == RX_OK);
    assert(rx_array_matmul(c1, c1, &c2) == RX_OK);

    uint32_t bg[4] = {0}, bc[4] = {0};
    assert(rx_array_to_bits(g2, bg, 4) == RX_OK);
    assert(rx_array_to_bits(c2, bc, 4) == RX_OK);
    assert(memcmp(bg, bc, sizeof(bg)) == 0);

    assert(rx_array_free(g1) == RX_OK);
    assert(rx_array_free(g2) == RX_OK);
    assert(rx_array_free(c1) == RX_OK);
    assert(rx_array_free(c2) == RX_OK);
    assert(rx_array_free(g2) == RX_ERR_INVALID_HANDLE);
    return 0;
}
"#,
    )
    .unwrap();
    let cc_out = Command::new("cc")
        .args(["-std=c11", "-Wall", "-Wextra", "-Werror", "-I"])
        .arg(manifest_dir.join("include"))
        .arg(&c_src)
        .arg("-L")
        .arg(dylib_dir)
        .arg("-lrustmlx_capi")
        .arg(format!("-Wl,-rpath,{}", dylib_dir.display()))
        .arg("-o")
        .arg(&c_bin)
        .output()
        .unwrap();
    assert!(cc_out.status.success(), "C11 compile failed:\n{}", String::from_utf8_lossy(&cc_out.stderr));
    let c_run = Command::new(&c_bin).output().unwrap();
    assert!(c_run.status.success(), "C11 test binary failed:\n{}", String::from_utf8_lossy(&c_run.stderr));

    // 3. Run Python `ctypes` bindings end-to-end across Array, WordPiece Tokenizer, LlamaModel, and BertModel
    let py_script = r#"
import os, sys
import rustmlx as rx

assert rx.version() == "0.3.1"

# Array GPU == CPU 0-ULP parity
ag = rx.Array.from_f32([1.5, -0.5, 2.0, 0.25, -1.0, 3.0], [2, 3], rx.Device.GPU)
bg = rx.Array.from_f32([0.5, 1.0, -1.5, 2.0, 0.25, -0.75], [3, 2], rx.Device.GPU)
yg = (ag @ bg).softmax(-1)

ac = rx.Array.from_f32([1.5, -0.5, 2.0, 0.25, -1.0, 3.0], [2, 3], rx.Device.CPU)
bc = rx.Array.from_f32([0.5, 1.0, -1.5, 2.0, 0.25, -0.75], [3, 2], rx.Device.CPU)
yc = (ac @ bc).softmax(-1)
assert yg.shape == (2, 2)
assert yg.to_bits() == yc.to_bits(), "Python Array GPU != CPU"

# Phi-4 GGUF causal decoder + KV cache + greedy generation GPU == CPU
phi_path = sys.argv[1]
mg = rx.LlamaModel.load_gguf(phi_path, rx.Device.GPU)
mc = rx.LlamaModel.load_gguf(phi_path, rx.Device.CPU)
assert mg.vocab_size == 16 and mg.hidden_size == 32
cg, cc = mg.new_cache(), mc.new_cache()
lg = mg.forward([1, 4, 7], cg, last_only=False)
lc = mc.forward([1, 4, 7], cc, last_only=False)
assert len(cg) == 3 and len(cc) == 3
assert lg.to_bits() == lc.to_bits(), "Python Phi-4 forward GPU != CPU"
assert mg.generate_greedy([1, 4], 4) == mc.generate_greedy([1, 4], 4), "Python greedy decode GPU != CPU"

# nomic-bert GGUF + WordPiece tokenizer GPU == CPU
nomic_path = sys.argv[2]
tok = rx.Tokenizer.from_gguf(nomic_path)
ids = tok.encode("RustMLX fast!", add_special_tokens=True)
assert ids == [2, 4, 5, 6, 7, 3], f"unexpected WordPiece ids: {ids}"
assert tok.decode(ids, skip_special_tokens=True) == "rustmlx fast!"

eg = rx.BertModel.load_gguf(nomic_path, rx.Device.GPU)
ec = rx.BertModel.load_gguf(nomic_path, rx.Device.CPU)
assert eg.embedding_dim == 32
em_g = eg.embed(ids, pooling=rx.Pooling.MEAN, truncate_dim=16, normalize=True)
em_c = ec.embed(ids, pooling=rx.Pooling.MEAN, truncate_dim=16, normalize=True)
assert em_g.shape == (16,)
assert em_g.to_bits() == em_c.to_bits(), "Python nomic-bert Matryoshka embed GPU != CPU"
norm_sq = sum(x * x for x in em_g.to_list())
assert abs(norm_sq - 1.0) < 1e-6, f"expected unit L2 norm, got {norm_sq}"

# Error handling surfaces RustMlxError cleanly
try:
    eg.embed(ids, truncate_dim=999)
    raise AssertionError("expected RustMlxError")
except rx.RustMlxError as exc:
    assert "Matryoshka" in exc.message
"#;
    let py_out = Command::new("python3")
        .args(["-B", "-c"])
        .arg(py_script)
        .arg(&phi_gguf)
        .arg(&nomic_gguf)
        .env("PYTHONPATH", manifest_dir.join("python"))
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("RUSTMLX_CAPI_LIB", &dylib)
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&work);
    assert!(
        py_out.status.success(),
        "Python ctypes test failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&py_out.stdout),
        String::from_utf8_lossy(&py_out.stderr)
    );
}
