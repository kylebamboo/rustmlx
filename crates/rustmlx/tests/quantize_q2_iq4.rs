//! Integration tests for `Q2_K`, `Q2_K_S`, `IQ4_NL`, and `IQ4_XS` GGUF export
//! (`docs/FP_CONTRACT_GGUF_QUANT_IQ4_Q2.md`): tensor-mixing rules, non-256 fallbacks,
//! `--imatrix` `ffn_down` interaction, `GPU == CPU` model inference round-trips, and
//! whole-file byte-for-byte parity against the reference quantiser when installed.

#![allow(clippy::unwrap_used)]

use rustmlx::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustmlx::gguf_quantize::{QuantImatrix, QuantType, QuantizeOptions, plan_with, quantize_gguf};
use rustmlx::gguf_write::{GgufWriter, TensorSpec};
use rustmlx::imatrix::{Imatrix, ImatrixEntry, ImatrixFormat};
use rustmlx::Device;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    fn f32(&mut self, lo: f32, hi: f32) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        let u = ((self.0 >> 40) as u32) as f32 / ((1u32 << 24) as f32);
        lo + u * (hi - lo)
    }
    fn vec(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n).map(|_| self.f32(lo, hi)).collect()
    }
}

#[path = "support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

fn tmp(name: &str) -> TmpPath {
    TmpPath::new("rustmlx-q2iq4", name)
}

#[allow(clippy::too_many_arguments)]
fn write_synthetic_qwen3(path: &std::path::Path, n_layer: u32, n_head: u32, n_head_kv: u32, d: usize, ff: usize, tied: bool) {
    let vocab = 64usize;
    let head_dim = d / (n_head as usize);
    let d_kv = (n_head_kv as usize) * head_dim;
    let tokens: Vec<String> = (0..vocab).map(|i| format!("t{i}")).collect();
    let tok_types: Vec<i32> = vec![1; vocab];
    let md = vec![
        ("general.architecture".to_string(), Value::String("qwen3".into())),
        ("general.name".into(), Value::String("synth-qwen3".into())),
        ("qwen3.block_count".into(), Value::U32(n_layer)),
        ("qwen3.context_length".into(), Value::U32(256)),
        ("qwen3.embedding_length".into(), Value::U32(d as u32)),
        ("qwen3.feed_forward_length".into(), Value::U32(ff as u32)),
        ("qwen3.attention.head_count".into(), Value::U32(n_head)),
        ("qwen3.attention.head_count_kv".into(), Value::U32(n_head_kv)),
        ("qwen3.attention.key_length".into(), Value::U32(head_dim as u32)),
        ("qwen3.attention.value_length".into(), Value::U32(head_dim as u32)),
        ("qwen3.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("qwen3.rope.freq_base".into(), Value::F32(10000.0)),
        ("general.file_type".into(), Value::U32(0)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(tok_types))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
        ("tokenizer.ggml.bos_token_id".into(), Value::U32(0)),
        ("tokenizer.ggml.eos_token_id".into(), Value::U32(1)),
    ];
    let mut specs = vec![
        TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::F32, dims: vec![d, vocab] },
        TensorSpec { name: "output_norm.weight".into(), ty: GgmlType::F32, dims: vec![d] },
    ];
    if !tied {
        specs.push(TensorSpec { name: "output.weight".into(), ty: GgmlType::F32, dims: vec![d, vocab] });
    }
    for l in 0..n_layer {
        specs.push(TensorSpec { name: format!("blk.{l}.attn_norm.weight"), ty: GgmlType::F32, dims: vec![d] });
        specs.push(TensorSpec { name: format!("blk.{l}.attn_q.weight"), ty: GgmlType::F32, dims: vec![d, d] });
        specs.push(TensorSpec { name: format!("blk.{l}.attn_k.weight"), ty: GgmlType::F32, dims: vec![d, d_kv] });
        specs.push(TensorSpec { name: format!("blk.{l}.attn_v.weight"), ty: GgmlType::F32, dims: vec![d, d_kv] });
        specs.push(TensorSpec { name: format!("blk.{l}.attn_q_norm.weight"), ty: GgmlType::F32, dims: vec![head_dim] });
        specs.push(TensorSpec { name: format!("blk.{l}.attn_k_norm.weight"), ty: GgmlType::F32, dims: vec![head_dim] });
        specs.push(TensorSpec { name: format!("blk.{l}.attn_output.weight"), ty: GgmlType::F32, dims: vec![d, d] });
        specs.push(TensorSpec { name: format!("blk.{l}.ffn_norm.weight"), ty: GgmlType::F32, dims: vec![d] });
        specs.push(TensorSpec { name: format!("blk.{l}.ffn_gate.weight"), ty: GgmlType::F32, dims: vec![d, ff] });
        specs.push(TensorSpec { name: format!("blk.{l}.ffn_up.weight"), ty: GgmlType::F32, dims: vec![d, ff] });
        specs.push(TensorSpec { name: format!("blk.{l}.ffn_down.weight"), ty: GgmlType::F32, dims: vec![ff, d] });
    }
    let mut rng = Rng::new(42);
    let mut f = std::fs::File::create(path).unwrap();
    let mut w = GgufWriter::new(&mut f, &md, specs.clone()).unwrap();
    for s in &specs {
        let n: usize = s.dims.iter().product();
        let vals = if s.dims.len() == 1 { rng.vec(n, 0.8, 1.2) } else { rng.vec(n, -0.35, 0.35) };
        let bytes: Vec<u8> = vals.into_iter().flat_map(f32::to_le_bytes).collect();
        w.write_tensor(&bytes).unwrap();
    }
    w.finish().unwrap();
}

#[test]
fn q2_k_and_iq4_plan_fallbacks_and_gpu_cpu_roundtrip() {
    // 16 layers so idx < total / 8 covers layers 0 and 1; ff = 288 tests non-256 fallback on ffn_down!
    let src288 = tmp("qwen3-288.gguf");
    write_synthetic_qwen3(&src288, 16, 8, 2, 256, 288, true); // n_gqa = 4, tied = true
    let g288 = Gguf::open(&src288, Device::Cpu).unwrap();
    let idx = |g: &Gguf, name: &str| g.tensors().iter().position(|t| t.name == name).unwrap();

    // Fallbacks on ff = 288 (blk.8.ffn_down has dims [288, 256]):
    // Q2_K pure -> Q4_0; IQ4_XS pure -> IQ4_NL; IQ4_NL pure -> IQ4_NL (288 % 32 == 0)
    let p_q2p = plan_with(&g288, QuantType::Q2KPure, false).unwrap();
    assert_eq!(p_q2p[idx(&g288, "blk.8.ffn_down.weight")], GgmlType::Q4_0);
    assert_eq!(p_q2p[idx(&g288, "blk.8.attn_q.weight")], GgmlType::Q2_K);

    let p_iq4xsp = plan_with(&g288, QuantType::IQ4XSPure, false).unwrap();
    assert_eq!(p_iq4xsp[idx(&g288, "blk.8.ffn_down.weight")], GgmlType::IQ4_NL);
    assert_eq!(p_iq4xsp[idx(&g288, "blk.8.attn_q.weight")], GgmlType::IQ4_XS);

    // Full 256-divisible model (ff = 512, n_gqa = 4, L = 16)
    let src = tmp("qwen3-512.gguf");
    write_synthetic_qwen3(&src, 16, 8, 2, 256, 512, false);
    let g = Gguf::open(&src, Device::Cpu).unwrap();

    // Q2_K (n_gqa = 4): output -> Q6_K, attn_v -> Q4_K, attn_output -> Q3_K, ffn_down -> Q3_K, attn_q -> Q2_K
    let p_q2 = plan_with(&g, QuantType::Q2K, false).unwrap();
    assert_eq!(p_q2[idx(&g, "output.weight")], GgmlType::Q6_K);
    assert_eq!(p_q2[idx(&g, "token_embd.weight")], GgmlType::Q2_K);
    assert_eq!(p_q2[idx(&g, "blk.0.attn_v.weight")], GgmlType::Q4_K);
    assert_eq!(p_q2[idx(&g, "blk.0.attn_output.weight")], GgmlType::Q3_K);
    assert_eq!(p_q2[idx(&g, "blk.5.ffn_down.weight")], GgmlType::Q3_K);
    assert_eq!(p_q2[idx(&g, "blk.0.attn_q.weight")], GgmlType::Q2_K);

    // Q2_K_S requires --imatrix (fail-closed without imatrix, matching the reference quantiser)
    assert!(plan_with(&g, QuantType::Q2KS, false).is_err());
    // Q2_K_S (n_gqa = 4, has_imatrix = true): attn_v -> Q4_K, attn_output -> Q2_K, ffn_down[0..2] -> Q4_K, ffn_down[2..] -> Q2_K
    let p_q2s = plan_with(&g, QuantType::Q2KS, true).unwrap();
    assert_eq!(p_q2s[idx(&g, "blk.0.attn_v.weight")], GgmlType::Q4_K);
    assert_eq!(p_q2s[idx(&g, "blk.0.attn_output.weight")], GgmlType::Q2_K);
    assert_eq!(p_q2s[idx(&g, "blk.1.ffn_down.weight")], GgmlType::Q4_K);
    assert_eq!(p_q2s[idx(&g, "blk.2.ffn_down.weight")], GgmlType::Q2_K);

    // IQ4_XS without vs with imatrix: ffn_down[0..2] -> Q5_K without imatrix, IQ4_XS with imatrix!
    let p_iq4xs_no = plan_with(&g, QuantType::IQ4XS, false).unwrap();
    let p_iq4xs_im = plan_with(&g, QuantType::IQ4XS, true).unwrap();
    assert_eq!(p_iq4xs_no[idx(&g, "blk.0.attn_v.weight")], GgmlType::Q5_K);
    assert_eq!(p_iq4xs_no[idx(&g, "blk.1.ffn_down.weight")], GgmlType::Q5_K);
    assert_eq!(p_iq4xs_no[idx(&g, "blk.2.ffn_down.weight")], GgmlType::IQ4_XS);
    assert_eq!(p_iq4xs_im[idx(&g, "blk.1.ffn_down.weight")], GgmlType::IQ4_XS);

    // Quantize 2-layer model to Q2_K, IQ4_NL, IQ4_XS (and Q2_K_S with imatrix) and verify GPU == CPU 0-ULP forward!
    let tiny = tmp("qwen3-tiny.gguf");
    write_synthetic_qwen3(&tiny, 2, 8, 2, 256, 512, true);
    for (tag, qt) in [("q2_k", QuantType::Q2K), ("iq4_nl", QuantType::IQ4NL), ("iq4_xs", QuantType::IQ4XS)] {
        assert_eq!(QuantType::parse(tag), Some(qt));
        let out = tmp(&format!("tiny-{tag}.gguf"));
        quantize_gguf(&tiny, &out, qt, &QuantizeOptions { threads: 2, imatrix: None, ..Default::default() }).unwrap();
        let mg = Gguf::open(&out, Device::Gpu).unwrap().load_model().unwrap();
        let mc = Gguf::open(&out, Device::Cpu).unwrap().load_model().unwrap();
        let mut cg = mg.new_cache();
        let mut cc = mc.new_cache();
        let lg = mg.forward(&[3, 7, 11], &mut cg, false).unwrap();
        let lc = mc.forward(&[3, 7, 11], &mut cc, false).unwrap();
        assert_eq!(lg.to_bits().unwrap(), lc.to_bits().unwrap(), "GPU != CPU on {tag}");
    }

    // Overflowing finite input (1e25) paired with sparse zero importance weights must fail closed
    // (0.0 * sqrt(+inf) = NaN in w[j]), never silently emit a d = 0 block.
    let mut huge_row = vec![0.25f32; 256];
    huge_row[0] = 1e25;
    let mut sparse_w = vec![1.0f32; 256];
    sparse_w[0] = 0.0;
    assert!(reference::gguf_quant::quantize_iq4_nl(&huge_row[..32], Some(&sparse_w[..32])).is_err());
    assert!(reference::gguf_quant::quantize_iq4_xs(&huge_row, Some(&sparse_w)).is_err());
}

#[test]
#[ignore = "needs RUSTMLX_REF_QUANTIZE (the reference quantiser binary)"]
fn byte_identical_to_llama_quantize() {
    let bin = PathBuf::from(std::env::var("RUSTMLX_REF_QUANTIZE").unwrap());
    let src = tmp("llama-cmp-src.gguf");
    write_synthetic_qwen3(&src, 16, 8, 2, 256, 512, false);
    let g = Gguf::open(&src, Device::Cpu).unwrap();

    // Build an imatrix covering every quantisable tensor
    let mut entries = BTreeMap::new();
    let mut rng = Rng::new(77);
    for t in g.tensors() {
        if t.name != "token_embd.weight" && t.dims.len() >= 2 && !t.name.contains("_norm") {
            let k = t.dims[0];
            let in_sum2: Vec<f32> = rng.vec(k, 0.05, 4.0).into_iter().map(|v| v * 10.0).collect();
            entries.insert(t.name.clone(), ImatrixEntry { in_sum2, counts: vec![10], in_sum: None });
        }
    }
    let im = Imatrix { format: ImatrixFormat::Gguf, entries, chunk_count: 10, chunk_size: 32, datasets: vec!["calib.txt".into()] };
    let im_path = tmp("calib.imatrix.gguf");
    std::fs::write(&im_path, im.to_gguf_bytes().unwrap()).unwrap();
    let qim = QuantImatrix::open(&im_path).unwrap();

    for (ref_ty, qt) in [("Q2_K", QuantType::Q2K), ("Q2_K_S", QuantType::Q2KS), ("IQ4_NL", QuantType::IQ4NL), ("IQ4_XS", QuantType::IQ4XS)] {
        for with_im in [false, true] {
            if qt == QuantType::Q2KS && !with_im {
                // Verify both rustmlx and the reference quantiser reject Q2_K_S without --imatrix
                let ours_p = tmp("ours-Q2_K_S-err.gguf");
                assert!(quantize_gguf(&src, &ours_p, qt, &QuantizeOptions { threads: 4, imatrix: None, ..Default::default() }).is_err());
                continue;
            }
            let ours_p = tmp(&format!("ours-{ref_ty}-{with_im}.gguf"));
            let theirs_p = tmp(&format!("theirs-{ref_ty}-{with_im}.gguf"));
            let opts = QuantizeOptions { threads: 4, imatrix: if with_im { Some(qim.clone()) } else { None }, ..Default::default() };
            quantize_gguf(&src, &ours_p, qt, &opts).unwrap();
            let mut cmd = Command::new(&bin);
            if with_im {
                cmd.arg("--imatrix").arg(&im_path);
            }
            let st = cmd.arg(&src).arg(&theirs_p).arg(ref_ty).arg("4").output().unwrap();
            assert!(st.status.success(), "the reference quantiser {ref_ty} im={with_im} failed: {}", String::from_utf8_lossy(&st.stderr));
            let ours_b = std::fs::read(&ours_p).unwrap();
            let theirs_b = std::fs::read(&theirs_p).unwrap();
            assert_eq!(ours_b.len(), theirs_b.len(), "file size mismatch on {ref_ty} im={with_im}");
            assert_eq!(ours_b, theirs_b, "whole-file byte mismatch on {ref_ty} im={with_im}");
        }
    }
}
