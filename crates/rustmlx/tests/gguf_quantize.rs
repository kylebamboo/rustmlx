//! The GGUF quantiser end to end: `gguf_quantize::quantize_gguf` on synthetic dense models
//! (types chosen, bytes, metadata, loading), its error policy, and (ignored, env vars) the
//! comparison with `llama-quantize` on a real model. docs/QUANTIZE.md.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use reference::gguf::GgufFormat;
use reference::rng::Rng;
use rustmlx::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustmlx::gguf_quantize::{QuantType, QuantizeOptions, quantize_gguf};
use rustmlx::gguf_write::{GgufWriter, TensorSpec};
use rustmlx::{Device, Error};
use std::path::{Path, PathBuf};

const L: usize = 8;
const D: usize = 256;
const F: usize = 512;
const H: usize = 4;
const HKV: usize = 2;
const HD: usize = 64;
const V: usize = 64;
const TOKENS: [u32; 5] = [1, 5, 9, 2, 33];

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("rustmlx-quantize-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d.join(name)
}

fn metadata(arch: &str) -> Vec<(String, Value)> {
    let k = |s: &str| format!("{arch}.{s}");
    vec![
        ("general.architecture".into(), Value::String(arch.into())),
        ("general.name".into(), Value::String("synthetic".into())),
        ("general.file_type".into(), Value::U32(1)),
        (k("block_count"), Value::U32(L as u32)),
        (k("context_length"), Value::U32(4096)),
        (k("embedding_length"), Value::U32(D as u32)),
        (k("feed_forward_length"), Value::U32(F as u32)),
        (k("attention.head_count"), Value::U32(H as u32)),
        (k("attention.head_count_kv"), Value::U32(HKV as u32)),
        (k("attention.key_length"), Value::U32(HD as u32)),
        (k("attention.value_length"), Value::U32(HD as u32)),
        (k("rope.freq_base"), Value::F32(1_000_000.0)),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.scores".into(), Value::Array(ArrayValue::F32(vec![0.5, -1.0]))),
        ("custom.unknown_u64".into(), Value::U64(7)), // unknown keys keep their tag
        ("custom.nested".into(), Value::Array(ArrayValue::Array(vec![ArrayValue::I16(vec![-1, 2])]))),
    ]
}

/// A dense qwen3 model (F16 matrices, F32 norms, tied embedding) as (spec, f32 values) in file
/// order, the values exactly representable in F16.
fn model(seed: u64) -> Vec<(TensorSpec, Vec<f32>)> {
    let mut r = Rng::new(seed);
    let mut t = vec![];
    let mut add = |name: String, shape: [usize; 2], scale: f32, center: f32| {
        let n = shape[0] * shape[1];
        let v: Vec<f32> = (0..n).map(|_| reference::fp::f16_to_f32(reference::fp::f32_to_f16(center + r.uniform(-scale, scale)))).collect();
        let (ty, dims) = if shape[0] == 1 { (GgmlType::F32, vec![shape[1]]) } else { (GgmlType::F16, vec![shape[1], shape[0]]) };
        t.push((TensorSpec { name, ty, dims }, v));
    };
    add("token_embd.weight".into(), [V, D], 1.0, 0.0);
    for i in 0..L {
        let b = format!("blk.{i}");
        add(format!("{b}.attn_norm.weight"), [1, D], 0.3, 1.0);
        add(format!("{b}.attn_q.weight"), [H * HD, D], 0.06, 0.0);
        add(format!("{b}.attn_k.weight"), [HKV * HD, D], 0.06, 0.0);
        add(format!("{b}.attn_v.weight"), [HKV * HD, D], 0.06, 0.0);
        add(format!("{b}.attn_output.weight"), [D, H * HD], 0.06, 0.0);
        add(format!("{b}.attn_q_norm.weight"), [1, HD], 0.3, 1.0);
        add(format!("{b}.attn_k_norm.weight"), [1, HD], 0.3, 1.0);
        add(format!("{b}.ffn_norm.weight"), [1, D], 0.3, 1.0);
        add(format!("{b}.ffn_gate.weight"), [F, D], 0.06, 0.0);
        add(format!("{b}.ffn_up.weight"), [F, D], 0.06, 0.0);
        add(format!("{b}.ffn_down.weight"), [D, F], 0.04, 0.0);
    }
    add("output_norm.weight".into(), [1, D], 0.3, 1.0);
    t
}

fn bytes(ty: GgmlType, v: &[f32]) -> Vec<u8> {
    match ty {
        GgmlType::F32 => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        _ => v.iter().flat_map(|&x| reference::fp::f32_to_f16(x).to_le_bytes()).collect(),
    }
}

fn write_model(path: &Path, md: &[(String, Value)], t: &[(TensorSpec, Vec<f32>)]) {
    let f = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    let mut w = GgufWriter::new(f, md, t.iter().map(|(s, _)| s.clone()).collect()).unwrap();
    for (s, v) in t {
        w.write_tensor(&bytes(s.ty, v)).unwrap();
    }
    w.finish().unwrap();
}

/// llama.cpp's Q4_K_M choice for this model: Q6_K for the tied embedding and for attn_v /
/// ffn_down of layers use_more_bits(i, 8) = {0, 3, 6, 7}; Q4_K for the other matrices.
fn q4_k_m_type(name: &str) -> GgmlType {
    let more = [0, 3, 6, 7].iter().any(|i| name.starts_with(&format!("blk.{i}.")));
    if name == "token_embd.weight" || (more && (name.contains("attn_v") || name.contains("ffn_down"))) { GgmlType::Q6_K } else { GgmlType::Q4_K }
}

fn logits(path: &Path, dev: Device) -> Vec<f32> {
    let m = Gguf::open(path, dev).unwrap().load_model().unwrap();
    m.forward(&TOKENS, &mut m.new_cache(), false).unwrap().to_vec().unwrap()
}

#[test]
fn quantised_files_have_the_right_types_bytes_and_metadata() {
    let t = model(1);
    let src = tmp("dense.gguf");
    let md = metadata("qwen3");
    write_model(&src, &md, &t);
    let dense = logits(&src, Device::Cpu);
    for (qt, tag) in [(QuantType::Q8_0, "q8_0"), (QuantType::Q4K, "q4_k_pure"), (QuantType::Q6K, "q6_k"), (QuantType::Q4KM, "q4_k_m")] {
        let out = tmp(&format!("{tag}.gguf"));
        let report = quantize_gguf(&src, &out, qt, &QuantizeOptions { threads: 3 }).unwrap();
        let g = Gguf::open(&out, Device::Cpu).unwrap();
        // metadata: same keys, order and tags; only file_type and quantization_version change
        let got = &g.header().metadata;
        let ft = qt.file_type();
        let mut want = md.clone();
        want[2].1 = Value::U32(ft);
        want.push(("general.quantization_version".into(), Value::U32(2)));
        let order = |m: &[(String, Value)]| m.iter().map(|(k, _)| k.clone()).collect::<Vec<_>>();
        assert_eq!(order(got)[..md.len()], order(&want)[..md.len()], "{tag}");
        for (k, v) in &want {
            assert_eq!(g.get(k), Some(v), "{tag} {k}");
        }
        // tensors: same order, names and dims; types by the rules; bytes = the encoder's
        assert_eq!(g.tensors().len(), t.len());
        for ((spec, v), info) in t.iter().zip(g.tensors()) {
            assert_eq!((&info.name, &info.dims), (&spec.name, &spec.dims));
            let want_ty = if spec.dims.len() == 1 {
                GgmlType::F32
            } else {
                match qt {
                    QuantType::Q8_0 => GgmlType::Q8_0,
                    QuantType::Q4K => GgmlType::Q4_K,
                    QuantType::Q6K => GgmlType::Q6_K,
                    QuantType::Q4KM => q4_k_m_type(&spec.name),
                }
            };
            assert_eq!(info.ty, want_ty, "{tag} {}", info.name);
            let want_bytes = match want_ty {
                GgmlType::F32 => bytes(GgmlType::F32, v),
                GgmlType::Q8_0 => reference::gguf_quant::quantize(GgufFormat::Q8_0, v, None).unwrap(),
                GgmlType::Q4_K => reference::gguf_quant::quantize(GgufFormat::Q4K, v, None).unwrap(),
                _ => reference::gguf_quant::quantize(GgufFormat::Q6K, v, None).unwrap(),
            };
            assert!(g.raw_bytes(&info.name).unwrap() == want_bytes, "{tag} {}", info.name);
        }
        assert_eq!(report.iter().filter(|r| r.from != r.to).count(), 1 + 7 * L, "{tag}");
        // deterministic: another run (another thread count) gives the same file
        let again = tmp(&format!("{tag}-again.gguf"));
        quantize_gguf(&src, &again, qt, &QuantizeOptions { threads: 1 }).unwrap();
        assert!(std::fs::read(&out).unwrap() == std::fs::read(&again).unwrap(), "{tag}: not deterministic");
        // it loads and runs; GPU == CPU; close to the dense model
        let (gpu, cpu) = (logits(&out, Device::Gpu), logits(&out, Device::Cpu));
        assert!(gpu.iter().zip(&cpu).all(|(a, b)| a.to_bits() == b.to_bits()), "{tag}: GPU != CPU");
        let err = cpu.iter().zip(&dense).map(|(a, b)| (a - b) * (a - b)).sum::<f32>().sqrt();
        let norm = dense.iter().map(|a| a * a).sum::<f32>().sqrt();
        let bound = match qt {
            QuantType::Q8_0 => 0.02,
            QuantType::Q6K => 0.05,
            _ => 0.25,
        };
        assert!(err / norm < bound, "{tag}: logits relative error {}", err / norm);
        println!("{tag}: logits relative error vs dense {:.4}", err / norm);
    }
}

fn one_tensor(name: &str, ty: GgmlType, dims: Vec<usize>, v: Vec<f32>) -> Vec<(TensorSpec, Vec<f32>)> {
    vec![(TensorSpec { name: name.into(), ty, dims }, v)]
}

#[test]
fn errors_and_fallbacks() {
    let md = metadata("qwen3");
    let run = |md: &[(String, Value)], t: &[(TensorSpec, Vec<f32>)], qt: QuantType, tag: &str| {
        let (src, out) = (tmp(&format!("{tag}-in.gguf")), tmp(&format!("{tag}-out.gguf")));
        write_model(&src, md, t);
        let r = quantize_gguf(&src, &out, qt, &QuantizeOptions::default());
        if r.is_err() {
            assert!(!out.exists(), "{tag}: partial output left behind");
        }
        r.map(|_| Gguf::open(&out, Device::Cpu).unwrap().tensors()[0].ty)
    };
    let ramp = |n: usize| (0..n).map(|i| (i % 17) as f32 * 0.125 - 1.0).collect::<Vec<f32>>();
    // row length 288 = 9 * 32: Q6_K falls back to Q8_0, Q8_0 is fine, Q4_K (-> Q5_0) is refused
    let t = one_tensor("blk.0.ffn_down.weight", GgmlType::F32, vec![288, 2], ramp(576));
    assert_eq!(run(&md, &t, QuantType::Q6K, "fb6").unwrap(), GgmlType::Q8_0);
    assert_eq!(run(&md, &t, QuantType::Q8_0, "fb8").unwrap(), GgmlType::Q8_0);
    // (q4_k_m makes layer 0's ffn_down Q6_K, so it falls back to Q8_0 too; attn_q stays Q4_K)
    assert_eq!(run(&md, &t, QuantType::Q4KM, "fb4m").unwrap(), GgmlType::Q8_0);
    let tq = one_tensor("blk.0.attn_q.weight", GgmlType::F32, vec![288, 2], ramp(576));
    assert!(matches!(run(&md, &tq, QuantType::Q4KM, "fb4"), Err(Error::Unsupported(_))));
    // row length 40: no block type fits, F16 (as llama.cpp)
    let t = one_tensor("blk.0.attn_q.weight", GgmlType::F32, vec![40, 2], ramp(80));
    assert_eq!(run(&md, &t, QuantType::Q8_0, "f16").unwrap(), GgmlType::F16);
    // 1-D, [K, 1] (ggml_n_dims 1), norms and non-"weight" tensors are copied
    let t = one_tensor("blk.0.attn_q.weight", GgmlType::BF16, vec![256, 1], ramp(256));
    assert_eq!(run(&md, &t, QuantType::Q8_0, "copy").unwrap(), GgmlType::BF16);
    let t = one_tensor("blk.0.attn_q.bias", GgmlType::F32, vec![256, 2], ramp(512));
    assert_eq!(run(&md, &t, QuantType::Q8_0, "bias").unwrap(), GgmlType::F32);
    // BF16 input is accepted
    let t = one_tensor("blk.0.attn_q.weight", GgmlType::BF16, vec![256, 2], ramp(512));
    assert_eq!(run(&md, &t, QuantType::Q6K, "bf16").unwrap(), GgmlType::Q6_K);
    // a NaN weight, a missing required key, an unsupported architecture for q4_k_m
    let mut v = ramp(512);
    v[300] = f32::NAN;
    let t = one_tensor("blk.0.attn_q.weight", GgmlType::F32, vec![256, 2], v);
    let e = run(&md, &t, QuantType::Q8_0, "nan").unwrap_err();
    assert!(format!("{e}").contains("blk.0.attn_q.weight") && format!("{e}").contains("not finite"), "{e}");
    let t = one_tensor("blk.0.attn_q.weight", GgmlType::F32, vec![256, 2], ramp(512));
    let no_tok: Vec<_> = md.iter().filter(|(k, _)| k != "tokenizer.ggml.model").cloned().collect();
    assert!(matches!(run(&no_tok, &t, QuantType::Q8_0, "notok"), Err(Error::Format(_))));
    let no_ctx: Vec<_> = md.iter().filter(|(k, _)| k != "qwen3.context_length").cloned().collect();
    assert!(matches!(run(&no_ctx, &t, QuantType::Q8_0, "noctx"), Err(Error::Format(_))));
    let mut gemma = metadata("gemma3");
    gemma.retain(|(k, _)| !k.starts_with("qwen3."));
    assert!(matches!(run(&gemma, &t, QuantType::Q4KM, "arch"), Err(Error::Format(_) | Error::Unsupported(_))));
}

/// Our quantiser against `llama-quantize` on a real model, per tensor. Set
/// `RUSTMLX_QUANT_SRC` to an F16/F32 GGUF and `RUSTMLX_QUANT_LLAMA_Q8_0`,
/// `RUSTMLX_QUANT_LLAMA_Q6_K`, `RUSTMLX_QUANT_LLAMA_Q4_K_M` (any subset) to `llama-quantize`'s
/// outputs of it.
#[test]
#[ignore = "needs RUSTMLX_QUANT_SRC and RUSTMLX_QUANT_LLAMA_* (llama-quantize outputs)"]
fn agrees_with_llama_quantize() {
    let src = PathBuf::from(std::env::var("RUSTMLX_QUANT_SRC").expect("RUSTMLX_QUANT_SRC"));
    let mut any = false;
    for (qt, env) in [(QuantType::Q8_0, "Q8_0"), (QuantType::Q6K, "Q6_K"), (QuantType::Q4KM, "Q4_K_M")] {
        let Ok(theirs) = std::env::var(format!("RUSTMLX_QUANT_LLAMA_{env}")) else { continue };
        any = true;
        let out = tmp(&format!("ours-{env}.gguf"));
        quantize_gguf(&src, &out, qt, &QuantizeOptions::default()).unwrap();
        let (a, b, s) = (Gguf::open(&out, Device::Cpu).unwrap(), Gguf::open(&theirs, Device::Cpu).unwrap(), Gguf::open(&src, Device::Cpu).unwrap());
        let (mut same, mut total, mut quantised, mut weights) = (0, 0, 0, 0usize);
        for ta in a.tensors() {
            let tb = b.info(&ta.name).unwrap_or_else(|| panic!("{env}: llama.cpp has no {}", ta.name));
            assert_eq!((ta.ty, &ta.dims), (tb.ty, &tb.dims), "{env} {}: type or shape differs", ta.name);
            let (ra, rb) = (a.raw_bytes(&ta.name).unwrap(), b.raw_bytes(&ta.name).unwrap());
            total += 1;
            if ta.ty != s.info(&ta.name).unwrap().ty {
                quantised += 1;
                weights += ta.dims.iter().product::<usize>();
            }
            if ra == rb {
                same += 1;
                continue;
            }
            // differing blocks, and the worst change in reconstruction error |w - x|
            let fmt = match ta.ty {
                GgmlType::Q8_0 => GgufFormat::Q8_0,
                GgmlType::Q4_K => GgufFormat::Q4K,
                _ => GgufFormat::Q6K,
            };
            let (k, n) = (ta.dims[0], ta.nbytes / (ta.dims[0] / fmt.block_elems() * fmt.block_bytes()));
            let bb = fmt.block_bytes();
            let diff = ra.chunks(bb).zip(rb.chunks(bb)).filter(|(x, y)| x != y).count();
            let x = s.array(&ta.name).unwrap().astype(rustmlx::Dtype::F32).to_vec().unwrap();
            let (pa, pb) = (reference::gguf::repack(fmt, &ra, n, k).unwrap(), reference::gguf::repack(fmt, &rb, n, k).unwrap());
            let mut worst = 0.0f32;
            for r in 0..n {
                for c in 0..k {
                    let xv = x[r * k + c];
                    let ea = (reference::gguf::dequant_f32(fmt, &pa, k, r, c) - xv).abs();
                    let eb = (reference::gguf::dequant_f32(fmt, &pb, k, r, c) - xv).abs();
                    worst = worst.max((ea - eb).abs());
                }
            }
            println!("{env} {}: {diff} of {} blocks differ, max |reconstruction error difference| {worst:e}", ta.name, ra.len() / bb);
        }
        println!("{env}: {same} of {total} tensors byte-identical ({quantised} quantised, {weights} weights)");
        let whole = std::fs::read(&out).unwrap() == std::fs::read(&theirs).unwrap();
        println!("{env}: whole file byte-identical: {whole}");
        assert_eq!(same, total, "{env}");
    }
    assert!(any, "set at least one RUSTMLX_QUANT_LLAMA_* variable");
}

/// Review fixes: `q4_k` is llama-quantize's alias of the Q4_K_M mix; the output may not be the
/// input file; q4_k_m needs block_count.
#[test]
fn quantize_cli_semantics() {
    assert_eq!(QuantType::parse("q4_k"), Some(QuantType::Q4KM));
    assert_eq!(QuantType::parse("Q4_K_PURE"), Some(QuantType::Q4K));
    let dir = std::env::temp_dir().join(format!("rustmlx-qcli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("same.gguf");
    write_model(&p, &metadata("qwen3"), &model(3));
    let before = std::fs::read(&p).unwrap();
    let r = rustmlx::gguf_quantize::quantize_gguf(&p, &p, QuantType::Q8_0, &Default::default());
    assert!(matches!(r, Err(rustmlx::Error::InvalidArgument(_))), "{:?}", r.err());
    assert_eq!(std::fs::read(&p).unwrap(), before, "the input was modified");
}
