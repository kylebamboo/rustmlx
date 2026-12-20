#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! The quantiser's newer targets and per-tensor options: `q4_1`, `q4_k_s`, `q3_k_l`, `mxfp4_moe`,
//! the Q4_0/Q5_0 imatrix ffn_down guard, `--tensor-type` (regex search, first differing match wins,
//! mixing counters untouched), `--leave-output-tensor`, `--output-tensor-type` /
//! `--token-embedding-type`, and the K-quant mixes on more architectures. The type plans here were
//! checked against the reference quantiser (types, bytes, offsets, metadata) (`llama-quantize` 1.2.0, Homebrew) by the
//! ignored `agrees_with_reference_quantiser` (set `RUSTMLX_REF_QUANTIZE` to the binary).

use reference::rng::Rng;
use rustmlx::gguf::{GgmlType, Gguf, Value};
use rustmlx::gguf_quantize::{PlanOverrides, QuantImatrix, QuantType, QuantizeOptions, plan_overridden, quantize_gguf};
use rustmlx::gguf_write::{GgufWriter, TensorSpec};
use rustmlx::imatrix::{Imatrix, ImatrixEntry, ImatrixFormat};
use rustmlx::Device;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const E: usize = 256;
const FF: usize = 512;

#[path = "support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

fn tmp(name: &str) -> TmpPath {
    TmpPath::new("rustmlx-qoverrides", name)
}

/// A synthetic F16 model (`layers` layers, 4 heads of 64, `kv` KV heads; an untied output when
/// `untied`), tensors in the reference quantiser's order.
fn model(path: &Path, arch: &str, layers: usize, kv: usize, untied: bool) {
    model_with(path, arch, layers, kv, untied, 0);
}

/// [`model`], with `experts > 0`: 3-D `ffn_{gate,up,down}_exps` (2 used, width 256) and a router
/// instead of the dense FFN.
fn model_with(path: &Path, arch: &str, layers: usize, kv: usize, untied: bool, experts: usize) {
    let k = |s: &str| format!("{arch}.{s}");
    let mut md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        ("general.name".into(), Value::String("synthetic".into())),
        (k("block_count"), Value::U32(layers as u32)),
        (k("context_length"), Value::U32(4096)),
        (k("embedding_length"), Value::U32(E as u32)),
        (k("feed_forward_length"), Value::U32(FF as u32)),
        (k("attention.head_count"), Value::U32(4)),
        (k("attention.head_count_kv"), Value::U32(kv as u32)),
        (k("rope.freq_base"), Value::F32(10000.0)),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        ("general.file_type".into(), Value::U32(1)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
    ];
    if experts > 0 {
        md.extend([(k("expert_count"), Value::U32(experts as u32)), (k("expert_used_count"), Value::U32(2)), (k("expert_feed_forward_length"), Value::U32(256))]);
    }
    let mut r = Rng::new(layers as u64 * 7 + kv as u64);
    let mut t: Vec<(TensorSpec, Vec<u8>)> = vec![];
    let mut add = |name: String, dims: Vec<usize>| {
        let n: usize = dims.iter().product();
        let norm = dims.len() == 1;
        let bytes: Vec<u8> = if norm {
            (0..n).flat_map(|_| (1.0 + r.uniform(-0.2, 0.2)).to_le_bytes()).collect()
        } else {
            (0..n).flat_map(|_| reference::fp::f32_to_f16(r.uniform(-0.1, 0.1)).to_le_bytes()).collect()
        };
        t.push((TensorSpec { name, ty: if norm { GgmlType::F32 } else { GgmlType::F16 }, dims }, bytes));
    };
    add("output_norm.weight".into(), vec![E]);
    add("token_embd.weight".into(), vec![E, 64]);
    if untied {
        add("output.weight".into(), vec![E, 64]);
    }
    for i in 0..layers {
        let b = format!("blk.{i}");
        add(format!("{b}.attn_k.weight"), vec![E, kv * 64]);
        add(format!("{b}.attn_norm.weight"), vec![E]);
        add(format!("{b}.attn_output.weight"), vec![E, E]);
        add(format!("{b}.attn_q.weight"), vec![E, E]);
        add(format!("{b}.attn_v.weight"), vec![E, kv * 64]);
        add(format!("{b}.ffn_norm.weight"), vec![E]);
        if experts > 0 {
            add(format!("{b}.ffn_down_exps.weight"), vec![256, E, experts]);
            add(format!("{b}.ffn_gate_exps.weight"), vec![E, 256, experts]);
            add(format!("{b}.ffn_gate_inp.weight"), vec![E, experts]);
            add(format!("{b}.ffn_up_exps.weight"), vec![E, 256, experts]);
        } else {
            add(format!("{b}.ffn_down.weight"), vec![FF, E]);
            add(format!("{b}.ffn_gate.weight"), vec![E, FF]);
            add(format!("{b}.ffn_up.weight"), vec![E, FF]);
        }
    }
    let layer = |n: &str| n.strip_prefix("blk.").and_then(|x| x.split('.').next()).and_then(|x| x.parse::<i64>().ok()).unwrap_or(-1);
    t.sort_by_key(|(s, _)| (layer(&s.name), s.name.clone()));
    let f = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    let mut w = GgufWriter::new(f, &md, t.iter().map(|(s, _)| s.clone()).collect()).unwrap();
    for (_, b) in &t {
        w.write_tensor(b).unwrap();
    }
    w.finish().unwrap();
}

fn imatrix_for(src: &Path) -> PathBuf {
    let g = Gguf::open(src, Device::Cpu).unwrap();
    let mut r = Rng::new(5);
    let mut entries = BTreeMap::new();
    for t in g.tensors().iter().filter(|t| t.dims.len() == 2 && t.name != "token_embd.weight") {
        let in_sum2 = (0..t.dims[0]).map(|_| r.uniform(0.0, 2.0) * r.uniform(0.0, 2.0) * 100.0).collect();
        entries.insert(t.name.clone(), ImatrixEntry { in_sum2, counts: vec![100], in_sum: None });
    }
    let im = Imatrix { format: ImatrixFormat::Gguf, entries, datasets: vec!["calib.txt".into()], chunk_count: 2, chunk_size: 50 };
    let p = src.with_extension("imatrix.gguf");
    std::fs::write(&p, im.to_gguf_bytes().unwrap()).unwrap();
    p
}

/// The cases: (tag, our type, reference type name, imatrix, reference CLI options, our overrides).
#[allow(clippy::type_complexity)]
fn cases() -> Vec<(&'static str, QuantType, &'static str, bool, Vec<&'static str>, PlanOverrides)> {
    let ov = |tt: &[&str], leave: bool, out: Option<GgmlType>, emb: Option<GgmlType>| {
        let mut o = PlanOverrides { leave_output_tensor: leave, output_tensor_type: out, token_embedding_type: emb, ..Default::default() };
        for a in tt {
            o.push_tensor_type(a).unwrap();
        }
        o
    };
    vec![
        ("q4_1", QuantType::Q4_1, "Q4_1", false, vec![], ov(&[], false, None, None)),
        ("q4_1-im", QuantType::Q4_1, "Q4_1", true, vec![], ov(&[], false, None, None)),
        ("q4_k_s", QuantType::Q4KS, "Q4_K_S", false, vec![], ov(&[], false, None, None)),
        ("q3_k_l", QuantType::Q3KL, "Q3_K_L", false, vec![], ov(&[], false, None, None)),
        ("q4_0-im", QuantType::Q4_0, "Q4_0", true, vec![], ov(&[], false, None, None)),
        ("q5_0-im", QuantType::Q5_0, "Q5_0", true, vec![], ov(&[], false, None, None)),
        ("mxfp4_moe", QuantType::MXFP4MoE, "MXFP4_MOE", false, vec![], ov(&[], false, None, None)),
        (
            "tt",
            QuantType::Q4KM,
            "Q4_K_M",
            false,
            vec!["--tensor-type", "attn_v=q8_0", "--tensor-type", r"BLK\.[13]\.ffn_down=Q5_0", "--tensor-type", "ffn_up=q4_k"],
            ov(&["attn_v=q8_0", r"BLK\.[13]\.ffn_down=Q5_0", "ffn_up=q4_k"], false, None, None),
        ),
        ("tt-blk0", QuantType::Q4KM, "Q4_K_M", false, vec!["--tensor-type", "blk.0.attn_v=q8_0"], ov(&["blk.0.attn_v=q8_0"], false, None, None)),
        ("out-only", QuantType::Q4KM, "Q4_K_M", false, vec!["--output-tensor-type", "q8_0"], ov(&[], false, Some(GgmlType::Q8_0), None)),
        ("leave", QuantType::Q4KM, "Q4_K_M", false, vec!["--leave-output-tensor"], ov(&[], true, None, None)),
        (
            "out-emb",
            QuantType::Q3KM,
            "Q3_K_M",
            false,
            vec!["--output-tensor-type", "q8_0", "--token-embedding-type", "q4_1"],
            ov(&[], false, Some(GgmlType::Q8_0), Some(GgmlType::Q4_1)),
        ),
    ]
}

/// What our plan chooses for the model, by tensor name.
fn our_types(src: &Path, qt: QuantType, im: bool, ov: &PlanOverrides) -> BTreeMap<String, GgmlType> {
    let g = Gguf::open(src, Device::Cpu).unwrap();
    let types = plan_overridden(&g, qt, im, ov).unwrap();
    g.tensors().iter().zip(types).map(|(t, ty)| (t.name.clone(), ty)).collect()
}

#[test]
fn plans_of_the_new_targets_and_options() {
    let src = tmp("plan-llama.gguf");
    model(&src, "llama", 8, 1, true);
    let ty = |c: &str| {
        let (_, qt, _, im, _, ov) = cases().into_iter().find(|c2| c2.0 == c).unwrap();
        our_types(&src, qt, im, &ov)
    };
    use GgmlType::*;
    // q4_1: every matrix Q4_1, the output Q6_K
    let t = ty("q4_1");
    assert!(t["blk.3.attn_q.weight"] == Q4_1 && t["output.weight"] == Q6_K && t["token_embd.weight"] == Q4_1 && t["blk.0.attn_norm.weight"] == F32);
    // q4_k_s: attn_v Q5_K on the first 4 layers, ffn_down Q5_K on layer 0 (< 8 / 8)
    let t = ty("q4_k_s");
    assert!(t["blk.3.attn_v.weight"] == Q5_K && t["blk.4.attn_v.weight"] == Q4_K && t["blk.0.ffn_down.weight"] == Q5_K && t["blk.1.ffn_down.weight"] == Q4_K);
    // q3_k_l: attn_v, attn_output and ffn_down Q5_K, the rest Q3_K
    let t = ty("q3_k_l");
    assert!(t["blk.5.attn_v.weight"] == Q5_K && t["blk.5.attn_output.weight"] == Q5_K && t["blk.5.ffn_down.weight"] == Q5_K && t["blk.5.ffn_up.weight"] == Q3_K);
    // Q4_0 / Q5_0 with an imatrix: ffn_down of layer 0 Q4_1 / Q5_1
    assert!(ty("q4_0-im")["blk.0.ffn_down.weight"] == Q4_1 && ty("q4_0-im")["blk.1.ffn_down.weight"] == Q4_0);
    assert!(ty("q5_0-im")["blk.0.ffn_down.weight"] == Q5_1);
    // mxfp4_moe on a dense model: every matrix Q8_0 (no 3-D experts)
    assert!(ty("mxfp4_moe").values().all(|&t| matches!(t, Q8_0 | F32)));
    // --tensor-type: attn_v forced Q8_0; ffn_down of layers 1 and 3 Q5_0; ffn_up = q4_k equals the
    // base type, so no override and the mix applies (Q4_K)
    let t = ty("tt");
    assert!(t["blk.6.attn_v.weight"] == Q8_0 && t["blk.1.ffn_down.weight"] == Q5_0 && t["blk.0.ffn_down.weight"] == Q6_K && t["blk.4.ffn_up.weight"] == Q4_K);
    // --leave-output-tensor keeps output F16; --output-tensor-type / --token-embedding-type
    assert_eq!(ty("leave")["output.weight"], F16);
    let t = ty("out-emb");
    assert!(t["output.weight"] == Q8_0 && t["token_embd.weight"] == Q4_1);
    // mxfp4_moe on an MoE model: 3-D experts MXFP4, every other matrix (the output too) Q8_0
    let moe = tmp("plan-qwen3moe.gguf");
    model_with(&moe, "qwen3moe", 4, 1, true, 4);
    let t = our_types(&moe, QuantType::MXFP4MoE, false, &PlanOverrides::default());
    assert!(t["blk.2.ffn_up_exps.weight"] == MXFP4 && t["blk.2.ffn_down_exps.weight"] == MXFP4 && t["blk.2.attn_q.weight"] == Q8_0);
    assert!(t["output.weight"] == Q8_0 && t["blk.2.ffn_gate_inp.weight"] == F16);
    // K-quant mixes accepted on more architectures (same rules)
    for arch in ["gemma4", "phi3", "deepseek2", "gpt-oss"] {
        let p = tmp(&format!("plan-{arch}.gguf"));
        model(&p, arch, 8, 1, true);
        assert_eq!(our_types(&p, QuantType::Q4KM, false, &PlanOverrides::default())["blk.0.attn_v.weight"], Q6_K, "{arch}");
    }
}

/// A `--tensor-type` override replaces the mixing rules for its tensor, which therefore does not
/// advance the attn_v / ffn_down counters: the reference quantiser (1.2.0, checked by the `tt-blk0`
/// case) shifts the later layers' Q6_K upgrades by one.
#[test]
fn overridden_tensor_does_not_advance_mix_counters() {
    let src = tmp("plan-llama-tt0.gguf");
    model(&src, "llama", 8, 1, true);
    let (_, qt, _, im, _, ov) = cases().into_iter().find(|c| c.0 == "tt-blk0").unwrap();
    let t = our_types(&src, qt, im, &ov);
    use GgmlType::*;
    // use_more_bits(i, 8) for i in {0, 3, 6, 7}; blk.1..7 are counted from 0
    let v: Vec<GgmlType> = (0..8).map(|l| t[&format!("blk.{l}.attn_v.weight")]).collect();
    assert_eq!(v, [Q8_0, Q6_K, Q4_K, Q4_K, Q6_K, Q4_K, Q4_K, Q6_K]);
}

/// With tied embeddings (no `output.weight`), `--output-tensor-type` sets `token_embd.weight`
/// (`--token-embedding-type`, when given, takes precedence); pure types keep the base type.
#[test]
fn output_tensor_type_applies_to_tied_token_embd() {
    let src = tmp("plan-qwen3-tied.gguf");
    model(&src, "qwen3", 8, 1, false);
    let (_, qt, _, im, _, ov) = cases().into_iter().find(|c| c.0 == "out-only").unwrap();
    assert_eq!(our_types(&src, qt, im, &ov)["token_embd.weight"], GgmlType::Q8_0);
    let (_, qt, _, im, _, ov) = cases().into_iter().find(|c| c.0 == "out-emb").unwrap();
    assert_eq!(our_types(&src, qt, im, &ov)["token_embd.weight"], GgmlType::Q4_1);
    let pure = PlanOverrides { output_tensor_type: Some(GgmlType::Q8_0), ..Default::default() };
    assert_eq!(our_types(&src, QuantType::Q4K, false, &pure)["token_embd.weight"], GgmlType::Q4_K);
}

/// On an 8-expert model attn_output is Q5_K only for the reference's 8-expert list, which does not
/// include Q3_K_L: that keeps the base Q3_K (the Q3_K_L -> Q5_K rule is for other expert counts).
#[test]
fn q3_k_l_attn_output_on_8_experts_keeps_base() {
    let src = tmp("plan-qwen3moe8.gguf");
    model_with(&src, "qwen3moe", 8, 1, true, 8);
    let t = our_types(&src, QuantType::Q3KL, false, &PlanOverrides::default());
    assert_eq!(t["blk.3.attn_output.weight"], GgmlType::Q3_K);
    assert_eq!(our_types(&src, QuantType::Q3KM, false, &PlanOverrides::default())["blk.3.attn_output.weight"], GgmlType::Q5_K);
    let src4 = tmp("plan-qwen3moe4.gguf");
    model_with(&src4, "qwen3moe", 8, 1, true, 4);
    assert_eq!(our_types(&src4, QuantType::Q3KL, false, &PlanOverrides::default())["blk.3.attn_output.weight"], GgmlType::Q5_K);
}

/// Comparison with the reference quantiser (`RUSTMLX_REF_QUANTIZE`): types, tensor bytes, offsets,
/// logical dims and metadata, for every case above,
/// on an 8-layer llama with GQA and an untied output, a tied qwen3, and a 4- and an 8-expert qwen3moe.
#[test]
#[ignore = "needs RUSTMLX_REF_QUANTIZE (the reference quantiser binary)"]
fn agrees_with_reference_quantiser() {
    let lq = std::env::var("RUSTMLX_REF_QUANTIZE").expect("RUSTMLX_REF_QUANTIZE");
    for (arch, untied, experts) in [("llama", true, 0), ("qwen3", false, 0), ("qwen3moe", true, 4), ("qwen3moe", true, 8)] {
        let src = tmp(&format!("ref-{arch}{experts}.gguf"));
        model_with(&src, arch, 8, 1, untied, experts);
        let im_path = imatrix_for(&src);
        for (tag, qt, name, im, args, ov) in cases() {
            let theirs = tmp(&format!("ref-{arch}-{tag}-theirs.gguf"));
            let mut cmd = std::process::Command::new(&lq);
            if im {
                cmd.arg("--imatrix").arg(&im_path);
            }
            let st = cmd.args(&args).arg(&src).arg(&theirs).arg(name).output().unwrap();
            assert!(st.status.success(), "{arch} {tag}: {}", String::from_utf8_lossy(&st.stderr));
            let ours = tmp(&format!("ref-{arch}-{tag}-ours.gguf"));
            let imatrix = im.then(|| QuantImatrix::open(&im_path).unwrap());
            quantize_gguf(&src, &ours, qt, &QuantizeOptions { imatrix, overrides: ov, ..Default::default() }).unwrap();
            let (a, b) = (Gguf::open(&ours, Device::Cpu).unwrap(), Gguf::open(&theirs, Device::Cpu).unwrap());
            for t in a.tensors() {
                assert_eq!(t.ty, b.info(&t.name).unwrap().ty, "{arch} {tag}: {} type", t.name);
            }
            for t in a.tensors() {
                assert!(a.raw_bytes(&t.name).unwrap() == b.raw_bytes(&t.name).unwrap(), "{arch} {tag}: {} ({}) bytes differ", t.name, t.ty.name());
            }
            assert_eq!(a.header().metadata, b.header().metadata, "{arch} {tag}: metadata");
            // (llama-quantize 1.2.0 pads every tensor's dims to 4 in the header; the logical dims,
            // offsets, metadata and data agree)
            let trim = |d: &[usize]| d[..d.iter().rposition(|&x| x != 1).map_or(1, |i| i + 1)].to_vec();
            for t in a.tensors() {
                let u = b.info(&t.name).unwrap();
                assert_eq!((trim(&t.dims), t.offset), (trim(&u.dims), u.offset), "{arch} {tag}: {} dims / offset", t.name);
            }
            for p in [&ours, &theirs] {
                let _ = std::fs::remove_file(p);
            }
        }
    }
}
