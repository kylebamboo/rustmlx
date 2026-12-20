#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Load memory: the allocator's mapped / owned byte counters, and the GGUF decoder load (the
//! stacked q/k/v and gate/up copies of a layer replace that layer's unstacked originals as the
//! load goes, and the model built that way is the one built from weights kept whole, bit for
//! bit, on both streams).
//!
//! Its own test binary: these tests read the process-wide allocator counters, which other
//! tests running in parallel threads would disturb; every test here takes `SERIAL`.

#[path = "support/gguf_writer.rs"]
mod gguf_writer;

use gguf_writer::{Md, T, build, tmp};
use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::gguf::{GgmlType, Gguf};
use rustmlx::nn::{Config, FeedForward, LlamaModel, Mixer, Projections, Weights};
use rustmlx::{Array, Device, GgufFormat, GgufWeight, alloc, json};
use std::collections::HashMap;

static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

const D: usize = 256;
const H: usize = 4;
const HKV: usize = 2;
const HD: usize = 64;
const F: usize = 512;
const V: usize = 256;
const L: usize = 8;

/// Random Q8_0 blocks for a row-major [rows, k] weight.
fn q8_0(r: &mut Rng, rows: usize, k: usize) -> Vec<u8> {
    let mut out = vec![];
    for _ in 0..rows * k / 32 {
        out.extend((Dtype::F16.store(r.uniform(1.0 / 512.0, 1.0 / 64.0)) as u16).to_le_bytes());
        out.extend((0..32).map(|_| (r.next_u32() & 0xff) as u8));
    }
    out
}

fn f32_bytes(r: &mut Rng, n: usize) -> Vec<u8> {
    (0..n).flat_map(|_| r.uniform(0.9, 1.1).to_le_bytes()).collect()
}

/// `(gguf name suffix, rows, cols)` of every quantised matrix of a layer.
const MATS: [(&str, usize, usize); 7] = [
    ("attn_q", H * HD, D),
    ("attn_k", HKV * HD, D),
    ("attn_v", HKV * HD, D),
    ("attn_output", D, H * HD),
    ("ffn_gate", F, D),
    ("ffn_up", F, D),
    ("ffn_down", D, F),
];

fn write_model() -> gguf_writer::TmpPath {
    let mut r = Rng::new(4242);
    let k = |s: &str| format!("qwen3.{s}");
    let kvs: Vec<(String, Md)> = vec![
        ("general.architecture".into(), Md::Str("qwen3".into())),
        (k("block_count"), Md::U32(L as u32)),
        (k("context_length"), Md::U32(4096)),
        (k("embedding_length"), Md::U32(D as u32)),
        (k("feed_forward_length"), Md::U32(F as u32)),
        (k("attention.head_count"), Md::U32(H as u32)),
        (k("attention.head_count_kv"), Md::U32(HKV as u32)),
        (k("attention.key_length"), Md::U32(HD as u32)),
        (k("attention.value_length"), Md::U32(HD as u32)),
        (k("rope.freq_base"), Md::F32(1_000_000.0)),
        (k("attention.layer_norm_rms_epsilon"), Md::F32(1e-6)),
        (k("vocab_size"), Md::U32(V as u32)),
    ];
    let q = |name: String, rows: usize, cols: usize, r: &mut Rng| T { name, ty: GgmlType::Q8_0, dims: vec![cols as u64, rows as u64], data: q8_0(r, rows, cols) };
    let norm = |name: String, n: usize, r: &mut Rng| T { name, ty: GgmlType::F32, dims: vec![n as u64], data: f32_bytes(r, n) };
    let mut t = vec![q("token_embd.weight".into(), V, D, &mut r), norm("output_norm.weight".into(), D, &mut r)];
    for i in 0..L {
        for (m, rows, cols) in MATS {
            t.push(q(format!("blk.{i}.{m}.weight"), rows, cols, &mut r));
        }
        for (m, n) in [("attn_norm", D), ("ffn_norm", D), ("attn_q_norm", HD), ("attn_k_norm", HD)] {
            t.push(norm(format!("blk.{i}.{m}.weight"), n, &mut r));
        }
    }
    let kv_refs: Vec<(&str, Md)> = kvs.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let p = tmp("load-peak.gguf");
    std::fs::write(&p, build(&kv_refs, &t, 32)).unwrap();
    p
}

/// Page-rounded bytes of a weight's planes.
fn gguf_bytes(w: &GgufWeight) -> usize {
    let page = |a: &Array| (a.size() * a.dtype().size()).div_ceil(16384) * 16384;
    w.distinct_planes().into_iter().map(page).sum()
}

/// The largest stacked (`Projections::Fused`) bytes of any one layer.
fn max_layer_stacked_bytes(m: &LlamaModel) -> usize {
    let stacked = |p: &Projections| match p {
        Projections::Fused { layer: rustmlx::nn::Linear::Gguf { w, .. }, .. } => gguf_bytes(w),
        _ => 0,
    };
    m.layers
        .iter()
        .map(|b| {
            let qkv = match &b.mixer {
                Mixer::Attention(a) => stacked(&a.qkv),
                Mixer::Linear(_) => 0,
            };
            let gu = match &b.mlp {
                FeedForward::Dense(mlp) => stacked(&mlp.gate_up),
                FeedForward::Moe(_) => 0,
            };
            qkv + gu
        })
        .max()
        .unwrap_or(0)
}

/// Review item: the loader built every layer's stacked q/k/v and gate/up copies while all the
/// unstacked originals were still held, so the load peaked at about the weights plus every
/// stacked copy (2.4 GB over 4.8 GB of weights on an 8B Q4_K_M). Each layer's originals must
/// go as soon as the layer is built: the peak over the weights is a couple of layers' stacks
/// (a layer's originals and its stacks briefly overlap; measured: 1.9 layers here, 9.3 before
/// the fix), well under the `L = 8` of them.
#[test]
fn gguf_load_never_holds_every_layer_twice() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let path = write_model();
    let g = Gguf::open(&path, Device::Gpu).unwrap();
    alloc::clear_cache();
    let before = alloc::owned_bytes();
    alloc::reset_peak();
    let m = g.load_model().unwrap();
    let over = (alloc::peak_owned_bytes() - before) as usize;
    let weights = m.weight_bytes();
    let layer = max_layer_stacked_bytes(&m);
    assert!(layer > 0, "the synthetic layers stack q/k/v and gate/up");
    let slack = 4 * layer;
    eprintln!("owned load peak: {over} B; weights {weights} B; one layer's stacks {layer} B");
    assert!(
        over <= weights + slack,
        "load peaked at {over} B of owned buffers: more than the {weights} B of weights + {slack} B (4 layers' stacks)"
    );
}

/// Review item: `live_bytes` counted a mapped weight file (4,794 MiB on Qwen3-8B) as if it were
/// allocated, so memory diagnostics read the weights twice. The mapping is now reported by
/// `mapped_bytes` (still within `live_bytes`), and `owned_bytes` / `peak_owned_bytes` leave it
/// out: opening a file moves only the mapped count, loading only the owned one, and closing
/// the file returns the mapped count to where it was.
#[test]
fn mapped_weight_files_are_counted_apart_from_owned_buffers() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let path = write_model();
    let file_pages = (std::fs::metadata(&path).unwrap().len() as usize).div_ceil(16384) * 16384;
    alloc::clear_cache();
    let (live0, mapped0, owned0) = (alloc::live_bytes(), alloc::mapped_bytes(), alloc::owned_bytes());
    assert_eq!(live0, owned0 + mapped0);
    alloc::reset_peak();
    let g = Gguf::open(&path, Device::Gpu).unwrap();
    assert_eq!(alloc::mapped_bytes() - mapped0, file_pages as isize, "the whole file is mapped");
    assert_eq!(alloc::owned_bytes(), owned0, "mapping a file allocates nothing");
    assert_eq!(alloc::live_bytes() - live0, file_pages as isize, "live_bytes keeps counting the mapping");
    assert_eq!(alloc::peak_owned_bytes(), owned0, "the owned peak leaves the mapping out");
    let m = g.load_model().unwrap();
    drop(g);
    // every tensor is repacked or copied: closing the file releases the mapping
    assert_eq!(alloc::mapped_bytes(), mapped0);
    assert_eq!((alloc::owned_bytes() - owned0) as usize, m.weight_bytes(), "owned bytes are the weights");
    assert!(alloc::peak_owned_bytes() >= alloc::owned_bytes());
    drop(m);
    alloc::clear_cache();
    assert_eq!((alloc::live_bytes(), alloc::mapped_bytes(), alloc::owned_bytes()), (live0, mapped0, owned0));
}

/// The consuming build is the borrowed build: same projection layout, same bits in every
/// base array, same logits, on the GPU and the CPU stream.
#[test]
fn owned_build_equals_borrowed_build_on_both_streams() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let cfg_json = format!(
        r#"{{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": {D},
            "num_hidden_layers": 2, "num_attention_heads": {H}, "num_key_value_heads": {HKV},
            "head_dim": {HD}, "intermediate_size": {F}, "vocab_size": {V}, "rms_norm_eps": 1e-6,
            "tie_word_embeddings": true, "rope_theta": 1000000.0}}"#
    );
    for dev in [Device::Gpu, Device::Cpu] {
        let weights = || {
            let mut r = Rng::new(99);
            let mut arrays = HashMap::new();
            let mut gguf = HashMap::new();
            let mut qw = |name: &str, rows: usize, cols: usize, r: &mut Rng| {
                gguf.insert(name.to_string(), GgufWeight::from_blocks(&q8_0(r, rows, cols), GgufFormat::Q8_0, &[rows, cols], dev).unwrap());
            };
            qw("model.embed_tokens.weight", V, D, &mut r);
            for i in 0..2 {
                let p = format!("model.layers.{i}");
                for (n, rows, cols) in [("self_attn.q_proj", H * HD, D), ("self_attn.k_proj", HKV * HD, D), ("self_attn.v_proj", HKV * HD, D), ("self_attn.o_proj", D, H * HD), ("mlp.gate_proj", F, D), ("mlp.up_proj", F, D), ("mlp.down_proj", D, F)] {
                    qw(&format!("{p}.{n}.weight"), rows, cols, &mut r);
                }
                for (n, len) in [("input_layernorm", D), ("post_attention_layernorm", D), ("self_attn.q_norm", HD), ("self_attn.k_norm", HD)] {
                    let v: Vec<f32> = (0..len).map(|_| r.uniform(0.9, 1.1)).collect();
                    arrays.insert(format!("{p}.{n}.weight"), Array::from_slice(&v, &[len], dev).unwrap());
                }
            }
            let v: Vec<f32> = (0..D).map(|_| r.uniform(0.9, 1.1)).collect();
            arrays.insert("model.norm.weight".to_string(), Array::from_slice(&v, &[D], dev).unwrap());
            Weights::from_parts(arrays, gguf)
        };
        let cfg = || Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
        let kept = weights();
        let a = LlamaModel::from_weights(cfg(), &kept, dev).unwrap();
        let b = LlamaModel::from_weights_owned(cfg(), weights(), dev).unwrap();
        for (la, lb) in a.layers.iter().zip(&b.layers) {
            let (Mixer::Attention(x), Mixer::Attention(y)) = (&la.mixer, &lb.mixer) else { panic!("attention layers") };
            assert!(matches!((&x.qkv, &y.qkv), (Projections::Fused { .. }, Projections::Fused { .. })), "q/k/v stacked both ways");
        }
        let (xa, xb) = (rustmlx::lora::base_arrays(&a), rustmlx::lora::base_arrays(&b));
        assert_eq!(xa.len(), xb.len());
        for (p, q) in xa.iter().zip(&xb) {
            assert_eq!((p.shape(), p.dtype()), (q.shape(), q.dtype()));
            assert_eq!(p.to_bits().unwrap(), q.to_bits().unwrap(), "{dev:?}: a base array differs");
        }
        let tokens = [3u32, 17, 95, 0, 42, 7];
        let la = a.forward(&tokens, &mut a.new_cache(), false).unwrap().to_bits().unwrap();
        let lb = b.forward(&tokens, &mut b.new_cache(), false).unwrap().to_bits().unwrap();
        assert_eq!(la, lb, "{dev:?}: logits differ");
    }
}
