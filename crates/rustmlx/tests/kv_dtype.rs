#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! The 16-bit KV store under f32 activations, bf16 by default (docs/FP_CONTRACT_KV_DTYPE.md):
//! - ops: every attention path over f16/bf16 K and V with f32 queries (exact decode and
//!   prefill, both P·V tiles, forced passes, the causal skip on and off, Tk = 0; flash decode
//!   with one and several segments, flash prefill; window/sinks KV attention with the ring
//!   wrapped) gives GPU == CPU == the f32 op over the exactly widened copies, on head-strided
//!   views of a store at odd offsets;
//! - models: every mode GPU == CPU, chunked == one-shot == token by token, the stored rows
//!   are the contract's rounding of the f32 cache's rows, `store_dtype: None` is the bf16
//!   store's bits and `Some(F32)` the f32 cache's (the opt-out), the refusals;
//! - memory: the estimate's store and conversion terms, and the measured cache bytes.
//!
//! Tests here touch process-wide knobs (attention passes, P·V tile, query chunk rows) and
//! counters, so they run one at a time.

use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::kvcache::{KvCacheConfig, KvDims, KvLayout, KvQuant, KvUse, estimate, set_query_chunk_rows};
use rustmlx::nn::{Config, LlamaModel, Weights};
use rustmlx::{Array, AttnImpl, AttnMask, Device, alloc};
use std::sync::Mutex;

static SERIAL: Mutex<()> = Mutex::new(());
fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

const STORES: [Dtype; 2] = [Dtype::F16, Dtype::BF16];

fn rand(r: &mut Rng, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| r.uniform(-scale, scale)).collect()
}

/// One attention op over (q, k, v).
type Op<'a> = &'a dyn Fn(&Array, &Array, &Array) -> Array;

/// The K and V inputs of [`agree`].
#[derive(Copy, Clone)]
struct Kv {
    /// K values uniform in (-k_scale, k_scale)
    k_scale: f32,
    /// every V value this constant (else uniform in (-1.5, 1.5))
    v_const: Option<f32>,
    /// K of the last key of KV head 0 is +inf
    inf_last_key: bool,
    /// V of the last key of KV head 0 is +inf
    inf_last_value: bool,
}
const KV: Kv = Kv { k_scale: 1.5, v_const: None, inf_last_key: false, inf_last_value: false };

/// `op` over f32 queries [1, h, tq, d] and K, V stored in `st` as the rows `off .. off + tk` of a
/// [1, hkv, rows, d] store (a head-strided view at an element offset), on both streams, against
/// the f32 op over the widened copies `astype(F32)` of the same views. Returns the GPU bits.
#[allow(clippy::too_many_arguments)]
fn agree(op: Op, what: &str, r: &mut Rng, st: Dtype, (h, hkv, tq, d): (usize, usize, usize, usize), (rows, off, tk): (usize, usize, usize), kvs: Kv) -> Vec<u32> {
    let (qv, mut kv, mut vv) = (rand(r, h * tq * d, 1.5), rand(r, hkv * rows * d, kvs.k_scale), rand(r, hkv * rows * d, 1.5));
    if let Some(c) = kvs.v_const {
        vv.fill(c);
    }
    if kvs.inf_last_key {
        kv[(off + tk - 1) * d] = f32::INFINITY;
    }
    if kvs.inf_last_value {
        vv[(off + tk - 1) * d] = f32::INFINITY;
    }
    let mut outs = vec![];
    for dev in [Device::Gpu, Device::Cpu] {
        let q = Array::from_slice(&qv, &[1, h, tq, d], dev).unwrap();
        let store = |x: &[f32]| Array::from_slice(x, &[1, hkv, rows, d], dev).unwrap().astype(st).slice(2, off, off + tk);
        let (k, v) = (store(&kv), store(&vv));
        assert_eq!(k.dtype(), st);
        let got = op(&q, &k, &v).to_bits().unwrap();
        let want = op(&q, &k.astype(Dtype::F32), &v.astype(Dtype::F32)).to_bits().unwrap();
        assert!(got == want, "{what}: {dev:?} {st:?} store != f32 op over the widened copies (h {h} hkv {hkv} tq {tq} d {d} tk {tk} off {off})");
        outs.push(got);
    }
    assert!(outs[0] == outs[1], "{what}: GPU != CPU ({st:?}, tq {tq}, tk {tk}, d {d})");
    outs.swap_remove(0)
}

#[test]
fn exact_attention_over_a_16_bit_store() {
    let _g = serial();
    let mut r = Rng::new(7);
    for st in STORES {
        for (h, hkv, d) in [(4, 2, 64), (2, 2, 128), (3, 1, 80)] {
            // decode schedule (Tq <= 4), the fused kernel (Tk = 0), prefill (one and several passes)
            for (tq, tk, off) in [(1, 1, 0), (1, 37, 3), (3, 300, 4), (4, 257, 1), (5, 0, 0), (7, 7, 0), (70, 70, 2), (33, 300, 4)] {
                let rows = off + tk + 5;
                for mask in [AttnMask::None, AttnMask::Causal { offset: (tk - tq.min(tk)) as u32, window: 0 }, AttnMask::Causal { offset: (tk - tq.min(tk)) as u32, window: 16 }] {
                    let op = |q: &Array, k: &Array, v: &Array| Array::try_attention(q, k, v, 0.125, mask).unwrap();
                    agree(&op, &format!("exact {mask:?}"), &mut r, st, (h, hkv, tq, d), (rows, off, tk), KV);
                }
            }
        }
        // prefill passes of 16 rows and both P·V tiles, with the causal skip on (finite inputs
        // within the bound) and off: K of 1e36 (64 · 1.5 · 1e36 is past the 1e37 bound in bf16;
        // inf in f16), and an infinite masked key (skipping it would hide the NaN it gives)
        let causal = AttnMask::Causal { offset: 200, window: 0 };
        let op = |q: &Array, k: &Array, v: &Array| Array::try_attention(q, k, v, 0.125, causal).unwrap();
        for (rows, tile) in [(16, 1), (16, 2), (0, 2)] {
            alloc::set_attention_chunk_rows(rows);
            alloc::set_attention_pv_tile(tile);
            let dims = (4, 2, 60, 64);
            agree(&op, &format!("exact prefill rows {rows} tile {tile}"), &mut r, st, dims, (270, 3, 260), KV);
            agree(&op, "exact prefill, skip off (|K| 1e36)", &mut r, st, dims, (270, 3, 260), Kv { k_scale: 1e36, ..KV });
            let o = agree(&op, "exact prefill, skip off (inf key)", &mut r, st, dims, (270, 3, 260), Kv { inf_last_key: true, ..KV });
            assert!(o.iter().any(|&b| f32::from_bits(b).is_nan()), "the infinite key reaches no row");
            // an infinite masked value: the full chains' fma(+0, inf, acc) are NaN, so no skip
            let o = agree(&op, "exact prefill, skip off (inf value)", &mut r, st, dims, (270, 3, 260), Kv { inf_last_value: true, ..KV });
            assert!(o.iter().any(|&b| f32::from_bits(b).is_nan()), "the infinite value reaches no row");
            // -0 outputs: near-uniform p (tiny K) times V = -2^-120 underflows at every step, so
            // every chain is -0; skipped keys' V have the sign bit set, so the skip correction
            // must keep -0 (bf16 holds -2^-120; f16 rounds it to -0, giving +0 chains)
            let v = -(2f32.powi(-120));
            let o = agree(&op, "exact prefill, -0 outputs", &mut r, st, dims, (270, 3, 260), Kv { k_scale: 0.01, v_const: Some(v), ..KV });
            if st == Dtype::BF16 {
                assert!(o.iter().all(|&b| b == 0x8000_0000), "{st:?}: expected -0 everywhere");
            }
        }
        alloc::set_attention_chunk_rows(0);
        alloc::set_attention_pv_tile(0);
    }
}

/// The single-pass fused `attention` kernel (Tq > 4 with Tk = 0; for Tk > 0 it is the decode
/// scratch cap's fallback, tested over 16-bit stores in tests/attention_scratch.rs) has the mixed f32-Q / 16-bit-KV instantiations of the
/// staged kernels: GPU == CPU == the f32 op over the widened copies at Tk = 0, every mask, and
/// both pipelines exist under the names the fused branch picks (`attention_f32_kv{f16,bf16}`).
#[test]
fn fused_attention_kernel_over_a_16_bit_store() {
    let _g = serial();
    let mut r = Rng::new(13);
    let ctx = rustmlx::context().unwrap();
    for st in STORES {
        ctx.pipeline(&format!("attention_f32_kv{}", st.name())).unwrap();
        for (h, hkv, tq, d) in [(4, 2, 5, 64), (2, 1, 9, 128), (3, 3, 6, 80)] {
            for mask in [AttnMask::None, AttnMask::Causal { offset: 0, window: 0 }, AttnMask::Causal { offset: 7, window: 3 }] {
                let op = |q: &Array, k: &Array, v: &Array| Array::try_attention(q, k, v, 0.125, mask).unwrap();
                let o = agree(&op, &format!("fused, Tk = 0, {mask:?}"), &mut r, st, (h, hkv, tq, d), (4, 2, 0), KV);
                // the fused kernel's Tk = 0 result: no keys, every output +0
                assert!(o.iter().all(|&b| b == 0), "{st:?} {mask:?}: Tk = 0 gives +0");
            }
        }
    }
}

#[test]
fn flash_attention_over_a_16_bit_store() {
    let _g = serial();
    let mut r = Rng::new(8);
    for st in STORES {
        for (h, hkv, d) in [(4, 2, 64), (8, 2, 128), (2, 1, 160)] {
            // decode with one segment and several (split + combine), prefill
            for (tq, tk, off) in [(1, 100, 3), (2, 300, 0), (4, 129, 1), (20, 20, 0), (40, 300, 4)] {
                for window in [0, 50] {
                    let mask = AttnMask::Causal { offset: (tk - tq) as u32, window };
                    let op = |q: &Array, k: &Array, v: &Array| Array::try_flash_attention(q, k, v, 0.125, mask).unwrap();
                    agree(&op, &format!("flash {mask:?}"), &mut r, st, (h, hkv, tq, d), (off + tk + 3, off, tk), KV);
                }
            }
        }
    }
}

/// The window/sinks KV-attention kernels (single and multi-row dispatches) over a 16-bit ring
/// store, wrapped many times.
#[test]
fn kv_attention_over_a_16_bit_store() {
    let _g = serial();
    let mut r = Rng::new(9);
    for st in STORES {
        for (s, w, ring, p0, tq) in [(0, 0, 0, 40, 1), (2, 9, 17, 140, 1), (2, 9, 17, 141, 3), (0, 5, 8, 77, 1), (3, 1, 4, 50, 1)] {
            let lay = KvLayout { sinks: s, window: w, ring };
            let rows = if ring == 0 { p0 as usize + tq } else { (s + ring) as usize };
            for forced in [0, 1] {
                set_query_chunk_rows(forced);
                let op = |q: &Array, k: &Array, v: &Array| Array::try_kv_attention(q, k, v, 0.125, p0, lay, None).unwrap();
                agree(&op, &format!("kv attention {lay:?} p0 {p0}"), &mut r, st, (4, 2, tq, 64), (rows, 0, rows), KV);
            }
            set_query_chunk_rows(0);
        }
    }
}

/// Flash attention over the KV cache (docs/FP_CONTRACT_FLASH_KV.md) with a 16-bit store:
/// window and sinks, the ring wrapped many times, sinks spanning a segment, decode (one and
/// several segments, the dispatched segments only and every segment) and multi-row calls.
#[test]
fn flash_kv_attention_over_a_16_bit_store() {
    let _g = serial();
    let mut r = Rng::new(14);
    for st in STORES {
        let cases = [(0, 0, 0, 40, 1), (0, 0, 0, 300, 6), (2, 9, 17, 140, 1), (2, 9, 17, 141, 3), (0, 5, 8, 77, 1), (3, 1, 4, 50, 1), (4, 130, 300, 1000, 20), (130, 40, 60, 700, 4), (2, 9, 30, 333, 12)];
        for (s, w, ring, p0, tq) in cases {
            let lay = KvLayout { sinks: s, window: w, ring };
            let rows = if ring == 0 { p0 as usize + tq } else { (s + ring) as usize };
            for every in [false, true] {
                let _every = every.then(rustmlx::kvcache::flash_every_segment_for_tests);
                for (h, hkv, d) in [(4, 2, 64), (2, 1, 160)] {
                    let op = |q: &Array, k: &Array, v: &Array| Array::try_kv_attention_with(q, k, v, 0.125, p0, lay, None, AttnImpl::Flash).unwrap();
                    agree(&op, &format!("flash kv attention {lay:?} p0 {p0} every {every}"), &mut r, st, (h, hkv, tq, d), (rows, 0, rows), KV);
                }
            }
        }
    }
}

/// f32 queries over K and V of mismatched or unsupported dtypes are refused, as is the
/// quantised form with a 16-bit store.
#[test]
fn mixed_operands_are_checked() {
    let q = Array::from_slice(&[0.5; 64], &[1, 1, 1, 64], Device::Cpu).unwrap();
    let k = q.astype(Dtype::BF16);
    let (q16, k16) = (q.astype(Dtype::F16), q.astype(Dtype::BF16));
    let m = AttnMask::None;
    assert!(Array::try_attention(&q, &k, &q.astype(Dtype::F16), 1.0, m).is_err()); // K, V differ
    assert!(Array::try_attention(&q16, &k16, &k16, 1.0, m).is_err()); // bf16 under f16
    assert!(Array::try_attention(&k16, &q, &q, 1.0, m).is_err()); // f32 under bf16
    assert!(Array::try_flash_attention(&q16, &k16, &k16, 1.0, m).is_err());
    assert!(Array::try_attention(&q, &k, &k, 1.0, m).is_ok() && Array::try_flash_attention(&q, &k, &k, 1.0, m).is_ok());
    assert!(Array::try_kv_attention(&q16, &k16, &k16, 1.0, 0, KvLayout::FULL, None).is_err());
}

// ---- models --------------------------------------------------------------------------------

const V: usize = 96;

/// A Qwen3-style model (q/k norms, tied embeddings) built in memory with `dt` weights (f32:
/// f32 activations, as a GGUF model): `layers` layers, 4 query heads over 2 KV heads of 64.
fn model(dt: Dtype, layers: usize, dev: Device) -> LlamaModel {
    let (d, h, hkv, hd, f) = (64, 4, 2, 64, 96);
    let mut r = Rng::new(11);
    let mut w = std::collections::HashMap::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let v: Vec<f32> = (0..shape.iter().product()).map(|_| center + r.uniform(-scale, scale)).collect();
        w.insert(name, Array::from_slice(&v, shape, dev).unwrap().astype(dt));
    };
    add("model.embed_tokens.weight".into(), &[V, d], 1.0, 0.0);
    for i in 0..layers {
        let p = format!("model.layers.{i}");
        for (n, o, k) in [("q_proj", h * hd, d), ("k_proj", hkv * hd, d), ("v_proj", hkv * hd, d), ("o_proj", d, h * hd)] {
            add(format!("{p}.self_attn.{n}.weight"), &[o, k], 1.0 / (k as f32).sqrt(), 0.0);
        }
        for n in ["self_attn.q_norm", "self_attn.k_norm"] {
            add(format!("{p}.{n}.weight"), &[hd], 0.3, 1.0);
        }
        for (n, o, k) in [("gate_proj", f, d), ("up_proj", f, d), ("down_proj", d, f)] {
            add(format!("{p}.mlp.{n}.weight"), &[o, k], 1.0 / (k as f32).sqrt(), 0.0);
        }
        for n in ["input_layernorm", "post_attention_layernorm"] {
            add(format!("{p}.{n}.weight"), &[d], 0.3, 1.0);
        }
    }
    add("model.norm.weight".into(), &[d], 0.3, 1.0);
    let config = Config {
        hidden_size: d,
        num_layers: layers,
        num_heads: h,
        num_kv_heads: hkv,
        head_dim: hd,
        intermediate_size: f,
        vocab_size: V,
        rms_norm_eps: 1e-6,
        rope_theta: 1e6,
        rope_scaling: Default::default(),
        tie_word_embeddings: Some(true),
        quantization: None,
        moe: None,
        hybrid: None,
        language_model_prefix: false,
        layer_attn: None,
        attn_temp_scale: None,
        sliding_window: None,
    };
    LlamaModel::from_weights(config, &Weights::from_arrays(w), dev).unwrap()
}

fn tokens(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i.wrapping_mul(2654435761).wrapping_add(seed) >> 7) % V as u32).collect()
}

/// Logits of every position: the prompt as one call, or in calls of `split` tokens.
fn run(m: &LlamaModel, cfg: KvCacheConfig, toks: &[u32], split: Option<usize>) -> Vec<u32> {
    let mut cache = m.new_cache_with(cfg).unwrap();
    let mut out = vec![];
    for part in toks.chunks(split.unwrap_or(toks.len())) {
        out.extend(m.forward(part, &mut cache, false).unwrap().to_bits().unwrap());
    }
    out
}

fn modes(st: Dtype) -> Vec<(&'static str, KvCacheConfig)> {
    let s = Some(st);
    let w = |window, sinks, chunk| KvCacheConfig { window: Some(window), sinks, prefill_chunk: Some(chunk), store_dtype: s, ..Default::default() };
    vec![
        ("full", KvCacheConfig { store_dtype: s, ..Default::default() }),
        ("full chunked", KvCacheConfig { prefill_chunk: Some(5), store_dtype: s, ..Default::default() }),
        ("window 8", w(8, 0, 4)),
        ("window 8 + 2 sinks", w(8, 2, 4)),
        ("window 1 + 1 sink", w(1, 1, 3)),
    ]
}

/// Every mode with a 16-bit store, exact and flash attention (flash in every mode, window and
/// sinks included): GPU == CPU; the prompt in one call == in chunks == token by token (decode ==
/// prefill); a different model from the f32 cache (`Some(F32)`, the opt-in); the default under
/// f32 activations is the bf16 store, bit for bit.
#[test]
fn every_mode_agrees_across_streams_and_chunkings() {
    let _g = serial();
    let (mut g, mut c) = (model(Dtype::F32, 2, Device::Gpu), model(Dtype::F32, 2, Device::Cpu));
    let toks = tokens(37, 1);
    for attn in [AttnImpl::Exact, AttnImpl::Flash] {
        (g.attn_impl, c.attn_impl) = (attn, attn);
        let f32_cache = run(&g, KvCacheConfig { store_dtype: Some(Dtype::F32), ..Default::default() }, &toks, None);
        let bf16 = KvCacheConfig { store_dtype: Some(Dtype::BF16), ..Default::default() };
        assert_eq!(run(&g, KvCacheConfig::default(), &toks, None), run(&g, bf16, &toks, None), "{attn:?}: the default is the bf16 store");
        for st in STORES {
            for (name, cfg) in modes(st) {
                let one = run(&g, cfg, &toks, None);
                assert!(one.iter().all(|&b| f32::from_bits(b).is_finite()), "{name}");
                assert_eq!(one, run(&c, cfg, &toks, None), "{name} {st:?} {attn:?}: GPU != CPU");
                for split in [1, 3, 7] {
                    assert_eq!(run(&g, cfg, &toks, Some(split)), one, "{name} {st:?} {attn:?}: chunks of {split} != one call");
                }
                if cfg.window.is_none() {
                    assert_ne!(one, f32_cache, "{name} {st:?}: the 16-bit store changed nothing");
                }
            }
        }
    }
}

/// The write is the contract's rounding: layer 0's keys and values (whose inputs do not depend
/// on the cache) stored in a 16-bit cache are `store_kv` of the f32 cache's, on both streams.
/// (Kills a write that truncates instead of rounding to nearest even.)
#[test]
fn stored_rows_are_the_rounded_f32_rows() {
    let _g = serial();
    for dev in [Device::Gpu, Device::Cpu] {
        let m = model(Dtype::F32, 1, dev);
        let toks = tokens(29, 3);
        let mut f = m.new_cache_with(KvCacheConfig { store_dtype: Some(Dtype::F32), ..Default::default() }).unwrap();
        m.forward(&toks, &mut f, true).unwrap().eval().unwrap();
        for st in STORES {
            let mut c = m.new_cache_with(KvCacheConfig { store_dtype: Some(st), ..Default::default() }).unwrap();
            m.forward(&toks[..10], &mut c, true).unwrap().eval().unwrap();
            m.forward(&toks[10..], &mut c, true).unwrap().eval().unwrap();
            for (a, b) in [(f.stores(0).unwrap().0, c.stores(0).unwrap().0), (f.stores(0).unwrap().1, c.stores(0).unwrap().1)] {
                assert_eq!((a.dtype(), b.dtype()), (Dtype::F32, st));
                let (wide, narrow) = (a.slice(2, 0, toks.len()).to_vec().unwrap(), b.slice(2, 0, toks.len()).to_bits().unwrap());
                let want: Vec<u32> = wide.iter().map(|&x| reference::kvcache::store_kv(x, st)).collect();
                assert!(narrow == want, "{dev:?} {st:?}: stored rows are not RNE of the f32 rows");
            }
        }
    }
}

/// The write's edge cases on both streams (the cache's write is `astype` to the store dtype,
/// `KvCache::store_rows`): NaN of both signs (canonical), ±65520 (f16 overflow), f16 subnormal
/// results and ties, bf16 subnormal inputs kept (no DAZ), ties to even, ±0, ±inf; equal to
/// `reference::kvcache::store_kv`, bit for bit.
#[test]
fn write_edge_cases_match_store_kv_on_both_streams() {
    let p = |e: i32| 2f32.powi(e);
    let mut vals = vec![
        f32::NAN,
        -f32::NAN,
        f32::from_bits(0x7f80_0001),
        f32::from_bits(0xffc0_1234),
        65520.0,
        -65520.0,
        65519.0,
        p(-25),
        3.0 * p(-25),
        -3.0 * p(-25),
        p(-24) + p(-26),
        p(-14) - p(-25),
        f32::from_bits(0x0000_8001),
        f32::from_bits(0x8000_8001),
        f32::from_bits(0x0000_7fff),
        f32::from_bits(0x0000_8000),
        f32::from_bits(0x0001_8000),
        1.0 + p(-8),
        1.0 + 3.0 * p(-8),
        1.0 + p(-11),
        1.0 + 3.0 * p(-11),
        f32::MAX,
        -f32::MAX,
        0.0,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    let mut r = Rng::new(12);
    vals.extend((0..4096).map(|_| f32::from_bits(r.next_u32())));
    for st in STORES {
        let want: Vec<u32> = vals.iter().map(|&x| reference::kvcache::store_kv(x, st)).collect();
        for dev in [Device::Gpu, Device::Cpu] {
            let got = Array::from_slice(&vals, &[vals.len()], dev).unwrap().astype(st).to_bits().unwrap();
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(g, w, "{st:?} {dev:?}: {:#010x}", vals[i].to_bits());
            }
        }
    }
}

/// The bf16 default applies only to unquantised caches under f32 activations: a quantised cache
/// with `None` and with `Some(F32)` gives the same bits (packed rows, as before), and a bf16
/// model's default cache is its own bf16 store.
#[test]
fn the_default_store_applies_only_where_it_should() {
    let _g = serial();
    let toks = tokens(21, 7);
    let g = model(Dtype::F32, 2, Device::Gpu);
    let q8 = KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() };
    assert_eq!(run(&g, q8, &toks, None), run(&g, KvCacheConfig { store_dtype: Some(Dtype::F32), ..q8 }, &toks, None));
    let mut c = g.new_cache_with(q8).unwrap();
    g.forward(&toks, &mut c, true).unwrap().eval().unwrap();
    assert_eq!(c.stores(0).unwrap().0.dtype(), Dtype::U32);
    let b = model(Dtype::BF16, 2, Device::Gpu);
    assert_eq!(run(&b, KvCacheConfig::default(), &toks, None), run(&b, KvCacheConfig { store_dtype: Some(Dtype::BF16), ..Default::default() }, &toks, None));
    let mut c = g.new_cache_with(KvCacheConfig::default()).unwrap();
    g.forward(&toks, &mut c, true).unwrap().eval().unwrap();
    assert_eq!(c.stores(0).unwrap().0.dtype(), Dtype::BF16, "the f32 model's default store");
}

/// The user's rule and the dtype rule, at cache creation: a 16-bit store never with a
/// quantised cache (Q8 or Q4, full or window), and only under f32 activations.
#[test]
fn refusals_at_cache_creation() {
    let g = model(Dtype::F32, 1, Device::Cpu);
    for st in STORES {
        for q in [KvQuant::Q8, KvQuant::Q4] {
            for window in [None, Some(8)] {
                let cfg = KvCacheConfig { store_dtype: Some(st), quant: Some(q), window, ..Default::default() };
                let e = g.new_cache_with(cfg).err().expect("16-bit store + quantised cache accepted").to_string();
                assert!(e.contains("mutually exclusive"), "{e}");
            }
        }
        g.new_cache_with(KvCacheConfig { store_dtype: Some(st), ..Default::default() }).unwrap();
    }
    let b = model(Dtype::BF16, 1, Device::Cpu);
    assert!(b.new_cache_with(KvCacheConfig { store_dtype: Some(Dtype::F16), ..Default::default() }).is_err());
    assert!(b.new_cache_with(KvCacheConfig { store_dtype: Some(Dtype::F32), ..Default::default() }).is_err());
    b.new_cache_with(KvCacheConfig { store_dtype: Some(Dtype::BF16), ..Default::default() }).unwrap(); // its own dtype: the default
    // ... which, as the default, combines with a quantised cache (as does `Some(F32)` under f32)
    b.new_cache_with(KvCacheConfig { store_dtype: Some(Dtype::BF16), quant: Some(KvQuant::Q8), ..Default::default() }).unwrap();
    g.new_cache_with(KvCacheConfig { store_dtype: Some(Dtype::F32), quant: Some(KvQuant::Q8), ..Default::default() }).unwrap();
    assert!(rustmlx::kvcache::parse_kv_quant("f32").unwrap_err().to_string().contains("activation dtype"));
    assert!(rustmlx::kvcache::parse_kv_quant("bf16").unwrap_err().to_string().contains("--kv-dtype"));
}

// ---- memory --------------------------------------------------------------------------------

/// The estimate: half the f32 store bytes in every stored-row term, the conversion buffers of
/// a call's rows (per layer, layers alive until a flush), the window gather in the store dtype.
#[test]
fn estimate_counts_the_16_bit_store() {
    let m = KvDims { layers: 36, heads: 32, kv_heads: 8, head_dim: 128, dt: Dtype::F32, device: Device::Gpu, attn: AttnImpl::Exact };
    // the default under f32 activations is the bf16 store, term for term (every field, every
    // mode, exact and flash, GPU and CPU, both usages)
    for attn in [AttnImpl::Exact, AttnImpl::Flash] {
        for device in [Device::Gpu, Device::Cpu] {
            let md = KvDims { attn, device, ..m };
            let modes = [
                KvCacheConfig::default(),
                KvCacheConfig { prefill_chunk: Some(2048), ..Default::default() },
                KvCacheConfig { window: Some(4096), sinks: 4, ..Default::default() },
            ];
            for cfg in modes {
                for usage in [KvUse::PromptThenDecode, KvUse::MultiTurn] {
                    for (p, c) in [(1000, 1300), (32_768, 33_000), (70_000, 131_072)] {
                        let bf = KvCacheConfig { store_dtype: Some(Dtype::BF16), ..cfg };
                        assert_eq!(estimate(&md, p, c, &cfg, usage), estimate(&md, p, c, &bf, usage), "{attn:?} {device:?} {cfg:?} {usage:?} {p} {c}");
                    }
                }
            }
        }
    }
    let f32_cfg = KvCacheConfig { prefill_chunk: Some(2048), store_dtype: Some(Dtype::F32), ..Default::default() };
    for st in STORES {
        let cfg = KvCacheConfig { store_dtype: Some(st), ..f32_cfg };
        let (a, b) = (estimate(&m, 32_768, 33_000, &f32_cfg, KvUse::PromptThenDecode), estimate(&m, 32_768, 33_000, &cfg, KvUse::PromptThenDecode));
        assert_eq!((b.bytes_per_token, b.rows), (a.bytes_per_token / 2, a.rows));
        assert_eq!(b.bytes, a.bytes / 2);
        // growth from 32768 rows to 36864: old stores of half the size, so twice as many stay alive
        // under eval's flush (counted as 512 MiB: 8 of 64 MiB, then 16 of 32 MiB)
        assert_eq!((a.growth_bytes, b.growth_bytes), (8 * (64 << 20), 16 * (32 << 20)));
        assert_eq!(b.attention_scratch_bytes, a.attention_scratch_bytes); // f32 scores
        // a 2048-row chunk's K and V rounded: 2 · 8 heads · 2048 · 128 · 2 = 8 MiB per layer,
        // every layer's alive until the flush (ceil(512 MiB / 8 MiB) + 1 passes the 36 layers)
        assert_eq!((a.transient_bytes, b.transient_bytes), (0, 36 * (8 << 20)));
        assert_eq!(b.peak_bytes, b.bytes + b.growth_bytes + b.transient_bytes + b.attention_scratch_bytes);
        // window mode: + the gathered range (S + W + chunk - 1 keys) in the store dtype before
        // its widening, beside the f32 terms (the dense gather, two score blocks)
        let w = KvCacheConfig { window: Some(4096), sinks: 4, ..f32_cfg };
        let wa = estimate(&m, 32_768, 33_000, &w, KvUse::PromptThenDecode);
        let wb = estimate(&m, 32_768, 33_000, &KvCacheConfig { store_dtype: Some(st), ..w }, KvUse::PromptThenDecode);
        let keys = 4 + 4096 + 2048 - 1;
        let kv_rows = |n: usize, es: usize| 2 * 8 * n * 128 * es;
        let row = 32 * keys * 4; // one query row's f32 scores
        let f32_layer = kv_rows(keys, 4) + 2 * ((128 << 20) / row) * row;
        let alive = |per: usize| ((512usize << 20).div_ceil(per) + 1).min(36);
        assert_eq!(wa.transient_bytes, f32_layer * alive(f32_layer));
        let b_layer = f32_layer + kv_rows(2048, 2) + kv_rows(keys, 2);
        assert_eq!(wb.transient_bytes, b_layer * alive(b_layer), "{st:?} window");
        // S + W + chunk = 6148 rows per store, each store page-rounded
        let page = |b: usize| b.div_ceil(16 << 10) * (16 << 10);
        assert_eq!((wa.bytes, wb.bytes), (72 * page(6148 * 8 * 128 * 4), 72 * page(6148 * 8 * 128 * 2)));
        assert_eq!(wb.bytes_per_token, wa.bytes_per_token / 2);
        // flash over the window reads the stores in place (no gather): only the conversion
        // buffers, and the same f32 decode partials as the f32 cache
        let mf = KvDims { attn: AttnImpl::Flash, ..m };
        let (fa, fb) = (estimate(&mf, 32_768, 33_000, &w, KvUse::PromptThenDecode), estimate(&mf, 32_768, 33_000, &KvCacheConfig { store_dtype: Some(st), ..w }, KvUse::PromptThenDecode));
        assert_eq!((fa.transient_bytes, fb.transient_bytes), (0, kv_rows(2048, 2) * alive(kv_rows(2048, 2))));
        assert_eq!(fb.attention_scratch_bytes, fa.attention_scratch_bytes);
    }
}

/// Measured: a 16-bit cache holds half the f32 cache's bytes, exactly what the estimate counts.
#[test]
fn measured_store_bytes_equal_the_estimate() {
    let _g = serial();
    let m = model(Dtype::F32, 2, Device::Gpu);
    let toks = tokens(300, 5);
    let mut bytes = vec![];
    for store_dtype in [Some(Dtype::F32), Some(Dtype::BF16), Some(Dtype::F16), None] {
        let cfg = KvCacheConfig { store_dtype, ..Default::default() };
        let mut cache = m.new_cache_with(cfg).unwrap();
        m.forward(&toks, &mut cache, true).unwrap().eval().unwrap();
        let est = m.kv_estimate(toks.len(), toks.len(), &cfg, KvUse::PromptThenDecode);
        assert_eq!(cache.bytes(), est.bytes, "{store_dtype:?}");
        bytes.push(cache.bytes());
    }
    assert_eq!((bytes[1] * 2, bytes[2] * 2, bytes[3]), (bytes[0], bytes[0], bytes[1]), "f32, bf16, f16, the default (bf16)");
}
