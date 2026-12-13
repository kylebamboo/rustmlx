#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! KV cache modes (docs/FP_CONTRACT.md "KV cache modes"): sliding window with sinks, the
//! quantised cache, chunked prefill.
//! - ops: KV quantise / dequantise GPU == CPU == `reference::kvcache` (== `quant::quantize`);
//!   KV attention GPU == CPU == an independent oracle over the visible set (the full masked
//!   softmax over positions 0..=p), every layout, dtype and storage, at the window/sink/ring
//!   boundaries and with the ring wrapped many times;
//! - equivalences: window cache == full cache + window mask (decode, no sinks); quantised
//!   attention == attention over the dequantised copy;
//! - models: window >= length == full cache; every mode GPU == CPU; chunked prefill == one-shot
//!   == token-by-token decode; live memory bounded over 10k+ window-mode decode steps.
//!
//! Tests here touch process-wide knobs (query chunk rows) and counters, so they run one at a time.

#[path = "support/moe_synth.rs"]
mod moe_synth;

use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::kvcache::{KvCacheConfig, KvDims, KvLayout, KvQuant, KvUse, set_query_chunk_rows};
use rustmlx::nn::LlamaModel;
use rustmlx::{Array, AttnMask, Device, safetensors};
use std::path::PathBuf;
use std::sync::Mutex;

static SERIAL: Mutex<()> = Mutex::new(());
fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

const DTS: [Dtype; 3] = [Dtype::BF16, Dtype::F16, Dtype::F32];

fn arr(vals: &[f32], shape: &[usize], dt: Dtype, dev: Device) -> Array {
    Array::from_slice(vals, shape, dev).unwrap().astype(dt)
}

fn r_(dt: Dtype, x: f32) -> f32 {
    dt.load(dt.store(x))
}

// ---- quantise / dequantise ----------------------------------------------------------------

fn tricky_rows(r: &mut Rng, rows: usize, d: usize, dt: Dtype) -> Vec<f32> {
    let mut x: Vec<f32> = (0..rows * d).map(|_| r_(dt, r.uniform(-4.0, 4.0))).collect();
    x[..32].fill(0.75); // constant group
    for (i, v) in x[d..d + 32].iter_mut().enumerate() {
        *v = if i % 2 == 0 { 0.0 } else { -0.0 };
    }
    x[2 * d] = f32::from_bits(3); // subnormals (flushed)
    x[2 * d + 1] = -f32::from_bits(0x7fff);
    // rounding ties: lo 0, hi 255 (scale 1 at 8 bits, 17 at 4 bits), quotients k + 0.5
    for (i, v) in x[5 * d..5 * d + 32].iter_mut().enumerate() {
        *v = [0.0, 255.0, 2.5, 3.5, 25.5, 42.5, 8.5, 59.5][i % 8];
    }
    x[3 * d + 5] = f32::INFINITY; // poisoned group
    x[4 * d + 40] = f32::NAN;
    x
}

#[test]
fn kv_quantize_and_dequantize_match_the_reference() {
    let _g = serial();
    let mut r = Rng::new(1);
    for dt in DTS {
        for q in [KvQuant { bits: 8, group: 64 }, KvQuant { bits: 8, group: 32 }, KvQuant { bits: 4, group: 64 }, KvQuant { bits: 4, group: 32 }] {
            let (rows, d) = (12, 128);
            let x = tricky_rows(&mut r, rows, d, dt);
            let want: Vec<u32> = (0..rows).flat_map(|i| reference::kvcache::quantize_row(&x[i * d..(i + 1) * d], q, dt)).collect();
            let rw = q.row_words(d, dt);
            for dev in [Device::Gpu, Device::Cpu] {
                // a transposed view: the op makes it contiguous first
                let a = arr(&x, &[rows / 3, 3, d], dt, dev).transpose(&[1, 0, 2]);
                let got = a.try_kv_quantize(q).unwrap();
                assert_eq!(got.shape(), &[3, rows / 3, rw]);
                let gb = got.to_bits().unwrap();
                for i in 0..rows {
                    let (a_, b_) = (i % 3, i / 3); // row (b_, a_) of the original is at (a_, b_)
                    assert_eq!(&gb[(a_ * (rows / 3) + b_) * rw..][..rw], &want[i * rw..(i + 1) * rw], "{dt:?} {q:?} {dev:?} row {i}");
                }
                // dequantise a slice view [1, 2, 3 of 5, rw] of a store
                let store = Array::from_indices(&[want.clone(), want[..rw * 8].to_vec()].concat(), &[1, 2, 10, rw], dev).unwrap();
                let view = store.slice(2, 1, 4);
                let dq = Array::try_kv_dequantize(&view, d, q, dt).unwrap().to_bits().unwrap();
                for (hh, j) in [(0, 0), (0, 2), (1, 1)] {
                    let src = hh * 10 + 1 + j;
                    let row = &[want.clone(), want[..rw * 8].to_vec()].concat()[src * rw..(src + 1) * rw];
                    let w: Vec<u32> = reference::kvcache::dequantize_row(row, q, d, dt).into_iter().map(|v| dt.store(v)).collect();
                    assert_eq!(&dq[(hh * 3 + j) * d..][..d], &w[..], "{dt:?} {q:?} {dev:?} dequantize");
                }
            }
        }
    }
}

// ---- attention ----------------------------------------------------------------------------

/// Independent oracle of one query row over its visible set: scores with the masked-mode
/// roundings, the full masked softmax over positions 0..=p (-inf for invisible keys), each p
/// rounded, then the FMA chain over the visible keys in ascending position.
#[allow(clippy::too_many_arguments)]
fn oracle_row(q: &[f32], keys: &[Vec<f32>], vals: &[Vec<f32>], p: usize, s: usize, w: usize, scale: f32, dt: Dtype) -> Vec<f32> {
    use reference::ops::{add, fma, mul};
    let vis: Vec<usize> = (0..=p).filter(|&j| j < s || w == 0 || p - j < w).collect();
    let st = r_(dt, scale);
    let mut full = vec![f32::NEG_INFINITY; p + 1];
    for &j in &vis {
        let dot = reference::linalg::dot_chain(q.len(), |i| q[i], |i| keys[j][i]);
        full[j] = r_(dt, add(r_(dt, mul(r_(dt, dot), st)), 0.0));
    }
    let pr: Vec<f32> = reference::norm::softmax_row(&full).into_iter().map(|x| r_(dt, x)).collect();
    (0..q.len())
        .map(|dd| {
            let mut acc = 0.0f32;
            for &j in &vis {
                acc = fma(pr[j], vals[j][dd], acc);
            }
            acc
        })
        .collect()
}

struct Case {
    h: usize,
    hkv: usize,
    d: usize,
    s: usize,
    w: usize,
    /// ring (0: identity map)
    ring: usize,
    quant: Option<KvQuant>,
    dt: Dtype,
}

/// Keys/values of positions 0..=last (random), the store after writing all of them through the
/// layout's map, and the (dequantised) values the oracle must see.
struct Filled {
    k_store: Vec<u32>,
    v_store: Vec<u32>,
    rows: usize,
    e: usize,
    keys: Vec<Vec<Vec<f32>>>, // [hkv][pos][d]
    vals: Vec<Vec<Vec<f32>>>,
}

fn fill(c: &Case, last: usize, r: &mut Rng) -> Filled {
    let lay = KvLayout { sinks: c.s as u32, window: c.w as u32, ring: c.ring as u32 };
    let rows = if c.ring == 0 { last + 1 } else { (last + 1).min(c.s + c.ring) };
    let e = c.quant.map_or(c.d, |q| q.row_words(c.d, c.dt));
    let mut k_store = vec![0u32; c.hkv * rows * e];
    let mut v_store = vec![0u32; c.hkv * rows * e];
    let (mut keys, mut vals) = (vec![vec![]; c.hkv], vec![vec![]; c.hkv]);
    for hk in 0..c.hkv {
        for j in 0..=last {
            for (store, seen) in [(&mut k_store, &mut keys[hk]), (&mut v_store, &mut vals[hk])] {
                let x: Vec<f32> = (0..c.d).map(|_| r_(c.dt, r.uniform(-1.5, 1.5))).collect();
                let (row_bits, back) = match c.quant {
                    Some(q) => {
                        let packed = reference::kvcache::quantize_row(&x, q, c.dt);
                        let back = reference::kvcache::dequantize_row(&packed, q, c.d, c.dt);
                        (packed, back)
                    }
                    None => (x.iter().map(|&v| c.dt.store(v)).collect(), x),
                };
                let at = (hk * rows + lay.row(j)) * e;
                store[at..at + e].copy_from_slice(&row_bits);
                seen.push(back);
            }
        }
    }
    Filled { k_store, v_store, rows, e, keys, vals }
}

fn store_array(bits: &[u32], c: &Case, f: &Filled, dev: Device) -> Array {
    let shape = [1, c.hkv, f.rows, f.e];
    match (c.quant, c.dt) {
        (Some(_), _) => Array::from_indices(bits, &shape, dev).unwrap(),
        (None, Dtype::F32) => Array::from_slice(&bits.iter().map(|&b| f32::from_bits(b)).collect::<Vec<_>>(), &shape, dev).unwrap(),
        (None, dt) => Array::from_bits16(&bits.iter().map(|&b| b as u16).collect::<Vec<_>>(), &shape, dt, dev).unwrap(),
    }
}

/// Run query rows p0 .. p0 + tq (all heads) on both streams; check both against the oracle.
fn check_case(c: &Case, p0: usize, tq: usize, r: &mut Rng, what: &str) {
    let last = p0 + tq - 1;
    let f = fill(c, last, r);
    let qv: Vec<f32> = (0..c.h * tq * c.d).map(|_| r_(c.dt, r.uniform(-1.5, 1.5))).collect();
    let scale = 1.0 / (c.d as f32).sqrt();
    let lay = KvLayout { sinks: c.s as u32, window: c.w as u32, ring: c.ring as u32 };
    let mut want = vec![];
    for hh in 0..c.h {
        let hk = hh / (c.h / c.hkv);
        for i in 0..tq {
            let o = oracle_row(&qv[(hh * tq + i) * c.d..][..c.d], &f.keys[hk], &f.vals[hk], p0 + i, c.s, c.w, scale, c.dt);
            want.extend(o.into_iter().map(|x| c.dt.store(x)));
        }
    }
    for dev in [Device::Gpu, Device::Cpu] {
        let q = arr(&qv, &[1, c.h, tq, c.d], c.dt, dev);
        let (k, v) = (store_array(&f.k_store, c, &f, dev), store_array(&f.v_store, c, &f, dev));
        let got = Array::try_kv_attention(&q, &k, &v, scale, p0 as u32, lay, c.quant).unwrap().to_bits().unwrap();
        assert!(got == want, "{what}: {dev:?} != oracle (S {} W {} R {} {:?} {:?}, p0 {p0}, tq {tq})", c.s, c.w, c.ring, c.quant, c.dt);
    }
}

#[test]
fn kv_attention_equals_the_visible_set_oracle_at_every_boundary() {
    let _g = serial();
    let mut r = Rng::new(2);
    let base = Case { h: 4, hkv: 2, d: 64, s: 0, w: 0, ring: 0, quant: None, dt: Dtype::BF16 };
    // (S, W, chunk): ring R = W + chunk
    for (s, w, ch) in [(0usize, 0usize, 0usize), (0, 5, 1), (3, 5, 2), (4, 7, 3), (2, 300, 4), (300, 20, 1)] {
        let ring = if w == 0 { 0 } else { w + ch };
        for dt in DTS {
            for quant in [None, Some(KvQuant { bits: 8, group: 32 }), Some(KvQuant::Q8), Some(KvQuant::Q4)] {
                let c = Case { s, w, ring, quant, dt, ..base };
                // decode rows at every boundary: S, W, S + W, the ring's end, many wraps
                let mut ps: Vec<usize> = vec![0, 1, 2];
                for b in [s, w, s + w, s + ring, 2 * (s + ring), 7 * (s + ring) + 3] {
                    ps.extend([b.saturating_sub(1), b, b + 1]);
                }
                ps.sort_unstable();
                ps.dedup();
                if dt != Dtype::BF16 || quant == Some(KvQuant::Q4) {
                    ps.retain(|&p| p % 3 == 0 || p == s + w);
                }
                for p in ps {
                    check_case(&c, p, 1, &mut r, "decode");
                }
                // several query rows (at most the chunk), across the boundaries
                if ch > 1 || w == 0 {
                    let tq = if w == 0 { 6 } else { ch };
                    for p0 in [0, (s + w).saturating_sub(1), s + ring + 1, 3 * (s + ring)] {
                        check_case(&c, p0, tq, &mut r, "multi-row");
                    }
                }
            }
        }
    }
    // a 128-wide head (group 64 spans two groups per row) and 8 query heads per KV head
    for quant in [None, Some(KvQuant::Q8)] {
        let c = Case { h: 8, hkv: 1, d: 128, s: 4, w: 33, ring: 40, quant, dt: Dtype::BF16 };
        for p in [36, 37, 38, 300] {
            check_case(&c, p, 1, &mut r, "d128");
        }
    }
}

#[test]
fn kv_attention_split_dispatches_are_bit_identical() {
    let _g = serial();
    let mut r = Rng::new(3);
    let c = Case { h: 4, hkv: 2, d: 64, s: 2, w: 9, ring: 17, quant: Some(KvQuant::Q8), dt: Dtype::BF16 };
    for rows in [1, 3, 5] {
        set_query_chunk_rows(rows);
        check_case(&c, 30, 8, &mut r, "split");
        check_case(&Case { quant: None, ring: 0, w: 0, s: 0, ..c }, 10, 7, &mut r, "split full");
    }
    set_query_chunk_rows(0);
}

/// The multi-row schedule (gathered key range, dot products by matmul, P x V by matmul plus the
/// zero/NaN fix) == the per-row KV attention, including the cases the fix exists for: an output
/// chain that underflows to -0 while a later invisible key has a positive value (the matmul's
/// extra +0 step would make it +0), and an inf value at a key some rows do not see (0 x inf).
#[test]
fn multi_row_schedule_equals_per_row_attention_including_zero_and_nan_fixes() {
    let _g = serial();
    let mut r = Rng::new(6);
    for dt in [Dtype::BF16, Dtype::F32] {
        for (s, w, p0, tq) in [(0usize, 7usize, 20usize, 9usize), (3, 5, 40, 6), (4, 300, 2, 30), (2, 9, 0, 5)] {
            let (h, hkv, d) = (4, 2, 64);
            let last = p0 + tq - 1;
            let n = last + 1;
            let mut kv: Vec<f32> = (0..2 * hkv * n * d).map(|_| r_(dt, r.uniform(-1.5, 1.5))).collect();
            let vbase = hkv * n * d;
            for hk in 0..hkv {
                for j in 0..n {
                    let at = vbase + (hk * n + j) * d;
                    kv[at] = -2e-38; // every product underflows: the chain ends at -0
                    kv[at + 1] = 1.0;
                }
                // the newest key: positive in column 0, inf in column 1 (rows before it do not see it)
                kv[vbase + (hk * n + last) * d] = 2e-38;
                kv[vbase + (hk * n + last) * d + 1] = f32::INFINITY;
            }
            let qv: Vec<f32> = (0..h * tq * d).map(|_| r_(dt, r.uniform(-1.5, 1.5))).collect();
            let scale = 1.0 / (d as f32).sqrt();
            let lay = KvLayout { sinks: s as u32, window: w as u32, ring: 0 };
            let first = lay.visible(p0);
            let su = s.min(n);
            let wl = first.w0.max(s);
            let mut outs = vec![];
            for dev in [Device::Gpu, Device::Cpu] {
                let k = arr(&kv[..vbase], &[1, hkv, n, d], dt, dev);
                let v = arr(&kv[vbase..], &[1, hkv, n, d], dt, dev);
                let q = arr(&qv, &[1, h, tq, d], dt, dev);
                let per_row = Array::try_kv_attention(&q, &k, &v, scale, p0 as u32, lay, None).unwrap().to_bits().unwrap();
                let gather = |a: &Array| {
                    let mut parts = vec![];
                    if su > 0 {
                        parts.push(a.slice(2, 0, su));
                    }
                    if wl <= last {
                        parts.push(a.slice(2, wl, n));
                    }
                    let refs: Vec<&Array> = parts.iter().collect();
                    Array::concatenate(&refs, 2)
                };
                let (ku, vu) = (gather(&k), gather(&v));
                let dots = q.reshape(&[1, hkv, (h / hkv) * tq, d]).matmul(&ku.transpose(&[0, 1, 3, 2]));
                let multi = Array::try_kv_attention_dots(&dots, &vu, scale, p0 as u32, tq, lay, (wl - su) as u32).unwrap().to_bits().unwrap();
                assert_eq!(multi, per_row, "{dt:?} S {s} W {w} p0 {p0} {dev:?}");
                let zeros = per_row.iter().filter(|&&b| dt.load(b) == 0.0).count();
                assert!(zeros > 0, "the -0 case is exercised");
                outs.push(multi);
            }
            assert_eq!(outs[0], outs[1], "GPU != CPU");
        }
    }
}

/// (b): with no sinks, the window cache (ring storage, evicted rows overwritten) equals the
/// full cache with the `AttnMask` window mask, bit for bit, at every decode position. The
/// window ring is filled by the KV-quantise-free dense path, so keys are identical.
#[test]
fn window_cache_equals_full_cache_with_window_mask() {
    let _g = serial();
    let mut r = Rng::new(4);
    for dt in DTS {
        for (w, ch) in [(1usize, 1usize), (5, 3), (64, 16), (300, 1)] {
            let (h, hkv, d) = (4, 2, 64);
            let last = 3 * (w + ch) + 270;
            let c = Case { h, hkv, d, s: 0, w, ring: w + ch, quant: None, dt };
            let f = fill(&c, last, &mut r);
            let full = Case { ring: 0, ..c };
            let ff = Filled { k_store: vec![], v_store: vec![], rows: last + 1, e: d, keys: vec![], vals: vec![] };
            let scale = 1.0 / (d as f32).sqrt();
            let lay = KvLayout { sinks: 0, window: w as u32, ring: (w + ch) as u32 };
            for dev in [Device::Gpu, Device::Cpu] {
                // the full cache holds every position, in order
                let flat = |seen: &Vec<Vec<Vec<f32>>>| -> Vec<u32> { seen.iter().flat_map(|hk| hk.iter().flat_map(|row| row.iter().map(|&x| dt.store(x)))).collect() };
                let (kf, vf) = (store_array(&flat(&f.keys), &full, &ff, dev), store_array(&flat(&f.vals), &full, &ff, dev));
                let (kr, vr) = (store_array(&f.k_store, &c, &f, dev), store_array(&f.v_store, &c, &f, dev));
                // the ring only holds the last R positions: query the last one, and earlier ones
                // whose window is still stored
                for p in [last, last - 1, last - ch.saturating_sub(1)] {
                    let qv: Vec<f32> = (0..h * d).map(|_| r_(dt, r.uniform(-2.0, 2.0))).collect();
                    let q = arr(&qv, &[1, h, 1, d], dt, dev);
                    let masked = Array::attention(&q, &kf.slice(2, 0, p + 1), &vf.slice(2, 0, p + 1), scale, AttnMask::Causal { offset: p as u32, window: w as u32 });
                    let ring = Array::try_kv_attention(&q, &kr, &vr, scale, p as u32, lay, None).unwrap();
                    assert_eq!(ring.to_bits().unwrap(), masked.to_bits().unwrap(), "{dt:?} W {w} p {p} {dev:?}");
                }
            }
        }
    }
}

/// The quantised cache's attention is attention over its dequantised copy: KV attention over
/// the packed store == KV attention over the dense dequantised store == `attention` (decode row).
#[test]
fn quantised_attention_is_attention_over_the_dequantised_copy() {
    let _g = serial();
    let mut r = Rng::new(5);
    for dt in DTS {
        for q8 in [KvQuant::Q8, KvQuant { bits: 8, group: 32 }, KvQuant::Q4] {
            let (h, hkv, d, n) = (4, 2, 128, 777);
            let x: Vec<f32> = (0..2 * hkv * n * d).map(|_| r.uniform(-2.0, 2.0)).collect();
            let qv: Vec<f32> = (0..h * d).map(|_| r.uniform(-2.0, 2.0)).collect();
            let scale = 1.0 / (d as f32).sqrt();
            for dev in [Device::Gpu, Device::Cpu] {
                let k = arr(&x[..hkv * n * d], &[1, hkv, n, d], dt, dev);
                let v = arr(&x[hkv * n * d..], &[1, hkv, n, d], dt, dev);
                let (kq, vq) = (k.try_kv_quantize(q8).unwrap(), v.try_kv_quantize(q8).unwrap());
                let (kd, vd) = (Array::try_kv_dequantize(&kq, d, q8, dt).unwrap(), Array::try_kv_dequantize(&vq, d, q8, dt).unwrap());
                let q = arr(&qv, &[1, h, 1, d], dt, dev);
                let p = (n - 1) as u32;
                let packed = Array::try_kv_attention(&q, &kq, &vq, scale, p, KvLayout::FULL, Some(q8)).unwrap().to_bits().unwrap();
                let dense = Array::try_kv_attention(&q, &kd, &vd, scale, p, KvLayout::FULL, None).unwrap().to_bits().unwrap();
                let plain = Array::attention(&q, &kd, &vd, scale, AttnMask::Causal { offset: p, window: 0 }).to_bits().unwrap();
                assert_eq!(packed, dense, "{dt:?} {q8:?} {dev:?}");
                assert_eq!(packed, plain, "{dt:?} {q8:?} {dev:?}: decode row != attention");
                // and in window mode with sinks
                let lay = KvLayout { sinks: 4, window: 100, ring: 0 };
                let lay_ring = KvLayout { ring: (n - 4) as u32, ..lay };
                let a = Array::try_kv_attention(&q, &kq, &vq, scale, p, lay_ring, Some(q8)).unwrap().to_bits().unwrap();
                let b = Array::try_kv_attention(&q, &kd, &vd, scale, p, KvLayout { ring: 0, ..lay }, None).unwrap().to_bits().unwrap();
                assert_eq!(a, b, "{dt:?} {q8:?} {dev:?} window");
            }
        }
    }
}

// ---- models -------------------------------------------------------------------------------

const D: usize = 64;
const H: usize = 4;
const HKV: usize = 2;
const HD: usize = 64;
const F: usize = 128;
const V: usize = 96;
const L: usize = 2;

/// A Qwen3-style dense checkpoint (q/k norms, tied embeddings), bf16, `quant`: 4-bit matrices.
fn dense_model(seed: u64, quant: bool, name: &str) -> PathBuf {
    let mut r = Rng::new(seed);
    let d = std::env::temp_dir().join(format!("rustmlx-kv-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let q = if quant { r#","quantization":{"group_size":32,"bits":4}"# } else { "" };
    std::fs::write(
        d.join("config.json"),
        format!(
            r#"{{"model_type":"qwen3","hidden_size":{D},"num_hidden_layers":{L},"num_attention_heads":{H},"num_key_value_heads":{HKV},"head_dim":{HD},
            "intermediate_size":{F},"vocab_size":{V},"rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":true{q}}}"#
        ),
    )
    .unwrap();
    let mut t: Vec<(String, Array)> = vec![];
    let mut add = |name: String, shape: Vec<usize>, scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        let a = Array::from_slice(&v, &shape, Device::Gpu).unwrap().astype(Dtype::BF16);
        if quant && shape.len() == 2 && !name.contains("embed") {
            let (wq, sc, bi) = rustmlx::quantize(&a, 32, 4).unwrap();
            let base = name.trim_end_matches(".weight").to_string();
            t.push((name, wq));
            t.push((format!("{base}.scales"), sc));
            t.push((format!("{base}.biases"), bi));
        } else {
            t.push((name, a));
        }
    };
    add("model.embed_tokens.weight".into(), vec![V, D], 1.0, 0.0);
    for i in 0..L {
        let p = format!("model.layers.{i}");
        for (n, o, k) in [("q_proj", H * HD, D), ("k_proj", HKV * HD, D), ("v_proj", HKV * HD, D), ("o_proj", D, H * HD)] {
            add(format!("{p}.self_attn.{n}.weight"), vec![o, k], 1.0 / (k as f32).sqrt(), 0.0);
        }
        add(format!("{p}.self_attn.q_norm.weight"), vec![HD], 0.3, 1.0);
        add(format!("{p}.self_attn.k_norm.weight"), vec![HD], 0.3, 1.0);
        add(format!("{p}.mlp.gate_proj.weight"), vec![F, D], 1.0 / (D as f32).sqrt(), 0.0);
        add(format!("{p}.mlp.up_proj.weight"), vec![F, D], 1.0 / (D as f32).sqrt(), 0.0);
        add(format!("{p}.mlp.down_proj.weight"), vec![D, F], 1.0 / (F as f32).sqrt(), 0.0);
        add(format!("{p}.input_layernorm.weight"), vec![D], 0.3, 1.0);
        add(format!("{p}.post_attention_layernorm.weight"), vec![D], 0.3, 1.0);
    }
    add("model.norm.weight".into(), vec![D], 0.3, 1.0);
    let refs: Vec<(&str, &Array)> = t.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(d.join("model.safetensors"), &refs, &[("format", "mlx")]).unwrap();
    d
}

fn tokens(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i.wrapping_mul(2654435761).wrapping_add(seed) >> 7) % V as u32).collect()
}

/// Logits of every position: the prompt as one call (`chunk` None) or in calls of `chunk`
/// tokens, then `decode` single-token calls.
fn run(m: &LlamaModel, cfg: KvCacheConfig, toks: &[u32], split: Option<usize>) -> Vec<u32> {
    let mut cache = m.new_cache_with(cfg).unwrap();
    let mut out = vec![];
    match split {
        None => out.extend(m.forward(toks, &mut cache, false).unwrap().to_bits().unwrap()),
        Some(n) => {
            for part in toks.chunks(n) {
                out.extend(m.forward(part, &mut cache, false).unwrap().to_bits().unwrap());
            }
        }
    }
    assert_eq!(cache.len(), toks.len());
    out
}

fn modes() -> Vec<(&'static str, KvCacheConfig)> {
    let w = |window, sinks, chunk| KvCacheConfig { window: Some(window), sinks, prefill_chunk: Some(chunk), ..Default::default() };
    vec![
        ("full", KvCacheConfig::default()),
        ("full chunked", KvCacheConfig { prefill_chunk: Some(5), ..Default::default() }),
        ("q8 full", KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() }),
        ("window 8", w(8, 0, 4)),
        ("window 8 + 2 sinks", w(8, 2, 4)),
        ("window 1 + 1 sink", w(1, 1, 3)),
        ("q8 window 6 + 3 sinks", KvCacheConfig { quant: Some(KvQuant::Q8), ..w(6, 3, 2) }),
        ("q4 window 6 + 3 sinks", KvCacheConfig { quant: Some(KvQuant::Q4), ..w(6, 3, 2) }),
    ]
}

/// Every mode: GPU == CPU; the prompt in one call == in chunks of every size == token by token.
#[test]
fn every_mode_agrees_across_streams_and_chunkings() {
    let _g = serial();
    for quant_w in [false, true] {
        let dir = dense_model(10 + quant_w as u64, quant_w, &format!("modes{quant_w}"));
        let (g, c) = (LlamaModel::load(&dir, Device::Gpu).unwrap(), LlamaModel::load(&dir, Device::Cpu).unwrap());
        let toks = tokens(37, 1);
        for (name, cfg) in modes() {
            let one = run(&g, cfg, &toks, None);
            assert!(one.iter().all(|&b| Dtype::BF16.load(b).is_finite()), "{name}");
            assert_eq!(one, run(&c, cfg, &toks, None), "{name}: GPU != CPU");
            for split in [1, 2, 3, 7, 16] {
                assert_eq!(run(&g, cfg, &toks, Some(split)), one, "{name}: chunks of {split} != one call");
            }
            assert_eq!(run(&c, cfg, &toks, Some(3)), one, "{name}: CPU chunks");
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// (a): a window covering the whole sequence (no sinks) is the full cache, decode rows and
/// prefill rows alike; the quantised window likewise equals the quantised full cache.
#[test]
fn window_covering_the_sequence_equals_the_full_cache() {
    let _g = serial();
    let dir = dense_model(12, false, "cover");
    let toks = tokens(300, 2);
    for dev in [Device::Gpu, Device::Cpu] {
        let m = LlamaModel::load(&dir, dev).unwrap();
        for quant in [None, Some(KvQuant::Q8)] {
            let full = KvCacheConfig { quant, ..Default::default() };
            let win = KvCacheConfig { window: Some(300), quant, prefill_chunk: Some(64), ..Default::default() };
            for split in [None, Some(1), Some(41)] {
                if dev == Device::Cpu && split == Some(1) {
                    continue; // (covered on the GPU; slow on the reference stream)
                }
                assert_eq!(run(&m, win, &toks, split), run(&m, full, &toks, split), "{dev:?} {quant:?} split {split:?}");
            }
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// The ring wraps many times: decode far beyond the cache's rows, GPU == CPU at every step,
/// and both == a cache whose window covers everything but masks the same keys (the
/// hand-checked visible-set semantics at model level through the KV attention oracle tests).
#[test]
fn ring_wraps_many_times_with_identical_streams() {
    let _g = serial();
    let dir = dense_model(13, true, "wrap");
    let (g, c) = (LlamaModel::load(&dir, Device::Gpu).unwrap(), LlamaModel::load(&dir, Device::Cpu).unwrap());
    let toks = tokens(700, 3);
    for cfg in [
        KvCacheConfig { window: Some(6), sinks: 3, prefill_chunk: Some(2), ..Default::default() },
        KvCacheConfig { window: Some(5), sinks: 0, prefill_chunk: Some(1), quant: Some(KvQuant::Q8), ..Default::default() },
    ] {
        let rows = cfg.max_rows().unwrap();
        let a = run(&g, cfg, &toks, Some(1));
        assert_eq!(a, run(&c, cfg, &toks, Some(1)), "{cfg:?}");
        assert!(toks.len() > 50 * rows, "wraps {} times", toks.len() / rows);
        let mut cache = g.new_cache_with(cfg).unwrap();
        for &t in &toks[..100] {
            g.forward(&[t], &mut cache, true).unwrap().eval().unwrap();
        }
        assert_eq!(cache.capacity(), rows, "the ring never grows");
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// MoE layers are unaffected by the cache mode: window and quantised modes on a synthetic
/// Qwen3-MoE agree on both streams and across chunkings.
#[test]
fn moe_models_run_in_every_mode() {
    let _g = serial();
    let s = moe_synth::synth(moe_synth::Spec::qwen3(true), 14);
    let dir = moe_synth::write(&s, "kvmodes");
    let (g, c) = (LlamaModel::load(&dir, Device::Gpu).unwrap(), LlamaModel::load(&dir, Device::Cpu).unwrap());
    let toks = tokens(29, 4);
    let cfg = KvCacheConfig { window: Some(7), sinks: 2, prefill_chunk: Some(3), ..Default::default() };
    let one = run(&g, cfg, &toks, None);
    assert_eq!(one, run(&c, cfg, &toks, None));
    assert_eq!(one, run(&g, cfg, &toks, Some(1)));
    // head_dim 16: no group divides it, so the quantised modes are refused
    assert!(g.new_cache_with(KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() }).is_err());
    std::fs::remove_dir_all(&dir).ok();
}

/// Window mode keeps live memory bounded: after the ring fills, 10k more decode steps allocate
/// nothing that stays alive (live buffers and bytes return to the same values every step).
#[test]
fn window_mode_memory_stays_bounded_over_10k_decode_steps() {
    let _g = serial();
    let dir = dense_model(15, true, "bounded");
    let m = LlamaModel::load(&dir, Device::Gpu).unwrap();
    for cfg in [
        KvCacheConfig { window: Some(64), sinks: 4, prefill_chunk: Some(16), ..Default::default() },
        KvCacheConfig { window: Some(64), sinks: 4, prefill_chunk: Some(16), quant: Some(KvQuant::Q8), ..Default::default() },
    ] {
        let mut cache = m.new_cache_with(cfg).unwrap();
        let mut tok = 1u32;
        let mut step = |cache: &mut rustmlx::nn::KvCache| {
            let y = m.forward(&[tok], cache, true).unwrap();
            tok = y.try_argmax(-1).unwrap().to_bits().unwrap()[0];
        };
        for _ in 0..300 {
            step(&mut cache);
        }
        let (rows, bytes) = (cache.capacity(), cache.bytes());
        assert_eq!(rows, cfg.max_rows().unwrap());
        let (b0, n0) = (rustmlx::alloc::live_bytes(), rustmlx::alloc::live_buffers());
        for _ in 0..10_200 {
            step(&mut cache);
        }
        assert_eq!(cache.len(), 10_500);
        assert_eq!((cache.capacity(), cache.bytes()), (rows, bytes));
        assert_eq!((rustmlx::alloc::live_bytes(), rustmlx::alloc::live_buffers()), (b0, n0), "{cfg:?}: live memory grew");
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn configs_estimates_and_bad_inputs() {
    let _g = serial();
    let dir = dense_model(16, false, "cfg");
    let m = LlamaModel::load(&dir, Device::Gpu).unwrap();
    for bad in [
        KvCacheConfig { window: Some(0), ..Default::default() },
        KvCacheConfig { sinks: 2, ..Default::default() },
        KvCacheConfig { prefill_chunk: Some(0), ..Default::default() },
        KvCacheConfig { quant: Some(KvQuant { bits: 3, group: 64 }), ..Default::default() },
        KvCacheConfig { quant: Some(KvQuant { bits: 8, group: 128 }), ..Default::default() },
    ] {
        assert!(m.new_cache_with(bad).is_err(), "{bad:?}");
    }
    // Qwen3-VL-4B (36 layers, 8 KV heads, head_dim 128, bf16) and the 30B MoE (48, 4, 128)
    let e = |layers, kv_heads, cfg: &KvCacheConfig, n| rustmlx::kvcache::estimate(&KvDims { layers, heads: 32, kv_heads, head_dim: 128, dt: Dtype::BF16, device: Device::Gpu, attn: rustmlx::AttnImpl::Exact }, n, n, cfg, KvUse::PromptThenDecode);
    let full = KvCacheConfig::default();
    let q8 = KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() };
    assert_eq!(e(36, 8, &full, 1).bytes_per_token, 147_456);
    assert_eq!(e(36, 8, &q8, 1).bytes_per_token, 78_336);
    assert_eq!(e(48, 4, &full, 1).bytes_per_token, 98_304);
    assert_eq!(e(36, 8, &full, 32_768).bytes, 147_456 * 32_768);
    assert_eq!(e(36, 8, &full, 32_769).rows, 65_536, "doubling growth");
    let win = KvCacheConfig { window: Some(32_768), sinks: 4, ..Default::default() };
    assert_eq!(e(36, 8, &win, 1 << 20).rows, 32_768 + 4 + 512);
    // a context that cannot fit is refused
    assert!(rustmlx::kvcache::check_memory(1 << 30, &e(36, 8, &full, 1 << 30)).is_err());
    assert!(rustmlx::kvcache::check_memory(1 << 30, &e(36, 8, &win, 1 << 30)).is_ok());
    // flash attention (docs/FP_CONTRACT_FLASH_KV.md): refused with a 4-bit or a quantised window
    // cache, allowed (chunked) on the full, the window and the 8-bit full cache (tests/flash_kv.rs)
    let mut mf = LlamaModel::load(&dir, Device::Gpu).unwrap();
    mf.attn_impl = rustmlx::AttnImpl::Flash;
    for cfg in [KvCacheConfig { quant: Some(KvQuant::Q4), ..Default::default() }, KvCacheConfig { window: Some(8), quant: Some(KvQuant::Q8), ..Default::default() }] {
        let err = mf.forward(&tokens(4, 1), &mut mf.new_cache_with(cfg).unwrap(), true).unwrap_err();
        assert!(format!("{err}").contains("flash"), "{err}");
    }
    for cfg in [KvCacheConfig { window: Some(8), ..Default::default() }, KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() }] {
        assert_eq!(mf.forward(&tokens(10, 1), &mut mf.new_cache_with(cfg).unwrap(), true).unwrap().shape(), &[1, V]);
    }
    let chunked = KvCacheConfig { prefill_chunk: Some(3), ..Default::default() };
    assert_eq!(mf.forward(&tokens(10, 1), &mut mf.new_cache_with(chunked).unwrap(), true).unwrap().shape(), &[1, V]);
    // a window-mode call longer than the chunk is split, not refused; empty input is refused
    let mut cache = m.new_cache_with(KvCacheConfig { window: Some(4), prefill_chunk: Some(2), ..Default::default() }).unwrap();
    assert!(m.forward(&[], &mut cache, true).is_err());
    assert_eq!(m.forward(&tokens(9, 5), &mut cache, false).unwrap().shape(), &[9, V]);
    std::fs::remove_dir_all(&dir).ok();
}

/// RoPE tables at long positions (owned f64 code): within 1 ULP of f64 libm (rounded to f32) up
/// to position 1M, bit-identical however the positions are split into calls, and refused past
/// the reduction's range.
#[test]
fn rope_tables_are_accurate_and_split_invariant_at_long_positions() {
    let _g = serial();
    let (dims, base) = (128usize, 5_000_000.0f64);
    let mut worst = 0u32;
    let mut n = 0usize;
    for &p0 in &[0u32, 131_000, 262_143, 524_288, 999_000, 1_048_575] {
        let (c, s) = reference::rope::tables(p0, 64, dims, base, 1.0);
        for t in 0..64 {
            for i in 0..dims / 2 {
                let inv = (-(2.0 * i as f64 / dims as f64) * base.ln()).exp();
                let a = (p0 as f64 + t as f64) * inv;
                for (got, want) in [(c[t * dims / 2 + i], a.cos() as f32), (s[t * dims / 2 + i], a.sin() as f32)] {
                    let ulp = (got.to_bits() as i64 - want.to_bits() as i64).unsigned_abs() as u32;
                    // values near 0 have tiny ULPs: compare those absolutely
                    if want.abs() > 1e-3 {
                        worst = worst.max(ulp);
                    } else {
                        assert!((got - want).abs() < 1e-9, "p {} i {i}: {got} vs {want}", p0 as usize + t);
                    }
                    n += 1;
                }
            }
        }
        // one table of 64 positions == 64 tables of one position each
        for t in [0usize, 17, 63] {
            let (c1, s1) = reference::rope::tables(p0 + t as u32, 1, dims, base, 1.0);
            assert_eq!((&c[t * dims / 2..(t + 1) * dims / 2], &s[t * dims / 2..(t + 1) * dims / 2]), (&c1[..], &s1[..]));
        }
    }
    assert!(worst <= 1, "worst {worst} ULP over {n} entries");
    assert!(rustmlx::rope_tables(1_600_000, 1, dims, base, 1.0, Device::Cpu).is_ok());
    assert!(rustmlx::rope_tables(1_600_001, 1, dims, base, 1.0, Device::Cpu).is_err());
}

// ---- review fixes -------------------------------------------------------------------------

/// Bits of every row a query at position `cache.len()` (or later) can still read: per layer,
/// K and V of each KV head at the visible positions below `len`, in position order.
fn visible_rows(cache: &rustmlx::nn::KvCache) -> Vec<u32> {
    let lay = cache.config().layout();
    let vis = lay.visible(cache.len());
    let mut out = vec![];
    for layer in 0..L {
        let Some((k, v)) = cache.stores(layer) else { continue };
        for st in [k, v] {
            let (hkv, rows, e) = (st.shape()[1], st.shape()[2], st.shape()[3]);
            let bits = st.to_bits().unwrap();
            for h in 0..hkv {
                // the last visible position is `len` itself, not written yet
                for l in 0..vis.n.saturating_sub(1) {
                    let at = (h * rows + lay.row(vis.pos(l))) * e;
                    out.extend_from_slice(&bits[at..at + e]);
                }
            }
        }
    }
    out
}

/// Review finding: a chunked forward evaluates and commits each chunk in turn, so a failure in
/// a later chunk used to leave the cache advanced past the earlier chunks (a retry appended at
/// wrong positions). The call is atomic: after the failure the length and every row still
/// visible are unchanged (in window mode the later chunks overwrite visible ring rows, which the
/// rollback restores), and a retry gives the bits of a fresh run.
#[test]
fn failed_chunked_forward_leaves_the_cache_unchanged() {
    let _g = serial();
    let dir = dense_model(17, false, "atomic");
    let g = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let c = LlamaModel::load(&dir, Device::Cpu).unwrap();
    let w = |window, sinks, chunk| KvCacheConfig { window: Some(window), sinks, prefill_chunk: Some(chunk), ..Default::default() };
    let cfgs = [
        ("full chunked", KvCacheConfig { prefill_chunk: Some(4), ..Default::default() }),
        ("q8 full chunked", KvCacheConfig { prefill_chunk: Some(4), quant: Some(KvQuant::Q8), ..Default::default() }),
        ("window 8 + 2 sinks", w(8, 2, 4)),
        ("q8 window 6 + 3 sinks", KvCacheConfig { quant: Some(KvQuant::Q8), ..w(6, 3, 2) }),
    ];
    let (prefix, good) = (tokens(20, 7), tokens(15, 8));
    let mut bad = good.clone();
    bad[14] = V as u32; // out of range: refused while building the last chunk
    for (m, dev) in [(&g, Device::Gpu), (&c, Device::Cpu)] {
        for (name, cfg) in cfgs {
            if dev == Device::Cpu && cfg.quant.is_some() {
                continue; // (covered on the GPU; the streams agree in every_mode_agrees...)
            }
            for last_only in [false, true] {
                let mut fresh = m.new_cache_with(cfg).unwrap();
                m.forward(&prefix, &mut fresh, true).unwrap().eval().unwrap();
                let want = m.forward(&good, &mut fresh, last_only).unwrap().to_bits().unwrap();
                let want_next = m.forward(&[3], &mut fresh, true).unwrap().to_bits().unwrap();

                let mut cache = m.new_cache_with(cfg).unwrap();
                m.forward(&prefix, &mut cache, true).unwrap().eval().unwrap();
                let before = visible_rows(&cache);
                let err = m.forward(&bad, &mut cache, last_only).unwrap_err();
                assert!(format!("{err}").contains("token id"), "{err}");
                assert_eq!(cache.len(), prefix.len(), "{name} {dev:?}: length advanced by a failed call");
                assert!(before == visible_rows(&cache), "{name} {dev:?}: visible rows changed by a failed call");
                let got = m.forward(&good, &mut cache, last_only).unwrap().to_bits().unwrap();
                assert!(got == want, "{name} {dev:?} last_only {last_only}: retry != fresh run");
                assert!(m.forward(&[3], &mut cache, true).unwrap().to_bits().unwrap() == want_next, "{name} {dev:?}: next step");
                assert_eq!(cache.len(), prefix.len() + good.len() + 1);
            }
            // the checkpoint keeps the in-place updates: a chunked call reuses the cache's
            // buffers exactly as the same chunks fed as separate calls do (a checkpoint holding
            // views of the buffers instead of copies would force a copy of the cache)
            if dev == Device::Gpu {
                let writes = |split: bool| {
                    let mut cache = m.new_cache_with(cfg).unwrap();
                    m.forward(&prefix, &mut cache, true).unwrap().eval().unwrap();
                    let n0 = rustmlx::alloc::in_place_writes();
                    if split {
                        for part in good.chunks(cfg.chunk().unwrap()) {
                            m.forward(part, &mut cache, false).unwrap().eval().unwrap();
                        }
                    } else {
                        m.forward(&good, &mut cache, false).unwrap().eval().unwrap();
                    }
                    rustmlx::alloc::in_place_writes() - n0
                };
                let one = writes(false);
                assert!(one > 0 && one == writes(true), "{name}: {one} in-place writes in one chunked call");
            }
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// Review finding: a multi-row call through a ring needs `R >= W + Tq - 1` (every row reads the
/// store after all Tq writes); `try_kv_attention` used to check only `R >= W` and returned wrong
/// attention for smaller rings. Exactly sufficient is accepted (and matches the oracle), one
/// row short is refused.
#[test]
fn kv_attention_refuses_a_ring_too_small_for_the_query_rows() {
    let _g = serial();
    let mut r = Rng::new(9);
    for (s, w, ring) in [(0usize, 5usize, 8usize), (2, 5, 8), (3, 7, 7)] {
        for quant in [None, Some(KvQuant::Q8)] {
            let c = Case { h: 4, hkv: 2, d: 64, s, w, ring, quant, dt: Dtype::BF16 };
            let tq = ring + 1 - w; // R == W + Tq - 1
            for p0 in [0, s + ring + 3, 5 * (s + ring) + 1] {
                check_case(&c, p0, tq, &mut r, "exactly sufficient ring");
            }
            let p0 = s + ring + 3;
            let f = fill(&c, p0 + tq, &mut r);
            let q = arr(&vec![0.5; c.h * (tq + 1) * c.d], &[1, c.h, tq + 1, c.d], c.dt, Device::Gpu);
            let (k, v) = (store_array(&f.k_store, &c, &f, Device::Gpu), store_array(&f.v_store, &c, &f, Device::Gpu));
            let lay = KvLayout { sinks: s as u32, window: w as u32, ring: ring as u32 };
            let err = Array::try_kv_attention(&q, &k, &v, 0.125, p0 as u32, lay, quant).unwrap_err();
            assert!(format!("{err}").contains("window + Tq - 1"), "{err}");
        }
    }
}

/// Review finding: the window-mode multi-row schedule built its dense scores and probabilities
/// for all of a call's query rows at once (about 1.1 GB per layer per chunk at W = 32k on a 4B
/// model). The rows now run in blocks within a scratch budget; rows are independent, so any
/// blocking gives the same bits (forced here from 1 row per block up to unsplit), on both
/// streams, in every window mode.
#[test]
fn window_prefill_blocks_are_bit_identical_to_one_block() {
    let _g = serial();
    let dir = dense_model(18, false, "blocks");
    let (g, c) = (LlamaModel::load(&dir, Device::Gpu).unwrap(), LlamaModel::load(&dir, Device::Cpu).unwrap());
    let toks = tokens(41, 9);
    for (name, cfg) in modes() {
        if cfg.window.is_none() {
            continue;
        }
        let cfg = KvCacheConfig { prefill_chunk: Some(9), ..cfg };
        set_query_chunk_rows(0);
        let one = run(&g, cfg, &toks, None);
        for rows in [1, 2, 4, 8] {
            set_query_chunk_rows(rows);
            assert!(run(&g, cfg, &toks, None) == one, "{name}: blocks of {rows} rows != one block (GPU)");
            if rows == 2 {
                assert!(run(&c, cfg, &toks, None) == one, "{name}: blocks of {rows} rows != one block (CPU)");
            }
        }
        set_query_chunk_rows(0);
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// Review finding: the estimate ignored the growth overlap and the prefill temporaries.
/// Checked at the growth boundaries (small stores: every layer's old buffers are counted) and
/// against the live bytes measured across a real growth step (tests/kv_memory.rs has the
/// large-store case, where eval's batch flushes release old stores early).
#[test]
fn estimate_counts_the_growth_overlap_and_prefill_temporaries() {
    let _g = serial();
    let m4 = KvDims { layers: 36, heads: 32, kv_heads: 8, head_dim: 128, dt: Dtype::BF16, device: Device::Gpu, attn: rustmlx::AttnImpl::Exact };
    let e = |cfg: &KvCacheConfig, n| rustmlx::kvcache::estimate(&m4, 1, n, cfg, KvUse::PromptThenDecode);
    let (full, tok) = (KvCacheConfig::default(), 147_456usize);
    for (n, rows, from) in [(1, 256, 0), (256, 256, 0), (257, 512, 256), (513, 1024, 512)] {
        let est = e(&full, n);
        assert_eq!((est.rows, est.bytes, est.growth_bytes), (rows, tok * rows, tok * from), "context {n}");
        // decode steps' attention scratch: one [32 heads, n keys] bf16 row per layer (a 16 KiB
        // page), all alive
        let scratch = 36 * (32 * n * 2).div_ceil(16 << 10) * (16 << 10);
        assert_eq!((est.transient_bytes, est.attention_scratch_bytes), (0, scratch), "context {n}");
        assert_eq!(est.peak_bytes, tok * (rows + from) + scratch, "context {n}");
    }
    // window 32k + 4 sinks, chunk 512: capped at 33284 rows, grown from 32768 (new stores of
    // 65 MiB: four old stores of 64 MiB alive until a flush)
    let win = KvCacheConfig { window: Some(32_768), sinks: 4, ..Default::default() };
    let est = e(&win, 1 << 20);
    assert_eq!((est.rows, est.growth_bytes), (33_284, 4 * 8 * 32_768 * 256));
    // the gathered key range of a layer (dense K + V) plus a scores and a probabilities block,
    // 404 MB: two layers' overlap before eval's flush
    assert_eq!(est.transient_bytes, 2 * (2 * 8 * 33_283 * 128 * 2 + 2 * 63 * 32 * 33_283 * 2));
    assert_eq!(est.attention_scratch_bytes, 0, "window mode: its blocks are transient_bytes");
    assert_eq!(est.peak_bytes, est.bytes + est.growth_bytes + est.checkpoint_bytes + est.transient_bytes);
    // q8 full: one layer's rows dequantised for a multi-row call
    let q8 = KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() };
    assert_eq!(e(&q8, 100_000).transient_bytes, 2 * (2 * 8 * 100_000 * 128 * 2)); // 410 MB a layer: two alive

    // measured: the live KV bytes across a decode step that grows a full cache from 1024 to
    // 2048 rows are the estimate's peak (old + new buffers), not its stored bytes
    let dir = dense_model(19, false, "growth");
    let m = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let step_peak = |cache: &mut rustmlx::nn::KvCache| -> usize {
        let live = rustmlx::alloc::live_bytes();
        rustmlx::alloc::reset_peak();
        m.forward(&[5], cache, true).unwrap().eval().unwrap();
        (rustmlx::alloc::peak_bytes() - live) as usize
    };
    let mut cache = m.new_cache();
    m.forward(&tokens(1000, 1), &mut cache, true).unwrap().eval().unwrap();
    let activations = step_peak(&mut cache); // no growth: 1000 -> 1001 within 1024 rows
    m.forward(&tokens(23, 2), &mut cache, true).unwrap().eval().unwrap();
    let (old, est) = (cache.bytes(), m.kv_estimate(1000, 1025, &full, KvUse::PromptThenDecode));
    assert_eq!((cache.len(), cache.capacity(), old), (1024, 1024, est.growth_bytes));
    let kv_peak = step_peak(&mut cache) - activations + old;
    assert_eq!(cache.capacity(), 2048);
    // slack: the zero scalar and its cast that pad each grown store (page-rounded, 2 x 4 stores).
    // The attention scratch is in both steps' activations (subtracted), so not in kv_peak.
    let (page, kv_est) = (16 << 10, est.peak_bytes - est.attention_scratch_bytes);
    assert!(kv_peak >= kv_est && kv_peak <= kv_est + 8 * page, "measured KV peak {kv_peak}, estimated {} (stored {})", est.peak_bytes, est.bytes);
    std::fs::remove_dir_all(&dir).ok();
}

/// Review finding: `--kv-quant bf16` was accepted as "no quantisation" though it only ever
/// meant the activation dtype. Only `none`, `q8` and `q4` parse; dtype names get a clear error.
#[test]
fn kv_quant_names() {
    use rustmlx::kvcache::parse_kv_quant;
    assert_eq!(parse_kv_quant("none").unwrap(), None);
    assert_eq!(parse_kv_quant("q8").unwrap(), Some(KvQuant::Q8));
    assert_eq!(parse_kv_quant("q4").unwrap(), Some(KvQuant::Q4));
    for bad in ["bf16", "f16", "f32"] {
        let err = format!("{}", parse_kv_quant(bad).unwrap_err());
        assert!(err.contains("activation dtype") && err.contains("\"none\""), "{bad}: {err}");
    }
    assert!(parse_kv_quant("q6").is_err());
    assert!(parse_kv_quant("").is_err());
}
