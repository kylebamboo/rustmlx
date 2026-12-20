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

#[path = "../support/moe_synth.rs"]
pub(crate) mod moe_synth;

use moe_synth::TmpPath;
use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::kvcache::{KvLayout, KvQuant, set_query_chunk_rows};
use rustmlx::{Array, AttnMask, Device};
use std::sync::Mutex;

static SERIAL: Mutex<()> = Mutex::new(());
pub(crate) fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) const DTS: [Dtype; 3] = [Dtype::BF16, Dtype::F16, Dtype::F32];

pub(crate) fn arr(vals: &[f32], shape: &[usize], dt: Dtype, dev: Device) -> Array {
    Array::from_slice(vals, shape, dev).unwrap().astype(dt)
}

pub(crate) fn r_(dt: Dtype, x: f32) -> f32 {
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

pub(crate) struct Case {
    pub(crate) h: usize,
    pub(crate) hkv: usize,
    pub(crate) d: usize,
    pub(crate) s: usize,
    pub(crate) w: usize,
    /// ring (0: identity map)
    pub(crate) ring: usize,
    pub(crate) quant: Option<KvQuant>,
    pub(crate) dt: Dtype,
}

/// Keys/values of positions 0..=last (random), the store after writing all of them through the
/// layout's map, and the (dequantised) values the oracle must see.
pub(crate) struct Filled {
    pub(crate) k_store: Vec<u32>,
    pub(crate) v_store: Vec<u32>,
    pub(crate) rows: usize,
    pub(crate) e: usize,
    pub(crate) keys: Vec<Vec<Vec<f32>>>, // [hkv][pos][d]
    pub(crate) vals: Vec<Vec<Vec<f32>>>,
}

pub(crate) fn fill(c: &Case, last: usize, r: &mut Rng) -> Filled {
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

pub(crate) fn store_array(bits: &[u32], c: &Case, f: &Filled, dev: Device) -> Array {
    let shape = [1, c.hkv, f.rows, f.e];
    match (c.quant, c.dt) {
        (Some(_), _) => Array::from_indices(bits, &shape, dev).unwrap(),
        (None, Dtype::F32) => Array::from_slice(&bits.iter().map(|&b| f32::from_bits(b)).collect::<Vec<_>>(), &shape, dev).unwrap(),
        (None, dt) => Array::from_bits16(&bits.iter().map(|&b| b as u16).collect::<Vec<_>>(), &shape, dt, dev).unwrap(),
    }
}

/// Run query rows p0 .. p0 + tq (all heads) on both streams; check both against the oracle.
pub(crate) fn check_case(c: &Case, p0: usize, tq: usize, r: &mut Rng, what: &str) {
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

mod models;
