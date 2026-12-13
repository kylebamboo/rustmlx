#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Mixture-of-experts ops (docs/FP_CONTRACT.md "Mixture of experts"): top-k selection and the
//! gathered (packed-expert) matmul. GPU == CPU == an independent oracle, bit for bit.

use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::{Array, Device, quantize};

/// Independent oracle of the selection order: NaN last; subnormals and -0 compare as +0;
/// larger first; ties to the lower index. Indices returned ascending.
fn oracle_top_k(row: &[f32], k: usize) -> Vec<u32> {
    let norm = |v: f32| if v.is_nan() { None } else if v.abs() < f32::MIN_POSITIVE { Some(0.0f32) } else { Some(v) };
    let mut ix: Vec<usize> = (0..row.len()).collect();
    ix.sort_by(|&a, &b| match (norm(row[a]), norm(row[b])) {
        (None, None) => a.cmp(&b),
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (Some(_), None) => std::cmp::Ordering::Less,
        (Some(x), Some(y)) => y.partial_cmp(&x).unwrap().then(a.cmp(&b)),
    });
    let mut sel: Vec<u32> = ix[..k].iter().map(|&i| i as u32).collect();
    sel.sort_unstable();
    sel
}

fn adversarial_rows(r: &mut Rng, rows: usize, e: usize) -> Vec<f32> {
    let specials = [0.0, -0.0, f32::from_bits(1), f32::from_bits(0x8000_0005), f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.5, 0.5, 1.0, -1.0];
    (0..rows)
        .flat_map(|row| {
            let kind = row % 5;
            (0..e)
                .map(|c| match kind {
                    0 => r.uniform(-1.0, 1.0),
                    1 => 0.25,                                            // all equal
                    2 => specials[(c * 7 + row) % specials.len()],        // specials
                    3 => [0.1, 0.3, 0.3, 0.2][c % 4],                     // many ties
                    _ => if r.uniform(0.0, 1.0) < 0.5 { 0.125 } else { r.uniform(-1.0, 1.0) }, // tie storm
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

#[test]
fn top_k_matches_oracle_on_both_streams() {
    let mut r = Rng::new(901);
    for (e, k) in [(1, 1), (4, 2), (8, 2), (8, 8), (60, 4), (128, 8), (257, 9), (300, 300)] {
        let rows = 23;
        let x = adversarial_rows(&mut r, rows, e);
        for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            let expect: Vec<u32> = (0..rows)
                .flat_map(|row| {
                    let vals: Vec<f32> = x[row * e..(row + 1) * e].iter().map(|&v| dt.load(dt.store(v))).collect();
                    oracle_top_k(&vals, k)
                })
                .collect();
            for d in [Device::Gpu, Device::Cpu] {
                let a = Array::from_slice(&x, &[rows, e], d).unwrap().astype(dt);
                assert_eq!(a.try_top_k(k).unwrap().to_bits().unwrap(), expect, "E {e} k {k} {dt:?} {d:?}");
            }
        }
    }
    // equal logits pick the lowest indices; a NaN row selects 0..k-1; leading dims kept
    for d in [Device::Gpu, Device::Cpu] {
        let a = Array::from_slice(&[0.5, 0.5, 0.5, 0.5, f32::NAN, 1.0, 2.0, 3.0], &[2, 1, 4], d).unwrap();
        let p = a.try_softmax(-1).unwrap(); // softmax of a row with NaN is all NaN
        assert_eq!(p.try_top_k(2).unwrap().shape(), &[2, 1, 2]);
        assert_eq!(p.try_top_k(2).unwrap().to_bits().unwrap(), vec![0, 1, 0, 1]);
        assert_eq!(a.try_top_k(2).unwrap().to_bits().unwrap(), vec![0, 1, 2, 3], "raw NaN sorts last");
    }
    assert!(Array::from_slice(&[1.0; 4], &[4], Device::Gpu).unwrap().try_top_k(5).is_err());
    assert!(Array::from_slice(&[1.0; 4], &[4], Device::Gpu).unwrap().try_top_k(0).is_err());
}

/// Tie storm across many tokens: half the router logits identical; indices identical to the
/// oracle on both streams and on every run.
#[test]
fn top_k_tie_storm_is_reproducible() {
    let mut r = Rng::new(902);
    let (rows, e, k) = (512, 128, 8);
    let x: Vec<f32> = (0..rows * e).map(|_| if r.uniform(0.0, 1.0) < 0.5 { 0.75 } else { r.uniform(-1.0, 1.0) }).collect();
    let expect: Vec<u32> = (0..rows).flat_map(|row| oracle_top_k(&x[row * e..(row + 1) * e], k)).collect();
    for run in 0..3 {
        for d in [Device::Gpu, Device::Cpu] {
            let a = Array::from_slice(&x, &[rows, e], d).unwrap();
            assert_eq!(a.try_top_k(k).unwrap().to_bits().unwrap(), expect, "run {run} {d:?}");
        }
    }
}

/// Packed experts [E, N, K] (bf16 values) and their MLX quantisation.
struct Packed {
    dense: Vec<f32>,
    e: usize,
    n: usize,
    k: usize,
}

fn packed(r: &mut Rng, e: usize, n: usize, k: usize) -> Packed {
    Packed { dense: (0..e * n * k).map(|_| r.uniform(-1.0, 1.0)).collect(), e, n, k }
}

fn quant_planes(p: &Packed, dt: Dtype, group: usize, bits: u32, d: Device) -> (Array, Array, Array) {
    let w = Array::from_slice(&p.dense, &[p.e * p.n, p.k], d).unwrap().astype(dt);
    let (wq, s, b) = quantize(&w, group, bits).unwrap();
    let r3 = |a: Array| {
        let c = a.shape()[1];
        a.reshape(&[p.e, p.n, c])
    };
    (r3(wq), r3(s), r3(b))
}

/// Oracle: each row with its own `quantized_matmul` / `matmul` on sliced planes.
fn per_row(x: &Array, idx: &[u32], e: usize, f: impl Fn(&Array, usize) -> Array) -> Vec<u32> {
    let (t, s) = (x.shape()[0], x.shape()[1]);
    let mut out = vec![];
    for tt in 0..t {
        for j in 0..s {
            let xr = x.slice(0, tt, tt + 1).slice(1, j, j + 1).reshape(&[1, x.shape()[2]]);
            let ex = idx[tt * s + j] as usize;
            if ex >= e {
                return out; // callers check out-of-range rows separately
            }
            out.extend(f(&xr, ex).to_bits().unwrap());
        }
    }
    out
}

#[test]
fn gathered_quantized_matmul_equals_per_row_quantized_matmul() {
    let mut r = Rng::new(903);
    // (E, N, K, group, bits, T, slots): decode (rows <= 32: matrix-vector), prefill with 32-row
    // tiles (<= 48 rows per expert) and with 64-row tiles (the 2-expert cases); K below, at and
    // above one 256-element segment, including a short last segment (640)
    let cases = [
        (4, 40, 128, 64, 4, 1, 2),
        (8, 96, 64, 32, 8, 3, 4),
        (6, 72, 256, 128, 4, 37, 3),
        (16, 64, 128, 64, 4, 70, 8),
        (3, 33, 64, 64, 8, 9, 2),
        (2, 96, 128, 64, 4, 60, 2),
        (4, 40, 640, 64, 4, 2, 2),
        (6, 72, 640, 128, 8, 37, 3),
        (2, 96, 1024, 64, 4, 60, 2),
    ];
    for (e, n, k, group, bits, t, s) in cases {
        let p = packed(&mut r, e, n, k);
        let xv: Vec<f32> = (0..t * s * k).map(|_| r.uniform(-1.0, 1.0)).collect();
        let idx: Vec<u32> = (0..t * s).map(|i| ((i * 5 + i / 3) % e) as u32).collect();
        for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
            let mut results = vec![];
            for d in [Device::Gpu, Device::Cpu] {
                let (wq, sc, bi) = quant_planes(&p, dt, group, bits, d);
                let x = Array::from_slice(&xv, &[t, s, k], d).unwrap().astype(dt);
                let ix = Array::from_indices(&idx, &[t, s], d).unwrap();
                let y = x.try_gather_qmatmul(&ix, &wq, &sc, &bi, group, bits).unwrap();
                assert_eq!(y.shape(), &[t, s, n]);
                let got = y.to_bits().unwrap();
                let plane = |a: &Array, ex: usize| a.slice(0, ex, ex + 1).reshape(&[n, a.shape()[2]]);
                let want = per_row(&x, &idx, e, |xr, ex| xr.quantized_matmul(&plane(&wq, ex), &plane(&sc, ex), &plane(&bi, ex), group, bits));
                assert_eq!(got, want, "E {e} N {n} K {k} g{group} b{bits} T {t} s {s} {dt:?} {d:?}");
                results.push(got);
            }
            assert_eq!(results[0], results[1], "GPU != CPU");
        }
    }
}

#[test]
fn gathered_dense_matmul_and_transposed_views() {
    let mut r = Rng::new(904);
    for (e, n, k, t, s) in [(4, 24, 40, 1, 2), (5, 70, 33, 50, 3), (2, 64, 64, 64, 2)] {
        let p = packed(&mut r, e, n, k);
        let xv: Vec<f32> = (0..t * s * k).map(|_| r.uniform(-1.0, 1.0)).collect();
        let xtv: Vec<f32> = (0..t * s * n).map(|_| r.uniform(-1.0, 1.0)).collect();
        let idx: Vec<u32> = (0..t * s).map(|i| ((i * 3 + 1) % e) as u32).collect();
        let mut res = vec![];
        for d in [Device::Gpu, Device::Cpu] {
            let w = Array::from_slice(&p.dense, &[e, n, k], d).unwrap().astype(Dtype::BF16);
            let ix = Array::from_indices(&idx, &[t, s], d).unwrap();
            let x = Array::from_slice(&xv, &[t, s, k], d).unwrap().astype(Dtype::BF16);
            let y = x.try_gather_matmul(&ix, &w).unwrap();
            let slab = |ex: usize| w.slice(0, ex, ex + 1).reshape(&[n, k]);
            assert_eq!(y.to_bits().unwrap(), per_row(&x, &idx, e, |xr, ex| xr.matmul(&slab(ex).t())), "{d:?}");
            // transposed experts (the backward's x @ W_e): a strided view, no copy
            let xt = Array::from_slice(&xtv, &[t, s, n], d).unwrap().astype(Dtype::BF16);
            let yt = xt.try_gather_matmul(&ix, &w.transpose(&[0, 2, 1])).unwrap();
            assert_eq!(yt.to_bits().unwrap(), per_row(&xt, &idx, e, |xr, ex| xr.matmul(&slab(ex))), "transposed {d:?}");
            // x as a broadcast view over the slots (how the layer feeds gate/up)
            let h = Array::from_slice(&xv[..t * k], &[t, 1, k], d).unwrap().astype(Dtype::BF16);
            let hb = h.broadcast_to(&[t, s, k]);
            assert_eq!(hb.try_gather_matmul(&ix, &w).unwrap().to_bits().unwrap(), hb.contiguous().try_gather_matmul(&ix, &w).unwrap().to_bits().unwrap());
            res.push((y.to_bits().unwrap(), yt.to_bits().unwrap()));
        }
        assert_eq!(res[0], res[1], "GPU != CPU");
    }
}

/// Indices >= E give canonical-NaN rows (both schedules); the other rows are unaffected.
#[test]
fn out_of_range_expert_rows_are_nan() {
    let mut r = Rng::new(905);
    let (e, n, k) = (4, 64, 64);
    let p = packed(&mut r, e, n, k);
    for t in [2, 40] {
        let idx: Vec<u32> = (0..t * 2).map(|i| if i % 3 == 1 { 7 + i as u32 } else { (i % e) as u32 }).collect();
        let xv: Vec<f32> = (0..t * 2 * k).map(|_| r.uniform(-1.0, 1.0)).collect();
        let mut res = vec![];
        for d in [Device::Gpu, Device::Cpu] {
            let (wq, sc, bi) = quant_planes(&p, Dtype::BF16, 64, 4, d);
            let ix = Array::from_indices(&idx, &[t, 2], d).unwrap();
            let x = Array::from_slice(&xv, &[t, 2, k], d).unwrap().astype(Dtype::BF16);
            // dense twin: f32 weights fma(scale, q, bias) and an f32 x, rounded once to bf16 (K = 64
            // is one segment, so the gathered quantised matmul is this one chain)
            let (pq, ps, pb) = (wq.to_bits().unwrap(), sc.to_bits().unwrap(), bi.to_bits().unwrap());
            let spec = reference::quant::QuantSpec { k, group: 64, bits: 4, dt: Dtype::BF16 };
            let wv: Vec<f32> = (0..e * n * k).map(|i| reference::quant::dequant_f32(&spec, &pq, &ps, &pb, i / k, i % k)).collect();
            let w = Array::from_slice(&wv, &[e, n, k], d).unwrap();
            let dense = x.astype(Dtype::F32).try_gather_matmul(&ix, &w).unwrap().astype(Dtype::BF16);
            for y in [x.try_gather_qmatmul(&ix, &wq, &sc, &bi, 64, 4).unwrap(), dense] {
                let b = y.to_bits().unwrap();
                for (row, &ex) in idx.iter().enumerate() {
                    let rb = &b[row * n..(row + 1) * n];
                    if ex as usize >= e {
                        assert!(rb.iter().all(|&v| v == 0x7fc0), "row {row} should be NaN");
                    } else {
                        assert!(rb.iter().all(|&v| v != 0x7fc0), "row {row} should be finite");
                    }
                }
                res.push(b);
            }
        }
        assert_eq!(res[..2], res[2..], "GPU != CPU");
        assert_eq!(res[0], res[1], "quantised == dense over the f32 weights");
    }
}

/// Zero tokens: an empty result (eval encodes nothing for an empty output; the dispatch
/// counter is process-wide, so concurrent tests make it unusable here).
#[test]
fn empty_batch() {
    let mut r = Rng::new(906);
    let p = packed(&mut r, 4, 32, 64);
    for d in [Device::Gpu, Device::Cpu] {
        let (wq, sc, bi) = quant_planes(&p, Dtype::BF16, 64, 4, d);
        let x = Array::from_slice(&[], &[0, 2, 64], d).unwrap().astype(Dtype::BF16);
        let ix = Array::from_indices(&[], &[0, 2], d).unwrap();
        let y = x.try_gather_qmatmul(&ix, &wq, &sc, &bi, 64, 4).unwrap();
        assert_eq!(y.shape(), &[0, 2, 32]);
        assert!(y.to_bits().unwrap().is_empty());
        let p0 = Array::from_slice(&[], &[0, 4], d).unwrap();
        assert!(p0.try_top_k(2).unwrap().to_bits().unwrap().is_empty());
    }
}

/// The dispatch binds a fixed set of buffers whatever E: E = 4 and E = 128 both run, with
/// the same binding count (the API exposes the constant the encoder uses).
#[test]
fn binding_count_does_not_scale_with_experts() {
    let mut r = Rng::new(907);
    for e in [4, 128] {
        let p = packed(&mut r, e, 32, 64);
        let idx: Vec<u32> = (0..40 * 2).map(|i| ((i * 37) % e) as u32).collect();
        let xv: Vec<f32> = (0..40 * 2 * 64).map(|_| r.uniform(-1.0, 1.0)).collect();
        let mut res = vec![];
        for d in [Device::Gpu, Device::Cpu] {
            let (wq, sc, bi) = quant_planes(&p, Dtype::BF16, 64, 4, d);
            let x = Array::from_slice(&xv, &[40, 2, 64], d).unwrap().astype(Dtype::BF16);
            for t in [1, 40] {
                let ix = Array::from_indices(&idx[..t * 2], &[t, 2], d).unwrap();
                res.push(x.slice(0, 0, t).try_gather_qmatmul(&ix, &wq, &sc, &bi, 64, 4).unwrap().to_bits().unwrap());
            }
        }
        assert_eq!(res[..2], res[2..]);
    }
    assert_eq!(rustmlx::moe::GATHER_BUFFER_SLOTS, 8);
}

/// `route` == its definition written on the host with `reference` ops: softmax_row in f32,
/// the oracle selection, the fixed-tree sum of the selected weights (ascending id), one
/// division each, one rounding to the dtype.
#[test]
fn route_matches_reference_definition() {
    let mut r = Rng::new(908);
    for (t, e, k) in [(33, 8, 3), (20, 128, 8), (7, 60, 6), (5, 4, 1)] {
        let raw: Vec<f32> = (0..t * e).map(|i| if i % 5 == 0 { 0.5 } else { r.uniform(-4.0, 4.0) }).collect();
        for norm in [false, true] {
            for dt in [Dtype::F32, Dtype::BF16] {
                let lv: Vec<f32> = raw.iter().map(|&v| dt.load(dt.store(v))).collect();
                let (mut ei, mut ew) = (vec![], vec![]);
                for row in lv.chunks(e) {
                    let p = reference::norm::softmax_row(row);
                    let sel = oracle_top_k(&p, k);
                    let w: Vec<f32> = sel.iter().map(|&i| p[i as usize]).collect();
                    let s = reference::reduce::sum_row_f32(&w);
                    ei.extend(&sel);
                    ew.extend(w.iter().map(|&x| dt.store(if norm { reference::ops::div(x, s) } else { x })));
                }
                for d in [Device::Gpu, Device::Cpu] {
                    let l = Array::from_slice(&lv, &[t, e], d).unwrap().astype(dt);
                    let (idx, w) = rustmlx::moe::route(&l, k, norm, dt).unwrap();
                    assert_eq!(idx.to_bits().unwrap(), ei, "t {t} e {e} k {k} {d:?}");
                    assert_eq!(w.to_bits().unwrap(), ew, "t {t} e {e} k {k} norm {norm} {dt:?} {d:?}");
                }
            }
        }
    }
}

/// Review finding (row-length audit): `moe_bucket` walks E + 1 buckets with 32-bit indices
/// stepping by 32 or the threadgroup, which would wrap (and not end) for E near 2^32. The
/// experts count is bounded like a row (`kernels::MAX_ROW`) when the op is built. Broadcast
/// views: nothing is allocated.
#[test]
fn experts_past_the_index_bound_are_refused() {
    let x = Array::from_slice(&[1.0], &[1, 1, 1], Device::Gpu).unwrap();
    let ix = Array::from_indices(&[0], &[1, 1], Device::Gpu).unwrap();
    let w = |e: usize| Array::scalar(1.0, Device::Gpu).unwrap().try_broadcast_to(&[e, 1, 1]).unwrap();
    assert!(x.try_gather_matmul(&ix, &w(kernels::MAX_ROW)).is_ok());
    for bad in [kernels::MAX_ROW + 1, u32::MAX as usize] {
        assert!(x.try_gather_matmul(&ix, &w(bad)).is_err(), "{bad} experts");
    }
}

/// The fused routing nodes equal the separate ops (`route_ops`) bit for bit on both streams:
/// adversarial logits (ties, +-0, subnormals, NaN and +-inf rows), every logits and weights
/// dtype, E past one threadgroup (strided loops) and k past one threadgroup.
#[test]
fn fused_route_equals_separate_ops() {
    let mut r = Rng::new(910);
    for (t, e, k) in [(23, 128, 8), (11, 8, 3), (7, 300, 9), (3, 600, 300), (5, 4, 4), (0, 16, 2)] {
        let x = adversarial_rows(&mut r, t, e);
        for (ldt, wdt) in [(Dtype::F32, Dtype::F32), (Dtype::BF16, Dtype::BF16), (Dtype::F16, Dtype::F32), (Dtype::F32, Dtype::F16)] {
            for norm in [false, true] {
                let mut res = vec![];
                for d in [Device::Gpu, Device::Cpu] {
                    let l = Array::from_slice(&x, &[t, e], d).unwrap().astype(ldt);
                    let (fi, fw) = rustmlx::moe::route(&l, k, norm, wdt).unwrap();
                    let (oi, ow) = rustmlx::moe::route_ops(&l, k, norm, wdt).unwrap();
                    let got = (fi.to_bits().unwrap(), fw.to_bits().unwrap());
                    assert_eq!(got, (oi.to_bits().unwrap(), ow.to_bits().unwrap()), "t {t} e {e} k {k} {ldt:?} {wdt:?} norm {norm} {d:?}");
                    res.push(got);
                }
                assert_eq!(res[0], res[1], "GPU != CPU");
            }
        }
    }
    // a strided (transposed) logits view is made contiguous first
    let x: Vec<f32> = (0..64).map(|i| ((i * 13) % 7) as f32 * 0.25).collect();
    let l = Array::from_slice(&x, &[8, 8], Device::Gpu).unwrap().t();
    let (a, b) = (rustmlx::moe::route(&l, 2, true, Dtype::F32).unwrap(), rustmlx::moe::route_ops(&l, 2, true, Dtype::F32).unwrap());
    assert_eq!((a.0.to_bits().unwrap(), a.1.to_bits().unwrap()), (b.0.to_bits().unwrap(), b.1.to_bits().unwrap()));
    assert!(rustmlx::moe::route(&l, 0, true, Dtype::F32).is_err() && rustmlx::moe::route(&l, 9, true, Dtype::F32).is_err());
}

/// The fused weights' gradient w.r.t. the logits is the separate ops' gradient (same
/// selection node), on both streams.
#[test]
fn fused_route_gradient_equals_separate_ops() {
    let mut r = Rng::new(911);
    let (t, e, k) = (6, 16, 4);
    let x: Vec<f32> = (0..t * e).map(|_| r.uniform(-2.0, 2.0)).collect();
    let gv: Vec<f32> = (0..t * k).map(|_| r.uniform(-1.0, 1.0)).collect();
    for d in [Device::Gpu, Device::Cpu] {
        for norm in [false, true] {
            let l = Array::from_slice(&x, &[t, e], d).unwrap().astype(Dtype::BF16);
            let g = Array::from_slice(&gv, &[t, k], d).unwrap().astype(Dtype::BF16);
            let run = |fused: bool| {
                let f = |p: &[Array]| {
                    let (_, w) = if fused { rustmlx::moe::route(&p[0], k, norm, Dtype::BF16)? } else { rustmlx::moe::route_ops(&p[0], k, norm, Dtype::BF16)? };
                    Ok(vec![w])
                };
                let (_, gl) = rustmlx::grad::vjp(f, std::slice::from_ref(&l), std::slice::from_ref(&g)).unwrap();
                gl[0].to_bits().unwrap()
            };
            assert_eq!(run(true), run(false), "norm {norm} {d:?}");
        }
    }
}

/// The prefill bucketing (`moe_bucket`) over many rows: more buckets than threads (E = 300),
/// several 32-row steps per simdgroup, a skewed expert mix and out-of-range indices. Rows
/// are computed independently, so GPU == CPU checks every row reached its slot.
#[test]
fn bucketing_many_rows_and_experts() {
    let mut r = Rng::new(912);
    for (e, t, s) in [(300, 400, 6), (8, 700, 4), (3, 37, 1)] {
        let (n, k) = (8, 16);
        let p = packed(&mut r, e, n, k);
        let xv: Vec<f32> = (0..t * s * k).map(|_| r.uniform(-1.0, 1.0)).collect();
        let idx: Vec<u32> = (0..t * s).map(|i| if i % 97 == 5 { (e + i) as u32 } else if i % 3 == 0 { 1 } else { ((i * 7919) % e) as u32 }).collect();
        let mut res = vec![];
        for d in [Device::Gpu, Device::Cpu] {
            let w = Array::from_slice(&p.dense, &[e, n, k], d).unwrap();
            let ix = Array::from_indices(&idx, &[t, s], d).unwrap();
            let x = Array::from_slice(&xv, &[t, s, k], d).unwrap();
            res.push(x.try_gather_matmul(&ix, &w).unwrap().to_bits().unwrap());
        }
        assert_eq!(res[0], res[1], "E {e} T {t} s {s}: GPU != CPU");
    }
}

/// Fused MLX-affine MoE decode `gather_qmatvec_swiglu` (GPU == CPU == unfused, including out-of-range
/// expert index and VJP `dx` parity) and shared once-per-layer `moe_bucket` in prefill (4 dispatches
/// for 3 gathered matmuls over one `idx` instead of 6).
#[test]
fn gather_q_swiglu_and_shared_moe_bucket() {
    let mut r = Rng::new(913);
    let (e, n, k) = (4usize, 64usize, 64usize);
    let pg = packed(&mut r, e, n, k);
    let pu = packed(&mut r, e, n, k);
    let pd = packed(&mut r, e, k, n);
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        for (t, s) in [(2usize, 3usize), (9, 4)] {
            let xv: Vec<f32> = (0..t * s * k).map(|_| r.uniform(-1.5, 1.5)).collect();
            let idx: Vec<u32> = (0..t * s).map(|i| if i == 1 { (e + 2) as u32 } else { (i * 5) as u32 % e as u32 }).collect();
            let mut outs = vec![];
            for d in [Device::Gpu, Device::Cpu] {
                let x = Array::from_slice(&xv, &[t, s, k], d).unwrap().astype(dt);
                let ix = Array::from_indices(&idx, &[t, s], d).unwrap();
                let (gw, gs, gb) = quant_planes(&pg, dt, 32, 4, d);
                let (uw, us, ub) = quant_planes(&pu, dt, 32, 4, d);
                let fused = x.try_gather_q_swiglu(&ix, (&gw, &gs, &gb, 32, 4), (&uw, &us, &ub, 32, 4)).unwrap();
                let sep = Array::swiglu(
                    &x.try_gather_qmatmul(&ix, &gw, &gs, &gb, 32, 4).unwrap(),
                    &x.try_gather_qmatmul(&ix, &uw, &us, &ub, 32, 4).unwrap(),
                );
                let fb = fused.to_bits().unwrap();
                assert_eq!(fb, sep.to_bits().unwrap(), "{dt:?} T {t} s {s} {d:?}: fused != separate");
                outs.push(fb);
            }
            assert_eq!(outs[0], outs[1], "{dt:?} T {t} s {s}: GPU != CPU");
        }
    }
    // VJP `dx` parity on decode rows (`T * s = 6 <= 32`)
    let (t, s) = (2usize, 3usize);
    let xv: Vec<f32> = (0..t * s * k).map(|_| r.uniform(-1.0, 1.0)).collect();
    let gv: Vec<f32> = (0..t * s * n).map(|_| r.uniform(-0.5, 0.5)).collect();
    let idx: Vec<u32> = (0..t * s).map(|i| (i % e) as u32).collect();
    let x = Array::from_slice(&xv, &[t, s, k], Device::Gpu).unwrap().astype(Dtype::BF16);
    let g = Array::from_slice(&gv, &[t, s, n], Device::Gpu).unwrap().astype(Dtype::BF16);
    let ix = Array::from_indices(&idx, &[t, s], Device::Gpu).unwrap();
    let (gw, gs, gb) = quant_planes(&pg, Dtype::BF16, 32, 4, Device::Gpu);
    let (uw, us, ub) = quant_planes(&pu, Dtype::BF16, 32, 4, Device::Gpu);
    let (_, gxf) = rustmlx::grad::vjp(
        |p| Ok(vec![p[0].try_gather_q_swiglu(&ix, (&gw, &gs, &gb, 32, 4), (&uw, &us, &ub, 32, 4))?]),
        std::slice::from_ref(&x),
        std::slice::from_ref(&g),
    )
    .unwrap();
    let (_, gxs) = rustmlx::grad::vjp(
        |p| {
            Ok(vec![Array::try_swiglu(
                &p[0].try_gather_qmatmul(&ix, &gw, &gs, &gb, 32, 4)?,
                &p[0].try_gather_qmatmul(&ix, &uw, &us, &ub, 32, 4)?,
            )?])
        },
        std::slice::from_ref(&x),
        std::slice::from_ref(&g),
    )
    .unwrap();
    assert_eq!(gxf[0].to_bits().unwrap(), gxs[0].to_bits().unwrap(), "GatherQSwiGlu VJP dx mismatch");

    // Shared `moe_bucket` across gate, up, and down on prefill rows (`T * s = 40 > 32`):
    // GPU output equals CPU bit-for-bit (exact dispatch count 5 vs 7 is checked per-thread in
    // `moe::tests::shared_moe_bucket_runs_once_per_layer`).
    let (tp, sp) = (10usize, 4usize);
    let xpv: Vec<f32> = (0..tp * sp * k).map(|_| r.uniform(-1.0, 1.0)).collect();
    let idxp: Vec<u32> = (0..tp * sp).map(|i| ((i * 3) % e) as u32).collect();
    let build_layer = |d: Device| {
        let xp = Array::from_slice(&xpv, &[tp, sp, k], d).unwrap();
        let ixp = Array::from_indices(&idxp, &[tp, sp], d).unwrap();
        let (gw, gs, gb) = quant_planes(&pg, Dtype::F32, 32, 4, d);
        let (uw, us, ub) = quant_planes(&pu, Dtype::F32, 32, 4, d);
        let (dw, ds, db) = quant_planes(&pd, Dtype::F32, 32, 4, d);
        rustmlx::eval(&[&xp, &ixp, &gw, &gs, &gb, &uw, &us, &ub, &dw, &ds, &db]).unwrap();
        let gate = xp.try_gather_qmatmul(&ixp, &gw, &gs, &gb, 32, 4).unwrap();
        let up = xp.try_gather_qmatmul(&ixp, &uw, &us, &ub, 32, 4).unwrap();
        let act = Array::swiglu(&gate, &up);
        act.try_gather_qmatmul(&ixp, &dw, &ds, &db, 32, 4).unwrap()
    };
    let y_gpu = build_layer(Device::Gpu);
    rustmlx::eval_with(&[&y_gpu], rustmlx::EvalOptions { fuse: false }).unwrap();
    let y_cpu = build_layer(Device::Cpu);
    assert_eq!(y_gpu.to_bits().unwrap(), y_cpu.to_bits().unwrap(), "shared moe_bucket GPU != CPU");
}
