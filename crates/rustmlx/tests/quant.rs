#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Phase 3.2: MLX-format affine quantisation. dequantize == reference oracle, and the fused
//! quantized_matmul == the contract's unfused graph (f32 weights, 256-element K segments folded
//! in order; docs/FP_CONTRACT.md "Quantised matmul family") == a host oracle, on both streams.

#[path = "support/qmm.rs"]
mod qmm;
use reference::dtype::Dtype;
use reference::quant::{QuantSpec, dequant_at, q_at};
use reference::rng::Rng;
use rustmlx::{Array, Device, quantize};

/// f32 dequantised weights [n, k], written out independently of `reference::quant`:
/// fma(scale, q, bias) with no rounding to the dtype.
#[allow(clippy::too_many_arguments)]
fn w32(wq: &Array, sc: &Array, bi: &Array, n: usize, k: usize, group: usize, bits: u32, dt: Dtype) -> Vec<f32> {
    let (p, s, b) = (wq.to_bits().unwrap(), sc.to_bits().unwrap(), bi.to_bits().unwrap());
    (0..n * k)
        .map(|e| {
            let (row, kk) = (e / k, e % k);
            let g = row * (k / group) + kk / group;
            reference::ops::fma(dt.load(s[g]), q_at(&p, k, bits, row, kk) as f32, dt.load(b[g]))
        })
        .collect()
}

/// The fused kernel == the unfused graph == the host oracle, on both streams.
#[allow(clippy::too_many_arguments)]
fn check_def(fused: &[u32], x: &Array, wq: &Array, sc: &Array, bi: &Array, group: usize, bits: u32, dt: Dtype, tag: &str) {
    let (n, k) = (wq.shape()[0], *x.shape().last().unwrap());
    let w = w32(wq, sc, bi, n, k, group, bits, dt);
    let unfused = on_both(|d| qmm::unfused(&x.on(d), &Array::from_slice(&w, &[n, k], d).unwrap(), dt));
    assert_eq!(fused, unfused, "fused vs unfused {tag}");
    let xv: Vec<f32> = x.astype(Dtype::F32).to_vec().unwrap();
    assert_eq!(fused, qmm::oracle(&xv, &w, k, dt), "fused vs oracle {tag}");
}

fn on_both(build: impl Fn(Device) -> Array) -> Vec<u32> {
    let g = build(Device::Gpu).to_bits().unwrap();
    let c = build(Device::Cpu).to_bits().unwrap();
    assert_eq!(g, c, "GPU and CPU streams differ");
    g
}

#[test]
fn fused_qmatmul_equals_unfused_and_dequantize_matches_oracle() {
    let mut r = Rng::new(81);
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        for bits in [4u32, 8] {
            for group in [32usize, 64, 128] {
                // m <= 16 uses the matrix-vector family (mr1 / mr2): partial last chunk (K = 96 or 160
                // with group 32), N not a multiple of 32, several rows
                // K < 256, = 256, a multiple (1024) and not (640, 800); M = 16 and 17 (decode /
                // prefill boundary)
                for &(m, k, n) in &[
                    (1usize, 128usize, 70usize),
                    (33, 256, 1),
                    (5, 128, 33),
                    (1, 96, 40),
                    (3, 160, 65),
                    (4, 640, 33),
                    (16, 640, 33),
                    (17, 640, 33),
                    (1, 1024, 3),
                    (4, 800, 9),
                ] {
                    if k % group != 0 {
                        continue;
                    }
                    let w: Vec<f32> = (0..n * k).map(|_| r.uniform(-0.5, 0.5)).collect();
                    let x: Vec<f32> = (0..m * k).map(|_| r.uniform(-2.0, 2.0)).collect();
                    let tag = format!("{dt:?} bits={bits} group={group} m={m} k={k} n={n}");

                    // dequantize vs the reference oracle, element by element
                    let wa = Array::from_slice(&w, &[n, k], Device::Gpu).unwrap().astype(dt);
                    let (wq, sc, bi) = quantize(&wa, group, bits).unwrap();
                    let deq = on_both(|d| Array::dequantize(&wq.on(d), &sc.on(d), &bi.on(d), group, bits));
                    let (p, s, b) = (wq.to_bits().unwrap(), sc.to_bits().unwrap(), bi.to_bits().unwrap());
                    let spec = QuantSpec { k, group, bits, dt };
                    let want: Vec<u32> = (0..n * k).map(|e| dt.store(dequant_at(&spec, &p, &s, &b, e / k, e % k))).collect();
                    assert_eq!(deq, want, "dequantize {tag}");

                    // fused == unfused graph == oracle
                    let xa = Array::from_slice(&x, &[m, k], Device::Gpu).unwrap().astype(dt);
                    let fused = on_both(|d| xa.on(d).quantized_matmul(&wq.on(d), &sc.on(d), &bi.on(d), group, bits));
                    check_def(&fused, &xa, &wq, &sc, &bi, group, bits, dt, &tag);
                    // a row alone == the same row in the call (decode == prefill, batched == single)
                    let row = on_both(|d| xa.on(d).slice(0, m - 1, m).quantized_matmul(&wq.on(d), &sc.on(d), &bi.on(d), group, bits));
                    assert_eq!(row[..], fused[(m - 1) * n..], "last row alone {tag}");
                }
            }
        }
    }
}

#[test]
fn batched_qmatmul_and_quantisation_quality() {
    let mut r = Rng::new(82);
    let (k, n) = (256, 48);
    let w: Vec<f32> = (0..n * k).map(|_| r.uniform(-1.0, 1.0)).collect();
    let x: Vec<f32> = (0..2 * 3 * 7 * k).map(|_| r.uniform(-1.0, 1.0)).collect();
    let wa = Array::from_slice(&w, &[n, k], Device::Gpu).unwrap().astype(Dtype::BF16);
    let (wq, sc, bi) = quantize(&wa, 64, 4).unwrap();
    let xa = Array::from_slice(&x, &[2, 3, 7, k], Device::Gpu).unwrap().astype(Dtype::BF16);
    let fused = on_both(|d| xa.on(d).quantized_matmul(&wq.on(d), &sc.on(d), &bi.on(d), 64, 4));
    check_def(&fused, &xa, &wq, &sc, &bi, 64, 4, Dtype::BF16, "batched");
    // batched decode shape: 2 x [1, K] rows (matrix-vector kernel), strided x; each row equals
    // the same row of the prefill-shaped call
    let xb = |d| Array::from_slice(&x[..2 * 2 * k], &[2, 2, k], d).unwrap().astype(Dtype::BF16).slice(1, 1, 2);
    let f = on_both(|d| xb(d).quantized_matmul(&wq.on(d), &sc.on(d), &bi.on(d), 64, 4));
    check_def(&f, &xb(Device::Gpu), &wq, &sc, &bi, 64, 4, Dtype::BF16, "strided decode");
    let all = on_both(|d| Array::from_slice(&x[..4 * k], &[4, k], d).unwrap().astype(Dtype::BF16).quantized_matmul(&wq.on(d), &sc.on(d), &bi.on(d), 64, 4));
    let wide = on_both(|d| Array::from_slice(&x[..42 * k], &[42, k], d).unwrap().astype(Dtype::BF16).quantized_matmul(&wq.on(d), &sc.on(d), &bi.on(d), 64, 4));
    assert_eq!(f[..n], all[n..2 * n], "decode row == the same row among 4");
    assert_eq!(f[n..], all[3 * n..4 * n]);
    assert_eq!(all[..], wide[..4 * n], "rows 0..4 alone (matrix-vector) == in a 42-row call (tiled)");
    // 4-bit, group 64 on U(-1, 1): reconstruction error within half a step (+ bf16 rounding)
    let deq = Array::dequantize(&wq, &sc, &bi, 64, 4).to_vec().unwrap();
    let wb = wa.to_vec().unwrap();
    let worst = deq.iter().zip(&wb).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(worst < 2.0 / 15.0 * 0.5 * 1.05, "worst reconstruction error {worst}");
}

#[test]
fn quant_argument_errors() {
    let g = Device::Gpu;
    let w = Array::from_slice(&[0.0; 4 * 96], &[4, 96], g).unwrap();
    assert!(quantize(&w, 64, 4).is_err(), "k not a multiple of group");
    assert!(quantize(&w, 32, 3).is_err(), "bits");
    let w = Array::from_slice(&[0.5; 4 * 128], &[4, 128], g).unwrap();
    let (wq, sc, bi) = quantize(&w, 32, 8).unwrap();
    assert_eq!(wq.shape(), [4, 32]);
    assert_eq!(sc.shape(), [4, 4]);
    let x = Array::from_slice(&[1.0; 2 * 64], &[2, 64], g).unwrap();
    assert!(x.try_quantized_matmul(&wq, &sc, &bi, 32, 8).is_err(), "K mismatch");
    assert!(Array::try_dequantize(&wq, &sc, &bi, 64, 8).is_err(), "wrong group for the layout");
    assert!(Array::try_dequantize(&wq, &sc, &bi, usize::MAX, 8).is_err(), "huge group is an error, not an overflow");
    let mut bad = vec![0.5f32; 4 * 128];
    bad[7] = f32::INFINITY;
    assert!(quantize(&Array::from_slice(&bad, &[4, 128], g).unwrap(), 32, 8).is_err(), "non-finite weight");
    // parameters at odd element offsets (2-byte-aligned byte offsets) in 16-bit dtypes
    for dt in [Dtype::BF16, Dtype::F16] {
        let w = Array::from_slice(&(0..4 * 64).map(|i| (i % 11) as f32 * 0.1).collect::<Vec<_>>(), &[4, 64], g).unwrap().astype(dt);
        let (wq, sc, bi) = quantize(&w, 32, 4).unwrap();
        let shift = |a: &Array| Array::concatenate(&[&a.reshape(&[8]).slice(0, 0, 1), &a.reshape(&[8])], 0).slice(0, 1, 9).reshape(&[4, 2]);
        let (sc, bi) = (shift(&sc), shift(&bi));
        let got = Array::dequantize(&wq, &sc, &bi, 32, 4).to_bits().unwrap();
        let c = Device::Cpu;
        assert_eq!(got, Array::dequantize(&wq.on(c), &sc.on(c), &bi.on(c), 32, 4).to_bits().unwrap(), "{dt:?}");
        let x = Array::from_slice(&[0.5; 3 * 64], &[3, 64], g).unwrap().astype(dt);
        let got = x.quantized_matmul(&wq, &sc, &bi, 32, 4).to_bits().unwrap();
        assert_eq!(got, x.on(c).quantized_matmul(&wq.on(c), &sc.on(c), &bi.on(c), 32, 4).to_bits().unwrap(), "{dt:?}");
    }
    // constant groups dequantise exactly
    assert!(Array::dequantize(&wq, &sc, &bi, 32, 8).to_vec().unwrap().iter().all(|&v| v == 0.5));
}

/// Tiled quantised kernels: the small-tile configuration (with prefetch, M <= 192) and the
/// big one, across their row-tile and column-tile edges, one group (K = 32) and long K, and
/// a strided (transposed) x. Fused == unfused on both streams, GPU == CPU.
#[test]
fn tiled_qmatmul_edges_both_configurations() {
    let mut r = Rng::new(83);
    let cases = [(17usize, 32usize, 65usize), (31, 96, 31), (33, 32, 130), (64, 96, 65), (65, 32, 64), (192, 64, 33), (193, 96, 65), (257, 32, 31), (17, 4096, 31), (193, 4096, 7), (70, 576, 40), (200, 1312, 17)];
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        for bits in [4u32, 8] {
            for group in [32usize, 64] {
                for &(m, k, n) in &cases {
                    if k % group != 0 {
                        continue;
                    }
                    let w: Vec<f32> = (0..n * k).map(|_| r.uniform(-0.5, 0.5)).collect();
                    let x: Vec<f32> = (0..m * k).map(|_| r.uniform(-2.0, 2.0)).collect();
                    let wa = Array::from_slice(&w, &[n, k], Device::Gpu).unwrap().astype(dt);
                    let (wq, sc, bi) = quantize(&wa, group, bits).unwrap();
                    let tag = format!("{dt:?} bits={bits} group={group} m={m} k={k} n={n}");
                    let xa = Array::from_slice(&x, &[m, k], Device::Gpu).unwrap().astype(dt);
                    let fused = on_both(|d| xa.on(d).quantized_matmul(&wq.on(d), &sc.on(d), &bi.on(d), group, bits));
                    check_def(&fused, &xa, &wq, &sc, &bi, group, bits, dt, &tag);
                    if k <= 96 {
                        // x stored [K, M], read transposed (rows are not unit-stride)
                        let xt: Vec<f32> = (0..k * m).map(|i| x[(i % m) * k + i / m]).collect();
                        let strided = on_both(|d| Array::from_slice(&xt, &[k, m], d).unwrap().astype(dt).t().quantized_matmul(&wq.on(d), &sc.on(d), &bi.on(d), group, bits));
                        assert_eq!(strided, fused, "strided x {tag}");
                    }
                }
            }
        }
    }
}

/// What `quantized_matmul` and `gguf_matmul` document: the FP_CONTRACT definition, i.e. the
/// unfused segmented graph (f32 weights, 256-element K-segment matmuls added in order, one
/// rounding), and *not* the dense `matmul(x, dequantize(w).t())` of contract v1, which differs
/// for bf16/f16 activations (weights rounded to x's dtype) and for K > 256 (one chain over K).
#[test]
fn documented_definition_is_the_segmented_graph_not_the_dense_matmul() {
    let mut r = Rng::new(83);
    let (m, n) = (3usize, 40usize);
    for (dt, k) in [(Dtype::BF16, 256usize), (Dtype::F32, 1024), (Dtype::BF16, 1024)] {
        let x = Array::from_slice(&(0..m * k).map(|_| r.uniform(-2.0, 2.0)).collect::<Vec<_>>(), &[m, k], Device::Gpu).unwrap().astype(dt);
        let w: Vec<f32> = (0..n * k).map(|_| r.uniform(-1.0, 1.0)).collect();
        let tag = format!("{dt:?} k={k}");
        // MLX affine
        let (wq, sc, bi) = quantize(&Array::from_slice(&w, &[n, k], Device::Gpu).unwrap().astype(dt), 64, 4).unwrap();
        let fused = on_both(|d| x.on(d).quantized_matmul(&wq.on(d), &sc.on(d), &bi.on(d), 64, 4));
        check_def(&fused, &x, &wq, &sc, &bi, 64, 4, dt, &tag); // == qmm::unfused (and the host oracle)
        let dense = on_both(|d| x.on(d).matmul(&Array::dequantize(&wq.on(d), &sc.on(d), &bi.on(d), 64, 4).t()));
        assert_ne!(fused, dense, "affine {tag}: expected to differ from the v1 dense form");
        // GGUF (Q8_0)
        let raw = rustmlx::gguf_quantize::encode(rustmlx::gguf::GgmlType::Q8_0, &w, k, 1, None).unwrap();
        let g = rustmlx::GgufWeight::from_blocks(&raw, rustmlx::GgufFormat::Q8_0, &[n, k], Device::Gpu).unwrap();
        let fused = on_both(|d| x.on(d).gguf_matmul(&g.on(d)));
        let unfused = on_both(|d| qmm::unfused(&x.on(d), &g.on(d).dequantize(Dtype::F32), dt));
        assert_eq!(fused, unfused, "gguf {tag}: != the unfused segmented graph");
        let dense = on_both(|d| x.on(d).matmul(&g.on(d).dequantize(dt).t()));
        assert_ne!(fused, dense, "gguf {tag}: expected to differ from the v1 dense form");
    }
}
