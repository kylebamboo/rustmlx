//! The gathered GGUF matmul over packed block-quantised experts: GPU == CPU == per-row
//! `gguf_matmul` on the expert's own [N, K] weight, for every format, dtype and schedule.

use super::*;

/// One [E, N, K] expert tensor's raw blocks and its per-expert [N, K] weights on `d`.
fn experts(fmt: GgufFormat, raw: &[u8], e: usize, n: usize, k: usize, d: Device) -> (GgufWeight, Vec<GgufWeight>) {
    let per = raw.len() / e;
    let each = (0..e).map(|x| GgufWeight::from_blocks(&raw[x * per..(x + 1) * per], fmt, &[n, k], d).unwrap()).collect();
    (GgufWeight::from_blocks(raw, fmt, &[e, n, k], d).unwrap(), each)
}

/// Per-row oracle: row (t, j) through `gguf_matmul` with its expert alone (evaluated in one
/// batched submission per call so all `t * s` independent 1-row nodes share one command buffer).
fn per_row(x: &Array, idx: &[u32], each: &[GgufWeight]) -> Vec<u32> {
    let (t, s, k) = (x.shape()[0], x.shape()[1], x.shape()[2]);
    let rows: Vec<Array> = (0..t * s)
        .map(|r| x.slice(0, r / s, r / s + 1).slice(1, r % s, r % s + 1).reshape(&[1, k]).gguf_matmul(&each[idx[r] as usize]))
        .collect();
    let refs: Vec<&Array> = rows.iter().collect();
    rustmlx::eval(&refs).unwrap();
    let mut out = vec![];
    for row in &rows {
        out.extend(row.to_bits().unwrap());
    }
    out
}

#[test]
fn gathered_gguf_matmul_equals_per_row_gguf_matmul() {
    let mut r = Rng::new(0x6e01);
    // (T, slots): decode (rows <= 32: matrix-vector), prefill with 32-row tiles (<= 48 rows per
    // expert) and with 64-row tiles (2 experts, 120 rows)
    let shapes = [(1usize, 2usize, 4usize), (13, 2, 4), (60, 2, 2)];
    for fmt in GgufFormat::ALL {
        // K: one segment, and several with (32-element blocks) a short last segment
        let ks: &[usize] = if fmt.block_elems() == 32 { &[64, 800] } else { &[256, 768] };
        for &k in ks {
            for &(t, s, e) in &shapes {
                let n = 40;
                let raw = blocks(fmt, &mut r, e * n * k / fmt.block_elems());
                let xv: Vec<f32> = (0..t * s * k).map(|_| r.uniform(-1.0, 1.0)).collect();
                let idx: Vec<u32> = (0..t * s).map(|i| ((i * 5 + i / 3) % e) as u32).collect();
                let idx: Vec<u32> = idx.chunks(s).flat_map(|c| if c.len() == 2 && c[0] > c[1] { vec![c[1], c[0]] } else { c.to_vec() }).collect();
                for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
                    let mut results = vec![];
                    for d in [Device::Gpu, Device::Cpu] {
                        let (w, each) = experts(fmt, &raw, e, n, k, d);
                        let x = Array::from_slice(&xv, &[t, s, k], d).unwrap().astype(dt);
                        let ix = Array::from_indices(&idx, &[t, s], d).unwrap();
                        let got = x.try_gather_gguf_matmul(&ix, &w).unwrap().to_bits().unwrap();
                        assert_eq!(got, per_row(&x, &idx, &each), "{fmt:?} K {k} T {t} s {s} E {e} {dt:?} {d:?}");
                        results.push(got);
                    }
                    assert_eq!(results[0], results[1], "{fmt:?} K {k} T {t} {dt:?}: GPU != CPU");
                }
            }
        }
    }
}

/// The fused decode gate + up + SwiGLU node equals swiglu of the two gathered matmuls on both
/// streams: every format, every dtype, K of one segment and of several rounds (K = 2304:
/// 9 segments, past one round of 8 simdgroups), x as the layer's broadcast view, out-of-range
/// rows (NaN), and the separate ops chosen past the decode rows (prefill) or for mixed formats.
#[test]
fn fused_gate_up_swiglu_equals_separate_ops() {
    let mut r = Rng::new(0x6e06);
    for fmt in GgufFormat::ALL {
        let ks: &[usize] = if fmt.block_elems() == 32 { &[64, 2304] } else { &[256, 2304] };
        for &k in ks {
            for (t, s, e) in [(1usize, 4usize, 6usize), (3, 2, 3), (20, 2, 4)] {
                let n = 40;
                let (rg, ru) = (blocks(fmt, &mut r, e * n * k / fmt.block_elems()), blocks(fmt, &mut r, e * n * k / fmt.block_elems()));
                let hv: Vec<f32> = (0..t * k).map(|_| r.uniform(-1.0, 1.0)).collect();
                let idx: Vec<u32> = (0..t * s).map(|i| if i % 7 == 3 { (e + 2) as u32 } else { ((i * 5 + 1) % e) as u32 }).collect();
                for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
                    let mut res = vec![];
                    for d in [Device::Gpu, Device::Cpu] {
                        let (g, _) = experts(fmt, &rg, e, n, k, d);
                        let (u, _) = experts(fmt, &ru, e, n, k, d);
                        let hb = Array::from_slice(&hv, &[t, 1, k], d).unwrap().astype(dt).broadcast_to(&[t, s, k]);
                        let ix = Array::from_indices(&idx, &[t, s], d).unwrap();
                        let fused = hb.try_gather_gguf_swiglu(&ix, &g, &u).unwrap().to_bits().unwrap();
                        let sep = Array::swiglu(&hb.try_gather_gguf_matmul(&ix, &g).unwrap(), &hb.try_gather_gguf_matmul(&ix, &u).unwrap());
                        assert_eq!(fused, sep.to_bits().unwrap(), "{fmt:?} K {k} T {t} s {s} {dt:?} {d:?}");
                        res.push(fused);
                    }
                    assert_eq!(res[0], res[1], "{fmt:?} K {k} T {t} {dt:?}: GPU != CPU");
                }
            }
        }
    }
    // mixed formats: the separate ops; the gradient equals the separate ops' gradient
    let (e, n, k, t, s) = (3, 32, 256, 2, 2);
    let (rg, ru) = (blocks(GgufFormat::Q4K, &mut r, e * n), blocks(GgufFormat::Q6K, &mut r, e * n));
    let gv: Vec<f32> = (0..t * s * n).map(|_| r.uniform(-1.0, 1.0)).collect();
    let xv: Vec<f32> = (0..t * s * k).map(|_| r.uniform(-1.0, 1.0)).collect();
    for d in [Device::Gpu, Device::Cpu] {
        let (g, _) = experts(GgufFormat::Q4K, &rg, e, n, k, d);
        let (u6, _) = experts(GgufFormat::Q6K, &ru, e, n, k, d);
        let (u4, _) = experts(GgufFormat::Q4K, &ru[..e * n * 144], e, n, k, d);
        let x = Array::from_slice(&xv, &[t, s, k], d).unwrap();
        let ix = Array::from_indices(&[0, 2, 1, 1], &[t, s], d).unwrap();
        let sep = |u: &GgufWeight| Array::swiglu(&x.try_gather_gguf_matmul(&ix, &g).unwrap(), &x.try_gather_gguf_matmul(&ix, u).unwrap()).to_bits().unwrap();
        assert_eq!(x.try_gather_gguf_swiglu(&ix, &g, &u6).unwrap().to_bits().unwrap(), sep(&u6));
        let ct = Array::from_slice(&gv, &[t, s, n], d).unwrap();
        let grad = |fused: bool| {
            let f = |v: &[Array]| Ok(vec![if fused { v[0].try_gather_gguf_swiglu(&ix, &g, &u4)? } else { Array::try_swiglu(&v[0].try_gather_gguf_matmul(&ix, &g)?, &v[0].try_gather_gguf_matmul(&ix, &u4)?)? }]);
            rustmlx::grad::vjp(f, std::slice::from_ref(&x), std::slice::from_ref(&ct)).unwrap().1[0].to_bits().unwrap()
        };
        assert_eq!(grad(true), grad(false), "{d:?}");
    }
}

/// Indices >= E give canonical-NaN rows in both schedules; other rows are unaffected.
#[test]
fn gathered_gguf_out_of_range_rows_are_nan() {
    let mut r = Rng::new(0x6e02);
    let (fmt, e, n, k) = (GgufFormat::Q4K, 3, 64, 256);
    let raw = blocks(fmt, &mut r, e * n * k / 256);
    for t in [2, 40] {
        let idx: Vec<u32> = (0..t * 2).map(|i| if i % 3 == 1 { 9 } else { (i % e) as u32 }).collect();
        let xv: Vec<f32> = (0..t * 2 * k).map(|_| r.uniform(-1.0, 1.0)).collect();
        let mut res = vec![];
        for d in [Device::Gpu, Device::Cpu] {
            let (w, _) = experts(fmt, &raw, e, n, k, d);
            let x = Array::from_slice(&xv, &[t, 2, k], d).unwrap().astype(Dtype::BF16);
            let b = x.try_gather_gguf_matmul(&Array::from_indices(&idx, &[t, 2], d).unwrap(), &w).unwrap().to_bits().unwrap();
            for (row, &ex) in idx.iter().enumerate() {
                let nan = b[row * n..(row + 1) * n].iter().all(|&v| v == 0x7fc0);
                assert_eq!(nan, ex as usize >= e, "row {row} (expert {ex})");
            }
            res.push(b);
        }
        assert_eq!(res[0], res[1], "GPU != CPU");
    }
}

/// x's gradient: the gathered dense matmul over the dequantised experts (g's dtype),
/// transposed: the same graph `gguf_matmul`'s VJP builds per expert.
#[test]
fn gathered_gguf_matmul_vjp_is_the_dequantised_transpose() {
    let mut r = Rng::new(0x6e03);
    let (fmt, e, n, k, t, s) = (GgufFormat::Q8_0, 3, 48, 64, 5, 2);
    let raw = blocks(fmt, &mut r, e * n * k / 32);
    let xv: Vec<f32> = (0..t * s * k).map(|_| r.uniform(-1.0, 1.0)).collect();
    let idx: Vec<u32> = (0..t * s).map(|i| (i % e) as u32).collect();
    let mut res = vec![];
    for d in [Device::Gpu, Device::Cpu] {
        let (w, _) = experts(fmt, &raw, e, n, k, d);
        let x = Array::from_slice(&xv, &[t, s, k], d).unwrap();
        let ix = Array::from_indices(&idx, &[t, s], d).unwrap();
        let ones = Array::scalar(1.0, d).unwrap().broadcast_to(&[t, s, n]).contiguous();
        let (_, grads) = rustmlx::grad::vjp(|v| Ok(vec![v[0].try_gather_gguf_matmul(&ix, &w)?]), std::slice::from_ref(&x), std::slice::from_ref(&ones)).unwrap();
        let want = ones.try_gather_matmul(&ix, &w.dequantize(Dtype::F32).transpose(&[0, 2, 1])).unwrap();
        assert_eq!(grads[0].to_bits().unwrap(), want.to_bits().unwrap(), "{d:?}");
        res.push(grads[0].to_bits().unwrap());
    }
    assert_eq!(res[0], res[1]);
}

#[test]
fn gathered_gguf_matmul_refuses_bad_shapes() {
    let mut r = Rng::new(0x6e04);
    let raw = blocks(GgufFormat::Q8_0, &mut r, 2 * 32 * 64 / 32);
    let w2 = GgufWeight::from_blocks(&raw, GgufFormat::Q8_0, &[64, 64], Device::Cpu).unwrap();
    let w3 = GgufWeight::from_blocks(&raw, GgufFormat::Q8_0, &[2, 32, 64], Device::Cpu).unwrap();
    let x = Array::from_slice(&vec![0.5f32; 2 * 64], &[1, 2, 64], Device::Cpu).unwrap();
    let ix = Array::from_indices(&[0, 1], &[1, 2], Device::Cpu).unwrap();
    assert!(x.try_gather_gguf_matmul(&ix, &w2).is_err(), "a 2-D weight is not packed experts");
    let bad_k = Array::from_slice(&vec![0.5f32; 2 * 32], &[1, 2, 32], Device::Cpu).unwrap();
    assert!(bad_k.try_gather_gguf_matmul(&ix, &w3).is_err(), "K mismatch");
    let on_gpu = w3.on(Device::Gpu);
    assert!(x.try_gather_gguf_matmul(&ix, &on_gpu).is_err(), "device mismatch");
    assert_eq!(x.try_gather_gguf_matmul(&ix, &w3).unwrap().shape(), &[1, 2, 32]);
}

/// Large tensors are repacked in row chunks on several threads (packed experts): the planes
/// equal one whole-tensor `reference::gguf::repack`, uneven last chunk included.
#[test]
fn chunked_repack_equals_whole_repack() {
    let mut r = Rng::new(0x6e05);
    for (fmt, n, k) in [(GgufFormat::Q8_0, 4099, 2048), (GgufFormat::Q6K, 2063, 8192), (GgufFormat::Q4K, 4099, 4096), (GgufFormat::Q5K, 4099, 4096)] {
        let raw = blocks(fmt, &mut r, n * k / fmt.block_elems());
        assert!(raw.len() > 8 << 20, "{fmt:?}: not past the chunk size");
        let w = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Cpu).unwrap();
        let p = reference::gguf::repack(fmt, &raw, n, k).unwrap();
        let (qs, meta) = w.planes();
        assert_eq!(qs.to_bits().unwrap(), p.qs, "{fmt:?} qs");
        if fmt.interleaved() {
            assert!(p.meta.is_empty(), "{fmt:?}: no meta plane");
            assert_eq!(meta.to_bits().unwrap(), p.qs, "{fmt:?}: meta is the qs array");
        } else {
            assert_eq!(meta.to_bits().unwrap(), p.meta, "{fmt:?} meta");
        }
    }
}
