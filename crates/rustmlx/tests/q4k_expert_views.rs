#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! A fused `ffn_gate_up_exps` stack `[E, 2I, K]` of Q4_K split into its gate and up weights with
//! `GgufWeight::try_split_expert_rows` views the stack's storage in place (an expert stride in the gathered
//! kernels, no copy). Every consumer gives bit for bit what the separately built gate and up weights give:
//! the gathered matmul (decode, bucketed and prefill row counts, both tiers), the fused SwiGLU, dequantisation
//! (planes copied once), the transposed product of the autodiff, a move to the CPU stream.

use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::{Array, Device, GgufFormat, GgufWeight};

fn blocks(r: &mut Rng, n_blocks: usize) -> Vec<u8> {
    let mut raw = Vec::with_capacity(n_blocks * 144);
    for _ in 0..n_blocks {
        let mut b: Vec<u8> = (0..144).map(|_| r.next_u32() as u8).collect();
        for o in [0usize, 2] {
            let h = ((r.next_u32() & 1) << 15) as u16 | ((6 + r.next_u32() % 6) << 10) as u16 | (r.next_u32() & 0x3ff) as u16;
            b[o..o + 2].copy_from_slice(&h.to_le_bytes());
        }
        raw.extend(b);
    }
    raw
}

/// `(fused [E, 2I, K], gate [E, I, K], up [E, I, K])` of the same random experts.
fn stacks(r: &mut Rng, e: usize, im: usize, k: usize, d: Device) -> (GgufWeight, GgufWeight, GgufWeight) {
    let row = k / 256 * 144;
    let (g_raw, u_raw) = (blocks(r, e * im * k / 256), blocks(r, e * im * k / 256));
    let mut fused = Vec::new();
    for ex in 0..e {
        fused.extend_from_slice(&g_raw[ex * im * row..(ex + 1) * im * row]);
        fused.extend_from_slice(&u_raw[ex * im * row..(ex + 1) * im * row]);
    }
    let f = GgufWeight::from_blocks(&fused, GgufFormat::Q4K, &[e, 2 * im, k], d).unwrap();
    let g = GgufWeight::from_blocks(&g_raw, GgufFormat::Q4K, &[e, im, k], d).unwrap();
    let u = GgufWeight::from_blocks(&u_raw, GgufFormat::Q4K, &[e, im, k], d).unwrap();
    (f, g, u)
}

fn bits(a: &Array) -> Vec<u32> {
    a.to_bits().unwrap()
}

#[test]
fn split_expert_views_equal_separate_weights_on_every_consumer() {
    let mut r = Rng::new(0x5ce1);
    let (e, im, k) = (4usize, 40usize, 512usize);
    for d in [Device::Gpu, Device::Cpu] {
        let (fused, g, u) = stacks(&mut r, e, im, k, d);
        let v = fused.try_split_expert_rows(&[im, im]).unwrap();
        let (vg, vu) = (&v[0], &v[1]);
        assert_eq!((vg.shape(), vu.shape()), (&[e, im, k][..], &[e, im, k][..]));
        // no copy: a view is the stack's own storage (the planes of a fused weight and of its halves are one array)
        let (fq, gq) = (fused.distinct_planes()[0], vg.distinct_planes()[0]);
        assert_eq!((gq.shape(), gq.offset()), (fq.shape(), fq.offset()));
        assert_eq!(vu.distinct_planes().len(), 1);
        // the planes of a view are its rows, copied
        for (view, sep) in [(vg, &g), (vu, &u)] {
            assert_eq!(bits(view.try_planes().unwrap().0), bits(sep.planes().0), "{d:?}: planes");
            for dt in [Dtype::F32, Dtype::BF16] {
                assert_eq!(bits(&view.try_dequantize(dt).unwrap()), bits(&sep.try_dequantize(dt).unwrap()), "{d:?}: dequantize {dt:?}");
            }
        }
        for (t, s) in [(1usize, 2usize), (3, 4), (10, 4), (2, 1)] {
            let xv: Vec<f32> = (0..t * s * k).map(|_| r.uniform(-1.0, 1.0)).collect();
            let ids: Vec<u32> = (0..t * s).map(|i| ((i * 3 + i / 2) % (e + 1)) as u32).collect(); // includes the out-of-range expert e
            let ix = Array::from_indices(&ids, &[t, s], d).unwrap();
            for dt in [Dtype::F32, Dtype::BF16] {
                let x = Array::from_slice(&xv, &[t, s, k], d).unwrap().astype(dt);
                for (view, sep, name) in [(vg, &g, "gate"), (vu, &u, "up")] {
                    assert_eq!(bits(&x.try_gather_gguf_matmul(&ix, view).unwrap()), bits(&x.try_gather_gguf_matmul(&ix, sep).unwrap()), "{d:?} {name} {t}x{s} {dt:?}");
                }
                assert_eq!(bits(&x.try_gather_gguf_swiglu(&ix, vg, vu).unwrap()), bits(&x.try_gather_gguf_swiglu(&ix, &g, &u).unwrap()), "{d:?} swiglu {t}x{s} {dt:?}");
                if d == Device::Gpu {
                    assert_eq!(bits(&x.try_fast_gather_gguf_matmul(&ix, vu).unwrap()), bits(&x.try_fast_gather_gguf_matmul(&ix, &u).unwrap()), "fast up {t}x{s} {dt:?}");
                    assert_eq!(bits(&x.try_fast_gather_gguf_swiglu(&ix, vg, vu).unwrap()), bits(&x.try_fast_gather_gguf_swiglu(&ix, &g, &u).unwrap()), "fast swiglu {t}x{s} {dt:?}");
                }
            }
        }
        // the transposed product of the autodiff (dx = dy @ W of the gathered experts)
        let xv: Vec<f32> = (0..3 * 2 * k).map(|_| r.uniform(-1.0, 1.0)).collect();
        let ix = Array::from_indices(&[0u32, 3, 1, 3, 2, 0], &[3, 2], d).unwrap();
        let gv: Vec<f32> = (0..3 * 2 * im).map(|_| r.uniform(-1.0, 1.0)).collect();
        let grads = |w: &GgufWeight| {
            let (w, ix) = (w.clone(), ix.clone());
            let x = Array::from_slice(&xv, &[3, 2, k], d).unwrap();
            let gy = Array::from_slice(&gv, &[3, 2, im], d).unwrap();
            let (_, dx) = rustmlx::grad::vjp(move |p| Ok(vec![p[0].try_gather_gguf_matmul(&ix, &w)?]), &[x], &[gy]).unwrap();
            bits(&dx[0])
        };
        assert_eq!(grads(vu), grads(&u), "{d:?}: dx");
        // a move to the other stream keeps the view
        let other = if d == Device::Gpu { Device::Cpu } else { Device::Gpu };
        let moved = vg.on(other);
        assert_eq!(bits(&moved.try_dequantize(Dtype::F32).unwrap()), bits(&g.try_dequantize(Dtype::F32).unwrap()), "{d:?}: on({other:?})");
    }
}

#[test]
fn split_expert_rows_refuses_what_it_cannot_view() {
    let mut r = Rng::new(7);
    let (fused, ..) = stacks(&mut r, 2, 8, 256, Device::Gpu);
    assert!(fused.try_split_expert_rows(&[8, 7]).is_err(), "sizes must add up to N");
    assert!(fused.try_split_expert_rows(&[16, 0]).is_err(), "no empty part");
    let v = fused.try_split_expert_rows(&[8, 8]).unwrap();
    assert!(v[0].try_split_expert_rows(&[4, 4]).is_err(), "a view is not split again");
    let two_d = GgufWeight::from_blocks(&blocks(&mut r, 4), GgufFormat::Q4K, &[4, 256], Device::Gpu).unwrap();
    assert!(two_d.try_split_expert_rows(&[2, 2]).is_err(), "only a [E, N, K] stack");
    let q8 = GgufWeight::from_blocks(&vec![0u8; 2 * 16 * 34], GgufFormat::Q8_0, &[2, 16, 32], Device::Gpu).unwrap();
    assert!(q8.try_split_expert_rows(&[8, 8]).is_err(), "a planar format has no row ranges to view");
}

/// The fused gate/up kernels take one expert stride: a split view (stride 2I) paired with a contiguous weight
/// (stride I), in either order, must not be read with the other's stride (they fall back to two gathered matmuls).
#[test]
fn a_split_view_paired_with_a_contiguous_weight_is_not_fused() {
    let mut r = Rng::new(0x77);
    let (e, im, k) = (4usize, 16usize, 256usize);
    for d in [Device::Gpu, Device::Cpu] {
        let (fused, g, u) = stacks(&mut r, e, im, k, d);
        let v = fused.try_split_expert_rows(&[im, im]).unwrap();
        for (t, s) in [(1usize, 2usize), (10, 4)] {
            let xv: Vec<f32> = (0..t * s * k).map(|_| r.uniform(-1.0, 1.0)).collect();
            let ids: Vec<u32> = (0..t * s).map(|i| ((i * 3 + 1) % e) as u32).collect();
            let ix = Array::from_indices(&ids, &[t, s], d).unwrap();
            let x = Array::from_slice(&xv, &[t, s, k], d).unwrap();
            let want = bits(&x.try_gather_gguf_swiglu(&ix, &g, &u).unwrap());
            assert_eq!(bits(&x.try_gather_gguf_swiglu(&ix, &v[0], &u).unwrap()), want, "{d:?} view gate, contiguous up, {t}x{s}");
            assert_eq!(bits(&x.try_gather_gguf_swiglu(&ix, &g, &v[1]).unwrap()), want, "{d:?} contiguous gate, view up, {t}x{s}");
            if d == Device::Gpu {
                // not fused: the two fast gathered matmuls, then swiglu
                let fast = bits(&Array::try_swiglu(&x.try_fast_gather_gguf_matmul(&ix, &g).unwrap(), &x.try_fast_gather_gguf_matmul(&ix, &u).unwrap()).unwrap());
                assert_eq!(bits(&x.try_fast_gather_gguf_swiglu(&ix, &v[0], &u).unwrap()), fast, "fast view gate, {t}x{s}");
            }
        }
    }
}

/// A one-row-per-expert view (`I = 1`: the row stride of a size-1 dimension is arbitrary) reads the right rows.
#[test]
fn single_row_expert_views_use_the_expert_stride() {
    let mut r = Rng::new(0x1d);
    let (e, k) = (3usize, 256usize);
    for d in [Device::Gpu, Device::Cpu] {
        let (fused, g, u) = stacks(&mut r, e, 1, k, d);
        let v = fused.try_split_expert_rows(&[1, 1]).unwrap();
        let x = Array::from_slice(&(0..2 * 2 * k).map(|_| r.uniform(-1.0, 1.0)).collect::<Vec<f32>>(), &[2, 2, k], d).unwrap();
        let ix = Array::from_indices(&[0u32, 2, 1, 2], &[2, 2], d).unwrap();
        for (view, sep) in [(&v[0], &g), (&v[1], &u)] {
            assert_eq!(bits(&x.try_gather_gguf_matmul(&ix, view).unwrap()), bits(&x.try_gather_gguf_matmul(&ix, sep).unwrap()), "{d:?}");
        }
    }
}
