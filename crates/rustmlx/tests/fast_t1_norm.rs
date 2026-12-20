#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Tier T1 fused decode norm pair (`Array::try_fast_norm_add_norm`) against the separate exact-tier ops.

use reference::rng::Rng;
use rustmlx::{Array, BinaryOp, Device, Dtype};

#[test]
fn fused_norm_add_norm_matches_the_separate_ops() {
    let mut r = Rng::new(0x4e41);
    for n in [33usize, 128, 1000, 6656] {
        for rows in [1usize, 3, 16] {
            for (dt, rel, wdt) in [(Dtype::F32, 2e-5f32, Dtype::F32), (Dtype::BF16, 1.6e-2, Dtype::BF16), (Dtype::F16, 2e-3, Dtype::F16), (Dtype::BF16, 1.6e-2, Dtype::F32), (Dtype::F16, 2e-3, Dtype::F32)] {
                let mk_as = |len: usize, lo: f32, hi: f32, r: &mut Rng, t: Dtype| -> Array {
                    let v: Vec<f32> = (0..len).map(|_| r.uniform(lo, hi)).collect();
                    Array::from_slice(&v, &[len], Device::Gpu).unwrap().try_astype(t).unwrap()
                };
                let mk = |len: usize, lo: f32, hi: f32, r: &mut Rng| mk_as(len, lo, hi, r, dt);
                let yo = mk(rows * n, -2.0, 2.0, &mut r).try_reshape(&[rows, n]).unwrap();
                let x = mk(rows * n, -4.0, 4.0, &mut r).try_reshape(&[rows, n]).unwrap();
                let (w1, w2) = (mk_as(n, 0.5, 1.5, &mut r, wdt), mk_as(n, 0.5, 1.5, &mut r, wdt));
                // the separate ops as `RmsNorm::forward` runs them: f32 weights on narrower rows norm in f32 and round once
                let norm = |a: &Array, w: &Array, e: f32| -> Array {
                    if w.dtype() == dt { a.try_rms_norm(w, e).unwrap() } else { a.try_astype(w.dtype()).unwrap().try_rms_norm(w, e).unwrap().try_astype(dt).unwrap() }
                };
                let (e1, e2) = (1e-8f32, 1e-5f32);
                let (s, h) = yo.try_fast_norm_add_norm(&w1, &x, &w2, e1, e2).unwrap();
                let s_ref = x.try_binary(&norm(&yo, &w1, e1), BinaryOp::Add).unwrap();
                let h_ref = norm(&s_ref, &w2, e2);
                for (got, want, what) in [(s, s_ref, "sum"), (h, h_ref, "norm")] {
                    let (g, w) = (got.try_astype(Dtype::F32).unwrap().to_vec().unwrap(), want.try_astype(Dtype::F32).unwrap().to_vec().unwrap());
                    let scale = w.iter().fold(0.0f32, |a, v| a.max(v.abs()));
                    let exact = g.iter().zip(&w).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
                    assert!(g.iter().zip(&w).all(|(a, b)| (a - b).abs() <= rel * (b.abs() + 0.05 * scale)), "{what} n {n} rows {rows} {dt:?} w {wdt:?}");
                    // f32: the T1 contract fuses multiply-adds, so low bits differ; narrower dtypes round them away
                    assert!(dt == Dtype::F32 || exact * 10 >= g.len() * 9, "{what} n {n} rows {rows} {dt:?}: only {exact}/{} bit-equal", g.len());
                }
            }
        }
    }
}

#[test]
fn fused_norm_add_norm_refuses_unfusable_inputs() {
    let z = |len: usize, dt: Dtype, d: Device| Array::from_slice(&vec![1.0f32; len], &[len], d).unwrap().try_astype(dt).unwrap();
    let yo = z(8, Dtype::F32, Device::Gpu);
    assert!(yo.try_fast_norm_add_norm(&z(8, Dtype::BF16, Device::Gpu), &yo, &z(8, Dtype::F32, Device::Gpu), 1e-5, 1e-5).is_err(), "weight dtype");
    let yb = z(8, Dtype::BF16, Device::Gpu);
    assert!(yb.try_fast_norm_add_norm(&z(8, Dtype::F16, Device::Gpu), &yb, &z(8, Dtype::F16, Device::Gpu), 1e-5, 1e-5).is_err(), "weight dtype of another half type");
    assert!(yb.try_fast_norm_add_norm(&z(8, Dtype::F32, Device::Gpu), &yb, &z(8, Dtype::BF16, Device::Gpu), 1e-5, 1e-5).is_err(), "mixed weight dtypes");
    assert!(yo.try_fast_norm_add_norm(&z(4, Dtype::F32, Device::Gpu), &yo, &z(8, Dtype::F32, Device::Gpu), 1e-5, 1e-5).is_err(), "weight length");
    // not on the GPU: the separate ops, so the CPU stream still works
    let c = |len: usize| z(len, Dtype::F32, Device::Cpu);
    let (s, h) = c(8).try_fast_norm_add_norm(&c(8), &c(8), &c(8), 1e-5, 1e-5).unwrap();
    assert!(s.to_vec().unwrap().iter().all(|v| v.is_finite()) && h.to_vec().unwrap().iter().all(|v| v.is_finite()));
}
