#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! The fused Fast decode ops (`FastNormAddNorm`, `FastFlashDecodeGated`) are decided when they are built: on a device
//! without the capabilities they need (simulated with `force_no_fast_fusion`, the only test in this process) and above the
//! row cap, the builders compose the unfused ops, which still apply the norms and the gate.

use rustmlx::{Array, AttnMask, BinaryOp, Device, Dtype};

fn count(a: &Array, name: &str) -> usize {
    rustmlx::graph_stats(&[a]).into_iter().find(|(n, _)| n == name).map_or(0, |(_, c)| c)
}

fn arr(len: usize, lo: f32, hi: f32, r: &mut reference::rng::Rng, dt: Dtype) -> Array {
    let v: Vec<f32> = (0..len).map(|_| r.uniform(lo, hi)).collect();
    Array::from_slice(&v, &[len], Device::Gpu).unwrap().try_astype(dt).unwrap()
}

#[test]
fn fused_decode_ops_fall_back_to_the_unfused_ops_without_the_capabilities() {
    let mut r = reference::rng::Rng::new(0xca95);
    let n = 128usize;
    let pair = |rows: usize, dt: Dtype, w_dt: Dtype, r: &mut reference::rng::Rng| {
        let yo = arr(rows * n, -2.0, 2.0, r, dt).try_reshape(&[rows, n]).unwrap();
        let x = arr(rows * n, -4.0, 4.0, r, dt).try_reshape(&[rows, n]).unwrap();
        let (w1, w2) = (arr(n, 0.5, 1.5, r, w_dt), arr(n, 0.5, 1.5, r, w_dt));
        let (s, h) = yo.try_fast_norm_add_norm(&w1, &x, &w2, 1e-8, 1e-5).unwrap();
        // the separate ops, as RmsNorm::forward runs them
        let norm = |a: &Array, w: &Array, e: f32| if w.dtype() == dt { a.try_rms_norm(w, e).unwrap() } else { a.try_astype(w.dtype()).unwrap().try_rms_norm(w, e).unwrap().try_astype(dt).unwrap() };
        let s_ref = x.try_binary(&norm(&yo, &w1, 1e-8), BinaryOp::Add).unwrap();
        let h_ref = norm(&s_ref, &w2, 1e-5);
        (s, h, s_ref, h_ref)
    };
    // the row cap, on a capable device: 16 rows fuse, 17 compose
    for (rows, fused) in [(16usize, 1usize), (17, 0)] {
        let (s, h, ..) = pair(rows, Dtype::BF16, Dtype::F32, &mut r);
        assert_eq!((count(&s, "FastNormAddNorm"), count(&h, "FastNormAddNorm")), (fused, fused), "{rows} rows");
    }
    let gated = |d: usize, tq: usize, dt: Dtype, r: &mut reference::rng::Rng| {
        let (h, hkv, tk) = (4usize, 2usize, 37usize);
        let q = arr(h * tq * d, -1.0, 1.0, r, dt).try_reshape(&[1, h, tq, d]).unwrap();
        let k = arr(hkv * tk * d, -1.0, 1.0, r, dt).try_reshape(&[1, hkv, tk, d]).unwrap();
        let v = arr(hkv * tk * d, -1.0, 1.0, r, dt).try_reshape(&[1, hkv, tk, d]).unwrap();
        let gate = arr(tq * h * d, -6.0, 6.0, r, dt).try_reshape(&[1, tq, h * d]).unwrap();
        let mask = AttnMask::Causal { offset: (tk - tq) as u32, window: 0 };
        let got = Array::try_fast_flash_decode_gated(&q, &k, &v, &gate, 0.125, mask).unwrap();
        let o = Array::try_attention(&q, &k, &v, 0.125, mask).unwrap().try_transpose(&[0, 2, 1, 3]).unwrap().try_reshape(&[1, tq, h * d]).unwrap();
        let want: Vec<f32> = o.try_astype(Dtype::F32).unwrap().to_vec().unwrap().iter().zip(gate.try_astype(Dtype::F32).unwrap().to_vec().unwrap()).map(|(o, g)| o / (1.0 + (-g).exp())).collect();
        (got, want)
    };
    let (g, _) = gated(64, 1, Dtype::BF16, &mut r);
    assert_eq!(count(&g, "FastFlashDecodeGated"), 1, "a capable device folds the gate");

    rustmlx::force_no_fast_fusion(true);
    for (w_dt, dt) in [(Dtype::F32, Dtype::BF16), (Dtype::F16, Dtype::F16), (Dtype::F32, Dtype::F32)] {
        let (s, h, s_ref, h_ref) = pair(1, dt, w_dt, &mut r);
        assert_eq!((count(&s, "FastNormAddNorm"), count(&h, "FastNormAddNorm")), (0, 0), "no capability: separate ops");
        assert_eq!(s.to_bits().unwrap(), s_ref.to_bits().unwrap(), "{dt:?} add");
        assert_eq!(h.to_bits().unwrap(), h_ref.to_bits().unwrap(), "{dt:?} norm");
    }
    for dt in [Dtype::F32, Dtype::BF16] {
        let (got, want) = gated(64, 1, dt, &mut r);
        assert_eq!(count(&got, "FastFlashDecodeGated"), 0, "no capability: unfused");
        let have = got.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
        let tol = if dt == Dtype::F32 { 3e-3 } else { 3e-2 };
        for (i, (a, b)) in have.iter().zip(&want).enumerate() {
            assert!((a - b).abs() <= tol * (b.abs() + 0.05), "{dt:?} [{i}]: {a} vs {b} (the gate must be applied)");
        }
    }
    rustmlx::force_no_fast_fusion(false);
}
