//! Numerical parity and edge-shape tests for Tier T1 dense `simdgroup_matrix` GEMM (`Prim::FastMatmul`).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use rustmlx::{Array, Device, Dtype};

fn deterministic_vals(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = ((s >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
            (2.0 * u - 1.0) * scale
        })
        .collect()
}

fn check_close(got: &[f32], want: &[f32], abs_tol: f32, rel_tol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(g.is_finite(), "{label}[{i}]: non-finite got={g} (want={w})");
        let diff = (g - w).abs();
        let rel = diff / w.abs().max(1e-3);
        max_abs = max_abs.max(diff);
        max_rel = max_rel.max(rel);
        assert!(
            diff <= abs_tol + rel_tol * w.abs(),
            "{label}[{i}]: got={g} want={w} diff={diff} (abs_tol={abs_tol}, rel_tol={rel_tol})"
        );
    }
    let _ = (max_abs, max_rel);
}

#[test]
fn t1_dense_simdgroup_matrix_matches_t2_exact_across_dtypes_and_edge_shapes() {
    let shapes = [
        (1, 1, 16, 16),
        (1, 7, 13, 17),
        (1, 8, 8, 8),
        (1, 9, 70, 33),
        (1, 16, 64, 64),
        (1, 31, 65, 129),
        (1, 32, 64, 128),
        (1, 64, 64, 64),
        (1, 65, 130, 257),
        (2, 33, 71, 96),
        (3, 17, 19, 48),
    ];

    for (dt, abs_tol, rel_tol) in [
        (Dtype::F32, 1e-4, 2e-4),
        (Dtype::F16, 5e-3, 5e-3),
        (Dtype::BF16, 2e-2, 2e-2),
    ] {
        for &(b, m, n, k) in &shapes {
            let a_vals = deterministic_vals(b * m * k, (m * 31 + n * 17 + k) as u64, 0.25);
            let b_vals = deterministic_vals(b * n * k, (m * 13 + n * 29 + k + 7) as u64, 0.25);
            let a_shape = if b == 1 { vec![m, k] } else { vec![b, m, k] };
            let b_shape = if b == 1 { vec![n, k] } else { vec![b, n, k] };

            let a_gpu = Array::from_slice(&a_vals, &a_shape, Device::Gpu)
                .unwrap()
                .try_astype(dt)
                .unwrap();
            let w_gpu = Array::from_slice(&b_vals, &b_shape, Device::Gpu)
                .unwrap()
                .try_astype(dt)
                .unwrap();
            let b_t = if b == 1 { w_gpu.try_t().unwrap() } else { w_gpu.try_transpose(&[0, 2, 1]).unwrap() };

            // Standard same-dtype output
            let fast = a_gpu.try_fast_matmul(&b_t).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let exact = a_gpu.try_matmul(&b_t).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            check_close(&fast, &exact, abs_tol, rel_tol, &format!("{dt:?} B={b} M={m} N={n} K={k} (transposed B)"));

            // Contiguous B (row-major [K, N])
            let b_contig = b_t.try_contiguous().unwrap();
            let fast_c = a_gpu.try_fast_matmul(&b_contig).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            check_close(&fast_c, &exact, abs_tol, rel_tol, &format!("{dt:?} B={b} M={m} N={n} K={k} (contig B)"));

            // Mixed-output `(T_w, T_w) -> F32` (`--f32-residual`)
            if dt != Dtype::F32 {
                let fast_f32 = a_gpu.try_fast_matmul_f32(&b_t).unwrap().to_vec().unwrap();
                let exact_f32 = a_gpu.try_matmul_f32(&b_t).unwrap().to_vec().unwrap();
                check_close(&fast_f32, &exact_f32, abs_tol, rel_tol, &format!("{dt:?}->F32 B={b} M={m} N={n} K={k}"));
            }
        }
    }
}

#[test]
fn t1_dense_autodiff_is_rejected_and_t2_remains_bit_exact() {
    let a = Array::from_slice(&deterministic_vals(16 * 32, 1, 0.2), &[16, 32], Device::Gpu).unwrap();
    let b = Array::from_slice(&deterministic_vals(32 * 16, 2, 0.2), &[32, 16], Device::Gpu).unwrap();
    // FastMatmul must refuse autodiff
    let err = rustmlx::grad::value_and_grad(|xs| xs[0].try_fast_matmul(&xs[1])?.try_sum(-1)?.try_sum(-1), &[a.clone(), b.clone()]);
    assert!(err.is_err(), "autodiff must refuse Prim::FastMatmul");

    // T2 Exact matmul remains 0-ULP GPU == CPU
    let g_bits = a.try_matmul(&b).unwrap().to_bits().unwrap();
    let c_bits = a.on(Device::Cpu).try_matmul(&b.on(Device::Cpu)).unwrap().to_bits().unwrap();
    assert_eq!(g_bits, c_bits, "T2 matmul must remain 0-ULP bit-exact");
}
