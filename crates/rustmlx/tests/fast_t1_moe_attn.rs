//! Tier T1 batched MoE (`simdgroup_matrix`) and attention tests (`ExecMode::Fast`).

use rustmlx::gguf::GgmlType;
use rustmlx::{Array, AttnMask, Device, Dtype, GgufFormat, GgufWeight};

fn check_close(got: &[f32], want: &[f32], abs_tol: f32, rel_tol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        if w.is_nan() {
            assert!(g.is_nan(), "{label}[{i}]: expected NaN, got {g}");
            continue;
        }
        assert!(g.is_finite(), "{label}[{i}]: non-finite got={g}");
        let diff = (g - w).abs();
        assert!(
            diff <= abs_tol + rel_tol * w.abs(),
            "{label}[{i}]: got={g} want={w} diff={diff} (abs_tol={abs_tol} rel_tol={rel_tol})"
        );
    }
}

#[test]
fn t1_moe_gguf_simdgroup_matrix_matches_t2_exact() {
    // Test both small (BM=32: rows <= E * 32) and big (BM=64: rows > E * 32) bucketed schedules,
    // plus out-of-bounds expert index -> NaN row.
    let (e, n, k, slots) = (4usize, 71usize, 256usize, 2usize);
    let w_f32: Vec<f32> = (0..e * n * k).map(|i| ((i as f32) * 0.137).sin() * 0.7).collect();

    for (fmt, ty) in [
        (GgufFormat::Q8_0, GgmlType::Q8_0),
        (GgufFormat::Q4K, GgmlType::Q4_K),
        (GgufFormat::Q6K, GgmlType::Q6_K),
    ] {
        let raw = rustmlx::gguf_quantize::encode(ty, &w_f32, k, 1, None).unwrap();
        let wg = GgufWeight::from_blocks(&raw, fmt, &[e, n, k], Device::Gpu).unwrap();

        for (t, dt, abs_tol, rel_tol) in [
            (8usize, Dtype::F32, 1e-2, 5e-3),   // rows = 16 (MTP verify hybrid len < 4 + len >= 4!)
            (24usize, Dtype::F32, 1e-2, 5e-3),  // rows = 48 (small BM=32, > QMV_MAX_ROWS=32)
            (96usize, Dtype::F32, 1e-2, 5e-3),  // rows = 192 (big BM=64, > 4*32=128)
            (24usize, Dtype::F16, 1e-2, 5e-3),
            (24usize, Dtype::BF16, 3e-2, 2.5e-2),
        ] {
            let x_vals: Vec<f32> = (0..t * slots * k).map(|i| ((i as f32) * 0.053).cos() * 0.5).collect();
            let mut idx_vals: Vec<u32> = (0..t * slots).map(|i| ((i * 7 + 3) % e) as u32).collect();
            // Inject one out-of-bounds expert index to verify NaN handling
            idx_vals[5] = e as u32 + 1;

            let x = Array::from_slice(&x_vals, &[t, slots, k], Device::Gpu)
                .unwrap()
                .try_astype(dt)
                .unwrap();
            let idx = Array::from_indices(&idx_vals, &[t, slots], Device::Gpu).unwrap();

            let fast = x
                .try_fast_gather_gguf_matmul(&idx, &wg)
                .unwrap()
                .try_astype(Dtype::F32)
                .unwrap()
                .to_vec()
                .unwrap();
            let exact = x
                .try_gather_gguf_matmul(&idx, &wg)
                .unwrap()
                .try_astype(Dtype::F32)
                .unwrap()
                .to_vec()
                .unwrap();
            check_close(&fast, &exact, abs_tol, rel_tol, &format!("MoE GGUF {fmt:?} {dt:?} T={t}"));
        }
    }
}

#[test]
fn t1_moe_dense_simdgroup_matrix_matches_t2_exact_and_refuses_autodiff() {
    let (e, n, k, slots, t) = (4usize, 71usize, 96usize, 2usize, 80usize); // rows=160 -> BM=64
    let w_vals: Vec<f32> = (0..e * n * k).map(|i| ((i as f32) * 0.113).sin() * 0.4).collect();
    let x_vals: Vec<f32> = (0..t * slots * k).map(|i| ((i as f32) * 0.071).cos() * 0.4).collect();
    let idx_vals: Vec<u32> = (0..t * slots).map(|i| ((i * 5 + 1) % e) as u32).collect();

    let idx = Array::from_indices(&idx_vals, &[t, slots], Device::Gpu).unwrap();

    for (dt, abs_tol, rel_tol) in [
        (Dtype::F32, 1e-2, 5e-3),
        (Dtype::F16, 1e-2, 5e-3),
        (Dtype::BF16, 3e-2, 2.5e-2),
    ] {
        let w = Array::from_slice(&w_vals, &[e, n, k], Device::Gpu)
            .unwrap()
            .try_astype(dt)
            .unwrap();
        let x = Array::from_slice(&x_vals, &[t, slots, k], Device::Gpu)
            .unwrap()
            .try_astype(dt)
            .unwrap();

        let fast = x
            .try_fast_gather_matmul(&idx, &w)
            .unwrap()
            .try_astype(Dtype::F32)
            .unwrap()
            .to_vec()
            .unwrap();
        let exact = x
            .try_gather_matmul(&idx, &w)
            .unwrap()
            .try_astype(Dtype::F32)
            .unwrap()
            .to_vec()
            .unwrap();
        check_close(&fast, &exact, abs_tol, rel_tol, &format!("MoE Dense {dt:?} T={t}"));
    }

    // Autodiff refusal
    let w = Array::from_slice(&w_vals, &[e, n, k], Device::Gpu).unwrap();
    let x = Array::from_slice(&x_vals, &[t, slots, k], Device::Gpu).unwrap();
    let err = rustmlx::grad::value_and_grad(
        |xs| xs[0].try_fast_gather_matmul(&idx, &xs[1])?.try_sum(-1)?.try_sum(-1)?.try_sum(-1),
        &[x, w],
    );
    assert!(err.is_err(), "FastGatherMatmul must reject autodiff");
}

#[test]
fn t1_flash_attention_simdgroup_matrix_matches_exact_across_dims_masks_and_gqa() {
    let (b, h, hkv) = (2usize, 8usize, 2usize);
    let cases = [
        (64usize, 33usize, 33usize, AttnMask::Causal { offset: 0, window: 0 }),
        (128usize, 65usize, 97usize, AttnMask::Causal { offset: 32, window: 0 }),
        (128usize, 48usize, 80usize, AttnMask::Causal { offset: 32, window: 24 }),
        (256usize, 35usize, 67usize, AttnMask::Causal { offset: 32, window: 0 }),
        (512usize, 35usize, 67usize, AttnMask::Causal { offset: 32, window: 0 }),
        (512usize, 1usize, 1024usize, AttnMask::Causal { offset: 1023, window: 0 }), // Split-K decode P.V!
        (64usize, 20usize, 45usize, AttnMask::None),
    ];

    for (d, tq, tk, mask) in cases {
        let scale = (d as f32).recip().sqrt();
        let q_vals: Vec<f32> = (0..b * h * tq * d).map(|i| ((i as f32) * 0.037).sin() * 0.7).collect();
        let k_vals: Vec<f32> = (0..b * hkv * tk * d).map(|i| ((i as f32) * 0.053 + 0.2).cos() * 0.7).collect();
        let v_vals: Vec<f32> = (0..b * hkv * tk * d).map(|i| ((i as f32) * 0.071 - 0.1).sin() * 0.7).collect();

        for (q_dt, kv_dt, abs_tol, rel_tol) in [
            (Dtype::F32, Dtype::F32, 3e-3, 3e-3),
            (Dtype::F16, Dtype::F16, 4e-3, 4e-3),
            (Dtype::BF16, Dtype::BF16, 2e-2, 2e-2),
            (Dtype::F32, Dtype::F16, 4e-3, 4e-3),
        ] {
            let q = Array::from_slice(&q_vals, &[b, h, tq, d], Device::Gpu).unwrap().try_astype(q_dt).unwrap();
            let k = Array::from_slice(&k_vals, &[b, hkv, tk, d], Device::Gpu).unwrap().try_astype(kv_dt).unwrap();
            let v = Array::from_slice(&v_vals, &[b, hkv, tk, d], Device::Gpu).unwrap().try_astype(kv_dt).unwrap();

            let fast = Array::try_fast_flash_attention(&q, &k, &v, scale, mask)
                .unwrap()
                .try_astype(Dtype::F32)
                .unwrap()
                .to_vec()
                .unwrap();
            let exact = Array::try_attention(&q, &k, &v, scale, mask)
                .unwrap()
                .try_astype(Dtype::F32)
                .unwrap()
                .to_vec()
                .unwrap();
            check_close(
                &fast,
                &exact,
                abs_tol,
                rel_tol,
                &format!("T1 Flash D={d} Tq={tq} Tk={tk} mask={mask:?} {q_dt:?}/{kv_dt:?}"),
            );
        }
    }

    // Autodiff refusal on FastFlashAttention
    let q = Array::from_slice(&vec![0.1f32; 16 * 64], &[1, 1, 16, 64], Device::Gpu).unwrap();
    let k = Array::from_slice(&vec![0.1f32; 16 * 64], &[1, 1, 16, 64], Device::Gpu).unwrap();
    let v = Array::from_slice(&vec![0.1f32; 16 * 64], &[1, 1, 16, 64], Device::Gpu).unwrap();
    let err = rustmlx::grad::value_and_grad(
        |xs| {
            Array::try_fast_flash_attention(&xs[0], &xs[1], &xs[2], 0.125, AttnMask::None)?
                .try_sum(-1)?
                .try_sum(-1)?
                .try_sum(-1)?
                .try_sum(-1)
        },
        &[q, k, v],
    );
    assert!(err.is_err(), "FastFlashAttention must reject autodiff");
}

#[test]
fn t1_flash_attention_alpha_underflow_and_nonzero_q_offset_regression() {
    // 1. Score jump forcing alpha -> 0.0f between block 0 (keys 0..32) and block 1 (keys 32..64):
    //    block 0 has V = -10.0, block 1 has huge Q.K and V = +3.0; output must be +3.0, not -7.0.
    let (tq, tk, d) = (32usize, 64usize, 64usize);
    let q_vals = vec![1.0f32; tq * d];
    let mut k_vals = vec![0.0f32; tk * d];
    let mut v_vals = vec![0.0f32; tk * d];
    for pos in 0..32 {
        for c in 0..d {
            k_vals[pos * d + c] = 0.0;
            v_vals[pos * d + c] = -10.0;
        }
    }
    for pos in 32..64 {
        for c in 0..d {
            k_vals[pos * d + c] = 5.0; // dot = 320, scaled by 0.5 -> 160 -> exp(-160) == 0.0f
            v_vals[pos * d + c] = 3.0;
        }
    }
    let q = Array::from_slice(&q_vals, &[1, 1, tq, d], Device::Gpu).unwrap();
    let k = Array::from_slice(&k_vals, &[1, 1, tk, d], Device::Gpu).unwrap();
    let v = Array::from_slice(&v_vals, &[1, 1, tk, d], Device::Gpu).unwrap();
    let fast = Array::try_fast_flash_attention(&q, &k, &v, 0.5, AttnMask::None).unwrap().to_vec().unwrap();
    let exact = Array::try_attention(&q, &k, &v, 0.5, AttnMask::None).unwrap().to_vec().unwrap();
    check_close(&fast, &exact, 1e-2, 1e-2, "T1 Flash alpha-underflow regression");

    // 2. Non-zero q.offset() sliced view (still contiguous): batch index 1 of [2, 2, 32, 64]
    let q_full_vals: Vec<f32> = (0..2 * 2 * 32 * 64).map(|i| ((i as f32) * 0.031).sin() * 0.6).collect();
    let k_vals2: Vec<f32> = (0..2 * 32 * 64).map(|i| ((i as f32) * 0.047).cos() * 0.6).collect();
    let v_vals2: Vec<f32> = (0..2 * 32 * 64).map(|i| ((i as f32) * 0.061).sin() * 0.6).collect();
    let q_full = Array::from_slice(&q_full_vals, &[2, 2, 32, 64], Device::Gpu).unwrap();
    let q_sliced = q_full.try_slice(0, 1, 2).unwrap();
    assert!(q_sliced.offset() > 0, "sliced Q must have non-zero offset");
    let k2 = Array::from_slice(&k_vals2, &[1, 2, 32, 64], Device::Gpu).unwrap();
    let v2 = Array::from_slice(&v_vals2, &[1, 2, 32, 64], Device::Gpu).unwrap();
    let fast2 = Array::try_fast_flash_attention(&q_sliced, &k2, &v2, 0.125, AttnMask::Causal { offset: 0, window: 0 })
        .unwrap()
        .to_vec()
        .unwrap();
    let exact2 = Array::try_attention(&q_sliced, &k2, &v2, 0.125, AttnMask::Causal { offset: 0, window: 0 })
        .unwrap()
        .to_vec()
        .unwrap();
    check_close(&fast2, &exact2, 3e-3, 3e-3, "T1 Flash non-zero q.offset() regression");
}
