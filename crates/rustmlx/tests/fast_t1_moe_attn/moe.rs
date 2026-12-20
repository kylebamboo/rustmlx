use super::*;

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
        (GgufFormat::MXFP4, GgmlType::MXFP4),
        (GgufFormat::NVFP4, GgmlType::NVFP4),
        (GgufFormat::PTQ1_0, GgmlType::PTQ1_0),
    ] {
        let raw = rustmlx::gguf_quantize::encode(ty, &w_f32, k, 1, None).unwrap();
        let wg = GgufWeight::from_blocks(&raw, fmt, &[e, n, k], Device::Gpu).unwrap();

        for (t, dt, abs_tol, rel_tol) in [
            (8usize, Dtype::F32, 1e-2, 5e-3),   // rows = 16 (MTP verify hybrid len < 4 + len >= 4!)
            (24usize, Dtype::F32, 1e-2, 5e-3),   // rows = 48 (small BM=32, > QMV_MAX_ROWS=32)
            (96usize, Dtype::F32, 1e-2, 5e-3),   // rows = 192 (small BM=32, <= 4*256)
            (544usize, Dtype::F32, 1e-2, 5e-3),  // rows = 1088 (big BM=64, > 4*256=1024)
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

/// Q4_K, Q5_K, Q6_K and Q4_0 experts (the latter also with an odd block count per row) with random blocks over several super-blocks per row (K = 768: the interleaved
/// block stride is exercised, unlike the one-block quantised rows above), every gathered T1 schedule
/// against the exact tier: decode matvec (rows <= 32), the M = 4..8 K-streaming micro-path, small and big
/// bucketed tiles, and the fused gate/up activations.
#[test]
fn t1_moe_interleaved_rows_match_t2_exact_on_every_schedule() {
    for (fmt, bytes, d_offs, k) in [
        (GgufFormat::Q4K, 144usize, &[0usize, 2][..], 768usize),
        (GgufFormat::Q5K, 176, &[0, 2][..], 768),
        (GgufFormat::Q6K, 210, &[208][..], 768),
        (GgufFormat::Q4_0, 18, &[0][..], 768),
        (GgufFormat::Q4_0, 18, &[0][..], 736),
    ] {
        interleaved_moe(fmt, bytes, d_offs, k);
    }
}

#[allow(clippy::unwrap_used)] // test helper
fn interleaved_moe(fmt: GgufFormat, bytes: usize, d_offs: &[usize], k: usize) {
    let mut r = reference::rng::Rng::new(0x9c31);
    let (e, n, slots) = (5usize, 40usize, 2usize);
    let mut blocks = |count: usize| -> Vec<u8> {
        let mut raw = Vec::with_capacity(count * bytes);
        for _ in 0..count {
            let mut b: Vec<u8> = (0..bytes).map(|_| r.next_u32() as u8).collect();
            for &o in d_offs {
                let h = if fmt == GgufFormat::Q6K { 0x1000u16 } else { 0x2000 } | (r.next_u32() & 0x3ff) as u16; // Q6_K: its int8 scales reach 128
                b[o..o + 2].copy_from_slice(&h.to_le_bytes());
            }
            raw.extend(b);
        }
        raw
    };
    let wg = GgufWeight::from_blocks(&blocks(e * n * k / fmt.block_elems()), fmt, &[e, n, k], Device::Gpu).unwrap();
    let wu = GgufWeight::from_blocks(&blocks(e * n * k / fmt.block_elems()), fmt, &[e, n, k], Device::Gpu).unwrap();
    for (t, slots, dt, abs_tol, rel_tol) in [
        (1usize, 4usize, Dtype::F32, 1e-3, 1e-4), // decode
        (3, slots, Dtype::F32, 1e-3, 1e-4),      // 6 rows: M = 4..8 micro-path
        (8, slots, Dtype::F32, 5e-2, 5e-3),      // 16 rows: half-precision tiles
        (24, slots, Dtype::F32, 5e-2, 5e-3),     // 48 rows: small tiles
        (544, slots, Dtype::F32, 5e-2, 5e-3),    // 1088 rows: big tiles
        (24, slots, Dtype::BF16, 3e-1, 2.5e-2),
    ] {
        let x_vals: Vec<f32> = (0..t * slots * k).map(|_| r.uniform(-0.1, 0.1)).collect();
        let idx_vals: Vec<u32> = (0..t * slots).map(|i| ((i * 7 + 3) % e) as u32).collect();
        let x = Array::from_slice(&x_vals, &[t, slots, k], Device::Gpu).unwrap().try_astype(dt).unwrap();
        let idx = Array::from_indices(&idx_vals, &[t, slots], Device::Gpu).unwrap();
        let f32v = |a: Array| a.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
        let fast = f32v(x.try_fast_gather_gguf_matmul(&idx, &wg).unwrap());
        let exact = f32v(x.try_gather_gguf_matmul(&idx, &wg).unwrap());
        check_close(&fast, &exact, abs_tol, rel_tol, &format!("{fmt:?} gather {dt:?} T={t} slots {slots}"));
        let fast = f32v(x.try_fast_gather_gguf_swiglu(&idx, &wg, &wu).unwrap());
        let exact = f32v(x.try_gather_gguf_swiglu(&idx, &wg, &wu).unwrap());
        let (sa, sr) = if abs_tol >= 5e-2 { (0.5, 3e-2) } else { (1e-2, 1e-3) }; // the gate x up product doubles the tile rounding
        check_close(&fast, &exact, sa, sr, &format!("{fmt:?} gather swiglu {dt:?} T={t}"));
    }
}
