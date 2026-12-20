use super::*;

#[test]
fn t1_gguf_qmv_and_moe_qmv_act_match_t2_exact() {
    let (e, n, k, slots) = (4usize, 71usize, 256usize, 2usize);
    let w_f32: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.123).sin() * 0.6).collect();
    let e_gate_f32: Vec<f32> = (0..e * n * k).map(|i| ((i as f32) * 0.097).sin() * 0.5).collect();
    let e_up_f32: Vec<f32> = (0..e * n * k).map(|i| ((i as f32) * 0.131).cos() * 0.5).collect();

    for (fmt, ty) in [
        (GgufFormat::Q4_0, GgmlType::Q4_0),
        (GgufFormat::Q8_0, GgmlType::Q8_0),
        (GgufFormat::Q4K, GgmlType::Q4_K),
        (GgufFormat::Q6K, GgmlType::Q6_K),
        (GgufFormat::MXFP4, GgmlType::MXFP4),
        (GgufFormat::NVFP4, GgmlType::NVFP4),
        (GgufFormat::Q2_0, GgmlType::Q2_0),
    ] {
        let raw_w = rustmlx::gguf_quantize::encode(ty, &w_f32, k, 1, None).unwrap();
        let w = GgufWeight::from_blocks(&raw_w, fmt, &[n, k], Device::Gpu).unwrap();

        for (m, dt, abs_tol, rel_tol) in [
            (1usize, Dtype::F32, 1e-4, 1e-4),
            (4usize, Dtype::F32, 1e-4, 1e-4),
            (7usize, Dtype::F16, 4e-3, 4e-3),
            (1usize, Dtype::BF16, 2e-2, 2e-2),
        ] {
            let x_vals: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.047).cos() * 0.5).collect();
            let x = Array::from_slice(&x_vals, &[1, m, k], Device::Gpu).unwrap().try_astype(dt).unwrap();
            let fast = x.try_fast_gguf_matmul(&w).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let exact = x.try_gguf_matmul(&w).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            check_close(&fast, &exact, abs_tol, rel_tol, &format!("T1 QMV {fmt:?} {dt:?} M={m}"));
        }

        let raw_g = rustmlx::gguf_quantize::encode(ty, &e_gate_f32, k, 1, None).unwrap();
        let raw_u = rustmlx::gguf_quantize::encode(ty, &e_up_f32, k, 1, None).unwrap();
        let wg = GgufWeight::from_blocks(&raw_g, fmt, &[e, n, k], Device::Gpu).unwrap();
        let wu = GgufWeight::from_blocks(&raw_u, fmt, &[e, n, k], Device::Gpu).unwrap();

        let x_vals: Vec<f32> = (0..slots * k).map(|i| ((i as f32) * 0.053).sin() * 0.5).collect();
        let idx_vals = vec![2u32, e as u32 + 1]; // slot 1 out-of-bounds -> NaN
        let x = Array::from_slice(&x_vals, &[1, slots, k], Device::Gpu).unwrap();
        let idx = Array::from_indices(&idx_vals, &[1, slots], Device::Gpu).unwrap();

        let fast_mv = x.try_fast_gather_gguf_matmul(&idx, &wg).unwrap().to_vec().unwrap();
        let exact_mv = x.try_gather_gguf_matmul(&idx, &wg).unwrap().to_vec().unwrap();
        check_close(&fast_mv, &exact_mv, 1e-4, 1e-4, &format!("T1 MoE QMV {fmt:?}"));

        let fast_swi = x.try_fast_gather_gguf_swiglu(&idx, &wg, &wu).unwrap().to_vec().unwrap();
        let exact_swi = x.try_gather_gguf_swiglu(&idx, &wg, &wu).unwrap().to_vec().unwrap();
        check_close(&fast_swi, &exact_swi, 1e-3, 1e-3, &format!("T1 MoE QMV SwiGLU {fmt:?}"));

        let fast_geg = x.try_gather_gguf_geglu(&idx, &wg, &wu, rustmlx::MatmulImpl::Fast).unwrap().to_vec().unwrap();
        let exact_geg = x.try_gather_gguf_geglu(&idx, &wg, &wu, rustmlx::MatmulImpl::Exact).unwrap().to_vec().unwrap();
        check_close(&fast_geg, &exact_geg, 1e-3, 1e-3, &format!("T1 MoE QMV GeGLU {fmt:?}"));

        // Dense fused [gate; up] + SwiGLU / GeGLU (Phase 1D)
        let gu_f32: Vec<f32> = w_f32.iter().chain(w_f32.iter().rev()).copied().collect();
        let raw_gu = rustmlx::gguf_quantize::encode(ty, &gu_f32, k, 1, None).unwrap();
        let w_gu = GgufWeight::from_blocks(&raw_gu, fmt, &[2 * n, k], Device::Gpu).unwrap();
        let x1_vals: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.043).sin() * 0.5).collect();
        let x1 = Array::from_slice(&x1_vals, &[1, 1, k], Device::Gpu).unwrap();
        let gu_exact = x1.try_gguf_matmul(&w_gu).unwrap();
        let g_ex = gu_exact.try_slice(-1, 0, n).unwrap();
        let u_ex = gu_exact.try_slice(-1, n, 2 * n).unwrap();

        let fast_d_swi = x1.try_fast_gguf_act(&w_gu, false).unwrap().to_vec().unwrap();
        let exact_d_swi = Array::try_swiglu(&g_ex, &u_ex).unwrap().to_vec().unwrap();
        check_close(&fast_d_swi, &exact_d_swi, 1e-3, 1e-3, &format!("T1 Dense QMV SwiGLU {fmt:?}"));

        let fast_d_geg = x1.try_fast_gguf_act(&w_gu, true).unwrap().to_vec().unwrap();
        let exact_d_geg = rustmlx::gemma4::geglu(&g_ex, &u_ex).unwrap().to_vec().unwrap();
        check_close(&fast_d_geg, &exact_d_geg, 1e-3, 1e-3, &format!("T1 Dense QMV GeGLU {fmt:?}"));

        // Multi-row fused `t1_gguf_mm16_act` (M = 7 partial tile and M = 16 full tile)
        for m_rows in [7usize, 16usize, 20usize] {
            let xm_vals: Vec<f32> = (0..m_rows * k).map(|i| ((i as f32) * 0.037).sin() * 0.5).collect();
            let xm = Array::from_slice(&xm_vals, &[1, m_rows, k], Device::Gpu).unwrap();
            let gum_exact = xm.try_gguf_matmul(&w_gu).unwrap();
            let gm_ex = gum_exact.try_slice(-1, 0, n).unwrap();
            let um_ex = gum_exact.try_slice(-1, n, 2 * n).unwrap();
            let fast_m_swi = xm.try_fast_gguf_act(&w_gu, false).unwrap().to_vec().unwrap();
            let exact_m_swi = Array::try_swiglu(&gm_ex, &um_ex).unwrap().to_vec().unwrap();
            check_close(&fast_m_swi, &exact_m_swi, 1e-2, 1e-2, &format!("T1 MM16 Act SwiGLU M={m_rows} {fmt:?}"));
            let fast_m_geg = xm.try_fast_gguf_act(&w_gu, true).unwrap().to_vec().unwrap();
            let exact_m_geg = rustmlx::gemma4::geglu(&gm_ex, &um_ex).unwrap().to_vec().unwrap();
            check_close(&fast_m_geg, &exact_m_geg, 1e-2, 1e-2, &format!("T1 MM16 Act GeGLU M={m_rows} {fmt:?}"));
            if m_rows == 16 {
                let gum_t1 = xm.try_fast_gguf_matmul(&w_gu).unwrap();
                let gm_t1 = gum_t1.try_slice(-1, 0, n).unwrap();
                let um_t1 = gum_t1.try_slice(-1, n, 2 * n).unwrap();
                let unfused_swi = Array::try_swiglu(&gm_t1, &um_t1).unwrap().to_vec().unwrap();
                check_close(&fast_m_swi, &unfused_swi, 1e-4, 1e-4, &format!("T1 MM16 Act vs unfused MM16 SwiGLU {fmt:?}"));
                let unfused_geg = rustmlx::gemma4::geglu(&gm_t1, &um_t1).unwrap().to_vec().unwrap();
                check_close(&fast_m_geg, &unfused_geg, 1e-4, 1e-4, &format!("T1 MM16 Act vs unfused MM16 GeGLU {fmt:?}"));
            }
        }

        // Regression test: large |g| (> 10.67 -> inner > 44.36) must never NaN under MathMode::Fast
        // fast::tanh (Gemma 4 26B long-context GeGLU overflow regression).
        let x_big_vals = vec![50.0f32; k];
        let x_big1 = Array::from_slice(&x_big_vals, &[1, 1, k], Device::Gpu).unwrap();
        let big_d_geg = x_big1.try_fast_gguf_act(&w_gu, true).unwrap().to_vec().unwrap();
        let big_gu = x_big1.try_gguf_matmul(&w_gu).unwrap();
        let big_d_exact = rustmlx::gemma4::geglu(
            &big_gu.try_slice(-1, 0, n).unwrap(),
            &big_gu.try_slice(-1, n, 2 * n).unwrap(),
        )
        .unwrap()
        .to_vec()
        .unwrap();
        check_close(&big_d_geg, &big_d_exact, 1e-1, 1e-3, &format!("T1 Dense QMV GeGLU large-g {fmt:?}"));

        let x_big_moe = Array::from_slice(&vec![50.0f32; slots * k], &[1, slots, k], Device::Gpu).unwrap();
        let idx_valid = Array::from_indices(&[0u32, 2u32], &[1, slots], Device::Gpu).unwrap();
        let big_m_geg = x_big_moe
            .try_gather_gguf_geglu(&idx_valid, &wg, &wu, rustmlx::MatmulImpl::Fast)
            .unwrap()
            .to_vec()
            .unwrap();
        let big_m_exact = x_big_moe
            .try_gather_gguf_geglu(&idx_valid, &wg, &wu, rustmlx::MatmulImpl::Exact)
            .unwrap()
            .to_vec()
            .unwrap();
        check_close(&big_m_geg, &big_m_exact, 1e-1, 1e-3, &format!("T1 MoE QMV GeGLU large-g {fmt:?}"));
    }
}

#[test]
fn t1_flash_decode_dense_and_q8_kv_match_exact() {
    use rustmlx::kvcache::KvQuant;

    let (b, h, hkv, tk) = (1usize, 8usize, 2usize, 512usize);
    for d in [64usize, 128usize, 256usize, 512usize] {
        let scale = (d as f32).recip().sqrt();
        let k_vals: Vec<f32> = (0..b * hkv * tk * d).map(|i| ((i as f32) * 0.053 + 0.1).cos() * 0.6).collect();
        let v_vals: Vec<f32> = (0..b * hkv * tk * d).map(|i| ((i as f32) * 0.071 - 0.1).sin() * 0.6).collect();
        let q_vals: Vec<f32> = (0..b * h * d).map(|i| ((i as f32) * 0.037).sin() * 0.6).collect();
        let mask = AttnMask::Causal { offset: (tk - 1) as u32, window: 0 };

        for (dt, abs_tol, rel_tol) in [
            (Dtype::F32, 3e-3, 3e-3),
            (Dtype::BF16, 2e-2, 2e-2),
        ] {
            let k = Array::from_slice(&k_vals, &[b, hkv, tk, d], Device::Gpu).unwrap().try_astype(dt).unwrap();
            let v = Array::from_slice(&v_vals, &[b, hkv, tk, d], Device::Gpu).unwrap().try_astype(dt).unwrap();
            let q = Array::from_slice(&q_vals, &[b, h, 1, d], Device::Gpu).unwrap().try_astype(dt).unwrap();

            // 1. Dense KV: T1 FlashDecoding vs T2 exact
            let fast_dense = Array::try_fast_flash_attention(&q, &k, &v, scale, mask)
                .unwrap()
                .try_astype(Dtype::F32)
                .unwrap()
                .to_vec()
                .unwrap();
            let exact_dense = Array::try_attention(&q, &k, &v, scale, mask)
                .unwrap()
                .try_astype(Dtype::F32)
                .unwrap()
                .to_vec()
                .unwrap();
            check_close(&fast_dense, &exact_dense, abs_tol, rel_tol, &format!("T1 Dense FlashDecode D={d} {dt:?}"));

            // 2. Packed Q8 KV: T1 FlashDecoding directly over U32 Q8 rows vs dequantized exact
            let k_q8 = k.try_kv_quantize(KvQuant::Q8).unwrap();
            let v_q8 = v.try_kv_quantize(KvQuant::Q8).unwrap();
            let fast_q8 = Array::try_fast_flash_attention_q8(&q, &k_q8, &v_q8, scale, mask)
                .unwrap()
                .try_astype(Dtype::F32)
                .unwrap()
                .to_vec()
                .unwrap();
            let k_deq = Array::try_kv_dequantize(&k_q8, d, KvQuant::Q8, dt).unwrap();
            let v_deq = Array::try_kv_dequantize(&v_q8, d, KvQuant::Q8, dt).unwrap();
            let exact_q8 = Array::try_attention(&q, &k_deq, &v_deq, scale, mask)
                .unwrap()
                .try_astype(Dtype::F32)
                .unwrap()
                .to_vec()
                .unwrap();
            check_close(&fast_q8, &exact_q8, abs_tol, rel_tol, &format!("T1 Q8 FlashDecode D={d} {dt:?}"));
        }
    }
    // Split-K NaN propagation: a NaN key in a later split must not be skipped by flash_decode_reduce.
    {
        let (b, h, hkv, tk, d) = (1usize, 4usize, 1usize, 320usize, 128usize);
        let q = Array::from_slice(&vec![0.25f32; b * h * d], &[b, h, 1, d], Device::Gpu).unwrap();
        let mut kv = vec![0.1f32; b * hkv * tk * d];
        kv[200 * d] = f32::NAN;
        let k = Array::from_slice(&kv, &[b, hkv, tk, d], Device::Gpu).unwrap();
        let v = Array::from_slice(&vec![0.2f32; b * hkv * tk * d], &[b, hkv, tk, d], Device::Gpu).unwrap();
        let mask = AttnMask::Causal { offset: (tk - 1) as u32, window: 0 };
        let out = Array::try_fast_flash_attention(&q, &k, &v, 0.125, mask).unwrap().to_vec().unwrap();
        assert!(out.iter().all(|x| x.is_nan()), "Split-K FlashDecode must propagate NaN from any split");
    }
}

/// Sparse-batch bucketed T1 MoE GGUF QMV (`rows = 128` across `E = 64` experts, `33 <= 128 <= E*4`):
/// verifies `t1_moe_gguf_bucket_qmv_act` (SwiGLU + GeGLU) and `t1_moe_gguf_bucket_qmv` (`down`)
/// match T2 Exact across `Q6_K`, `Q4_K`, `Q8_0`, and produce `NaN` on out-of-bounds expert indices.
#[test]
fn t1_moe_gguf_bucket_qmv_and_act_match_t2_exact() {
    let (e, t, kk, n, k) = (64usize, 16usize, 8usize, 64usize, 256usize);
    let x_f32: Vec<f32> = (0..t * kk * k).map(|i| ((i as f32) * 0.053).cos() * 0.25).collect();
    let idx_u32: Vec<u32> = (0..t * kk)
        .map(|i| if i == 5 { e as u32 + 3 } else { ((i * 7 + (i / 11) * 3) % e) as u32 })
        .collect();
    let idx = Array::from_indices(&idx_u32, &[t, kk], Device::Gpu).unwrap();
    let wg_f32: Vec<f32> = (0..e * n * k).map(|i| ((i as f32) * 0.137).sin() * 0.25).collect();
    let wu_f32: Vec<f32> = (0..e * n * k).map(|i| ((i as f32) * 0.091).cos() * 0.25).collect();

    for (fmt, ty) in [
        (GgufFormat::Q8_0, GgmlType::Q8_0),
        (GgufFormat::Q4K, GgmlType::Q4_K),
        (GgufFormat::Q6K, GgmlType::Q6_K),
        (GgufFormat::MXFP4, GgmlType::MXFP4),
        (GgufFormat::NVFP4, GgmlType::NVFP4),
        (GgufFormat::Q1_0, GgmlType::Q1_0),
    ] {
        let raw_g = rustmlx::gguf_quantize::encode(ty, &wg_f32, k, 1, None).unwrap();
        let raw_u = rustmlx::gguf_quantize::encode(ty, &wu_f32, k, 1, None).unwrap();
        let wg = GgufWeight::from_blocks(&raw_g, fmt, &[e, n, k], Device::Gpu).unwrap();
        let wu = GgufWeight::from_blocks(&raw_u, fmt, &[e, n, k], Device::Gpu).unwrap();
        for dt in [Dtype::F32, Dtype::BF16] {
            let x = Array::from_slice(&x_f32, &[t, kk, k], Device::Gpu).unwrap().try_astype(dt).unwrap();
            let (abs_tol, rel_tol) = if dt == Dtype::F32 { (2e-2, 1e-2) } else { (6e-2, 3e-2) };

            let y_fast = x.try_fast_gather_gguf_matmul(&idx, &wg).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let y_exact = x.try_gather_gguf_matmul(&idx, &wg).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            for c in 0..n {
                assert!(y_fast[5 * n + c].is_nan(), "expected NaN for OOB expert in bucket_qmv {fmt:?}");
            }
            let (mut vf, mut ve) = (Vec::new(), Vec::new());
            for row in 0..t * kk {
                if row == 5 { continue; }
                vf.extend_from_slice(&y_fast[row * n..(row + 1) * n]);
                ve.extend_from_slice(&y_exact[row * n..(row + 1) * n]);
            }
            check_close(&vf, &ve, abs_tol, rel_tol, &format!("T1 bucket_qmv {fmt:?} {dt:?}"));

            // Fused SwiGLU (`try_fast_gather_gguf_swiglu`) vs T2 Exact
            let s_fast = x.try_fast_gather_gguf_swiglu(&idx, &wg, &wu).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let s_exact = x.try_gather_gguf_swiglu(&idx, &wg, &wu).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let (mut sf, mut se) = (Vec::new(), Vec::new());
            for row in 0..t * kk {
                if row == 5 {
                    assert!(s_fast[row * n].is_nan(), "expected NaN for OOB expert in bucket_qmv_act {fmt:?}");
                    continue;
                }
                sf.extend_from_slice(&s_fast[row * n..(row + 1) * n]);
                se.extend_from_slice(&s_exact[row * n..(row + 1) * n]);
            }
            check_close(&sf, &se, abs_tol, rel_tol, &format!("T1 bucket_qmv_act swiglu {fmt:?} {dt:?}"));
        }
    }

    // Also test the `rows == 32` (`T=4, kk=8`) boundary with odd `n = 37`, `F16`, GeGLU, and
    // shared `moe_bucket` indirect dispatch (`gate+up` slot 0 + `down` slot 1 with swapped `(n, k)`).
    let (e2, t2, kk2, n2, k2) = (32usize, 4usize, 8usize, 37usize, 128usize);
    let x2_f32: Vec<f32> = (0..t2 * kk2 * k2).map(|i| ((i as f32) * 0.041).sin() * 0.25).collect();
    // Mix bucket lengths 1, 2, 3 across experts.
    let idx2_u32: Vec<u32> = (0..t2 * kk2).map(|i| ((i * 5 + (i / 7)) % e2) as u32).collect();
    let idx2 = Array::from_indices(&idx2_u32, &[t2, kk2], Device::Gpu).unwrap();
    let wg2_f32: Vec<f32> = (0..e2 * n2 * k2).map(|i| ((i as f32) * 0.113).cos() * 0.25).collect();
    let wu2_f32: Vec<f32> = (0..e2 * n2 * k2).map(|i| ((i as f32) * 0.077).sin() * 0.25).collect();
    let wd2_f32: Vec<f32> = (0..e2 * k2 * 64).map(|i| ((i as f32) * 0.063).cos() * 0.25).collect();
    let wg2 = GgufWeight::from_blocks(
        &rustmlx::gguf_quantize::encode(GgmlType::Q8_0, &wg2_f32, k2, 1, None).unwrap(),
        GgufFormat::Q8_0, &[e2, n2, k2], Device::Gpu,
    ).unwrap();
    let wu2 = GgufWeight::from_blocks(
        &rustmlx::gguf_quantize::encode(GgmlType::Q8_0, &wu2_f32, k2, 1, None).unwrap(),
        GgufFormat::Q8_0, &[e2, n2, k2], Device::Gpu,
    ).unwrap();
    let wd2 = GgufWeight::from_blocks(
        &rustmlx::gguf_quantize::encode(GgmlType::Q8_0, &wd2_f32, 64, 1, None).unwrap(),
        GgufFormat::Q8_0, &[e2, k2, 64], Device::Gpu,
    ).unwrap();
    let x2 = Array::from_slice(&x2_f32, &[t2, kk2, k2], Device::Gpu).unwrap().try_astype(Dtype::F16).unwrap();
    let g_fast = x2.try_gather_gguf_geglu(&idx2, &wg2, &wu2, rustmlx::MatmulImpl::Fast).unwrap();
    let g_exact = x2.try_gather_gguf_geglu(&idx2, &wg2, &wu2, rustmlx::MatmulImpl::Exact).unwrap();
    check_close(
        &g_fast.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
        &g_exact.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
        6e-2, 3e-2, "T1 bucket_qmv_act geglu rows=32 odd-n F16",
    );
    // Shared moe_bucket across `gate+up` (N=64, K=128) and `down` (N=128, K=64) in one eval.
    let w64_f32: Vec<f32> = (0..e2 * 64 * k2).map(|i| ((i as f32) * 0.089).sin() * 0.25).collect();
    let w64 = GgufWeight::from_blocks(
        &rustmlx::gguf_quantize::encode(GgmlType::Q8_0, &w64_f32, k2, 1, None).unwrap(),
        GgufFormat::Q8_0, &[e2, 64, k2], Device::Gpu,
    ).unwrap();
    let h_fast = x2.try_fast_gather_gguf_swiglu(&idx2, &w64, &w64).unwrap();
    let d_fast = h_fast.try_fast_gather_gguf_matmul(&idx2, &wd2).unwrap();
    let h_exact = x2.try_gather_gguf_swiglu(&idx2, &w64, &w64).unwrap();
    let d_exact = h_exact.try_gather_gguf_matmul(&idx2, &wd2).unwrap();
    check_close(
        &d_fast.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
        &d_exact.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
        6e-2, 3e-2, "T1 bucket_qmv shared moe_bucket gate_up+down rows=32 F16",
    );
}

#[test]
fn t1_gguf_mm16_splitk_matches_t2_exact_across_narrow_n_and_dtypes() {
    use rustmlx::gguf::GgmlType;
    use rustmlx::{GgufFormat, GgufWeight};

    // Narrow N=260 (Qwen4 HcMixer shape) with K=2048 (n_sb=8, divides splits=8) and K=1536
    // (n_sb=6, non-dividing splits=4 where split 3 executes 0 K-tiles); exercises partial M=9,
    // full M=16, non-collapsible batch=2 (`a_bs != m * a_rs`), and F32/BF16/F16 dtypes.
    let n = 260usize;
    for k in [2048usize, 1536usize] {
        let w_f32: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.013).sin() * 0.4).collect();
        for (ty, fmt) in [
            (GgmlType::Q6_K, GgufFormat::Q6K),
            (GgmlType::Q4_K, GgufFormat::Q4K),
            (GgmlType::Q8_0, GgufFormat::Q8_0),
        ] {
            let raw = rustmlx::gguf_quantize::encode(ty, &w_f32, k, 1, None).unwrap();
            let w = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu).unwrap();
            for (m, dt) in [(16usize, Dtype::F32), (9, Dtype::BF16), (20, Dtype::F16)] {
                let x_vals: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.019).cos() * 0.3).collect();
                let x = Array::from_slice(&x_vals, &[1, m, k], Device::Gpu)
                    .unwrap()
                    .try_astype(dt)
                    .unwrap();
                let fast = x.try_fast_gguf_matmul(&w).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let exact = x.try_gguf_matmul(&w).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let tol = if dt == Dtype::F32 { 2e-2 } else { 5e-2 };
                check_close(&fast, &exact, tol, tol, &format!("T1 MM16 SplitK {fmt:?} K={k} M={m} {dt:?}"));
            }
            // Non-collapsible batch=2 view (slice axis 1 of [2, 20, K] -> [2, 10, K]) so
            // `collapse_contiguous_batch` preserves `batch=2, m=10` and exercises `tg.z = b*splits + s`.
            let xb_vals: Vec<f32> = (0..2 * 20 * k).map(|i| ((i as f32) * 0.023).sin() * 0.3).collect();
            let xb = Array::from_slice(&xb_vals, &[2, 20, k], Device::Gpu)
                .unwrap()
                .try_astype(Dtype::F16)
                .unwrap()
                .try_slice(1, 3, 13)
                .unwrap();
            let fast_b = xb.try_fast_gguf_matmul(&w).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let exact_b = xb.try_gguf_matmul(&w).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            check_close(&fast_b, &exact_b, 5e-2, 5e-2, &format!("T1 MM16 SplitK {fmt:?} K={k} B=2 M=10 F16"));
        }
    }
}

#[test]
fn t1_dense_mm16_splitk_matches_t2_exact_across_narrow_n_and_dtypes() {
    // Narrow N=257 (Qwen4 MoE router gate) with K=2048 and non-multiple-of-32 K=525;
    // covers partial M=9, full M=16, transposed W.t(), batch=2, and F32/BF16/F16 dtypes.
    let n = 257usize;
    for k in [2048usize, 525usize] {
        let w_vals: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.017).sin() * 0.3).collect();
        for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
            let wt = Array::from_slice(&w_vals, &[n, k], Device::Gpu)
                .unwrap()
                .try_astype(dt)
                .unwrap()
                .try_transpose(&[1, 0])
                .unwrap();
            for (b, m) in [(1usize, 16usize), (1, 9), (1, 20), (2, 10)] {
                let x_vals: Vec<f32> = (0..b * m * k).map(|i| ((i as f32) * 0.029).cos() * 0.25).collect();
                let x = Array::from_slice(&x_vals, &[b, m, k], Device::Gpu)
                    .unwrap()
                    .try_astype(dt)
                    .unwrap();
                let fast = x.try_fast_matmul(&wt).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let exact = x.try_matmul(&wt).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let tol = if dt == Dtype::F32 { 2e-3 } else { 5e-2 };
                check_close(&fast, &exact, tol, tol, &format!("T1 Dense SplitK K={k} B={b} M={m} {dt:?}"));
            }
        }
    }
}
