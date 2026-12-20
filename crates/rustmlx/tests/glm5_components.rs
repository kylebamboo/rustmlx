//! Tier T2 `0-ULP` GPU == CPU tests for GLM-5.3 / GLM-5.3-Flash building blocks:
//! 1. Kimi Delta Attention (KDA) channel-wise diagonal decay (`alpha: [B, T, Hv, Dk]`).
//! 2. mHC Sinkhorn-Knopp Birkhoff-polytope projection + 4-stream pre/post residual mixing.
//! 3. DSA Lightning Indexer top-k selection + `DsaIndexShareCache` + `dsa_sparse_mla`.
//! 4. `glm_moe_dsa` and `glm4_moe_lite` GGUF architecture registration.

use reference::rng::Rng;
use rustmlx::gguf::Arch;
use rustmlx::glm5::{
    DsaIndexShareCache, GLM5_DEFAULT_INDEX_KPOOL, MHC_DEFAULT_SINKHORN_ITERS, dsa_select_topk,
    dsa_select_topk_kpool, dsa_sparse_mla, index_kpool_compress, kda_recurrence_mode,
    mhc_post_mix, mhc_pre_mix, mhc_pre_mix_mode, mhc_sinkhorn_post_mix_mode, sinkhorn_knopp,
};
use rustmlx::{Array, Device, Dtype, Result};

fn rand_vec(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut r = Rng::new(seed);
    (0..n).map(|_| r.uniform(-scale, scale)).collect()
}

#[test]
fn kda_channel_wise_decay_0ulp_gpu_cpu_and_scalar_equivalence() -> Result<()> {
    let (b, t, hk, hv, dk, dv) = (2usize, 6usize, 2usize, 4usize, 64usize, 32usize);
    let q_v = rand_vec(1, b * t * hk * dk, 0.3);
    let k_v = rand_vec(2, b * t * hk * dk, 0.3);
    let v_v = rand_vec(3, b * t * hv * dv, 0.3);
    let a_v: Vec<f32> = rand_vec(4, b * t * hv * dk, 0.4).into_iter().map(|x| 0.5 + x).collect();
    let b_v: Vec<f32> = rand_vec(5, b * t * hv, 0.4).into_iter().map(|x| 0.5 + x).collect();
    let s_v = rand_vec(6, b * hv * dv * dk, 0.2);

    let run = |dev: Device| -> Result<(Vec<u32>, Vec<u32>)> {
        let q = Array::from_slice(&q_v, &[b, t, hk, dk], dev)?;
        let k = Array::from_slice(&k_v, &[b, t, hk, dk], dev)?;
        let v = Array::from_slice(&v_v, &[b, t, hv, dv], dev)?;
        let a = Array::from_slice(&a_v, &[b, t, hv, dk], dev)?;
        let bt = Array::from_slice(&b_v, &[b, t, hv], dev)?;
        let s = Array::from_slice(&s_v, &[b, hv, dv, dk], dev)?;
        let (s1, y) = Array::try_gated_delta_rule(&q, &k, &v, &a, &bt, &s)?;
        Ok((s1.to_bits()?, y.to_bits()?))
    };

    let (sg, yg) = run(Device::Gpu)?;
    let (sc, yc) = run(Device::Cpu)?;
    assert_eq!(sg, sc, "KDA state GPU != CPU");
    assert_eq!(yg, yc, "KDA output GPU != CPU");

    // Constant channel decay equals scalar GatedDeltaRule bit-for-bit
    let a_sc_v: Vec<f32> = rand_vec(7, b * t * hv, 0.3).into_iter().map(|x| 0.6 + x).collect();
    let q = Array::from_slice(&q_v, &[b, t, hk, dk], Device::Gpu)?;
    let k = Array::from_slice(&k_v, &[b, t, hk, dk], Device::Gpu)?;
    let v = Array::from_slice(&v_v, &[b, t, hv, dv], Device::Gpu)?;
    let bt = Array::from_slice(&b_v, &[b, t, hv], Device::Gpu)?;
    let s = Array::from_slice(&s_v, &[b, hv, dv, dk], Device::Gpu)?;
    let a3 = Array::from_slice(&a_sc_v, &[b, t, hv], Device::Gpu)?;
    let a4 = a3.try_reshape(&[b, t, hv, 1])?.try_broadcast_to(&[b, t, hv, dk])?.try_contiguous()?;
    let (s_gdn, y_gdn) = Array::try_gated_delta_rule(&q, &k, &v, &a3, &bt, &s)?;
    let (s_kda, y_kda) = Array::try_gated_delta_rule(&q, &k, &v, &a4, &bt, &s)?;
    assert_eq!(s_kda.to_bits()?, s_gdn.to_bits()?, "KDA broadcast != GDN state");
    assert_eq!(y_kda.to_bits()?, y_gdn.to_bits()?, "KDA broadcast != GDN output");
    Ok(())
}

#[test]
fn mhc_sinkhorn_knopp_doubly_stochastic_and_0ulp_gpu_cpu() -> Result<()> {
    let (b, t, n, c) = (1usize, 4usize, 4usize, 32usize);
    let m_v = rand_vec(10, b * t * n * n, 1.5);
    let x_v = rand_vec(11, b * t * n * c, 0.5);
    let hp_v: Vec<f32> = rand_vec(12, b * t * n, 0.3).into_iter().map(|x| 0.5 + x).collect();
    let hpost_v: Vec<f32> = rand_vec(13, b * t * n, 0.3).into_iter().map(|x| 0.5 + x).collect();
    let sub_v = rand_vec(14, b * t * c, 0.5);

    type MhcOut = (Vec<u32>, Vec<u32>, Vec<u32>, Vec<f32>);
    let run = |dev: Device| -> Result<MhcOut> {
        let m = Array::from_slice(&m_v, &[b, t, n, n], dev)?;
        let h_res = sinkhorn_knopp(&m, MHC_DEFAULT_SINKHORN_ITERS)?;
        let x = Array::from_slice(&x_v, &[b, t, n, c], dev)?;
        let h_pre = Array::from_slice(&hp_v, &[b, t, n], dev)?;
        let h_post = Array::from_slice(&hpost_v, &[b, t, n], dev)?;
        let sub = Array::from_slice(&sub_v, &[b, t, c], dev)?;
        let pre = mhc_pre_mix(&x, &h_pre)?;
        let post = mhc_post_mix(&x, &sub, &h_res, &h_post)?;
        Ok((h_res.to_bits()?, pre.to_bits()?, post.to_bits()?, h_res.to_vec()?))
    };

    let (hg, preg, postg, hv) = run(Device::Gpu)?;
    let (hc, prec, postc, _) = run(Device::Cpu)?;
    assert_eq!(hg, hc, "sinkhorn_knopp GPU != CPU");
    assert_eq!(preg, prec, "mhc_pre_mix GPU != CPU");
    assert_eq!(postg, postc, "mhc_post_mix GPU != CPU");

    // Verify doubly stochastic: all entries >= 0, every row & col sums to 1.0
    for ti in 0..t {
        let base = ti * n * n;
        for r in 0..n {
            let mut rsum = 0.0f32;
            let mut csum = 0.0f32;
            for k in 0..n {
                let rv = hv[base + r * n + k];
                let cv = hv[base + k * n + r];
                assert!(rv >= 0.0, "negative entry in doubly stochastic matrix");
                rsum += rv;
                csum += cv;
            }
            assert!((rsum - 1.0).abs() < 1e-4, "row {r} sum {rsum} != 1.0");
            assert!((csum - 1.0).abs() < 1e-4, "col {r} sum {csum} != 1.0");
        }
    }
    Ok(())
}

#[test]
fn dsa_indexer_indexshare_and_sparse_mla_0ulp_gpu_cpu() -> Result<()> {
    let (b, h, h_idx, tq, tk, dk, dv, d_idx, top_k) = (1usize, 4usize, 2usize, 4usize, 16usize, 96usize, 64usize, 16usize, 8usize);
    let q_idx_v = rand_vec(21, b * h_idx * tq * d_idx, 0.5);
    let k_idx_v = rand_vec(22, b * tk * d_idx, 0.5);
    let hw_v: Vec<f32> = rand_vec(23, b * h_idx * tq, 0.3).into_iter().map(|x| 0.5 + x).collect();
    let q_lat_v = rand_vec(24, b * h * tq * dk, 0.3);
    let kv_lat_v = rand_vec(25, b * tk * dk, 0.3);
    let scale = 1.0 / (dk as f32).sqrt();

    let run = |dev: Device| -> Result<(Vec<u32>, Vec<u32>)> {
        let qi = Array::from_slice(&q_idx_v, &[b, h_idx, tq, d_idx], dev)?;
        let ki = Array::from_slice(&k_idx_v, &[b, 1, tk, d_idx], dev)?;
        let hw = Array::from_slice(&hw_v, &[b, h_idx, tq, 1], dev)?;
        let idx = dsa_select_topk(&qi, &ki, &hw, top_k, tk - tq, true)?;

        let mut share = DsaIndexShareCache::new();
        share.insert(0, idx.clone());
        let shared_idx = share.get(0).cloned().ok_or_else(|| rustmlx::Error::Internal("missing share".into()))?;

        let ql = Array::from_slice(&q_lat_v, &[b, h, tq, dk], dev)?.try_astype(Dtype::F32)?;
        let kvl = Array::from_slice(&kv_lat_v, &[b, 1, tk, dk], dev)?.try_astype(Dtype::F32)?;
        let out = dsa_sparse_mla(&ql, &kvl, &shared_idx, dv, scale, tk - tq, true)?;
        Ok((idx.to_bits()?, out.to_bits()?))
    };

    let (ig, og) = run(Device::Gpu)?;
    let (ic, oc) = run(Device::Cpu)?;
    assert_eq!(ig, ic, "dsa_select_topk GPU != CPU");
    assert_eq!(og, oc, "dsa_sparse_mla GPU != CPU");

    // Causal non-leakage when offset + i + 1 < top_k (prefill start, offset = 0, top_k = 8):
    // mutating future keys j >= 2 must have 0-ULP effect on query i = 0, 1 outputs.
    let qi = Array::from_slice(&q_idx_v, &[b, h_idx, tq, d_idx], Device::Gpu)?;
    let ki = Array::from_slice(&k_idx_v, &[b, 1, tk, d_idx], Device::Gpu)?;
    let hw = Array::from_slice(&hw_v, &[b, h_idx, tq, 1], Device::Gpu)?;
    let idx0 = dsa_select_topk(&qi, &ki, &hw, top_k, 0, true)?;
    let ql = Array::from_slice(&q_lat_v, &[b, h, tq, dk], Device::Gpu)?;
    let kvl_a = Array::from_slice(&kv_lat_v, &[b, 1, tk, dk], Device::Gpu)?;
    let mut kv_mut = kv_lat_v.clone();
    for v in &mut kv_mut[2 * dk..] {
        *v += 17.5;
    }
    let kvl_b = Array::from_slice(&kv_mut, &[b, 1, tk, dk], Device::Gpu)?;
    let out_a = dsa_sparse_mla(&ql, &kvl_a, &idx0, dv, scale, 0, true)?.try_slice(2, 0, 2)?;
    let out_b = dsa_sparse_mla(&ql, &kvl_b, &idx0, dv, scale, 0, true)?.try_slice(2, 0, 2)?;
    assert_eq!(out_a.to_bits()?, out_b.to_bits()?, "DSA causal leakage into query i < top_k");

    // Verify GLM architecture tags are registered
    assert_eq!(Arch::check_supported("glm_moe_dsa")?, Arch::DeepSeek2);
    assert_eq!(Arch::check_supported("glm4_moe_lite")?, Arch::DeepSeek2);
    assert_eq!(Arch::check_supported("glm5next")?, Arch::Glm5Next);
    assert_eq!(Arch::check_supported("glm5-next")?, Arch::Glm5Next);
    Ok(())
}

#[test]
fn index_kpool_compress_and_dsa_select_topk_kpool_0ulp_and_causal() -> Result<()> {
    let kpool = GLM5_DEFAULT_INDEX_KPOOL;
    assert_eq!(kpool, 4);
    let (b, h, h_idx, d_idx, dk, dv) = (1usize, 2usize, 2usize, 16usize, 48usize, 32usize);
    let t_kv = 14usize; // n_pool = 3, tail = 2
    let top_k = 8usize; // b_sel = 2 pools (8 tokens) + tail
    let scale = 1.0 / (dk as f32).sqrt();

    let q_idx_v = rand_vec(31, b * h_idx * t_kv * d_idx, 0.5);
    let k_raw_v = rand_vec(32, b * t_kv * d_idx, 0.5);
    let kn_w_v: Vec<f32> = rand_vec(33, d_idx, 0.2).into_iter().map(|x| 1.0 + x).collect();
    let hw_v: Vec<f32> = rand_vec(34, b * h_idx * t_kv, 0.3).into_iter().map(|x| 0.5 + x).collect();
    let q_lat_v = rand_vec(35, b * h * t_kv * dk, 0.3);
    let kv_lat_v = rand_vec(36, b * t_kv * dk, 0.3);

    // 1. 0-ULP GPU == CPU for index_kpool_compress + dsa_select_topk_kpool + dsa_sparse_mla
    let run = |dev: Device, always_tail: bool| -> Result<(Vec<u32>, Vec<u32>, Vec<u32>)> {
        let kr = Array::from_slice(&k_raw_v, &[b, t_kv, d_idx], dev)?;
        let kn = Array::from_slice(&kn_w_v, &[d_idx], dev)?;
        let kp = index_kpool_compress(&kr, kpool, Some((&kn, 1e-6)), None)?
            .ok_or_else(|| rustmlx::Error::Internal("expected Some(k_pool)".into()))?;
        assert_eq!(kp.shape(), &[b, 1, t_kv / kpool, d_idx]);
        let qi = Array::from_slice(&q_idx_v, &[b, h_idx, t_kv, d_idx], dev)?;
        let hw = Array::from_slice(&hw_v, &[b, h_idx, t_kv, 1], dev)?;
        let idx = dsa_select_topk_kpool(&qi, Some(&kp), &hw, t_kv, kpool, top_k, always_tail, 0, true)?;
        let ql = Array::from_slice(&q_lat_v, &[b, h, t_kv, dk], dev)?;
        let kvl = Array::from_slice(&kv_lat_v, &[b, 1, t_kv, dk], dev)?;
        let out = dsa_sparse_mla(&ql, &kvl, &idx, dv, scale, 0, true)?;
        Ok((kp.to_bits()?, idx.to_bits()?, out.to_bits()?))
    };
    for always_tail in [true, false] {
        let (kpg, ig, og) = run(Device::Gpu, always_tail)?;
        let (kpc, ic, oc) = run(Device::Cpu, always_tail)?;
        assert_eq!(kpg, kpc, "index_kpool_compress GPU != CPU (always_tail={always_tail})");
        assert_eq!(ig, ic, "dsa_select_topk_kpool GPU != CPU (always_tail={always_tail})");
        assert_eq!(og, oc, "dsa_sparse_mla kpool GPU != CPU (always_tail={always_tail})");
    }

    // Review fix: without the tail, a prefill query p with no complete pool (p + 1 < kpool) attends
    // the raw tokens 0..=p, as one-token decode does (never an all-sentinel row, never token 0 only).
    for offset in [0usize, 1] {
        let tq = t_kv - offset;
        let kr = Array::from_slice(&k_raw_v, &[b, t_kv, d_idx], Device::Cpu)?;
        let kn = Array::from_slice(&kn_w_v, &[d_idx], Device::Cpu)?;
        let kp = index_kpool_compress(&kr, kpool, Some((&kn, 1e-6)), None)?
            .ok_or_else(|| rustmlx::Error::Internal("expected Some(k_pool)".into()))?;
        let qi = Array::from_slice(&q_idx_v[offset * h_idx * d_idx..], &[b, h_idx, tq, d_idx], Device::Cpu)?;
        let hw = Array::from_slice(&hw_v[offset * h_idx..], &[b, h_idx, tq, 1], Device::Cpu)?;
        let idx = dsa_select_topk_kpool(&qi, Some(&kp), &hw, t_kv, kpool, top_k, false, offset, true)?;
        let n_sel = idx.shape()[2];
        let flat = idx.to_bits()?;
        for i in 0..tq {
            let p = offset + i;
            let mut valid: Vec<u32> = flat[i * n_sel..(i + 1) * n_sel].iter().copied().filter(|&j| (j as usize) < t_kv).collect();
            valid.sort_unstable();
            if p + 1 < kpool {
                assert_eq!(valid, (0..=p as u32).collect::<Vec<_>>(), "offset {offset} query {p}");
            } else {
                assert!(!valid.is_empty() && valid.iter().all(|&j| j as usize <= p), "offset {offset} query {p}: {valid:?}");
            }
        }
    }

    // 2. Short sequence T_kv = 3 < kpool = 4: index_kpool_compress returns None, tail-only works.
    let kr_short = Array::from_slice(&k_raw_v[..3 * d_idx], &[1, 3, d_idx], Device::Gpu)?;
    assert!(index_kpool_compress(&kr_short, kpool, None, None)?.is_none());
    let qi_s = Array::from_slice(&q_idx_v[..h_idx * 3 * d_idx], &[1, h_idx, 3, d_idx], Device::Gpu)?;
    let hw_s = Array::from_slice(&hw_v[..h_idx * 3], &[1, h_idx, 3, 1], Device::Gpu)?;
    let idx_s = dsa_select_topk_kpool(&qi_s, None, &hw_s, 3, kpool, top_k, true, 0, true)?;
    assert_eq!(idx_s.shape(), &[1, 3, 3]);

    // 3. Causal non-leakage: mutating keys j >= 5 must have 0-ULP effect on queries i <= 4
    //    (covers both complete pool 0 [0..4] and incomplete tail token 4 in pool 1 [4..8]).
    let kr_a = Array::from_slice(&k_raw_v, &[b, t_kv, d_idx], Device::Gpu)?;
    let mut k_raw_mut = k_raw_v.clone();
    for v in &mut k_raw_mut[5 * d_idx..] {
        *v += 9.25;
    }
    let kr_b = Array::from_slice(&k_raw_mut, &[b, t_kv, d_idx], Device::Gpu)?;
    let kn = Array::from_slice(&kn_w_v, &[d_idx], Device::Gpu)?;
    let kp_a = index_kpool_compress(&kr_a, kpool, Some((&kn, 1e-6)), None)?.unwrap();
    let kp_b = index_kpool_compress(&kr_b, kpool, Some((&kn, 1e-6)), None)?.unwrap();
    let qi = Array::from_slice(&q_idx_v, &[b, h_idx, t_kv, d_idx], Device::Gpu)?;
    let hw = Array::from_slice(&hw_v, &[b, h_idx, t_kv, 1], Device::Gpu)?;
    let idx_a = dsa_select_topk_kpool(&qi, Some(&kp_a), &hw, t_kv, kpool, top_k, true, 0, true)?;
    let idx_b = dsa_select_topk_kpool(&qi, Some(&kp_b), &hw, t_kv, kpool, top_k, true, 0, true)?;
    let ql = Array::from_slice(&q_lat_v, &[b, h, t_kv, dk], Device::Gpu)?;
    let kvl_a = Array::from_slice(&kv_lat_v, &[b, 1, t_kv, dk], Device::Gpu)?;
    let mut kv_mut = kv_lat_v.clone();
    for v in &mut kv_mut[5 * dk..] {
        *v -= 11.5;
    }
    let kvl_b = Array::from_slice(&kv_mut, &[b, 1, t_kv, dk], Device::Gpu)?;
    let oa = dsa_sparse_mla(&ql, &kvl_a, &idx_a, dv, scale, 0, true)?.try_slice(2, 0, 5)?;
    let ob = dsa_sparse_mla(&ql, &kvl_b, &idx_b, dv, scale, 0, true)?.try_slice(2, 0, 5)?;
    assert_eq!(oa.to_bits()?, ob.to_bits()?, "kpool DSA causal leakage into query i <= 4");

    // 4. index_share_for_mtp_iteration policy
    let mut cache_off = DsaIndexShareCache::with_mtp_sharing(false);
    cache_off.insert_for_mtp(0, 0, idx_s.clone());
    assert!(cache_off.get_for_mtp(0, 0).is_some());
    assert!(cache_off.get_for_mtp(0, 1).is_none());

    let mut cache_on = DsaIndexShareCache::with_mtp_sharing(true);
    cache_on.insert_for_mtp(0, 0, idx_s.clone());
    assert!(cache_on.get_for_mtp(0, 1).is_some());
    assert_eq!(cache_on.get_for_mtp(0, 2).unwrap().to_bits()?, idx_s.to_bits()?);
    // 5. Explicit DSA_INVALID_IDX (u32::MAX) sentinel in dsa_sparse_mla produces finite, non-NaN output
    let sent_idx = Array::from_indices(&[0u32, rustmlx::glm5::DSA_INVALID_IDX], &[1, 1, 2], Device::Gpu)?;
    let ql1 = ql.try_slice(2, 0, 1)?;
    let out_sent = dsa_sparse_mla(&ql1, &kvl_a, &sent_idx, dv, scale, 0, true)?.to_vec()?;
    assert!(out_sent.iter().all(|v| v.is_finite()), "DSA_INVALID_IDX produced NaN/Inf");
    Ok(())
}

#[test]
fn t1_mhc_fused_sinkhorn_post_and_pre_mix_parity() -> Result<()> {
    let (b, t, n, c) = (2usize, 5usize, 4usize, 128usize);
    let m_v = rand_vec(40, b * t * n * n, 1.5);
    let x_v = rand_vec(41, b * t * n * c, 0.5);
    let hp_v: Vec<f32> = rand_vec(42, b * t * n, 0.3).into_iter().map(|x| 0.5 + x).collect();
    let hpost_v: Vec<f32> = rand_vec(43, b * t * n, 0.3).into_iter().map(|x| 0.5 + x).collect();
    let sub_v = rand_vec(44, b * t * c, 0.5);

    for (dt, tol) in [(Dtype::F32, 1e-4f32), (Dtype::F16, 2e-2f32), (Dtype::BF16, 3e-2f32)] {
        let m = Array::from_slice(&m_v, &[b, t, n, n], Device::Gpu)?;
        let x = Array::from_slice(&x_v, &[b, t, n, c], Device::Gpu)?.try_astype(dt)?;
        let hp = Array::from_slice(&hp_v, &[b, t, n], Device::Gpu)?;
        let hpost = Array::from_slice(&hpost_v, &[b, t, n], Device::Gpu)?;
        let sub = Array::from_slice(&sub_v, &[b, t, c], Device::Gpu)?.try_astype(dt)?;

        let pre_t2 = mhc_pre_mix_mode(&x, &hp, false)?.try_astype(Dtype::F32)?.to_vec()?;
        let pre_t1 = mhc_pre_mix_mode(&x, &hp, true)?.try_astype(Dtype::F32)?.to_vec()?;
        let max_pre = pre_t2.iter().zip(&pre_t1).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_pre <= tol, "T1 mhc_pre_mix {dt:?} max diff {max_pre} > {tol}");

        let post_t2 = mhc_sinkhorn_post_mix_mode(&x, &sub, &m, &hpost, MHC_DEFAULT_SINKHORN_ITERS, false)?
            .try_astype(Dtype::F32)?
            .to_vec()?;
        let post_t1 = mhc_sinkhorn_post_mix_mode(&x, &sub, &m, &hpost, MHC_DEFAULT_SINKHORN_ITERS, true)?
            .try_astype(Dtype::F32)?
            .to_vec()?;
        let max_post = post_t2.iter().zip(&post_t1).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_post <= tol, "T1 mhc_sinkhorn_post {dt:?} max diff {max_post} > {tol}");
    }
    Ok(())
}

#[test]
fn t1_kda_vec4_and_scalar_parity() -> Result<()> {
    // Test vec4_e1 (dk=64, 128), vec4_e2 (dk=160), and scalar fallback (dk=38).
    for (dk, dv) in [(64usize, 32usize), (128, 64), (160, 32), (38, 16)] {
        let (b, t, hk, hv) = (2usize, 4usize, 2usize, 4usize);
        let q = Array::from_slice(&rand_vec(51, b * t * hk * dk, 0.25), &[b, t, hk, dk], Device::Gpu)?;
        let k = Array::from_slice(&rand_vec(52, b * t * hk * dk, 0.25), &[b, t, hk, dk], Device::Gpu)?;
        let v = Array::from_slice(&rand_vec(53, b * t * hv * dv, 0.25), &[b, t, hv, dv], Device::Gpu)?;
        let a_v: Vec<f32> = rand_vec(54, b * t * hv * dk, 0.3).into_iter().map(|x| 0.6 + x).collect();
        let b_v: Vec<f32> = rand_vec(55, b * t * hv, 0.3).into_iter().map(|x| 0.5 + x).collect();
        let a = Array::from_slice(&a_v, &[b, t, hv, dk], Device::Gpu)?;
        let bt = Array::from_slice(&b_v, &[b, t, hv], Device::Gpu)?;
        let s = Array::from_slice(&rand_vec(56, b * hv * dv * dk, 0.2), &[b, hv, dv, dk], Device::Gpu)?;

        let (s_t2, y_t2) = kda_recurrence_mode(&q, &k, &v, &a, &bt, &s, false)?;
        let (s_t1, y_t1) = kda_recurrence_mode(&q, &k, &v, &a, &bt, &s, true)?;
        let max_s = s_t2.to_vec()?.iter().zip(s_t1.to_vec()?).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        let max_y = y_t2.to_vec()?.iter().zip(y_t1.to_vec()?).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(max_s < 1e-4, "T1 KDA dk={dk} state max diff {max_s}");
        assert!(max_y < 1e-4, "T1 KDA dk={dk} output max diff {max_y}");
    }
    Ok(())
}
