//! Tier T2 `0-ULP` GPU == CPU tests for GLM-5.3 / GLM-5.3-Flash building blocks:
//! 1. Kimi Delta Attention (KDA) channel-wise diagonal decay (`alpha: [B, T, Hv, Dk]`).
//! 2. mHC Sinkhorn-Knopp Birkhoff-polytope projection + 4-stream pre/post residual mixing.
//! 3. DSA Lightning Indexer top-k selection + `DsaIndexShareCache` + `dsa_sparse_mla`.
//! 4. `glm_moe_dsa` and `glm4_moe_lite` GGUF architecture registration.

use reference::rng::Rng;
use rustmlx::gguf::Arch;
use rustmlx::glm5::{
    DsaIndexShareCache, MHC_DEFAULT_SINKHORN_ITERS, dsa_select_topk, dsa_sparse_mla, mhc_post_mix,
    mhc_pre_mix, sinkhorn_knopp,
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
    Ok(())
}
