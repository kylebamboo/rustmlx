//! Tier T2 `0-ULP` GPU == CPU tests for Phase 1 of Native MLA + Latent KV Cache + V3 MoE routing:
//! 1. `Prim::MlaAttention` across `F32`/`F16`/`BF16` and mixed KV dtypes (`D_k=576, D_v=512`),
//!    causal/non-causal and non-zero offset.
//! 2. Absorbed MLA (`q_nope @ W_uk`, `mla_attention`, `o_lat @ W_uv^T`) vs expanded MHA `< 1e-4`.
//! 3. `KvCache::mla_kv`: single-shot == chunked == decode (`0-ULP`), plus `truncate_stateless`.
//! 4. DeepSeek-V3 / GLM-5 / Kimi K2 `route_v3` + `SparseMoe` (`sigmoid` + `exp_probs_b` + grouped
//!    top-k `n_group`/`topk_group` + `routed_scaling_factor`), `0-ULP` GPU == CPU.

use reference::rng::Rng;
use rustmlx::kvcache::{KvCache, KvCacheConfig};
use rustmlx::moe::{Experts, SparseMoe, V3RoutingConfig, route_v3};
use rustmlx::nn::Linear;
use rustmlx::{Array, Device, Dtype, Result};

fn rand_vec(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut r = Rng::new(seed);
    (0..n).map(|_| r.uniform(-scale, scale)).collect()
}

#[test]
fn mla_attention_gpu_cpu_0ulp_all_dtypes() -> Result<()> {
    let cases = [
        // (b, h, tq, tk, dk, dv, offset, causal, q_dt, kv_dt)
        (1usize, 4usize, 7usize, 13usize, 576usize, 512usize, 6usize, true, Dtype::F32, Dtype::F32),
        (1, 4, 1, 19, 576, 512, 18, true, Dtype::F32, Dtype::BF16),
        (1, 4, 5, 11, 576, 512, 6, true, Dtype::F32, Dtype::F16),
        (2, 3, 6, 10, 96, 64, 4, true, Dtype::BF16, Dtype::BF16),
        (2, 3, 6, 10, 96, 64, 0, false, Dtype::F16, Dtype::F16),
    ];

    for (ci, &(b, h, tq, tk, dk, dv, offset, causal, q_dt, kv_dt)) in cases.iter().enumerate() {
        let q_v = rand_vec(100 + ci as u64, b * h * tq * dk, 0.4);
        let kv_v = rand_vec(200 + ci as u64, b * tk * dk, 0.4);
        let scale = 1.0 / (dk as f32).sqrt();

        let q_gpu = Array::from_slice(&q_v, &[b, h, tq, dk], Device::Gpu)?.try_astype(q_dt)?;
        let kv_gpu = Array::from_slice(&kv_v, &[b, 1, tk, dk], Device::Gpu)?.try_astype(kv_dt)?;
        let out_gpu = q_gpu.try_mla_attention(&kv_gpu, dv, scale, offset, causal)?;

        let q_cpu = Array::from_slice(&q_v, &[b, h, tq, dk], Device::Cpu)?.try_astype(q_dt)?;
        let kv_cpu = Array::from_slice(&kv_v, &[b, 1, tk, dk], Device::Cpu)?.try_astype(kv_dt)?;
        let out_cpu = q_cpu.try_mla_attention(&kv_cpu, dv, scale, offset, causal)?;

        assert_eq!(out_gpu.shape(), &[b, h, tq, dv]);
        assert_eq!(
            out_gpu.to_bits()?,
            out_cpu.to_bits()?,
            "case {ci} ({q_dt:?}/{kv_dt:?} dk={dk} dv={dv} causal={causal}) GPU != CPU"
        );
    }
    Ok(())
}

#[test]
fn mla_absorbed_matches_expanded_mha() -> Result<()> {
    let dev = Device::Gpu;
    let (h, t, dc, dr, dnope, dv) = (4usize, 12usize, 64usize, 32usize, 32usize, 32usize);
    let dk_exp = dnope + dr;
    let scale = 1.0 / (dk_exp as f32).sqrt();

    let q_nope = Array::from_slice(&rand_vec(1, h * t * dnope, 0.3), &[h, t, dnope], dev)?;
    let q_pe = Array::from_slice(&rand_vec(2, h * t * dr, 0.3), &[h, t, dr], dev)?;
    let c_kv = Array::from_slice(&rand_vec(3, t * dc, 0.3), &[t, dc], dev)?;
    let k_pe = Array::from_slice(&rand_vec(4, t * dr, 0.3), &[t, dr], dev)?;
    let w_uk = Array::from_slice(&rand_vec(5, h * dnope * dc, 0.25), &[h, dnope, dc], dev)?;
    let w_uv = Array::from_slice(&rand_vec(6, h * dv * dc, 0.25), &[h, dv, dc], dev)?;

    // 1. Absorbed MLA path: q_abs = q_nope @ W_uk ([H, T, d_c]), z = [c_kv || k_pe] ([1, 1, T, d_c + d_r])
    let q_abs = q_nope.try_matmul(&w_uk)?;
    let q_lat = Array::try_concatenate(&[&q_abs, &q_pe], 2)?.try_reshape(&[1, h, t, dc + dr])?;
    let z = Array::try_concatenate(&[&c_kv, &k_pe], 1)?.try_reshape(&[1, 1, t, dc + dr])?;
    let o_lat = q_lat.try_mla_attention(&z, dc, scale, 0, true)?.try_reshape(&[h, t, dc])?;
    let w_uv_t = w_uv.try_transpose(&[0, 2, 1])?;
    let o_absorbed = o_lat.try_matmul(&w_uv_t)?.to_vec()?;

    // 2. Expanded MHA reference: K_nope = c_kv @ W_uk^T, V = c_kv @ W_uv^T
    let c_kv_b = c_kv.try_reshape(&[1, t, dc])?.try_broadcast_to(&[h, t, dc])?;
    let k_nope = c_kv_b.try_matmul(&w_uk.try_transpose(&[0, 2, 1])?)?;
    let k_pe_b = k_pe.try_reshape(&[1, t, dr])?.try_broadcast_to(&[h, t, dr])?;
    let k_exp = Array::try_concatenate(&[&k_nope, &k_pe_b], 2)?.try_reshape(&[1, h, t, dk_exp])?;
    let v_exp = c_kv_b.try_matmul(&w_uv_t)?.try_reshape(&[1, h, t, dv])?;
    let q_exp = Array::try_concatenate(&[&q_nope, &q_pe], 2)?.try_reshape(&[1, h, t, dk_exp])?;

    // Manual causal attention on GPU
    let scores = q_exp.try_matmul(&k_exp.try_transpose(&[0, 1, 3, 2])?)?;
    let scale_a = Array::from_slice(&[scale], &[1], dev)?;
    let mut s_vec = scores.try_binary(&scale_a, rustmlx::BinaryOp::Mul)?.to_vec()?;
    for hi in 0..h {
        for i in 0..t {
            for j in (i + 1)..t {
                s_vec[(hi * t + i) * t + j] = f32::NEG_INFINITY;
            }
        }
    }
    let probs = Array::from_slice(&s_vec, &[1, h, t, t], dev)?.try_softmax(-1)?;
    let o_expanded = probs.try_matmul(&v_exp)?.to_vec()?;

    let mut max_diff = 0.0f32;
    for (&a, &b) in o_absorbed.iter().zip(o_expanded.iter()) {
        max_diff = max_diff.max((a - b).abs());
    }
    assert!(max_diff < 1e-4, "absorbed MLA vs expanded MHA max_diff={max_diff}");
    Ok(())
}

#[test]
fn mla_latent_kv_cache_chunked_decode_and_truncate() -> Result<()> {
    let dev = Device::Gpu;
    let (h, t, dk, dv) = (4usize, 16usize, 96usize, 64usize);
    let scale = 1.0 / (dk as f32).sqrt();
    let q_all = Array::from_slice(&rand_vec(11, h * t * dk, 0.4), &[1, h, t, dk], dev)?;
    let z_all = Array::from_slice(&rand_vec(12, t * dk, 0.4), &[1, 1, t, dk], dev)?;

    let cfg = KvCacheConfig { store_dtype: Some(Dtype::BF16), ..Default::default() };

    // Single-shot prefill
    let mut c_single = KvCache::new_mla_cache(1, cfg);
    let (o_single, st) = c_single.mla_attend(0, &q_all, &z_all, dv, scale)?;
    c_single.commit_mla(vec![Some(st)], t)?;
    assert!(c_single.capacity() >= t);
    let want_bits = o_single.to_bits()?;

    // 4-token chunks (prefill) + 1-token decode for the last 4 tokens
    let mut c_chunk = KvCache::new_mla_cache(1, cfg);
    let mut chunks = Vec::new();
    for &(start, len) in &[(0usize, 4usize), (4, 4), (8, 4), (12, 1), (13, 1), (14, 1), (15, 1)] {
        let qc = q_all.try_slice(2, start, start + len)?;
        let zc = z_all.try_slice(2, start, start + len)?;
        let (oc, st) = c_chunk.mla_attend(0, &qc, &zc, dv, scale)?;
        c_chunk.commit_mla(vec![Some(st)], len)?;
        chunks.push(oc);
    }
    let refs: Vec<&Array> = chunks.iter().collect();
    let o_chunk = Array::try_concatenate(&refs, 2)?;
    assert_eq!(o_chunk.to_bits()?, want_bits, "chunked + decode MLA cache must be 0-ULP identical");
    assert_eq!(c_chunk.len(), t);
    assert!(c_chunk.mla_store(0).is_some());

    // Speculative rollback (`truncate_stateless` back to 12, then re-decode 12..16)
    c_chunk.truncate_stateless(12)?;
    assert_eq!(c_chunk.len(), 12);
    let q_tail = q_all.try_slice(2, 12, 16)?;
    let z_tail = z_all.try_slice(2, 12, 16)?;
    let (o_replay, st) = c_chunk.mla_attend(0, &q_tail, &z_tail, dv, scale)?;
    c_chunk.commit_mla(vec![Some(st)], 4)?;
    let want_tail = o_single.try_slice(2, 12, 16)?.to_bits()?;
    assert_eq!(o_replay.to_bits()?, want_tail, "MLA cache truncate_stateless replay must be 0-ULP");
    Ok(())
}

#[test]
fn v3_moe_routing_gpu_cpu_0ulp_and_group_mask() -> Result<()> {
    let (t, e, k, d, inter) = (5usize, 32usize, 4usize, 32usize, 16usize);
    let cfg = V3RoutingConfig {
        sigmoid_routing: true,
        routed_scaling_factor: 2.5,
        n_group: 8,
        topk_group: 4,
    };
    let logits_v = rand_vec(31, t * e, 1.5);
    let bias_v = rand_vec(32, e, 0.3);

    let l_gpu = Array::from_slice(&logits_v, &[t, e], Device::Gpu)?;
    let b_gpu = Array::from_slice(&bias_v, &[e], Device::Gpu)?;
    let (idx_gpu, w_gpu) = route_v3(&l_gpu, k, true, &cfg, Some(&b_gpu), Dtype::F32)?;

    let l_cpu = Array::from_slice(&logits_v, &[t, e], Device::Cpu)?;
    let b_cpu = Array::from_slice(&bias_v, &[e], Device::Cpu)?;
    let (idx_cpu, w_cpu) = route_v3(&l_cpu, k, true, &cfg, Some(&b_cpu), Dtype::F32)?;

    assert_eq!(idx_gpu.to_bits()?, idx_cpu.to_bits()?, "route_v3 idx GPU != CPU");
    assert_eq!(w_gpu.to_bits()?, w_cpu.to_bits()?, "route_v3 weights GPU != CPU");

    // Verify normalized weights sum to `routed_scaling_factor` (2.5)
    let wv = w_gpu.to_vec()?;
    for row in 0..t {
        let sum: f32 = wv[row * k..(row + 1) * k].iter().sum();
        assert!((sum - 2.5).abs() < 1e-5, "row {row}: weight sum {sum} != 2.5");
    }

    // End-to-end SparseMoe with V3RoutingConfig + exp_probs_b: 0-ULP GPU == CPU
    let x_v = rand_vec(40, t * d, 0.5);
    let r_v = rand_vec(41, e * d, 0.25);
    let g_v = rand_vec(42, e * inter * d, 0.2);
    let u_v = rand_vec(43, e * inter * d, 0.2);
    let dn_v = rand_vec(44, e * d * inter, 0.2);

    let build = |dev: Device| -> Result<SparseMoe> {
        Ok(SparseMoe {
            router: Linear::Dense { w: Array::from_slice(&r_v, &[e, d], dev)?, bias: None },
            gate: Experts::Dense { w: Array::from_slice(&g_v, &[e, inter, d], dev)? },
            up: Experts::Dense { w: Array::from_slice(&u_v, &[e, inter, d], dev)? },
            down: Experts::Dense { w: Array::from_slice(&dn_v, &[e, d, inter], dev)? },
            top_k: k,
            norm_topk_prob: true,
            sigmoid_pre_input: false,
            v3_routing: cfg.clone(),
            exp_probs_b: Some(Array::from_slice(&bias_v, &[e], dev)?),
            shared: None,
        })
    };

    let y_gpu = build(Device::Gpu)?.forward(&Array::from_slice(&x_v, &[1, t, d], Device::Gpu)?)?;
    let y_cpu = build(Device::Cpu)?.forward(&Array::from_slice(&x_v, &[1, t, d], Device::Cpu)?)?;
    assert_eq!(y_gpu.to_bits()?, y_cpu.to_bits()?, "SparseMoe V3 routing GPU != CPU");
    Ok(())
}

#[test]
fn t1_flash_prefill_asym_dk192_dv128_and_wide_d256_d512_match_cpu() -> Result<()> {
    use rustmlx::AttnMask;

    // 1. Asymmetric DK=192, DV=128 (non-absorbed DeepSeek-V2/V3/R1 MLA prefill, global + SWA)
    for window in [0u32, 32u32] {
        for (dt, tol) in [(Dtype::F32, 2e-2f32), (Dtype::F16, 2e-2f32), (Dtype::BF16, 4e-2f32)] {
            let (b, h, hkv, tq, tk, dk, dv, offset) = (1, 4, 2, 37, 69, 192, 128, 32u32);
            let scale = 1.0f32 / (dk as f32).sqrt();
            let qv = rand_vec(101 + u64::from(window), b * h * tq * dk, 0.4);
            let kv = rand_vec(102 + u64::from(window), b * hkv * tk * dk, 0.4);
            let vv = rand_vec(103 + u64::from(window), b * hkv * tk * dv, 0.4);
            let mask = AttnMask::Causal { offset, window };

            let qg = Array::from_slice(&qv, &[b, h, tq, dk], Device::Gpu)?.try_astype(dt)?;
            let kg = Array::from_slice(&kv, &[b, hkv, tk, dk], Device::Gpu)?.try_astype(dt)?;
            let vg = Array::from_slice(&vv, &[b, hkv, tk, dv], Device::Gpu)?.try_astype(dt)?;
            let og = Array::try_fast_flash_attention(&qg, &kg, &vg, scale, mask)?.try_astype(Dtype::F32)?.to_vec()?;

            let qc = Array::from_slice(&qv, &[b, h, tq, dk], Device::Cpu)?.try_astype(dt)?;
            let kc = Array::from_slice(&kv, &[b, hkv, tk, dk], Device::Cpu)?.try_astype(dt)?;
            let vc = Array::from_slice(&vv, &[b, hkv, tk, dv], Device::Cpu)?.try_astype(dt)?;
            let oc = Array::try_fast_flash_attention(&qc, &kc, &vc, scale, mask)?.try_astype(Dtype::F32)?.to_vec()?;

            assert_eq!(og.len(), oc.len());
            let max_err = og.iter().zip(&oc).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err.is_finite() && max_err < tol, "asym DK=192 DV=128 w={window} {dt:?}: max_err={max_err} >= {tol}");
        }
    }

    // 2. Wide head dims D=256 (SWA window=32) and D=512 (global causal)
    for (d, window) in [(256usize, 32u32), (512usize, 0u32)] {
        for (dt, tol) in [(Dtype::F32, 2e-2f32), (Dtype::F16, 2e-2f32), (Dtype::BF16, 4e-2f32)] {
            let (b, h, hkv, tq, tk, offset) = (1, 4, 2, 37, 69, 32u32);
            let scale = 1.0f32 / (d as f32).sqrt();
            let qv = rand_vec(201 + d as u64, b * h * tq * d, 0.3);
            let kv = rand_vec(202 + d as u64, b * hkv * tk * d, 0.3);
            let vv = rand_vec(203 + d as u64, b * hkv * tk * d, 0.3);
            let mask = AttnMask::Causal { offset, window };

            let qg = Array::from_slice(&qv, &[b, h, tq, d], Device::Gpu)?.try_astype(dt)?;
            let kg = Array::from_slice(&kv, &[b, hkv, tk, d], Device::Gpu)?.try_astype(dt)?;
            let vg = Array::from_slice(&vv, &[b, hkv, tk, d], Device::Gpu)?.try_astype(dt)?;
            let og = Array::try_fast_flash_attention(&qg, &kg, &vg, scale, mask)?.try_astype(Dtype::F32)?.to_vec()?;

            let qc = Array::from_slice(&qv, &[b, h, tq, d], Device::Cpu)?.try_astype(dt)?;
            let kc = Array::from_slice(&kv, &[b, hkv, tk, d], Device::Cpu)?.try_astype(dt)?;
            let vc = Array::from_slice(&vv, &[b, hkv, tk, d], Device::Cpu)?.try_astype(dt)?;
            let oc = Array::try_fast_flash_attention(&qc, &kc, &vc, scale, mask)?.try_astype(Dtype::F32)?.to_vec()?;

            let max_err = og.iter().zip(&oc).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err.is_finite() && max_err < tol, "wide D={d} w={window} {dt:?}: max_err={max_err} >= {tol}");
        }
    }
    Ok(())
}
