//! 0-ULP GPU == CPU contract tests for:
//! - O(E log^2 E) in-threadgroup bitonic `moe_topk` / `moe_route_topk` up to `E = 4096` (with ties, `-0.0`, subnormals, `NaN`),
//! - On-device `Prim::QsaSelect` across `n_pool <= 4096` (`T_k = 14,603`, single-dispatch `qsa_select_small`)
//!   and `n_pool > 4096` (`T_k = 17,003`, global 64-bit bitonic path), including `pool_cap > n_pool` and `Tq = 1, 4`,
//! - 3-D `tg.z` `qsa_scores` + 32-lane `simd_shuffle` `qsa_pv` with `d` not divisible by 32 (`d = 48`),
//!   `cnt > 32` (`cnt = 53` exercising multi-chunk `simd_shuffle` from inactive-`dd` lanes `16..31`), and `G` not divisible by `gc`.

use super::{Rng, bits};
use rustmlx::kvcache::KvCacheConfig;
use rustmlx::nn::Linear;
use rustmlx::qwen4::{QsaIndexer, QsaSelection, sparse_gqa_attention_cached, sparse_gqa_attention_gathered};
use rustmlx::{Array, Device, Dtype};

#[test]
fn bitonic_topk_matches_cpu_reference_at_3650_and_4096_with_ties_and_specials() {
    let mut rng = Rng(0x51a7_4096);
    for (e, k) in [(3650usize, 512usize), (4096, 512), (4096, 8), (1, 1), (17, 17)] {
        let rows = 3usize;
        let mut data = rng.vec(rows * e, 4.0);
        if e >= 64 {
            // Inject exact ties, +0.0/-0.0, subnormals, and NaNs across simdgroup/chunk boundaries.
            for r in 0..rows {
                let base = r * e;
                data[base + 7] = 3.25;
                data[base + 301] = 3.25;
                data[base + 2049] = 3.25;
                data[base + 11] = -0.0;
                data[base + 12] = 0.0;
                data[base + 13] = f32::from_bits(1);
                data[base + 19] = f32::NAN;
                data[base + 1025] = f32::NAN;
                data[base + e - 1] = 9.5;
            }
        }
        let xg = Array::from_slice(&data, &[rows, e], Device::Gpu).unwrap();
        let xc = Array::from_slice(&data, &[rows, e], Device::Cpu).unwrap();
        let yg = xg.try_top_k(k).unwrap();
        let yc = xc.try_top_k(k).unwrap();
        assert_eq!(bits(&yg), bits(&yc), "try_top_k GPU != CPU at E={e}, K={k}");

        // Also verify `moe::route_top_k` (fused softmax + bitonic `rx_topk_keys`) on finite rows.
        let mut fin = rng.vec(2 * e, 2.0);
        if e >= 32 {
            fin[3] = 1.5;
            fin[e / 2] = 1.5;
            fin[e - 2] = 1.5;
        }
        let fg = Array::from_slice(&fin, &[2, e], Device::Gpu).unwrap();
        let fc = Array::from_slice(&fin, &[2, e], Device::Cpu).unwrap();
        let (ig, wg) = rustmlx::moe::route(&fg, k.min(8), true, Dtype::F32).unwrap();
        let (ic, wc) = rustmlx::moe::route(&fc, k.min(8), true, Dtype::F32).unwrap();
        assert_eq!(bits(&ig), bits(&ic), "route_top_k idx GPU != CPU at E={e}");
        assert_eq!(bits(&wg), bits(&wc), "route_top_k weights GPU != CPU at E={e}");
    }
}

#[test]
fn qsa_select_14k_small_and_17k_large_pool_paths_match_cpu_0_ulp() {
    let mut rng = Rng(0x95a0_1700);
    let (d_model, h_idx, d_idx, r, top_k) = (16usize, 2usize, 8usize, 4usize, 32usize);
    let qw_v = rng.vec(h_idx * d_idx * d_model, 0.4);
    let kw_v = rng.vec(d_idx * d_model, 0.4);
    let qn_v = rng.vec(d_idx, 0.3).into_iter().map(|x| 1.0 + x).collect::<Vec<_>>();
    let kn_v = rng.vec(d_idx, 0.3).into_iter().map(|x| 1.0 + x).collect::<Vec<_>>();

    // Test both `n_pool <= 4096` (`offset = 14_602`, `n_pool = 3650`, `qsa_select_small`)
    // and `n_pool > 4096` (`offset = 17_002`, `n_pool = 4250`, global 64-bit bitonic path),
    // for both `t_q = 1` (decode, where `pool_width = pool_cap > n_pool`!) and `t_q = 4` (MTP verify).
    for (offset, t_q) in [(14_602usize, 1usize), (14_599, 4), (17_002, 1), (16_999, 4)] {
        let t_k = offset + t_q;
        let prev_pool_n = offset / r;
        let cfg = KvCacheConfig::default();
        let cap_rows = cfg.rows_at(t_k);
        let pool_cap = cap_rows.div_ceil(r);

        let cur_v = rng.vec(2 * t_q * d_model, 0.7);
        // Only the last `r + t_q` rows of `prev_k` around `offset` can be read by delta pooling,
        // plus we populate deterministic non-zero `prev_pool` up to `prev_pool_n` (with ties!)
        // and non-zero garbage in `prev_pool_n..pool_cap` to prove invisible capacity slots are ignored!
        let mut pool_v = rng.vec(2 * pool_cap * d_idx, 0.8);
        // Force duplicate pooled blocks so score ties occur deterministically in `0..prev_pool_n`.
        for b in 0..2 {
            let b0 = (b * pool_cap + 17) * d_idx;
            let b1 = (b * pool_cap + 1900) * d_idx;
            for j in 0..d_idx {
                let v = pool_v[b0 + j];
                pool_v[b1 + j] = v;
            }
        }
        // Populate `prev_k` with `[2, cap_rows, d_idx]` (mostly zeros except tail around `prev_pool_n * r .. offset`).
        let mut prev_k_v = vec![0.0f32; 2 * cap_rows * d_idx];
        let tail_lo = prev_pool_n * r;
        for b in 0..2 {
            for pos in tail_lo..offset {
                for j in 0..d_idx {
                    prev_k_v[(b * cap_rows + pos) * d_idx + j] = rng.next_f32(0.6);
                }
            }
        }

        let run = |dev: Device| -> (Vec<u32>, Vec<u32>) {
            let idx = QsaIndexer {
                q_proj: Linear::Dense {
                    w: Array::from_slice(&qw_v, &[h_idx * d_idx, d_model], dev).unwrap(),
                    bias: None,
                },
                k_proj: Linear::Dense {
                    w: Array::from_slice(&kw_v, &[d_idx, d_model], dev).unwrap(),
                    bias: None,
                },
                qk_proj: None,
                q_norm: Array::from_slice(&qn_v, &[d_idx], dev).unwrap(),
                k_norm: Array::from_slice(&kn_v, &[d_idx], dev).unwrap(),
                num_heads: h_idx,
                head_dim: d_idx,
                top_k,
                kpool: r,
                eps: 1e-6,
            };
            let cur = Array::from_slice(&cur_v, &[2, t_q, d_model], dev).unwrap();
            let prev_k = Array::from_slice(&prev_k_v, &[2, cap_rows, d_idx], dev).unwrap();
            let prev_pool = Array::from_slice(&pool_v, &[2, 1, pool_cap, d_idx], dev).unwrap();
            let scaling = rustmlx::rope::Scaling::None;
            let (cos_q, sin_q) = rustmlx::rope::scaled_tables(
                offset as u32,
                t_q,
                d_idx,
                10000.0,
                &scaling,
                t_k as u64,
                dev,
            )
            .unwrap();
            let (sel, _, _) = idx
                .select_keys_with(
                    &cur,
                    Some(&prev_k),
                    Some(&prev_pool),
                    Some(&cfg),
                    offset,
                    &cos_q,
                    &sin_q,
                    d_idx,
                    10000.0,
                    &scaling,
                    t_k as u64,
                    rustmlx::MatmulImpl::Exact,
                )
                .unwrap();
            match sel {
                QsaSelection::Gathered { key_idx, counts, row_counts, max_keys } => {
                    assert_eq!(key_idx.shape(), &[2, t_q, max_keys]);
                    assert_eq!(counts.shape(), &[2, t_q]);
                    assert_eq!(row_counts.len(), t_q);
                    (bits(&key_idx), bits(&counts))
                }
                QsaSelection::AllCausal => panic!("expected Gathered at offset={offset}"),
            }
        };

        let (gk, gc) = run(Device::Gpu);
        let (ck, cc) = run(Device::Cpu);
        assert_eq!(gc, cc, "QsaSelect counts GPU != CPU at offset={offset}, tq={t_q}");
        assert_eq!(gk, ck, "QsaSelect key_idx GPU != CPU at offset={offset}, tq={t_q}");
    }
}

#[test]
fn qsa_pv_32lane_simd_shuffle_handles_unaligned_head_dim_and_multi_chunk_keys_0_ulp() {
    // Specifically exercises `d = 48` (second 32-lane TG has active `dd = 32..47` in lanes `0..15`
    // and inactive `dd = 48..63` in lanes `16..31`) while `cnt = 53 > 32` requires `simd_shuffle`
    // from lanes `16..31` during the first 32-key chunk (`u = 16..31`) and `u = 16..20` in the second!
    // Also exercises `H = 10, Hkv = 2 -> G = 5` (non-power-of-2 GQA ratio) and `Tq = 1` vs `Tq = 4`.
    let mut rng = Rng(0x321a_4853);
    let (b, h, hkv, d, tk, max_keys) = (2usize, 10usize, 2usize, 48usize, 80usize, 56usize);
    for tq in [1usize, 3] {
        let q_v = rng.vec(b * h * tq * d, 0.7);
        let k_v = rng.vec(b * hkv * tk * d, 0.7);
        let v_v = rng.vec(b * hkv * tk * d, 0.7);
        let mut idx_v = vec![0u32; b * tq * max_keys];
        let mut cnt_v = vec![0u32; b * tq];
        let row_counts: Vec<usize> = (0..tq).map(|i| 53 - i * 19).collect(); // [53] or [53, 34, 15]
        for bi in 0..b {
            for (i, &c) in row_counts.iter().enumerate() {
                cnt_v[bi * tq + i] = c as u32;
                for m in 0..c {
                    idx_v[(bi * tq + i) * max_keys + m] = ((m * 3 + bi + i) % tk) as u32;
                }
            }
        }

        for (dt, kv_dt) in [
            (Dtype::F32, Dtype::F32),
            (Dtype::F32, Dtype::BF16),
            (Dtype::F32, Dtype::F16),
            (Dtype::BF16, Dtype::BF16),
            (Dtype::F16, Dtype::F16),
        ] {
            let run = |dev: Device, cached: bool| -> Vec<u32> {
                let q = Array::from_slice(&q_v, &[b, h, tq, d], dev).unwrap().astype(dt);
                let k = Array::from_slice(&k_v, &[b, hkv, tk, d], dev).unwrap().astype(kv_dt);
                let v = Array::from_slice(&v_v, &[b, hkv, tk, d], dev).unwrap().astype(kv_dt);
                let key_idx = Array::from_indices(&idx_v, &[b, tq, max_keys], dev).unwrap();
                let counts = Array::from_indices(&cnt_v, &[b, tq], dev).unwrap();
                let sel = QsaSelection::Gathered {
                    key_idx,
                    counts,
                    row_counts: row_counts.clone(),
                    max_keys,
                };
                let out = if cached {
                    sparse_gqa_attention_cached(&q, &k, &v, tk, 0.125, &sel, 0).unwrap()
                } else {
                    sparse_gqa_attention_gathered(&q, &k, &v, tk, 0.125, &sel, 0).unwrap()
                };
                bits(&out)
            };
            let g_cached = run(Device::Gpu, true);
            let c_cached = run(Device::Cpu, true);
            let g_gath = run(Device::Gpu, false);
            assert_eq!(g_cached, c_cached, "32-lane qsa_pv GPU != CPU for ({dt:?}, {kv_dt:?}), tq={tq}");
            assert_eq!(g_cached, g_gath, "32-lane qsa_pv != gathered for ({dt:?}, {kv_dt:?}), tq={tq}");
        }
    }
}

#[test]
fn qsa_scores_k32_and_pv_g8_decode_and_mtp_verify_match_cpu_and_gathered_0_ulp() {
    let mut rng = Rng(0x9a51_2027_8877_4411);
    let (b, h, hkv, tk, max_keys, d) = (1usize, 16usize, 2usize, 160usize, 103usize, 256usize);
    for tq in [1usize, 4usize] {
        let q_v = (0..b * h * tq * d).map(|_| rng.next_f32(0.5)).collect::<Vec<_>>();
        let k_v = (0..b * hkv * tk * d).map(|_| rng.next_f32(0.5)).collect::<Vec<_>>();
        let v_v = (0..b * hkv * tk * d).map(|_| rng.next_f32(0.5)).collect::<Vec<_>>();

        let mut idx_v = vec![0u32; b * tq * max_keys];
        let mut cnt_v = vec![0u32; b * tq];
        let row_counts: Vec<usize> = (0..tq).map(|i| 103 - i * 17).collect();
        for (i, &c) in row_counts.iter().enumerate() {
            cnt_v[i] = c as u32;
            for m in 0..c {
                idx_v[i * max_keys + m] = ((m + i * 5) % tk) as u32;
            }
        }

        for (dt, kv_dt) in [
            (Dtype::F32, Dtype::F32),
            (Dtype::F32, Dtype::BF16),
            (Dtype::F32, Dtype::F16),
            (Dtype::BF16, Dtype::BF16),
            (Dtype::F16, Dtype::F16),
        ] {
            let run = |dev: Device, cached: bool| -> Vec<u32> {
                let q = Array::from_slice(&q_v, &[b, h, tq, d], dev).unwrap().astype(dt);
                let k = Array::from_slice(&k_v, &[b, hkv, tk, d], dev).unwrap().astype(kv_dt);
                let v = Array::from_slice(&v_v, &[b, hkv, tk, d], dev).unwrap().astype(kv_dt);
                let key_idx = Array::from_indices(&idx_v, &[b, tq, max_keys], dev).unwrap();
                let counts = Array::from_indices(&cnt_v, &[b, tq], dev).unwrap();
                let sel = QsaSelection::Gathered {
                    key_idx,
                    counts,
                    row_counts: row_counts.clone(),
                    max_keys,
                };
                let out = if cached {
                    sparse_gqa_attention_cached(&q, &k, &v, tk, 0.0625, &sel, 0).unwrap()
                } else {
                    sparse_gqa_attention_gathered(&q, &k, &v, tk, 0.0625, &sel, 0).unwrap()
                };
                bits(&out)
            };
            let g_cached = run(Device::Gpu, true);
            let c_cached = run(Device::Cpu, true);
            let g_gath = run(Device::Gpu, false);
            assert_eq!(g_cached, c_cached, "qsa_scores_k32/qsa_pv_g8 GPU != CPU for ({dt:?}, {kv_dt:?}), tq={tq}");
            assert_eq!(g_cached, g_gath, "qsa_scores_k32/qsa_pv_g8 != gathered for ({dt:?}, {kv_dt:?}), tq={tq}");
        }
    }
}
