use super::*;

#[test]
fn t1_flash_attention_simdgroup_matrix_matches_exact_across_dims_masks_and_gqa() {
    let (b, h, hkv) = (2usize, 8usize, 2usize);
    let cases = [
        (64usize, 33usize, 33usize, AttnMask::Causal { offset: 0, window: 0 }),
        (128usize, 65usize, 97usize, AttnMask::Causal { offset: 32, window: 0 }),
        (128usize, 48usize, 80usize, AttnMask::Causal { offset: 32, window: 24 }),
        (256usize, 35usize, 67usize, AttnMask::Causal { offset: 32, window: 0 }),
        (512usize, 35usize, 67usize, AttnMask::Causal { offset: 32, window: 0 }),
        (256usize, 70usize, 150usize, AttnMask::Causal { offset: 80, window: 40 }), // sliding window starts mid-sequence
        (512usize, 70usize, 150usize, AttnMask::Causal { offset: 80, window: 40 }),
        (256usize, 40usize, 90usize, AttnMask::None),
        (256usize, 600usize, 600usize, AttnMask::Causal { offset: 0, window: 0 }),
        (256usize, 600usize, 600usize, AttnMask::Causal { offset: 0, window: 300 }),
        (512usize, 600usize, 600usize, AttnMask::Causal { offset: 0, window: 0 }),
        (512usize, 1usize, 1024usize, AttnMask::Causal { offset: 1023, window: 0 }), // Split-K decode P.V!
        (64usize, 20usize, 45usize, AttnMask::None),
        // decode below 256 keys takes the split-K kernel too (one or two splits, 64 keys each)
        (128usize, 1usize, 64usize, AttnMask::Causal { offset: 63, window: 0 }),
        (128usize, 1usize, 200usize, AttnMask::Causal { offset: 199, window: 128 }),
        (64usize, 4usize, 40usize, AttnMask::Causal { offset: 36, window: 0 }),
        (256usize, 1usize, 100usize, AttnMask::Causal { offset: 99, window: 0 }),
        (512usize, 1usize, 63usize, AttnMask::Causal { offset: 62, window: 0 }),
        (512usize, 2usize, 200usize, AttnMask::Causal { offset: 198, window: 64 }),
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

#[test]
fn t1_qsa_attention_simdgroup_matrix_matches_exact() {
    use rustmlx::qwen4::{QsaSelection, sparse_gqa_attention_cached_with, try_fast_qsa_attention};

    let cap = 256usize;
    let max_keys = 192usize;
    for (b, h, hkv, tq, d) in [
        (1usize, 16usize, 2usize, 20usize, 256usize), // Qwen4 exact G=8, D=256 (Split-K n_splits=3)
        (1usize, 12usize, 1usize, 4usize, 128usize),  // G=12 -> 2 tg.z slices (8 + 4), low Tq Split-K
        (2usize, 8usize, 2usize, 16usize, 64usize),   // D=64, B=2 (Split-K)
        (1usize, 16usize, 2usize, 1usize, 256usize),  // Tq=1 -> Split-K decode
    ] {
        let scale = (d as f32).recip().sqrt();
        let q_vals: Vec<f32> = (0..b * h * tq * d).map(|i| ((i as f32) * 0.041).sin() * 0.6).collect();
        let k_vals: Vec<f32> = (0..b * hkv * cap * d).map(|i| ((i as f32) * 0.059 + 0.1).cos() * 0.6).collect();
        let v_vals: Vec<f32> = (0..b * hkv * cap * d).map(|i| ((i as f32) * 0.073 - 0.2).sin() * 0.6).collect();

        let mut ki_vals = vec![0u32; b * tq * max_keys];
        let mut cnt_vals = vec![0u32; b * tq];
        for bi in 0..b {
            for qi in 0..tq {
                // Row 0 tests cnt==0 (canonical NaN), row 1 tests cnt=7 < BC (empty trailing splits),
                // remaining rows span 1..=max_keys across all splits.
                let cnt = if bi == 0 && qi == 0 && tq > 1 {
                    0
                } else if bi == 0 && qi == 1 && tq > 2 {
                    7
                } else {
                    (65 + (qi * 37) % (max_keys - 64)).min(max_keys)
                };
                cnt_vals[bi * tq + qi] = cnt as u32;
                for m in 0..cnt {
                    ki_vals[(bi * tq + qi) * max_keys + m] = ((m * 3 + qi) % cap) as u32;
                }
            }
        }
        let ki = Array::from_indices(&ki_vals, &[b, tq, max_keys], Device::Gpu).unwrap();
        let cs = Array::from_indices(&cnt_vals, &[b, tq], Device::Gpu).unwrap();
        let row_counts: Vec<usize> = cnt_vals.iter().take(tq).map(|&c| c as usize).collect();
        let sel = QsaSelection::Gathered { key_idx: ki.clone(), counts: cs.clone(), row_counts, max_keys };

        for (q_dt, kv_dt, abs_tol, rel_tol) in [
            (Dtype::F32, Dtype::F32, 3e-3, 3e-3),
            (Dtype::F16, Dtype::F16, 4e-3, 4e-3),
            (Dtype::BF16, Dtype::BF16, 2e-2, 2e-2),
            (Dtype::F32, Dtype::BF16, 2e-2, 2e-2),
        ] {
            let q = Array::from_slice(&q_vals, &[b, h, tq, d], Device::Gpu).unwrap().try_astype(q_dt).unwrap();
            let k = Array::from_slice(&k_vals, &[b, hkv, cap, d], Device::Gpu).unwrap().try_astype(kv_dt).unwrap();
            let v = Array::from_slice(&v_vals, &[b, hkv, cap, d], Device::Gpu).unwrap().try_astype(kv_dt).unwrap();

            let fast = sparse_gqa_attention_cached_with(&q, &k, &v, cap, scale, &sel, 0, true)
                .unwrap()
                .try_astype(Dtype::F32)
                .unwrap()
                .to_vec()
                .unwrap();
            let exact = sparse_gqa_attention_cached_with(&q, &k, &v, cap, scale, &sel, 0, false)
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
                &format!("T1 QSA B={b} H={h} Hkv={hkv} Tq={tq} D={d} {q_dt:?}/{kv_dt:?}"),
            );
        }
    }

    // Split-K NaN propagation across splits: a NaN key in split 1 must not be silently skipped.
    {
        let (b, h, hkv, tq, d) = (1usize, 8usize, 1usize, 2usize, 64usize);
        let q = Array::from_slice(&vec![0.25f32; b * h * tq * d], &[b, h, tq, d], Device::Gpu).unwrap();
        let mut kv = vec![0.1f32; b * hkv * cap * d];
        kv[100 * d] = f32::NAN;
        let k = Array::from_slice(&kv, &[b, hkv, cap, d], Device::Gpu).unwrap();
        let v = Array::from_slice(&vec![0.2f32; b * hkv * cap * d], &[b, hkv, cap, d], Device::Gpu).unwrap();
        let ki_vals: Vec<u32> = (0..tq * max_keys).map(|i| (i % max_keys) as u32).collect();
        let ki = Array::from_indices(&ki_vals, &[b, tq, max_keys], Device::Gpu).unwrap();
        let cs = Array::from_indices(&vec![max_keys as u32; tq], &[b, tq], Device::Gpu).unwrap();
        let out = try_fast_qsa_attention(&q, &k, &v, 0.125, &ki, &cs).unwrap().to_vec().unwrap();
        assert!(out.iter().all(|x| x.is_nan()), "Split-K QSA must propagate NaN from any split");
    }

    // Autodiff refusal on FastQsaAttention
    let q = Array::from_slice(&vec![0.1f32; 16 * 64], &[1, 1, 16, 64], Device::Gpu).unwrap();
    let k = Array::from_slice(&vec![0.1f32; 16 * 64], &[1, 1, 16, 64], Device::Gpu).unwrap();
    let v = Array::from_slice(&vec![0.1f32; 16 * 64], &[1, 1, 16, 64], Device::Gpu).unwrap();
    let ki = Array::from_indices(&[0u32; 16 * 4], &[1, 16, 4], Device::Gpu).unwrap();
    let cs = Array::from_indices(&[4u32; 16], &[1, 16], Device::Gpu).unwrap();
    let err = rustmlx::grad::value_and_grad(
        |xs| {
            try_fast_qsa_attention(&xs[0], &xs[1], &xs[2], 0.125, &ki, &cs)?
                .try_sum(-1)?
                .try_sum(-1)?
                .try_sum(-1)?
                .try_sum(-1)
        },
        &[q, k, v],
    );
    assert!(err.is_err(), "FastQsaAttention must reject autodiff");
}

#[test]
fn t1_rel_sink_attention_simdgroup_matrix_matches_exact() {
    use rustmlx::inkling2::{try_fast_rel_sink_attention, try_rel_sink_attention};

    let (b, h, hkv) = (2usize, 8usize, 2usize);
    for (d, tq, tk, offset, window, extent) in [
        (64usize, 33usize, 33usize, 0u32, 0u32, 16usize),
        (128usize, 48usize, 80usize, 32u32, 24u32, 24usize),
        (256usize, 35usize, 67usize, 32u32, 0u32, 32usize),
    ] {
        let q_vals: Vec<f32> = (0..b * h * tq * d).map(|i| ((i as f32) * 0.037).sin() * 0.6).collect();
        let k_vals: Vec<f32> = (0..b * hkv * tk * d).map(|i| ((i as f32) * 0.053 + 0.2).cos() * 0.6).collect();
        let v_vals: Vec<f32> = (0..b * hkv * tk * d).map(|i| ((i as f32) * 0.071 - 0.1).sin() * 0.6).collect();
        let rt_vals: Vec<f32> = (0..b * h * tq * (extent + 1)).map(|i| ((i as f32) * 0.029).cos() * 0.5 - 0.2).collect();
        let rt = Array::from_slice(&rt_vals, &[b, h, tq, extent + 1], Device::Gpu).unwrap();

        for (q_dt, kv_dt, abs_tol, rel_tol) in [
            (Dtype::F32, Dtype::F32, 3e-3, 3e-3),
            (Dtype::F16, Dtype::F16, 4e-3, 4e-3),
            (Dtype::BF16, Dtype::BF16, 2e-2, 2e-2),
            (Dtype::F32, Dtype::BF16, 2e-2, 2e-2),
        ] {
            let q = Array::from_slice(&q_vals, &[b, h, tq, d], Device::Gpu).unwrap().try_astype(q_dt).unwrap();
            let k = Array::from_slice(&k_vals, &[b, hkv, tk, d], Device::Gpu).unwrap().try_astype(kv_dt).unwrap();
            let v = Array::from_slice(&v_vals, &[b, hkv, tk, d], Device::Gpu).unwrap().try_astype(kv_dt).unwrap();

            let fast = try_fast_rel_sink_attention(&q, &k, &v, &rt, tk, offset, window, extent)
                .unwrap()
                .try_astype(Dtype::F32)
                .unwrap()
                .to_vec()
                .unwrap();
            let exact = try_rel_sink_attention(&q, &k, &v, &rt, tk, offset, window, extent)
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
                &format!("T1 RelSink D={d} Tq={tq} Tk={tk} off={offset} win={window} {q_dt:?}/{kv_dt:?}"),
            );
        }
    }

    // Autodiff refusal on FastRelSinkAttention
    let q = Array::from_slice(&vec![0.1f32; 16 * 64], &[1, 1, 16, 64], Device::Gpu).unwrap();
    let k = Array::from_slice(&vec![0.1f32; 16 * 64], &[1, 1, 16, 64], Device::Gpu).unwrap();
    let v = Array::from_slice(&vec![0.1f32; 16 * 64], &[1, 1, 16, 64], Device::Gpu).unwrap();
    let rt = Array::from_slice(&vec![0.0f32; 16 * 9], &[1, 1, 16, 9], Device::Gpu).unwrap();
    let err = rustmlx::grad::value_and_grad(
        |xs| {
            try_fast_rel_sink_attention(&xs[0], &xs[1], &xs[2], &rt, 16, 0, 0, 8)?
                .try_sum(-1)?
                .try_sum(-1)?
                .try_sum(-1)?
                .try_sum(-1)
        },
        &[q, k, v],
    );
    assert!(err.is_err(), "FastRelSinkAttention must reject autodiff");
}

/// `Array::try_fast_flash_decode_gated`: the attention gate `R(R(o) * R(sigmoid(g)))` of one query row, folded into the decode
/// reduce on the shapes the kernels take (one `FastFlashDecodeGated` node) and composed from separate ops on every other
/// input (multi-row, a head size outside 64/128/256/512, the CPU), with the gate applied on both paths.
#[test]
fn t1_gated_decode_attention_folds_the_gate_and_every_fallback_applies_it() {
    let mut r = reference::rng::Rng::new(0x6a7e);
    let gated_nodes = |a: &Array| rustmlx::graph_stats(&[a]).into_iter().find(|(n, _)| n == "FastFlashDecodeGated").map_or(0, |(_, c)| c);
    // (device, tq, d, folds)
    for (dev, tq, d, folds) in [
        (Device::Gpu, 1usize, 64usize, true),
        (Device::Gpu, 1, 128, true),
        (Device::Gpu, 1, 256, true),
        (Device::Gpu, 2, 64, false), // several query rows
        (Device::Gpu, 1, 8, false),  // head size without a decode kernel
        (Device::Cpu, 1, 64, false), // the CPU stream
    ] {
        for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
            let (h, hkv, tk) = (4usize, 2usize, 37usize);
            let mut mk = |len: usize, lo: f32, hi: f32| -> Array {
                let v: Vec<f32> = (0..len).map(|_| r.uniform(lo, hi)).collect();
                Array::from_slice(&v, &[len], dev).unwrap().try_astype(dt).unwrap()
            };
            let q = mk(h * tq * d, -1.0, 1.0).try_reshape(&[1, h, tq, d]).unwrap();
            let k = mk(hkv * tk * d, -1.0, 1.0).try_reshape(&[1, hkv, tk, d]).unwrap();
            let v = mk(hkv * tk * d, -1.0, 1.0).try_reshape(&[1, hkv, tk, d]).unwrap();
            let gate = mk(tq * h * d, -6.0, 6.0).try_reshape(&[1, tq, h * d]).unwrap();
            let mask = AttnMask::Causal { offset: (tk - tq) as u32, window: 0 };
            let scale = (d as f32).recip().sqrt();
            let got = Array::try_fast_flash_decode_gated(&q, &k, &v, &gate, scale, mask).unwrap();
            assert_eq!(gated_nodes(&got), usize::from(folds), "tq {tq} d {d} {dev:?} {dt:?}: folded node");
            assert_eq!(got.shape(), &[1, tq, h * d]);
            // reference: the exact-tier attention, transposed to [1, tq, H * D], times the host sigmoid of the gate
            let o = Array::try_attention(&q, &k, &v, scale, mask).unwrap().try_transpose(&[0, 2, 1, 3]).unwrap().try_reshape(&[1, tq, h * d]).unwrap();
            let (ov, gv) = (o.try_astype(Dtype::F32).unwrap().to_vec().unwrap(), gate.try_astype(Dtype::F32).unwrap().to_vec().unwrap());
            let want: Vec<f32> = ov.iter().zip(&gv).map(|(o, g)| o / (1.0 + (-g).exp())).collect();
            let have = got.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let tol = match dt {
                Dtype::F32 => 2e-4f32,
                Dtype::F16 => 4e-3,
                _ => 3e-2,
            };
            for (i, (a, b)) in have.iter().zip(&want).enumerate() {
                assert!((a - b).abs() <= tol * (b.abs() + 0.05), "tq {tq} d {d} {dev:?} {dt:?} [{i}]: {a} vs {b}");
            }
        }
    }
    let q = Array::from_slice(&[0.5f32; 64], &[1, 1, 1, 64], Device::Gpu).unwrap();
    let kv = Array::from_slice(&[0.5f32; 64], &[1, 1, 1, 64], Device::Gpu).unwrap();
    let bad_gate = Array::from_slice(&[0.0f32; 32], &[1, 1, 32], Device::Gpu).unwrap();
    assert!(Array::try_fast_flash_decode_gated(&q, &kv, &kv, &bad_gate, 0.125, AttnMask::None).is_err(), "gate shape");
}

/// Q / K / V views the vec4 tile loads cannot address take the scalar staging path of the prefill kernels
/// (every head dim, including the wide 256 / 512 kernels); it must give the same answer as the aligned one,
/// for f32 / f16 / bf16 Q and KV, with and without a sliding window. Two layouts: every view at an odd
/// element offset, and only the K / V head stride unaligned (offsets all 0, rows padded by 2 elements).
#[test]
fn t1_flash_prefill_misaligned_views_match_exact() {
    let dtypes = [
        (Dtype::F32, Dtype::F32, 3e-3f32),
        (Dtype::F16, Dtype::F16, 6e-3),
        (Dtype::BF16, Dtype::BF16, 4e-2),
        (Dtype::F32, Dtype::BF16, 3e-2),
    ];
    for (d, window) in [(64usize, 0u32), (128, 0), (128, 40), (256, 0), (256, 40), (512, 0), (512, 40)] {
        for (q_dt, kv_dt, tol) in dtypes {
            for stride_only in [false, true] {
                let (h, hkv, tq, tk) = (4usize, 2usize, 70usize, 70usize);
                let vals = |n: usize, seed: f32| -> Vec<f32> { (0..n).map(|i| ((i as f32) * seed).sin() * 0.7).collect() };
                // Every view at an odd offset: slice off the first element of a flat array.
                let odd = |n: usize, seed: f32, dt: Dtype| -> Array {
                    let a = Array::from_slice(&vals(n + 1, seed), &[n + 1], Device::Gpu).unwrap().try_astype(dt).unwrap();
                    a.try_slice(0, 1, n + 1).unwrap()
                };
                // Offset 0, but each kv head's rows are followed by 2 unused elements: head stride tk * d + 2.
                let padded = |seed: f32, dt: Dtype| -> Array {
                    let row = tk * d + 2;
                    let a = Array::from_slice(&vals(hkv * row, seed), &[hkv, row], Device::Gpu).unwrap().try_astype(dt).unwrap();
                    a.try_slice(1, 0, tk * d).unwrap().try_reshape(&[1, hkv, tk, d]).unwrap()
                };
                let (q, k, v) = if stride_only {
                    let q = Array::from_slice(&vals(h * tq * d, 0.013), &[1, h, tq, d], Device::Gpu).unwrap().try_astype(q_dt).unwrap();
                    (q, padded(0.017, kv_dt), padded(0.023, kv_dt))
                } else {
                    let q = odd(h * tq * d, 0.013, q_dt).try_reshape(&[1, h, tq, d]).unwrap();
                    (q, odd(hkv * tk * d, 0.017, kv_dt).try_reshape(&[1, hkv, tk, d]).unwrap(), odd(hkv * tk * d, 0.023, kv_dt).try_reshape(&[1, hkv, tk, d]).unwrap())
                };
                if stride_only {
                    assert!(k.offset() == 0 && k.strides()[1] % 4 != 0, "K head stride must be the only unaligned thing: {:?}", k.strides());
                } else {
                    assert!(q.offset() % 4 != 0 && k.offset() % 4 != 0, "views must be misaligned");
                }
                let mask = AttnMask::Causal { offset: 0, window };
                let run = |f: fn(&Array, &Array, &Array, f32, AttnMask) -> rustmlx::Result<Array>| f(&q, &k, &v, 0.1, mask).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let (fast, exact) = (run(Array::try_fast_flash_attention), run(Array::try_attention));
                check_close(&fast, &exact, tol, tol, &format!("misaligned prefill D={d} window={window} {q_dt:?}/{kv_dt:?} stride_only={stride_only}"));
            }
        }
    }
}

/// Sharp attention (unit scale, large q / k): the wide prefill kernels keep their agreement with the exact path.
#[test]
fn t1_flash_prefill_wide_sharp_scores_match_exact() {
    for (d, h, hkv, window) in [(256usize, 16usize, 8usize, 0u32), (256, 16, 8, 50), (512, 16, 2, 0)] {
        let (tq, tk) = (100usize, 100usize);
        let wave = |n: usize, seed: f32| -> Vec<f32> { (0..n).map(|i| ((i as f32) * seed).sin() * 3.0).collect() };
        let q = Array::from_slice(&wave(h * tq * d, 0.0137), &[1, h, tq, d], Device::Gpu).unwrap();
        let k = Array::from_slice(&wave(hkv * tk * d, 0.0171), &[1, hkv, tk, d], Device::Gpu).unwrap().try_astype(Dtype::F16).unwrap();
        let v = Array::from_slice(&wave(hkv * tk * d, 0.0231), &[1, hkv, tk, d], Device::Gpu).unwrap().try_astype(Dtype::F16).unwrap();
        let mask = AttnMask::Causal { offset: 0, window };
        let fast = Array::try_fast_flash_attention(&q, &k, &v, 1.0, mask).unwrap().to_vec().unwrap();
        let exact = Array::try_attention(&q, &k, &v, 1.0, mask).unwrap().to_vec().unwrap();
        check_close(&fast, &exact, 1e-2, 1e-2, &format!("sharp wide prefill D={d} window={window}"));
    }
}

/// T1 flash attention for `AttnMask::BidirectionalWindow` and full bidirectional `AttnMask::None`
/// across `D in {64, 128, 256, 512}`, `F32`/`F16`/`BF16`/mixed KV, GQA, aligned & misaligned views,
/// edge windows (`0`, small, large, `u32::MAX`, rectangular `tq != tk` with empty rows), fallback
/// shapes (`tq < 16`, `d = 32`), and long sequences (`T = 512`, `half_window in {32, 100}`) that
/// exercise key-tile skipping on BOTH left and right sides.
#[test]
fn t1_flash_attention_bidirectional_window_matches_exact() {
    let cases = [
        // (b, h, hkv, d, tq, tk, mask)
        (2usize, 8usize, 2usize, 64usize, 48usize, 48usize, AttnMask::BidirectionalWindow { half_window: 0 }),
        (2, 8, 2, 64, 48, 48, AttnMask::BidirectionalWindow { half_window: 3 }),
        (2, 8, 2, 128, 65, 65, AttnMask::BidirectionalWindow { half_window: 17 }),
        (2, 8, 2, 256, 50, 50, AttnMask::BidirectionalWindow { half_window: 12 }),
        (1, 4, 2, 512, 40, 40, AttnMask::BidirectionalWindow { half_window: 15 }),
        // Large window >= T and u32::MAX (overflow guard on q_last + half_window + 1)
        (1, 4, 2, 64, 40, 40, AttnMask::BidirectionalWindow { half_window: 600 }),
        (1, 4, 2, 256, 40, 40, AttnMask::BidirectionalWindow { half_window: u32::MAX }),
        // Rectangular tq > tk where trailing queries have zero visible keys (-> NaN)
        (1, 4, 2, 64, 64, 40, AttnMask::BidirectionalWindow { half_window: 5 }),
        (1, 4, 2, 256, 48, 24, AttnMask::BidirectionalWindow { half_window: 4 }),
        // Long sequences exercising tile skipping on BOTH left and right sides
        (1, 4, 2, 64, 512, 512, AttnMask::BidirectionalWindow { half_window: 32 }),
        (1, 4, 2, 128, 512, 512, AttnMask::BidirectionalWindow { half_window: 100 }),
        (1, 4, 2, 256, 512, 512, AttnMask::BidirectionalWindow { half_window: 32 }),
        (1, 4, 2, 256, 512, 512, AttnMask::BidirectionalWindow { half_window: 100 }),
        (1, 2, 1, 512, 512, 512, AttnMask::BidirectionalWindow { half_window: 32 }),
        // Full bidirectional AttnMask::None across all T1 head dims
        (1, 4, 2, 64, 256, 256, AttnMask::None),
        (1, 4, 2, 128, 256, 256, AttnMask::None),
        (1, 4, 2, 256, 256, 256, AttnMask::None),
        (1, 2, 1, 512, 256, 256, AttnMask::None),
    ];

    for (b, h, hkv, d, tq, tk, mask) in cases {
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
                &format!("T1 BiSWA D={d} Tq={tq} Tk={tk} mask={mask:?} {q_dt:?}/{kv_dt:?}"),
            );
        }
    }

    // Fallback paths for BidirectionalWindow (tq < 16 or D not in {64, 128, 256, 512}):
    // must fall back to T2 exact attention and match bit-for-bit.
    for (tq, tk, d, hw) in [(7usize, 32usize, 64usize, 3u32), (1, 16, 256, 4), (32, 32, 32, 5)] {
        let (b, h, hkv) = (1usize, 4usize, 2usize);
        let qv: Vec<f32> = (0..b * h * tq * d).map(|i| ((i as f32) * 0.043).sin() * 0.6).collect();
        let kv: Vec<f32> = (0..b * hkv * tk * d).map(|i| ((i as f32) * 0.059).cos() * 0.6).collect();
        let vv: Vec<f32> = (0..b * hkv * tk * d).map(|i| ((i as f32) * 0.071).sin() * 0.6).collect();
        let q = Array::from_slice(&qv, &[b, h, tq, d], Device::Gpu).unwrap();
        let k = Array::from_slice(&kv, &[b, hkv, tk, d], Device::Gpu).unwrap();
        let v = Array::from_slice(&vv, &[b, hkv, tk, d], Device::Gpu).unwrap();
        let mask = AttnMask::BidirectionalWindow { half_window: hw };
        let scale = (d as f32).recip().sqrt();
        let fast = Array::try_fast_flash_attention(&q, &k, &v, scale, mask).unwrap().to_bits().unwrap();
        let exact = Array::try_attention(&q, &k, &v, scale, mask).unwrap().to_bits().unwrap();
        assert_eq!(fast, exact, "BiSWA fallback tq={tq} tk={tk} d={d} hw={hw} must be bit-exact");
    }

    // Misaligned views (odd offsets and unaligned KV head strides) for BidirectionalWindow.
    for (d, hw) in [(64usize, 18u32), (128, 20), (256, 24), (512, 24)] {
        for (q_dt, kv_dt, tol) in [
            (Dtype::F32, Dtype::F32, 3e-3f32),
            (Dtype::F16, Dtype::F16, 6e-3),
            (Dtype::BF16, Dtype::BF16, 4e-2),
        ] {
            for stride_only in [false, true] {
                let (h, hkv, tq, tk) = (4usize, 2usize, 70usize, 70usize);
                let vals = |n: usize, seed: f32| -> Vec<f32> { (0..n).map(|i| ((i as f32) * seed).sin() * 0.7).collect() };
                let odd = |n: usize, seed: f32, dt: Dtype| -> Array {
                    let a = Array::from_slice(&vals(n + 1, seed), &[n + 1], Device::Gpu).unwrap().try_astype(dt).unwrap();
                    a.try_slice(0, 1, n + 1).unwrap()
                };
                let padded = |seed: f32, dt: Dtype| -> Array {
                    let row = tk * d + 2;
                    let a = Array::from_slice(&vals(hkv * row, seed), &[hkv, row], Device::Gpu).unwrap().try_astype(dt).unwrap();
                    a.try_slice(1, 0, tk * d).unwrap().try_reshape(&[1, hkv, tk, d]).unwrap()
                };
                let (q, k, v) = if stride_only {
                    let q = Array::from_slice(&vals(h * tq * d, 0.013), &[1, h, tq, d], Device::Gpu).unwrap().try_astype(q_dt).unwrap();
                    (q, padded(0.017, kv_dt), padded(0.023, kv_dt))
                } else {
                    let q = odd(h * tq * d, 0.013, q_dt).try_reshape(&[1, h, tq, d]).unwrap();
                    (
                        q,
                        odd(hkv * tk * d, 0.017, kv_dt).try_reshape(&[1, hkv, tk, d]).unwrap(),
                        odd(hkv * tk * d, 0.023, kv_dt).try_reshape(&[1, hkv, tk, d]).unwrap(),
                    )
                };
                let mask = AttnMask::BidirectionalWindow { half_window: hw };
                let scale = (d as f32).recip().sqrt();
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
                    tol,
                    tol,
                    &format!("misaligned BiSWA D={d} hw={hw} {q_dt:?}/{kv_dt:?} stride_only={stride_only}"),
                );
            }
        }
    }

    // Exact inclusive boundary check |i - j| <= half_window on BOTH left and right sides
    // (exercises both narrow D=64 and wide D=256 kernels).
    for d in [64usize, 256usize] {
        let (t, hw, qi) = (256usize, 32usize, 128usize);
        let qv: Vec<f32> = (0..t * d).map(|i| ((i as f32) * 0.029).sin() * 0.6).collect();
        let kv: Vec<f32> = (0..t * d).map(|i| ((i as f32) * 0.041).cos() * 0.6).collect();
        let vv: Vec<f32> = (0..t * d).map(|i| ((i as f32) * 0.067).sin() * 0.6).collect();
        let run_row = |v_mod: &[f32]| -> Vec<u32> {
            let q = Array::from_slice(&qv, &[1, 1, t, d], Device::Gpu).unwrap();
            let k = Array::from_slice(&kv, &[1, 1, t, d], Device::Gpu).unwrap();
            let v = Array::from_slice(v_mod, &[1, 1, t, d], Device::Gpu).unwrap();
            Array::try_fast_flash_attention(&q, &k, &v, (d as f32).recip().sqrt(), AttnMask::BidirectionalWindow { half_window: hw as u32 })
                .unwrap()
                .try_slice(2, qi, qi + 1)
                .unwrap()
                .to_bits()
                .unwrap()
        };
        let base = run_row(&vv);
        // Keys at distance hw + 1 (left and right) must be completely invisible.
        for outside in [qi - hw - 1, qi + hw + 1] {
            let mut vm = vv.clone();
            for c in 0..d {
                vm[outside * d + c] += 100.0;
            }
            assert_eq!(run_row(&vm), base, "D={d}: key {outside} outside half_window {hw} leaked into row {qi}");
        }
        // Keys at distance hw (left and right) must be visible.
        for edge in [qi - hw, qi + hw] {
            let mut vm = vv.clone();
            for c in 0..d {
                vm[edge * d + c] += 100.0;
            }
            assert_ne!(run_row(&vm), base, "D={d}: key {edge} at edge half_window {hw} was masked for row {qi}");
        }
    }
}
