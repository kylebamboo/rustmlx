use super::*;
use rustmlx::inkling2::{try_fast_rel_sink_attention, try_rel_sink_attention};

/// The split-K decode kernels of the relative-position + zero-sink attention (`Tq <= 4`) against the T2
/// definition: several head dims, windows (including one cutting the context), extents, a multi-split
/// context, GQA, and f32 / f16 / bf16 with f16 K/V.
#[test]
fn t1_rel_sink_decode_matches_t2_exact() {
    let (b, h, hkv) = (2usize, 8usize, 2usize);
    // (d, tq, tk, offset, window, extent)
    let cases = [
        (64usize, 1usize, 40usize, 39u32, 0u32, 1usize),
        (64, 1, 700, 699, 0, 1),
        (64, 1, 700, 699, 128, 1),
        (128, 1, 300, 299, 0, 6),
        (128, 2, 150, 147, 64, 9),
        (256, 1, 90, 89, 0, 3),
        (64, 4, 130, 126, 0, 5),
        (64, 1, 1, 0, 0, 1),
    ];
    for (d, tq, tk, offset, window, extent) in cases {
        let q_vals: Vec<f32> = (0..b * h * tq * d).map(|i| ((i as f32) * 0.037).sin() * 0.9).collect();
        let k_vals: Vec<f32> = (0..b * hkv * tk * d).map(|i| ((i as f32) * 0.053 + 0.2).cos() * 0.9).collect();
        let v_vals: Vec<f32> = (0..b * hkv * tk * d).map(|i| ((i as f32) * 0.071 - 0.1).sin() * 0.7).collect();
        let rt_vals: Vec<f32> = (0..b * h * tq * (extent + 1)).map(|i| ((i as f32) * 0.31).sin() * 1.5 - 0.5).collect();
        for (q_dt, kv_dt, tol) in [(Dtype::F32, Dtype::F32, 3e-3), (Dtype::F16, Dtype::F16, 4e-3), (Dtype::BF16, Dtype::BF16, 2e-2), (Dtype::F32, Dtype::F16, 4e-3)] {
            let q = Array::from_slice(&q_vals, &[b, h, tq, d], Device::Gpu).unwrap().try_astype(q_dt).unwrap();
            let k = Array::from_slice(&k_vals, &[b, hkv, tk, d], Device::Gpu).unwrap().try_astype(kv_dt).unwrap();
            let v = Array::from_slice(&v_vals, &[b, hkv, tk, d], Device::Gpu).unwrap().try_astype(kv_dt).unwrap();
            let rt = Array::from_slice(&rt_vals, &[b, h, tq, extent + 1], Device::Gpu).unwrap();
            let fast = try_fast_rel_sink_attention(&q, &k, &v, &rt, tk, offset, window, extent).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let exact = try_rel_sink_attention(&q, &k, &v, &rt, tk, offset, window, extent).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            check_close(&fast, &exact, tol, tol, &format!("rel-sink decode D={d} Tq={tq} Tk={tk} window={window} extent={extent} {q_dt:?}/{kv_dt:?}"));
        }
    }
}

/// D=256 split-K decode loads `vec<KVT, 8>` (8-element alignment). Views whose `k`/`v` offset or
/// head stride is only 4-element aligned (passing `% 4 == 0` but failing `% 8 == 0`) must fall back
/// cleanly to T2 exact (0-ULP bit-identical), while 8-element aligned views take T1 decode.
#[test]
fn t1_rel_sink_decode_d256_alignment_gate_falls_back_cleanly() {
    let (b, h, hkv, d, tk, extent) = (2usize, 4usize, 2usize, 256usize, 40usize, 3usize);
    let kv_elems = b * hkv * tk * d;
    for tq in [1usize, 2] {
        let offset = (tk - tq) as u32;
        let q_vals: Vec<f32> = (0..b * h * tq * d).map(|i| ((i as f32) * 0.041).sin() * 0.8).collect();
        let k_vals: Vec<f32> = (0..kv_elems).map(|i| ((i as f32) * 0.067 + 0.1).cos() * 0.8).collect();
        let v_vals: Vec<f32> = (0..kv_elems).map(|i| ((i as f32) * 0.083 - 0.2).sin() * 0.7).collect();
        let rt_vals: Vec<f32> = (0..b * h * tq * (extent + 1)).map(|i| ((i as f32) * 0.29).sin() - 0.3).collect();

        for (q_dt, kv_dt, tol) in [
            (Dtype::F32, Dtype::F32, 3e-3),
            (Dtype::F16, Dtype::F16, 4e-3),
            (Dtype::BF16, Dtype::BF16, 2e-2),
            (Dtype::F32, Dtype::F16, 4e-3),
        ] {
            let q = Array::from_slice(&q_vals, &[b, h, tq, d], Device::Gpu).unwrap().try_astype(q_dt).unwrap();
            let rt = Array::from_slice(&rt_vals, &[b, h, tq, extent + 1], Device::Gpu).unwrap();

            // 1) Offset = 4 (4-aligned, NOT 8-aligned): must fall back to T2 exact -> 0-ULP identical.
            let mut k_pad4 = vec![0.0f32; 4];
            k_pad4.extend_from_slice(&k_vals);
            let mut v_pad4 = vec![0.0f32; 4];
            v_pad4.extend_from_slice(&v_vals);
            let k4 = Array::from_slice(&k_pad4, &[4 + kv_elems], Device::Gpu)
                .unwrap()
                .try_astype(kv_dt)
                .unwrap()
                .try_slice(0, 4, 4 + kv_elems)
                .unwrap()
                .try_reshape(&[b, hkv, tk, d])
                .unwrap();
            let v4 = Array::from_slice(&v_pad4, &[4 + kv_elems], Device::Gpu)
                .unwrap()
                .try_astype(kv_dt)
                .unwrap()
                .try_slice(0, 4, 4 + kv_elems)
                .unwrap()
                .try_reshape(&[b, hkv, tk, d])
                .unwrap();
            assert_eq!(k4.offset(), 4);
            assert_eq!(v4.offset(), 4);
            let fast_unaligned = try_fast_rel_sink_attention(&q, &k4, &v4, &rt, tk, offset, 0, extent).unwrap();
            let exact_unaligned = try_rel_sink_attention(&q, &k4, &v4, &rt, tk, offset, 0, extent).unwrap();
            assert_eq!(
                fast_unaligned.to_bits().unwrap(),
                exact_unaligned.to_bits().unwrap(),
                "D=256 offset=4 Tq={tq} {q_dt:?}/{kv_dt:?} must fall back to 0-ULP T2 exact"
            );

            // 2) Head stride = tk * d + 4 (4-aligned, NOT 8-aligned): must fall back to T2 exact -> 0-ULP identical.
            let row_w = tk * d + 4;
            let mut k_hs = vec![0.0f32; b * hkv * row_w];
            let mut v_hs = vec![0.0f32; b * hkv * row_w];
            for bh in 0..b * hkv {
                k_hs[bh * row_w..bh * row_w + tk * d].copy_from_slice(&k_vals[bh * tk * d..(bh + 1) * tk * d]);
                v_hs[bh * row_w..bh * row_w + tk * d].copy_from_slice(&v_vals[bh * tk * d..(bh + 1) * tk * d]);
            }
            let kh = Array::from_slice(&k_hs, &[b, hkv, row_w], Device::Gpu)
                .unwrap()
                .try_astype(kv_dt)
                .unwrap()
                .try_slice(2, 0, tk * d)
                .unwrap()
                .try_reshape(&[b, hkv, tk, d])
                .unwrap();
            let vh = Array::from_slice(&v_hs, &[b, hkv, row_w], Device::Gpu)
                .unwrap()
                .try_astype(kv_dt)
                .unwrap()
                .try_slice(2, 0, tk * d)
                .unwrap()
                .try_reshape(&[b, hkv, tk, d])
                .unwrap();
            assert_eq!(kh.strides()[1] as usize, row_w);
            let fast_hs = try_fast_rel_sink_attention(&q, &kh, &vh, &rt, tk, offset, 0, extent).unwrap();
            let exact_hs = try_rel_sink_attention(&q, &kh, &vh, &rt, tk, offset, 0, extent).unwrap();
            assert_eq!(
                fast_hs.to_bits().unwrap(),
                exact_hs.to_bits().unwrap(),
                "D=256 kv_hs%8==4 Tq={tq} {q_dt:?}/{kv_dt:?} must fall back to 0-ULP T2 exact"
            );

            // 3) Offset = 8 (8-aligned): takes T1 split-K decode and matches T2 exact within tolerance.
            let mut k_pad8 = vec![0.0f32; 8];
            k_pad8.extend_from_slice(&k_vals);
            let mut v_pad8 = vec![0.0f32; 8];
            v_pad8.extend_from_slice(&v_vals);
            let k8 = Array::from_slice(&k_pad8, &[8 + kv_elems], Device::Gpu)
                .unwrap()
                .try_astype(kv_dt)
                .unwrap()
                .try_slice(0, 8, 8 + kv_elems)
                .unwrap()
                .try_reshape(&[b, hkv, tk, d])
                .unwrap();
            let v8 = Array::from_slice(&v_pad8, &[8 + kv_elems], Device::Gpu)
                .unwrap()
                .try_astype(kv_dt)
                .unwrap()
                .try_slice(0, 8, 8 + kv_elems)
                .unwrap()
                .try_reshape(&[b, hkv, tk, d])
                .unwrap();
            assert_eq!(k8.offset(), 8);
            let fast_aligned = try_fast_rel_sink_attention(&q, &k8, &v8, &rt, tk, offset, 0, extent)
                .unwrap()
                .try_astype(Dtype::F32)
                .unwrap()
                .to_vec()
                .unwrap();
            let exact_aligned = try_rel_sink_attention(&q, &k8, &v8, &rt, tk, offset, 0, extent)
                .unwrap()
                .try_astype(Dtype::F32)
                .unwrap()
                .to_vec()
                .unwrap();
            check_close(&fast_aligned, &exact_aligned, tol, tol, &format!("D=256 offset=8 Tq={tq} {q_dt:?}/{kv_dt:?}"));
        }
    }
}
