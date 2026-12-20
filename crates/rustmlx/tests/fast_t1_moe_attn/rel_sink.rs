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
