//! Tier T1 fused GGUF `simdgroup_matrix` GEMM tests (`ExecMode::Fast`).
//! Verifies all 12 fused GGUF formats across `F32`/`F16`/`BF16` and edge shapes against the
//! T2 `Exact` reference, plus autodiff refusal and T2 `0-ULP` preservation.

use rustmlx::gguf::GgmlType;
use rustmlx::{Array, Device, Dtype, GgufFormat, GgufWeight};

fn check_close(got: &[f32], want: &[f32], abs_tol: f32, rel_tol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(g.is_finite(), "{label}[{i}]: non-finite got={g}");
        let diff = (g - w).abs();
        let scale = w.abs().max(1.0);
        let rel = diff / scale;
        max_abs = max_abs.max(diff);
        max_rel = max_rel.max(rel);
        assert!(
            diff <= abs_tol + rel_tol * w.abs(),
            "{label}[{i}]: got={g} want={w} diff={diff} (abs_tol={abs_tol} rel_tol={rel_tol})"
        );
    }
    let _ = (max_abs, max_rel);
}

fn raw_blocks_for(fmt: GgufFormat, ty: GgmlType, w_f32: &[f32], n: usize, k: usize) -> Vec<u8> {
    if let Ok(raw) = rustmlx::gguf_quantize::encode(ty, w_f32, k, 1, None) {
        return raw;
    }
    // Synthetic valid GGUF blocks with safe f16 scales (0x3400 = 0.25, 0x3000 = 0.125) for formats
    // without a CPU encoder, verified bit-by-bit against the T2 GGUF kernel.
    let n_blocks = n * (k / fmt.block_elems());
    let bsz = fmt.block_bytes();
    let mut out = vec![0u8; n_blocks * bsz];
    for bi in 0..n_blocks {
        let blk = &mut out[bi * bsz..(bi + 1) * bsz];
        // Set leading f16 d (and dmin/m where present) to small finite values
        blk[0] = 0x00;
        blk[1] = 0x30; // 0.125
        if bsz >= 4 {
            blk[2] = 0x00;
            blk[3] = 0x2c; // 0.0625
        }
        for (j, byte) in blk.iter_mut().enumerate().skip(4) {
            *byte = ((bi * 37 + j * 13 + 7) & 0xff) as u8;
        }
        // For Q3_K / Q6_K where d is at the end of the block, also set the trailing 2 bytes to 0.0625
        if matches!(fmt, GgufFormat::Q3K | GgufFormat::Q6K) {
            blk[bsz - 2] = 0x00;
            blk[bsz - 1] = 0x2c;
        }
    }
    out
}

#[test]
fn t1_fused_gguf_all_12_formats_match_t2_exact() {
    let formats = [
        (GgufFormat::Q8_0, GgmlType::Q8_0),
        (GgufFormat::Q4K, GgmlType::Q4_K),
        (GgufFormat::Q6K, GgmlType::Q6_K),
        (GgufFormat::Q4_0, GgmlType::Q4_0),
        (GgufFormat::Q4_1, GgmlType::Q4_1),
        (GgufFormat::Q5_0, GgmlType::Q5_0),
        (GgufFormat::Q5_1, GgmlType::Q5_1),
        (GgufFormat::Q2K, GgmlType::Q2_K),
        (GgufFormat::Q3K, GgmlType::Q3_K),
        (GgufFormat::Q5K, GgmlType::Q5_K),
        (GgufFormat::IQ4NL, GgmlType::IQ4_NL),
        (GgufFormat::IQ4XS, GgmlType::IQ4_XS),
    ];

    let (n, k) = (71usize, 256usize);
    let w_f32: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.137).sin() * 0.8).collect();
    let ms = [1usize, 7, 8, 17, 32, 65, 129];

    for (fmt, ty) in formats {
        let raw = raw_blocks_for(fmt, ty, &w_f32, n, k);
        let wg = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu).unwrap();

        for (dt, abs_tol, rel_tol) in [
            (Dtype::F32, 1e-2, 5e-3),
            (Dtype::F16, 1e-2, 5e-3),
            (Dtype::BF16, 3e-2, 2.5e-2),
        ] {
            // Test all edge M values for Q8_0/Q4K/Q6K, and representative M={8, 65} for the rest
            let m_list: &[usize] = if matches!(fmt, GgufFormat::Q8_0 | GgufFormat::Q4K | GgufFormat::Q6K) {
                &ms
            } else {
                &[8, 65]
            };
            for &m in m_list {
                let x_vals: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.071 + 0.3).cos() * 0.5).collect();
                let x = Array::from_slice(&x_vals, &[m, k], Device::Gpu)
                    .unwrap()
                    .try_astype(dt)
                    .unwrap();
                let fast = x
                    .try_fast_gguf_matmul(&wg)
                    .unwrap()
                    .try_astype(Dtype::F32)
                    .unwrap()
                    .to_vec()
                    .unwrap();
                let exact = x
                    .try_gguf_matmul(&wg)
                    .unwrap()
                    .try_astype(Dtype::F32)
                    .unwrap()
                    .to_vec()
                    .unwrap();
                check_close(&fast, &exact, abs_tol, rel_tol, &format!("{fmt:?} {dt:?} M={m} N={n} K={k}"));
            }
        }
    }
}

#[test]
fn t1_fused_gguf_batched_autodiff_refusal_and_t2_exact_lock() {
    let (n, k) = (64usize, 512usize);
    let w_f32: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.113).sin() * 0.6).collect();
    let raw = rustmlx::gguf_quantize::encode(GgmlType::Q4_K, &w_f32, k, 1, None).unwrap();
    let wg = GgufWeight::from_blocks(&raw, GgufFormat::Q4K, &[n, k], Device::Gpu).unwrap();
    let wc = GgufWeight::from_blocks(&raw, GgufFormat::Q4K, &[n, k], Device::Cpu).unwrap();

    // Batched 3D input [2, 17, 512]
    let x_vals: Vec<f32> = (0..2 * 17 * k).map(|i| ((i as f32) * 0.043).cos() * 0.5).collect();
    let xg = Array::from_slice(&x_vals, &[2, 17, k], Device::Gpu).unwrap();
    let xc = Array::from_slice(&x_vals, &[2, 17, k], Device::Cpu).unwrap();

    let fast = xg.try_fast_gguf_matmul(&wg).unwrap().to_vec().unwrap();
    let exact_gpu = xg.try_gguf_matmul(&wg).unwrap();
    let exact_cpu = xc.try_gguf_matmul(&wc).unwrap();
    assert_eq!(exact_gpu.to_bits().unwrap(), exact_cpu.to_bits().unwrap(), "T2 GGUF must remain 0-ULP GPU==CPU");
    check_close(&fast, &exact_cpu.to_vec().unwrap(), 1e-2, 5e-3, "Q4K F32 batched [2, 17, 512]");

    // Autodiff refusal on FastGgufMatmul
    let err = rustmlx::grad::value_and_grad(
        |xs| xs[0].try_fast_gguf_matmul(&wg)?.try_sum(-1)?.try_sum(-1)?.try_sum(-1),
        &[xg],
    );
    assert!(err.is_err(), "FastGgufMatmul must reject autodiff");
}
