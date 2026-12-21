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
        // Set leading f16 d (and dmin/m where present) to small finite values.
        // IQ2/IQ3 lattice grids have integer magnitudes up to 43..62, so use d = 2^-7 (0x2000)
        // to keep dequantized weights in realistic [-1.5, 1.5] range.
        if matches!(
            fmt,
            GgufFormat::IQ2XXS | GgufFormat::IQ2XS | GgufFormat::IQ2S | GgufFormat::IQ3XXS | GgufFormat::IQ3S
        ) {
            blk[0] = 0x00;
            blk[1] = 0x20; // 0.0078125
        } else {
            blk[0] = 0x00;
            blk[1] = 0x30; // 0.125
        }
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
        (GgufFormat::IQ2XXS, GgmlType::IQ2_XXS),
        (GgufFormat::IQ2XS, GgmlType::IQ2_XS),
        (GgufFormat::IQ2S, GgmlType::IQ2_S),
        (GgufFormat::IQ3XXS, GgmlType::IQ3_XXS),
        (GgufFormat::IQ3S, GgmlType::IQ3_S),
        (GgufFormat::MXFP4, GgmlType::MXFP4),
        (GgufFormat::NVFP4, GgmlType::NVFP4),
        (GgufFormat::Q1_0, GgmlType::Q1_0),
        (GgufFormat::Q2_0, GgmlType::Q2_0),
        (GgufFormat::PTQ1_0, GgmlType::PTQ1_0),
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
            } else if matches!(
                fmt,
                GgufFormat::IQ2XXS
                    | GgufFormat::IQ2XS
                    | GgufFormat::IQ2S
                    | GgufFormat::IQ3XXS
                    | GgufFormat::IQ3S
            ) {
                &[1, 4, 8, 65]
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
    // Exercise multi-superblock (K=512) load_sb/seg_sb transitions for IQ2/IQ3 formats.
    let (n2, k2) = (37usize, 512usize);
    let w2_f32 = vec![0.0f32; n2 * k2];
    for (fmt, ty) in [
        (GgufFormat::IQ2XXS, GgmlType::IQ2_XXS),
        (GgufFormat::IQ2XS, GgmlType::IQ2_XS),
        (GgufFormat::IQ2S, GgmlType::IQ2_S),
        (GgufFormat::IQ3XXS, GgmlType::IQ3_XXS),
        (GgufFormat::IQ3S, GgmlType::IQ3_S),
    ] {
        let raw = raw_blocks_for(fmt, ty, &w2_f32, n2, k2);
        let wg = GgufWeight::from_blocks(&raw, fmt, &[n2, k2], Device::Gpu).unwrap();
        for m in [1usize, 17] {
            let x_vals: Vec<f32> = (0..m * k2).map(|i| ((i as f32) * 0.053).sin() * 0.5).collect();
            let x = Array::from_slice(&x_vals, &[m, k2], Device::Gpu).unwrap();
            let fast = x.try_fast_gguf_matmul(&wg).unwrap().to_vec().unwrap();
            let exact = x.try_gguf_matmul(&wg).unwrap().to_vec().unwrap();
            check_close(&fast, &exact, 1.5e-2, 5e-3, &format!("{fmt:?} F32 M={m} N={n2} K={k2}"));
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

/// Random blocks of an interleaved format (Q4_0, Q4_K, Q5_K, Q6_K) with moderate finite f16 scale fields.
fn random_il(fmt: GgufFormat, r: &mut reference::rng::Rng, n_blocks: usize) -> Vec<u8> {
    let (bytes, d_offs): (usize, &[usize]) = match fmt {
        GgufFormat::Q6K => (210, &[208]),
        GgufFormat::Q4_0 => (18, &[0]),
        _ => (fmt.block_bytes(), &[0, 2]),
    };
    let mut raw = Vec::with_capacity(n_blocks * bytes);
    for _ in 0..n_blocks {
        let mut b: Vec<u8> = (0..bytes).map(|_| r.next_u32() as u8).collect();
        for &o in d_offs {
            let h = 0x2000u16 | (r.next_u32() & 0x3ff) as u16; // about 2^-9 .. 2^-8
            b[o..o + 2].copy_from_slice(&h.to_le_bytes());
        }
        raw.extend(b);
    }
    raw
}

/// The single-token Q4_K / Q5_K / Q6_K / Q4_0 decode kernels (`t1_gguf_q4k_qmv`, `t1_gguf_q4k_act`, and the q5k / q6k / q40 twins; one per schedule the
/// dispatcher picks by shape) against the exact tier, for every activation dtype, odd row counts,
/// batched rows and a misaligned activation view (which takes the generic kernel).
#[test]
fn t1_interleaved_decode_kernels_match_t2_exact_on_every_schedule() {
    for fmt in [GgufFormat::Q4K, GgufFormat::Q5K, GgufFormat::Q6K, GgufFormat::Q4_0] {
        il_decode_kernels(fmt);
    }
}

#[allow(clippy::unwrap_used)] // test helper
fn il_decode_kernels(fmt: GgufFormat) {
    let mut r = reference::rng::Rng::new(0x51c4);
    let unit = if fmt == GgufFormat::Q4_0 { 32 } else { 256 }; // block elements (Q4_0: odd block counts too)
    // (n, k): 2x2 (narrow), 6x2, 6x1 (k >= 16384), 3x4 (n >= 65536); odd n leaves partial threadgroups
    let shapes: &[(usize, usize)] = if unit == 32 {
        &[(5, 96), (1, 32), (4101, 224), (4100, 16384), (65537, 64), (37, 352)]
    } else {
        &[(5, 256), (1, 512), (4101, 768), (4100, 16384), (65537, 256)]
    };
    for &(n, k) in shapes {
        let raw = random_il(fmt, &mut r, n * k / unit);
        let w = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu).unwrap();
        let xv: Vec<f32> = (0..3 * k + 1).map(|_| r.uniform(-1.0, 1.0)).collect();
        let wd = w.try_dequantize(Dtype::F32).unwrap().to_vec().unwrap();
        // per output: sum |w||x| over k (activations rounded to dt are within 1 ulp of these), the scale of its rounding error
        let mag = |x: &[f32], row: usize| (0..k).map(|c| (wd[row * k + c] * x[c]).abs()).sum::<f32>().max(1e-3);
        for (dt, tol) in [(Dtype::F32, 2e-5f32), (Dtype::F16, 2e-3), (Dtype::BF16, 1.6e-2)] {
            for batch in [1usize, 3] {
                let x = Array::from_slice(&xv[..batch * k], &[batch, 1, k], Device::Gpu).unwrap().try_astype(dt).unwrap();
                let want = x.try_gguf_matmul(&w).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let got = x.try_fast_gguf_matmul(&w).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    let scale = mag(&xv[(i / n) * k..(i / n + 1) * k], i % n);
                    assert!((g - w).abs() <= tol * scale, "{fmt:?} qmv n {n} k {k} {dt:?} batch {batch} [{i}]: {g} vs {w} (scale {scale})");
                }
            }
            // an activation row starting at an odd element: not 16-byte vectors, generic kernel
            let big = Array::from_slice(&xv[..k + 1], &[1, k + 1], Device::Gpu).unwrap().try_astype(dt).unwrap();
            let xo = big.try_slice(-1, 1, k + 1).unwrap();
            let want = xo.try_gguf_matmul(&w).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let got = xo.try_fast_gguf_matmul(&w).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            assert!(got.iter().zip(&want).enumerate().all(|(i, (g, w))| (g - w).abs() <= tol * mag(&xv[1..=k], i)), "{fmt:?} qmv misaligned x n {n} k {k} {dt:?}");
        }
        // a row slice starting at an odd row: the slice's word offset is not a multiple of 4 words for a 212-byte
        // Q6_K row, so the kernels' vector loads must tolerate 4-byte alignment
        if n >= 3 {
            let sl = w.try_slice_rows(1, n - 1).unwrap();
            let x = Array::from_slice(&xv[..k], &[1, 1, k], Device::Gpu).unwrap();
            let want = x.try_gguf_matmul(&sl).unwrap().to_vec().unwrap();
            let got = x.try_fast_gguf_matmul(&sl).unwrap().to_vec().unwrap();
            assert_eq!(got.len(), n - 2);
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!((g - w).abs() <= 2e-5 * mag(&xv[..k], i + 1), "{fmt:?} sliced qmv n {n} k {k} [{i}]: {g} vs {w}");
            }
        }
    }
    // fused gate/up: rows of the weight are [gate; up], SwiGLU and GeGLU
    for (n, k) in if unit == 32 { [(7usize, 96usize), (130, 1024)] } else { [(7, 256), (130, 1024)] } {
        let raw = random_il(fmt, &mut r, 2 * n * k / unit);
        let w = GgufWeight::from_blocks(&raw, fmt, &[2 * n, k], Device::Gpu).unwrap();
        let xv: Vec<f32> = (0..2 * k).map(|_| r.uniform(-1.0, 1.0)).collect();
        let wd = w.try_dequantize(Dtype::F32).unwrap().to_vec().unwrap();
        // the largest sum |w||x| over the gate and up rows: the scale of the matvec rounding error
        let mag = wd.chunks(k).map(|row| row.iter().zip(&xv).map(|(a, b)| (a * b).abs()).sum::<f32>()).fold(1e-3f32, f32::max);
        // the fused kernel on an odd-row slice of [gate; up] (shape [2 * (n - 1), k], gate = rows 1..n)
        let sl = w.try_slice_rows(1, 2 * n - 1).unwrap();
        let x = Array::from_slice(&xv[..k], &[1, k], Device::Gpu).unwrap();
        let gu = x.try_gguf_matmul(&sl).unwrap();
        let m = n - 1;
        let want = Array::try_swiglu(&gu.try_slice(-1, 0, m).unwrap(), &gu.try_slice(-1, m, 2 * m).unwrap()).unwrap().to_vec().unwrap();
        let got = x.try_fast_gguf_act(&sl, false).unwrap().to_vec().unwrap();
        let scale = want.iter().fold(1e-3f32, |a, v| a.max(v.abs()));
        assert!(got.iter().zip(&want).all(|(g, w)| (g - w).abs() <= 1e-4 * scale), "{fmt:?} sliced act n {n} k {k}");
        for dt in [Dtype::F32, Dtype::BF16] {
            for (rows, geglu) in [(1usize, false), (1, true), (2, false)] {
                let x = Array::from_slice(&xv[..rows * k], &[rows, k], Device::Gpu).unwrap().try_astype(dt).unwrap();
                let gu = x.try_gguf_matmul(&w).unwrap().try_astype(Dtype::F32).unwrap();
                let (g, u) = (gu.try_slice(-1, 0, n).unwrap(), gu.try_slice(-1, n, 2 * n).unwrap());
                let want = if geglu { rustmlx::gemma4::geglu(&g, &u).unwrap() } else { Array::try_swiglu(&g, &u).unwrap() }.to_vec().unwrap();
                let got = x.try_fast_gguf_act(&w, geglu).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let scale = want.iter().fold(0.0f32, |a, v| a.max(v.abs())).max(mag * mag * 1e-3).max(1e-3);
                let tol = if dt == Dtype::F32 { 1e-4 } else { 3e-2 };
                for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                    assert!((a - b).abs() <= tol * scale, "{fmt:?} act n {n} k {k} {dt:?} rows {rows} geglu {geglu} [{i}]: {a} vs {b}");
                }
            }
        }
    }
}

/// A massive activation at an element whose Q4_0 weight is exactly zero (`q = 8`): the decode kernel must not
/// let `8 * x` and `sum(x)` cancel (the regrouped `sum(q * x) - 8 * sum(x)` of a first version did: Muse 1.5
/// Q4_0 decode drifted to a mean KL of 7.7e-4 against the exact tier on tokens with such activations).
#[test]
#[allow(clippy::unwrap_used)]
fn t1_q4_0_decode_does_not_cancel_on_a_massive_activation() {
    let mut r = reference::rng::Rng::new(0x3a55);
    let (n, k) = (64usize, 2048usize);
    let mut raw = random_il(GgufFormat::Q4_0, &mut r, n * k / 32);
    for row in 0..n {
        raw[row * (k / 32) * 18 + 2] = (raw[row * (k / 32) * 18 + 2] & 0xf0) | 8; // element 0 of the row: q = 8, weight 0
    }
    let w = GgufWeight::from_blocks(&raw, GgufFormat::Q4_0, &[n, k], Device::Gpu).unwrap();
    let mut xv: Vec<f32> = (0..k).map(|_| r.uniform(-1.0, 1.0)).collect();
    xv[0] = 2.0e4;
    let wd = w.try_dequantize(Dtype::F32).unwrap().to_vec().unwrap();
    let x = Array::from_slice(&xv, &[1, 1, k], Device::Gpu).unwrap();
    let want = x.try_gguf_matmul(&w).unwrap().to_vec().unwrap();
    let got = x.try_fast_gguf_matmul(&w).unwrap().to_vec().unwrap();
    for (i, (g, w_)) in got.iter().zip(&want).enumerate() {
        let scale = (0..k).map(|c| (wd[i * k + c] * xv[c]).abs()).sum::<f32>();
        assert!((g - w_).abs() <= 2e-6 * scale, "row {i}: {g} vs {w_} (scale {scale})");
    }
}

/// Massive activation over an exact-zero weight in `Q4_K`, `Q5_K`, and `Q6_K`: both the plain decode
/// matvec (`t1_gguf_q{4,5,6}k_qmv`) and the fused gate/up activation (`t1_gguf_q{4,5,6}k_act`) must
/// match T2 Exact without catastrophic cancellation (the regrouped `d * sc * sum(q * x) - dmin * m * sum(x)`
/// and `sum(q * x) - 32 * sum(x)` forms drifted by `1.6e-5..3.2e-5` of scale at `x[0] = 6e4`).
#[test]
#[allow(clippy::unwrap_used)]
fn t1_k_quants_decode_do_not_cancel_on_a_massive_activation() {
    let mut r = reference::rng::Rng::new(0x3a57);
    let (n, k) = (64usize, 2048usize);
    let nsb = k / 256;
    for fmt in [GgufFormat::Q4K, GgufFormat::Q5K, GgufFormat::Q6K] {
        let mut raw = random_il(fmt, &mut r, n * nsb);
        let bsz = fmt.block_bytes();
        for row in 0..n {
            let blk = &mut raw[row * nsb * bsz..row * nsb * bsz + bsz];
            match fmt {
                GgufFormat::Q4K => {
                    // dmin = 8 * d (exponent +3 in f16), sc = 48, m = 48, q[0] = 8 => w[0] = d * 48 * 8 - 8*d * 48 = 0.0
                    let d_bits = u16::from_le_bytes([blk[0], blk[1]]);
                    let dmin_bits = d_bits + (3 << 10);
                    blk[2..4].copy_from_slice(&dmin_bits.to_le_bytes());
                    blk[4] = (blk[4] & 0xc0) | 48;
                    blk[8] = (blk[8] & 0xc0) | 48;
                    blk[16] = (blk[16] & 0xf0) | 8;
                }
                GgufFormat::Q5K => {
                    // dmin = 16 * d (exponent +4 in f16), sc = 48, m = 48, q[0] = 16 => w[0] = d * 48 * 16 - 16*d * 48 = 0.0
                    let d_bits = u16::from_le_bytes([blk[0], blk[1]]);
                    let dmin_bits = d_bits + (4 << 10);
                    blk[2..4].copy_from_slice(&dmin_bits.to_le_bytes());
                    blk[4] = (blk[4] & 0xc0) | 48;
                    blk[8] = (blk[8] & 0xc0) | 48;
                    blk[16] |= 1;
                    blk[48] &= 0xf0;
                }
                GgufFormat::Q6K => {
                    // q[0] = 32 (lo = 0, hi = 2) with non-zero scale => w[0] = d * sc * (32 - 32) = 0.0
                    blk[0] &= 0xf0;
                    blk[128] = (blk[128] & 0xfc) | 2;
                    blk[192] = 64;
                }
                _ => unreachable!(),
            }
        }
        let w = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu).unwrap();
        let wd = w.try_dequantize(Dtype::F32).unwrap().to_vec().unwrap();
        for row in 0..n {
            assert_eq!(wd[row * k], 0.0, "{fmt:?} row {row}: element 0 must be exact zero");
        }
        let mut xv: Vec<f32> = (0..k).map(|_| r.uniform(-1.0, 1.0)).collect();
        xv[0] = 6.0e4;
        let x = Array::from_slice(&xv, &[1, 1, k], Device::Gpu).unwrap();
        let want = x.try_gguf_matmul(&w).unwrap().to_vec().unwrap();
        let got = x.try_fast_gguf_matmul(&w).unwrap().to_vec().unwrap();
        for (i, (g, w_)) in got.iter().zip(&want).enumerate() {
            let scale = (0..k).map(|c| (wd[i * k + c] * xv[c]).abs()).sum::<f32>();
            assert!(
                (g - w_).abs() <= 2e-6 * scale,
                "{fmt:?} qmv row {i}: {g} vs {w_} diff={} (tol={}, scale={scale})",
                (g - w_).abs(),
                2e-6 * scale
            );
        }
        // Fused gate/up SwiGLU (`t1_gguf_q{4,5,6}k_act`): rows 0..n/2 = gate, n/2..n = up
        let x2 = Array::from_slice(&xv, &[1, k], Device::Gpu).unwrap();
        let half = n / 2;
        let gu = x2.try_gguf_matmul(&w).unwrap();
        let want_act = Array::try_swiglu(&gu.try_slice(-1, 0, half).unwrap(), &gu.try_slice(-1, half, n).unwrap())
            .unwrap()
            .to_vec()
            .unwrap();
        let got_act = x2.try_fast_gguf_act(&w, false).unwrap().to_vec().unwrap();
        let act_scale = want_act.iter().fold(1e-3f32, |a, v| a.max(v.abs()));
        for (i, (g, w_)) in got_act.iter().zip(&want_act).enumerate() {
            assert!(
                (g - w_).abs() <= 1e-5 * act_scale,
                "{fmt:?} act row {i}: {g} vs {w_} (scale={act_scale})"
            );
        }
    }
}

/// The decode kernels of the formats that decode to f32 weights directly (no regrouped `sum(q * x) - c * sum(x)`
/// algebra) stay exact on a massive activation at an element whose weight is zero.
#[test]
#[allow(clippy::unwrap_used)]
fn t1_new_formats_decode_does_not_cancel_on_a_massive_activation() {
    let mut r = reference::rng::Rng::new(0x3a56);
    let (n, k) = (64usize, 2048usize);
    for (fmt, ty) in [(GgufFormat::NVFP4, GgmlType::NVFP4), (GgufFormat::Q2_0, GgmlType::Q2_0), (GgufFormat::PTQ1_0, GgmlType::PTQ1_0), (GgufFormat::Q1_0, GgmlType::Q1_0)] {
        let mut wf: Vec<f32> = (0..n * k).map(|_| r.uniform(-1.0, 1.0)).collect();
        (0..n).for_each(|row| wf[row * k] = 0.0);
        let raw = rustmlx::gguf_quantize::encode(ty, &wf, k, 1, None).unwrap();
        let w = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu).unwrap();
        let mut xv: Vec<f32> = (0..k).map(|_| r.uniform(-1.0, 1.0)).collect();
        xv[0] = 2.0e4;
        let wd = w.try_dequantize(Dtype::F32).unwrap().to_vec().unwrap();
        let x = Array::from_slice(&xv, &[1, 1, k], Device::Gpu).unwrap();
        let want = x.try_gguf_matmul(&w).unwrap().to_vec().unwrap();
        let got = x.try_fast_gguf_matmul(&w).unwrap().to_vec().unwrap();
        for (i, (g, w_)) in got.iter().zip(&want).enumerate() {
            let scale = (0..k).map(|c| (wd[i * k + c] * xv[c]).abs()).sum::<f32>();
            assert!((g - w_).abs() <= 2e-6 * scale, "{fmt:?} row {i}: {g} vs {w_} (scale {scale})");
        }
    }
}
