#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Transposed quantised matmul VJPs (`Prim::QMatmulT`, `Prim::GgufMatmulT`,
//! `Prim::GatherQMatmulT`, `Prim::GatherGgufMatmulT`; docs/FP_CONTRACT_QMATMUL_T.md):
//! - bit-for-bit equality `GPU == CPU == dequantize_then_matmul` across MLX affine 4/8-bit
//!   (`group = 32, 64, 128`), all 12 GGUF block formats, and `F32` / `BF16` / `F16`;
//! - both `RxMmSmall` (`M <= 192`) and `RxMmBig` (`M > 192`) tile schedules, `K = 32 < BN = 64`
//!   short rows, non-tile-multiple contraction `N = 275 > 256` (`SEG = 0` single chain), strided
//!   and batched cotangents `g`;
//! - packed MoE gathered QLoRA VJPs (`GatherQMatmulT`, `GatherGgufMatmulT`) in both `small` and
//!   `big` bucketed tile regimes, including duplicate and out-of-range (`idx >= E` -> canonical
//!   NaN) expert indices;
//! - mutation checks proving both `R_T(dequant(W))` per-element rounding (on 16-bit `dt`) and
//!   unsegmented `SEG = 0` accumulation (vs 256-element segments) are load-bearing.

use reference::dtype::Dtype;
use reference::gguf::GgufFormat;
use reference::rng::Rng;
use rustmlx::grad::vjp;
use rustmlx::{Array, Device, GgufWeight, quantize};

fn bits(a: &Array) -> Vec<u32> {
    a.to_bits().unwrap()
}

fn rand_half(r: &mut Rng) -> u16 {
    let e = 5 + r.next_u32() % 11; // moderate finite f16 in [2^-10, 1]
    ((r.next_u32() & 1) << 15) as u16 | (e << 10) as u16 | (r.next_u32() & 0x3ff) as u16
}

fn f16_fields(fmt: GgufFormat) -> &'static [usize] {
    match fmt {
        GgufFormat::Q5K | GgufFormat::Q4_1 | GgufFormat::Q5_1 => &[0, 2],
        GgufFormat::Q2K => &[80, 82],
        GgufFormat::Q3K => &[108],
        GgufFormat::TQ1_0 => &[52],
        GgufFormat::TQ2_0 => &[64],
        GgufFormat::NVFP4 | GgufFormat::IQ1M => &[],
        GgufFormat::PTQ1_0 => &[26],
        _ => &[0],
    }
}

fn gguf_raw_blocks(fmt: GgufFormat, r: &mut Rng, count: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * fmt.block_bytes());
    for _ in 0..count {
        match fmt {
            GgufFormat::Q8_0 => {
                out.extend(rand_half(r).to_le_bytes());
                out.extend((0..32).map(|_| r.next_u32() as u8));
            }
            GgufFormat::Q4K => {
                out.extend(rand_half(r).to_le_bytes());
                out.extend(rand_half(r).to_le_bytes());
                out.extend((0..140).map(|_| r.next_u32() as u8));
            }
            GgufFormat::Q6K => {
                out.extend((0..208).map(|_| r.next_u32() as u8));
                out.extend(rand_half(r).to_le_bytes());
            }
            _ => {
                let mut blk: Vec<u8> = (0..fmt.block_bytes()).map(|_| r.next_u32() as u8).collect();
                for &o in f16_fields(fmt) {
                    blk[o..o + 2].copy_from_slice(&rand_half(r).to_le_bytes());
                }
                if fmt == GgufFormat::MXFP4 {
                    blk[0] = 116 + (r.next_u32() % 12) as u8; // E8M0 scale 2^-12 .. 2^-1
                }
                if fmt == GgufFormat::NVFP4 {
                    (0..4).for_each(|i| blk[i] = 0x34 + (r.next_u32() % 12) as u8); // UE4M3 scales 2^-3 .. 2^0
                }
                if fmt == GgufFormat::IQ1M {
                    // IQ1_M's f16 d lives in the top nibbles of its four scale u16s (bytes 49, 51, 53, 55)
                    let d = rand_half(r);
                    for i in 0..4 {
                        blk[49 + 2 * i] = (blk[49 + 2 * i] & 0x0f) | ((((d >> (4 * i)) & 0xf) as u8) << 4);
                    }
                }
                out.extend(blk);
            }
        }
    }
    out
}

#[test]
fn mlx_affine_qmatmul_vjp_matches_dequantize_then_matmul_bit_for_bit() {
    let mut r = Rng::new(2026);
    for bits_q in [4u32, 8] {
        for group in [32usize, 64, 128] {
            // Test K = group (including K = 32 < BN = 64!), N = 275 (> 256, non-multiple of 16),
            // and both RxMmSmall (M = 1, 7, 192) and RxMmBig (M = 195)
            let k = group;
            let n = 275usize;
            let wv: Vec<f32> = (0..n * k).map(|_| r.uniform(-0.8, 0.8)).collect();
            for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
                let w_cpu = Array::from_slice(&wv, &[n, k], Device::Cpu).unwrap().astype(dt);
                let (wq_c, sc_c, bi_c) = quantize(&w_cpu, group, bits_q).unwrap();
                let (wq_g, sc_g, bi_g) = (wq_c.on(Device::Gpu), sc_c.on(Device::Gpu), bi_c.on(Device::Gpu));

                for m in [1usize, 7, 192, 195] {
                    let xv: Vec<f32> = (0..m * k).map(|_| r.uniform(-1.0, 1.0)).collect();
                    let gv: Vec<f32> = (0..m * n).map(|_| r.uniform(-1.0, 1.0)).collect();

                    let x_g = Array::from_slice(&xv, &[m, k], Device::Gpu).unwrap().astype(dt);
                    let g_g = Array::from_slice(&gv, &[m, n], Device::Gpu).unwrap().astype(dt);
                    let (_, dx_g) = vjp(
                        |p| Ok(vec![p[0].try_quantized_matmul(&wq_g, &sc_g, &bi_g, group, bits_q)?]),
                        std::slice::from_ref(&x_g),
                        std::slice::from_ref(&g_g),
                    )
                    .unwrap();

                    let x_c = x_g.on(Device::Cpu);
                    let g_c = g_g.on(Device::Cpu);
                    let (_, dx_c) = vjp(
                        |p| Ok(vec![p[0].try_quantized_matmul(&wq_c, &sc_c, &bi_c, group, bits_q)?]),
                        std::slice::from_ref(&x_c),
                        std::slice::from_ref(&g_c),
                    )
                    .unwrap();

                    let w_deq = Array::try_dequantize(&wq_g, &sc_g, &bi_g, group, bits_q).unwrap();
                    let want = g_g.try_matmul(&w_deq).unwrap();

                    let got_g = bits(&dx_g[0]);
                    assert_eq!(got_g, bits(&dx_c[0]), "QMatmulT GPU != CPU (bits={bits_q}, group={group}, {dt:?}, M={m})");
                    assert_eq!(got_g, bits(&want), "QMatmulT != dequantize-then-matmul (bits={bits_q}, group={group}, {dt:?}, M={m})");
                }

                // Strided transposed cotangent g (`a_rs = 1, a_cs = M`) + 3-D batched g `[2, 5, N]`
                let m = 9usize;
                let gt_v: Vec<f32> = (0..n * m).map(|_| r.uniform(-1.0, 1.0)).collect();
                let g_strided = Array::from_slice(&gt_v, &[n, m], Device::Gpu).unwrap().astype(dt).t();
                let x_dummy = Array::scalar(0.0, Device::Gpu).unwrap().astype(dt).broadcast_to(&[m, k]);
                let (_, dx_st) = vjp(
                    |p| Ok(vec![p[0].try_quantized_matmul(&wq_g, &sc_g, &bi_g, group, bits_q)?]),
                    std::slice::from_ref(&x_dummy),
                    std::slice::from_ref(&g_strided),
                )
                .unwrap();
                let w_deq = Array::try_dequantize(&wq_g, &sc_g, &bi_g, group, bits_q).unwrap();
                assert_eq!(bits(&dx_st[0]), bits(&g_strided.try_matmul(&w_deq).unwrap()), "strided g mismatch");

                let gb_v: Vec<f32> = (0..2 * 5 * n).map(|_| r.uniform(-1.0, 1.0)).collect();
                let g_batched = Array::from_slice(&gb_v, &[2, 5, n], Device::Gpu).unwrap().astype(dt);
                let xb_dummy = Array::scalar(0.0, Device::Gpu).unwrap().astype(dt).broadcast_to(&[2, 5, k]);
                let (_, dx_b) = vjp(
                    |p| Ok(vec![p[0].try_quantized_matmul(&wq_g, &sc_g, &bi_g, group, bits_q)?]),
                    std::slice::from_ref(&xb_dummy),
                    std::slice::from_ref(&g_batched),
                )
                .unwrap();
                assert_eq!(bits(&dx_b[0]), bits(&g_batched.try_matmul(&w_deq).unwrap()), "3-D batched g mismatch");
            }
        }
    }
}

#[test]
fn gguf_all_12_formats_vjp_matches_dequantize_then_matmul_bit_for_bit() {
    let mut r = Rng::new(3031);
    for fmt in GgufFormat::ALL {
        // K = one block (32 for 32-elem formats -> tests K = 32 < 64; 256 for K-quants / IQ4_XS),
        // N = 275 (> 256, non-multiple of 16)
        let k = fmt.block_elems();
        let n = 275usize;
        let raw = gguf_raw_blocks(fmt, &mut r, n * (k / fmt.block_elems()));
        let w_gpu = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu).unwrap();
        let w_cpu = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Cpu).unwrap();

        for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
            let w_deq = w_gpu.try_dequantize(dt).unwrap();
            for m in [7usize, 195] {
                let xv: Vec<f32> = (0..m * k).map(|_| r.uniform(-1.0, 1.0)).collect();
                let gv: Vec<f32> = (0..m * n).map(|_| r.uniform(-1.0, 1.0)).collect();

                let x_g = Array::from_slice(&xv, &[m, k], Device::Gpu).unwrap().astype(dt);
                let g_g = Array::from_slice(&gv, &[m, n], Device::Gpu).unwrap().astype(dt);
                let (_, dx_g) = vjp(|p| Ok(vec![p[0].try_gguf_matmul(&w_gpu)?]), std::slice::from_ref(&x_g), std::slice::from_ref(&g_g)).unwrap();

                let x_c = x_g.on(Device::Cpu);
                let g_c = g_g.on(Device::Cpu);
                let (_, dx_c) = vjp(|p| Ok(vec![p[0].try_gguf_matmul(&w_cpu)?]), std::slice::from_ref(&x_c), std::slice::from_ref(&g_c)).unwrap();

                let want = g_g.try_matmul(&w_deq).unwrap();
                let got_g = bits(&dx_g[0]);
                assert_eq!(got_g, bits(&dx_c[0]), "GgufMatmulT GPU != CPU ({fmt:?}, {dt:?}, M={m})");
                assert_eq!(got_g, bits(&want), "GgufMatmulT != gguf_dequantize-then-matmul ({fmt:?}, {dt:?}, M={m})");
            }
        }
    }
}

#[test]
fn moe_gather_qmatmul_t_and_gguf_t_match_dequantize_gather_matmul_bit_for_bit() {
    let mut r = Rng::new(4049);
    let (e, n) = (3usize, 263usize); // non-multiple of 16, > 256 (`SEG = 0` check)

    // Both `small` (rows = 5 * 2 = 10 <= 3 * 48 = 144) and `big` (rows = 75 * 2 = 150 > 144)
    for (t_tok, slots) in [(5usize, 2usize), (75, 2)] {
        let mut idx_v: Vec<u32> = (0..t_tok * slots).map(|i| ((i * 5 + 1) % e) as u32).collect();
        idx_v[1] = 99; // out-of-range expert index -> canonical NaN row

        // 1. MLX 4-bit experts (K = 32 < BN = 64)
        let k_mlx = 32usize;
        let wv: Vec<f32> = (0..e * n * k_mlx).map(|_| r.uniform(-0.7, 0.7)).collect();
        for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
            let w_flat = Array::from_slice(&wv, &[e * n, k_mlx], Device::Cpu).unwrap().astype(dt);
            let (wq_f, sc_f, bi_f) = quantize(&w_flat, 32, 4).unwrap();
            let wq_c = wq_f.reshape(&[e, n, wq_f.shape()[1]]);
            let sc_c = sc_f.reshape(&[e, n, sc_f.shape()[1]]);
            let bi_c = bi_f.reshape(&[e, n, bi_f.shape()[1]]);
            let (wq_g, sc_g, bi_g) = (wq_c.on(Device::Gpu), sc_c.on(Device::Gpu), bi_c.on(Device::Gpu));

            let gv: Vec<f32> = (0..t_tok * slots * n).map(|_| r.uniform(-1.0, 1.0)).collect();
            let g_g = Array::from_slice(&gv, &[t_tok, slots, n], Device::Gpu).unwrap().astype(dt);
            let idx_g = Array::from_indices(&idx_v, &[t_tok, slots], Device::Gpu).unwrap();
            let x_g = Array::scalar(0.0, Device::Gpu).unwrap().astype(dt).broadcast_to(&[t_tok, slots, k_mlx]);

            let (_, dx_g) = vjp(
                |p| Ok(vec![p[0].try_gather_qmatmul(&idx_g, &wq_g, &sc_g, &bi_g, 32, 4)?]),
                std::slice::from_ref(&x_g),
                std::slice::from_ref(&g_g),
            )
            .unwrap();

            let x_c = x_g.on(Device::Cpu);
            let g_c = g_g.on(Device::Cpu);
            let idx_c = idx_g.on(Device::Cpu);
            let (_, dx_c) = vjp(
                |p| Ok(vec![p[0].try_gather_qmatmul(&idx_c, &wq_c, &sc_c, &bi_c, 32, 4)?]),
                std::slice::from_ref(&x_c),
                std::slice::from_ref(&g_c),
            )
            .unwrap();

            let wt = Array::try_dequantize(&wq_f.on(Device::Gpu), &sc_f.on(Device::Gpu), &bi_f.on(Device::Gpu), 32, 4)
                .unwrap()
                .reshape(&[e, n, k_mlx])
                .transpose(&[0, 2, 1]);
            let want = g_g.try_gather_matmul(&idx_g, &wt).unwrap();

            let got = bits(&dx_g[0]);
            assert_eq!(got, bits(&dx_c[0]), "GatherQMatmulT GPU != CPU ({dt:?}, T={t_tok})");
            assert_eq!(got, bits(&want), "GatherQMatmulT != dequantize-gather_matmul ({dt:?}, T={t_tok})");
        }

        // 2. GGUF Q4_K experts (K = 256)
        let fmt = GgufFormat::Q4K;
        let k_gg = 256usize;
        let raw = gguf_raw_blocks(fmt, &mut r, e * n * (k_gg / fmt.block_elems()));
        let gw_g = GgufWeight::from_blocks(&raw, fmt, &[e, n, k_gg], Device::Gpu).unwrap();
        let gw_c = GgufWeight::from_blocks(&raw, fmt, &[e, n, k_gg], Device::Cpu).unwrap();
        let gw_flat = GgufWeight::from_blocks(&raw, fmt, &[e * n, k_gg], Device::Gpu).unwrap();

        for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
            let gv: Vec<f32> = (0..t_tok * slots * n).map(|_| r.uniform(-1.0, 1.0)).collect();
            let g_g = Array::from_slice(&gv, &[t_tok, slots, n], Device::Gpu).unwrap().astype(dt);
            let idx_g = Array::from_indices(&idx_v, &[t_tok, slots], Device::Gpu).unwrap();
            let x_g = Array::scalar(0.0, Device::Gpu).unwrap().astype(dt).broadcast_to(&[t_tok, slots, k_gg]);

            let (_, dx_g) = vjp(
                |p| Ok(vec![p[0].try_gather_gguf_matmul(&idx_g, &gw_g)?]),
                std::slice::from_ref(&x_g),
                std::slice::from_ref(&g_g),
            )
            .unwrap();

            let x_c = x_g.on(Device::Cpu);
            let g_c = g_g.on(Device::Cpu);
            let idx_c = idx_g.on(Device::Cpu);
            let (_, dx_c) = vjp(
                |p| Ok(vec![p[0].try_gather_gguf_matmul(&idx_c, &gw_c)?]),
                std::slice::from_ref(&x_c),
                std::slice::from_ref(&g_c),
            )
            .unwrap();

            let wt = gw_flat.try_dequantize(dt).unwrap().reshape(&[e, n, k_gg]).transpose(&[0, 2, 1]);
            let want = g_g.try_gather_matmul(&idx_g, &wt).unwrap();

            let got = bits(&dx_g[0]);
            assert_eq!(got, bits(&dx_c[0]), "GatherGgufMatmulT GPU != CPU ({dt:?}, T={t_tok})");
            assert_eq!(got, bits(&want), "GatherGgufMatmulT != dequantize-gather_matmul ({dt:?}, T={t_tok})");
        }
    }
}

#[test]
fn rounding_to_dtype_and_unsegmented_chain_are_both_load_bearing() {
    let mut r = Rng::new(5051);
    let (m, n, k) = (4usize, 512usize, 64usize);
    let wv: Vec<f32> = (0..n * k).map(|_| r.uniform(-0.9, 0.9)).collect();
    let gv: Vec<f32> = (0..m * n).map(|_| r.uniform(-1.0, 1.0)).collect();

    // 1. On BF16, omitting R_bf16 on dequantised weights diverges from dequantize-then-matmul
    let w_bf = Array::from_slice(&wv, &[n, k], Device::Gpu).unwrap().astype(Dtype::BF16);
    let (wq, sc, bi) = quantize(&w_bf, 32, 4).unwrap();
    let g_bf = Array::from_slice(&gv, &[m, n], Device::Gpu).unwrap().astype(Dtype::BF16);
    let x_bf = Array::scalar(0.0, Device::Gpu).unwrap().astype(Dtype::BF16).broadcast_to(&[m, k]);
    let (_, dx_bf) = vjp(|p| Ok(vec![p[0].try_quantized_matmul(&wq, &sc, &bi, 32, 4)?]), std::slice::from_ref(&x_bf), std::slice::from_ref(&g_bf)).unwrap();
    let unrounded_w = Array::try_dequantize(&wq, &sc.astype(Dtype::F32), &bi.astype(Dtype::F32), 32, 4).unwrap();
    let unrounded_dx = g_bf.astype(Dtype::F32).try_matmul(&unrounded_w).unwrap().astype(Dtype::BF16);
    assert_ne!(bits(&dx_bf[0]), bits(&unrounded_dx), "omitting R_bf16 on dequantised weights must diverge");

    // 2. On F32 with N = 512 (> 256), segmented SEG = 256 diverges from SEG = 0 dot_chain
    let raw = gguf_raw_blocks(GgufFormat::Q8_0, &mut r, n * (k / 32));
    let gw = GgufWeight::from_blocks(&raw, GgufFormat::Q8_0, &[n, k], Device::Gpu).unwrap();
    let g_f32 = Array::from_slice(&gv, &[m, n], Device::Gpu).unwrap();
    let x_f32 = Array::scalar(0.0, Device::Gpu).unwrap().broadcast_to(&[m, k]);
    let (_, dx_f32) = vjp(|p| Ok(vec![p[0].try_gguf_matmul(&gw)?]), std::slice::from_ref(&x_f32), std::slice::from_ref(&g_f32)).unwrap();
    let w_deq_v = gw.try_dequantize(Dtype::F32).unwrap().to_vec().unwrap();
    let mut seg256_bits = Vec::with_capacity(m * k);
    for i in 0..m {
        for c in 0..k {
            let v = reference::linalg::seg_dot(n, |nn| gv[i * n + nn], |nn| w_deq_v[nn * k + c]);
            seg256_bits.push(Dtype::F32.store(v));
        }
    }
    assert_ne!(bits(&dx_f32[0]), seg256_bits, "SEG = 256 mutant must diverge from SEG = 0 at N = 512");
}
