//! Unit tests of `moe`: the kernel-selection rules.

use super::*;
use crate::Device;
use reference::gguf::GgufFormat;

fn prim(a: &Array) -> Option<Prim> {
    a.pending().map(|(p, _)| p)
}

/// The kernel-selection rules: routing is always the two fused nodes; gate + up of GGUF
/// experts is one fused node exactly for decode rows (T * slots <= GATHER_QMV_MAX_ROWS)
/// with one format, else swiglu over two gathered matmuls (bits: tests/moe_ops.rs,
/// tests/gguf_moe/ops.rs).
#[test]
fn selection_rules() -> Result<()> {
    let (idx, w) = route(&Array::from_slice(&[0.0; 32], &[4, 8], Device::Cpu)?, 2, true, Dtype::F32)?;
    assert_eq!((prim(&idx), prim(&w)), (Some(Prim::RouteTopK { k: 2 }), Some(Prim::RouteWeights { norm: true })));
    let (e, n, k) = (2, 4, 32);
    let q8 = |f: GgufFormat| GgufWeight::from_blocks(&vec![0u8; e * n * f.block_bytes()], f, &[e, n, k], Device::Cpu);
    let (a, b) = (q8(GgufFormat::Q8_0)?, q8(GgufFormat::Q4_0)?);
    for (t, s, same, fused) in [(1, 8, true, true), (4, 8, true, true), (33, 1, true, false), (5, 8, true, false), (1, 8, false, false)] {
        let x = Array::from_slice(&vec![0.0; t * s * k], &[t, s, k], Device::Cpu)?;
        let ix = Array::from_indices(&vec![0; t * s], &[t, s], Device::Cpu)?;
        let y = x.try_gather_gguf_swiglu(&ix, &a, if same { &a } else { &b })?;
        assert_eq!(prim(&y), Some(if fused { Prim::GatherGgufSwiGlu(GgufFormat::Q8_0) } else { Prim::SwiGlu }), "T {t} s {s}");
    }
    // MLX-affine quantised MoE gate + up follows the identical decode-row rule
    let (wq4, sc4, bi4) = (
        Array::from_indices(&vec![0u32; e * n * (k * 4 / 32)], &[e, n, k * 4 / 32], Device::Cpu)?,
        Array::from_slice(&vec![1.0; e * n], &[e, n, 1], Device::Cpu)?,
        Array::from_slice(&vec![0.0; e * n], &[e, n, 1], Device::Cpu)?,
    );
    let wq8 = Array::from_indices(&vec![0u32; e * n * (k * 8 / 32)], &[e, n, k * 8 / 32], Device::Cpu)?;
    for (t, s, same, fused) in [(1, 8, true, true), (4, 8, true, true), (33, 1, true, false), (5, 8, true, false), (1, 8, false, false)] {
        let x = Array::from_slice(&vec![0.0; t * s * k], &[t, s, k], Device::Cpu)?;
        let ix = Array::from_indices(&vec![0; t * s], &[t, s], Device::Cpu)?;
        let up = if same { (&wq4, &sc4, &bi4, 32, 4) } else { (&wq8, &sc4, &bi4, 32, 8) };
        let y = x.try_gather_q_swiglu(&ix, (&wq4, &sc4, &bi4, 32, 4), up)?;
        assert_eq!(prim(&y), Some(if fused { Prim::GatherQSwiGlu { group: 32, bits: 4 } } else { Prim::SwiGlu }), "MLX T {t} s {s}");
    }
    // Same-format 2-D GGUF linear projections stack in `Linear::fuse`, mixed formats stay separate,
    // and stacked outputs match separate projections bit-for-bit in decode (M=1) and prefill (M=8).
    let raw_a: Vec<u8> = (0..4 * GgufFormat::Q8_0.block_bytes()).map(|i| (i * 17 + 3) as u8).collect();
    let raw_b: Vec<u8> = (0..6 * GgufFormat::Q8_0.block_bytes()).map(|i| (i * 29 + 7) as u8).collect();
    let raw_c: Vec<u8> = (0..4 * GgufFormat::Q4_0.block_bytes()).map(|i| (i * 13 + 1) as u8).collect();
    for dev in [Device::Gpu, Device::Cpu] {
        let la = crate::nn::Linear::Gguf { w: GgufWeight::from_blocks(&raw_a, GgufFormat::Q8_0, &[4, 32], dev)?, bias: None };
        let lb = crate::nn::Linear::Gguf { w: GgufWeight::from_blocks(&raw_b, GgufFormat::Q8_0, &[6, 32], dev)?, bias: None };
        let lc = crate::nn::Linear::Gguf { w: GgufWeight::from_blocks(&raw_c, GgufFormat::Q4_0, &[4, 32], dev)?, bias: None };
        assert!(crate::nn::Linear::fuse(&[&la, &lc])?.is_none(), "mixed GGUF formats stay separate");
        let stacked = crate::nn::Projections::new(vec![la, lb])?;
        assert!(matches!(stacked, crate::nn::Projections::Fused { .. }), "same-format GGUF stacks");
        let sep = crate::nn::Projections::Separate(vec![
            crate::nn::Linear::Gguf { w: GgufWeight::from_blocks(&raw_a, GgufFormat::Q8_0, &[4, 32], dev)?, bias: None },
            crate::nn::Linear::Gguf { w: GgufWeight::from_blocks(&raw_b, GgufFormat::Q8_0, &[6, 32], dev)?, bias: None },
        ]);
        for m in [1usize, 8] {
            let xv: Vec<f32> = (0..m * 32).map(|i| ((i * 7) % 19) as f32 * 0.125 - 1.0).collect();
            let x = Array::from_slice(&xv, &[m, 32], dev)?;
            let yf = stacked.forward(&x)?;
            let ys = sep.forward(&x)?;
            assert_eq!((yf[0].to_bits()?, yf[1].to_bits()?), (ys[0].to_bits()?, ys[1].to_bits()?), "GGUF fuse M {m} {dev:?}");
        }
    }
    Ok(())
}

/// Three bucketed prefill `GatherQMatmul` projections (`gate`, `up`, `down`) sharing one `idx`
/// run `moe_bucket` once instead of 3 times: 1 `moe_bucket` + 3 `gather_qmatmul` + 1 `swiglu` = 5
/// dispatches on this thread (instead of 7).
#[test]
fn shared_moe_bucket_runs_once_per_layer() -> Result<()> {
    let (e, n, k, tp, sp) = (4usize, 64usize, 64usize, 10usize, 4usize);
    let xp = Array::from_slice(&vec![0.25f32; tp * sp * k], &[tp, sp, k], Device::Gpu)?;
    let idx: Vec<u32> = (0..tp * sp).map(|i| ((i * 3) % e) as u32).collect();
    let ixp = Array::from_indices(&idx, &[tp, sp], Device::Gpu)?;
    let mk = |rows: usize, cols: usize| -> Result<(Array, Array, Array)> {
        let wq = Array::from_indices(&vec![0x1234_5678u32; e * rows * (cols * 4 / 32)], &[e, rows, cols * 4 / 32], Device::Gpu)?;
        let sc = Array::from_slice(&vec![0.125f32; e * rows * (cols / 32)], &[e, rows, cols / 32], Device::Gpu)?;
        let bi = Array::from_slice(&vec![0.0f32; e * rows * (cols / 32)], &[e, rows, cols / 32], Device::Gpu)?;
        Ok((wq, sc, bi))
    };
    let (gw, gs, gb) = mk(n, k)?;
    let (uw, us, ub) = mk(n, k)?;
    let (dw, ds, db) = mk(k, n)?;
    crate::eval(&[&xp, &ixp, &gw, &gs, &gb, &uw, &us, &ub, &dw, &ds, &db])?;
    let gate = xp.try_gather_qmatmul(&ixp, &gw, &gs, &gb, 32, 4)?;
    let up = xp.try_gather_qmatmul(&ixp, &uw, &us, &ub, 32, 4)?;
    let y = Array::try_swiglu(&gate, &up)?.try_gather_qmatmul(&ixp, &dw, &ds, &db, 32, 4)?;
    let d0 = crate::eval::LOCAL_COUNTS.with(|c| c.get().0);
    crate::eval_with(&[&y], crate::EvalOptions { fuse: false })?;
    let used = crate::eval::LOCAL_COUNTS.with(|c| c.get().0) - d0;
    assert_eq!(used, 5, "3 prefill GatherQMatmuls on one idx must share 1 moe_bucket (got {used})");
    Ok(())
}
