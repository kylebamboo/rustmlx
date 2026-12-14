//! GPU dispatch and CPU reference stream for MLX affine and GGUF quantised primitives,
//! including transposed backward matmuls (`Prim::QMatmulT`, `Prim::GgufMatmulT`,
//! docs/FP_CONTRACT_QMATMUL_T.md).

use super::{NodeEncoder, bits_of};
use crate::alloc::Storage;
use crate::array::{Array, Prim};
use crate::layout::{collapse_batch, extent};
use crate::{Dtype, Error, Result};
use kernels::metal::MTLSize;
use kernels::{MatmulParams, THREADGROUP};
use std::sync::Arc;

/// Segment slots (simdgroups) per quantised matrix-vector threadgroup, at most (`RX_QMV_SG_MAX`).
const QMV_SG_MAX: usize = 8;

/// Rows (`batch * M`) up to which forward `quantized_matmul` / `gguf_matmul` uses the
/// matrix-vector kernel (same bits).
pub(super) const QMV_MAX_ROWS: usize = 4;

/// Rows (`M`) up to which tiled forward `quantized_matmul` / `gguf_matmul` uses `32 x 64` tiles
/// (`RxMmSmall`, more threadgroups; same bits).
pub(super) const QMM_SMALL_MAX_M: usize = 192;

/// Rows (`M * batch`) above which `Prim::GgufMatmul` (`F32` input/output, `[N, K]` f32 weight
/// `<= 128 MiB`) transiently dequantises one projection at a time into `GpuBatch::dequant_scratch`
/// via `gguf_dequantize_seg16_<fmt>_f32` and runs `seg_matmul_f32`.
///
/// Measured on M3 Ultra (`Qwen4-35B-A3B` `UD-Q6_K_XL` `Q8_0` dense projections, `323` nodes):
/// because `Q8_0` (`1.0625 B/elem`) is 3.76x smaller in DRAM than an `[N, K]` `f32` buffer (`4 B/elem`),
/// writing + re-reading `[N, K]` `f32` only beats `RxGgufTile`'s single-read `Q8_0` streaming once
/// `M` exceeds ~`4096` (`64` 64-row `M`-tiles, where `64 * 1.0625 = 68 B` > `4 + 64 * 4` amortized
/// with `vec4` `float4` loads vs scalar `QS` loads, or on heavier K/IQ super-block formats at large
/// `M`). Setting `GGUF_PREFILL_DEQUANT_MIN_M = 4096` keeps `M <= 4096` on zero-scratch `gguf_qmatmul`
/// (with `RxGgufTile` deduplicated `F::seg` + contiguous `[1, T, K] -> [T, K]` batch collapse).
pub(crate) const GGUF_PREFILL_DEQUANT_MIN_M: usize = 4096;

/// Maximum transient `[N, K]` f32 weight scratch (`128 MiB`, half of `BATCH_MAX_BYTES`; `0 B`
/// persistent dequant cache).
pub(crate) const GGUF_PREFILL_DEQUANT_CAP: usize = 128 << 20;

/// Scratch bytes `[N, K]` (`f32`) when `prim` qualifies for transient prefill dequant + `seg_matmul_f32`.
pub(crate) fn gguf_prefill_dequant_bytes(prim: Prim, node: &Array, inputs: &[Array]) -> Option<usize> {
    let Prim::GgufMatmul(fmt) = prim else {
        return None;
    };
    if node.dtype() != Dtype::F32 || inputs.first()?.dtype() != Dtype::F32 {
        return None;
    }
    let x = &inputs[0];
    let nd = x.ndim();
    if nd < 2 {
        return None;
    }
    let k = x.shape()[nd - 1];
    let total_rows = x.shape()[..nd - 1].iter().try_fold(1usize, |a, &d| a.checked_mul(d))?;
    if total_rows <= GGUF_PREFILL_DEQUANT_MIN_M {
        return None;
    }
    let wq = inputs.get(1)?;
    let n = wq.shape()[0];
    let wk = wq.shape()[1].checked_mul(fmt.per_word())?;
    if wk == 0 || !wk.is_multiple_of(16) || wk != k {
        return None;
    }
    u32::try_from(n.checked_mul(k / 16)?).ok()?;
    let bytes = n.checked_mul(k)?.checked_mul(4)?;
    (bytes > 0 && bytes <= GGUF_PREFILL_DEQUANT_CAP).then_some(bytes)
}

/// Rows (`M`) up to which transposed backward `qmatmul_t` / `gguf_qmatmul_t` uses `32 x 64`
/// tiles (`RxMmSmall`, `PF = true`) instead of `64 x 64` (`RxMmBig`, `PF = false`). Both compute
/// identical bits (one `SEG = 0` FMA chain over `n = 0..N` on `R_T(dequant(W))`,
/// docs/FP_CONTRACT_QMATMUL_T.md). Measured on M3 Ultra (`Qwen3-8B` Q4_K / MLX-4bit shapes
/// `[N=12288, K=4096]` and `[N=4096, K=4096]`): `RxMmSmall` is faster through `M = 192`
/// (e.g. `M = 32`: 142 vs 246 us, `M = 128`: 278 vs 324 us, `M = 192`: 361 vs 379 us) and
/// `RxMmBig` wins from `M = 256` up (`M = 256`: 448 vs 472 us, `M = 512`: 821 vs 896 us).
pub(crate) const QMM_T_SMALL_MAX_M: usize = 192;

/// Whether a transposed quantised matmul with `m` rows per batch entry runs `RxMmSmall`.
pub(crate) const fn is_qmm_t_small(m: usize) -> bool {
    m <= QMM_T_SMALL_MAX_M
}

/// Threads per quantised matrix-vector threadgroup for contraction length `k`: one simdgroup
/// per 256-element K segment, up to `QMV_SG_MAX` (more segments run in rounds).
pub(crate) fn qmv_threads(k: usize) -> usize {
    32 * k.div_ceil(reference::linalg::QSEG).clamp(1, QMV_SG_MAX)
}

/// The grid of a quantised matmul family node: matrix-vector (`32` output columns x one
/// simdgroup per K segment, a threadgroup per row), or `32`- or `64`-row tiles.
fn dispatch_qmm(enc: &NodeEncoder, p: &MatmulParams, rows: usize, matvec: bool, small: bool) {
    let (n, m, b) = (p.n as usize, p.m as usize, p.batch as usize);
    if matvec {
        enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(32), rows, 1), MTLSize::x(qmv_threads(p.k as usize)));
    } else if small {
        let groups = MTLSize::new(n.div_ceil(MatmulParams::SMALL_TILE_N), m.div_ceil(MatmulParams::SMALL_TILE_M), b);
        enc.dispatch_threadgroups(groups, MTLSize::new(MatmulParams::SMALL_THREADS_X, MatmulParams::SMALL_THREADS_Y, 1));
    } else {
        let groups = MTLSize::new(n.div_ceil(MatmulParams::TILE_N), m.div_ceil(MatmulParams::TILE_M), b);
        enc.dispatch_threadgroups(groups, MTLSize::new(MatmulParams::THREADS_X, MatmulParams::THREADS_Y, 1));
    }
}

/// Forward `qmatmul`: `x` view `[batch.., M, K]` (batch collapsible) and `wq` `[N, words]`.
fn qmatmul_params(x: &Array, wq: &Array) -> Result<MatmulParams> {
    let nd = x.ndim();
    let nb = nd - 2;
    let to_u32 = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("qmatmul dim beyond 2^32-1".into()));
    Ok(MatmulParams {
        a_rs: x.strides()[nd - 2] as i64,
        a_cs: x.strides()[nd - 1] as i64,
        a_bs: collapse_batch(&x.shape()[..nb], &x.strides()[..nb]).ok_or_else(|| Error::Internal("qmatmul batch".into()))? as i64,
        a_off: x.offset() as i64,
        m: to_u32(x.shape()[nd - 2])?,
        n: to_u32(wq.shape()[0])?,
        k: to_u32(x.shape()[nd - 1])?,
        batch: to_u32(x.shape()[..nb].iter().product())?,
        ..MatmulParams::default()
    })
}

/// Transposed `qmatmul_t`: `g` view `[batch.., M, N]` and weight `[N, K]` -> output `[batch.., M, K]`
/// (`p.n = K` output columns, `p.k = N` contraction length).
fn qmatmul_t_params(g: &Array, n_rows: usize, k_cols: usize) -> Result<MatmulParams> {
    let nd = g.ndim();
    let nb = nd - 2;
    let to_u32 = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("qmatmul_t dim beyond 2^32-1".into()));
    Ok(MatmulParams {
        a_rs: g.strides()[nd - 2] as i64,
        a_cs: g.strides()[nd - 1] as i64,
        a_bs: collapse_batch(&g.shape()[..nb], &g.strides()[..nb]).ok_or_else(|| Error::Internal("qmatmul_t batch".into()))? as i64,
        a_off: g.offset() as i64,
        m: to_u32(g.shape()[nd - 2])?,
        n: to_u32(k_cols)?,
        k: to_u32(n_rows)?,
        batch: to_u32(g.shape()[..nb].iter().product())?,
        ..MatmulParams::default()
    })
}

pub(super) fn encode_gpu(
    (ctx, enc): (&kernels::Context, &NodeEncoder),
    prim: Prim,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    dequant_scratch: Option<&Storage>,
) -> Result<usize> {
    let n = node.size();
    let shape = node.shape();
    match prim {
        Prim::Dequantize { group, bits } => {
            let u = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("dequantize size beyond 2^32-1".into()));
            u(n)?; // the kernel's bounds guard computes rows * K in uint
            let (rows, k) = (u(shape[0])?, u(shape[1])?);
            enc.set_pipeline(&*ctx.pipeline(&format!("dequantize_{}", node.dtype().name()))?);
            for j in 0..3 {
                enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
            }
            enc.set_buffer(3, out.buffer(), 0);
            enc.set_value(4, rows);
            enc.set_value(5, k);
            enc.set_value(6, group);
            enc.set_value(7, bits);
            enc.dispatch_threads(MTLSize::x(n), MTLSize::x(THREADGROUP));
        }
        Prim::QMatmul { group, bits } => {
            let p = qmatmul_params(&inputs[0], &inputs[1])?;
            let rows = p.m as usize * p.batch as usize;
            let matvec = rows <= QMV_MAX_ROWS;
            let small = !matvec && p.m as usize <= QMM_SMALL_MAX_M;
            let kernel = match () {
                _ if matvec => format!("qmatvec{bits}_{group}"),
                _ if small => format!("qmatmul_small{bits}_{group}"),
                _ => format!("qmatmul{bits}_{group}"),
            };
            enc.set_pipeline(&*ctx.pipeline(&format!("{kernel}_{}", node.dtype().name()))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            for j in 1..4 {
                enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
            }
            enc.set_buffer(4, out.buffer(), 0);
            enc.set_bytes(5, &p.to_bytes());
            enc.set_value(6, group);
            enc.set_value(7, bits);
            dispatch_qmm(enc, &p, rows, matvec, small);
        }
        Prim::QMatmulT { group, bits } => {
            let k_cols = inputs[2].shape()[1] * group as usize;
            let p = qmatmul_t_params(&inputs[0], inputs[1].shape()[0], k_cols)?;
            let rows = p.m as usize * p.batch as usize;
            let small = is_qmm_t_small(p.m as usize);
            let kernel = if small { format!("qmatmul_t_small{bits}_{group}") } else { format!("qmatmul_t{bits}_{group}") };
            enc.set_pipeline(&*ctx.pipeline(&format!("{kernel}_{}", node.dtype().name()))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            for j in 1..4 {
                enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
            }
            enc.set_buffer(4, out.buffer(), 0);
            enc.set_bytes(5, &p.to_bytes());
            dispatch_qmm(enc, &p, rows, false, small);
        }
        Prim::GgufDequantize(fmt) => {
            let u = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("gguf dequantize size beyond 2^32-1".into()));
            u(n)?; // the kernel's bounds guard computes rows * K in uint
            let (rows, k) = (u(shape[0])?, u(shape[1])?);
            enc.set_pipeline(&*ctx.pipeline(&format!("gguf_dequantize_{}_{}", fmt.name(), node.dtype().name()))?);
            for j in 0..2 {
                enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
            }
            enc.set_buffer(2, out.buffer(), 0);
            enc.set_value(3, rows);
            enc.set_value(4, k);
            enc.dispatch_threads(MTLSize::x(n), MTLSize::x(THREADGROUP));
        }
        Prim::GgufMatmul(fmt) => {
            let mut p = qmatmul_params(&inputs[0], &inputs[1])?;
            // Collapse contiguous leading batch axes into `p.m` so `[1, T, K]` / `[B, T, K]`
            // projections share full `64 x 64` `M`-tiles instead of launching `B` separate slices.
            if p.batch > 1
                && p.m > 0
                && p.a_bs == (p.m as i64) * p.a_rs
                && let Some(flat_m) = p.batch.checked_mul(p.m)
            {
                p.m = flat_m;
                p.batch = 1;
                p.a_bs = 0;
            }
            if let Some(deq) = dequant_scratch {
                let n_segs = (p.n as usize) * (p.k as usize / 16);
                enc.set_pipeline(&*ctx.pipeline(&format!("gguf_dequantize_seg16_{}_f32", fmt.name()))?);
                for j in 1..3 {
                    enc.set_buffer(j - 1, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
                }
                enc.set_buffer(2, deq.buffer(), 0);
                enc.set_value(3, p.n);
                enc.set_value(4, p.k);
                enc.dispatch_threads(MTLSize::x(n_segs), MTLSize::x(THREADGROUP));

                p.b_rs = 1;
                p.b_cs = p.k as i64;
                p.b_bs = 0;
                p.b_off = 0;
                let pso = ctx.pipeline("seg_matmul_f32")?;
                enc.set_pipeline(&pso);
                enc.set_buffer(0, ins[0].buffer(), 0);
                enc.set_buffer(1, deq.buffer(), 0);
                enc.set_buffer(2, out.buffer(), 0);
                enc.set_bytes(3, &p.to_bytes());
                super::matmul::dispatch_seg(enc, &p, false, pso.max_total_threads_per_threadgroup())?;
                return Ok(2);
            }
            let rows = p.m as usize * p.batch as usize;
            let matvec = rows <= QMV_MAX_ROWS;
            let small = !matvec && p.m as usize <= QMM_SMALL_MAX_M;
            let kind = match () {
                _ if matvec => "qmatvec",
                _ if small => "qmatmul_small",
                _ => "qmatmul",
            };
            enc.set_pipeline(&*ctx.pipeline(&format!("gguf_{kind}_{}_{}", fmt.name(), node.dtype().name()))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            for j in 1..3 {
                enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
            }
            enc.set_buffer(3, out.buffer(), 0);
            enc.set_bytes(4, &p.to_bytes());
            dispatch_qmm(enc, &p, rows, matvec, small);
        }
        Prim::GgufMatmulT(fmt) => {
            let k_cols = inputs[1].shape()[1] * fmt.per_word();
            let p = qmatmul_t_params(&inputs[0], inputs[1].shape()[0], k_cols)?;
            let rows = p.m as usize * p.batch as usize;
            let small = is_qmm_t_small(p.m as usize);
            let kind = if small { "qmatmul_t_small" } else { "qmatmul_t" };
            enc.set_pipeline(&*ctx.pipeline(&format!("gguf_{kind}_{}_{}", fmt.name(), node.dtype().name()))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            for j in 1..3 {
                enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
            }
            enc.set_buffer(3, out.buffer(), 0);
            enc.set_bytes(4, &p.to_bytes());
            dispatch_qmm(enc, &p, rows, false, small);
        }
        p => return Err(Error::Internal(format!("{p:?} is not a quant prim"))),
    }
    Ok(1)
}

/// CPU stream of forward `x [batch.., M, K] @ W.T` (`SEG = 256`, unrounded f32 weights).
fn matmul_wt_cpu(x: &Array, w_rows: &Array, xs: &Storage, w: &[f32], nrows: usize, k: usize, odt: Dtype) -> Result<Vec<u32>> {
    let p = qmatmul_params(x, w_rows)?;
    let xb = bits_of(xs, x)?;
    let needed = extent(x.shape(), x.strides(), x.offset());
    if needed > xb.len() {
        return Err(Error::Internal(format!("input view needs {needed} elements, storage has {}", xb.len())));
    }
    let mut y = Vec::with_capacity(p.batch as usize * p.m as usize * nrows);
    for bz in 0..p.batch as usize {
        for i in 0..p.m as usize {
            for j in 0..nrows {
                let xa = |kk: usize| x.dtype().load(xb[(p.a_off + bz as i64 * p.a_bs + i as i64 * p.a_rs + kk as i64 * p.a_cs) as usize]);
                y.push(odt.store(reference::linalg::seg_dot(k, xa, |kk| w[j * k + kk])));
            }
        }
    }
    Ok(y)
}

/// CPU stream of transposed `g [batch.., M, N] @ dequantize(W [N, K])` (`SEG = 0`, `w` rounded to `odt`).
fn matmul_w_t_cpu(g: &Array, gs: &Storage, w_f32: &[f32], nrows: usize, k_cols: usize, odt: Dtype) -> Result<Vec<u32>> {
    let p = qmatmul_t_params(g, nrows, k_cols)?;
    let gb = bits_of(gs, g)?;
    let needed = extent(g.shape(), g.strides(), g.offset());
    if needed > gb.len() {
        return Err(Error::Internal(format!("input view needs {needed} elements, storage has {}", gb.len())));
    }
    let w: Vec<f32> = w_f32.iter().map(|&v| odt.load(odt.store(v))).collect();
    let mut y = Vec::with_capacity(p.batch as usize * p.m as usize * k_cols);
    for bz in 0..p.batch as usize {
        for i in 0..p.m as usize {
            for c in 0..k_cols {
                let ga = |nn: usize| g.dtype().load(gb[(p.a_off + bz as i64 * p.a_bs + i as i64 * p.a_rs + nn as i64 * p.a_cs) as usize]);
                y.push(odt.store(reference::linalg::dot_chain(nrows, ga, |nn| w[nn * k_cols + c])));
            }
        }
    }
    Ok(y)
}

pub(super) fn run_cpu(prim: Prim, node: &Array, inputs: &[Array], ins: &[Arc<Storage>]) -> Result<Vec<u32>> {
    let odt = node.dtype();
    let raw = |j: usize| -> Result<Vec<u32>> {
        let a = &inputs[j];
        let b = bits_of(&ins[j], a)?;
        let needed = extent(a.shape(), a.strides(), a.offset());
        if needed > b.len() {
            return Err(Error::Internal(format!("input view needs {needed} elements, storage has {}", b.len())));
        }
        Ok(b[a.offset()..a.offset() + a.size()].to_vec())
    };
    match prim {
        Prim::Dequantize { group, bits } | Prim::QMatmul { group, bits } | Prim::QMatmulT { group, bits } => {
            let qi = usize::from(!matches!(prim, Prim::Dequantize { .. }));
            let (wq, sc, bi) = (raw(qi)?, raw(qi + 1)?, raw(qi + 2)?);
            let (nrows, k) = (inputs[qi].shape()[0], inputs[qi + 1].shape()[1] * group as usize);
            let spec = reference::quant::QuantSpec { k, group: group as usize, bits, dt: odt };
            let w: Vec<f32> = (0..nrows * k).map(|e| reference::quant::dequant_f32(&spec, &wq, &sc, &bi, e / k, e % k)).collect();
            match prim {
                Prim::Dequantize { .. } => Ok(w.into_iter().map(|v| odt.store(v)).collect()),
                Prim::QMatmul { .. } => matmul_wt_cpu(&inputs[0], &inputs[1], &ins[0], &w, nrows, k, odt),
                _ => matmul_w_t_cpu(&inputs[0], &ins[0], &w, nrows, k, odt),
            }
        }
        Prim::GgufDequantize(fmt) | Prim::GgufMatmul(fmt) | Prim::GgufMatmulT(fmt) => {
            let qi = usize::from(!matches!(prim, Prim::GgufDequantize(_)));
            let planes = reference::gguf::Planes { qs: raw(qi)?, meta: raw(qi + 1)? };
            let (nrows, k) = (inputs[qi].shape()[0], inputs[qi].shape()[1] * fmt.per_word());
            let w: Vec<f32> = (0..nrows * k).map(|e| reference::gguf::dequant_f32(fmt, &planes, k, e / k, e % k)).collect();
            match prim {
                Prim::GgufDequantize(_) => Ok(w.into_iter().map(|v| odt.store(v)).collect()),
                Prim::GgufMatmul(_) => matmul_wt_cpu(&inputs[0], &inputs[1], &ins[0], &w, nrows, k, odt),
                _ => matmul_w_t_cpu(&inputs[0], &ins[0], &w, nrows, k, odt),
            }
        }
        p => Err(Error::Internal(format!("{p:?} is not a quant prim"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Locks the static `RxMmSmall` vs `RxMmBig` crossover rule for transposed quantised matmul
    /// (`docs/FP_CONTRACT_QMATMUL_T.md`).
    #[test]
    fn qmm_t_small_tile_rule_is_locked() {
        assert_eq!(QMM_T_SMALL_MAX_M, 192);
        for (m, want) in [(0, true), (1, true), (32, true), (192, true), (193, false), (256, false), (512, false)] {
            assert_eq!(is_qmm_t_small(m), want, "m={m}");
        }
    }

    /// Locks the static `GGUF_PREFILL_DEQUANT_MIN_M` / `GGUF_PREFILL_DEQUANT_CAP` crossover rule
    /// and verifies 0-ULP `GPU == CPU` bit-identity across `M = 4096` (`gguf_qmatmul`) and
    /// `M = 4112` (`gguf_dequantize_seg16_<fmt>_f32` + `seg_matmul_f32`).
    #[test]
    fn gguf_prefill_transient_dequant_rule_and_zero_ulp_parity() {
        use crate::gguf::GgmlType;
        use crate::{Device, GgufFormat, GgufWeight};
        assert_eq!(GGUF_PREFILL_DEQUANT_MIN_M, 4096);
        assert_eq!(GGUF_PREFILL_DEQUANT_CAP, 128 << 20);
        let (n, k) = (16usize, 256usize);
        let w_f32: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.137).sin() * 1.25).collect();
        for (fmt, ty) in [
            (GgufFormat::Q8_0, GgmlType::Q8_0),
            (GgufFormat::Q4K, GgmlType::Q4_K),
            (GgufFormat::Q6K, GgmlType::Q6_K),
            (GgufFormat::Q2K, GgmlType::Q2_K),
            (GgufFormat::IQ4XS, GgmlType::IQ4_XS),
        ] {
            let raw = crate::gguf_quantize::encode(ty, &w_f32, k, 1, None).unwrap();
            let wg = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu).unwrap();
            let wc = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Cpu).unwrap();
            for m in [4096usize, 4112] {
                let x_vals: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.071).cos() * 0.9).collect();
                for shape in [vec![m, k], vec![2, m / 2, k]] {
                    let xg = Array::from_slice(&x_vals, &shape, Device::Gpu).unwrap();
                    let xc = Array::from_slice(&x_vals, &shape, Device::Cpu).unwrap();
                    let yg = xg.try_gguf_matmul(&wg).unwrap();
                    if let Some((p, ins)) = yg.pending() {
                        assert_eq!(gguf_prefill_dequant_bytes(p, &yg, &ins).is_some(), m > 4096);
                    }
                    let yc = xc.try_gguf_matmul(&wc).unwrap();
                    assert_eq!(yg.to_bits().unwrap(), yc.to_bits().unwrap(), "0-ULP mismatch fmt={fmt:?} shape={shape:?}");
                }
            }
        }
    }
}
