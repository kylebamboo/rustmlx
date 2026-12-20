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
/// matrix-vector family (`rx_qmv_row` / `rx_qmv_mr`, 0-ULP identical bits to tiled `rx_mm_tiles`).
///
/// Measured on M3 Ultra across 8 SLC-busting shapes (16-24 distinct layer buffers or full `lm_head`):
/// - GGUF `Q8_0 [2048, 4096]`: `M=16` `mr2` 92.9 vs `small` 497.8 us (5.36x);
/// - GGUF `Q8_0 / Q6_K / Q4_K [6144, 2048]`: `M=16` `mr4` 116.3 / 146.1 / 119.3 vs `small` 248.8 / 257.0 / 248.5 us;
/// - GGUF `Q8_0 [18432, 2048]`: `M=16` `mr4` 286.5 vs `small` 460.6 us;
/// - GGUF `Q8_0 [248320, 2048]`: `M=16` `mr4` 3588.0 vs `small` 4525.2 us (`M=20`: 4486.0 vs 4471.9 us crossover);
/// - MLX 4-bit BF16 `[6144, 2560]` & `[151936, 2560]`: `M=16` `mr2` 141.0 vs 257.5 us & 3169.4 vs 3581.1 us (`M=20`: 3855.5 vs 3686.0 us crossover).
pub(super) const QMV_MAX_ROWS: usize = 16;

/// Minimum 32-column threadgroups (`ceil(N / 32)`) required to switch from `Mr1` (`2 * ceil(N/32)`
/// TGs) to `Mr2` (`ceil(N/32)` TGs) at `rows == 2` so all 80 M3 Ultra GPU cores stay occupied
/// (`[2048, 4096]` `64` groups: `Mr1` 28.1 vs `Mr2` 32.2 us; `[6144, 2048]` `192` groups:
/// `Mr2` 31.8-37.8 vs `Mr1` 35.3-47.8 us; `[248320, 2048]` `7760` groups: `Mr2` 718.4 vs `Mr1` 1367.2 us).
pub(crate) const QMV_MR2_MIN_COL_GROUPS_AT_M2: usize = 160;

/// Minimum total threadgroups (`ceil(N / 32) * ceil(rows / 4)`) required for GGUF `3 <= rows <= 16`
/// to switch from `Mr2` (`XSTAGE = 256`) to `Mr4` (`XSTAGE = 128`):
/// - `[2048, 4096]` (`64 * 4 = 256 < 576`): `Mr2` beats `Mr4` across `M = 3..16` (32.7-92.9 vs 40.6-93.5 us);
/// - `[6144, 2048]` (`192` col groups): `Mr2` wins `M = 3..8` (`M=4`: 46.1-54.3 vs 48.0-61.6 us;
///   `M=6`: 59.7-75.1 vs 70.8-87.6 us), while `Mr4` wins from `M = 12..16` (`192 * 3 = 576 >= 576`:
///   116.3-146.1 vs 118.8-161.1 us);
/// - `[18432, 2048]` (`576 >= 576`) & `[248320, 2048]` (`7760 >= 576`): `Mr4` wins `M = 3..16`
///   (`M=4` `[248320, 2048]`: `Mr4` 927.8 vs `Mr2` 1407.9 vs `Mr1` 2723.1 us, 2.94x speedup).
pub(crate) const QMV_MR4_MIN_TGS: usize = 576;

/// Rows (`M`) up to which tiled forward `quantized_matmul` / `gguf_matmul` uses `32 x 64` tiles
/// (`RxMmSmall`, more threadgroups; same bits).
pub(super) const QMM_SMALL_MAX_M: usize = 192;

/// Maximum output columns (`N`) for single-row GGUF `gguf_qmatvec_n8` (`COLS = 8`, `4 * nsg`
/// K-segments per round): expands narrow projections such as Qwen4 `HcMixer::down_inject`
/// (`[260, 8192]`: `9` -> `33` TGs and `4` -> `1` K-rounds), `indexer.k_proj` (`[128, 2048]`:
/// `4` -> `16` TGs), and `attn_k/v` (`[512, 2048]`: `16` -> `64` TGs) across M3 Ultra's 80 cores.
pub(crate) const QMV_N8_MAX_N: usize = 1024;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum QmmSchedule {
    Mr1N8,
    Mr1,
    Mr2,
    Mr4,
    TiledSmall,
    TiledBig,
}

/// Static kernel selection for forward MLX affine `Prim::QMatmul` (0-ULP identical bits).
pub(crate) const fn affine_qmm_schedule(rows: usize, m: usize, n: usize) -> QmmSchedule {
    let col_groups = n.div_ceil(32);
    if rows <= 1 || (rows == 2 && col_groups < QMV_MR2_MIN_COL_GROUPS_AT_M2) {
        QmmSchedule::Mr1
    } else if rows <= QMV_MAX_ROWS {
        QmmSchedule::Mr2
    } else if m <= QMM_SMALL_MAX_M {
        QmmSchedule::TiledSmall
    } else {
        QmmSchedule::TiledBig
    }
}

/// Static kernel selection for forward `Prim::GgufMatmul` when not using transient prefill dequant
/// (0-ULP identical bits).
pub(crate) const fn gguf_qmm_schedule(rows: usize, m: usize, n: usize) -> QmmSchedule {
    let col_groups = n.div_ceil(32);
    if rows == 1 && n <= QMV_N8_MAX_N {
        QmmSchedule::Mr1N8
    } else if rows <= 1 || (rows == 2 && col_groups < QMV_MR2_MIN_COL_GROUPS_AT_M2) {
        QmmSchedule::Mr1
    } else if rows <= QMV_MAX_ROWS {
        if rows >= 3 && col_groups * rows.div_ceil(4) >= QMV_MR4_MIN_TGS {
            QmmSchedule::Mr4
        } else {
            QmmSchedule::Mr2
        }
    } else if m <= QMM_SMALL_MAX_M {
        QmmSchedule::TiledSmall
    } else {
        QmmSchedule::TiledBig
    }
}

/// Collapses contiguous leading batch axes into `p.m` so `[1, T, K]` / `[B, T, K]` projections
/// share full multi-row / tiled M-blocks instead of launching `B` separate slices.
fn collapse_contiguous_batch(p: &mut MatmulParams) {
    if p.batch > 1
        && p.m > 0
        && p.a_bs == (p.m as i64) * p.a_rs
        && let Some(flat_m) = p.batch.checked_mul(p.m)
    {
        p.m = flat_m;
        p.batch = 1;
        p.a_bs = 0;
    }
}

/// Profile label for `Prim::QMatmul`, matching `encode_gpu`'s collapsed-batch schedule.
pub(super) fn affine_profile_label(x: &Array, wq: &Array) -> &'static str {
    let Ok(mut p) = qmatmul_params(x, wq) else {
        return "qmatmul";
    };
    collapse_contiguous_batch(&mut p);
    let rows = p.m as usize * p.batch as usize;
    match affine_qmm_schedule(rows, p.m as usize, p.n as usize) {
        QmmSchedule::Mr1N8 | QmmSchedule::Mr1 | QmmSchedule::Mr2 | QmmSchedule::Mr4 => "qmatvec",
        QmmSchedule::TiledSmall => "qmatmul(small)",
        QmmSchedule::TiledBig => "qmatmul",
    }
}

/// Format-aware row threshold (`M * batch`) above which `Prim::GgufMatmul` (`F32` input/output,
/// `[N, K]` f32 weight `<= 128 MiB`) transiently dequantises once into `GpuBatch::dequant_scratch`
/// via `gguf_dequantize_seg16_<fmt>_f32` and runs `seg_matmul_f32`:
/// - `Q8_0` / `Q4_0` / `Q4_1` / `Q5_0` / `Q5_1`: `4096` (cheap 32-elem blocks; streaming wins at `M <= 4096`),
/// - `Q4_K`: `1024`,
/// - `Q6_K` / `Q5_K` / `Q3_K` / `Q2_K` / `IQ*`: `512` (dequantise once per `2048` prefill chunk instead of `32x`).
pub(crate) const fn gguf_prefill_dequant_min_m(fmt: reference::gguf::GgufFormat) -> usize {
    use reference::gguf::GgufFormat::{Q4_0, Q4_1, Q4K, Q5_0, Q5_1, Q8_0};
    match fmt {
        Q8_0 | Q4_0 | Q4_1 | Q5_0 | Q5_1 => 4096,
        Q4K => 1024,
        _ => 512,
    }
}

/// Maximum transient `[N, K]` f32 weight scratch (`128 MiB`, half of `BATCH_MAX_BYTES`; `0 B`
/// persistent dequant cache).
pub(crate) const GGUF_PREFILL_DEQUANT_CAP: usize = 128 << 20;

/// Scratch bytes `[N, K]` (`f32`) when `prim` qualifies for transient prefill dequant + `seg_matmul_f32`.
pub(crate) fn gguf_prefill_dequant_bytes(prim: Prim, node: &Array, inputs: &[Array]) -> Option<usize> {
    let fmt = match prim {
        Prim::GgufMatmul(fmt) => fmt,
        // Fused T1 simdgroup_matrix GGUF GEMM dequantizes directly into threadgroup SRAM with zero
        // global-memory scratch buffer; only exotic IQ2/IQ3 formats still use transient dequant.
        Prim::FastGgufMatmul(fmt) if !super::fast_quant::supports_t1_fused_gguf(fmt) => fmt,
        _ => return None,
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
    if total_rows <= gguf_prefill_dequant_min_m(fmt) {
        return None;
    }
    let wq = inputs.get(1)?;
    let n = wq.shape()[0];
    let wk = fmt.k_of_qs_row(wq.shape()[1])?;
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

/// Threads per `gguf_qmatvec_n8` (`COLS = 8`) threadgroup for contraction length `k`: each
/// 32-lane simdgroup processes 4 segments (`1024` K elements) per round, up to `QMV_SG_MAX`.
pub(crate) fn qmv_n8_threads(k: usize) -> usize {
    32 * k.div_ceil(reference::linalg::QSEG).div_ceil(4).clamp(1, QMV_SG_MAX)
}

/// The grid of a forward (`SEG = 256`) quantised matmul family node: matrix-vector (`32` output
/// columns x one simdgroup per K segment, a threadgroup per `1`, `2`, or `4` rows; or `8` columns
/// x `4` segments per simdgroup on narrow single-row GGUF), `32 x 64`
/// (`RxMmSmall`, `16 x 8` threads), or `64 x 64` (`RxMmSeg64`, `16 x 16` threads).
fn dispatch_qmm(enc: &NodeEncoder, p: &MatmulParams, rows: usize, sched: QmmSchedule) {
    let (n, m, b) = (p.n as usize, p.m as usize, p.batch as usize);
    match sched {
        QmmSchedule::Mr1N8 => {
            enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(8), rows, 1), MTLSize::x(qmv_n8_threads(p.k as usize)));
        }
        QmmSchedule::Mr1 => {
            enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(32), rows, 1), MTLSize::x(qmv_threads(p.k as usize)));
        }
        QmmSchedule::Mr2 => {
            enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(32), rows.div_ceil(2), 1), MTLSize::x(qmv_threads(p.k as usize)));
        }
        QmmSchedule::Mr4 => {
            enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(32), rows.div_ceil(4), 1), MTLSize::x(qmv_threads(p.k as usize)));
        }
        QmmSchedule::TiledSmall => {
            let groups = MTLSize::new(n.div_ceil(MatmulParams::SMALL_TILE_N), m.div_ceil(MatmulParams::SMALL_TILE_M), b);
            enc.dispatch_threadgroups(groups, MTLSize::new(MatmulParams::SMALL_THREADS_X, MatmulParams::SMALL_THREADS_Y, 1));
        }
        QmmSchedule::TiledBig => {
            let groups = MTLSize::new(n.div_ceil(MatmulParams::TILE_N), m.div_ceil(MatmulParams::TILE_M), b);
            enc.dispatch_threadgroups(groups, MTLSize::new(MatmulParams::THREADS_X, MatmulParams::SEG_THREADS_Y, 1));
        }
    }
}

/// The grid of a transposed (`SEG = 0`) quantised matmul node (`RxMmSmall` `16 x 8` or `RxMmBig` `16 x 8`).
fn dispatch_qmm_t(enc: &NodeEncoder, p: &MatmulParams, small: bool) {
    let (n, m, b) = (p.n as usize, p.m as usize, p.batch as usize);
    if small {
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

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_gpu(
    (ctx, enc): (&kernels::Context, &NodeEncoder),
    prim: Prim,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    dequant_scratch: Option<&Storage>,
    scratch: &mut Vec<Arc<Storage>>,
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
            let mut p = qmatmul_params(&inputs[0], &inputs[1])?;
            collapse_contiguous_batch(&mut p);
            let rows = p.m as usize * p.batch as usize;
            let sched = affine_qmm_schedule(rows, p.m as usize, p.n as usize);
            let kernel = match sched {
                QmmSchedule::Mr1 => format!("qmatvec{bits}_{group}"),
                QmmSchedule::Mr2 => format!("qmatvec_mr2_{bits}_{group}"),
                QmmSchedule::Mr1N8 | QmmSchedule::Mr4 => {
                    return Err(Error::Internal("affine qmatvec_n8/mr4 is not instantiated".into()));
                }
                QmmSchedule::TiledSmall => format!("qmatmul_small{bits}_{group}"),
                QmmSchedule::TiledBig => format!("qmatmul{bits}_{group}"),
            };
            enc.set_pipeline(&*ctx.pipeline(&format!("{kernel}_{}", node.dtype().name()))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            for j in 1..4 {
                enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
            }
            enc.set_buffer(4, out.buffer(), 0);
            enc.set_bytes(5, &p.to_bytes());
            dispatch_qmm(enc, &p, rows, sched);
        }
        Prim::QMatmulT { group, bits } => {
            let k_cols = inputs[2].shape()[1] * group as usize;
            let p = qmatmul_t_params(&inputs[0], inputs[1].shape()[0], k_cols)?;
            let small = is_qmm_t_small(p.m as usize);
            let kernel = if small { format!("qmatmul_t_small{bits}_{group}") } else { format!("qmatmul_t{bits}_{group}") };
            enc.set_pipeline(&*ctx.pipeline(&format!("{kernel}_{}", node.dtype().name()))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            for j in 1..4 {
                enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
            }
            enc.set_buffer(4, out.buffer(), 0);
            enc.set_bytes(5, &p.to_bytes());
            dispatch_qmm_t(enc, &p, small);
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
        Prim::GgufMatmul(fmt) | Prim::FastGgufMatmul(fmt) => {
            let mut p = qmatmul_params(&inputs[0], &inputs[1])?;
            collapse_contiguous_batch(&mut p);
            if matches!(prim, Prim::FastGgufMatmul(_)) {
                let dispatches =
                    super::fast_quant::try_encode_gpu(ctx, enc, fmt, &p, node, inputs, ins, out, scratch)?;
                if dispatches > 0 {
                    return Ok(dispatches);
                }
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
                let pso = ctx.pipeline(&format!("{}_f32", super::matmul::seg_kernel(&p, true)))?;
                enc.set_pipeline(&pso);
                enc.set_buffer(0, ins[0].buffer(), 0);
                enc.set_buffer(1, deq.buffer(), 0);
                enc.set_buffer(2, out.buffer(), 0);
                enc.set_bytes(3, &p.to_bytes());
                super::matmul::dispatch_seg(enc, &p, true, pso.max_total_threads_per_threadgroup())?;
                return Ok(2);
            }
            let rows = p.m as usize * p.batch as usize;
            let sched = gguf_qmm_schedule(rows, p.m as usize, p.n as usize);
            let kind = match sched {
                QmmSchedule::Mr1N8 => "qmatvec_n8",
                QmmSchedule::Mr1 => "qmatvec",
                QmmSchedule::Mr2 => "qmatvec_mr2",
                QmmSchedule::Mr4 => "qmatvec_mr4",
                QmmSchedule::TiledSmall => "qmatmul_small",
                QmmSchedule::TiledBig => "qmatmul",
            };
            enc.set_pipeline(&*ctx.pipeline(&format!("gguf_{kind}_{}_{}", fmt.name(), node.dtype().name()))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            for j in 1..3 {
                enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
            }
            enc.set_buffer(3, out.buffer(), 0);
            enc.set_bytes(4, &p.to_bytes());
            dispatch_qmm(enc, &p, rows, sched);
        }
        Prim::GgufMatmulT(fmt) => {
            let k_cols = fmt.k_of_qs_row(inputs[1].shape()[1]).ok_or_else(|| Error::Internal(format!("{fmt:?}: qs row width {}", inputs[1].shape()[1])))?;
            let p = qmatmul_t_params(&inputs[0], inputs[1].shape()[0], k_cols)?;
            let small = is_qmm_t_small(p.m as usize);
            let kind = if small { "qmatmul_t_small" } else { "qmatmul_t" };
            enc.set_pipeline(&*ctx.pipeline(&format!("gguf_{kind}_{}_{}", fmt.name(), node.dtype().name()))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            for j in 1..3 {
                enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
            }
            enc.set_buffer(3, out.buffer(), 0);
            enc.set_bytes(4, &p.to_bytes());
            dispatch_qmm_t(enc, &p, small);
        }
        p => return Err(Error::Internal(format!("{p:?} is not a quant prim"))),
    }
    Ok(1)
}

/// CPU stream of forward `x [batch.., M, K] @ W.T` (`SEG = 256`, unrounded f32 weights).
fn matmul_wt_cpu(x: &Array, w_rows: &Array, xs: &Storage, w: &[f32], nrows: usize, k: usize, odt: Dtype) -> Result<Vec<u32>> {
    let p = qmatmul_params(x, w_rows)?;
    let xb = bits_of(xs, x)?;
    if extent(x.shape(), x.strides(), x.offset()) > xb.len() {
        return Err(Error::Internal("input view exceeds storage".into()));
    }
    let (batch, m, xdt) = (p.batch as usize, p.m as usize, x.dtype());
    let xr: Vec<f32> = if k == 0 {
        vec![]
    } else {
        (0..batch * m * k)
            .map(|e| xdt.load(xb[(p.a_off + (e / k / m) as i64 * p.a_bs + ((e / k) % m) as i64 * p.a_rs + (e % k) as i64 * p.a_cs) as usize]))
            .collect()
    };
    Ok(reference::linalg::seg_matmul_wt_store(&xr, w, batch * m, nrows, k, odt))
}

/// CPU stream of transposed `g [batch.., M, N] @ dequantize(W [N, K])` (`SEG = 0`, `w` rounded to `odt`).
fn matmul_w_t_cpu(g: &Array, gs: &Storage, w_f32: &[f32], nrows: usize, k_cols: usize, odt: Dtype) -> Result<Vec<u32>> {
    let p = qmatmul_t_params(g, nrows, k_cols)?;
    let gb = bits_of(gs, g)?;
    if extent(g.shape(), g.strides(), g.offset()) > gb.len() {
        return Err(Error::Internal("input view exceeds storage".into()));
    }
    let (batch, m, gdt) = (p.batch as usize, p.m as usize, g.dtype());
    let gr: Vec<f32> = if nrows == 0 {
        vec![]
    } else {
        (0..batch * m * nrows)
            .map(|e| gdt.load(gb[(p.a_off + (e / nrows / m) as i64 * p.a_bs + ((e / nrows) % m) as i64 * p.a_rs + (e % nrows) as i64 * p.a_cs) as usize]))
            .collect()
    };
    Ok(reference::linalg::matmul_w_t_store(&gr, w_f32, batch * m, nrows, k_cols, odt))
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
            let w = reference::linalg::par_generate(nrows * k, 8, |e| reference::quant::dequant_f32(&spec, &wq, &sc, &bi, e / k, e % k));
            match prim {
                Prim::Dequantize { .. } => Ok(w.into_iter().map(|v| odt.store(v)).collect()),
                Prim::QMatmul { .. } => matmul_wt_cpu(&inputs[0], &inputs[1], &ins[0], &w, nrows, k, odt),
                _ => matmul_w_t_cpu(&inputs[0], &ins[0], &w, nrows, k, odt),
            }
        }
        Prim::GgufDequantize(fmt) | Prim::GgufMatmul(fmt) | Prim::FastGgufMatmul(fmt) | Prim::GgufMatmulT(fmt) => {
            let qi = usize::from(!matches!(prim, Prim::GgufDequantize(_)));
            let planes = reference::gguf::Planes { qs: raw(qi)?, meta: if fmt.interleaved() { Vec::new() } else { raw(qi + 1)? } };
            let (nrows, k) = (inputs[qi].shape()[0], fmt.k_of_qs_row(inputs[qi].shape()[1]).ok_or_else(|| Error::Internal(format!("{fmt:?}: qs row width {}", inputs[qi].shape()[1])))?);
            let w = reference::linalg::par_generate(nrows * k, 8, |e| reference::gguf::dequant_f32(fmt, &planes, k, e / k, e % k));
            match prim {
                Prim::GgufDequantize(_) => Ok(w.into_iter().map(|v| odt.store(v)).collect()),
                Prim::GgufMatmul(_) | Prim::FastGgufMatmul(_) => matmul_wt_cpu(&inputs[0], &inputs[1], &ins[0], &w, nrows, k, odt),
                _ => matmul_w_t_cpu(&inputs[0], &ins[0], &w, nrows, k, odt),
            }
        }
        p => Err(Error::Internal(format!("{p:?} is not a quant prim"))),
    }
}
