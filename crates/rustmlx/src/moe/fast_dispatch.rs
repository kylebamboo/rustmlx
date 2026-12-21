//! Tier T1 batched MoE `simdgroup_matrix` dispatch (`ExecMode::Fast`).
//! Consumes the existing deterministic `moe_bucket` tile list (`sc`) for `Prim::FastGatherMatmul`
//! and `Prim::FastGatherGgufMatmul`.

use crate::alloc::Storage;
use crate::array::{Array, Prim};
use crate::eval::fast_quant::supports_t1_fused_gguf;
use crate::{Error, Result};
use kernels::metal::MTLSize;
use kernels::{GatherParams, MatmulParams, THREADGROUP};
use std::sync::Arc;

/// Dispatch a bucketed T1 MoE kernel using GPU indirect args `{want_gx, n_active_items, 1}` when
/// `want_gx` matches one of the 4 slots written by `moe_bucket` (zero empty TGs, zero CPU sync),
/// falling back to a host-sized `max_items` grid otherwise.
fn dispatch_bucketed(
    enc: &crate::eval::NodeEncoder<'_>,
    sc: &Storage,
    ind_off: usize,
    gx: [u32; 4],
    want_gx: usize,
    max_items: usize,
    tg_threads: usize,
) {
    if let Some(slot) = gx.iter().position(|&g| g as usize == want_gx && g > 0) {
        enc.dispatch_threadgroups_indirect(sc.buffer(), ind_off + slot * 12, MTLSize::x(tg_threads));
    } else {
        enc.dispatch_threadgroups(MTLSize::new(want_gx, max_items, 1), MTLSize::x(tg_threads));
    }
}

/// Try to encode a bucketed T1 MoE matmul (`Prim::FastGatherMatmul` or `Prim::FastGatherGgufMatmul`)
/// using hardware `simdgroup_matrix` (`256` threads `64x64x64` or `128` threads `32x64x32`).
/// Returns `Ok(true)` if encoded, or `Ok(false)` to fall back to the T2 bucketed kernel.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_encode_bucketed(
    ctx: &kernels::Context,
    enc: &crate::eval::NodeEncoder<'_>,
    prim: Prim,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    sc: &Storage,
    ind_off: usize,
    gx: [u32; 4],
    p: &mut GatherParams,
    n: usize,
    max_items: usize,
    small: bool,
) -> Result<bool> {
    if !ctx.caps.simdgroup_f16_f32 || p.k == 0 {
        return Ok(false);
    }
    let (variant, tg_threads) = if small { ("mm32", 128usize) } else { ("mm64", 256usize) };
    match prim {
        Prim::FastGatherGgufMatmul(fmt) if supports_t1_fused_gguf(fmt) => {
            let rows = (p.t as usize) * (p.kk as usize);
            let sparse_qmv = rows <= (p.e as usize).saturating_mul(super::FAST_GATHER_BUCKET_QMV_MAX_PER_EXPERT)
                && (p.k as usize).is_multiple_of(32);
            if sparse_qmv {
                let kname = format!("t1_moe_gguf_bucket_qmv_{}_{}", fmt.name(), node.dtype().name());
                enc.set_pipeline(&*ctx.pipeline(&kname)?);
                enc.set_buffer(0, ins[0].buffer(), 0);
                for j in 2..4 {
                    enc.set_buffer(j - 1, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
                }
                enc.set_buffer(3, ins[0].buffer(), 0);
                enc.set_buffer(4, out.buffer(), 0);
                enc.set_bytes(5, &p.to_bytes());
                enc.set_buffer(7, sc.buffer(), 0);
                dispatch_bucketed(enc, sc, ind_off, gx, n.div_ceil(8), max_items, 128);
                return Ok(true);
            }
            let kname = format!("t1_moe_gguf_{variant}_{}_{}", fmt.name(), node.dtype().name());
            enc.set_pipeline(&*ctx.pipeline(&kname)?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            for j in 2..4 {
                enc.set_buffer(j - 1, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
            }
            enc.set_buffer(4, out.buffer(), 0);
            enc.set_bytes(5, &p.to_bytes());
            enc.set_buffer(7, sc.buffer(), 0);
            dispatch_bucketed(enc, sc, ind_off, gx, n.div_ceil(64), max_items, tg_threads);
            Ok(true)
        }
        Prim::FastGatherMatmul => {
            let w = &inputs[2];
            let ws = w.strides();
            (p.w_es, p.w_ns, p.w_ks, p.w_off) = (ws[0] as i64, ws[1] as i64, ws[2] as i64, w.offset() as i64);
            let tag = crate::eval::matmul::dtype_tag(inputs[0].dtype(), node.dtype());
            let kname = format!("t1_moe_dense_{variant}_{tag}");
            enc.set_pipeline(&*ctx.pipeline(&kname)?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, ins[2].buffer(), 0);
            enc.set_buffer(4, out.buffer(), 0);
            enc.set_bytes(5, &p.to_bytes());
            enc.set_buffer(7, sc.buffer(), 0);
            dispatch_bucketed(enc, sc, ind_off, gx, n.div_ceil(64), max_items, tg_threads);
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Encode `Prim::FastGatherGgufMatmul(fmt)` decode rows (`rows < FAST_GATHER_BUCKET_MIN_ROWS`)
/// with the T1 coalesced K-parallel `t1_moe_gguf_qmv` kernel (`0` SRAM, `0` TG barriers).
#[allow(clippy::too_many_arguments)]
pub(super) fn try_encode_qmv(
    ctx: &kernels::Context,
    enc: &crate::eval::NodeEncoder<'_>,
    fmt: reference::gguf::GgufFormat,
    dt: crate::Dtype,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    p: &GatherParams,
    n: usize,
    k: usize,
    rows: usize,
) -> Result<bool> {
    if !ctx.caps.simdgroup_f16_f32 || !supports_t1_fused_gguf(fmt) || !k.is_multiple_of(32) {
        return Ok(false);
    }
    let kname = format!("t1_moe_gguf_qmv_{}_{}", fmt.name(), dt.name());
    enc.set_pipeline(&*ctx.pipeline(&kname)?);
    enc.set_buffer(0, ins[0].buffer(), 0);
    for j in 2..4 {
        enc.set_buffer(j - 1, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
    }
    enc.set_buffer(3, ins[0].buffer(), 0);
    enc.set_buffer(4, out.buffer(), 0);
    enc.set_bytes(5, &p.to_bytes());
    enc.set_buffer(6, ins[1].buffer(), 0);
    enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(8), rows, 1), MTLSize::x(128));
    Ok(true)
}

/// Resolve or build the `SMALL_TILE_M` `moe_bucket` scratch for bucketed QMV kernels.
#[allow(clippy::too_many_arguments)]
fn resolve_small_bucket<'a>(
    ctx: &kernels::Context,
    enc: &crate::eval::NodeEncoder<'_>,
    idx_buf: &Storage,
    bucket: super::MoeBucket<'a>,
    p: &mut GatherParams,
    rows: usize,
    e: usize,
    what: &str,
) -> Result<(&'a Storage, usize, [u32; 4], usize, usize)> {
    let bm = MatmulParams::SMALL_TILE_M;
    let max_items = rows.div_ceil(bm) + e + 1;
    if max_items > 65535 {
        return Err(Error::Unsupported(format!("{what} over {rows} rows and {e} experts: too many tiles")));
    }
    p.max_items = max_items as u32;
    let (sc, ind_off, gx, built) = match bucket {
        super::MoeBucket::Build { sc, ind_off, gx } => {
            enc.set_pipeline(&*ctx.pipeline("moe_bucket")?);
            enc.set_buffer(0, idx_buf.buffer(), 0);
            enc.set_buffer(1, sc.buffer(), 0);
            enc.set_bytes(2, &p.to_bytes());
            enc.set_value(3, bm as u32);
            enc.set_bytes(4, &super::gx_bytes(gx));
            enc.dispatch_threadgroups(MTLSize::x(1), MTLSize::x(THREADGROUP));
            (sc, ind_off, gx, 1usize)
        }
        super::MoeBucket::Reuse { sc, ind_off, gx } => (sc, ind_off, gx, 0usize),
        super::MoeBucket::None => {
            return Err(Error::Internal(format!("bucketed {what} without moe_bucket scratch")));
        }
    };
    Ok((sc, ind_off, gx, max_items, built))
}

/// Encode `Prim::FastGatherGgufAct { fmt, is_geglu }` using either indirect-dispatched bucketed
/// `t1_moe_gguf_bucket_qmv_act` (`rows >= 32`) or unbucketed `t1_moe_gguf_qmv_act` (`rows < 32`).
#[allow(clippy::too_many_arguments)]
pub(super) fn try_encode_act(
    ctx: &kernels::Context,
    enc: &crate::eval::NodeEncoder<'_>,
    fmt: reference::gguf::GgufFormat,
    is_geglu: bool,
    dt: crate::Dtype,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    bucket: super::MoeBucket<'_>,
    p: &mut GatherParams,
    n: usize,
    k: usize,
    e: usize,
    rows: usize,
) -> Result<Option<usize>> {
    if !ctx.caps.simdgroup_f16_f32 || !supports_t1_fused_gguf(fmt) || !k.is_multiple_of(32) {
        return Ok(None);
    }
    p.aux = u32::from(is_geglu);
    if super::use_fast_bucketed_moe(rows, e) {
        let (sc, ind_off, gx, max_items, built) =
            resolve_small_bucket(ctx, enc, &ins[1], bucket, p, rows, e, "gather_gguf_act")?;
        let kname = format!("t1_moe_gguf_bucket_qmv_act_{}_{}", fmt.name(), dt.name());
        enc.set_pipeline(&*ctx.pipeline(&kname)?);
        enc.set_buffer(0, ins[0].buffer(), 0);
        for (slot, j) in [(1, 2), (2, 3), (3, 4), (4, 5)] {
            enc.set_buffer(slot, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
        }
        enc.set_buffer(5, out.buffer(), 0);
        enc.set_bytes(6, &p.to_bytes());
        enc.set_buffer(7, sc.buffer(), 0);
        enc.set_buffer(8, ins[0].buffer(), 0);
        enc.set_buffer(9, ins[0].buffer(), 0);
        dispatch_bucketed(enc, sc, ind_off, gx, n.div_ceil(8), max_items, 128);
        return Ok(Some(built + 1));
    }
    let kname = format!("t1_moe_gguf_qmv_act_{}_{}", fmt.name(), dt.name());
    enc.set_pipeline(&*ctx.pipeline(&kname)?);
    enc.set_buffer(0, ins[0].buffer(), 0);
    for (slot, j) in [(1, 2), (2, 3), (3, 4), (4, 5)] {
        enc.set_buffer(slot, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
    }
    enc.set_buffer(5, out.buffer(), 0);
    enc.set_bytes(6, &p.to_bytes());
    enc.set_buffer(7, ins[1].buffer(), 0);
    enc.set_buffer(8, ins[0].buffer(), 0);
    enc.set_buffer(9, ins[0].buffer(), 0);
    enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(8), rows, 1), MTLSize::x(128));
    Ok(Some(1))
}

/// Encode `Prim::FastGatherGgufSwiGluOai` (fused gate + gate_bias + up + up_bias + clamped
/// `swiglu_oai`) using `t1_moe_gguf_bucket_qmv_act` or `t1_moe_gguf_qmv_act` with `aux = 2`.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_oai(
    ctx: &kernels::Context,
    enc: &crate::eval::NodeEncoder<'_>,
    fmt: reference::gguf::GgufFormat,
    alpha_bits: u32,
    limit_bits: u32,
    dt: crate::Dtype,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    bucket: super::MoeBucket<'_>,
    p: &mut GatherParams,
    n: usize,
    k: usize,
    e: usize,
    rows: usize,
) -> Result<usize> {
    if !ctx.caps.simdgroup_f16_f32 || !supports_t1_fused_gguf(fmt) || !k.is_multiple_of(32) {
        return Err(Error::Unsupported("FastGatherGgufSwiGluOai requires T1 GGUF QMV support".into()));
    }
    p.aux = 2;
    p.w_ns = i64::from(alpha_bits);
    p.w_ks = i64::from(limit_bits);
    let gb_off = inputs[6].offset() * inputs[6].dtype().size();
    let ub_off = inputs[7].offset() * inputs[7].dtype().size();
    if super::use_fast_bucketed_moe(rows, e) {
        let (sc, ind_off, gx, max_items, built) =
            resolve_small_bucket(ctx, enc, &ins[1], bucket, p, rows, e, "gather_gguf_swiglu_oai")?;
        let kname = format!("t1_moe_gguf_bucket_qmv_act_{}_{}", fmt.name(), dt.name());
        enc.set_pipeline(&*ctx.pipeline(&kname)?);
        enc.set_buffer(0, ins[0].buffer(), 0);
        for (slot, j) in [(1, 2), (2, 3), (3, 4), (4, 5)] {
            enc.set_buffer(slot, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
        }
        enc.set_buffer(5, out.buffer(), 0);
        enc.set_bytes(6, &p.to_bytes());
        enc.set_buffer(7, sc.buffer(), 0);
        enc.set_buffer(8, ins[6].buffer(), gb_off);
        enc.set_buffer(9, ins[7].buffer(), ub_off);
        dispatch_bucketed(enc, sc, ind_off, gx, n.div_ceil(8), max_items, 128);
        return Ok(built + 1);
    }
    let kname = format!("t1_moe_gguf_qmv_act_{}_{}", fmt.name(), dt.name());
    enc.set_pipeline(&*ctx.pipeline(&kname)?);
    enc.set_buffer(0, ins[0].buffer(), 0);
    for (slot, j) in [(1, 2), (2, 3), (3, 4), (4, 5)] {
        enc.set_buffer(slot, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
    }
    enc.set_buffer(5, out.buffer(), 0);
    enc.set_bytes(6, &p.to_bytes());
    enc.set_buffer(7, ins[1].buffer(), 0);
    enc.set_buffer(8, ins[6].buffer(), gb_off);
    enc.set_buffer(9, ins[7].buffer(), ub_off);
    enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(8), rows, 1), MTLSize::x(128));
    Ok(1)
}

/// Encode `Prim::FastGatherGgufMatmulBias` (fused gathered GGUF matvec + expert bias) using
/// `t1_moe_gguf_bucket_qmv` or `t1_moe_gguf_qmv` with `aux = 1`.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_qmv_bias(
    ctx: &kernels::Context,
    enc: &crate::eval::NodeEncoder<'_>,
    fmt: reference::gguf::GgufFormat,
    dt: crate::Dtype,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    bucket: super::MoeBucket<'_>,
    p: &mut GatherParams,
    n: usize,
    k: usize,
    e: usize,
    rows: usize,
) -> Result<usize> {
    if !ctx.caps.simdgroup_f16_f32 || !supports_t1_fused_gguf(fmt) || !k.is_multiple_of(32) {
        return Err(Error::Unsupported("FastGatherGgufMatmulBias requires T1 GGUF QMV support".into()));
    }
    p.aux = 1;
    let b_off = inputs[4].offset() * inputs[4].dtype().size();
    if super::use_fast_bucketed_moe(rows, e) {
        let (sc, ind_off, gx, max_items, built) =
            resolve_small_bucket(ctx, enc, &ins[1], bucket, p, rows, e, "gather_gguf_matmul_bias")?;
        let kname = format!("t1_moe_gguf_bucket_qmv_{}_{}", fmt.name(), dt.name());
        enc.set_pipeline(&*ctx.pipeline(&kname)?);
        enc.set_buffer(0, ins[0].buffer(), 0);
        for j in 2..4 {
            enc.set_buffer(j - 1, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
        }
        enc.set_buffer(3, ins[4].buffer(), b_off);
        enc.set_buffer(4, out.buffer(), 0);
        enc.set_bytes(5, &p.to_bytes());
        enc.set_buffer(7, sc.buffer(), 0);
        dispatch_bucketed(enc, sc, ind_off, gx, n.div_ceil(8), max_items, 128);
        return Ok(built + 1);
    }
    let kname = format!("t1_moe_gguf_qmv_{}_{}", fmt.name(), dt.name());
    enc.set_pipeline(&*ctx.pipeline(&kname)?);
    enc.set_buffer(0, ins[0].buffer(), 0);
    for j in 2..4 {
        enc.set_buffer(j - 1, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
    }
    enc.set_buffer(3, ins[4].buffer(), b_off);
    enc.set_buffer(4, out.buffer(), 0);
    enc.set_bytes(5, &p.to_bytes());
    enc.set_buffer(6, ins[1].buffer(), 0);
    enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(8), rows, 1), MTLSize::x(128));
    Ok(1)
}
