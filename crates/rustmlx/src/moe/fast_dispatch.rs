//! Tier T1 batched MoE `simdgroup_matrix` dispatch (`ExecMode::Fast`).
//! Consumes the existing deterministic `moe_bucket` tile list (`sc`) for `Prim::FastGatherMatmul`
//! and `Prim::FastGatherGgufMatmul`.

use crate::alloc::Storage;
use crate::array::{Array, Prim};
use crate::eval::fast_quant::supports_t1_fused_gguf;
use crate::Result;
use kernels::metal::MTLSize;
use kernels::GatherParams;
use std::sync::Arc;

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
            let kname = format!("t1_moe_gguf_{variant}_{}_{}", fmt.name(), node.dtype().name());
            enc.set_pipeline(&*ctx.pipeline(&kname)?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            for j in 2..4 {
                enc.set_buffer(j - 1, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
            }
            enc.set_buffer(4, out.buffer(), 0);
            enc.set_bytes(5, &p.to_bytes());
            enc.set_buffer(7, sc.buffer(), 0);
            enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(64), max_items, 1), MTLSize::x(tg_threads));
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
            enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(64), max_items, 1), MTLSize::x(tg_threads));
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
    enc.set_buffer(4, out.buffer(), 0);
    enc.set_bytes(5, &p.to_bytes());
    enc.set_buffer(6, ins[1].buffer(), 0);
    enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(8), rows, 1), MTLSize::x(128));
    Ok(true)
}

/// Encode `Prim::FastGatherGgufAct { fmt, is_geglu }` with the T1 coalesced K-parallel fused
/// `t1_moe_gguf_qmv_act` kernel (`gate + up + SwiGLU|GeGLU`, `0` SRAM, `0` TG barriers).
#[allow(clippy::too_many_arguments)]
pub(super) fn try_encode_qmv_act(
    ctx: &kernels::Context,
    enc: &crate::eval::NodeEncoder<'_>,
    fmt: reference::gguf::GgufFormat,
    is_geglu: bool,
    dt: crate::Dtype,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    p: &mut GatherParams,
    n: usize,
    k: usize,
    rows: usize,
) -> Result<bool> {
    if !ctx.caps.simdgroup_f16_f32 || !supports_t1_fused_gguf(fmt) || !k.is_multiple_of(32) {
        return Ok(false);
    }
    p.aux = u32::from(is_geglu);
    let kname = format!("t1_moe_gguf_qmv_act_{}_{}", fmt.name(), dt.name());
    enc.set_pipeline(&*ctx.pipeline(&kname)?);
    enc.set_buffer(0, ins[0].buffer(), 0);
    for (slot, j) in [(1, 2), (2, 3), (3, 4), (4, 5)] {
        enc.set_buffer(slot, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
    }
    enc.set_buffer(5, out.buffer(), 0);
    enc.set_bytes(6, &p.to_bytes());
    enc.set_buffer(7, ins[1].buffer(), 0);
    enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(8), rows, 1), MTLSize::x(128));
    Ok(true)
}
