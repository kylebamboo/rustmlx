//! Tier T1 fused decode norm pair dispatch (`Prim::FastNormAddNorm`, `msl/fast/norm_t1.metal`).

use super::NodeEncoder;
use crate::alloc::Storage;
use crate::array::Array;
use crate::{Error, Result};
use kernels::metal::MTLSize;
use std::sync::Arc;

static FORCE_NO_FUSION: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Test hook (`rustmlx::force_no_fast_fusion`): behave as a device without the capabilities the fused Fast decode
/// ops need, so their builders compose the unfused ops.
pub(crate) fn force_no_fast_fusion(off: bool) {
    FORCE_NO_FUSION.store(off, std::sync::atomic::Ordering::Relaxed);
}

/// Whether this device runs the fused decode ops (`FastNormAddNorm`: a pipeline of 1024-thread groups;
/// `FastFlashDecodeGated`: hardware `simdgroup_matrix`, which the decode kernels need). Decided when an op is built, so no
/// op is ever created that the encoder would refuse.
pub(crate) fn fast_fusion_caps() -> (bool, bool) {
    static NORM_TG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if FORCE_NO_FUSION.load(std::sync::atomic::Ordering::Relaxed) {
        return (false, false);
    }
    let Ok(ctx) = crate::context() else { return (false, false) };
    let norm = *NORM_TG.get_or_init(|| ctx.pipeline("t1_attn_norm_add_norm_f32_f32").is_ok_and(|p| p.max_total_threads_per_threadgroup() >= 1024));
    (ctx.caps.simdgroup_f16_f32, norm)
}

/// Encode `Prim::FastNormAddNorm` on GPU via `t1_attn_norm_add_norm_{f32,f16,bf16}`: one 1024-thread
/// threadgroup per row, output `[2, rows, n]`.
pub(crate) fn encode_norm_add_norm_gpu(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    (eps1_bits, eps2_bits): (u32, u32),
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let n = inputs[1].size();
    let rows = inputs[0].size().checked_div(n).unwrap_or(0);
    if rows == 0 {
        return Ok(0);
    }
    let mut p = [0u8; 16];
    p[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
    p[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
    p[8..12].copy_from_slice(&eps1_bits.to_ne_bytes());
    p[12..16].copy_from_slice(&eps2_bits.to_ne_bytes());
    let pso = ctx.pipeline(&format!("t1_attn_norm_add_norm_{}_{}", node.dtype().name(), inputs[1].dtype().name()))?;
    if pso.max_total_threads_per_threadgroup() < 1024 {
        return Err(Error::Internal("fused norm pair on a pipeline under 1024 threads (refused at op construction)".into()));
    }
    enc.set_pipeline(&pso);
    for (j, input) in inputs.iter().enumerate().take(4) {
        enc.set_buffer(j, ins[j].buffer(), input.offset() * input.dtype().size());
    }
    enc.set_buffer(4, out.buffer(), 0);
    enc.set_bytes(5, &p);
    enc.dispatch_threadgroups(MTLSize::x(rows), MTLSize::x(1024));
    Ok(1)
}

