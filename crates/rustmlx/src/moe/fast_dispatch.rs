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
/// using hardware `simdgroup_matrix` (`128` threads, `BM in {32, 64}`, `BN = 64`, `BK = 32`).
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
    let variant = if small { "mm32" } else { "mm64" };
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
            enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(64), max_items, 1), MTLSize::x(128));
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
            enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(64), max_items, 1), MTLSize::x(128));
            Ok(true)
        }
        _ => Ok(false),
    }
}
