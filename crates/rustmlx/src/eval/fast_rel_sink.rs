//! Tier T1 Inkling 2 / gpt-oss relative-position + zero-sink attention (`ExecMode::Fast`): the tile
//! prefill (`Tq >= 16`) and the split-K decode (`Tq <= 4`), both `D in {64, 128, 256}`.

use super::NodeEncoder;
use super::fast_attn::T1_FLASH_MIN_TQ;
use crate::alloc::Storage;
use crate::array::Array;
use crate::layout::{is_row_major, kv_head_stride};
use crate::{Error, Result};
use kernels::metal::MTLSize;
use std::sync::Arc;

/// Largest `Tq` of the split-K decode kernel.
const REL_DECODE_MAX_TQ: usize = 4;

struct T1RelSinkParams {
    b: u32,
    h: u32,
    hkv: u32,
    tq: u32,
    tk: u32,
    d: u32,
    offset: u32,
    window: u32,
    extent: u32,
    scale: f32,
    kv_hs: u64,
    k_off: u64,
    v_off: u64,
    rt_off: u64,
}

impl T1RelSinkParams {
    fn to_bytes(&self) -> [u8; 80] {
        let mut out = [0u8; 80];
        out[0..4].copy_from_slice(&self.b.to_ne_bytes());
        out[4..8].copy_from_slice(&self.h.to_ne_bytes());
        out[8..12].copy_from_slice(&self.hkv.to_ne_bytes());
        out[12..16].copy_from_slice(&self.tq.to_ne_bytes());
        out[16..20].copy_from_slice(&self.tk.to_ne_bytes());
        out[20..24].copy_from_slice(&self.d.to_ne_bytes());
        out[24..28].copy_from_slice(&self.offset.to_ne_bytes());
        out[28..32].copy_from_slice(&self.window.to_ne_bytes());
        out[32..36].copy_from_slice(&self.extent.to_ne_bytes());
        // 36..40: _pad0
        out[40..44].copy_from_slice(&self.scale.to_ne_bytes());
        // 44..48: _pad1
        out[48..56].copy_from_slice(&self.kv_hs.to_ne_bytes());
        out[56..64].copy_from_slice(&self.k_off.to_ne_bytes());
        out[64..72].copy_from_slice(&self.v_off.to_ne_bytes());
        out[72..80].copy_from_slice(&self.rt_off.to_ne_bytes());
        out
    }
}

/// Encode `Prim::FastRelSinkAttention` on GPU via `t1_attn_rel_sink_prefill_d{64,128,256}_{dt}`
/// when `Tq >= 16` (`simdgroup_f16_f32`), or the split-K `t1_attn_rel_sink_decode_d{D}_{dt}` +
/// `_reduce` when `Tq <= 4` (`D in {64, 128, 256}`, K/V head-strided and `EPT = D / 32` element
/// aligned for `vec<KVT, EPT>` loads: 2/4/8 elements for D=64/128/256; only uses `simd_sum`, no
/// `simdgroup_f16_f32` required), else the T2 `inkling2::encode_rel_sink_gpu`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_rel_sink_gpu(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    (tk, offset, window, extent): (u32, u32, u32, u32),
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    let (q, k, v, rt) = (&inputs[0], &inputs[1], &inputs[2], &inputs[3]);
    let &[b, h, tq, d] = q.shape() else {
        return Err(Error::Internal("FastRelSinkAttention Q is not 4-D".into()));
    };
    let &[_, hkv, _, _] = k.shape() else {
        return Err(Error::Internal("FastRelSinkAttention K is not 4-D".into()));
    };

    // Decode loads `vec<KVT, EPT>` where `EPT = D / 32` (2 for D=64, 4 for D=128, 8 for D=256),
    // requiring `EPT`-element alignment on `k_off`, `v_off`, and `kv_hs`. Prefill uses scalar
    // global loads + `simdgroup_half8x8`, so it needs `simdgroup_f16_f32` but no vector alignment.
    let ept = d / 32;
    let kv_hs = match (kv_head_stride(k.shape(), k.strides()), kv_head_stride(v.shape(), v.strides())) {
        (Some(ks), Some(vs))
            if ks == vs
                && is_row_major(q.shape(), q.strides())
                && is_row_major(rt.shape(), rt.strides())
                && matches!(d, 64 | 128 | 256)
                && ((tq >= T1_FLASH_MIN_TQ && ctx.caps.simdgroup_f16_f32)
                    || (tq <= REL_DECODE_MAX_TQ
                        && k.offset().is_multiple_of(ept)
                        && v.offset().is_multiple_of(ept)
                        && ks.is_multiple_of(ept))) =>
        {
            ks as u64
        }
        _ => {
            return crate::inkling2::encode_rel_sink_gpu(
                (ctx, enc),
                (tk, offset, window, extent),
                node,
                inputs,
                ins,
                out,
                scratch,
            );
        }
    };

    let params = T1RelSinkParams {
        b: b as u32,
        h: h as u32,
        hkv: hkv as u32,
        tq: tq as u32,
        tk,
        d: d as u32,
        offset,
        window,
        extent,
        scale: reference::ops::rsqrt(d as f32),
        kv_hs,
        k_off: k.offset() as u64,
        v_off: v.offset() as u64,
        rt_off: rt.offset() as u64,
    };
    let dtag = crate::kvcache::kernel_dt(q.dtype(), k.dtype());
    if tq <= REL_DECODE_MAX_TQ {
        return encode_decode(ctx, enc, (&params, &dtag), (b * h * tq, tk as usize), node, ins, inputs, out, scratch);
    }
    let pso = ctx.pipeline(&format!("t1_attn_rel_sink_prefill_d{d}_{dtag}"))?;
    enc.set_pipeline(&pso);
    enc.set_buffer(0, ins[0].buffer(), q.offset() * q.dtype().size());
    enc.set_buffer(1, ins[1].buffer(), 0);
    enc.set_buffer(2, ins[2].buffer(), 0);
    enc.set_buffer(3, ins[3].buffer(), 0);
    enc.set_buffer(4, out.buffer(), 0);
    enc.set_bytes(5, &params.to_bytes());
    let grid = MTLSize::new(tq.div_ceil(32), b * h, 1);
    enc.dispatch_threadgroups(grid, MTLSize::x(128));
    Ok(1)
}

/// The two split-K decode dispatches: partial (max, sum, weighted V) per (row, split), then the merge with the zero sink.
#[allow(clippy::too_many_arguments)]
fn encode_decode(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    (params, dtag): (&T1RelSinkParams, &str),
    (rows, tk): (usize, usize),
    node: &Array,
    ins: &[Arc<Storage>],
    inputs: &[Array],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    let d = params.d as usize;
    let vis = if params.window > 0 { tk.min(params.window as usize) } else { tk };
    // about 1024 threadgroups (a simdgroup walks its keys one after the other, so the split count is the parallelism), at least 64 keys per split
    let splits = (vis / 64).clamp(1, 1024usize.div_ceil(rows.max(1)).clamp(2, 32));
    let partials = Arc::new(Storage::alloc(rows * splits * (d + 2) * 4)?);
    let bytes = params.to_bytes();
    let splits32 = splits as u32;
    let q = &inputs[0];
    enc.set_pipeline(&*ctx.pipeline(&format!("t1_attn_rel_sink_decode_d{d}_{dtag}"))?);
    enc.set_buffer(0, ins[0].buffer(), q.offset() * q.dtype().size());
    enc.set_buffer(1, ins[1].buffer(), 0);
    enc.set_buffer(2, ins[2].buffer(), 0);
    enc.set_buffer(3, ins[3].buffer(), 0);
    enc.set_buffer(4, partials.buffer(), 0);
    enc.set_bytes(5, &bytes);
    enc.set_bytes(6, &splits32.to_ne_bytes());
    enc.dispatch_threadgroups(MTLSize::new(splits, rows, 1), MTLSize::x(128));
    enc.set_pipeline(&*ctx.pipeline(&format!("t1_attn_rel_sink_decode_reduce_{}", node.dtype().name()))?);
    enc.set_buffer(0, partials.buffer(), 0);
    enc.set_buffer(1, out.buffer(), 0);
    enc.set_bytes(2, &bytes);
    enc.set_bytes(3, &splits32.to_ne_bytes());
    enc.dispatch_threadgroups(MTLSize::new(d.div_ceil(32), rows, 1), MTLSize::x(32));
    scratch.push(partials);
    Ok(2)
}
