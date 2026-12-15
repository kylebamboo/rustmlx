//! Tier T1 `simdgroup_matrix` Flash Attention prefill (`D in {64, 128, 256, 512}`) and
//! split-K decode P·V (`Tq <= 4, Tk >= 512`) dispatch (`ExecMode::Fast`).

use super::NodeEncoder;
use crate::alloc::Storage;
use crate::array::{Array, AttnMask};
use crate::layout::kv_head_stride;
use crate::{Error, Result};
use kernels::metal::MTLSize;
use kernels::THREADGROUP;
use std::sync::Arc;

/// Minimum query sequence length (`Tq`) for T1 `simdgroup_matrix` flash prefill.
pub(crate) const T1_FLASH_MIN_TQ: usize = 16;
/// Maximum query sequence length (`Tq`) for T1 split-K decode P·V.
pub(crate) const T1_DECODE_SPLITK_MAX_TQ: usize = 4;

struct T1FlashAttnParams {
    b: u32,
    h: u32,
    hkv: u32,
    tq: u32,
    tk: u32,
    d: u32,
    offset: u32,
    window: u32,
    causal: u32,
    scale: f32,
    kv_hs: u64,
    k_off: u64,
    v_off: u64,
}

impl T1FlashAttnParams {
    fn to_bytes(&self) -> [u8; 72] {
        let mut out = [0u8; 72];
        out[0..4].copy_from_slice(&self.b.to_ne_bytes());
        out[4..8].copy_from_slice(&self.h.to_ne_bytes());
        out[8..12].copy_from_slice(&self.hkv.to_ne_bytes());
        out[12..16].copy_from_slice(&self.tq.to_ne_bytes());
        out[16..20].copy_from_slice(&self.tk.to_ne_bytes());
        out[20..24].copy_from_slice(&self.d.to_ne_bytes());
        out[24..28].copy_from_slice(&self.offset.to_ne_bytes());
        out[28..32].copy_from_slice(&self.window.to_ne_bytes());
        out[32..36].copy_from_slice(&self.causal.to_ne_bytes());
        out[40..44].copy_from_slice(&self.scale.to_ne_bytes());
        out[48..56].copy_from_slice(&self.kv_hs.to_ne_bytes());
        out[56..64].copy_from_slice(&self.k_off.to_ne_bytes());
        out[64..72].copy_from_slice(&self.v_off.to_ne_bytes());
        out
    }
}

struct T1SplitKPvParams {
    b: u32,
    h: u32,
    hkv: u32,
    tq: u32,
    tk: u32,
    d: u32,
    r0: u32,
    rows_in_pass: u32,
    splits: u32,
    v_hs: u64,
    v_off: u64,
}

impl T1SplitKPvParams {
    fn to_bytes(&self) -> [u8; 56] {
        let mut out = [0u8; 56];
        out[0..4].copy_from_slice(&self.b.to_ne_bytes());
        out[4..8].copy_from_slice(&self.h.to_ne_bytes());
        out[8..12].copy_from_slice(&self.hkv.to_ne_bytes());
        out[12..16].copy_from_slice(&self.tq.to_ne_bytes());
        out[16..20].copy_from_slice(&self.tk.to_ne_bytes());
        out[20..24].copy_from_slice(&self.d.to_ne_bytes());
        out[24..28].copy_from_slice(&self.r0.to_ne_bytes());
        out[28..32].copy_from_slice(&self.rows_in_pass.to_ne_bytes());
        out[32..36].copy_from_slice(&self.splits.to_ne_bytes());
        // 36..40: _pad0
        out[40..48].copy_from_slice(&self.v_hs.to_ne_bytes());
        out[48..56].copy_from_slice(&self.v_off.to_ne_bytes());
        out
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_decode_splitk(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    scale_bits: u32,
    mask: AttnMask,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    let (q, k, v) = (&inputs[0], &inputs[1], &inputs[2]);
    let p = super::attn_params(q, k, node.dtype(), scale_bits, mask)?;
    let dt = crate::kvcache::kernel_dt(node.dtype(), k.dtype());
    let rows = (p.b as usize) * (p.h as usize) * (p.tq as usize);
    let (tk, d, es) = (p.tk as usize, p.d as usize, node.dtype().size());
    let row_bytes = tk.checked_mul(es).ok_or_else(|| Error::Unsupported("attention scratch size".into()))?;
    let Some(n) = super::attention::decode_pass_rows(rows, row_bytes, super::attention::decode_cap(ctx.max_buffer_length)) else {
        return super::attention::encode_fused((ctx, enc), &p, node, inputs, ins, out);
    };
    let splits = (tk / 512).clamp(2, 16);
    let sc = Arc::new(Storage::alloc(row_bytes * n)?);
    let part_bytes = n * splits * d * 4;
    let partials = Arc::new(Storage::alloc(part_bytes)?);
    let [qb, kb, vb] = [0, 1, 2].map(|idx| inputs[idx].offset() * inputs[idx].dtype().size());
    let pbytes = p.to_bytes();
    let Some(v_hs) = kv_head_stride(v.shape(), v.strides()) else {
        return super::attention::encode_decode((ctx, enc), node, inputs, ins, out, scratch, scale_bits, mask);
    };
    let v_hs = v_hs as u64;

    let scores_pso = ctx.pipeline(&format!("attn_scores_{dt}"))?;
    let softmax_pso = ctx.pipeline(&format!("attn_softmax_{dt}"))?;
    let pv_splitk_pso = ctx.pipeline(&format!("t1_attn_pv_splitk_{dt}"))?;
    let pv_reduce_pso = ctx.pipeline(&format!("t1_attn_pv_reduce_{}", node.dtype().name()))?;

    let mut dispatches = 0usize;
    for r0 in (0..rows).step_by(n) {
        let c = n.min(rows - r0);
        let r0u = r0 as u32;
        enc.set_pipeline(&scores_pso);
        enc.set_buffer(0, ins[0].buffer(), qb);
        enc.set_buffer(1, ins[1].buffer(), kb);
        enc.set_buffer(2, sc.buffer(), 0);
        enc.set_bytes(3, &pbytes);
        enc.set_value(4, r0u);
        enc.dispatch_threads(MTLSize::new(tk, c, 1), MTLSize::x(THREADGROUP));

        enc.set_pipeline(&softmax_pso);
        enc.set_buffer(0, sc.buffer(), 0);
        enc.set_bytes(1, &pbytes);
        enc.dispatch_threadgroups(MTLSize::x(c), MTLSize::x(THREADGROUP));

        let sp = T1SplitKPvParams {
            b: p.b,
            h: p.h,
            hkv: p.hkv,
            tq: p.tq,
            tk: p.tk,
            d: p.d,
            r0: r0u,
            rows_in_pass: c as u32,
            splits: splits as u32,
            v_hs,
            v_off: 0, // vb byte offset already applied on buffer(1)
        };
        let sp_bytes = sp.to_bytes();

        enc.set_pipeline(&pv_splitk_pso);
        enc.set_buffer(0, sc.buffer(), 0);
        enc.set_buffer(1, ins[2].buffer(), vb);
        enc.set_buffer(2, partials.buffer(), 0);
        enc.set_bytes(3, &sp_bytes);
        enc.dispatch_threadgroups(MTLSize::new(d.div_ceil(32), c, splits), MTLSize::x(32));

        enc.set_pipeline(&pv_reduce_pso);
        enc.set_buffer(0, partials.buffer(), 0);
        enc.set_buffer(1, out.buffer(), 0);
        enc.set_bytes(2, &sp_bytes);
        enc.dispatch_threadgroups(MTLSize::new(d.div_ceil(32), c, 1), MTLSize::x(32));

        dispatches += 4;
    }
    scratch.push(sc);
    scratch.push(partials);
    Ok(dispatches)
}

/// Encode `Prim::FastFlashAttention` on GPU:
/// - Prefill (`Tq >= 16`, `D in {64, 128, 256, 512}`): `t1_attn_flash_prefill_d{D}_{dt}`
/// - Decode (`Tq <= 4`, `Tk >= 512`, `D == 512`): `t1_attn_pv_splitk` + `t1_attn_pv_reduce`
/// - Otherwise falls back cleanly to T2 `flash::encode_gpu` (`D <= 256`) or `attention::encode_decode`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_gpu(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    scale_bits: u32,
    mask: AttnMask,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    let (q, k, v) = (&inputs[0], &inputs[1], &inputs[2]);
    let (qs, ks) = (q.shape(), k.shape());
    let (b, h, tq, d) = (qs[0], qs[1], qs[2], qs[3]);
    let (hkv, tk) = (ks[1], ks[2]);

    if ctx.caps.simdgroup_f16_f32 && tq <= super::ATTN_DECODE_MAX_TQ && tk >= 512 && d <= 512 {
        return encode_decode_splitk(ctx, enc, scale_bits, mask, node, inputs, ins, out, scratch);
    }

    if !ctx.caps.simdgroup_f16_f32 || tq < T1_FLASH_MIN_TQ || !matches!(d, 64 | 128 | 256 | 512) {
        if d <= 256 {
            let p = super::attn_params(q, k, node.dtype(), scale_bits, mask)?;
            return crate::flash::encode_gpu((ctx, enc), &p, node, inputs, ins, out, scratch);
        }
        return super::attention::encode_decode((ctx, enc), node, inputs, ins, out, scratch, scale_bits, mask);
    }

    let kv_hs = match (kv_head_stride(k.shape(), k.strides()), kv_head_stride(v.shape(), v.strides())) {
        (Some(ks), Some(vs)) if ks == vs => ks as u64,
        _ => {
            if d <= 256 {
                let p = super::attn_params(q, k, node.dtype(), scale_bits, mask)?;
                return crate::flash::encode_gpu((ctx, enc), &p, node, inputs, ins, out, scratch);
            }
            return super::attention::encode_decode((ctx, enc), node, inputs, ins, out, scratch, scale_bits, mask);
        }
    };
    let (causal, offset, window) = match mask {
        AttnMask::None => (0u32, 0u32, 0u32),
        AttnMask::Causal { offset, window } => (1u32, offset, window),
    };
    let params = T1FlashAttnParams {
        b: b as u32,
        h: h as u32,
        hkv: hkv as u32,
        tq: tq as u32,
        tk: tk as u32,
        d: d as u32,
        offset,
        window,
        causal,
        scale: f32::from_bits(scale_bits),
        kv_hs,
        k_off: k.offset() as u64,
        v_off: v.offset() as u64,
    };
    let dtag = crate::kvcache::kernel_dt(q.dtype(), k.dtype());
    let kname = format!("t1_attn_flash_prefill_d{d}_{dtag}");
    let pso = ctx.pipeline(&kname)?;
    enc.set_pipeline(&pso);
    enc.set_buffer(0, ins[0].buffer(), q.offset() * q.dtype().size());
    enc.set_buffer(1, ins[1].buffer(), 0);
    enc.set_buffer(2, ins[2].buffer(), 0);
    enc.set_buffer(3, out.buffer(), 0);
    enc.set_bytes(4, &params.to_bytes());
    let br = if d == 512 { 16 } else { 32 };
    let grid = MTLSize::new(tq.div_ceil(br), b * h, 1);
    enc.dispatch_threadgroups(grid, MTLSize::x(128));
    Ok(1)
}

struct T1QsaAttnParams {
    b: u32,
    h: u32,
    hkv: u32,
    tq: u32,
    d: u32,
    max_keys: u32,
    cap: u32,
    scale: f32,
    kv_hs: u64,
    k_off: u64,
    v_off: u64,
    idx_off: u64,
    cnt_off: u64,
}

impl T1QsaAttnParams {
    fn to_bytes(&self) -> [u8; 80] {
        let mut out = [0u8; 80];
        out[0..4].copy_from_slice(&self.b.to_ne_bytes());
        out[4..8].copy_from_slice(&self.h.to_ne_bytes());
        out[8..12].copy_from_slice(&self.hkv.to_ne_bytes());
        out[12..16].copy_from_slice(&self.tq.to_ne_bytes());
        out[16..20].copy_from_slice(&self.d.to_ne_bytes());
        out[20..24].copy_from_slice(&self.max_keys.to_ne_bytes());
        out[24..28].copy_from_slice(&self.cap.to_ne_bytes());
        // 28..32: _pad
        out[32..36].copy_from_slice(&self.scale.to_ne_bytes());
        // 36..40: _pad2
        out[40..48].copy_from_slice(&self.kv_hs.to_ne_bytes());
        out[48..56].copy_from_slice(&self.k_off.to_ne_bytes());
        out[56..64].copy_from_slice(&self.v_off.to_ne_bytes());
        out[64..72].copy_from_slice(&self.idx_off.to_ne_bytes());
        out[72..80].copy_from_slice(&self.cnt_off.to_ne_bytes());
        out
    }
}

/// Encode `Prim::FastQsaAttention` on GPU via `t1_attn_qsa_d{64,128,256}_{dt}`, falling back to
/// T2 `qwen4::encode_qsa_gpu` when `D` is unsupported or `K`/`V` head strides differ.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_qsa_gpu(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    scale_bits: u32,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    let (q, k, v, key_idx, counts) = (&inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4]);
    let &[b, h, tq, d] = q.shape() else {
        return Err(Error::Internal("FastQsaAttention Q is not 4-D".into()));
    };
    let &[_, hkv, cap, _] = k.shape() else {
        return Err(Error::Internal("FastQsaAttention K is not 4-D".into()));
    };
    let max_keys = key_idx.shape()[2];

    let kv_hs = match (kv_head_stride(k.shape(), k.strides()), kv_head_stride(v.shape(), v.strides())) {
        (Some(ks), Some(vs))
            if ks == vs
                && ctx.caps.simdgroup_f16_f32
                && tq >= T1_FLASH_MIN_TQ
                && matches!(d, 64 | 128 | 256) =>
        {
            ks as u64
        }
        _ => return crate::qwen4::encode_qsa_gpu((ctx, enc), scale_bits, node, inputs, ins, out, scratch),
    };

    let params = T1QsaAttnParams {
        b: b as u32,
        h: h as u32,
        hkv: hkv as u32,
        tq: tq as u32,
        d: d as u32,
        max_keys: max_keys as u32,
        cap: cap as u32,
        scale: f32::from_bits(scale_bits),
        kv_hs,
        k_off: k.offset() as u64,
        v_off: v.offset() as u64,
        idx_off: key_idx.offset() as u64,
        cnt_off: counts.offset() as u64,
    };
    let dtag = crate::kvcache::kernel_dt(q.dtype(), k.dtype());
    let pso = ctx.pipeline(&format!("t1_attn_qsa_d{d}_{dtag}"))?;
    enc.set_pipeline(&pso);
    enc.set_buffer(0, ins[0].buffer(), q.offset() * q.dtype().size());
    enc.set_buffer(1, ins[1].buffer(), 0);
    enc.set_buffer(2, ins[2].buffer(), 0);
    enc.set_buffer(3, ins[3].buffer(), 0);
    enc.set_buffer(4, ins[4].buffer(), 0);
    enc.set_buffer(5, out.buffer(), 0);
    enc.set_bytes(6, &params.to_bytes());
    let g = h / hkv;
    let grid = MTLSize::new(tq, b * hkv, g.div_ceil(8));
    enc.dispatch_threadgroups(grid, MTLSize::x(128));
    Ok(1)
}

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
/// when `Tq >= 16` and `D in {64, 128, 256}`, falling back to T2 `inkling2::encode_rel_sink_gpu`.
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

    let kv_hs = match (kv_head_stride(k.shape(), k.strides()), kv_head_stride(v.shape(), v.strides())) {
        (Some(ks), Some(vs))
            if ks == vs
                && ctx.caps.simdgroup_f16_f32
                && tq >= T1_FLASH_MIN_TQ
                && matches!(d, 64 | 128 | 256) =>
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
