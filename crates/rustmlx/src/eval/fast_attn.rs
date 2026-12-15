//! Tier T1 `simdgroup_matrix` Flash Attention prefill dispatch (`ExecMode::Fast`).

use super::NodeEncoder;
use crate::alloc::Storage;
use crate::array::{Array, AttnMask};
use crate::layout::kv_head_stride;
use crate::Result;
use kernels::metal::MTLSize;
use std::sync::Arc;

/// Minimum query sequence length (`Tq`) for T1 `simdgroup_matrix` flash prefill.
/// Below `16` (decode and tiny MTP drafts), the T2 streaming flash/decode kernel is faster.
pub(crate) const T1_FLASH_MIN_TQ: usize = 16;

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
        // 36..40: _pad
        out[40..44].copy_from_slice(&self.scale.to_ne_bytes());
        // 44..48: _pad2
        out[48..56].copy_from_slice(&self.kv_hs.to_ne_bytes());
        out[56..64].copy_from_slice(&self.k_off.to_ne_bytes());
        out[64..72].copy_from_slice(&self.v_off.to_ne_bytes());
        out
    }
}

/// Encode `Prim::FastFlashAttention` on GPU: uses `t1_attn_flash_prefill_d{64,128,256}_{dt}`
/// when hardware supports `Apple7+`, `Tq >= 16`, and `D in {64, 128, 256}`; otherwise falls
/// back cleanly to `crate::flash::encode_gpu`.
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

    if !ctx.caps.simdgroup_f16_f32 || tq < T1_FLASH_MIN_TQ || !matches!(d, 64 | 128 | 256) {
        let p = super::attn_params(q, k, node.dtype(), scale_bits, mask)?;
        return crate::flash::encode_gpu((ctx, enc), &p, node, inputs, ins, out, scratch);
    }

    let kv_hs = match (kv_head_stride(k.shape(), k.strides()), kv_head_stride(v.shape(), v.strides())) {
        (Some(ks), Some(vs)) if ks == vs => ks as u64,
        _ => {
            let p = super::attn_params(q, k, node.dtype(), scale_bits, mask)?;
            return crate::flash::encode_gpu((ctx, enc), &p, node, inputs, ins, out, scratch);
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
    let grid = MTLSize::new(tq.div_ceil(32), b * h, 1);
    enc.dispatch_threadgroups(grid, MTLSize::x(128));
    Ok(1)
}
