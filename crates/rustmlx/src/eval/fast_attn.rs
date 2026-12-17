//! Tier T1 `simdgroup_matrix` Flash Attention prefill (`D in {64, 128, 256, 512}`) and
//! split-K decode P·V (`Tq <= 4`, or `Tq <= 16` when prefill grid `< 64` TGs) dispatch (`ExecMode::Fast`).

use super::NodeEncoder;
use super::params::{ATTN_DECODE_MAX_TQ, T1_FLASH_MIN_TQ as PARAMS_FLASH_MIN_TQ};
use crate::alloc::Storage;
use crate::array::{Array, AttnMask};
use crate::layout::kv_head_stride;
use crate::{Error, Result};
use kernels::metal::MTLSize;
use std::sync::Arc;

/// Minimum query sequence length (`Tq`) for T1 `simdgroup_matrix` flash prefill.
pub(crate) const T1_FLASH_MIN_TQ: usize = PARAMS_FLASH_MIN_TQ;
/// Maximum query sequence length (`Tq`) for T1 split-K decode P·V.
pub(crate) const T1_DECODE_SPLITK_MAX_TQ: usize = ATTN_DECODE_MAX_TQ;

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

struct T1FlashAttnAsymParams {
    b: u32,
    h: u32,
    hkv: u32,
    tq: u32,
    tk: u32,
    dk: u32,
    dv: u32,
    offset: u32,
    causal: u32,
    window: u32,
    scale: f32,
    k_hs: u64,
    v_hs: u64,
    k_off: u64,
    v_off: u64,
}

impl T1FlashAttnAsymParams {
    fn to_bytes(&self) -> [u8; 80] {
        let mut out = [0u8; 80];
        out[0..4].copy_from_slice(&self.b.to_ne_bytes());
        out[4..8].copy_from_slice(&self.h.to_ne_bytes());
        out[8..12].copy_from_slice(&self.hkv.to_ne_bytes());
        out[12..16].copy_from_slice(&self.tq.to_ne_bytes());
        out[16..20].copy_from_slice(&self.tk.to_ne_bytes());
        out[20..24].copy_from_slice(&self.dk.to_ne_bytes());
        out[24..28].copy_from_slice(&self.dv.to_ne_bytes());
        out[28..32].copy_from_slice(&self.offset.to_ne_bytes());
        out[32..36].copy_from_slice(&self.causal.to_ne_bytes());
        out[36..40].copy_from_slice(&self.window.to_ne_bytes());
        out[40..44].copy_from_slice(&self.scale.to_ne_bytes());
        out[48..56].copy_from_slice(&self.k_hs.to_ne_bytes());
        out[56..64].copy_from_slice(&self.v_hs.to_ne_bytes());
        out[64..72].copy_from_slice(&self.k_off.to_ne_bytes());
        out[72..80].copy_from_slice(&self.v_off.to_ne_bytes());
        out
    }
}

struct T1FlashDecodeParams {
    b: u32,
    h: u32,
    hkv: u32,
    tq: u32,
    tk: u32,
    d: u32,
    offset: u32,
    window: u32,
    causal: u32,
    splits: u32,
    row_words: u32,
    group: u32,
    scale: f32,
    kv_hs: u64,
    k_off: u64,
    v_off: u64,
    q_off: u64,
}

impl T1FlashDecodeParams {
    fn to_bytes(&self) -> [u8; 88] {
        let mut out = [0u8; 88];
        out[0..4].copy_from_slice(&self.b.to_ne_bytes());
        out[4..8].copy_from_slice(&self.h.to_ne_bytes());
        out[8..12].copy_from_slice(&self.hkv.to_ne_bytes());
        out[12..16].copy_from_slice(&self.tq.to_ne_bytes());
        out[16..20].copy_from_slice(&self.tk.to_ne_bytes());
        out[20..24].copy_from_slice(&self.d.to_ne_bytes());
        out[24..28].copy_from_slice(&self.offset.to_ne_bytes());
        out[28..32].copy_from_slice(&self.window.to_ne_bytes());
        out[32..36].copy_from_slice(&self.causal.to_ne_bytes());
        out[36..40].copy_from_slice(&self.splits.to_ne_bytes());
        out[40..44].copy_from_slice(&self.row_words.to_ne_bytes());
        out[44..48].copy_from_slice(&self.group.to_ne_bytes());
        out[48..52].copy_from_slice(&self.scale.to_ne_bytes());
        // 52..56: _pad
        out[56..64].copy_from_slice(&self.kv_hs.to_ne_bytes());
        out[64..72].copy_from_slice(&self.k_off.to_ne_bytes());
        out[72..80].copy_from_slice(&self.v_off.to_ne_bytes());
        out[80..88].copy_from_slice(&self.q_off.to_ne_bytes());
        out
    }
}

/// 2-dispatch register-resident Split-K FlashDecoding for both dense KV (`BF16`/`F16`/`F32`)
/// and packed `KvQuant::Q8` (`U32`) across all `D in {64, 128, 256, 512}`, with zero `P_scores`
/// global scratch buffer.
#[allow(clippy::too_many_arguments)]
fn encode_flash_decode(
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
    let is_q8 = k.dtype() == crate::Dtype::U32;

    let Some(kv_hs) = kv_head_stride(k.shape(), k.strides()).filter(|&ks_| kv_head_stride(v.shape(), v.strides()) == Some(ks_)) else {
        if is_q8 {
            return Err(Error::Internal("FastFlashAttention Q8 K/V not head-strided".into()));
        }
        return super::attention::encode_decode((ctx, enc), node, inputs, ins, out, scratch, scale_bits, mask);
    };
    let (causal, offset, window) = match mask {
        AttnMask::None => (0u32, 0u32, 0u32),
        AttnMask::Causal { offset, window } => (1u32, offset, window),
    };
    let rows = b * h * tq;
    let vis_est = if window > 0 { tk.min(window as usize) } else { tk };
    // Target >= 256 TGs on 80-core M3 Ultra while keeping >= 64 keys/split
    let splits = (vis_est / 64).clamp(1, (256usize.div_ceil(rows.max(1))).clamp(2, 32));
    let part_stride = d + 2;
    let partials = Arc::new(Storage::alloc(rows * splits * part_stride * 4)?);

    let (row_words, group, dec_kname) = if is_q8 {
        let grp = crate::kvcache::KvQuant::Q8.group;
        (
            ks[3] as u32,
            grp,
            format!("t1_attn_flash_decode_q8_d{d}_{}", node.dtype().name()),
        )
    } else {
        let dt = crate::kvcache::kernel_dt(node.dtype(), k.dtype());
        (d as u32, 0u32, format!("t1_attn_flash_decode_d{d}_{dt}"))
    };

    let fp = T1FlashDecodeParams {
        b: b as u32,
        h: h as u32,
        hkv: hkv as u32,
        tq: tq as u32,
        tk: tk as u32,
        d: d as u32,
        offset,
        window,
        causal,
        splits: splits as u32,
        row_words,
        group,
        scale: f32::from_bits(scale_bits),
        kv_hs: kv_hs as u64,
        k_off: k.offset() as u64,
        v_off: v.offset() as u64,
        q_off: q.offset() as u64,
    };
    let fp_bytes = fp.to_bytes();

    let dec_pso = ctx.pipeline(&dec_kname)?;
    let red_pso = ctx.pipeline(&format!("t1_attn_flash_decode_reduce_{}", node.dtype().name()))?;

    enc.set_pipeline(&dec_pso);
    enc.set_buffer(0, ins[0].buffer(), 0);
    enc.set_buffer(1, ins[1].buffer(), 0);
    enc.set_buffer(2, ins[2].buffer(), 0);
    enc.set_buffer(3, partials.buffer(), 0);
    enc.set_bytes(4, &fp_bytes);
    enc.dispatch_threadgroups(MTLSize::new(splits, rows, 1), MTLSize::x(128));

    enc.set_pipeline(&red_pso);
    enc.set_buffer(0, partials.buffer(), 0);
    enc.set_buffer(1, out.buffer(), 0);
    enc.set_bytes(2, &fp_bytes);
    enc.dispatch_threadgroups(MTLSize::new(d.div_ceil(32), rows, 1), MTLSize::x(32));

    scratch.push(partials);
    Ok(2)
}

/// Encode `Prim::FastFlashAttention` on GPU:
/// - Prefill (`Tq >= 16`, `D in {64, 128, 256, 512}`): `t1_attn_flash_prefill_d{D}_{dt}`
/// - Decode (`Tq <= 4`, or `Tq <= 16` with prefill grid `< 64` TGs, `D in {64, 128, 256, 512}`,
///   dense `Tk >= 256` or packed `KvQuant::Q8`):
///   2-dispatch register-resident `t1_attn_flash_decode` + `t1_attn_flash_decode_reduce`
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
    let (qs, ks, vs) = (q.shape(), k.shape(), v.shape());
    let (b, h, tq, d) = (qs[0], qs[1], qs[2], qs[3]);
    let (hkv, tk, dv) = (ks[1], ks[2], vs[3]);
    let is_q8 = k.dtype() == crate::Dtype::U32;

    if !is_q8 && dv != d {
        if !ctx.caps.simdgroup_f16_f32 || d != 192 || dv != 128 {
            return Err(Error::Unsupported(format!(
                "asymmetric FastFlashAttention requires simdgroup_f16_f32 and DK=192, DV=128, got DK={d}, DV={dv}"
            )));
        }
        let k_hs = kv_head_stride(ks, k.strides()).unwrap_or(tk * d) as u64;
        let v_hs = kv_head_stride(vs, v.strides()).unwrap_or(tk * dv) as u64;
        if ((q.offset() | k.offset() | v.offset() | k_hs as usize | v_hs as usize) & 3) != 0 {
            return Err(Error::Unsupported(
                "asymmetric FastFlashAttention requires 4-element aligned Q/K/V offsets and head strides".into(),
            ));
        }
        let (causal, offset, window) = match mask {
            AttnMask::None => (0u32, 0u32, 0u32),
            AttnMask::Causal { offset, window } => (1u32, offset, window),
        };
        let params = T1FlashAttnAsymParams {
            b: b as u32,
            h: h as u32,
            hkv: hkv as u32,
            tq: tq as u32,
            tk: tk as u32,
            dk: d as u32,
            dv: dv as u32,
            offset,
            causal,
            window,
            scale: f32::from_bits(scale_bits),
            k_hs,
            v_hs,
            k_off: k.offset() as u64,
            v_off: v.offset() as u64,
        };
        let dtag = crate::kvcache::kernel_dt(q.dtype(), k.dtype());
        let kname = format!("t1_attn_flash_prefill_dk192_dv128_{dtag}");
        let pso = ctx.pipeline(&kname)?;
        enc.set_pipeline(&pso);
        enc.set_buffer(0, ins[0].buffer(), q.offset() * q.dtype().size());
        enc.set_buffer(1, ins[1].buffer(), 0);
        enc.set_buffer(2, ins[2].buffer(), 0);
        enc.set_buffer(3, out.buffer(), 0);
        enc.set_bytes(4, &params.to_bytes());
        enc.dispatch_threadgroups(MTLSize::new(tq.div_ceil(32), b * h, 1), MTLSize::x(128));
        return Ok(1);
    }

    let br = if d >= 256 { 16 } else { 32 };
    let prefill_tgs = tq.div_ceil(br).saturating_mul(b).saturating_mul(h);
    let small_tq_decode = (1..=T1_FLASH_MIN_TQ).contains(&tq)
        && (is_q8 || tk >= super::params::T1_DECODE_SPLITK_MIN_TK)
        && prefill_tgs < 64;
    if (super::params::use_t1_flash_decode(tq, tk, is_q8) || small_tq_decode)
        && matches!(d, 64 | 128 | 256 | 512)
        && (is_q8 || ctx.caps.simdgroup_f16_f32)
    {
        return encode_flash_decode(ctx, enc, scale_bits, mask, node, inputs, ins, out, scratch);
    }

    if !ctx.caps.simdgroup_f16_f32 || !super::params::use_t1_flash_prefill(tq) || !matches!(d, 64 | 128 | 256 | 512) {
        if d <= 256 {
            let p = super::attn_params(q, k, node.dtype(), scale_bits, mask)?;
            return crate::flash::encode_gpu((ctx, enc), &p, node, inputs, ins, out, scratch);
        }
        return super::attention::encode_decode((ctx, enc), node, inputs, ins, out, scratch, scale_bits, mask);
    }

    let kv_hs = match (kv_head_stride(k.shape(), k.strides()), kv_head_stride(v.shape(), v.strides())) {
        (Some(ks), Some(vs))
            if ks == vs && (d < 256 || ((q.offset() | k.offset() | v.offset() | ks) & 3) == 0) =>
        {
            ks as u64
        }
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
    let br = if d >= 256 { 16 } else { 32 };
    let tg_threads = if d == 512 { 256 } else { 128 };
    let grid = MTLSize::new(tq.div_ceil(br), b * h, 1);
    enc.dispatch_threadgroups(grid, MTLSize::x(tg_threads));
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
    n_splits: u32,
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
        out[28..32].copy_from_slice(&self.n_splits.to_ne_bytes());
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

/// Encode `Prim::FastQsaAttention` on GPU via `t1_attn_qsa[_splitk]_d{64,128,256}_{dt}`,
/// falling back to T2 `qwen4::encode_qsa_gpu` when `D` is unsupported or `K`/`V` layouts differ.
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
                && matches!(d, 64 | 128 | 256)
                && ((q.offset() | k.offset() | v.offset() | ks) & 3) == 0 =>
        {
            ks as u64
        }
        _ => return crate::qwen4::encode_qsa_gpu((ctx, enc), scale_bits, node, inputs, ins, out, scratch),
    };

    let g = h / hkv;
    let base_tgs = tq.saturating_mul(b).saturating_mul(hkv).saturating_mul(g.div_ceil(8));
    let max_useful_splits = (max_keys / 64).clamp(1, 32);
    let n_splits = if base_tgs < 256 && max_useful_splits > 1 {
        256usize.div_ceil(base_tgs.max(1)).min(max_useful_splits).clamp(2, 32)
    } else {
        1
    };

    let params = T1QsaAttnParams {
        b: b as u32,
        h: h as u32,
        hkv: hkv as u32,
        tq: tq as u32,
        d: d as u32,
        max_keys: max_keys as u32,
        cap: cap as u32,
        n_splits: n_splits as u32,
        scale: f32::from_bits(scale_bits),
        kv_hs,
        k_off: k.offset() as u64,
        v_off: v.offset() as u64,
        idx_off: key_idx.offset() as u64,
        cnt_off: counts.offset() as u64,
    };
    let p_bytes = params.to_bytes();
    let dtag = crate::kvcache::kernel_dt(q.dtype(), k.dtype());

    if n_splits == 1 {
        let pso = ctx.pipeline(&format!("t1_attn_qsa_d{d}_{dtag}"))?;
        enc.set_pipeline(&pso);
        enc.set_buffer(0, ins[0].buffer(), q.offset() * q.dtype().size());
        enc.set_buffer(1, ins[1].buffer(), 0);
        enc.set_buffer(2, ins[2].buffer(), 0);
        enc.set_buffer(3, ins[3].buffer(), 0);
        enc.set_buffer(4, ins[4].buffer(), 0);
        enc.set_buffer(5, out.buffer(), 0);
        enc.set_bytes(6, &p_bytes);
        enc.dispatch_threadgroups(MTLSize::new(tq, b * hkv, g.div_ceil(8)), MTLSize::x(128));
        return Ok(1);
    }

    let rows = b * h * tq;
    let o_part = Arc::new(Storage::alloc(rows * n_splits * d * 4)?);
    let ml_part = Arc::new(Storage::alloc(rows * n_splits * 8)?);

    let sk_pso = ctx.pipeline(&format!("t1_attn_qsa_splitk_d{d}_{dtag}"))?;
    enc.set_pipeline(&sk_pso);
    enc.set_buffer(0, ins[0].buffer(), q.offset() * q.dtype().size());
    enc.set_buffer(1, ins[1].buffer(), 0);
    enc.set_buffer(2, ins[2].buffer(), 0);
    enc.set_buffer(3, ins[3].buffer(), 0);
    enc.set_buffer(4, ins[4].buffer(), 0);
    enc.set_buffer(5, o_part.buffer(), 0);
    enc.set_buffer(6, ml_part.buffer(), 0);
    enc.set_bytes(7, &p_bytes);
    enc.dispatch_threadgroups(MTLSize::new(tq * n_splits, b * hkv, g.div_ceil(8)), MTLSize::x(128));

    let red_pso = ctx.pipeline(&format!("t1_attn_qsa_reduce_{}", q.dtype().name()))?;
    enc.set_pipeline(&red_pso);
    enc.set_buffer(0, o_part.buffer(), 0);
    enc.set_buffer(1, ml_part.buffer(), 0);
    enc.set_buffer(2, out.buffer(), 0);
    enc.set_bytes(3, &p_bytes);
    enc.dispatch_threadgroups(MTLSize::new(tq, b * h, 1), MTLSize::x(d));

    scratch.push(o_part);
    scratch.push(ml_part);
    Ok(2)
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

#[repr(C)]
struct T1ShortConvParams {
    b: u32,
    t: u32,
    c: u32,
    k: u32,
    h_kv: u32,
    has_dyn: u32,
    scale: f32,
    _pad: u32,
}

impl T1ShortConvParams {
    fn to_bytes(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        let words = [self.b, self.t, self.c, self.k, self.h_kv, self.has_dyn, self.scale.to_bits(), self._pad];
        for (i, w) in words.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&w.to_ne_bytes());
        }
        out
    }
}

/// Encode `Prim::FastShortConv` on GPU via `t1_attn_shortconv_{f32,f16,bf16}`.
pub(crate) fn encode_shortconv_gpu(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    (k, h_kv, scale_bits): (u32, u32, u32),
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let &[b, t, c] = node.shape() else {
        return Err(Error::Internal("FastShortConv output is not 3-D".into()));
    };
    let has_dyn = u32::from(inputs.len() >= 4);
    let params = T1ShortConvParams {
        b: b as u32,
        t: t as u32,
        c: c as u32,
        k,
        h_kv,
        has_dyn,
        scale: f32::from_bits(scale_bits),
        _pad: 0,
    };
    let pso = ctx.pipeline(&format!("t1_attn_shortconv_{}", node.dtype().name()))?;
    enc.set_pipeline(&pso);
    enc.set_buffer(0, ins[0].buffer(), inputs[0].offset() * inputs[0].dtype().size());
    enc.set_buffer(1, ins[1].buffer(), inputs[1].offset() * inputs[1].dtype().size());
    enc.set_buffer(2, ins[2].buffer(), inputs[2].offset() * inputs[2].dtype().size());
    let dyn_idx = if has_dyn != 0 { 3 } else { 0 };
    enc.set_buffer(3, ins[dyn_idx].buffer(), inputs[dyn_idx].offset() * inputs[dyn_idx].dtype().size());
    enc.set_buffer(4, out.buffer(), 0);
    enc.set_bytes(5, &params.to_bytes());
    let total = b * t * c;
    if total == 0 {
        return Ok(0);
    }
    enc.dispatch_threadgroups(MTLSize::x(total.div_ceil(256)), MTLSize::x(256));
    Ok(1)
}
