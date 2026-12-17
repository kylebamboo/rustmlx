//! Zero-copy pointer-array batched Split-K FlashDecoding (`Prim::FastFlashDecodeBatch`) across
//! `B <= MAX_FLASH_DECODE_BATCH` independent slots (`ExecMode::Fast`, `D in {64, 128, 256, 512}`).

use super::NodeEncoder;
use crate::alloc::Storage;
use crate::array::Array;
use crate::layout::kv_head_stride;
use crate::{Error, Result};
use kernels::metal::MTLSize;
use std::sync::Arc;

/// Maximum slots in one pointer-array batched FlashDecode dispatch (fits inline constant buffers).
pub(crate) const MAX_FLASH_DECODE_BATCH: usize = 16;

fn build_slot_kv_tables(
    ks: &[Array],
    k_stors: &[Arc<Storage>],
    vs: &[Array],
    v_stors: &[Arc<Storage>],
    enc: &NodeEncoder<'_>,
) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    let b = ks.len();
    let mut k_ptrs = Vec::with_capacity(b * 8);
    let mut v_ptrs = Vec::with_capacity(b * 8);
    let mut kv_hs_bytes = Vec::with_capacity(b * 8);
    for (((ka, ks_s), va), vs_s) in ks.iter().zip(k_stors).zip(vs).zip(v_stors) {
        let Some(k_hs) = kv_head_stride(ka.shape(), ka.strides()) else {
            return Err(Error::Internal("FastFlashDecodeBatch K is not head-strided".into()));
        };
        if kv_head_stride(va.shape(), va.strides()) != Some(k_hs) {
            return Err(Error::Internal("FastFlashDecodeBatch K/V head stride mismatch".into()));
        }
        enc.use_resource(ks_s.buffer(), false);
        enc.use_resource(vs_s.buffer(), false);
        let k_off = ka
            .offset()
            .checked_mul(ka.dtype().size())
            .and_then(|o| u64::try_from(o).ok())
            .ok_or_else(|| Error::Internal("FastFlashDecodeBatch K offset overflow".into()))?;
        let v_off = va
            .offset()
            .checked_mul(va.dtype().size())
            .and_then(|o| u64::try_from(o).ok())
            .ok_or_else(|| Error::Internal("FastFlashDecodeBatch V offset overflow".into()))?;
        let k_addr = ks_s
            .buffer()
            .gpu_address()
            .checked_add(k_off)
            .ok_or_else(|| Error::Internal("FastFlashDecodeBatch K gpuAddress overflow".into()))?;
        let v_addr = vs_s
            .buffer()
            .gpu_address()
            .checked_add(v_off)
            .ok_or_else(|| Error::Internal("FastFlashDecodeBatch V gpuAddress overflow".into()))?;
        k_ptrs.extend_from_slice(&k_addr.to_ne_bytes());
        v_ptrs.extend_from_slice(&v_addr.to_ne_bytes());
        kv_hs_bytes.extend_from_slice(&(k_hs as u64).to_ne_bytes());
    }
    Ok((k_ptrs, v_ptrs, kv_hs_bytes))
}

/// Encode `Prim::FastFlashDecodeBatch` on GPU in 2 dispatches across all `B` slots:
/// `t1_attn_flash_decode_batch_d{D}_{dt}` followed by `t1_attn_flash_decode_reduce_{q_dt}`.
///
/// Inputs: `[q [1, H, M_tot, D], meta [M_tot, 4] u32, K_0..K_{B-1}, V_0..V_{B-1}]`.
/// Output: `[1, M_tot, H * D]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_flash_decode_batch_gpu(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    scale_bits: u32,
    num_slots: u16,
    max_vis: u32,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    let b = num_slots as usize;
    if b == 0 || b > MAX_FLASH_DECODE_BATCH || inputs.len() != 2 + 2 * b {
        return Err(Error::Internal(format!(
            "FastFlashDecodeBatch invalid slot count {b} for {} inputs",
            inputs.len()
        )));
    }
    let q = &inputs[0];
    let meta = &inputs[1];
    let &[1, h, m_tot, d] = q.shape() else {
        return Err(Error::Internal(format!(
            "FastFlashDecodeBatch expects Q [1, H, M_tot, D], got {:?}",
            q.shape()
        )));
    };
    let hkv = inputs[2].shape()[1];
    let (k_ptrs, v_ptrs, kv_hs_bytes) =
        build_slot_kv_tables(&inputs[2..2 + b], &ins[2..2 + b], &inputs[2 + b..], &ins[2 + b..], enc)?;

    let rows = m_tot * h;
    let splits = ((max_vis as usize) / 64).clamp(1, (256usize.div_ceil(rows.max(1))).clamp(2, 32));
    let part_stride = d + 2;
    let partials = Arc::new(Storage::alloc(rows * splits * part_stride * 4)?);

    let mut fp = [0u8; 88];
    fp[0..4].copy_from_slice(&1u32.to_ne_bytes()); // b = 1
    fp[4..8].copy_from_slice(&(h as u32).to_ne_bytes());
    fp[8..12].copy_from_slice(&(hkv as u32).to_ne_bytes());
    fp[12..16].copy_from_slice(&(m_tot as u32).to_ne_bytes()); // tq = m_tot
    fp[16..20].copy_from_slice(&max_vis.to_ne_bytes());
    fp[20..24].copy_from_slice(&(d as u32).to_ne_bytes());
    fp[36..40].copy_from_slice(&(splits as u32).to_ne_bytes());
    fp[40..44].copy_from_slice(&(d as u32).to_ne_bytes());
    fp[48..52].copy_from_slice(&scale_bits.to_ne_bytes());
    fp[80..88].copy_from_slice(&(q.offset() as u64).to_ne_bytes());

    let dt = crate::kvcache::kernel_dt(node.dtype(), inputs[2].dtype());
    let dec_pso = ctx.pipeline(&format!("t1_attn_flash_decode_batch_d{d}_{dt}"))?;
    let red_pso = ctx.pipeline(&format!("t1_attn_flash_decode_reduce_{}", node.dtype().name()))?;

    enc.set_pipeline(&dec_pso);
    enc.set_buffer(0, ins[0].buffer(), 0);
    enc.set_bytes(1, &k_ptrs);
    enc.set_bytes(2, &v_ptrs);
    enc.set_bytes(3, &kv_hs_bytes);
    enc.set_buffer(4, ins[1].buffer(), meta.offset() * 4);
    enc.set_buffer(5, partials.buffer(), 0);
    enc.set_bytes(6, &fp);
    enc.dispatch_threadgroups(MTLSize::new(splits, rows, 1), MTLSize::x(128));

    enc.set_pipeline(&red_pso);
    enc.set_buffer(0, partials.buffer(), 0);
    enc.set_buffer(1, out.buffer(), 0);
    enc.set_bytes(2, &fp);
    enc.dispatch_threadgroups(MTLSize::new(d.div_ceil(32), rows, 1), MTLSize::x(32));

    scratch.push(partials);
    Ok(2)
}
