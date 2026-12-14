//! On-device QSA top-k block selection, ascending block->key expansion, and causal tail append
//! (`Prim::QsaSelect`, `docs/FP_CONTRACT_QWEN4.md` §3.4): Metal GPU dispatch (`qsa_attention.metal`)
//! and 0-ULP CPU reference twin.

use crate::alloc::Storage;
use crate::array::{Array, Prim};
use crate::layout::span;
use crate::{Dtype, Error, Result};
use kernels::metal::MTLSize;
use kernels::{QsaSelectParams, THREADGROUP};
use std::sync::Arc;

fn u32_of(v: usize, what: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Unsupported(format!("{what} beyond 2^32-1")))
}

/// Construct an on-device [`Prim::QsaSelect`] node over `s_vis` (`[B, Tq, pool_width]` `F32`) and
/// return zero-copy contiguous `(key_idx [B, Tq, max_keys], counts [B, Tq])` `U32` views.
pub(crate) fn try_qsa_select(
    s_vis: &Array,
    offset: usize,
    n_pool: usize,
    r: usize,
    b_top: usize,
    max_keys: usize,
) -> Result<(Array, Array)> {
    let &[b, tq, pool_width] = s_vis.shape() else {
        return Err(Error::InvalidArgument(format!(
            "qsa_select expects 3-D s_vis [B, Tq, pool_width], got {:?}",
            s_vis.shape()
        )));
    };
    if s_vis.dtype() != Dtype::F32 {
        return Err(Error::InvalidArgument(format!(
            "qsa_select expects F32 s_vis, got {:?}",
            s_vis.dtype()
        )));
    }
    if b == 0
        || tq == 0
        || r == 0
        || b_top == 0
        || n_pool == 0
        || pool_width < n_pool
        || max_keys == 0
    {
        return Err(Error::InvalidArgument(format!(
            "qsa_select invalid dims: s_vis {:?}, n_pool={n_pool}, r={r}, b_top={b_top}, max_keys={max_keys}",
            s_vis.shape()
        )));
    }
    let tk = offset
        .checked_add(tq)
        .ok_or_else(|| Error::Unsupported("qsa_select offset + tq overflow".into()))?;
    let _ = u32_of(tk, "QSA key length")?;
    let nr = n_pool
        .checked_mul(r)
        .ok_or_else(|| Error::Unsupported("qsa_select n_pool * r overflow".into()))?;
    let _ = u32_of(nr, "QSA pooled key count")?;
    let bt = b
        .checked_mul(tq)
        .ok_or_else(|| Error::Unsupported("qsa_select B * Tq overflow".into()))?;
    let _ = u32_of(bt, "QSA query rows")?;
    let stride = max_keys
        .checked_add(1)
        .ok_or_else(|| Error::Unsupported("qsa_select max_keys + 1 overflow".into()))?;
    let out_len = bt
        .checked_mul(stride)
        .ok_or_else(|| Error::Unsupported("qsa_select output length overflow".into()))?;

    let params = QsaSelectParams {
        b: u32_of(b, "QSA batch")?,
        tq: u32_of(tq, "QSA query tokens")?,
        pool_width: u32_of(pool_width, "QSA pool_width")?,
        n_pool: u32_of(n_pool, "QSA n_pool")?,
        offset: u32_of(offset, "QSA offset")?,
        r: u32_of(r, "QSA compress_ratio")?,
        b_top: u32_of(b_top, "QSA b_top")?,
        max_keys: u32_of(max_keys, "QSA max_keys")?,
    };
    let sc = s_vis.try_contiguous()?;
    let packed = Array::op(Prim::QsaSelect(params), Dtype::U32, vec![out_len], s_vis.device(), vec![sc])?;
    let counts = packed.try_slice(0, 0, bt)?.try_reshape(&[b, tq])?;
    let key_idx = packed
        .try_slice(0, bt, out_len)?
        .try_reshape(&[b, tq, max_keys])?;
    Ok((key_idx, counts))
}

/// GPU Metal encoder for [`Prim::QsaSelect`].
pub(crate) fn encode_gpu(
    (ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder),
    params: &QsaSelectParams,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    let s_vis = &inputs[0];
    let bt = (params.b as usize)
        .checked_mul(params.tq as usize)
        .ok_or_else(|| Error::Unsupported("QsaSelect B * Tq overflow".into()))?;
    let pbytes = params.to_bytes();

    if (params.n_pool as usize) <= crate::moe::MAX_EXPERTS {
        let p = ctx.pipeline("qsa_select_small")?;
        enc.set_pipeline(&p);
        enc.set_buffer(0, ins[0].buffer(), s_vis.offset() * 4);
        enc.set_buffer(1, out.buffer(), 0);
        enc.set_bytes(2, &pbytes);
        enc.dispatch_threadgroups(MTLSize::x(bt), MTLSize::x(THREADGROUP));
        return Ok(1);
    }

    let npow2 = (params.n_pool as usize).next_power_of_two();
    let b_pow2 = (params.b_top as usize).max(1).next_power_of_two();
    let total = bt
        .checked_mul(npow2)
        .ok_or_else(|| Error::Unsupported("QsaSelect sort key count overflow".into()))?;
    let total_b = bt
        .checked_mul(b_pow2)
        .ok_or_else(|| Error::Unsupported("QsaSelect asc key count overflow".into()))?;
    let total_out = bt
        .checked_mul(1usize + params.max_keys as usize)
        .ok_or_else(|| Error::Unsupported("QsaSelect output element count overflow".into()))?;
    let (npow2_32, total32) = (u32_of(npow2, "QsaSelect npow2")?, u32_of(total, "QsaSelect total")?);
    let (b_pow2_32, total_b32) = (u32_of(b_pow2, "QsaSelect b_pow2")?, u32_of(total_b, "QsaSelect total_b")?);
    let total_out32 = u32_of(total_out, "QsaSelect total_out")?;

    let keys_bytes = total
        .checked_mul(8)
        .ok_or_else(|| Error::Unsupported("QsaSelect sort key bytes overflow".into()))?;
    let asc_bytes = total_b
        .checked_mul(8)
        .ok_or_else(|| Error::Unsupported("QsaSelect asc key bytes overflow".into()))?;
    let keys = Arc::new(Storage::alloc(keys_bytes)?);
    let asc_keys = Arc::new(Storage::alloc(asc_bytes)?);

    let mut dispatches = 0usize;
    let p_init = ctx.pipeline("qsa_select_init_keys")?;
    enc.set_pipeline(&p_init);
    enc.set_buffer(0, ins[0].buffer(), s_vis.offset() * 4);
    enc.set_buffer(1, keys.buffer(), 0);
    enc.set_bytes(2, &pbytes);
    enc.set_value(3, npow2_32);
    enc.set_value(4, total32);
    enc.dispatch_threads(MTLSize::x(total), MTLSize::x(THREADGROUP));
    dispatches += 1;

    dispatches += crate::eval::encode_bitonic_u64(ctx, enc, keys.buffer(), bt, npow2)?;

    let p_rekey = ctx.pipeline("qsa_select_rekey_asc")?;
    enc.set_pipeline(&p_rekey);
    enc.set_buffer(0, keys.buffer(), 0);
    enc.set_buffer(1, asc_keys.buffer(), 0);
    enc.set_bytes(2, &pbytes);
    enc.set_value(3, npow2_32);
    enc.set_value(4, b_pow2_32);
    enc.set_value(5, total_b32);
    enc.dispatch_threads(MTLSize::x(total_b), MTLSize::x(THREADGROUP));
    dispatches += 1;

    dispatches += crate::eval::encode_bitonic_u64(ctx, enc, asc_keys.buffer(), bt, b_pow2)?;

    let p_emit = ctx.pipeline("qsa_select_emit_large")?;
    enc.set_pipeline(&p_emit);
    enc.set_buffer(0, asc_keys.buffer(), 0);
    enc.set_buffer(1, out.buffer(), 0);
    enc.set_bytes(2, &pbytes);
    enc.set_value(3, b_pow2_32);
    enc.set_value(4, total_out32);
    enc.dispatch_threads(MTLSize::x(total_out), MTLSize::x(THREADGROUP));
    dispatches += 1;

    scratch.push(keys);
    scratch.push(asc_keys);
    Ok(dispatches)
}

/// Pure-Rust `reference`-crate CPU twin of [`Prim::QsaSelect`].
pub(crate) fn run_cpu(
    params: &QsaSelectParams,
    inputs: &[Array],
    ins: &[Arc<Storage>],
) -> Result<Vec<u32>> {
    let s_vis = &inputs[0];
    let (lo, hi) = span(s_vis.shape(), s_vis.strides(), s_vis.offset());
    let sb = ins[0].buffer().to_vec::<u32>(lo, hi - lo)?;
    let base_off = s_vis.offset() - lo;

    let (b, tq) = (params.b as usize, params.tq as usize);
    let (pool_width, n_pool) = (params.pool_width as usize, params.n_pool as usize);
    let (offset, r, b_top, max_keys) = (
        params.offset as usize,
        params.r as usize,
        params.b_top as usize,
        params.max_keys as usize,
    );
    let bt = b * tq;
    let mut out = vec![0u32; bt * (1 + max_keys)];

    for row in 0..bt {
        let i = row % tq;
        let p1 = offset + i + 1;
        let nv = (p1 / r).min(n_pool);
        let kb = nv.min(b_top);
        let tail_start = nv * r;
        let tail_len = p1 - tail_start;
        let m_i = kb * r + tail_len;
        out[row] = m_i as u32;
        let idx_base = bt + row * max_keys;

        if kb == nv {
            for col in 0..m_i.min(max_keys) {
                out[idx_base + col] = col as u32;
            }
            continue;
        }
        let s_base = base_off + row * pool_width;
        let mut keyed: Vec<(u32, u32)> = (0..nv)
            .map(|bl| (reference::moe::desc_key(f32::from_bits(sb[s_base + bl])), bl as u32))
            .collect();
        keyed.sort_unstable();
        let mut top_blocks: Vec<u32> = keyed[..kb].iter().map(|&(_, bl)| bl).collect();
        top_blocks.sort_unstable();

        for (u, &bl) in top_blocks.iter().enumerate() {
            let dst = idx_base + u * r;
            let src = bl * (r as u32);
            for sub in 0..r {
                out[dst + sub] = src + (sub as u32);
            }
        }
        for t in 0..tail_len {
            out[idx_base + kb * r + t] = (tail_start + t) as u32;
        }
    }
    Ok(out)
}
