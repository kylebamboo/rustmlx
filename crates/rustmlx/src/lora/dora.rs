//! Weight-Decomposed Low-Rank Adaptation (DoRA & QDoRA, `use_dora: true`;
//! `docs/FP_CONTRACT_DORA.md` §2): zero-copy frozen base weight handles, row-chunked `F32`
//! `||W + s * B @ A||_2` denominator evaluation (`DORA_NORM_CHUNK_ROWS = 256`, zero persistent
//! dequant cache), bias-preserving 2-D and 3-D MoE forward application, and dense `merge_into`.

use super::Module;
use crate::moe::Experts;
use crate::nn::{FeedForward, Linear, LlamaModel, Mixer, Projections};
use crate::{Array, BinaryOp, CompareOp, Dtype, Error, GgufFormat, GgufWeight, Result};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Maximum output rows dequantised at once while computing `||W + s * B @ A||_2`
/// (`docs/FP_CONTRACT_DORA.md` §2.2).
pub const DORA_NORM_CHUNK_ROWS: usize = 256;

/// Test override for [`DORA_NORM_CHUNK_ROWS`] (`0` = default `256`).
#[doc(hidden)]
pub static DORA_NORM_CHUNK_ROWS_FORCE: AtomicUsize = AtomicUsize::new(0);

/// Zero-copy `Arc` handles to a frozen 2-D projection slice or 3-D MoE expert stack.
#[derive(Clone)]
pub(crate) enum DoraBase {
    Dense2d {
        w: Array,
        row_offset: usize,
        row_len: usize,
        out_tiled: Option<(usize, usize, usize)>,
    },
    Quantized2d {
        wq: Array,
        scales: Array,
        biases: Array,
        row_offset: usize,
        row_len: usize,
        group: usize,
        bits: u32,
        out_tiled: Option<(usize, usize, usize)>,
    },
    Gguf2d {
        qs: Array,
        meta: Array,
        format: GgufFormat,
        row_offset: usize,
        row_len: usize,
        cols: usize,
        out_tiled: Option<(usize, usize, usize)>,
    },
    ExpertsDense {
        w: Array,
        row_offset: usize,
        row_len: usize,
    },
    ExpertsQuantized {
        wq: Array,
        scales: Array,
        biases: Array,
        row_offset: usize,
        row_len: usize,
        group: usize,
        bits: u32,
    },
    ExpertsGguf {
        qs: Array,
        meta: Array,
        format: GgufFormat,
        num_experts: usize,
        total_out: usize,
        row_offset: usize,
        row_len: usize,
        cols: usize,
    },
}

/// Per-layer DoRA trainable magnitude vector `m`, detached denominator `norm = ||W + s * B @ A||_2`,
/// zero-copy frozen base handle, and optional unscaled projection bias.
#[derive(Clone)]
pub(crate) struct DoraState {
    /// Trainable `lora_magnitude_vector`: `F32 [out]` (2-D) or `F32 [E, out]` (3-D packed MoE).
    pub m: Array,
    /// Detached `||W + s * B @ A||_2`: `F32 [out]` (2-D) or `F32 [E, out]` (3-D packed MoE).
    pub norm: Array,
    pub base: DoraBase,
    pub bias: Option<Array>,
}

fn from_linear_slice(
    lin: &Linear,
    row_offset: usize,
    row_len: usize,
    out_tiled: Option<(usize, usize, usize)>,
) -> Result<(DoraBase, Option<Array>)> {
    let slice_bias = |b: &Option<Array>| -> Result<Option<Array>> {
        match b {
            None => Ok(None),
            Some(arr) if row_offset == 0 && row_len == arr.size() => Ok(Some(arr.clone())),
            Some(arr) => Ok(Some(arr.try_slice(0, row_offset, row_offset + row_len)?)),
        }
    };
    match lin {
        Linear::Dense { w, bias } => Ok((
            DoraBase::Dense2d { w: w.clone(), row_offset, row_len, out_tiled },
            slice_bias(bias)?,
        )),
        Linear::Quantized { wq, scales, biases, group, bits, bias } => Ok((
            DoraBase::Quantized2d {
                wq: wq.clone(),
                scales: scales.clone(),
                biases: biases.clone(),
                row_offset,
                row_len,
                group: *group,
                bits: *bits,
                out_tiled,
            },
            slice_bias(bias)?,
        )),
        Linear::Gguf { w, bias } => {
            let (qs, meta) = w.try_planes()?;
            Ok((
                DoraBase::Gguf2d {
                    qs: qs.clone(),
                    meta: meta.clone(),
                    format: w.format(),
                    row_offset,
                    row_len,
                    cols: w.cols(),
                    out_tiled,
                },
                slice_bias(bias)?,
            ))
        }
    }
}

fn from_projections(proj: &Projections, slot: usize) -> Result<(DoraBase, Option<Array>)> {
    match proj {
        Projections::Separate(ls) => {
            let l = ls.get(slot).ok_or_else(|| Error::Internal(format!("DoRA projection slot {slot} out of bounds")))?;
            from_linear_slice(l, 0, l.out_features(), None)
        }
        Projections::Fused { layer, sizes } => {
            let &len = sizes.get(slot).ok_or_else(|| Error::Internal(format!("DoRA fused slot {slot} out of bounds")))?;
            let off: usize = sizes[..slot].iter().sum();
            from_linear_slice(layer, off, len, None)
        }
        Projections::Grouped { groups, .. } => {
            for (layer, meta) in groups {
                let mut off = 0usize;
                for &(idx, len) in meta {
                    if idx == slot {
                        return from_linear_slice(layer, off, len, None);
                    }
                    off += len;
                }
            }
            Err(Error::Internal(format!("DoRA grouped slot {slot} out of bounds")))
        }
    }
}

fn from_experts_slice(ex: &Experts, row_offset: usize, row_len: Option<usize>) -> Result<(DoraBase, Option<Array>)> {
    match ex {
        Experts::Dense { w } => {
            let out = w.shape().get(1).copied().unwrap_or(0);
            Ok((DoraBase::ExpertsDense { w: w.clone(), row_offset, row_len: row_len.unwrap_or(out) }, None))
        }
        Experts::Quantized { wq, scales, biases, group, bits } => {
            let out = wq.shape().get(1).copied().unwrap_or(0);
            Ok((
                DoraBase::ExpertsQuantized {
                    wq: wq.clone(),
                    scales: scales.clone(),
                    biases: biases.clone(),
                    row_offset,
                    row_len: row_len.unwrap_or(out),
                    group: *group,
                    bits: *bits,
                },
                None,
            ))
        }
        Experts::Gguf { w } => {
            let &[num_experts, total_out, cols] = w.shape() else {
                return Err(Error::Internal(format!("DoRA GGUF experts unexpected shape {:?}", w.shape())));
            };
            let (qs, meta) = w.try_planes()?;
            Ok((
                DoraBase::ExpertsGguf {
                    qs: qs.clone(),
                    meta: meta.clone(),
                    format: w.format(),
                    num_experts,
                    total_out,
                    row_offset,
                    row_len: row_len.unwrap_or(total_out),
                    cols,
                },
                None,
            ))
        }
    }
}

impl DoraBase {
    /// Extract a zero-copy frozen weight handle and optional bias slice for `(layer_idx, module)`.
    pub(crate) fn extract(model: &LlamaModel, layer_idx: usize, module: Module) -> Result<(DoraBase, Option<Array>)> {
        if let Some(ink) = &model.inkling2 {
            let il = ink
                .layers
                .get(layer_idx)
                .ok_or_else(|| Error::InvalidArgument(format!("Inkling 2 DoRA layer {layer_idx} >= {}", ink.layers.len())))?;
            let im = il.moe.intermediate_size;
            return match module {
                Module::Q => from_projections(&il.q_rel_sink_gate, 0),
                Module::AttnGate => from_projections(&il.q_rel_sink_gate, 3),
                Module::K => from_linear_slice(&il.k_proj, 0, il.k_proj.out_features(), None),
                Module::V => from_linear_slice(&il.v_proj, 0, il.v_proj.out_features(), None),
                Module::O => from_linear_slice(&il.o_proj, 0, il.o_proj.out_features(), None),
                Module::Gate => from_experts_slice(&il.moe.gate_up, 0, Some(im)),
                Module::Up => from_experts_slice(&il.moe.gate_up, im, Some(im)),
                Module::Down => from_experts_slice(&il.moe.down, 0, None),
                other => Err(Error::Unsupported(format!("Inkling 2 has no DoRA module {other:?}"))),
            };
        }
        let block = model
            .layers
            .get(layer_idx)
            .ok_or_else(|| Error::InvalidArgument(format!("DoRA layer {layer_idx} >= {}", model.layers.len())))?;
        match module {
            Module::Q | Module::K | Module::V | Module::O => {
                let Mixer::Attention(a) = &block.mixer else {
                    return Err(Error::Internal(format!("layer {layer_idx} has non-attention mixer for {module:?}")));
                };
                match module {
                    Module::Q => from_projections(&a.qkv, 0),
                    Module::K => from_projections(&a.qkv, 1),
                    Module::V => from_projections(&a.qkv, 2),
                    Module::O => from_linear_slice(&a.o, 0, a.o.out_features(), None),
                    _ => unreachable!(),
                }
            }
            Module::AttnGate => {
                let muse = model.muse.as_ref().ok_or_else(|| Error::Internal("AttnGate without MuseExtra".into()))?;
                let ml = muse.layers.get(layer_idx).ok_or_else(|| Error::Internal("MuseExtra layer out of bounds".into()))?;
                if let Some(ag) = &ml.attn_gate {
                    from_linear_slice(ag, 0, ag.out_features(), None)
                } else {
                    let Mixer::Attention(a) = &block.mixer else {
                        return Err(Error::Internal(format!("layer {layer_idx} has non-attention mixer for AttnGate")));
                    };
                    from_projections(&a.qkv, 3)
                }
            }
            Module::InProjQkv | Module::InProjZ | Module::InProjB | Module::InProjA | Module::OutProj => {
                let Mixer::Linear(la) = &block.mixer else {
                    return Err(Error::Internal(format!("layer {layer_idx} has non-linear mixer for {module:?}")));
                };
                match module {
                    Module::InProjQkv => from_projections(&la.proj, 0),
                    Module::InProjZ => from_projections(&la.proj, 1),
                    Module::InProjB => from_projections(&la.proj, 2),
                    Module::InProjA => from_projections(&la.proj, 3),
                    Module::OutProj => {
                        let (hv, dv) = (la.cfg.num_v_heads, la.cfg.v_head_dim);
                        let tiled = la.out_tiled.filter(|&hk| hk > 0 && hv.is_multiple_of(hk)).map(|hk| (hk, hv, dv));
                        from_linear_slice(&la.out, 0, la.out.out_features(), tiled)
                    }
                    _ => unreachable!(),
                }
            }
            Module::Gate | Module::Up | Module::Down => match &block.mlp {
                FeedForward::Dense(mlp) => match module {
                    Module::Gate => from_projections(&mlp.gate_up, 0),
                    Module::Up => from_projections(&mlp.gate_up, 1),
                    Module::Down => from_linear_slice(&mlp.down, 0, mlp.down.out_features(), None),
                    _ => unreachable!(),
                },
                FeedForward::Moe(moe) => match module {
                    Module::Gate => from_experts_slice(&moe.gate, 0, None),
                    Module::Up => from_experts_slice(&moe.up, 0, None),
                    Module::Down => from_experts_slice(&moe.down, 0, None),
                    _ => unreachable!(),
                },
            },
            Module::SharedGate | Module::SharedUp | Module::SharedDown => {
                let FeedForward::Moe(moe) = &block.mlp else {
                    return Err(Error::Internal(format!("layer {layer_idx} has no MoE for {module:?}")));
                };
                let sh = moe.shared.as_ref().ok_or_else(|| Error::Internal(format!("layer {layer_idx} has no shared_expert")))?;
                match module {
                    Module::SharedGate => from_projections(&sh.mlp.gate_up, 0),
                    Module::SharedUp => from_projections(&sh.mlp.gate_up, 1),
                    Module::SharedDown => from_linear_slice(&sh.mlp.down, 0, sh.mlp.down.out_features(), None),
                    _ => unreachable!(),
                }
            }
        }
    }
}

fn norm_chunk_rows() -> usize {
    let f = DORA_NORM_CHUNK_ROWS_FORCE.load(Ordering::Relaxed);
    if f > 0 { f } else { DORA_NORM_CHUNK_ROWS }
}

fn untile_cols(w: Array, rows: usize, tiled: Option<(usize, usize, usize)>) -> Result<Array> {
    let Some((hk, hv, dv)) = tiled else {
        return Ok(w);
    };
    w.try_reshape(&[rows, hv / hk, hk, dv])?
        .try_transpose(&[0, 2, 1, 3])?
        .try_reshape(&[rows, hv * dv])
}

fn validate_nonneg_finite(norm: &Array) -> Result<()> {
    let vals = norm.to_vec()?;
    if let Some((idx, &v)) = vals.iter().enumerate().find(|(_, v)| !(v.is_finite() && **v >= 0.0)) {
        return Err(Error::InvalidArgument(format!(
            "DoRA weight row L2 norm ||W + s * B @ A||_2 at row {idx} (shape {:?}) is {v} (expected finite >= 0)",
            norm.shape()
        )));
    }
    Ok(())
}

pub(crate) fn safe_denom_from_raw(raw_norm: &Array) -> Result<Array> {
    let dev = raw_norm.device();
    let zero = Array::scalar(0.0, dev)?;
    let one = Array::scalar(1.0, dev)?;
    let is_zero = raw_norm.try_compare(&zero, CompareOp::Eq)?;
    let denom = Array::try_where(&is_zero, &one, raw_norm)?.try_contiguous()?;
    crate::eval(&[&denom])?;
    Ok(denom)
}

/// Compute `(raw_norm, safe_denom)` where `raw_norm = ||W + scale * (B @ A)||_2` (`>= +0.0_f32`)
/// and `safe_denom = where(raw_norm == 0.0, 1.0, raw_norm)` (`docs/FP_CONTRACT_DORA.md` §2.2).
pub(crate) fn compute_dora_raw_and_denom(base: &DoraBase, a: &Array, b: &Array, scale: f32) -> Result<(Array, Array)> {
    let dev = a.device();
    let chunk = norm_chunk_rows();
    let s_arr = Array::scalar(scale, dev)?;
    let chunk_row_norm = |w_c: Array, b_c: &Array, a_2d: &Array| -> Result<Array> {
        let ba_c = b_c.try_matmul(a_2d)?;
        let v_c = w_c.try_binary(&ba_c.try_binary(&s_arr, BinaryOp::Mul)?, BinaryOp::Add)?;
        let n_c = v_c.try_binary(&v_c, BinaryOp::Mul)?.try_sum(-1)?.try_sqrt()?;
        crate::eval(&[&n_c])?;
        Ok(n_c)
    };

    let norm = match base {
        DoraBase::Dense2d { w, row_offset, row_len, out_tiled } => {
            let mut parts = Vec::with_capacity(row_len.div_ceil(chunk));
            for lo in (0..*row_len).step_by(chunk) {
                let hi = (lo + chunk).min(*row_len);
                let w_c = untile_cols(w.try_slice(0, row_offset + lo, row_offset + hi)?.try_astype(Dtype::F32)?, hi - lo, *out_tiled)?;
                parts.push(chunk_row_norm(w_c, &b.try_slice(0, lo, hi)?, a)?);
            }
            concat_chunks(parts)?
        }
        DoraBase::Quantized2d { wq, scales, biases, row_offset, row_len, group, bits, out_tiled } => {
            let mut parts = Vec::with_capacity(row_len.div_ceil(chunk));
            for lo in (0..*row_len).step_by(chunk) {
                let hi = (lo + chunk).min(*row_len);
                let (r0, r1) = (row_offset + lo, row_offset + hi);
                let dq = Array::try_dequantize(
                    &wq.try_slice(0, r0, r1)?,
                    &scales.try_slice(0, r0, r1)?,
                    &biases.try_slice(0, r0, r1)?,
                    *group,
                    *bits,
                )?
                .try_astype(Dtype::F32)?;
                let w_c = untile_cols(dq, hi - lo, *out_tiled)?;
                parts.push(chunk_row_norm(w_c, &b.try_slice(0, lo, hi)?, a)?);
            }
            concat_chunks(parts)?
        }
        DoraBase::Gguf2d { qs, meta, format, row_offset, row_len, cols, out_tiled } => {
            let mut parts = Vec::with_capacity(row_len.div_ceil(chunk));
            for lo in (0..*row_len).step_by(chunk) {
                let hi = (lo + chunk).min(*row_len);
                let (r0, r1, hc) = (row_offset + lo, row_offset + hi, hi - lo);
                let gw = GgufWeight::from_planes(*format, vec![hc, *cols], qs.try_slice(0, r0, r1)?, meta.try_slice(0, r0, r1)?);
                let w_c = untile_cols(gw.try_dequantize(Dtype::F32)?, hc, *out_tiled)?;
                parts.push(chunk_row_norm(w_c, &b.try_slice(0, lo, hi)?, a)?);
            }
            concat_chunks(parts)?
        }
        DoraBase::ExpertsDense { w, row_offset, row_len } => {
            let &[ne, total_out, cols] = w.shape() else {
                return Err(Error::Internal("ExpertsDense rank != 3".into()));
            };
            let out = *row_len;
            let r = a.shape()[1];
            let mut parts = Vec::with_capacity(ne * out.div_ceil(chunk));
            for e in 0..ne {
                let a_e = a.try_slice(0, e, e + 1)?.try_reshape(&[r, cols])?;
                let b_e = b.try_slice(0, e, e + 1)?.try_reshape(&[out, r])?;
                let w_e = w.try_slice(0, e, e + 1)?.try_reshape(&[total_out, cols])?;
                for lo in (0..out).step_by(chunk) {
                    let hi = (lo + chunk).min(out);
                    let w_c = w_e.try_slice(0, row_offset + lo, row_offset + hi)?.try_astype(Dtype::F32)?;
                    parts.push(chunk_row_norm(w_c, &b_e.try_slice(0, lo, hi)?, &a_e)?);
                }
            }
            concat_chunks(parts)?.try_reshape(&[ne, out])?.try_contiguous()?
        }
        DoraBase::ExpertsQuantized { wq, scales, biases, row_offset, row_len, group, bits } => {
            let &[ne, total_out, w_cols] = wq.shape() else {
                return Err(Error::Internal("ExpertsQuantized rank != 3".into()));
            };
            let out = *row_len;
            let g_cols = scales.shape()[2];
            let cols = g_cols * group;
            let r = a.shape()[1];
            let mut parts = Vec::with_capacity(ne * out.div_ceil(chunk));
            for e in 0..ne {
                let a_e = a.try_slice(0, e, e + 1)?.try_reshape(&[r, cols])?;
                let b_e = b.try_slice(0, e, e + 1)?.try_reshape(&[out, r])?;
                let q_e = wq.try_slice(0, e, e + 1)?.try_reshape(&[total_out, w_cols])?;
                let s_e = scales.try_slice(0, e, e + 1)?.try_reshape(&[total_out, g_cols])?;
                let z_e = biases.try_slice(0, e, e + 1)?.try_reshape(&[total_out, g_cols])?;
                for lo in (0..out).step_by(chunk) {
                    let hi = (lo + chunk).min(out);
                    let (r0, r1) = (row_offset + lo, row_offset + hi);
                    let w_c = Array::try_dequantize(
                        &q_e.try_slice(0, r0, r1)?,
                        &s_e.try_slice(0, r0, r1)?,
                        &z_e.try_slice(0, r0, r1)?,
                        *group,
                        *bits,
                    )?
                    .try_astype(Dtype::F32)?;
                    parts.push(chunk_row_norm(w_c, &b_e.try_slice(0, lo, hi)?, &a_e)?);
                }
            }
            concat_chunks(parts)?.try_reshape(&[ne, out])?.try_contiguous()?
        }
        DoraBase::ExpertsGguf { qs, meta, format, num_experts, total_out, row_offset, row_len, cols } => {
            let (ne, total_out, out, cols) = (*num_experts, *total_out, *row_len, *cols);
            let r = a.shape()[1];
            let mut parts = Vec::with_capacity(ne * out.div_ceil(chunk));
            for e in 0..ne {
                let a_e = a.try_slice(0, e, e + 1)?.try_reshape(&[r, cols])?;
                let b_e = b.try_slice(0, e, e + 1)?.try_reshape(&[out, r])?;
                for lo in (0..out).step_by(chunk) {
                    let hi = (lo + chunk).min(out);
                    let (r0, r1, hc) = (e * total_out + row_offset + lo, e * total_out + row_offset + hi, hi - lo);
                    let gw = GgufWeight::from_planes(*format, vec![hc, cols], qs.try_slice(0, r0, r1)?, meta.try_slice(0, r0, r1)?);
                    let w_c = gw.try_dequantize(Dtype::F32)?;
                    parts.push(chunk_row_norm(w_c, &b_e.try_slice(0, lo, hi)?, &a_e)?);
                }
            }
            concat_chunks(parts)?.try_reshape(&[ne, out])?.try_contiguous()?
        }
    };
    crate::eval(&[&norm])?;
    validate_nonneg_finite(&norm)?;
    let denom = safe_denom_from_raw(&norm)?;
    Ok((norm, denom))
}

/// Compute safe detached DoRA denominator `where(||W + s * B @ A||_2 == 0, 1, ||W + s * B @ A||_2)`.
pub(crate) fn compute_dora_norm(base: &DoraBase, a: &Array, b: &Array, scale: f32) -> Result<Array> {
    Ok(compute_dora_raw_and_denom(base, a, b, scale)?.1)
}

fn concat_chunks(mut parts: Vec<Array>) -> Result<Array> {
    if parts.len() == 1 {
        Ok(parts.swap_remove(0))
    } else {
        let refs: Vec<&Array> = parts.iter().collect();
        Array::try_concatenate(&refs, 0)?.try_contiguous()
    }
}

/// Apply 2-D DoRA (`docs/FP_CONTRACT_DORA.md` §2.3) keeping any projection `bias` unscaled and
/// preserving 0-ULP bit-identity at `B = +0.0, m == norm`.
pub(crate) fn apply_dora_2d(
    x_in: &Array,
    a: &Array,
    neg_b: &Array,
    scale: f32,
    dora: &DoraState,
    base: &Array,
) -> Result<Array> {
    let dev = x_in.device();
    let h = x_in.try_matmul(&a.try_t()?)?;
    let u = h.try_matmul(&neg_b.try_t()?)?;
    let d = u.try_binary(&Array::scalar(scale, dev)?, BinaryOp::Mul)?;
    let factor = dora.m.try_binary(&dora.norm, BinaryOp::Div)?;
    match &dora.bias {
        None => {
            let unscaled = base.try_astype(Dtype::F32)?.try_binary(&d, BinaryOp::Sub)?;
            unscaled.try_binary(&factor, BinaryOp::Mul)?.try_astype(base.dtype())
        }
        Some(bias) => {
            let base32 = base.try_astype(Dtype::F32)?;
            let wx32 = base32.try_binary(&bias.try_astype(Dtype::F32)?, BinaryOp::Sub)?;
            let fm1 = factor.try_binary(&Array::scalar(1.0, dev)?, BinaryOp::Sub)?;
            let base_term = base32.try_binary(&wx32.try_binary(&fm1, BinaryOp::Mul)?, BinaryOp::Add)?;
            base_term
                .try_binary(&d.try_binary(&factor, BinaryOp::Mul)?, BinaryOp::Sub)?
                .try_astype(base.dtype())
        }
    }
}

/// Apply 3-D packed MoE DoRA (`docs/FP_CONTRACT_DORA.md` §2.3).
pub(crate) fn apply_dora_gathered(
    x_in: &Array,
    idx: &Array,
    a: &Array,
    neg_b: &Array,
    scale: f32,
    dora: &DoraState,
    base: &Array,
) -> Result<Array> {
    let dev = x_in.device();
    let h = x_in.try_gather_matmul(idx, a)?;
    let u = h.try_gather_matmul(idx, neg_b)?;
    let d = u.try_binary(&Array::scalar(scale, dev)?, BinaryOp::Mul)?;
    let factor_all = dora.m.try_binary(&dora.norm, BinaryOp::Div)?;
    let idx_flat = idx.try_reshape(&[idx.size()])?;
    let factor = factor_all.try_take_rows(&idx_flat)?.try_reshape(base.shape())?;
    let unscaled = base.try_astype(Dtype::F32)?.try_binary(&d, BinaryOp::Sub)?;
    unscaled.try_binary(&factor, BinaryOp::Mul)?.try_astype(base.dtype())
}

/// Exact dense 2-D (`[out, in]`) or 3-D MoE (`[E, out, in]`) DoRA weight merge
/// `R_{dt_out}((m / ||W + s * B @ A||_2) * (f32(W) + s * (B @ A)))` (`docs/FP_CONTRACT_DORA.md` §2.3).
pub(crate) fn merge_dora_weight(
    w: &Array,
    a: &Array,
    b: &Array,
    scale: f32,
    m: &Array,
    dt_out: Dtype,
) -> Result<Array> {
    let dev = w.device();
    let ba = b.try_matmul(a)?;
    let delta = ba.try_binary(&Array::scalar(scale, dev)?, BinaryOp::Mul)?;
    let v = w.try_astype(Dtype::F32)?.try_binary(&delta, BinaryOp::Add)?;
    let raw_norm = v.try_binary(&v, BinaryOp::Mul)?.try_sum(-1)?.try_sqrt()?;
    let zero = Array::scalar(0.0, dev)?;
    let one = Array::scalar(1.0, dev)?;
    let norm = Array::try_where(&raw_norm.try_compare(&zero, CompareOp::Eq)?, &one, &raw_norm)?;
    let col_shape: Vec<usize> = m.shape().iter().copied().chain(std::iter::once(1)).collect();
    let factor = m.try_reshape(&col_shape)?.try_binary(&norm.try_reshape(&col_shape)?, BinaryOp::Div)?;
    v.try_binary(&factor, BinaryOp::Mul)?.try_astype(dt_out)?.try_contiguous()
}
