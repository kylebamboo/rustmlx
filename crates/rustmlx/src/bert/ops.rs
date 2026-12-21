//! Element-wise maths (owned `erf` / GELU, L2 normalisation, ALiBi), pooling + projection heads,
//! and the shared bidirectional attention used by every encoder family.

use crate::nn::Linear;
use crate::{Array, AttnMask, BinaryOp, CompareOp, Device, Dtype, Error, ExecMode, MatmulImpl, Result};
use super::{GeluKind, Pooling};

/// Owned 2-region `F32` `erf(z)` graph (`|err| <= 1.8e-7`, `<= 3` ULP everywhere):
/// - `|z| <= 1`: degree-5 Chebyshev odd polynomial `z * P(z^2)` (avoids `1 - exp(-z^2)` cancellation
///   near `0` and preserves `erf(±0.0) = ±0.0`),
/// - `1 < |z| < 4`: Abramowitz & Stegun 7.1.26 `sign(z) * (1 - poly(t) * exp(-z^2))`,
/// - `|z| >= 4`: `±1.0` (`1 - erfc(|z|) == 1.0_f32` to 0 ULP).
///
/// Built solely from Tier-2 elementwise ops so `GPU == CPU` is 0-ULP bit-exact.
#[allow(clippy::approx_constant)]
pub fn erf_f32(z: &Array) -> Result<Array> {
    if z.dtype() != Dtype::F32 {
        return Err(Error::InvalidArgument(format!("erf_f32 expects F32, got {:?}", z.dtype())));
    }
    let dev = z.device();
    let sc = |v: f32| Array::scalar(v, dev);
    let one = sc(1.0)?;
    let four = sc(4.0)?;
    let a = z.try_abs()?;
    let a_clamped = a.try_minimum(&four)?;
    let u = a_clamped.try_binary(&a_clamped, BinaryOp::Mul)?;

    // Small region (|z| <= 1): z * (c0 + u * (c1 + u * (c2 + u * (c3 + u * (c4 + u * c5)))))
    let p = sc(-0.000_564_806)?.try_binary(&u, BinaryOp::Mul)?;
    let p = sc(0.004_921_762)?.try_binary(&p, BinaryOp::Add)?.try_binary(&u, BinaryOp::Mul)?;
    let p = sc(-0.026_715_055)?.try_binary(&p, BinaryOp::Add)?.try_binary(&u, BinaryOp::Mul)?;
    let p = sc(0.112_803_17)?.try_binary(&p, BinaryOp::Add)?.try_binary(&u, BinaryOp::Mul)?;
    let p = sc(-0.376_123_43)?.try_binary(&p, BinaryOp::Add)?.try_binary(&u, BinaryOp::Mul)?;
    let small = z.try_binary(&sc(1.128_379_1)?.try_binary(&p, BinaryOp::Add)?, BinaryOp::Mul)?;

    // Tail region (1 < |z| < 4): A&S 7.1.26 rational * exp(-u)
    let t = one.try_binary(
        &one.try_binary(&sc(0.327_591_1)?.try_binary(&a, BinaryOp::Mul)?, BinaryOp::Add)?,
        BinaryOp::Div,
    )?;
    let h = sc(1.061_405_4)?.try_binary(&t, BinaryOp::Mul)?;
    let h = sc(-1.453_152)?.try_binary(&h, BinaryOp::Add)?.try_binary(&t, BinaryOp::Mul)?;
    let h = sc(1.421_413_7)?.try_binary(&h, BinaryOp::Add)?.try_binary(&t, BinaryOp::Mul)?;
    let h = sc(-0.284_496_74)?.try_binary(&h, BinaryOp::Add)?.try_binary(&t, BinaryOp::Mul)?;
    let poly = sc(0.254_829_6)?.try_binary(&h, BinaryOp::Add)?.try_binary(&t, BinaryOp::Mul)?;
    let exp_neg_u = u.try_neg()?.try_exp()?;
    let mag_raw = one.try_binary(&poly.try_binary(&exp_neg_u, BinaryOp::Mul)?, BinaryOp::Sub)?;
    let mag = Array::try_where(&a.try_compare(&four, CompareOp::Ge)?, &one, &mag_raw)?;
    let zero = sc(0.0)?;
    let tail = Array::try_where(&z.try_compare(&zero, CompareOp::Lt)?, &mag.try_neg()?, &mag)?;

    // Use `a <= 1` -> `small` (for NaN, `a <= 1` is false, falling through to `tail` which preserves NaN).
    Array::try_where(&a.try_compare(&one, CompareOp::Le)?, &small, &tail)
}

/// Owned `F32` exact-`erf` GELU: `(0.5 * x) * (1 + erf(x * (1 / sqrt(2))))`, returning `+0.0`
/// for `x <= -10.0` (avoiding `-inf * 0 = NaN` at `x = -inf`, where `0.5 * x * erfc(|x|/sqrt(2))`
/// has already vanished below `1e-22`).
pub fn gelu_erf_f32(x: &Array) -> Result<Array> {
    if x.dtype() != Dtype::F32 {
        return Err(Error::InvalidArgument(format!("gelu_erf_f32 expects F32, got {:?}", x.dtype())));
    }
    let dev = x.device();
    let half_x = Array::scalar(0.5, dev)?.try_binary(x, BinaryOp::Mul)?;
    let z = x.try_binary(&Array::scalar(std::f32::consts::FRAC_1_SQRT_2, dev)?, BinaryOp::Mul)?;
    let one_plus = Array::scalar(1.0, dev)?.try_binary(&erf_f32(&z)?, BinaryOp::Add)?;
    let raw = half_x.try_binary(&one_plus, BinaryOp::Mul)?;
    let neg_ten = Array::scalar(-10.0, dev)?;
    let zero = Array::scalar(0.0, dev)?;
    Array::try_where(&x.try_compare(&neg_ten, CompareOp::Le)?, &zero, &raw)
}

/// The shared embedding L2 normalisation (`x / max(||x||_2, 1e-12)`), defined in [`crate::embed`].
pub use crate::embed::l2_normalize_f32;

/// Compute bidirectional ALiBi attention slopes for `num_heads` heads (Press et al. 2022 / Jina-v2).
pub(crate) fn alibi_slopes(num_heads: usize) -> Vec<f32> {
    let closest_pow2 = 1usize << (usize::BITS - 1 - num_heads.leading_zeros());
    let base = 2.0_f64.powf(-8.0 / (closest_pow2 as f64));
    let mut slopes = Vec::with_capacity(num_heads);
    for i in 1..=closest_pow2 {
        slopes.push(base.powi(i as i32) as f32);
    }
    if closest_pow2 < num_heads {
        let extra_base = 2.0_f64.powf(-4.0 / (closest_pow2 as f64));
        let rem = num_heads - closest_pow2;
        for i in 0..rem {
            slopes.push(extra_base.powi((2 * i + 1) as i32) as f32);
        }
    }
    slopes
}

/// Symmetric bidirectional ALiBi bias `[1, H, T, T]` in `F32`:
/// `bias[0, h, i, j] = (-slope[h]) * |i - j|`, built on `device` from a `[T, T]` host distance
/// table and the `H` slopes (the host never holds the `H * T * T` tensor).
pub(crate) fn alibi_bias_f32(num_heads: usize, seq_len: usize, device: Device) -> Result<Array> {
    let neg: Vec<f32> = alibi_slopes(num_heads).iter().map(|m| -m).collect();
    let mut dist = Vec::with_capacity(seq_len * seq_len);
    for i in 0..seq_len {
        dist.extend((0..seq_len).map(|j| i.abs_diff(j) as f32));
    }
    let slopes = Array::from_slice(&neg, &[1, num_heads, 1, 1], device)?;
    let dist = Array::from_slice(&dist, &[1, 1, seq_len, seq_len], device)?;
    slopes.try_binary(&dist, BinaryOp::Mul)
}

pub(crate) fn apply_gelu(x: &Array, kind: GeluKind) -> Result<Array> {
    let h32 = x.try_astype(Dtype::F32)?;
    let act32 = match kind {
        GeluKind::Erf => gelu_erf_f32(&h32)?,
        GeluKind::Tanh => crate::gemma4::gelu_tanh_f32(&h32)?,
    };
    if x.dtype() == Dtype::F32 { Ok(act32) } else { act32.try_astype(x.dtype()) }
}

pub(crate) fn slice_matryoshka(x: &Array, dim: Option<usize>, full_dim: usize) -> Result<Array> {
    let Some(d) = dim else { return Ok(x.clone()) };
    if d == 0 || d > full_dim {
        return Err(Error::InvalidArgument(format!(
            "Matryoshka truncation dim {d} must be in 1..={full_dim}"
        )));
    }
    if d == full_dim { Ok(x.clone()) } else { x.try_slice(-1, 0, d) }
}

/// Shared single-sequence pooling, optional SentenceTransformers Dense projection chain,
/// Matryoshka truncation, and optional `F32` L2 normalisation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pool_and_project(
    h: &Array,
    t: usize,
    hidden_size: usize,
    mode: Pooling,
    dense_head: &[Linear],
    mm: MatmulImpl,
    dim: Option<usize>,
    normalize: bool,
) -> Result<Array> {
    let mut out = match mode {
        Pooling::None => h.clone(),
        Pooling::Cls => h.try_slice(0, 0, 1)?.try_reshape(&[hidden_size])?,
        Pooling::Last => h.try_slice(0, t - 1, t)?.try_reshape(&[hidden_size])?,
        Pooling::Mean => h.try_mean_axes(&[0], false)?,
    };
    for proj in dense_head {
        let target_dt = match proj {
            Linear::Dense { w, .. } => Some(w.dtype()),
            _ => None,
        };
        if let Some(dt) = target_dt
            && out.dtype() != dt
        {
            out = out.try_astype(dt)?;
        }
        if out.ndim() == 1 {
            let in_d = out.shape()[0];
            let y = proj.forward_with(&out.try_reshape(&[1, in_d])?, mm)?;
            out = y.try_reshape(&[proj.out_features()])?;
        } else {
            out = proj.forward_with(&out, mm)?;
        }
    }
    let full_dim = dense_head.last().map_or(hidden_size, Linear::out_features);
    out = slice_matryoshka(&out, dim, full_dim)?;
    if normalize { l2_normalize_f32(&out) } else { out.try_astype(Dtype::F32) }
}

/// Shared ragged-batch pooling, optional SentenceTransformers Dense projection chain,
/// Matryoshka truncation, and optional `F32` L2 normalisation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pool_and_project_batch(
    h: &Array,
    lengths: &[usize],
    hidden_size: usize,
    mode: Pooling,
    dense_head: &[Linear],
    mm: MatmulImpl,
    dim: Option<usize>,
    normalize: bool,
) -> Result<Array> {
    let b = lengths.len();
    let t_max = h.shape()[1];
    let dev = h.device();
    let mut out = match mode {
        Pooling::Cls => h.try_slice(1, 0, 1)?.try_reshape(&[b, hidden_size])?,
        Pooling::Last => {
            let mut rows = Vec::with_capacity(b);
            for (bi, &len) in lengths.iter().enumerate() {
                rows.push(
                    h.try_slice(0, bi, bi + 1)?
                        .try_slice(1, len - 1, len)?
                        .try_reshape(&[1, hidden_size])?,
                );
            }
            let refs: Vec<&Array> = rows.iter().collect();
            Array::try_concatenate(&refs, 0)?
        }
        Pooling::Mean => {
            let h32 = h.try_astype(Dtype::F32)?;
            let mut valid = Vec::with_capacity(b * t_max);
            let mut inv_lens = Vec::with_capacity(b);
            for &len in lengths {
                valid.extend(std::iter::repeat_n(1.0_f32, len));
                valid.extend(std::iter::repeat_n(0.0_f32, t_max - len));
                inv_lens.push(1.0 / (len as f32));
            }
            let m = Array::from_slice(&valid, &[b, t_max, 1], dev)?;
            let sum = h32.try_binary(&m, BinaryOp::Mul)?.try_sum_axes(&[1], false)?;
            let inv = Array::from_slice(&inv_lens, &[b, 1], dev)?;
            sum.try_binary(&inv, BinaryOp::Mul)?.try_astype(h.dtype())?
        }
        Pooling::None => {
            return Err(Error::InvalidArgument("batched pooling requires Cls, Mean, or Last".into()));
        }
    };
    for proj in dense_head {
        let target_dt = match proj {
            Linear::Dense { w, .. } => Some(w.dtype()),
            _ => None,
        };
        if let Some(dt) = target_dt
            && out.dtype() != dt
        {
            out = out.try_astype(dt)?;
        }
        out = proj.forward_with(&out, mm)?;
    }
    let full_dim = dense_head.last().map_or(hidden_size, Linear::out_features);
    out = slice_matryoshka(&out, dim, full_dim)?;
    if normalize { l2_normalize_f32(&out) } else { out.try_astype(Dtype::F32) }
}

/// Shared bidirectional attention defaulting to Tier-2 exact (`ExecMode::Exact`).
pub(crate) fn bidirectional_attention(
    q: &Array,
    k: &Array,
    v: &Array,
    scale: f32,
    mask: AttnMask,
    bias_f32: Option<&Array>,
    key_mask_f32: Option<&Array>,
) -> Result<Array> {
    bidirectional_attention_with(q, k, v, scale, mask, bias_f32, key_mask_f32, ExecMode::Exact)
}

/// Shared bidirectional attention supporting:
/// - Tier-1 `Array::try_fast_flash_attention` (`AttnMask::None` or `AttnMask::BidirectionalWindow`)
///   when `exec_mode == ExecMode::Fast` and no additive bias or ragged key-padding mask is present.
/// - Tier-2 (`0-ULP GPU == CPU`) fused `Array::try_attention` under `ExecMode::Exact` when no
///   additive bias or ragged key-padding mask is present.
/// - Exact `F32`-accumulated biased attention when `bias` (ALiBi / T5 relative position bias)
///   and/or `key_mask_f32` (`[B, 1, 1, T]` with `0.0` / `-inf`) is provided.
#[allow(clippy::too_many_arguments)]
pub(crate) fn bidirectional_attention_with(
    q: &Array,
    k: &Array,
    v: &Array,
    scale: f32,
    mask: AttnMask,
    bias_f32: Option<&Array>,
    key_mask_f32: Option<&Array>,
    exec_mode: ExecMode,
) -> Result<Array> {
    if bias_f32.is_none() && key_mask_f32.is_none() {
        if exec_mode == ExecMode::Fast {
            return Array::try_fast_flash_attention(q, k, v, scale, mask);
        }
        return Array::try_attention(q, k, v, scale, mask);
    }
    let dt = q.dtype();
    let dev = q.device();
    let (b, h, tq, hd) = (q.shape()[0], q.shape()[1], q.shape()[2], q.shape()[3]);
    let (hkv, tk) = (k.shape()[1], k.shape()[2]);
    let expand_kv = |x: &Array| -> Result<Array> {
        if hkv == h {
            return Ok(x.clone());
        }
        let rep = h / hkv;
        x.try_reshape(&[b, hkv, 1, tk, hd])?
            .try_broadcast_to(&[b, hkv, rep, tk, hd])?
            .try_reshape(&[b, h, tk, hd])
    };
    let q32 = q.try_astype(Dtype::F32)?;
    let k32 = expand_kv(k)?.try_astype(Dtype::F32)?;
    let v32 = expand_kv(v)?.try_astype(Dtype::F32)?;
    let mut scores = q32.try_matmul(&k32.try_transpose(&[0, 1, 3, 2])?)?;
    if scale != 1.0 {
        scores = scores.try_binary(&Array::scalar(scale, dev)?, BinaryOp::Mul)?;
    }
    if let AttnMask::BidirectionalWindow { half_window } = mask {
        let hw = half_window as usize;
        let mut wmask = Vec::with_capacity(tq * tk);
        for i in 0..tq {
            for j in 0..tk {
                wmask.push(if i.abs_diff(j) <= hw { 0.0_f32 } else { f32::NEG_INFINITY });
            }
        }
        let wm = Array::from_slice(&wmask, &[1, 1, tq, tk], dev)?;
        scores = scores.try_binary(&wm, BinaryOp::Add)?;
    }
    if let Some(bias) = bias_f32 {
        scores = scores.try_binary(bias, BinaryOp::Add)?;
    }
    if let Some(km) = key_mask_f32 {
        scores = scores.try_binary(km, BinaryOp::Add)?;
    }
    let probs = scores.try_softmax(-1)?;
    let out32 = probs.try_matmul(&v32)?;
    if dt == Dtype::F32 { Ok(out32) } else { out32.try_astype(dt) }
}
