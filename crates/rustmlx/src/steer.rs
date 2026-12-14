//! Frozen orthogonal Procrustes maps and residual-stream steering.
//!
//! Runtime specification: `docs/FP_CONTRACT_STEER.md`. Uses only existing contracted
//! `Array` ops (`astype`, `sub`, `add`, `mul`, `matmul`, `try_slice`, `try_write_slice`),
//! so T2 (GPU == CPU bit-exact), fusion invariance, and reverse-mode autodiff hold by
//! construction with zero new Metal kernels or `Prim` variants.

mod procrustes;
mod tap;

pub use procrustes::{FitAudit, ProcrustesMap};
pub use reference::procrustes::{
    ProcrustesConfig, ProcrustesFit, ProcrustesRepr, ScaleMode, ortho_tol_f32, random_orthogonal, use_factored_path,
};

use crate::{Array, BinaryOp, Device, Dtype, Error, Result};

/// Safetensors schema version written by [`ProcrustesMap::save`].
pub const FORMAT_VERSION: &str = "1";

fn inv(msg: impl Into<String>) -> Error {
    Error::InvalidArgument(msg.into())
}

/// Which sequence positions a [`ResidualSteer`] modifies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PositionTarget {
    /// Every token position in the forward call.
    All,
    /// One absolute sequence position (0-indexed from the start of the conversation).
    Absolute(usize),
    /// Half-open absolute sequence range `[start, end)`.
    Range(usize, usize),
    /// The last token position of the current forward call (`T - 1`).
    LastInCall,
}

/// Steering operation applied to matched residual-stream vectors.
#[derive(Clone)]
pub enum SteerOp {
    /// Mode A: replace matched residual `x` with `map.apply(x)`.
    Transform { map: ProcrustesMap },
    /// Mode B: blend matched residual toward `target`: `x + alpha * (target - x)`.
    BlendTarget { target: Array, alpha: f32 },
}

/// Residual-stream steering hook attached to [`crate::nn::LlamaModel::steer`].
#[derive(Clone)]
pub struct ResidualSteer {
    pub layer: usize,
    pub position: PositionTarget,
    pub op: SteerOp,
}

impl ResidualSteer {
    /// Construct and eagerly validate a [`ResidualSteer`] hook.
    pub fn new(layer: usize, position: PositionTarget, op: SteerOp) -> Result<Self> {
        let s = Self { layer, position, op };
        s.validate()?;
        Ok(s)
    }

    /// Validate position bounds, finiteness, and basic target metadata.
    pub fn validate(&self) -> Result<()> {
        if let PositionTarget::Range(a, b) = self.position && a >= b {
            return Err(inv(format!("PositionTarget::Range requires start < end, got {a}..{b}")));
        }
        if let SteerOp::BlendTarget { target, alpha } = &self.op {
            if !alpha.is_finite() { return Err(inv(format!("ResidualSteer alpha must be finite, got {alpha}"))); }
            if !target.dtype().is_float() { return Err(inv(format!("BlendTarget target must be float, got {:?}", target.dtype()))); }
            if !(1..=3).contains(&target.ndim()) || target.shape().contains(&0) || (target.ndim() == 3 && target.shape()[0] != 1) {
                return Err(inv(format!("BlendTarget target shape {:?} invalid", target.shape())));
            }
        }
        Ok(())
    }

    /// Apply this steering hook to post-block residual `x [1, T, D]` at `layer` and `offset`.
    pub fn apply_to_block(&self, layer: usize, x: &Array, offset: usize) -> Result<Array> {
        let t = if x.ndim() == 3 { x.shape()[1] } else { 0 };
        self.apply_to_block_in_call(layer, x, offset, offset.saturating_add(t))
    }

    /// Apply this steering hook to `x [1, T, D]` at `layer`, `offset`, and full-call `abs_end`.
    /// Returns `x.clone()` with zero new graph nodes when inactive (`layer != self.layer`,
    /// `alpha == 0.0`, or no position matches `self.position`).
    pub fn apply_to_block_in_call(&self, layer: usize, x: &Array, offset: usize, abs_end: usize) -> Result<Array> {
        self.validate()?;
        if x.ndim() != 3 { return Err(inv(format!("ResidualSteer expects [B, T, D], got {:?}", x.shape()))); }
        let (b, t, d) = (x.shape()[0], x.shape()[1], x.shape()[2]);
        if b != 1 { return Err(Error::Unsupported("residual steering requires batch size 1".into())); }
        if !x.dtype().is_float() { return Err(inv(format!("ResidualSteer expects float x, got {:?}", x.dtype()))); }
        if layer != self.layer { return Ok(x.clone()); }
        let span = match matched_local_range(self.position, offset, t, abs_end) {
            Some((lo, hi)) => Some((lo, hi, offset.checked_add(lo).ok_or_else(|| inv("offset overflow"))?, hi - lo)),
            None => None,
        };
        match &self.op {
            SteerOp::Transform { map } => {
                if map.d_in() != d || map.d_out() != d || map.device() != x.device() {
                    return Err(inv(format!("Transform {}->{} on {:?} != {d} on {:?}", map.d_in(), map.d_out(), map.device(), x.device())));
                }
                let Some((lo, hi, _, _)) = span else { return Ok(x.clone()); };
                if lo == 0 && hi == t { return map.apply(x); }
                Array::try_write_slice(x, &map.apply(&x.try_slice(1, lo, hi)?)?, 1, lo)
            }
            SteerOp::BlendTarget { target, alpha } => {
                check_target(target, d, x.device(), span.map(|(_, _, a, l)| (a, l)))?;
                if *alpha == 0.0 { return Ok(x.clone()); }
                let Some((lo, hi, abs_lo, len)) = span else { return Ok(x.clone()); };
                let tgt = align_target(target, len, d, abs_lo)?;
                if lo == 0 && hi == t { return inject(x, &tgt, *alpha); }
                Array::try_write_slice(x, &inject(&x.try_slice(1, lo, hi)?, &tgt, *alpha)?, 1, lo)
            }
        }
    }
}

/// Contract blend `R_dt(add(f32(x), mul(sub(f32(target), f32(x)), alpha)))` (no-op when `alpha == 0.0`).
pub fn inject(x: &Array, target: &Array, alpha: f32) -> Result<Array> {
    if !alpha.is_finite() { return Err(inv(format!("inject alpha must be finite, got {alpha}"))); }
    if !x.dtype().is_float() || !target.dtype().is_float() || x.device() != target.device() {
        return Err(inv(format!("inject needs float arrays on one device, got {:?}/{:?}", x.dtype(), target.dtype())));
    }
    let (xs, ts) = (x.shape(), target.shape());
    if ts.len() > xs.len() || !ts.iter().rev().zip(xs.iter().rev()).all(|(&td, &xd)| td == 1 || td == xd) {
        return Err(inv(format!("inject target {ts:?} cannot broadcast into {xs:?}")));
    }
    if alpha == 0.0 { return Ok(x.clone()); }
    let dt = x.dtype();
    let x32 = if dt == Dtype::F32 { x.clone() } else { x.try_astype(Dtype::F32)? };
    let t32 = if target.dtype() == Dtype::F32 { target.clone() } else { target.try_astype(Dtype::F32)? };
    let delta = t32.try_binary(&x32, BinaryOp::Sub)?.try_binary(&Array::scalar(alpha, x.device())?, BinaryOp::Mul)?;
    let out32 = x32.try_binary(&delta, BinaryOp::Add)?;
    if dt == Dtype::F32 { Ok(out32) } else { out32.try_astype(dt) }
}

/// Upfront steering check run before block 0 in [`crate::nn::LlamaModel::hidden`] and `hidden_tapped`.
#[inline]
pub(crate) fn check(steer: &Option<ResidualSteer>, num_layers: usize, batch: usize) -> Result<()> {
    if let Some(st) = steer {
        st.validate()?;
        if batch != 1 { return Err(Error::Unsupported("residual steering requires batch size 1".into())); }
        if st.layer >= num_layers {
            return Err(inv(format!("steer layer {} out of range for model with {num_layers} layers", st.layer)));
        }
    }
    Ok(())
}

/// One-line hook called from [`crate::nn::LlamaModel::hidden`] in `nn.rs`.
#[inline]
pub(crate) fn hook(steer: &Option<ResidualSteer>, layer: usize, x: Array, offset: usize, abs_end: usize) -> Result<Array> {
    match steer { Some(s) => s.apply_to_block_in_call(layer, &x, offset, abs_end), None => Ok(x) }
}

fn matched_local_range(pos: PositionTarget, offset: usize, t: usize, abs_end: usize) -> Option<(usize, usize)> {
    if t == 0 { return None; }
    let end = offset.saturating_add(t);
    match pos {
        PositionTarget::All => Some((0, t)),
        PositionTarget::Absolute(p) => (p >= offset && p < end).then(|| (p - offset, p - offset + 1)),
        PositionTarget::Range(a, b) => { let (lo, hi) = (a.max(offset), b.min(end)); (lo < hi).then(|| (lo - offset, hi - offset)) }
        PositionTarget::LastInCall => { let p = abs_end.checked_sub(1)?; (p >= offset && p < end).then(|| (p - offset, p - offset + 1)) }
    }
}

fn check_target(target: &Array, d: usize, device: Device, span: Option<(usize, usize)>) -> Result<()> {
    if !target.dtype().is_float() || target.device() != device {
        return Err(inv(format!("BlendTarget target must be float on {device:?}, got {:?} on {:?}", target.dtype(), target.device())));
    }
    match target.shape() {
        [d2] | [1, d2] | [1, 1, d2] if *d2 == d => Ok(()),
        [t_tot, d2] | [1, t_tot, d2] if *d2 == d && *t_tot > 0 => match span {
            Some((a, l)) if !a.checked_add(l).is_some_and(|e| e <= *t_tot) => Err(inv(format!("BlendTarget len {t_tot} < {a}+{l}"))),
            _ => Ok(()),
        },
        s => Err(inv(format!("BlendTarget target shape {s:?} incompatible with hidden_size {d}"))),
    }
}

fn align_target(target: &Array, len: usize, d: usize, abs_lo: usize) -> Result<Array> {
    match target.shape() {
        [d2] | [1, 1, d2] if *d2 == d => Ok(target.clone()),
        [1, d2] if *d2 == d => target.try_reshape(&[1, 1, d]),
        [t_tot, d2] if *d2 == d && abs_lo.checked_add(len).is_some_and(|e| e <= *t_tot) => {
            target.try_slice(0, abs_lo, abs_lo + len)?.try_reshape(&[1, len, d])
        }
        [1, t_tot, d2] if *d2 == d && abs_lo.checked_add(len).is_some_and(|e| e <= *t_tot) => {
            if abs_lo == 0 && len == *t_tot { Ok(target.clone()) } else { target.try_slice(1, abs_lo, abs_lo + len) }
        }
        s => Err(inv(format!("BlendTarget target shape {s:?} incompatible with [1, {len}, {d}] at {abs_lo}"))),
    }
}
