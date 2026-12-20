//! Frozen orthogonal Procrustes maps and residual-stream steering.
//!
//! Runtime specification: `docs/FP_CONTRACT_STEER.md`. Uses only existing contracted
//! `Array` ops (`astype`, `sub`, `add`, `mul`, `matmul`, `try_slice`, `try_write_slice`),
//! so T2 (GPU == CPU bit-exact), fusion invariance, and reverse-mode autodiff hold by
//! construction with zero new Metal kernels or `Prim` variants.

mod cvec;
mod procrustes;
mod tap;

pub use cvec::load_control_vectors;

pub use procrustes::{FitAudit, ProcrustesMap};
pub use reference::procrustes::{
    ProcrustesConfig, ProcrustesFit, ProcrustesRepr, ScaleMode, ortho_tol_f32, random_orthogonal, use_factored_path,
};

use crate::{Array, BinaryOp, Device, Dtype, Error, Result};

/// Safetensors schema version written by [`ProcrustesMap::save`].
pub const FORMAT_VERSION: &str = "1";

/// FNV-1a over little-endian bytes (stable across builds, unlike `DefaultHasher`).
struct Fnv(u64);

impl Fnv {
    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.0 ^= u64::from(x);
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }

    fn u64(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }

    fn array(&mut self, a: &Array) -> Result<()> {
        self.u64(a.ndim() as u64);
        for &d in a.shape() {
            self.u64(d as u64);
        }
        for v in a.to_vec()? {
            self.bytes(&v.to_bits().to_le_bytes());
        }
        Ok(())
    }

    fn opt_array(&mut self, a: Option<&Array>) -> Result<()> {
        self.u64(u64::from(a.is_some()));
        a.map_or(Ok(()), |a| self.array(a))
    }

    fn op(&mut self, tag: u64, alpha: f32, a: &Array) -> Result<()> {
        self.u64(tag);
        self.u64(u64::from(alpha.to_bits()));
        self.array(a)
    }
}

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
    /// Directional ablation: `x - alpha * <x, dir> * dir` (`dir` is `F32` `[D]`, unit-normalized).
    ProjectOut { dir: Array, alpha: f32 },
    /// Rank-`k` subspace ablation: `x - alpha * (x @ basis) @ basis^T` (`basis` is `F32` `[D, k]`, orthonormal).
    ProjectOutSubspace { basis: Array, alpha: f32 },
    /// Activation addition: `x + alpha * dir` (`dir` is `F32` `[D]`).
    AddDirection { dir: Array, alpha: f32 },
    /// Multi-layer composition of flat (non-nested) [`ResidualSteer`] hooks applied in slice order.
    Multi(Vec<ResidualSteer>),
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

    /// Construct a [`SteerOp::ProjectOut`] hook and verify on host that `dir` is finite and
    /// unit-normalized within [`reference::abliterate::unit_tol_f32`].
    pub fn project_out(layer: usize, position: PositionTarget, dir: Array, alpha: f32) -> Result<Self> {
        validate_dir_host(&dir, true)?;
        Self::new(layer, position, SteerOp::ProjectOut { dir, alpha })
    }

    /// Construct a [`SteerOp::ProjectOutSubspace`] hook and verify on host that `basis [D, k]` is
    /// finite and orthonormal within `ortho_tol_f32(k)`.
    pub fn project_out_subspace(layer: usize, position: PositionTarget, basis: Array, alpha: f32) -> Result<Self> {
        validate_basis_host(&basis)?;
        Self::new(layer, position, SteerOp::ProjectOutSubspace { basis, alpha })
    }

    /// Construct a [`SteerOp::AddDirection`] hook and verify on host that `dir` is finite.
    pub fn add_direction(layer: usize, position: PositionTarget, dir: Array, alpha: f32) -> Result<Self> {
        validate_dir_host(&dir, false)?;
        Self::new(layer, position, SteerOp::AddDirection { dir, alpha })
    }

    /// Compose multiple per-layer [`ResidualSteer`] hooks into one [`LlamaModel::steer`] attachment.
    pub fn multi(hooks: Vec<ResidualSteer>) -> Result<Self> {
        Self::new(0, PositionTarget::All, SteerOp::Multi(hooks))
    }

    /// A stable 64-bit FNV-1a digest of this hook: layers, positions, ops, scalars and every
    /// array's shape and values. Steering changes every hidden state after its layer, so this is
    /// part of the identity of persisted KV (slot files, the disk prompt cache).
    pub fn content_digest(&self) -> Result<u64> {
        let mut h = Fnv(0xcbf2_9ce4_8422_2325);
        self.digest_into(&mut h)?;
        Ok(h.0)
    }

    fn digest_into(&self, h: &mut Fnv) -> Result<()> {
        h.u64(self.layer as u64);
        h.bytes(format!("{:?}", self.position).as_bytes());
        match &self.op {
            SteerOp::Transform { map } => {
                h.u64(0);
                for d in [map.d_in(), map.d_out(), map.rank()] {
                    h.u64(d as u64);
                }
                h.u64(u64::from(map.scale().to_bits()));
                for a in [map.r(), map.u(), map.v(), map.mu_x(), map.mu_y()] {
                    h.opt_array(a)?;
                }
            }
            SteerOp::BlendTarget { target, alpha } => h.op(1, *alpha, target)?,
            SteerOp::ProjectOut { dir, alpha } => h.op(2, *alpha, dir)?,
            SteerOp::ProjectOutSubspace { basis, alpha } => h.op(3, *alpha, basis)?,
            SteerOp::AddDirection { dir, alpha } => h.op(4, *alpha, dir)?,
            SteerOp::Multi(hooks) => {
                h.u64(5);
                h.u64(hooks.len() as u64);
                for k in hooks {
                    k.digest_into(h)?;
                }
            }
        }
        Ok(())
    }

    /// Validate position bounds, finiteness, and basic target metadata (no GPU sync).
    pub fn validate(&self) -> Result<()> {
        if let PositionTarget::Range(a, b) = self.position && a >= b {
            return Err(inv(format!("PositionTarget::Range requires start < end, got {a}..{b}")));
        }
        match &self.op {
            SteerOp::Transform { .. } => {}
            SteerOp::BlendTarget { target, alpha } => {
                if !alpha.is_finite() { return Err(inv(format!("ResidualSteer alpha must be finite, got {alpha}"))); }
                if !target.dtype().is_float() { return Err(inv(format!("BlendTarget target must be float, got {:?}", target.dtype()))); }
                if !(1..=3).contains(&target.ndim()) || target.shape().contains(&0) || (target.ndim() == 3 && target.shape()[0] != 1) {
                    return Err(inv(format!("BlendTarget target shape {:?} invalid", target.shape())));
                }
            }
            SteerOp::ProjectOut { dir, alpha } | SteerOp::AddDirection { dir, alpha } => {
                if !alpha.is_finite() { return Err(inv(format!("ResidualSteer alpha must be finite, got {alpha}"))); }
                if dir.dtype() != Dtype::F32 || dir.ndim() != 1 || dir.shape()[0] == 0 {
                    return Err(inv(format!("direction must be 1-D non-empty F32, got {:?} {:?}", dir.dtype(), dir.shape())));
                }
            }
            SteerOp::ProjectOutSubspace { basis, alpha } => {
                if !alpha.is_finite() { return Err(inv(format!("ResidualSteer alpha must be finite, got {alpha}"))); }
                if basis.dtype() != Dtype::F32 || basis.ndim() != 2 || basis.shape()[0] == 0 || basis.shape()[1] == 0 {
                    return Err(inv(format!("subspace basis must be 2-D non-empty F32, got {:?} {:?}", basis.dtype(), basis.shape())));
                }
            }
            SteerOp::Multi(hooks) => {
                for h in hooks {
                    if matches!(h.op, SteerOp::Multi(_)) {
                        return Err(inv("nested SteerOp::Multi is not supported"));
                    }
                    h.validate()?;
                }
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
        if let SteerOp::Multi(hooks) = &self.op {
            let mut cur = x.clone();
            for h in hooks {
                if h.layer == layer {
                    cur = h.apply_to_block_in_call(layer, &cur, offset, abs_end)?;
                }
            }
            return Ok(cur);
        }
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
            SteerOp::ProjectOut { dir, alpha } => {
                check_dir(dir, d, x.device())?;
                if *alpha == 0.0 { return Ok(x.clone()); }
                let Some((lo, hi, _, _)) = span else { return Ok(x.clone()); };
                if lo == 0 && hi == t { return project_out(x, dir, *alpha); }
                Array::try_write_slice(x, &project_out(&x.try_slice(1, lo, hi)?, dir, *alpha)?, 1, lo)
            }
            SteerOp::ProjectOutSubspace { basis, alpha } => {
                check_basis(basis, d, x.device())?;
                if *alpha == 0.0 { return Ok(x.clone()); }
                let Some((lo, hi, _, _)) = span else { return Ok(x.clone()); };
                if lo == 0 && hi == t { return project_out_subspace(x, basis, *alpha); }
                Array::try_write_slice(x, &project_out_subspace(&x.try_slice(1, lo, hi)?, basis, *alpha)?, 1, lo)
            }
            SteerOp::AddDirection { dir, alpha } => {
                check_dir(dir, d, x.device())?;
                if *alpha == 0.0 { return Ok(x.clone()); }
                let Some((lo, hi, _, _)) = span else { return Ok(x.clone()); };
                if lo == 0 && hi == t { return add_direction(x, dir, *alpha); }
                Array::try_write_slice(x, &add_direction(&x.try_slice(1, lo, hi)?, dir, *alpha)?, 1, lo)
            }
            SteerOp::Multi(_) => unreachable!("handled above"),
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

/// Contract directional ablation `R_dt(sub(f32(x), mul(mul(matmul(f32(x), dir^T), alpha), dir)))`
/// (pure no-op when `alpha == 0.0`).
pub fn project_out(x: &Array, dir: &Array, alpha: f32) -> Result<Array> {
    if !alpha.is_finite() { return Err(inv(format!("project_out alpha must be finite, got {alpha}"))); }
    let Some(&d) = x.shape().last() else {
        return Err(inv(format!("project_out expects non-scalar float x, got {:?} {:?}", x.dtype(), x.shape())));
    };
    if !x.dtype().is_float() {
        return Err(inv(format!("project_out expects non-scalar float x, got {:?} {:?}", x.dtype(), x.shape())));
    }
    check_dir(dir, d, x.device())?;
    if alpha == 0.0 { return Ok(x.clone()); }
    let dt = x.dtype();
    let x32 = if dt == Dtype::F32 { x.clone() } else { x.try_astype(Dtype::F32)? };
    let dot = x32.try_matmul(&dir.try_reshape(&[d, 1])?)?;
    let coeff = if alpha == 1.0 { dot } else { dot.try_binary(&Array::scalar(alpha, x.device())?, BinaryOp::Mul)? };
    let proj = coeff.try_binary(dir, BinaryOp::Mul)?;
    let out32 = x32.try_binary(&proj, BinaryOp::Sub)?;
    if dt == Dtype::F32 { Ok(out32) } else { out32.try_astype(dt) }
}

/// Contract rank-`k` subspace ablation `R_dt(sub(f32(x), matmul(mul(matmul(f32(x), basis), alpha), basis^T)))`
/// (pure no-op when `alpha == 0.0`).
pub fn project_out_subspace(x: &Array, basis: &Array, alpha: f32) -> Result<Array> {
    if !alpha.is_finite() { return Err(inv(format!("project_out_subspace alpha must be finite, got {alpha}"))); }
    let Some(&d) = x.shape().last() else {
        return Err(inv(format!("project_out_subspace expects non-scalar float x, got {:?} {:?}", x.dtype(), x.shape())));
    };
    if !x.dtype().is_float() {
        return Err(inv(format!("project_out_subspace expects non-scalar float x, got {:?} {:?}", x.dtype(), x.shape())));
    }
    check_basis(basis, d, x.device())?;
    if alpha == 0.0 { return Ok(x.clone()); }
    let dt = x.dtype();
    let x32 = if dt == Dtype::F32 { x.clone() } else { x.try_astype(Dtype::F32)? };
    let coeff = x32.try_matmul(basis)?;
    let scaled = if alpha == 1.0 { coeff } else { coeff.try_binary(&Array::scalar(alpha, x.device())?, BinaryOp::Mul)? };
    let proj = scaled.try_matmul(&basis.try_t()?)?;
    let out32 = x32.try_binary(&proj, BinaryOp::Sub)?;
    if dt == Dtype::F32 { Ok(out32) } else { out32.try_astype(dt) }
}

/// Contract activation addition `R_dt(add(f32(x), mul(dir, alpha)))` (pure no-op when `alpha == 0.0`).
pub fn add_direction(x: &Array, dir: &Array, alpha: f32) -> Result<Array> {
    if !alpha.is_finite() { return Err(inv(format!("add_direction alpha must be finite, got {alpha}"))); }
    let Some(&d) = x.shape().last() else {
        return Err(inv(format!("add_direction expects non-scalar float x, got {:?} {:?}", x.dtype(), x.shape())));
    };
    if !x.dtype().is_float() {
        return Err(inv(format!("add_direction expects non-scalar float x, got {:?} {:?}", x.dtype(), x.shape())));
    }
    check_dir(dir, d, x.device())?;
    if alpha == 0.0 { return Ok(x.clone()); }
    let dt = x.dtype();
    let x32 = if dt == Dtype::F32 { x.clone() } else { x.try_astype(Dtype::F32)? };
    let delta = if alpha == 1.0 { dir.clone() } else { dir.try_binary(&Array::scalar(alpha, x.device())?, BinaryOp::Mul)? };
    let out32 = x32.try_binary(&delta, BinaryOp::Add)?;
    if dt == Dtype::F32 { Ok(out32) } else { out32.try_astype(dt) }
}

/// Upfront steering check run before block 0 in [`crate::nn::LlamaModel::hidden`] and `hidden_tapped`.
#[inline]
pub(crate) fn check(steer: &Option<ResidualSteer>, num_layers: usize, batch: usize) -> Result<()> {
    if let Some(st) = steer {
        st.validate()?;
        if batch != 1 { return Err(Error::Unsupported("residual steering requires batch size 1".into())); }
        match &st.op {
            SteerOp::Multi(hooks) => {
                for h in hooks {
                    if h.layer >= num_layers {
                        return Err(inv(format!("steer layer {} out of range for model with {num_layers} layers", h.layer)));
                    }
                }
            }
            _ => {
                if st.layer >= num_layers {
                    return Err(inv(format!("steer layer {} out of range for model with {num_layers} layers", st.layer)));
                }
            }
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

fn check_dir(dir: &Array, d: usize, device: Device) -> Result<()> {
    if dir.dtype() != Dtype::F32 || dir.device() != device || dir.shape() != [d] {
        return Err(inv(format!(
            "direction must be F32 [{d}] on {device:?}, got {:?} {:?} on {:?}",
            dir.dtype(), dir.shape(), dir.device()
        )));
    }
    Ok(())
}

/// Host-side finiteness (and optional unit-norm) validation for direction vectors.
pub fn validate_dir_host(dir: &Array, require_unit: bool) -> Result<()> {
    if dir.dtype() != Dtype::F32 || dir.ndim() != 1 || dir.shape()[0] == 0 {
        return Err(inv(format!("direction must be 1-D non-empty F32, got {:?} {:?}", dir.dtype(), dir.shape())));
    }
    let vals = dir.to_vec()?;
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(inv("direction contains non-finite values"));
    }
    if require_unit {
        let f64s: Vec<f64> = vals.iter().map(|&v| v as f64).collect();
        let norm = reference::abliterate::norm_f64(&f64s);
        let tol = reference::abliterate::unit_tol_f32(f64s.len());
        if (norm - 1.0).abs() > tol {
            return Err(inv(format!("ProjectOut direction must be unit-normalized (||d||_2 = {norm:.6}, tol = {tol:.2e})")));
        }
    }
    Ok(())
}

fn check_basis(basis: &Array, d: usize, device: Device) -> Result<()> {
    if basis.dtype() != Dtype::F32 || basis.device() != device || basis.ndim() != 2 || basis.shape()[0] != d || basis.shape()[1] == 0 {
        return Err(inv(format!(
            "subspace basis must be F32 [{d}, k>=1] on {device:?}, got {:?} {:?} on {:?}",
            basis.dtype(), basis.shape(), basis.device()
        )));
    }
    Ok(())
}

/// Host-side finiteness and orthonormality (`||U^T U - I_k||_F <= ortho_tol_f32(k)`) validation for `[D, k]` basis.
pub fn validate_basis_host(basis: &Array) -> Result<()> {
    if basis.dtype() != Dtype::F32 || basis.ndim() != 2 || basis.shape()[0] == 0 || basis.shape()[1] == 0 {
        return Err(inv(format!("subspace basis must be 2-D non-empty F32, got {:?} {:?}", basis.dtype(), basis.shape())));
    }
    let (d, k) = (basis.shape()[0], basis.shape()[1]);
    if k > d {
        return Err(inv(format!("subspace basis rank {k} > hidden_size {d}")));
    }
    let vals = basis.to_vec()?;
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(inv("subspace basis contains non-finite values"));
    }
    let f64s: Vec<f64> = vals.iter().map(|&v| f64::from(v)).collect();
    let err = reference::abliterate::basis_ortho_err_f64(&f64s, d, k);
    let tol = reference::procrustes::ortho_tol_f32(k);
    if err > tol {
        return Err(inv(format!("subspace basis not orthonormal (||U^T U - I||_F = {err:.3e} > tol {tol:.3e})")));
    }
    Ok(())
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
