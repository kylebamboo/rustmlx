//! Frozen orthogonal Procrustes maps and residual-stream steering.
//!
//! Runtime specification: `docs/FP_CONTRACT_STEER.md`. Uses only existing contracted
//! `Array` ops (`astype`, `sub`, `add`, `mul`, `matmul`, `try_slice`, `try_write_slice`),
//! so T2 (GPU == CPU bit-exact), fusion invariance, and reverse-mode autodiff hold by
//! construction with zero new Metal kernels or `Prim` variants.

use crate::kvcache::KvCache;
use crate::linear::Call;
use crate::nn::{LlamaModel, Mixer, RmsNorm};
use crate::safetensors::{self, SafeTensors};
use crate::{Array, AttnMask, BinaryOp, Device, Dtype, Error, Result};
use std::collections::HashMap;
use std::path::Path;

pub use reference::procrustes::{
    ProcrustesConfig, ProcrustesFit, ProcrustesRepr, ScaleMode, ortho_tol_f32, random_orthogonal, use_factored_path,
};

/// Safetensors schema version written by [`ProcrustesMap::save`].
pub const FORMAT_VERSION: &str = "1";

fn inv(msg: impl Into<String>) -> Error {
    Error::InvalidArgument(msg.into())
}

fn fmt_err(msg: impl Into<String>) -> Error {
    Error::Format(msg.into())
}

/// Audit metadata captured from a host `f64` [`ProcrustesFit`] and persisted in
/// safetensors `__metadata__` by [`ProcrustesMap::save`] / [`ProcrustesMap::load`].
#[derive(Clone, Debug, PartialEq)]
pub struct FitAudit {
    pub format_version: String,
    pub repr: String,
    pub d_in: usize,
    pub d_out: usize,
    pub rank: usize,
    pub rank_cap: Option<usize>,
    pub max_sweeps: Option<usize>,
    pub centered: bool,
    pub proper_rotation: bool,
    pub scale_mode: String,
    pub scale: f64,
    pub sweeps: usize,
    pub converged: bool,
    pub tol: f64,
    pub rank_tol: f64,
    pub fit_rel_err: f64,
    pub ortho_err_u: f64,
    pub ortho_err_v: f64,
}

impl FitAudit {
    /// Build audit metadata from a [`ProcrustesFit`] and its [`ProcrustesConfig`].
    pub fn from_fit(fit: &ProcrustesFit, cfg: &ProcrustesConfig) -> Self {
        let scale_mode = match cfg.scale {
            ScaleMode::None => "none",
            ScaleMode::NormRatio => "norm_ratio",
            ScaleMode::LeastSquares => "least_squares",
        };
        let repr = match fit.repr { ProcrustesRepr::Dense(_) => "dense", ProcrustesRepr::Factored { .. } => "factored" };
        Self {
            format_version: FORMAT_VERSION.into(), repr: repr.into(), d_in: fit.d_in, d_out: fit.d_out, rank: fit.rank,
            rank_cap: cfg.rank, max_sweeps: cfg.max_sweeps, centered: cfg.centered, proper_rotation: cfg.proper_rotation,
            scale_mode: scale_mode.into(), scale: fit.scale, sweeps: fit.sweeps, converged: fit.converged,
            tol: cfg.tol, rank_tol: cfg.rank_tol,
            fit_rel_err: fit.fit_rel_err, ortho_err_u: fit.ortho_err_u, ortho_err_v: fit.ortho_err_v,
        }
    }

    fn to_pairs(&self) -> Vec<(&'static str, String)> {
        let opt_u = |o: Option<usize>| o.map_or_else(|| "none".into(), |v| v.to_string());
        vec![
            ("format_version", self.format_version.clone()), ("repr", self.repr.clone()),
            ("d_in", self.d_in.to_string()), ("d_out", self.d_out.to_string()), ("rank", self.rank.to_string()),
            ("rank_cap", opt_u(self.rank_cap)), ("max_sweeps", opt_u(self.max_sweeps)),
            ("centered", self.centered.to_string()), ("proper_rotation", self.proper_rotation.to_string()),
            ("scale_mode", self.scale_mode.clone()), ("scale", self.scale.to_string()),
            ("sweeps", self.sweeps.to_string()), ("converged", self.converged.to_string()),
            ("tol", self.tol.to_string()), ("rank_tol", self.rank_tol.to_string()),
            ("fit_rel_err", self.fit_rel_err.to_string()),
            ("ortho_err_u", self.ortho_err_u.to_string()), ("ortho_err_v", self.ortho_err_v.to_string()),
        ]
    }

    fn from_meta(meta: &HashMap<&str, &str>) -> Result<Option<Self>> {
        const KEYS: [&str; 11] = [
            "rank_cap", "max_sweeps", "sweeps", "converged", "tol", "rank_tol",
            "fit_rel_err", "ortho_err_u", "ortho_err_v", "scale_mode", "proper_rotation",
        ];
        if !KEYS.iter().any(|k| meta.contains_key(k)) { return Ok(None); }
        let req = |k: &str| meta.get(k).copied().ok_or_else(|| fmt_err(format!("metadata missing {k:?}")));
        let pu = |k: &str| req(k)?.parse::<usize>().map_err(|_| fmt_err(format!("invalid usize {k:?}")));
        let po = |k: &str| match req(k)? {
            "none" => Ok(None),
            s => match s.parse::<usize>() {
                Ok(v) if v > 0 => Ok(Some(v)),
                _ => Err(fmt_err(format!("invalid positive usize {k:?}: {s:?}"))),
            },
        };
        let pb = |k: &str| req(k)?.parse::<bool>().map_err(|_| fmt_err(format!("invalid bool {k:?}")));
        let pf = |k: &str| req(k)?.parse::<f64>().map_err(|_| fmt_err(format!("invalid f64 {k:?}")));
        let (ver, repr, sm) = (req("format_version")?, req("repr")?, req("scale_mode")?);
        if ver != FORMAT_VERSION { return Err(fmt_err(format!("unsupported format_version {ver:?}"))); }
        if !matches!(repr, "dense" | "factored") { return Err(fmt_err(format!("invalid repr {repr:?}"))); }
        if !matches!(sm, "none" | "norm_ratio" | "least_squares") { return Err(fmt_err(format!("invalid scale_mode {sm:?}"))); }
        let (scale, tol, rank_tol) = (pf("scale")?, pf("tol")?, pf("rank_tol")?);
        if !scale.is_finite() || scale <= 0.0 || !tol.is_finite() || tol <= 0.0 || !rank_tol.is_finite() || rank_tol <= 0.0 || rank_tol >= 1.0 {
            return Err(fmt_err(format!("invalid audit params scale={scale} tol={tol} rank_tol={rank_tol}")));
        }
        let (fit_rel_err, ortho_err_u, ortho_err_v) = (pf("fit_rel_err")?, pf("ortho_err_u")?, pf("ortho_err_v")?);
        if fit_rel_err.is_nan() || fit_rel_err < 0.0 || !ortho_err_u.is_finite() || ortho_err_u < 0.0 || !ortho_err_v.is_finite() || ortho_err_v < 0.0 {
            return Err(fmt_err(format!("invalid audit errs rel={fit_rel_err} u={ortho_err_u} v={ortho_err_v}")));
        }
        Ok(Some(Self {
            format_version: ver.into(), repr: repr.into(), d_in: pu("d_in")?, d_out: pu("d_out")?, rank: pu("rank")?,
            rank_cap: po("rank_cap")?, max_sweeps: po("max_sweeps")?, centered: pb("centered")?,
            proper_rotation: pb("proper_rotation")?, scale_mode: sm.into(), scale,
            sweeps: pu("sweeps")?, converged: pb("converged")?, tol, rank_tol, fit_rel_err, ortho_err_u, ortho_err_v,
        }))
    }
}

#[derive(Clone)]
enum MapWeights { Dense { r: Array }, Factored { u: Array, v: Array } }

/// Validated, frozen `f32` orthogonal Procrustes map held as persistent device constants.
///
/// Row-vector convention: `y = mu_y + scale * (x - mu_x) @ R^T` (dense) or
/// `mu_y + scale * ((x - mu_x) @ V) @ U^T` (factored partial isometry `R = U V^T`).
#[derive(Clone)]
pub struct ProcrustesMap {
    d_in: usize,
    d_out: usize,
    rank: usize,
    weights: MapWeights,
    mu_x: Option<Array>,
    mu_y: Option<Array>,
    scale: f32,
    scale_arr: Option<Array>,
    device: Device,
    audit: Option<Box<FitAudit>>,
}

impl ProcrustesMap {
    /// Upload a host `f64` [`ProcrustesFit`] to `device` (single `f64 -> f32` rounding)
    /// and route through the centralized host validator.
    pub fn from_fit(fit: &ProcrustesFit, device: Device) -> Result<Self> {
        if fit.config.centered != fit.mu_x.is_some() { return Err(inv("ProcrustesFit centered disagrees with mu_x")); }
        let up = |xs: &[f64], shape: &[usize]| -> Result<Array> {
            Array::from_slice(&xs.iter().map(|&v| v as f32).collect::<Vec<_>>(), shape, device)
        };
        let weights = match &fit.repr {
            ProcrustesRepr::Dense(r) => {
                if fit.rank != fit.d_in.min(fit.d_out) || fit.d_out.checked_mul(fit.d_in) != Some(r.len()) {
                    return Err(inv(format!("ProcrustesFit dense mismatch rank={} len={} shape=[{},{}]", fit.rank, r.len(), fit.d_out, fit.d_in)));
                }
                MapWeights::Dense { r: up(r, &[fit.d_out, fit.d_in])? }
            }
            ProcrustesRepr::Factored { u, v } => {
                if fit.d_out.checked_mul(fit.rank) != Some(u.len()) || fit.d_in.checked_mul(fit.rank) != Some(v.len()) {
                    return Err(inv(format!("ProcrustesFit factored len mismatch u={} v={} rank={}", u.len(), v.len(), fit.rank)));
                }
                MapWeights::Factored { u: up(u, &[fit.d_out, fit.rank])?, v: up(v, &[fit.d_in, fit.rank])? }
            }
        };
        let mu_x = fit.mu_x.as_deref().map(|m| up(m, &[fit.d_in])).transpose()?;
        let mu_y = fit.mu_y.as_deref().map(|m| up(m, &[fit.d_out])).transpose()?;
        Self::validate_and_build(weights, mu_x, mu_y, fit.scale as f32, Some(Box::new(FitAudit::from_fit(fit, &fit.config))))
    }

    /// Fit an orthogonal Procrustes map in host `f64` from 2-D float arrays `x [N, d_in]` and
    /// `y [N, d_out]`, returning both the validated device map and full host [`ProcrustesFit`].
    pub fn fit_arrays(x: &Array, y: &Array, cfg: &ProcrustesConfig) -> Result<(Self, ProcrustesFit)> {
        if x.ndim() != 2 || y.ndim() != 2 || !x.dtype().is_float() || !y.dtype().is_float() || x.device() != y.device() {
            return Err(inv(format!("fit_arrays needs 2-D float arrays on one device, got {:?} {:?} and {:?} {:?}", x.shape(), x.dtype(), y.shape(), y.dtype())));
        }
        let ((n, d_in), (ny, d_out)) = ((x.shape()[0], x.shape()[1]), (y.shape()[0], y.shape()[1]));
        if n != ny { return Err(inv(format!("fit_arrays row mismatch: {n} vs {ny}"))); }
        let xf: Vec<f64> = x.to_vec()?.into_iter().map(f64::from).collect();
        let yf: Vec<f64> = y.to_vec()?.into_iter().map(f64::from).collect();
        let fit = reference::procrustes::fit(&xf, &yf, n, d_in, d_out, cfg).map_err(inv)?;
        let map = Self::from_fit(&fit, x.device())?;
        Ok((map, fit))
    }

    /// Construct a validated dense map from `r [d_out, d_in]` (`F32`), optional means, and `scale`.
    pub fn from_dense(r: Array, mu_x: Option<Array>, mu_y: Option<Array>, scale: f32) -> Result<Self> {
        Self::validate_and_build(MapWeights::Dense { r }, mu_x, mu_y, scale, None)
    }

    /// Construct a validated factored partial-isometry map from `u [d_out, r]`, `v [d_in, r]` (`F32`).
    pub fn from_factored(u: Array, v: Array, mu_x: Option<Array>, mu_y: Option<Array>, scale: f32) -> Result<Self> {
        Self::validate_and_build(MapWeights::Factored { u, v }, mu_x, mu_y, scale, None)
    }

    /// Construct an uncentered identity map (`R = I_dim`, `scale = 1.0`) on `device`.
    pub fn identity(dim: usize, device: Device) -> Result<Self> {
        if dim == 0 { return Err(inv("identity dimension must be > 0")); }
        let mut eye = vec![0.0f32; dim * dim];
        for i in 0..dim { eye[i * dim + i] = 1.0; }
        Self::from_dense(Array::from_slice(&eye, &[dim, dim], device)?, None, None, 1.0)
    }

    /// Deterministic matched random-orthogonal control with the same representation/rank,
    /// `mu_x`, `mu_y`, `scale`, and [`Device`] as `self`.
    pub fn random_matched(&self, seed: u64) -> Result<Self> {
        let up = |xs: Vec<f64>, shape: &[usize]| -> Result<Array> {
            Array::from_slice(&xs.into_iter().map(|v| v as f32).collect::<Vec<_>>(), shape, self.device)
        };
        match &self.weights {
            MapWeights::Dense { .. } => {
                let r = random_orthogonal(self.d_out, self.d_in, seed).map_err(inv)?;
                Self::from_dense(up(r, &[self.d_out, self.d_in])?, self.mu_x.clone(), self.mu_y.clone(), self.scale)
            }
            MapWeights::Factored { .. } => {
                let u = random_orthogonal(self.d_out, self.rank, seed).map_err(inv)?;
                let v = random_orthogonal(self.d_in, self.rank, seed ^ 0x9e37_79b9_7f4a_7c15).map_err(inv)?;
                Self::from_factored(up(u, &[self.d_out, self.rank])?, up(v, &[self.d_in, self.rank])?, self.mu_x.clone(), self.mu_y.clone(), self.scale)
            }
        }
    }

    /// Save weights and metadata (including [`FitAudit`] if present) to a safetensors file.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let mut tensors: Vec<(&str, &Array)> = match &self.weights {
            MapWeights::Dense { r } => vec![("r", r)],
            MapWeights::Factored { u, v } => vec![("u", u), ("v", v)],
        };
        if let Some(mx) = &self.mu_x { tensors.push(("mu_x", mx)); }
        if let Some(my) = &self.mu_y { tensors.push(("mu_y", my)); }
        let pairs: Vec<(&'static str, String)> = match &self.audit {
            Some(a) => a.to_pairs(),
            None => vec![
                ("format_version", FORMAT_VERSION.into()),
                ("repr", if self.is_factored() { "factored" } else { "dense" }.into()),
                ("d_in", self.d_in.to_string()), ("d_out", self.d_out.to_string()), ("rank", self.rank.to_string()),
                ("centered", self.centered().to_string()), ("scale", f64::from(self.scale).to_string()),
            ],
        };
        let meta: Vec<(&str, &str)> = pairs.iter().map(|(k, v)| (*k, v.as_str())).collect();
        safetensors::save(path, &tensors, &meta)
    }

    /// Load a map from safetensors onto `device`, re-running the centralized host validator.
    pub fn load(path: impl AsRef<Path>, device: Device) -> Result<Self> {
        let st = SafeTensors::open(path, device)?;
        let meta: HashMap<&str, &str> = st.metadata().iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        if let Some(&ver) = meta.get("format_version") && ver != FORMAT_VERSION {
            return Err(fmt_err(format!("unsupported ProcrustesMap format_version {ver:?}")));
        }
        let (has_r, has_u, has_v) = (st.info("r").is_some(), st.info("u").is_some(), st.info("v").is_some());
        let weights = match (meta.get("repr").copied(), has_r, has_u, has_v) {
            (Some("dense") | None, true, false, false) => MapWeights::Dense { r: st.get("r")? },
            (Some("factored") | None, false, true, true) => MapWeights::Factored { u: st.get("u")?, v: st.get("v")? },
            (repr, ..) => return Err(fmt_err(format!("inconsistent tensors (repr={repr:?}, r={has_r}, u={has_u}, v={has_v})"))),
        };
        let allowed: &[&str] = match &weights {
            MapWeights::Dense { .. } => &["r", "mu_x", "mu_y"],
            MapWeights::Factored { .. } => &["u", "v", "mu_x", "mu_y"],
        };
        if let Some(extra) = st.names().find(|n| !allowed.contains(n)) {
            return Err(fmt_err(format!("unexpected extra tensor {extra:?} in ProcrustesMap")));
        }
        let mu_x = if st.info("mu_x").is_some() { Some(st.get("mu_x")?) } else { None };
        let mu_y = if st.info("mu_y").is_some() { Some(st.get("mu_y")?) } else { None };
        if let Some(&cs) = meta.get("centered") {
            let want = cs.parse::<bool>().map_err(|_| fmt_err(format!("invalid centered {cs:?}")))?;
            if want != mu_x.is_some() { return Err(fmt_err(format!("centered={want} disagrees with mu_x"))); }
        }
        let scale_f64 = match meta.get("scale") {
            Some(&s) => s.parse::<f64>().map_err(|_| fmt_err(format!("invalid scale {s:?}")))?,
            None => 1.0,
        };
        if !scale_f64.is_finite() || scale_f64 <= 0.0 {
            return Err(fmt_err(format!("invalid scale {scale_f64}")));
        }
        let map = Self::validate_and_build(weights, mu_x, mu_y, scale_f64 as f32, FitAudit::from_meta(&meta)?.map(Box::new))?;
        for (k, actual) in [("d_in", map.d_in), ("d_out", map.d_out), ("rank", map.rank)] {
            if let Some(&s) = meta.get(k) {
                let want = s.parse::<usize>().map_err(|_| fmt_err(format!("invalid {k} {s:?}")))?;
                if want != actual { return Err(fmt_err(format!("metadata {k}={want} != tensor {actual}"))); }
            }
        }
        Ok(map)
    }

    /// Centralized host validator shared by every constructor and loader.
    fn validate_and_build(weights: MapWeights, mu_x: Option<Array>, mu_y: Option<Array>, scale: f32, audit: Option<Box<FitAudit>>) -> Result<Self> {
        if !scale.is_finite() || scale < f32::MIN_POSITIVE {
            return Err(inv(format!("ProcrustesMap scale must be finite and >= f32::MIN_POSITIVE, got {scale}")));
        }
        let check_ortho = |data: &[f32], rows: usize, cols: usize, by_rows: bool, tol: f64, label: &str| -> Result<()> {
            let err = ortho_err_f32(data, rows, cols, by_rows)?;
            if err > tol { Err(inv(format!("ProcrustesMap {label} orthogonality residual {err:.3e} > tol {tol:.3e}"))) } else { Ok(()) }
        };
        let (d_in, d_out, rank, device, weights) = match weights {
            MapWeights::Dense { r } => {
                if r.dtype() != Dtype::F32 || r.ndim() != 2 || r.shape()[0] == 0 || r.shape()[1] == 0 {
                    return Err(inv(format!("ProcrustesMap R must be non-empty 2-D F32, got {:?} {:?}", r.shape(), r.dtype())));
                }
                let r = r.try_contiguous()?;
                let (d_out, d_in) = (r.shape()[0], r.shape()[1]);
                let rank = d_in.min(d_out);
                let rv = r.to_vec()?;
                if rv.iter().any(|v| !v.is_finite()) { return Err(inv("ProcrustesMap R contains non-finite value")); }
                let tol = ortho_tol_f32(rank);
                if d_out >= d_in { check_ortho(&rv, d_out, d_in, false, tol, "R^T R")?; }
                else { check_ortho(&rv, d_out, d_in, true, tol, "R R^T")?; }
                (d_in, d_out, rank, r.device(), MapWeights::Dense { r })
            }
            MapWeights::Factored { u, v } => {
                if u.dtype() != Dtype::F32 || v.dtype() != Dtype::F32 || u.device() != v.device() || u.ndim() != 2 || v.ndim() != 2 {
                    return Err(inv(format!("ProcrustesMap U/V must be 2-D F32 on one device, got {:?} {:?} and {:?} {:?}", u.shape(), u.dtype(), v.shape(), v.dtype())));
                }
                let (d_out, r_u, d_in, r_v) = (u.shape()[0], u.shape()[1], v.shape()[0], v.shape()[1]);
                if d_in == 0 || d_out == 0 || r_u == 0 || r_u != r_v || r_u > d_in.min(d_out) {
                    return Err(inv(format!("ProcrustesMap invalid factored shapes U {:?}, V {:?}", u.shape(), v.shape())));
                }
                let (u, v) = (u.try_contiguous()?, v.try_contiguous()?);
                let (uv, vv) = (u.to_vec()?, v.to_vec()?);
                if uv.iter().any(|x| !x.is_finite()) || vv.iter().any(|x| !x.is_finite()) {
                    return Err(inv("ProcrustesMap U or V contains non-finite value"));
                }
                let tol = ortho_tol_f32(r_u);
                check_ortho(&uv, d_out, r_u, false, tol, "U^T U")?;
                check_ortho(&vv, d_in, r_u, false, tol, "V^T V")?;
                let dev = u.device();
                (d_in, d_out, r_u, dev, MapWeights::Factored { u, v })
            }
        };
        let (mu_x, mu_y) = match (mu_x, mu_y) {
            (None, None) => (None, None),
            (Some(mx), Some(my)) => {
                let check_mu = |a: Array, dim: usize, name: &str| -> Result<Array> {
                    if a.dtype() != Dtype::F32 || a.device() != device || a.shape() != [dim] {
                        return Err(inv(format!("ProcrustesMap {name} must be F32 [{dim}] on {device:?}, got {:?} {:?} on {:?}", a.dtype(), a.shape(), a.device())));
                    }
                    let a = a.try_contiguous()?;
                    if a.to_vec()?.iter().any(|x| !x.is_finite()) { return Err(inv(format!("ProcrustesMap {name} contains non-finite value"))); }
                    Ok(a)
                };
                (Some(check_mu(mx, d_in, "mu_x")?), Some(check_mu(my, d_out, "mu_y")?))
            }
            _ => return Err(inv("ProcrustesMap mu_x and mu_y must both be Some or both None")),
        };
        let scale_arr = if scale == 1.0 { None } else { Some(Array::scalar(scale, device)?) };
        Ok(Self { d_in, d_out, rank, weights, mu_x, mu_y, scale, scale_arr, device, audit })
    }

    pub fn d_in(&self) -> usize { self.d_in }
    pub fn d_out(&self) -> usize { self.d_out }
    pub fn rank(&self) -> usize { self.rank }
    pub fn is_factored(&self) -> bool { matches!(self.weights, MapWeights::Factored { .. }) }
    pub fn centered(&self) -> bool { self.mu_x.is_some() }
    pub fn scale(&self) -> f32 { self.scale }
    pub fn device(&self) -> Device { self.device }
    pub fn mu_x(&self) -> Option<&Array> { self.mu_x.as_ref() }
    pub fn mu_y(&self) -> Option<&Array> { self.mu_y.as_ref() }
    pub fn audit(&self) -> Option<&FitAudit> { self.audit.as_deref() }
    pub fn r(&self) -> Option<&Array> { match &self.weights { MapWeights::Dense { r } => Some(r), MapWeights::Factored { .. } => None } }
    pub fn u(&self) -> Option<&Array> { match &self.weights { MapWeights::Factored { u, .. } => Some(u), MapWeights::Dense { .. } => None } }
    pub fn v(&self) -> Option<&Array> { match &self.weights { MapWeights::Factored { v, .. } => Some(v), MapWeights::Dense { .. } => None } }

    /// Apply the map to `x [..., d_in]` (including 1-D `[d_in]`), returning `[..., d_out]`
    /// in `x.dtype()`. Every intermediate op runs in `f32` with one final cast back to `x.dtype()`.
    pub fn apply(&self, x: &Array) -> Result<Array> {
        if !x.dtype().is_float() || x.device() != self.device || x.ndim() == 0 || x.shape()[x.ndim() - 1] != self.d_in {
            return Err(inv(format!("ProcrustesMap::apply expects float [..., {}] on {:?}, got {:?} {:?} on {:?}", self.d_in, self.device, x.shape(), x.dtype(), x.device())));
        }
        let dt = x.dtype();
        let was_1d = x.ndim() == 1;
        let mut h = if dt == Dtype::F32 { x.clone() } else { x.try_astype(Dtype::F32)? };
        if was_1d { h = h.try_reshape(&[1, self.d_in])?; }
        if let Some(mx) = &self.mu_x { h = h.try_binary(mx, BinaryOp::Sub)?; }
        h = match &self.weights {
            MapWeights::Dense { r } => h.try_matmul(&r.try_transpose(&[1, 0])?)?,
            MapWeights::Factored { u, v } => h.try_matmul(v)?.try_matmul(&u.try_transpose(&[1, 0])?)?,
        };
        if let Some(s) = &self.scale_arr { h = h.try_binary(s, BinaryOp::Mul)?; }
        if let Some(my) = &self.mu_y { h = h.try_binary(my, BinaryOp::Add)?; }
        if was_1d { h = h.try_reshape(&[self.d_out])?; }
        if dt == Dtype::F32 { Ok(h) } else { h.try_astype(dt) }
    }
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

/// Residual-stream steering hook attached to [`LlamaModel::steer`].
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

/// Upfront steering check run before block 0 in [`LlamaModel::hidden`] and `hidden_tapped`.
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

/// One-line hook called from [`LlamaModel::hidden`] in `nn.rs`.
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

fn ortho_err_f32(a: &[f32], rows: usize, cols: usize, by_rows: bool) -> Result<f64> {
    let (n, k) = if by_rows { (rows, cols) } else { (cols, rows) };
    let mut vecs = vec![0.0f64; n * k];
    if by_rows {
        for (dst, &src) in vecs.iter_mut().zip(a) { *dst = f64::from(src); }
    } else {
        for i in 0..rows {
            for (p, &v) in a[i * cols..(i + 1) * cols].iter().enumerate() { vecs[p * k + i] = f64::from(v); }
        }
    }
    let row_ssq = |p: usize| -> f64 {
        let (vp, mut acc) = (&vecs[p * k..(p + 1) * k], 0.0f64);
        for q in p..n {
            let mut dot = 0.0f64;
            for (&x, &y) in vp.iter().zip(&vecs[q * k..(q + 1) * k]) { dot += x * y; }
            acc += if p == q { let d = dot - 1.0; d * d } else { 2.0 * (dot * dot) };
        }
        acc
    };
    let ssq = if n >= 128 {
        let threads = std::thread::available_parallelism().map_or(1, |v| v.get()).min(n);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let mut partials = vec![0.0f64; n];
        let chunks: Result<Vec<Vec<(usize, f64)>>> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..threads).map(|_| sc.spawn(|| {
                let mut local = Vec::new();
                loop {
                    let p = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if p >= n { break; }
                    local.push((p, row_ssq(p)));
                }
                local
            })).collect();
            let (mut out, mut panicked) = (Vec::with_capacity(hs.len()), false);
            for h in hs {
                match h.join() { Ok(local) => out.push(local), Err(_) => panicked = true }
            }
            if panicked { return Err(Error::Internal("orthogonality check worker panicked".into())); }
            Ok(out)
        });
        for local in chunks? { for (p, v) in local { partials[p] = v; } }
        partials.into_iter().fold(0.0f64, |acc, v| acc + v)
    } else {
        (0..n).fold(0.0f64, |acc, p| acc + row_ssq(p))
    };
    Ok(reference::ops::sqrt_f64(ssq))
}

impl LlamaModel {
    /// Cacheless activation collection at `layers` (returned in `layers` order, each `[T, hidden]`),
    /// with early exit after `max(layers)` so remaining layers and `lm_head` are skipped.
    ///
    /// For each block `i`, the tapped tensor is the **post-block residual immediately after block `i`'s
    /// MLP add (and [`LlamaModel::steer`] hook), before block `i + 1`'s pre-norm and before the model's
    /// final RMSNorm** (even when `i == num_layers - 1`), matching [`ResidualSteer::apply_to_block`].
    pub fn hidden_states_at(&self, tokens: &[u32], layers: &[usize]) -> Result<Vec<Array>> {
        if tokens.is_empty() { return Err(inv("hidden_states_at needs at least one token")); }
        if layers.is_empty() { return Ok(vec![]); }
        let n = self.layers.len();
        let mut mask = vec![false; n];
        let mut stop_at = 0usize;
        for &l in layers {
            if l >= n { return Err(inv(format!("layer {l} out of range for model with {n} layers"))); }
            mask[l] = true;
            stop_at = stop_at.max(l);
        }
        let (_, cap) = self.hidden_tapped(tokens, None, None, stop_at, &mask)?;
        layers.iter().map(|&l| cap[l].clone().ok_or_else(|| Error::Internal(format!("missing tapped layer {l}")))).collect()
    }

    /// Cached forward pass returning `(logits, tapped_residual)` at `tap_layer`.
    ///
    /// `logits` is `[T, vocab]` (`[1, vocab]` when `last_only`), bit-identical to [`LlamaModel::forward`].
    /// `tapped_residual` is the post-block (post-steering) residual at `tap_layer`, shape `[T, hidden]`
    /// (`[1, hidden]` when `last_only`), before block `tap_layer + 1`'s pre-norm and before `self.norm`.
    pub fn forward_tapped(&self, tokens: &[u32], cache: &mut KvCache, last_only: bool, tap_layer: usize) -> Result<(Array, Array)> {
        if tap_layer >= self.layers.len() {
            return Err(inv(format!("tap_layer {tap_layer} out of range for {} layers", self.layers.len())));
        }
        self.forward_tapped_in(tokens, cache, last_only, tap_layer, Call::Own)
    }

    fn forward_tapped_in(&self, tokens: &[u32], cache: &mut KvCache, last_only: bool, tap_layer: usize, call: Call) -> Result<(Array, Array)> {
        let t = tokens.len();
        if let Some(c) = cache.config().chunk() && t > c {
            let end = call.rope_len().unwrap_or((cache.len() + t) as u64);
            let mut ck = cache.checkpoint()?;
            let mut run_chunks = |cache: &mut KvCache| -> Result<(Array, Array)> {
                let (mut l_rows, mut t_rows) = (vec![], vec![]);
                for (n, part) in tokens.chunks(c).enumerate() {
                    cache.begin_chunk(&mut ck, part.len())?;
                    if (n + 1) * c >= t || !last_only {
                        let (y, tp) = self.forward_tapped_in(part, cache, last_only, tap_layer, Call::Chunk { rope_end: end })?;
                        let mut roots = cache.arrays();
                        roots.extend([&y, &tp]);
                        crate::eval(&roots)?;
                        l_rows.push(y);
                        t_rows.push(tp);
                    } else {
                        self.hidden_tapped(part, Some(cache), Some(end), self.layers.len() - 1, &vec![false; self.layers.len()])?;
                        crate::eval(&cache.arrays())?;
                    }
                }
                let cat = |mut xs: Vec<Array>| -> Result<Array> {
                    if xs.len() == 1 { Ok(xs.swap_remove(0)) } else { Array::try_concatenate(&xs.iter().collect::<Vec<_>>(), 0) }
                };
                Ok((cat(l_rows)?, cat(t_rows)?))
            };
            let out = run_chunks(cache);
            if out.is_err() { cache.rollback(ck); }
            return out;
        }
        let atomic = t > 1 && (self.config.hybrid.is_some() || self.qwen4.is_some()) && matches!(call, Call::Own);
        let run = |cache: &mut KvCache| -> Result<(Array, Array)> {
            let mut mask = vec![false; self.layers.len()];
            mask[tap_layer] = true;
            let (x, mut cap) = self.hidden_tapped(tokens, Some(cache), call.rope_len(), self.layers.len() - 1, &mask)?;
            let tap = cap[tap_layer].take().ok_or_else(|| Error::Internal("missing tapped residual".into()))?;
            let (xh, th) = if last_only { (x.try_slice(0, t - 1, t)?, tap.try_slice(0, t - 1, t)?) } else { (x, tap) };
            Ok((self.logits_from_hidden(&xh)?, th))
        };
        if !atomic { return run(cache); }
        let ck = cache.checkpoint_chunk(t)?;
        let out = run(cache).and_then(|(y, tp)| {
            let mut roots = cache.arrays();
            roots.extend([&y, &tp]);
            crate::eval(&roots)?;
            Ok((y, tp))
        });
        if out.is_err() { cache.rollback(ck); }
        out
    }

    fn hidden_tapped(&self, tokens: &[u32], cache: Option<&mut KvCache>, rope_len: Option<u64>, stop_at: usize, tap_mask: &[bool]) -> Result<(Array, Vec<Option<Array>>)> {
        let (c, t) = (&self.config, tokens.len());
        if t == 0 { return Err(inv("forward needs at least one token")); }
        if self.qwen4.is_some() {
            return Err(Error::Unsupported("residual-stream tapping and steering are not supported on Qwen4 multi-stream hyper-connection models".into()));
        }
        if self.inkling2.is_some() {
            return Err(Error::Unsupported("residual-stream tapping and steering are not supported on Inkling 2 looped models".into()));
        }
        let offset = match &cache {
            Some(c) if c.num_layers() != self.layers.len() => return Err(inv(format!("cache has {} layers, model {}", c.num_layers(), self.layers.len()))),
            Some(c) => c.len(),
            None => 0,
        };
        if let Some(ad) = &self.adapter {
            if c.hybrid.is_some() { return Err(Error::Unsupported("LoRA adapters on a hybrid linear-attention model".into())); }
            ad.check_model(self)?;
        }
        if let Some(l4) = &self.llama4 {
            return crate::llama4::forward_hidden_tapped(self, l4, tokens, 1, cache, rope_len, Some((stop_at, tap_mask)));
        }
        if let Some(mu) = &self.muse {
            return crate::muse::forward_hidden_tapped(self, mu, tokens, 1, cache, rope_len, Some((stop_at, tap_mask)));
        }
        if let Some(g4) = &self.gemma4 {
            return crate::gemma4::forward_hidden_tapped(self, g4, tokens, 1, cache, rope_len, Some((stop_at, tap_mask)));
        }
        let dev = self.device;
        let off32 = u32::try_from(offset).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
        let rotary = c.hybrid.as_ref().map_or(c.head_dim, |h| h.rotary_dim);
        let end = rope_len.unwrap_or((offset + t) as u64);
        let (cos, sin) = crate::rope::scaled_tables(off32, t, rotary, c.rope_theta, &c.rope_scaling, end, dev)?;
        let (scale, mask) = (1.0 / (c.head_dim as f32).sqrt(), AttnMask::Causal { offset: off32, window: 0 });
        let mut x = self.embed.forward(tokens, dev)?.try_reshape(&[1, t, c.hidden_size])?;
        let (mut new_kv, mut new_lin) = (Vec::new(), Vec::new());
        let mut captured: Vec<Option<Array>> = vec![None; self.layers.len()];
        check(&self.steer, self.layers.len(), 1)?;
        let add = |a: &Array, b: &Array| a.try_binary(b, BinaryOp::Add);
        for (i, layer) in self.layers.iter().enumerate().take(stop_at + 1) {
            let lora = |m: crate::lora::Module| self.adapter.as_ref().and_then(|ad| ad.get(i, m));
            use crate::lora::Module as M;
            let h = layer.input_norm.forward(&x)?;
            x = match &layer.mixer {
                Mixer::Linear(la) => {
                    let prev = cache.as_deref().and_then(|c| c.linear_state(i)).cloned();
                    let ads = [M::InProjQkv, M::InProjZ, M::InProjB, M::InProjA, M::OutProj].map(lora);
                    let (y, st) = la.forward_adapted_with(&h, prev.as_ref(), &ads, self.matmul_impl)?;
                    if cache.is_some() { new_kv.push(None); new_lin.push(Some(st)); }
                    let x = add(&x, &y)?;
                    add(&x, &crate::lora::feed_forward(self, i, layer, &layer.post_attn_norm.forward(&x)?)?)?
                }
                Mixer::Attention(a) => {
                    let qkv = crate::lora::adapt_all(a.qkv.forward_with(&h, self.matmul_impl)?, &h, &[lora(M::Q), lora(M::K), lora(M::V)])?;
                    let [yq, yk, yv] = qkv.as_slice() else { return Err(Error::Internal("qkv yields three outputs".into())) };
                    let (yq, gate) = if a.output_gate {
                        let qg = yq.try_reshape(&[1, t, c.num_heads, 2 * c.head_dim])?;
                        (qg.try_slice(-1, 0, c.head_dim)?, Some(qg.try_slice(-1, c.head_dim, 2 * c.head_dim)?.try_reshape(&[1, t, c.num_heads * c.head_dim])?))
                    } else { (yq.clone(), None) };
                    let heads = |y: &Array, n: usize, nm: &Option<RmsNorm>| -> Result<Array> {
                        let y = y.try_reshape(&[1, t, n, c.head_dim])?;
                        match nm { Some(nm) => nm.forward(&y)?, None => y }.try_transpose(&[0, 2, 1, 3])
                    };
                    let q = heads(&yq, c.num_heads, &a.q_norm)?.try_rope(&cos, &sin, false)?;
                    let k = heads(yk, c.num_kv_heads, &a.k_norm)?.try_rope(&cos, &sin, false)?;
                    let v = heads(yv, c.num_kv_heads, &None)?;
                    let o = match cache.as_deref() {
                        None => crate::AttnImpl::Exact.attend(&q, &k, &v, scale, mask)?,
                        Some(cache) => { let (o, kv) = cache.attend(i, &q, &k, &v, scale, self.attn_impl)?; new_kv.push(Some(kv)); new_lin.push(None); o }
                    };
                    let o = o.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[1, t, c.num_heads * c.head_dim])?;
                    let o = match &gate {
                        Some(g) => o.try_binary(&crate::linear::sigmoid_f32(&g.try_astype(Dtype::F32)?)?.try_astype(o.dtype())?, BinaryOp::Mul)?,
                        None => o,
                    };
                    let [yo] = crate::lora::adapt_all(vec![a.o.forward_with(&o, self.matmul_impl)?], &o, &[lora(M::O)])?.try_into().map_err(|_| Error::Internal("o yields one output".into()))?;
                    let x = add(&x, &yo)?;
                    let hm = layer.post_attn_norm.forward(&x)?;
                    let yd = crate::lora::feed_forward(self, i, layer, &hm)?;
                    add(&x, &yd)?
                }
            };
            x = hook(&self.steer, i, x, offset, end as usize)?;
            if tap_mask[i] { captured[i] = Some(x.try_reshape(&[t, c.hidden_size])?); }
        }
        if let Some(cache) = cache { cache.commit(new_kv, new_lin, t); }
        Ok((x.try_reshape(&[t, c.hidden_size])?, captured))
    }
}
