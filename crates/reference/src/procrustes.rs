//! Host-side pure-Rust `f64` Orthogonal Procrustes solver and one-sided Jacobi SVD.
//!
//! Normative specification: `docs/FP_CONTRACT_STEER.md` ("Host f64 Procrustes numerical
//! contract"). Uses only plain IEEE-754 `f64` `+ - * /` (no FMA) plus [`crate::ops::sqrt_f64`]
//! in pinned ascending index order for cross-machine T0 bit-identity.
//!
//! Row-vector convention: given `X [N, d_in]` and `Y [N, d_out]`, minimizes
//! `||s * (X - mu_x) R^T - (Y - mu_y)||_F` with `R [d_out, d_in]`, applied as
//! `y_hat = mu_y + s * (x - mu_x) @ R^T` (dense) or `mu_y + s * ((x - mu_x) @ V) @ U^T`
//! (factored partial isometry `R = U V^T`).

use crate::ops::sqrt_f64;
use crate::random::{DOMAIN_BITS, key_from_seed, philox4x32};
use crate::rope::{PI, ln_f64, sin_cos_f64};

/// Global isotropic scaling mode applied alongside the orthogonal map.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ScaleMode {
    /// No scaling (`scale = 1.0`).
    #[default]
    None,
    /// Frobenius norm ratio `||Y_c||_F / ||X_c||_F`.
    NormRatio,
    /// Umeyama (1991) least-squares optimal scale `tr(Sigma') / ||X_c||_F^2`.
    LeastSquares,
}

/// Configuration for [`fit`].
#[derive(Clone, Debug, PartialEq)]
pub struct ProcrustesConfig {
    /// Subtract sample means `mu_x`, `mu_y` before fitting and store them in [`ProcrustesFit`].
    pub centered: bool,
    /// Enforce `det(R) = +1` on the square full-rank dense path (`d_in == d_out`).
    pub proper_rotation: bool,
    /// Global isotropic scaling mode.
    pub scale: ScaleMode,
    /// Optional explicit rank cap; forces the factored subspace path when `Some`.
    pub rank: Option<usize>,
    /// Hard sweep cap for one-sided Jacobi (`Some(>= 1)`, or `None` for [`default_max_sweeps`]).
    pub max_sweeps: Option<usize>,
    /// Per-pair Demmel–Veselić convergence tolerance (`> 0.0`, default `1e-14`).
    pub tol: f64,
    /// Relative singular-value null threshold `sigma <= sigma_max * rank_tol` (`0.0 < rank_tol < 1.0`, default `1e-12`).
    pub rank_tol: f64,
}

impl Default for ProcrustesConfig {
    fn default() -> Self {
        Self { centered: true, proper_rotation: false, scale: ScaleMode::None, rank: None, max_sweeps: None, tol: 1e-14, rank_tol: 1e-12 }
    }
}

/// Contract default Jacobi sweep cap for `cols` columns: `max(60, 2 * cols)`.
#[inline]
pub fn default_max_sweeps(cols: usize) -> usize {
    (cols.saturating_mul(2)).max(60)
}

/// Fitted orthogonal map representation.
#[derive(Clone, Debug, PartialEq)]
pub enum ProcrustesRepr {
    /// Dense `[d_out, d_in]` row-major semi-orthogonal matrix `R` (applied as `x @ R^T`).
    Dense(Vec<f64>),
    /// Factored rank-`r` partial isometry `u [d_out, r]`, `v [d_in, r]` (`U^T U = V^T V = I_r`).
    Factored { u: Vec<f64>, v: Vec<f64> },
}

/// Result and audit diagnostics of a host `f64` Procrustes fit.
///
/// Orthogonality residuals:
/// - Factored: `ortho_err_u = ||U^T U - I_r||_F`, `ortho_err_v = ||V^T V - I_r||_F`.
/// - Dense square (`d_out == d_in`): `ortho_err_u = ||R^T R - I||_F`, `ortho_err_v = ||R R^T - I||_F`.
/// - Dense tall (`d_out > d_in`): both store `||R^T R - I_{d_in}||_F`.
/// - Dense wide (`d_out < d_in`): both store `||R R^T - I_{d_out}||_F`.
#[derive(Clone, Debug, PartialEq)]
pub struct ProcrustesFit {
    pub d_in: usize,
    pub d_out: usize,
    pub rank: usize,
    pub config: ProcrustesConfig,
    pub repr: ProcrustesRepr,
    pub mu_x: Option<Vec<f64>>,
    pub mu_y: Option<Vec<f64>>,
    pub scale: f64,
    pub singular_values: Vec<f64>,
    pub sweeps: usize,
    pub converged: bool,
    pub fit_rel_err: f64,
    pub ortho_err_u: f64,
    pub ortho_err_v: f64,
}

impl ProcrustesFit {
    /// Apply the fitted host `f64` map to `x [n, d_in]`, returning `y_hat [n, d_out]`.
    pub fn apply(&self, x: &[f64], n: usize) -> Result<Vec<f64>, String> {
        let expected = n.checked_mul(self.d_in).ok_or_else(|| "dimension overflow".to_string())?;
        if x.len() != expected {
            return Err(format!("x length {} != n*d_in ({expected})", x.len()));
        }
        let out_len = n.checked_mul(self.d_out).ok_or_else(|| "dimension overflow".to_string())?;
        let mut out = vec![0.0; out_len];
        let mut row = vec![0.0; self.d_in];
        let mut z = vec![0.0; if matches!(self.repr, ProcrustesRepr::Factored { .. }) { self.rank } else { 0 }];
        for i in 0..n {
            for j in 0..self.d_in {
                let xij = x[i * self.d_in + j];
                row[j] = match &self.mu_x { Some(mx) => xij - mx[j], None => xij };
            }
            match &self.repr {
                ProcrustesRepr::Dense(r) => {
                    for o in 0..self.d_out {
                        let mut dot = 0.0;
                        for (j, &rv) in row.iter().enumerate() { dot += rv * r[o * self.d_in + j]; }
                        let s = self.scale * dot;
                        out[i * self.d_out + o] = match &self.mu_y { Some(my) => my[o] + s, None => s };
                    }
                }
                ProcrustesRepr::Factored { u, v } => {
                    for (c, zc) in z.iter_mut().enumerate() {
                        let mut dot = 0.0;
                        for (j, &rv) in row.iter().enumerate() { dot += rv * v[j * self.rank + c]; }
                        *zc = dot;
                    }
                    for o in 0..self.d_out {
                        let mut dot = 0.0;
                        for (c, &zc) in z.iter().enumerate() { dot += zc * u[o * self.rank + c]; }
                        let s = self.scale * dot;
                        out[i * self.d_out + o] = match &self.mu_y { Some(my) => my[o] + s, None => s };
                    }
                }
            }
        }
        Ok(out)
    }
}

/// Static deterministic rule selecting the QR-reduced factored path over the dense path.
#[inline]
pub fn use_factored_path(n: usize, d_in: usize, d_out: usize, rank: Option<usize>) -> bool {
    rank.is_some() || n < d_in.min(d_out)
}

/// Post-`f32`-rounding orthogonality tolerance for a rank-`k` semi-orthogonal matrix.
#[inline]
pub fn ortho_tol_f32(k: usize) -> f64 {
    (4.0 * (k as f64) * (f32::EPSILON as f64)).max(1e-5)
}

/// Fit an orthogonal Procrustes map from `x [n, d_in]` to `y [n, d_out]` in host `f64`.
pub fn fit(x: &[f64], y: &[f64], n: usize, d_in: usize, d_out: usize, cfg: &ProcrustesConfig) -> Result<ProcrustesFit, String> {
    validate_fit_inputs(x, y, n, d_in, d_out, cfg)?;
    let (mu_x, xc) = if cfg.centered { let (m, c) = center_rows(x, n, d_in); (Some(m), c) } else { (None, x.to_vec()) };
    let (mu_y, yc) = if cfg.centered { let (m, c) = center_rows(y, n, d_out); (Some(m), c) } else { (None, y.to_vec()) };
    if mu_x.as_ref().is_some_and(|m| m.iter().any(|v| !v.is_finite()))
        || mu_y.as_ref().is_some_and(|m| m.iter().any(|v| !v.is_finite()))
        || xc.iter().any(|v| !v.is_finite())
        || yc.iter().any(|v| !v.is_finite())
    {
        return Err("non-finite value after centering".to_string());
    }

    let (sx, sy) = (max_abs(&xc), max_abs(&yc));
    if cfg.scale != ScaleMode::None && sx == 0.0 { return Err("cannot compute scale: zero input norm".to_string()); }
    let (xc_s, yc_s) = (scale_by_inv(&xc, sx), scale_by_inv(&yc, sy));
    let (norm_x_sq_s, norm_y_sq_s) = (sum_sq(&xc_s), sum_sq(&yc_s));

    let path = if use_factored_path(n, d_in, d_out, cfg.rank) {
        fit_factored(&xc_s, &yc_s, n, d_in, d_out, cfg)?
    } else {
        fit_dense(&xc_s, &yc_s, n, d_in, d_out, cfg)?
    };

    let sv_scale = sx * sy;
    if !sv_scale.is_finite() { return Err("singular value scale overflow".to_string()); }
    let mut singular_values = Vec::with_capacity(path.sigmas_s.len());
    for &sv in &path.sigmas_s {
        let scaled = sv * sv_scale;
        if !scaled.is_finite() { return Err("singular value overflow".to_string()); }
        singular_values.push(scaled);
    }

    let scale = match cfg.scale {
        ScaleMode::None => 1.0,
        ScaleMode::NormRatio => {
            if sx == 0.0 || sy == 0.0 { return Err("cannot compute NormRatio scale: zero centered norm".to_string()); }
            (sy * sqrt_f64(norm_y_sq_s)) / (sx * sqrt_f64(norm_x_sq_s))
        }
        ScaleMode::LeastSquares => {
            let (k, active) = (path.sigmas_s.len(), path.non_null.min(path.sigmas_s.len()));
            let mut tr_s = 0.0;
            for (idx, &sv) in path.sigmas_s.iter().take(active).enumerate() {
                if path.flipped_last && idx + 1 == k { tr_s -= sv; } else { tr_s += sv; }
            }
            (sy / sx) * (tr_s / norm_x_sq_s)
        }
    };
    if !(scale.is_finite() && scale > 0.0) { return Err(format!("computed scale must be finite and > 0, got {scale}")); }

    let mut res = ProcrustesFit {
        d_in, d_out, rank: path.rank, config: cfg.clone(), repr: path.repr,
        mu_x, mu_y, scale, singular_values, sweeps: path.sweeps, converged: path.converged,
        fit_rel_err: 0.0, ortho_err_u: path.ortho_err_u, ortho_err_v: path.ortho_err_v,
    };
    let y_hat = res.apply(x, n)?;
    let (err_norm, denom) = (frobenius_norm_diff(&y_hat, y), sy * sqrt_f64(norm_y_sq_s));
    res.fit_rel_err = if err_norm.is_nan() { f64::NAN } else if err_norm == 0.0 { 0.0 } else if denom == 0.0 { f64::INFINITY } else { err_norm / denom };
    verify_fit_finite(&res)?;
    Ok(res)
}

/// Deterministic Haar-distributed semi-orthogonal `f64` matrix `[rows, cols]` (row-major).
///
/// Orthonormal columns (`Q^T Q = I_cols`) when `rows >= cols`, or orthonormal rows
/// (`Q Q^T = I_rows`) when `rows < cols`. Uses Philox-4x32-10 Box-Muller Gaussian entries
/// + Pin 6 Householder QR + Mezzadri diagonal sign normalization (strictly T0).
pub fn random_orthogonal(rows: usize, cols: usize, seed: u64) -> Result<Vec<f64>, String> {
    if rows == 0 || cols == 0 {
        return Err("random_orthogonal requires rows > 0 and cols > 0".to_string());
    }
    let total = rows.checked_mul(cols).ok_or_else(|| "dimension overflow".to_string())?;
    let (m, n, need_t) = if rows >= cols { (rows, cols, false) } else { (cols, rows, true) };
    let key = key_from_seed(seed);
    let mut g = vec![0.0; total];
    let (inv_2_52, two_pi) = (1.0 / ((1u64 << 52) as f64), 2.0 * PI);
    for pair in 0..total.div_ceil(2) {
        let w = philox4x32([pair as u32, ((pair as u64) >> 32) as u32, 0, DOMAIN_BITS], key);
        let u1 = (((((w[0] as u64) << 32) | (w[1] as u64)) >> 12) as f64 + 0.5) * inv_2_52;
        let u2 = (((((w[2] as u64) << 32) | (w[3] as u64)) >> 12) as f64 + 0.5) * inv_2_52;
        let neg2ln = -2.0 * ln_f64(u1);
        let rad = sqrt_f64(if neg2ln > 0.0 { neg2ln } else { 0.0 });
        let (s, c) = sin_cos_f64(two_pi * u2);
        let idx = pair * 2;
        g[idx] = rad * c;
        if idx + 1 < total { g[idx + 1] = rad * s; }
    }
    let (mut q, r) = thin_qr(&g, m, n);
    for j in 0..n {
        if r[j * n + j] < 0.0 {
            for i in 0..m { q[i * n + j] = -q[i * n + j]; }
        }
    }
    Ok(if need_t { transpose(&q, m, n) } else { q })
}

const MGS_INDEP_TOL: f64 = 1e-12;

struct PathFit {
    repr: ProcrustesRepr,
    rank: usize,
    sigmas_s: Vec<f64>,
    non_null: usize,
    sweeps: usize,
    converged: bool,
    flipped_last: bool,
    ortho_err_u: f64,
    ortho_err_v: f64,
}

fn fit_dense(xc: &[f64], yc: &[f64], n: usize, d_in: usize, d_out: usize, cfg: &ProcrustesConfig) -> Result<PathFit, String> {
    let m_mat = matmul(&transpose(yc, n, d_out), xc, d_out, n, d_in);
    let svd = jacobi_svd(&m_mat, d_out, d_in, cfg, true, None)?;
    let k = d_in.min(d_out);
    let (mut u, v) = (svd.u, svd.v);
    let mut r = matmul_bt(&u, &v, d_out, k, d_in);
    let mut flipped_last = false;
    if cfg.proper_rotation && d_in == d_out && det_sign(&r, d_in) < 0.0 {
        for i in 0..d_out { u[i * k + (k - 1)] = -u[i * k + (k - 1)]; }
        r = matmul_bt(&u, &v, d_out, k, d_in);
        flipped_last = true;
    }
    let (ortho_err_u, ortho_err_v) = if d_out == d_in {
        (ortho_err_cols(&r, d_out, d_in), ortho_err_rows(&r, d_out, d_in))
    } else if d_out > d_in {
        let e = ortho_err_cols(&r, d_out, d_in);
        (e, e)
    } else {
        let e = ortho_err_rows(&r, d_out, d_in);
        (e, e)
    };
    Ok(PathFit {
        repr: ProcrustesRepr::Dense(r), rank: k, sigmas_s: svd.sigmas, non_null: svd.non_null,
        sweeps: svd.sweeps, converged: svd.converged, flipped_last, ortho_err_u, ortho_err_v,
    })
}

fn fit_factored(xc: &[f64], yc: &[f64], n: usize, d_in: usize, d_out: usize, cfg: &ProcrustesConfig) -> Result<PathFit, String> {
    let (r_x, r_y) = (d_in.min(n), d_out.min(n));
    let (qx, rx) = thin_qr(&transpose(xc, n, d_in), d_in, n);
    let (qy, ry) = thin_qr(&transpose(yc, n, d_out), d_out, n);
    let m_core = matmul_bt(&ry, &rx, r_y, n, r_x);
    let svd = jacobi_svd(&m_core, r_y, r_x, cfg, false, cfg.rank)?;
    let r_eff = svd.rank;
    if r_eff == 0 {
        return Err("factored Procrustes fit has zero effective rank".to_string());
    }
    let u = matmul(&qy, &svd.u, d_out, r_y, r_eff);
    let v = matmul(&qx, &svd.v, d_in, r_x, r_eff);
    let (ortho_err_u, ortho_err_v) = (ortho_err_cols(&u, d_out, r_eff), ortho_err_cols(&v, d_in, r_eff));
    Ok(PathFit {
        repr: ProcrustesRepr::Factored { u, v }, rank: r_eff, sigmas_s: svd.sigmas, non_null: svd.non_null,
        sweeps: svd.sweeps, converged: svd.converged, flipped_last: false, ortho_err_u, ortho_err_v,
    })
}

fn center_rows(a: &[f64], n: usize, d: usize) -> (Vec<f64>, Vec<f64>) {
    let nf = n as f64;
    let mut mean = vec![0.0; d];
    for (j, mj) in mean.iter_mut().enumerate() {
        let mut s = 0.0;
        for i in 0..n { s += a[i * d + j]; }
        *mj = s / nf;
    }
    let mut out = vec![0.0; n * d];
    for i in 0..n {
        for j in 0..d { out[i * d + j] = a[i * d + j] - mean[j]; }
    }
    (mean, out)
}

fn validate_fit_inputs(x: &[f64], y: &[f64], n: usize, d_in: usize, d_out: usize, cfg: &ProcrustesConfig) -> Result<(), String> {
    if n == 0 || d_in == 0 || d_out == 0 {
        return Err(format!("dimensions must be > 0 (got n={n}, d_in={d_in}, d_out={d_out})"));
    }
    let xe = n.checked_mul(d_in).ok_or_else(|| "n*d_in overflow".to_string())?;
    let ye = n.checked_mul(d_out).ok_or_else(|| "n*d_out overflow".to_string())?;
    if x.len() != xe { return Err(format!("x length {} != n*d_in ({xe})", x.len())); }
    if y.len() != ye { return Err(format!("y length {} != n*d_out ({ye})", y.len())); }
    if !(cfg.tol.is_finite() && cfg.tol > 0.0) { return Err(format!("invalid tol: {}", cfg.tol)); }
    if !(cfg.rank_tol.is_finite() && cfg.rank_tol > 0.0 && cfg.rank_tol < 1.0) {
        return Err(format!("invalid rank_tol: {}", cfg.rank_tol));
    }
    if cfg.max_sweeps == Some(0) { return Err("max_sweeps must be >= 1".to_string()); }
    if let Some(r) = cfg.rank && (r == 0 || r > d_in.min(d_out)) {
        return Err(format!("rank {r} out of range 1..={}", d_in.min(d_out)));
    }
    if cfg.centered && cfg.scale != ScaleMode::None && n < 2 {
        return Err("centered fit with scaling requires n >= 2".to_string());
    }
    if x.iter().any(|v| !v.is_finite()) { return Err("x contains non-finite value".to_string()); }
    if y.iter().any(|v| !v.is_finite()) { return Err("y contains non-finite value".to_string()); }
    Ok(())
}

pub(crate) struct SvdResult { pub(crate) u: Vec<f64>, pub(crate) v: Vec<f64>, pub(crate) sigmas: Vec<f64>, pub(crate) rank: usize, pub(crate) non_null: usize, pub(crate) sweeps: usize, pub(crate) converged: bool }

/// Pin 3: one-sided column Jacobi requires `m >= n`; transpose and swap `(U, V)` when `m < n`.
pub(crate) fn jacobi_svd(mat: &[f64], m: usize, n: usize, cfg: &ProcrustesConfig, complete_nulls: bool, max_rank: Option<usize>) -> Result<SvdResult, String> {
    if m < n {
        let res = jacobi_svd_tall(&transpose(mat, m, n), n, m, cfg, complete_nulls, max_rank)?;
        Ok(SvdResult { u: res.v, v: res.u, ..res })
    } else {
        jacobi_svd_tall(mat, m, n, cfg, complete_nulls, max_rank)
    }
}

/// Pins 1, 2, 4: cyclic Demmel–Veselić one-sided Jacobi SVD on `mat [m, n]` with `m >= n`.
fn jacobi_svd_tall(mat: &[f64], m: usize, n: usize, cfg: &ProcrustesConfig, complete_nulls: bool, max_rank: Option<usize>) -> Result<SvdResult, String> {
    let max_sweeps = cfg.max_sweeps.unwrap_or_else(|| default_max_sweeps(n));
    let mut w = mat.to_vec();
    let mut v = vec![0.0; n * n];
    for j in 0..n { v[j * n + j] = 1.0; }
    let (mut sweeps, mut converged) = (0usize, n <= 1);

    while !converged && sweeps < max_sweeps {
        sweeps += 1;
        let mut rotated = false;
        for p in 0..n.saturating_sub(1) {
            for q in (p + 1)..n {
                let (mut alpha, mut beta, mut gamma) = (0.0, 0.0, 0.0);
                for i in 0..m {
                    let (wp, wq) = (w[i * n + p], w[i * n + q]);
                    alpha += wp * wp;
                    beta += wq * wq;
                    gamma += wp * wq;
                }
                if alpha == 0.0 || beta == 0.0 || gamma.abs() <= (cfg.tol * sqrt_f64(alpha)) * sqrt_f64(beta) {
                    continue;
                }
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = if !zeta.is_finite() {
                    gamma / (beta - alpha)
                } else if zeta.abs() > 1e150 {
                    0.5 / zeta
                } else {
                    let sgn = if zeta < 0.0 { -1.0 } else { 1.0 };
                    sgn / (zeta.abs() + sqrt_f64(1.0 + zeta * zeta))
                };
                if t == 0.0 {
                    continue;
                }
                rotated = true;
                let c = 1.0 / sqrt_f64(1.0 + t * t);
                let s = c * t;
                for i in 0..m {
                    let (wp, wq) = (w[i * n + p], w[i * n + q]);
                    w[i * n + p] = c * wp - s * wq;
                    w[i * n + q] = s * wp + c * wq;
                }
                for i in 0..n {
                    let (vp, vq) = (v[i * n + p], v[i * n + q]);
                    v[i * n + p] = c * vp - s * vq;
                    v[i * n + q] = s * vp + c * vq;
                }
            }
        }
        if !rotated { converged = true; }
    }

    let mut raw_sigmas = vec![0.0; n];
    for (j, sig) in raw_sigmas.iter_mut().enumerate() {
        let mut ssq = 0.0;
        for i in 0..m { let val = w[i * n + j]; ssq += val * val; }
        *sig = sqrt_f64(ssq);
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| raw_sigmas[b].total_cmp(&raw_sigmas[a]).then_with(|| a.cmp(&b)));

    let sigma_max = if n == 0 { 0.0 } else { raw_sigmas[order[0]] };
    let thresh = sigma_max * cfg.rank_tol;
    let non_null = if sigma_max == 0.0 { 0 } else { order.iter().take_while(|&&j| raw_sigmas[j] > thresh).count() };
    let kept = if complete_nulls { n } else { max_rank.map_or(non_null, |cap_r| non_null.min(cap_r)) };

    let (mut u, mut v_out, mut sigmas) = (vec![0.0; m * kept], vec![0.0; n * kept], vec![0.0; kept]);
    for new_j in 0..kept {
        let old_j = order[new_j];
        let s = raw_sigmas[old_j];
        sigmas[new_j] = s;
        for i in 0..n { v_out[i * kept + new_j] = v[i * n + old_j]; }
        if new_j < non_null {
            for i in 0..m { u[i * kept + new_j] = w[i * n + old_j] / s; }
        }
    }
    if complete_nulls && non_null < kept {
        complete_orthonormal_columns(&mut u, m, kept, non_null)?;
    }
    Ok(SvdResult { u, v: v_out, sigmas, rank: kept, non_null, sweeps, converged })
}

/// Pin 4: deterministically complete null columns `filled..k` of `u [m, k]` (`m >= k`)
/// via two-pass modified Gram–Schmidt against standard basis vectors `e_0, e_1, ...`.
fn complete_orthonormal_columns(u: &mut [f64], m: usize, k: usize, mut filled: usize) -> Result<(), String> {
    let mut w = vec![0.0; m];
    for e_idx in 0..m {
        if filled >= k { break; }
        w.fill(0.0);
        w[e_idx] = 1.0;
        for c in 0..filled {
            let mut dot = 0.0;
            for (i, &wi) in w.iter().enumerate() { dot += u[i * k + c] * wi; }
            for (i, wi) in w.iter_mut().enumerate() { *wi -= dot * u[i * k + c]; }
        }
        if sqrt_f64(sum_sq(&w)) <= MGS_INDEP_TOL { continue; }
        for c in 0..filled {
            let mut dot = 0.0;
            for (i, &wi) in w.iter().enumerate() { dot += u[i * k + c] * wi; }
            for (i, wi) in w.iter_mut().enumerate() { *wi -= dot * u[i * k + c]; }
        }
        let norm = sqrt_f64(sum_sq(&w));
        if !(norm.is_finite() && norm > MGS_INDEP_TOL) { continue; }
        for (i, &wi) in w.iter().enumerate() { u[i * k + filled] = wi / norm; }
        filled += 1;
    }
    if filled < k {
        return Err(format!("MGS basis completion filled only {filled} of {k} columns"));
    }
    Ok(())
}

/// Pin 6: thin Householder QR factorization of `a [rows, cols]` (`r = min(rows, cols)`).
/// Returns `(Q [rows, r], R [r, cols])` with `Q^T Q = I_r` and `Q R = A`.
pub(crate) fn thin_qr(a: &[f64], rows: usize, cols: usize) -> (Vec<f64>, Vec<f64>) {
    let r = rows.min(cols);
    let mut work = a.to_vec();
    let mut vs: Vec<Vec<f64>> = Vec::with_capacity(r);
    let mut taus = vec![0.0; r];
    for k in 0..r {
        let mut norm_sq = 0.0;
        for i in k..rows { let val = work[i * cols + k]; norm_sq += val * val; }
        let norm = sqrt_f64(norm_sq);
        if norm == 0.0 { vs.push(Vec::new()); continue; }
        let a0 = work[k * cols + k];
        let sgn = if a0 < 0.0 { -1.0 } else { 1.0 };
        let v0 = a0 + sgn * norm;
        let len = rows - k;
        let mut v = vec![0.0; len];
        v[0] = 1.0;
        let mut tail_sq = 0.0;
        for idx in 1..len {
            let vi = work[(k + idx) * cols + k] / v0;
            v[idx] = vi;
            tail_sq += vi * vi;
        }
        let tau = 2.0 / (1.0 + tail_sq);
        apply_householder(&mut work, cols, k, &v, tau);
        vs.push(v);
        taus[k] = tau;
    }
    let mut r_mat = vec![0.0; r * cols];
    for i in 0..r { for j in i..cols { r_mat[i * cols + j] = work[i * cols + j]; } }
    let mut q = vec![0.0; rows * r];
    for j in 0..r { q[j * r + j] = 1.0; }
    for k in (0..r).rev() {
        if taus[k] != 0.0 { apply_householder(&mut q, r, k, &vs[k], taus[k]); }
    }
    (q, r_mat)
}

fn apply_householder(mat: &mut [f64], cols: usize, k: usize, v: &[f64], tau: f64) {
    for j in k..cols {
        let mut dot = 0.0;
        for (idx, &vi) in v.iter().enumerate() { dot += vi * mat[(k + idx) * cols + j]; }
        let s = tau * dot;
        for (idx, &vi) in v.iter().enumerate() { mat[(k + idx) * cols + j] -= s * vi; }
    }
}

/// Exact sign (`+1.0`, `-1.0`, or `0.0`) of `det(mat)` for square `[d, d]` via partial-pivoting LU.
fn det_sign(mat: &[f64], d: usize) -> f64 {
    if mat.iter().any(|v| !v.is_finite()) {
        return 0.0;
    }
    let mut a = mat.to_vec();
    let mut sign = 1.0;
    for k in 0..d {
        let (mut piv, mut max_abs) = (k, a[k * d + k].abs());
        if !max_abs.is_finite() { return 0.0; }
        for i in (k + 1)..d {
            let v = a[i * d + k].abs();
            if !v.is_finite() { return 0.0; }
            if v > max_abs { max_abs = v; piv = i; }
        }
        if max_abs == 0.0 { return 0.0; }
        if piv != k {
            for j in k..d { a.swap(k * d + j, piv * d + j); }
            sign = -sign;
        }
        let diag = a[k * d + k];
        if diag < 0.0 { sign = -sign; }
        for i in (k + 1)..d {
            let f = a[i * d + k] / diag;
            if !f.is_finite() { return 0.0; }
            for j in (k + 1)..d {
                a[i * d + j] -= f * a[k * d + j];
                if !a[i * d + j].is_finite() { return 0.0; }
            }
        }
    }
    sign
}

fn max_abs(v: &[f64]) -> f64 {
    let mut m = 0.0;
    for &x in v { let a = x.abs(); if a > m { m = a; } }
    m
}

fn scale_by_inv(v: &[f64], s: f64) -> Vec<f64> {
    if s == 0.0 { vec![0.0; v.len()] } else { v.iter().map(|&x| x / s).collect() }
}

fn frobenius_norm_diff(a: &[f64], b: &[f64]) -> f64 {
    let mut scale = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y).abs();
        if !d.is_finite() { return d; }
        if d > scale { scale = d; }
    }
    if scale == 0.0 { return 0.0; }
    let mut ssq = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) { let d = (x - y) / scale; ssq += d * d; }
    scale * sqrt_f64(ssq)
}

fn verify_fit_finite(res: &ProcrustesFit) -> Result<(), String> {
    let repr_ok = match &res.repr {
        ProcrustesRepr::Dense(r) => r.iter().all(|v| v.is_finite()),
        ProcrustesRepr::Factored { u, v } => u.iter().all(|x| x.is_finite()) && v.iter().all(|x| x.is_finite()),
    };
    let ok = res.ortho_err_u.is_finite() && res.ortho_err_v.is_finite()
        && res.scale.is_finite() && res.scale > 0.0 && !res.fit_rel_err.is_nan()
        && res.singular_values.iter().all(|v| v.is_finite())
        && res.mu_x.as_ref().is_none_or(|m| m.iter().all(|v| v.is_finite()))
        && res.mu_y.as_ref().is_none_or(|m| m.iter().all(|v| v.is_finite())) && repr_ok;
    if ok { Ok(()) } else { Err("Procrustes fit produced non-finite output".to_string()) }
}

fn sum_sq(v: &[f64]) -> f64 { let mut acc = 0.0; for &x in v { acc += x * x; } acc }

pub(crate) fn transpose(a: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0; rows * cols];
    for i in 0..rows { for j in 0..cols { out[j * rows + i] = a[i * cols + j]; } }
    out
}

fn matmul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0;
            for p in 0..k { acc += a[i * k + p] * b[p * n + j]; }
            out[i * n + j] = acc;
        }
    }
    out
}

fn matmul_bt(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0;
            for p in 0..k { acc += a[i * k + p] * b[j * k + p]; }
            out[i * n + j] = acc;
        }
    }
    out
}

fn ortho_err_cols(a: &[f64], rows: usize, cols: usize) -> f64 {
    let mut ssq = 0.0;
    for p in 0..cols {
        for q in p..cols {
            let mut dot = 0.0;
            for i in 0..rows { dot += a[i * cols + p] * a[i * cols + q]; }
            if p == q { let d = dot - 1.0; ssq += d * d; } else { ssq += 2.0 * (dot * dot); }
        }
    }
    sqrt_f64(ssq)
}

fn ortho_err_rows(a: &[f64], rows: usize, cols: usize) -> f64 {
    ortho_err_cols(&transpose(a, rows, cols), cols, rows)
}

#[cfg(test)]
mod tests;
