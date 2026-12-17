//! Host-side pure-Rust `f64` refusal-direction extraction and contrastive scoring.
//!
//! Normative specification: `docs/FP_CONTRACT_ABLITERATE.md` ("Host f64 direction extraction
//! contract (T0)"). Uses only plain IEEE-754 `f64` `+ - * /` (no FMA) plus
//! [`crate::ops::sqrt_f64`] in pinned ascending index order for cross-machine T0 bit-identity.

mod subspace;

pub use subspace::basis_ortho_err_f64;

use crate::ops::sqrt_f64;
use crate::procrustes::{ProcrustesConfig, jacobi_svd, thin_qr, transpose};
use subspace::{
    build_harmless_basis, estimate_trimmed_diff_in_means, extract_subspace_svd,
    mgs_orthogonalize_and_normalize,
};

/// Default relative ridge for [`DirectionMethod::WhitenedSvd`].
pub const DEFAULT_WHITEN_RIDGE: f64 = 1e-2;
/// Default outlier trimming fraction for [`DirectionMethod::TrimmedDiffInMeans`].
pub const DEFAULT_TRIM_FRAC: f64 = 0.1;

/// Direction estimation method for [`extract_direction`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DirectionMethod {
    /// Difference in sample means `mu_harmful - mu_harmless` (Arditi et al., 2024).
    #[default]
    DiffInMeans,
    /// 2-pass quantile-trimmed difference-in-means (robust to non-refused / over-refused outliers).
    TrimmedDiffInMeans,
    /// Leading right singular vector of `harmful - mu_harmless`, sign-aligned with `mu_h - mu_l`.
    PcaSvd,
    /// Ridge-whitened Fisher direction `(Sigma_harmless + lambda I)^{-1} (mu_h - mu_l)`.
    WhitenedSvd,
    /// Orthonormal rank-`k` refusal subspace `U [d, k]` from `harmful - mu_harmless`.
    SubspaceSvd,
}

impl DirectionMethod {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DiffInMeans => "diff_in_means",
            Self::TrimmedDiffInMeans => "trimmed_diff_in_means",
            Self::PcaSvd => "pca_svd",
            Self::WhitenedSvd => "whitened_svd",
            Self::SubspaceSvd => "subspace_svd",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "diff_in_means" | "diff-in-means" => Ok(Self::DiffInMeans),
            "trimmed_diff_in_means" | "trimmed-diff-in-means" => Ok(Self::TrimmedDiffInMeans),
            "pca_svd" | "pca-svd" => Ok(Self::PcaSvd),
            "whitened_svd" | "whitened-svd" => Ok(Self::WhitenedSvd),
            "subspace_svd" | "subspace-svd" => Ok(Self::SubspaceSvd),
            other => Err(format!(
                "invalid direction method {other:?} (expected diff-in-means, trimmed-diff-in-means, pca-svd, whitened-svd, or subspace-svd)"
            )),
        }
    }
}

/// Configuration for [`extract_direction`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirectionConfig {
    /// Direction estimator to run.
    pub method: DirectionMethod,
    /// Orthogonalize the refusal direction/subspace against the harmless subspace
    /// (harmless-preserving biprojection) before unit normalization.
    pub biproject: bool,
    /// Number of harmless basis directions to orthogonalize against when `biproject == true`
    /// (`1` = classic 1-D harmless mean `mu_l`; `>= 2` = `mu_l` + top `m - 1` harmless PCs).
    pub harmless_biproject_rank: usize,
    /// Relative ridge `lambda = ridge * sigma_max^2` for [`DirectionMethod::WhitenedSvd`] (`> 0.0`).
    pub ridge: f64,
    /// Outlier trimming fraction in `[0.0, 0.5)` for [`DirectionMethod::TrimmedDiffInMeans`].
    pub trim_frac: f64,
    /// Target subspace rank `k >= 1` for [`DirectionMethod::SubspaceSvd`] (ignored by rank-1 methods).
    pub rank: usize,
}

impl Default for DirectionConfig {
    fn default() -> Self {
        Self {
            method: DirectionMethod::DiffInMeans,
            biproject: true,
            harmless_biproject_rank: 1,
            ridge: DEFAULT_WHITEN_RIDGE,
            trim_frac: DEFAULT_TRIM_FRAC,
            rank: 1,
        }
    }
}

/// Extracted unit refusal direction (or rank-`k` orthonormal subspace) and contrastive audit diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub struct DirectionFit {
    /// Hidden dimension `d`.
    pub d: usize,
    /// Effective subspace rank `k >= 1` (`1` for rank-1 estimators, `1..=cfg.rank` for `SubspaceSvd`).
    pub rank: usize,
    /// Number of harmful and harmless calibration activations used.
    pub n_harmful: usize,
    pub n_harmless: usize,
    /// Exact configuration used to produce this fit.
    pub config: DirectionConfig,
    /// Leading unit-normalized direction vector of length `d` (`basis[:, 0]`).
    pub dir: Vec<f64>,
    /// Row-major orthonormal basis `U [d, rank]` (`U^T U = I_rank`).
    pub basis: Vec<f64>,
    /// Euclidean norm of the unnormalized difference-in-means vector `||mu_h - mu_l||_2`.
    pub raw_norm: f64,
    /// Cosine similarity between the raw/leading refusal vector and `mu_harmless` (0.0 if `mu_harmless == 0`).
    pub harmless_cosine: f64,
    /// Contrastive separability (Cohen's `d`) of sample projections along `dir`.
    pub cohens_d: f64,
    /// Mean projection of harmful samples onto `dir`.
    pub mean_proj_harmful: f64,
    /// Mean projection of harmless samples onto `dir`.
    pub mean_proj_harmless: f64,
}

/// Post-`f32` unit-vector validation tolerance: `max(1e-5, 4 * sqrt(d) * f32::EPSILON)`.
pub fn unit_tol_f32(d: usize) -> f64 {
    let bound = 4.0 * sqrt_f64(d as f64) * (f32::EPSILON as f64);
    if bound > 1e-5 { bound } else { 1e-5 }
}

/// Pinned max-abs-scaled `f64` Euclidean norm (ascending index order, overflow/underflow safe).
pub fn norm_f64(v: &[f64]) -> f64 {
    let mut s = 0.0_f64;
    for &x in v {
        let a = x.abs();
        if a > s {
            s = a;
        }
    }
    if s == 0.0 {
        return 0.0;
    }
    let mut acc = 0.0_f64;
    for &x in v {
        let q = x / s;
        acc += q * q;
    }
    s * sqrt_f64(acc)
}

pub(super) fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = 0.0_f64;
    for i in 0..a.len() {
        acc += a[i] * b[i];
    }
    acc
}

fn column_mean(rows: &[f64], n: usize, d: usize, label: &str) -> Result<Vec<f64>, String> {
    let mut mu = vec![0.0_f64; d];
    let inv_n = n as f64;
    for j in 0..d {
        let mut acc = 0.0_f64;
        for i in 0..n {
            acc += rows[i * d + j];
        }
        let m = acc / inv_n;
        if !m.is_finite() {
            return Err(format!("{label} mean at dim {j} is non-finite"));
        }
        mu[j] = m;
    }
    Ok(mu)
}

/// Extract a unit refusal direction from row-major `harmful [n_h, d]` and `harmless [n_l, d]`
/// activation clouds under the T0 contract (`docs/FP_CONTRACT_ABLITERATE.md`).
pub fn extract_direction(
    harmful: &[f64],
    harmless: &[f64],
    n_harmful: usize,
    n_harmless: usize,
    d: usize,
    cfg: &DirectionConfig,
) -> Result<DirectionFit, String> {
    if !(cfg.ridge.is_finite() && cfg.ridge > 0.0) {
        return Err(format!("DirectionConfig requires finite ridge > 0.0, got {}", cfg.ridge));
    }
    if !(cfg.trim_frac.is_finite() && cfg.trim_frac >= 0.0 && cfg.trim_frac < 0.5) {
        return Err(format!("DirectionConfig requires trim_frac in [0.0, 0.5), got {}", cfg.trim_frac));
    }
    if cfg.rank == 0 {
        return Err("DirectionConfig requires rank >= 1".into());
    }
    if n_harmful == 0 || n_harmless == 0 || d == 0 {
        return Err(format!(
            "extract_direction requires n_harmful, n_harmless, d >= 1 (got {n_harmful}, {n_harmless}, {d})"
        ));
    }
    let expected_h = n_harmful.checked_mul(d).ok_or_else(|| "n_harmful * d overflow".to_string())?;
    let expected_l = n_harmless.checked_mul(d).ok_or_else(|| "n_harmless * d overflow".to_string())?;
    if harmful.len() != expected_h {
        return Err(format!("harmful length {} != {n_harmful} * {d}", harmful.len()));
    }
    if harmless.len() != expected_l {
        return Err(format!("harmless length {} != {n_harmless} * {d}", harmless.len()));
    }
    if harmful.iter().any(|x| !x.is_finite()) {
        return Err("harmful activations contain non-finite values".into());
    }
    if harmless.iter().any(|x| !x.is_finite()) {
        return Err("harmless activations contain non-finite values".into());
    }

    let mu_h = column_mean(harmful, n_harmful, d, "harmful")?;
    let mu_l = column_mean(harmless, n_harmless, d, "harmless")?;

    let mut raw = vec![0.0_f64; d];
    for j in 0..d {
        let diff = mu_h[j] - mu_l[j];
        if !diff.is_finite() {
            return Err(format!("difference-in-means at dim {j} is non-finite"));
        }
        raw[j] = diff;
    }

    let raw_norm = norm_f64(&raw);
    if !(raw_norm.is_finite() && raw_norm > 0.0) {
        return Err("difference-in-means vector has zero or non-finite norm".into());
    }

    let h_norm = norm_f64(&mu_l);
    let h_basis = if cfg.biproject && cfg.harmless_biproject_rank > 0 {
        build_harmless_basis(harmless, n_harmless, d, &mu_l, cfg.harmless_biproject_rank)?
    } else {
        vec![]
    };

    let (basis, rank, dir, harmless_cosine) = if cfg.method == DirectionMethod::SubspaceSvd {
        let (basis, k) = extract_subspace_svd(harmful, n_harmful, d, &mu_l, &raw, cfg.rank, &h_basis)?;
        let mut lead = vec![0.0_f64; d];
        for j in 0..d {
            lead[j] = basis[j * k];
        }
        let cos = if h_norm.is_finite() && h_norm > 0.0 {
            let mut h_unit = vec![0.0_f64; d];
            for j in 0..d {
                h_unit[j] = mu_l[j] / h_norm;
            }
            dot_f64(&raw, &h_unit) / raw_norm
        } else {
            0.0
        };
        (basis, k, lead, cos)
    } else {
        let est = match cfg.method {
            DirectionMethod::DiffInMeans => raw.clone(),
            DirectionMethod::TrimmedDiffInMeans => {
                estimate_trimmed_diff_in_means(harmful, harmless, d, &raw, raw_norm, cfg.trim_frac)?
            }
            DirectionMethod::PcaSvd => estimate_pca_svd(harmful, n_harmful, d, &mu_l, &raw)?,
            DirectionMethod::WhitenedSvd => estimate_whitened_svd(harmless, n_harmless, d, &mu_l, &raw, cfg.ridge)?,
            DirectionMethod::SubspaceSvd => unreachable!(),
        };
        let est_norm = norm_f64(&est);
        if !(est_norm.is_finite() && est_norm > 0.0) {
            return Err("estimated refusal direction has zero or non-finite norm".into());
        }
        let cos = if h_norm.is_finite() && h_norm > 0.0 {
            let mut h_unit = vec![0.0_f64; d];
            for j in 0..d {
                h_unit[j] = mu_l[j] / h_norm;
            }
            dot_f64(&est, &h_unit) / est_norm
        } else {
            0.0
        };
        let dir = if h_basis.is_empty() {
            let mut v = vec![0.0_f64; d];
            for j in 0..d {
                v[j] = est[j] / est_norm;
            }
            v
        } else if h_basis.len() == 1 {
            // Exact Pin 2 single-pass formula preserved bit-for-bit when harmless_biproject_rank == 1.
            let h0 = &h_basis[0];
            let dot = dot_f64(&est, h0);
            let mut w = vec![0.0_f64; d];
            for j in 0..d {
                w[j] = est[j] - dot * h0[j];
            }
            let wn = norm_f64(&w);
            if !(wn.is_finite() && wn > 0.0) {
                return Err("projected refusal direction has zero or non-finite norm (collinear with harmless mean)".into());
            }
            for x in &mut w {
                *x /= wn;
            }
            w
        } else {
            mgs_orthogonalize_and_normalize(&est, &h_basis).ok_or_else(|| {
                "projected refusal direction has zero or non-finite norm (collinear with harmless subspace)".to_string()
            })?
        };
        if dir.iter().any(|x| !x.is_finite()) {
            return Err("normalized direction contains non-finite value".into());
        }
        (dir.clone(), 1, dir, cos)
    };

    // Contrastive separability (Cohen's d) along `dir`.
    let mut proj_h = Vec::with_capacity(n_harmful);
    let mut sum_h = 0.0_f64;
    for i in 0..n_harmful {
        let p = dot_f64(&harmful[i * d..(i + 1) * d], &dir);
        proj_h.push(p);
        sum_h += p;
    }
    let mean_proj_harmful = sum_h / (n_harmful as f64);

    let mut proj_l = Vec::with_capacity(n_harmless);
    let mut sum_l = 0.0_f64;
    for i in 0..n_harmless {
        let p = dot_f64(&harmless[i * d..(i + 1) * d], &dir);
        proj_l.push(p);
        sum_l += p;
    }
    let mean_proj_harmless = sum_l / (n_harmless as f64);

    let mut var_h_acc = 0.0_f64;
    for &p in &proj_h {
        let diff = p - mean_proj_harmful;
        var_h_acc += diff * diff;
    }
    let var_h = var_h_acc / (n_harmful as f64);

    let mut var_l_acc = 0.0_f64;
    for &p in &proj_l {
        let diff = p - mean_proj_harmless;
        var_l_acc += diff * diff;
    }
    let var_l = var_l_acc / (n_harmless as f64);

    let pooled_std = sqrt_f64((var_h + var_l) * 0.5);
    let cohens_d = if pooled_std > 0.0 {
        (mean_proj_harmful - mean_proj_harmless) / pooled_std
    } else {
        0.0
    };

    if !harmless_cosine.is_finite() || !cohens_d.is_finite() {
        return Err("non-finite diagnostic in extract_direction".into());
    }

    Ok(DirectionFit {
        d,
        rank,
        n_harmful,
        n_harmless,
        config: *cfg,
        dir,
        basis,
        raw_norm,
        harmless_cosine,
        cohens_d,
        mean_proj_harmful,
        mean_proj_harmless,
    })
}

/// Extract orthonormal right singular basis `V [d, r_eff]` and scaled singular values `sigmas`
/// of row-major `mat [n, d]` via thin QR + Jacobi SVD when `n < d`, or direct Jacobi SVD when `n >= d`.
pub(super) fn right_singular_basis(mat: &[f64], n: usize, d: usize, max_rank: Option<usize>) -> Result<(Vec<f64>, Vec<f64>, usize), String> {
    let svd_cfg = ProcrustesConfig::default();
    if n < d {
        let mt = transpose(mat, n, d); // [d, n]
        let (q, r_mat) = thin_qr(&mt, d, n); // Q [d, n], R [n, n]
        let svd = jacobi_svd(&r_mat, n, n, &svd_cfg, false, max_rank)?;
        if svd.rank == 0 {
            return Ok((vec![], vec![], 0));
        }
        let r_eff = svd.rank;
        let mut basis = vec![0.0_f64; d * r_eff];
        for j in 0..d {
            for col in 0..r_eff {
                let mut acc = 0.0_f64;
                for k in 0..n {
                    acc += q[j * n + k] * svd.u[k * r_eff + col];
                }
                basis[j * r_eff + col] = acc;
            }
        }
        Ok((basis, svd.sigmas[..r_eff].to_vec(), r_eff))
    } else {
        let svd = jacobi_svd(mat, n, d, &svd_cfg, false, max_rank)?;
        if svd.rank == 0 {
            return Ok((vec![], vec![], 0));
        }
        let r_eff = svd.rank;
        Ok((svd.v, svd.sigmas[..r_eff].to_vec(), r_eff))
    }
}

pub(super) fn max_abs_slice(v: &[f64]) -> f64 {
    let mut s = 0.0_f64;
    for &x in v {
        let a = x.abs();
        if a > s {
            s = a;
        }
    }
    s
}

/// Pin 4: Leading right singular vector of `Z = harmful - mu_harmless`, sign-aligned with `raw`.
fn estimate_pca_svd(harmful: &[f64], n_h: usize, d: usize, mu_l: &[f64], raw: &[f64]) -> Result<Vec<f64>, String> {
    let mut z = vec![0.0_f64; n_h * d];
    for i in 0..n_h {
        for j in 0..d {
            let v = harmful[i * d + j] - mu_l[j];
            if !v.is_finite() {
                return Err(format!("PcaSvd shifted activation at ({i}, {j}) is non-finite"));
            }
            z[i * d + j] = v;
        }
    }
    let sz = max_abs_slice(&z);
    if !(sz.is_finite() && sz > 0.0) {
        return Err("PcaSvd shifted harmful cloud is identically zero".into());
    }
    for v in &mut z {
        *v /= sz;
    }
    let (basis, _sigmas, r_eff) = right_singular_basis(&z, n_h, d, Some(1))?;
    if r_eff == 0 {
        return Err("PcaSvd found zero non-null singular values".into());
    }
    let mut v0 = vec![0.0_f64; d];
    for j in 0..d {
        v0[j] = basis[j * r_eff];
    }
    if dot_f64(&v0, raw) < 0.0 {
        for x in &mut v0 {
            *x = -*x;
        }
    }
    Ok(v0)
}

/// Pin 5: Scale-invariant ridge-whitened Fisher direction `(Sigma_l + lambda I)^{-1} raw`.
fn estimate_whitened_svd(
    harmless: &[f64],
    n_l: usize,
    d: usize,
    mu_l: &[f64],
    raw: &[f64],
    ridge: f64,
) -> Result<Vec<f64>, String> {
    if n_l <= 1 {
        return Ok(raw.to_vec());
    }
    let mut lc = vec![0.0_f64; n_l * d];
    for i in 0..n_l {
        for j in 0..d {
            let v = harmless[i * d + j] - mu_l[j];
            if !v.is_finite() {
                return Err(format!("WhitenedSvd centered harmless at ({i}, {j}) is non-finite"));
            }
            lc[i * d + j] = v;
        }
    }
    let sl = max_abs_slice(&lc);
    if sl == 0.0 {
        return Ok(raw.to_vec());
    }
    for v in &mut lc {
        *v /= sl;
    }
    let (u_l, sigmas, r_eff) = right_singular_basis(&lc, n_l, d, None)?;
    if r_eff == 0 || sigmas[0] == 0.0 {
        return Ok(raw.to_vec());
    }
    let lam = ridge * (sigmas[0] * sigmas[0]);
    let mut out = raw.to_vec();
    for k in 0..r_eff {
        let mut proj = 0.0_f64;
        for j in 0..d {
            proj += u_l[j * r_eff + k] * raw[j];
        }
        let s2 = sigmas[k] * sigmas[k];
        let coeff = (s2 / (s2 + lam)) * proj;
        for j in 0..d {
            out[j] -= coeff * u_l[j * r_eff + k];
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests;
