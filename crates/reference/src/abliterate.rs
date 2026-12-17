//! Host-side pure-Rust `f64` refusal-direction extraction and contrastive scoring.
//!
//! Normative specification: `docs/FP_CONTRACT_ABLITERATE.md` ("Host f64 direction extraction
//! contract (T0)"). Uses only plain IEEE-754 `f64` `+ - * /` (no FMA) plus
//! [`crate::ops::sqrt_f64`] in pinned ascending index order for cross-machine T0 bit-identity.

use crate::ops::sqrt_f64;

/// Direction estimation method for [`extract_direction`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DirectionMethod {
    /// Difference in sample means `mu_harmful - mu_harmless` (Arditi et al., 2024).
    #[default]
    DiffInMeans,
}

/// Configuration for [`extract_direction`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectionConfig {
    /// Direction estimator to run.
    pub method: DirectionMethod,
    /// Orthogonalize the raw refusal direction against the harmless mean direction
    /// (harmless-preserving biprojection) before unit normalization.
    pub biproject: bool,
}

impl Default for DirectionConfig {
    fn default() -> Self {
        Self { method: DirectionMethod::DiffInMeans, biproject: true }
    }
}

/// Extracted unit refusal direction and contrastive audit diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub struct DirectionFit {
    /// Hidden dimension `d`.
    pub d: usize,
    /// Number of harmful and harmless calibration activations used.
    pub n_harmful: usize,
    pub n_harmless: usize,
    /// Exact configuration used to produce this fit.
    pub config: DirectionConfig,
    /// Unit-normalized direction vector of length `d` (`||dir||_2 == 1`).
    pub dir: Vec<f64>,
    /// Euclidean norm of the unnormalized difference-in-means vector `||mu_h - mu_l||_2`.
    pub raw_norm: f64,
    /// Cosine similarity between the raw difference vector and `mu_harmless` (0.0 if `mu_harmless == 0`).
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

fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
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
    let (harmless_cosine, work) = if h_norm.is_finite() && h_norm > 0.0 {
        let mut h_unit = vec![0.0_f64; d];
        for j in 0..d {
            h_unit[j] = mu_l[j] / h_norm;
        }
        let dot = dot_f64(&raw, &h_unit);
        let cos = dot / raw_norm;
        if cfg.biproject {
            let mut w = vec![0.0_f64; d];
            for j in 0..d {
                w[j] = raw[j] - dot * h_unit[j];
            }
            (cos, w)
        } else {
            (cos, raw)
        }
    } else {
        (0.0, raw)
    };

    let work_norm = norm_f64(&work);
    if !(work_norm.is_finite() && work_norm > 0.0) {
        return Err("projected refusal direction has zero or non-finite norm (collinear with harmless mean)".into());
    }
    let mut dir = vec![0.0_f64; d];
    for j in 0..d {
        let v = work[j] / work_norm;
        if !v.is_finite() {
            return Err(format!("normalized direction at dim {j} is non-finite"));
        }
        dir[j] = v;
    }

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
        n_harmful,
        n_harmless,
        config: *cfg,
        dir,
        raw_norm,
        harmless_cosine,
        cohens_d,
        mean_proj_harmful,
        mean_proj_harmless,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diff_in_means_and_biproject_geometry() {
        // Harmless mean = [2.0, 0.0, 0.0], harmful mean = [3.0, 4.0, 0.0].
        // Raw diff = [1.0, 4.0, 0.0]; biprojected against harmless mean [1, 0, 0] -> [0.0, 1.0, 0.0].
        let harmless = [1.5, -0.5, 0.0, 2.5, 0.5, 0.0];
        let harmful = [2.5, 3.5, 0.0, 3.5, 4.5, 0.0];

        let raw_fit = extract_direction(
            &harmful,
            &harmless,
            2,
            2,
            3,
            &DirectionConfig { method: DirectionMethod::DiffInMeans, biproject: false },
        )
        .unwrap();
        assert!((norm_f64(&raw_fit.dir) - 1.0).abs() < 1e-15);
        assert!((raw_fit.raw_norm - sqrt_f64(17.0)).abs() < 1e-14);
        assert!((raw_fit.harmless_cosine - 1.0 / sqrt_f64(17.0)).abs() < 1e-14);

        let bip_fit = extract_direction(
            &harmful,
            &harmless,
            2,
            2,
            3,
            &DirectionConfig { method: DirectionMethod::DiffInMeans, biproject: true },
        )
        .unwrap();
        assert!((bip_fit.dir[0]).abs() < 1e-15);
        assert!((bip_fit.dir[1] - 1.0).abs() < 1e-15);
        assert!((bip_fit.dir[2]).abs() < 1e-15);
        // Projections along [0, 1, 0]: harmful {3.5, 4.5} (mean 4, var 0.25), harmless {-0.5, 0.5} (mean 0, var 0.25).
        // pooled_std = 0.5, cohens_d = (4 - 0) / 0.5 = 8.0.
        assert!((bip_fit.cohens_d - 8.0).abs() < 1e-14);
        assert!(bip_fit.dir != raw_fit.dir);
    }

    #[test]
    fn extreme_magnitudes_no_overflow_or_underflow() {
        for scale in [1e-120_f64, 1e100_f64] {
            let harmless = [scale, 0.0, 0.0, scale, 0.0, 0.0];
            let harmful = [scale, 2.0 * scale, 0.0, scale, 2.0 * scale, 0.0];
            let fit = extract_direction(&harmful, &harmless, 2, 2, 3, &DirectionConfig::default()).unwrap();
            assert!((norm_f64(&fit.dir) - 1.0).abs() < 1e-14);
            assert!((fit.dir[1] - 1.0).abs() < 1e-14);
        }
    }

    #[test]
    fn rejects_invalid_inputs() {
        let cfg = DirectionConfig::default();
        assert!(extract_direction(&[], &[1.0], 0, 1, 1, &cfg).is_err());
        assert!(extract_direction(&[1.0], &[1.0], 1, 1, 1, &cfg).is_err()); // zero diff
        assert!(extract_direction(&[f64::NAN], &[1.0], 1, 1, 1, &cfg).is_err());
        assert!(extract_direction(&[1.0, 2.0], &[1.0], 1, 1, 1, &cfg).is_err());
        // Collinear with harmless mean under biproject -> rejected.
        assert!(extract_direction(&[2.0, 0.0], &[1.0, 0.0], 1, 1, 2, &cfg).is_err());
    }

    #[test]
    fn t0_determinism_and_hex_golden() {
        let harmless = [1.25, -0.75, 0.5, 0.25, 0.75, -0.25, 1.0, -0.5];
        let harmful = [2.0, 1.5, -0.25, 1.75, 1.5, 2.25, 0.25, 1.25];
        let cfg = DirectionConfig { method: DirectionMethod::DiffInMeans, biproject: true };
        let a = extract_direction(&harmful, &harmless, 2, 2, 4, &cfg).unwrap();
        let b = extract_direction(&harmful, &harmless, 2, 2, 4, &cfg).unwrap();
        let dir_bits: Vec<u64> = a.dir.iter().map(|x| x.to_bits()).collect();
        assert_eq!(dir_bits, b.dir.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        // Independently verified IEEE-754 f64 hex goldens (T0 cross-machine bit-identity).
        assert_eq!(
            dir_bits,
            vec![0x3fde_b46b_69b8_a36f, 0x3fe6_4e6f_0d94_ccfa, 0xbfb6_5d57_f2e1_6340, 0x3fe0_d1ef_7a66_4f6f]
        );
        assert_eq!(a.raw_norm.to_bits(), 0x4008_8922_de32_4cbe);
        assert_eq!(a.harmless_cosine.to_bits(), 0xbfd2_9190_c889_b66c);
        assert_eq!(a.cohens_d.to_bits(), 0x4039_2647_89d0_9af4);
    }
}
