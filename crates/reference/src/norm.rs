//! Row-wise softmax and normalisations: the spec of `norm.metal`. All arithmetic through
//! `ops`; every sum uses the fixed tree of `reduce`. Inputs are already-loaded f32 values;
//! outputs are f32 values to be stored with `Dtype::store` (one rounding per element).

use crate::math::exp_f32;
use crate::ops::{add, div, mul, rsqrt, sub};
use crate::reduce::{max_row_f32, tree};

/// softmax(x)_i = e_i / s with m = max(x) (flushed, fixed tree), e_i = exp(x_i - m),
/// s = tree-sum of e. If m is ±inf or NaN the row becomes NaN (inf - inf), like NumPy.
pub fn softmax_row(x: &[f32]) -> Vec<f32> {
    let m = max_row_f32(x);
    let e: Vec<f32> = x.iter().map(|&v| exp_f32(sub(v, m))).collect();
    let s = tree(&e, 0.0, add);
    e.iter().map(|&v| div(v, s)).collect()
}

/// RMSNorm: y_i = (x_i * r) * w_i with r = rsqrt(sum(x_i * x_i) / n + eps).
pub fn rms_norm_row(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let sq: Vec<f32> = x.iter().map(|&v| mul(v, v)).collect();
    let ms = div(tree(&sq, 0.0, add), x.len() as f32);
    let r = rsqrt(add(ms, eps));
    x.iter().zip(w).map(|(&v, &g)| mul(mul(v, r), g)).collect()
}

/// LayerNorm (two-pass): mu = sum(x) / n; var = sum((x - mu)^2) / n;
/// y_i = ((x_i - mu) * r) * w_i + b_i with r = rsqrt(var + eps).
pub fn layer_norm_row(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len() as f32;
    let mu = div(tree(x, 0.0, add), n);
    let sq: Vec<f32> = x
        .iter()
        .map(|&v| {
            let d = sub(v, mu);
            mul(d, d)
        })
        .collect();
    let var = div(tree(&sq, 0.0, add), n);
    let r = rsqrt(add(var, eps));
    x.iter().zip(w).zip(b).map(|((&v, &g), &bb)| add(mul(mul(sub(v, mu), r), g), bb)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_sums_to_about_one_and_handles_specials() {
        let y = softmax_row(&[1.0, 2.0, 3.0, 4.0]);
        let s: f32 = y.iter().sum();
        assert!((s - 1.0).abs() < 1e-6);
        assert!(y.windows(2).all(|p| p[0] < p[1]));
        assert!(softmax_row(&[f32::NEG_INFINITY; 3]).iter().all(|v| v.is_nan()));
        let big = softmax_row(&[1e30, 0.0]);
        assert_eq!(big, vec![1.0, 0.0]);
    }

    #[test]
    fn norms_have_unit_scale() {
        let x = [1.0, -2.0, 3.0, -4.0];
        let y = rms_norm_row(&x, &[1.0; 4], 0.0);
        let ms: f32 = y.iter().map(|v| v * v).sum::<f32>() / 4.0;
        assert!((ms - 1.0).abs() < 1e-6);
        let z = layer_norm_row(&x, &[1.0; 4], &[0.0; 4], 0.0);
        assert!(z.iter().sum::<f32>().abs() < 1e-6);
    }
}
