//! Mixture-of-experts routing selection: the spec of `moe_topk` in moe.metal
//! (docs/FP_CONTRACT.md "Mixture of experts").

use crate::sort::sort_key;

/// The descending-order key: `sort_key(-x)` with `-x` a sign-bit flip (NaN stays NaN, so
/// it sorts after every number). Ascending in this key = descending in value.
#[inline]
pub fn desc_key(x: f32) -> u32 {
    sort_key(f32::from_bits(x.to_bits() ^ 0x8000_0000))
}

/// Whether entry `a` (key, index) comes before entry `b` in the selection order: smaller
/// descending key first, ties to the lower index.
#[inline]
pub fn before(ka: u32, a: usize, kb: u32, b: usize) -> bool {
    ka < kb || (ka == kb && a < b)
}

/// The `k` entries of `x` first in the selection order (larger first, flushed, -0 == +0,
/// ties to the lower index, NaN last), as indices in ascending order. Requires k <= len.
pub fn top_k_row(x: &[f32], k: usize) -> Vec<u32> {
    let keys: Vec<u32> = x.iter().map(|&v| desc_key(v)).collect();
    // rank of e = how many entries come before it (a counting definition: no sort needed)
    (0..x.len()).filter(|&e| (0..x.len()).filter(|&j| before(keys[j], j, keys[e], e)).count() < k).map(|e| e as u32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_order_and_ties() {
        assert_eq!(top_k_row(&[0.1, 0.5, 0.2, 0.5], 2), vec![1, 3]);
        assert_eq!(top_k_row(&[0.3, 0.3, 0.3, 0.3], 2), vec![0, 1], "ties: lower index");
        assert_eq!(top_k_row(&[-0.0, 0.0, f32::from_bits(1)], 1), vec![0], "-0, +0 and subnormals tie");
        assert_eq!(top_k_row(&[f32::NAN, 1.0, f32::NAN, 2.0], 3), vec![0, 1, 3], "NaN after numbers");
        assert_eq!(top_k_row(&[f32::NAN; 4], 2), vec![0, 1]);
        assert_eq!(top_k_row(&[f32::NEG_INFINITY, -1.0, f32::INFINITY], 2), vec![1, 2]);
        // agrees with the first k of the stable descending argsort, as a set
        let x: Vec<f32> = (0..64).map(|i| ((i * 37) % 11) as f32).collect();
        let neg: Vec<f32> = x.iter().map(|v| f32::from_bits(v.to_bits() ^ 0x8000_0000)).collect();
        let mut first: Vec<u32> = crate::sort::argsort_row(&neg)[..9].to_vec();
        first.sort_unstable();
        assert_eq!(top_k_row(&x, 9), first);
    }
}
