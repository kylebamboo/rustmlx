//! Sort order and prefix sums (docs/FP_CONTRACT.md "Sampling"): the spec of `sort.metal`.

use crate::fp::flush;

/// The u32 total-order key of a float: subnormals flushed, -0 == +0, every NaN after +inf
/// (all NaNs equal); a negative value maps to `!bits`, a non-negative one to `bits | 2^31`.
#[inline]
pub fn sort_key(x: f32) -> u32 {
    if x.is_nan() {
        return u32::MAX;
    }
    let b = flush(x).to_bits();
    if b & 0x7fff_ffff == 0 {
        0x8000_0000
    } else if b & 0x8000_0000 != 0 {
        !b
    } else {
        b | 0x8000_0000
    }
}

/// Stable ascending argsort of a row by `sort_key`, ties to the lower index.
pub fn argsort_row(x: &[f32]) -> Vec<u32> {
    let mut idx: Vec<u32> = (0..x.len() as u32).collect();
    idx.sort_by_key(|&i| ((sort_key(x[i as usize]) as u64) << 32) | i as u64);
    idx
}

/// The inverse of a permutation `order` of 0..n: ranks[order[j]] = j.
pub fn invert_permutation(order: &[u32]) -> Vec<u32> {
    let mut r = vec![0u32; order.len()];
    for (j, &o) in order.iter().enumerate() {
        if let Some(slot) = r.get_mut(o as usize) {
            *slot = j as u32;
        }
    }
    r
}

/// Sequential prefix sums: acc = +0; acc = ops::add(acc, x_j); y_j = acc (f32, unrounded).
pub fn cumsum_row(x: &[f32]) -> Vec<f32> {
    let mut acc = 0.0f32;
    x.iter()
        .map(|&v| {
            acc = crate::ops::add(acc, v);
            acc
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_order() {
        let order = [f32::NEG_INFINITY, -3.0e38, -1.0, -f32::MIN_POSITIVE, 0.0, f32::MIN_POSITIVE, 1.0, 3.0e38, f32::INFINITY, f32::NAN];
        for w in order.windows(2) {
            assert!(sort_key(w[0]) < sort_key(w[1]), "{} !< {}", w[0], w[1]);
        }
        for z in [-0.0f32, f32::from_bits(1), f32::from_bits(0x8000_0001)] {
            assert_eq!(sort_key(z), sort_key(0.0));
        }
        assert_eq!(sort_key(f32::from_bits(0xffc0_0001)), sort_key(f32::NAN));
        assert_eq!(argsort_row(&[2.0, f32::NAN, -0.0, 0.0, 2.0, -1.0]), vec![5, 2, 3, 0, 4, 1]);
        assert_eq!(invert_permutation(&[2, 0, 1]), vec![1, 2, 0]);
        assert_eq!(cumsum_row(&[-0.0, 1.0, f32::INFINITY])[0].to_bits(), 0);
    }
}
