//! Counter-based random numbers (docs/FP_CONTRACT.md "Sampling"): the spec of `random.metal`.
//!
//! Philox-4x32-10 (Salmon, Moraes, Dror, Shaw, "Parallel random numbers: as easy as 1, 2, 3",
//! SC'11; the Random123 library). Integer-only, so it is exact on every stream. There is no
//! state: every function takes the key (and counter) explicitly.

const M0: u32 = 0xD251_1F53;
const M1: u32 = 0xCD9E_8D57;
const W0: u32 = 0x9E37_79B9;
const W1: u32 = 0xBB67_AE85;

/// Counter word 3 of each domain: `bits`, `split`, `fold_in` never share a counter.
pub const DOMAIN_BITS: u32 = 0;
pub const DOMAIN_SPLIT: u32 = 1;
pub const DOMAIN_FOLD: u32 = 2;

#[inline]
fn mulhilo(a: u32, b: u32) -> (u32, u32) {
    let p = a as u64 * b as u64;
    ((p >> 32) as u32, p as u32)
}

/// Philox-4x32 with `rounds` rounds (the key is bumped between rounds).
#[inline]
pub fn philox4x32_r(rounds: u32, ctr: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    let (mut c, mut k) = (ctr, key);
    for r in 0..rounds {
        if r > 0 {
            k = [k[0].wrapping_add(W0), k[1].wrapping_add(W1)];
        }
        let (hi0, lo0) = mulhilo(M0, c[0]);
        let (hi1, lo1) = mulhilo(M1, c[2]);
        c = [hi1 ^ c[1] ^ k[0], lo1, hi0 ^ c[3] ^ k[1], lo0];
    }
    c
}

/// Philox-4x32-10.
#[inline]
pub fn philox4x32(ctr: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    philox4x32_r(10, ctr, key)
}

/// Key from a seed: (low 32 bits, high 32 bits).
pub fn key_from_seed(seed: u64) -> [u32; 2] {
    [seed as u32, (seed >> 32) as u32]
}

/// Subkey `i` of `split`: words 0, 1 of philox(key, (i, 0, 0, DOMAIN_SPLIT)).
pub fn split_key(key: [u32; 2], i: u32) -> [u32; 2] {
    let o = philox4x32([i, 0, 0, DOMAIN_SPLIT], key);
    [o[0], o[1]]
}

/// `fold_in`: words 0, 1 of philox(key, (d, 0, 0, DOMAIN_FOLD)).
pub fn fold_in(key: [u32; 2], d: u32) -> [u32; 2] {
    let o = philox4x32([d, 0, 0, DOMAIN_FOLD], key);
    [o[0], o[1]]
}

/// `n` random words: element i = word (i mod 4) of philox(key, (i div 4, 0, 0, 0)).
pub fn bits(key: [u32; 2], n: usize) -> Vec<u32> {
    (0..n).map(|i| philox4x32([(i / 4) as u32, 0, 0, DOMAIN_BITS], key)[i % 4]).collect()
}

/// u = (2*(b >> 9) + 1) * 2^-24: the top 23 bits, open interval (0, 1), exact.
#[inline]
pub fn uniform_from_bits(b: u32) -> f32 {
    crate::ops::mul((2 * (b >> 9) + 1) as f32, f32::from_bits(0x3380_0000)) // 2^-24
}

/// g = -log(-log(u)) with the owned log and sign-bit negation.
#[inline]
pub fn gumbel_from_uniform(u: f32) -> f32 {
    let neg = |x: f32| f32::from_bits(x.to_bits() ^ 0x8000_0000);
    neg(crate::math::log_f32(neg(crate::math::log_f32(u))))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Known-answer vectors from Random123 `tests/kat_vectors` (philox4x32, 7 and 10 rounds):
    /// counter, key -> output.
    #[test]
    fn random123_known_answers() {
        type Kat = (u32, [u32; 4], [u32; 2], [u32; 4]);
        let kat: [Kat; 6] = [
            (7, [0, 0, 0, 0], [0, 0], [0x5f6fb709, 0x0d893f64, 0x4f121f81, 0x4f730a48]),
            (7, [u32::MAX; 4], [u32::MAX; 2], [0x5207ddc2, 0x45165e59, 0x4d8ee751, 0x8c52f662]),
            (7, [0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344], [0xa4093822, 0x299f31d0], [0x4dfccaba, 0x190a87f0, 0xc47362ba, 0xb6b5242a]),
            (10, [0, 0, 0, 0], [0, 0], [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]),
            (10, [u32::MAX; 4], [u32::MAX; 2], [0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd]),
            (10, [0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344], [0xa4093822, 0x299f31d0], [0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1]),
        ];
        for (r, c, k, want) in kat {
            assert_eq!(philox4x32_r(r, c, k), want, "philox4x32-{r} {c:x?} {k:x?}");
        }
    }

    #[test]
    fn uniform_and_gumbel_ranges() {
        let ulp = f32::from_bits(0x3380_0000);
        assert_eq!(uniform_from_bits(0), ulp);
        assert_eq!(uniform_from_bits(u32::MAX), 1.0 - ulp);
        assert_eq!(uniform_from_bits(0x8000_0000), 0.5 + ulp);
        // every one of the 2^23 values of u gives a finite Gumbel draw
        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
        for k in 0..1u32 << 23 {
            let g = gumbel_from_uniform(uniform_from_bits(k << 9));
            assert!(g.is_finite(), "gumbel({k}) = {g}");
            lo = lo.min(g);
            hi = hi.max(g);
        }
        assert!(lo > -2.9 && hi < 16.7, "gumbel range [{lo}, {hi}]");
    }

    #[test]
    fn keys_are_domain_separated() {
        let k = key_from_seed(0x1234_5678_9abc_def0);
        assert_eq!(k, [0x9abc_def0, 0x1234_5678]);
        let b = bits(k, 4);
        assert_ne!([b[0], b[1]], split_key(k, 0));
        assert_ne!(split_key(k, 0), fold_in(k, 0));
        assert_ne!(split_key(k, 0), split_key(k, 1));
    }
}
