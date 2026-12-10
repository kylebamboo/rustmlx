//! xoshiro256** — tiny dependency-free PRNG for tests and fuzzing.

pub struct Rng([u64; 4]);

impl Rng {
    pub fn new(seed: u64) -> Self {
        // splitmix64 to expand the seed
        let mut z = seed;
        let mut next = || {
            z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            x ^ (x >> 31)
        };
        Rng([next(), next(), next(), next()])
    }

    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.0;
        let result = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        result
    }

    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    /// Uniform in [lo, hi). (f32 rounding of `lo + (hi-lo)*u` can hit `hi`; clamp it out.)
    pub fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        // u = k * 2^-24 for a 24-bit integer k: exact. Arithmetic goes through ops (crate rule).
        let u = crate::ops::mul((self.next_u32() >> 8) as f32, f32::from_bits(0x3380_0000));
        let v = crate::ops::add(lo, crate::ops::mul(crate::ops::sub(hi, lo), u));
        if v >= hi { hi.next_down().max(lo) } else { v }
    }

    /// Arbitrary bit pattern (includes NaN/inf/subnormals).
    pub fn any_f32(&mut self) -> f32 {
        f32::from_bits(self.next_u32())
    }
}
