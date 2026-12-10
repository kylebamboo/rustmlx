//! GGUF block quantisation (llama.cpp formats Q8_0, Q4_K and Q6_K): the spec of `gguf.metal`.
//!
//! See docs/FP_CONTRACT.md, "GGUF quantisation". Raw GGUF blocks are repacked exactly (bits
//! moved, no arithmetic) into aligned planes, and dequantised in f32 with `ops`:
//!
//!   Q8_0: w = R(mul(d, q))
//!   Q4_K: d1 = mul(d, sc); m1 = mul(dmin, m); w = R(sub(mul(d1, q), m1))
//!   Q6_K: w = R(mul(mul(d, sc), q - 32))
//!
//! with d, dmin widened exactly from f16, q/sc/m (and the integer q - 32) converted exactly,
//! and R = one store in the output dtype. Every product is exact in f32; Q4_K's `sub` is the
//! only f32 rounding.

use crate::dtype::Dtype;
use crate::fp::f16_to_f32;
use crate::ops::{mul, sub};

/// A GGUF block-quantisation format.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum GgufFormat {
    /// 32 weights per 34-byte block: f16 `d`, 32 x int8 `qs`; w = d * q.
    Q8_0,
    /// 256 weights per 144-byte super-block: f16 `d`, f16 `dmin`, 12 bytes of 6-bit
    /// scales/mins for 8 sub-blocks of 32, 128 bytes of 4-bit quants; w = d*sc*q - dmin*m.
    Q4K,
    /// 256 weights per 210-byte super-block: `ql[128]` (low 4 bits), `qh[64]` (high 2 bits),
    /// 16 int8 scales (one per 16 weights), f16 `d`; w = d * sc * (q - 32), q 6-bit.
    Q6K,
}

impl GgufFormat {
    /// Weights per block.
    pub const fn block_elems(self) -> usize {
        match self {
            GgufFormat::Q8_0 => 32,
            GgufFormat::Q4K | GgufFormat::Q6K => 256,
        }
    }

    /// Bytes per block.
    pub const fn block_bytes(self) -> usize {
        match self {
            GgufFormat::Q8_0 => 34,
            GgufFormat::Q4K => 144,
            GgufFormat::Q6K => 210,
        }
    }

    /// Weights per packed `qs` u32 word.
    pub const fn per_word(self) -> usize {
        match self {
            GgufFormat::Q8_0 => 4,
            GgufFormat::Q4K | GgufFormat::Q6K => 8,
        }
    }

    /// Elements of the metadata plane per row of K weights (f16 `d` for Q8_0; u32 header
    /// words for Q4_K; u32 `d`, scale and `qh` words for Q6_K).
    pub const fn meta_per_row(self, k: usize) -> usize {
        match self {
            GgufFormat::Q8_0 => k / 32,
            GgufFormat::Q4K => 4 * (k / 256),
            GgufFormat::Q6K => Q6K_META * (k / 256),
        }
    }

    /// Dtype of the metadata plane.
    pub const fn meta_dtype(self) -> Dtype {
        match self {
            GgufFormat::Q8_0 => Dtype::F16,
            GgufFormat::Q4K | GgufFormat::Q6K => Dtype::U32,
        }
    }

    /// Short name used in kernel names.
    pub const fn name(self) -> &'static str {
        match self {
            GgufFormat::Q8_0 => "q8_0",
            GgufFormat::Q4K => "q4_k",
            GgufFormat::Q6K => "q6_k",
        }
    }

    /// GGUF `ggml_type` id (Q8_0 = 8, Q4_K = 12, Q6_K = 14).
    pub const fn ggml_type(self) -> u32 {
        match self {
            GgufFormat::Q8_0 => 8,
            GgufFormat::Q4K => 12,
            GgufFormat::Q6K => 14,
        }
    }

    /// Validate K and return the raw byte length of `n` rows.
    pub fn raw_len(self, n: usize, k: usize) -> Result<usize, String> {
        if k == 0 || !k.is_multiple_of(self.block_elems()) {
            return Err(format!("{}: K = {k} must be a positive multiple of {}", self.name(), self.block_elems()));
        }
        n.checked_mul(k / self.block_elems())
            .and_then(|b| b.checked_mul(self.block_bytes()))
            .ok_or_else(|| format!("{}: [{n}, {k}] overflows", self.name()))
    }
}

/// u32 words of Q6_K metadata per super-block: `d` (zero-extended), 4 words of int8 scales
/// (LE), 16 words of high 2-bit pairs (element k at bits 2(k mod 16) of word k/16).
pub const Q6K_META: usize = 21;

/// Aligned planes of one quantised matrix [n, k]: `qs` u32 words [n, k / per_word] and
/// `meta` [n, meta_per_row(k)] (f16 bits zero-extended for Q8_0, u32 words for Q4_K/Q6_K).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Planes {
    pub qs: Vec<u32>,
    pub meta: Vec<u32>,
}

#[inline]
fn le32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

/// Repack raw GGUF blocks (`n` rows of `k` weights, rows back to back) into [`Planes`].
/// Exact: moves bits only. Errors on an invalid K or a length mismatch.
pub fn repack(fmt: GgufFormat, raw: &[u8], n: usize, k: usize) -> Result<Planes, String> {
    let len = fmt.raw_len(n, k)?;
    if raw.len() != len {
        return Err(format!("{}: {} bytes for [{n}, {k}], expected {len}", fmt.name(), raw.len()));
    }
    let blocks = n * (k / fmt.block_elems());
    let bb = fmt.block_bytes();
    let mut qs = Vec::with_capacity(n * k / fmt.per_word());
    let mut meta = Vec::with_capacity(n * fmt.meta_per_row(k));
    match fmt {
        GgufFormat::Q8_0 => {
            for b in 0..blocks {
                let blk = &raw[b * bb..(b + 1) * bb];
                meta.push(u16::from_le_bytes([blk[0], blk[1]]) as u32);
                qs.extend((0..8).map(|w| le32(&blk[2 + 4 * w..])));
            }
        }
        GgufFormat::Q4K => {
            for b in 0..blocks {
                let blk = &raw[b * bb..(b + 1) * bb];
                meta.extend((0..4).map(|w| le32(&blk[4 * w..])));
                let q = &blk[16..];
                let mut words = [0u32; 32];
                for c in 0..4 {
                    for l in 0..32 {
                        let byte = q[32 * c + l] as u32;
                        let (lo, hi) = (64 * c + l, 64 * c + 32 + l);
                        words[lo / 8] |= (byte & 0xf) << (4 * (lo % 8));
                        words[hi / 8] |= (byte >> 4) << (4 * (hi % 8));
                    }
                }
                qs.extend(words);
            }
        }
        GgufFormat::Q6K => {
            for b in 0..blocks {
                let blk = &raw[b * bb..(b + 1) * bb];
                let (ql, qh, sc) = (&blk[..128], &blk[128..192], &blk[192..208]);
                let mut lo = [0u32; 32];
                let mut hi = [0u32; 16];
                // element 128h + 32t + l: ql[64h + 32(t & 1) + l] (low nibble for t < 2, high
                // for t >= 2), high bits (qh[32h + l] >> 2t) & 3
                for h in 0..2 {
                    for t in 0..4 {
                        for l in 0..32 {
                            let e = 128 * h + 32 * t + l;
                            let q4 = (ql[64 * h + 32 * (t & 1) + l] as u32 >> (4 * (t / 2))) & 0xf;
                            let q2 = (qh[32 * h + l] as u32 >> (2 * t)) & 3;
                            lo[e / 8] |= q4 << (4 * (e % 8));
                            hi[e / 16] |= q2 << (2 * (e % 16));
                        }
                    }
                }
                meta.push(u16::from_le_bytes([blk[208], blk[209]]) as u32);
                meta.extend((0..4).map(|w| le32(&sc[4 * w..])));
                meta.extend(hi);
                qs.extend(lo);
            }
        }
    }
    Ok(Planes { qs, meta })
}

/// llama.cpp `get_scale_min_k4`: the 6-bit (scale, min) of sub-block `j` (0..8) from the
/// 12 packed scale bytes.
#[inline]
pub fn scale_min_k4(j: usize, s: &[u8; 12]) -> (u32, u32) {
    if j < 4 {
        ((s[j] & 63) as u32, (s[j + 4] & 63) as u32)
    } else {
        (((s[j + 4] & 0xf) | ((s[j - 4] >> 6) << 4)) as u32, ((s[j + 4] >> 4) | ((s[j] >> 6) << 4)) as u32)
    }
}

/// Dequantised w[n, kk] of a [.., k_total] matrix in f32, before the output rounding R.
#[inline]
pub fn dequant_f32(fmt: GgufFormat, p: &Planes, k_total: usize, n: usize, kk: usize) -> f32 {
    let word = p.qs[n * (k_total / fmt.per_word()) + kk / fmt.per_word()];
    let e = (kk % fmt.per_word()) as u32;
    match fmt {
        GgufFormat::Q8_0 => {
            let d = f16_to_f32(p.meta[n * (k_total / 32) + kk / 32] as u16);
            let q = ((word >> (8 * e)) as u8 as i8) as f32; // exact
            mul(d, q)
        }
        GgufFormat::Q4K => {
            let h = n * fmt.meta_per_row(k_total) + 4 * (kk / 256);
            let hdr = &p.meta[h..h + 4];
            let d = f16_to_f32(hdr[0] as u16);
            let dmin = f16_to_f32((hdr[0] >> 16) as u16);
            let mut s = [0u8; 12];
            for (i, b) in s.iter_mut().enumerate() {
                *b = (hdr[1 + i / 4] >> (8 * (i % 4))) as u8;
            }
            let (sc, m) = scale_min_k4((kk % 256) / 32, &s);
            let q = ((word >> (4 * e)) & 0xf) as f32; // exact
            let d1 = mul(d, sc as f32);
            let m1 = mul(dmin, m as f32);
            sub(mul(d1, q), m1)
        }
        GgufFormat::Q6K => {
            let h = n * fmt.meta_per_row(k_total) + Q6K_META * (kk / 256);
            let s = (kk % 256) / 16;
            let d = f16_to_f32(p.meta[h] as u16);
            let sc = ((p.meta[h + 1 + s / 4] >> (8 * (s % 4))) as u8 as i8) as f32; // exact
            let hi = (p.meta[h + 5 + s] >> (2 * (kk % 16))) & 3;
            let q = ((word >> (4 * e)) & 0xf) | (hi << 4);
            mul(mul(d, sc), (q as i32 - 32) as f32) // q - 32 exact in integers and in f32
        }
    }
}

/// The spec: w[n, kk] = R(dequant) in `dt`, returned as its (exact) f32 value.
#[inline]
pub fn dequant_at(fmt: GgufFormat, dt: Dtype, p: &Planes, k_total: usize, n: usize, kk: usize) -> f32 {
    dt.load(dt.store(dequant_f32(fmt, p, k_total, n, kk)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_0_known_block() {
        // d = 0.5 (0x3800), q = -128, -1, 0, 1, 127, then 2, 3, ...
        let mut raw = vec![0x00, 0x38];
        let q: Vec<i8> = [-128i8, -1, 0, 1, 127].into_iter().chain(2..29).collect();
        raw.extend(q.iter().map(|&v| v as u8));
        let p = repack(GgufFormat::Q8_0, &raw, 1, 32).unwrap();
        let w: Vec<f32> = (0..32).map(|k| dequant_at(GgufFormat::Q8_0, Dtype::F32, &p, 32, 0, k)).collect();
        assert_eq!(&w[..5], &[-64.0, -0.5, 0.0, 0.5, 63.5]);
        assert_eq!(w[31], 14.0);
        assert!(repack(GgufFormat::Q8_0, &raw[..33], 1, 32).is_err());
        assert!(repack(GgufFormat::Q8_0, &raw, 1, 16).is_err());
    }

    #[test]
    fn q4_k_known_block() {
        // d = 1, dmin = 0.25; sub-block j has sc = j + 1, m = 2j (j < 4 direct; j >= 4 split)
        let mut s = [0u8; 12];
        for j in 0..8u8 {
            let (sc, m) = (j + 1, 2 * j + 40); // m >= 16 exercises the high bits for j >= 4
            if j < 4 {
                s[j as usize] = sc;
                s[j as usize + 4] = m;
            } else {
                s[j as usize + 4] = (sc & 0xf) | ((m & 0xf) << 4);
                s[j as usize - 4] |= (sc >> 4) << 6;
                s[j as usize] |= (m >> 4) << 6;
            }
        }
        for j in 0..8 {
            assert_eq!(scale_min_k4(j, &s), (j as u32 + 1, 2 * j as u32 + 40), "j {j}");
        }
        let mut raw = vec![0x00, 0x3c, 0x00, 0x34];
        raw.extend(s);
        // element e has q = e % 16
        let mut qs = [0u8; 128];
        for c in 0..4 {
            for l in 0..32 {
                qs[32 * c + l] = ((64 * c + l) % 16) as u8 | ((((64 * c + 32 + l) % 16) as u8) << 4);
            }
        }
        raw.extend(qs);
        let p = repack(GgufFormat::Q4K, &raw, 1, 256).unwrap();
        for e in 0..256 {
            let j = e / 32;
            let want = (j as f32 + 1.0) * (e % 16) as f32 - 0.25 * (2.0 * j as f32 + 40.0); // exact here
            assert_eq!(dequant_at(GgufFormat::Q4K, Dtype::F32, &p, 256, 0, e), want, "e {e}");
        }
    }

    /// Raw Q6_K block whose element e has the 6-bit q(e) (llama.cpp's byte layout, built
    /// element by element), scales `sc`, f16 bits `d`.
    fn q6k_block(q: impl Fn(usize) -> u8, sc: [i8; 16], d: u16) -> Vec<u8> {
        let (mut ql, mut qh) = ([0u8; 128], [0u8; 64]);
        for e in 0..256 {
            let (h, t, l) = (e / 128, (e % 128) / 32, e % 32);
            let v = q(e);
            ql[64 * h + 32 * (t & 1) + l] |= (v & 0xf) << (4 * (t / 2));
            qh[32 * h + l] |= (v >> 4) << (2 * t);
        }
        let mut raw = ql.to_vec();
        raw.extend(qh);
        raw.extend(sc.map(|s| s as u8));
        raw.extend(d.to_le_bytes());
        raw
    }

    #[test]
    fn q6_k_known_block() {
        // d = 0.5; sub-block s has scale [-128, 127, -1, 1, 0, 5, 6, ..., 15][s]; element e has
        // q = e % 64 (so q - 32 covers -32..31 in every sub-block pair)
        let mut sc = [0i8; 16];
        for (s, v) in sc.iter_mut().enumerate() {
            *v = [-128, 127, -1, 1, 0][s.min(4)] + if s >= 5 { s as i8 } else { 0 };
        }
        let raw = q6k_block(|e| (e % 64) as u8, sc, 0x3800);
        assert_eq!(raw.len(), 210);
        let p = repack(GgufFormat::Q6K, &raw, 1, 256).unwrap();
        assert_eq!((p.qs.len(), p.meta.len()), (32, Q6K_META));
        for e in 0..256 {
            let want = 0.5 * sc[e / 16] as f32 * ((e % 64) as f32 - 32.0); // exact here
            assert_eq!(dequant_at(GgufFormat::Q6K, Dtype::F32, &p, 256, 0, e), want, "e {e}");
        }
        // hand-worked: e = 0 (q 0, sc -128): 0.5 * -128 * -32 = 2048; e = 31 (q 31, sc 127):
        // 0.5 * 127 * -1; e = 47 (q 47, sc -1): 0.5 * -1 * 15
        let w = |e| dequant_at(GgufFormat::Q6K, Dtype::F32, &p, 256, 0, e);
        assert_eq!((w(0), w(31), w(47)), (2048.0, -63.5, -7.5));
        // second row and the second 128-half of the block: q = 63 everywhere, d = -2
        let mut two = raw.clone();
        two.extend(q6k_block(|_| 63, [3; 16], 0xc000));
        let p = repack(GgufFormat::Q6K, &two, 2, 256).unwrap();
        for e in [0, 127, 128, 200, 255] {
            assert_eq!(dequant_at(GgufFormat::Q6K, Dtype::F32, &p, 256, 1, e), -2.0 * 3.0 * 31.0, "e {e}");
        }
        assert!(repack(GgufFormat::Q6K, &raw[..209], 1, 256).is_err());
        assert!(repack(GgufFormat::Q6K, &raw, 1, 128).is_err());
    }
}
