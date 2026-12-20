//! Q1_0 (ggml_type 41), Q2_0 (42) and PTQ1_0 (143): 1-bit, 2-bit and ternary formats with one f16 `d`
//! per 128 / 64 / 128 weights, repacked like TQ1_0 / TQ2_0 into 2-bit codes `c` in element order
//! (16 per word) with `w = R(mul(c - 1, d))`.
//!
//! - Q1_0 (18 B / 128): `d`, `qs[16]`, element j is bit j % 8 of byte j / 8, `w = +d` for a set bit
//!   and `-d` otherwise: code 2 and 0.
//! - Q2_0 (18 B / 64): `d`, `qs[16]`, element j is bits 2(j % 4) of byte j / 4; `q - 1` in {-1, 0, 1, 2}.
//! - PTQ1_0 (28 B / 128): `qs[24]` (five base-3 digits per byte), `qh[2]` (four digits per byte), `d`;
//!   the digit order is the TQ1_0 one with 16- then 8-byte stages (`ptq1_0_stages`), the digit of a
//!   byte `b` at power `n` being `((b * 3^n mod 256) * 3) >> 8`.

use super::le16;

/// A block's f16 `d` bits after the 2-bit codes are written to `out` (`out` is zero-filled first).
pub(super) fn repack_q1_0(blk: &[u8], out: &mut [u32]) -> u32 {
    out[..8].fill(0);
    for e in 0..128 {
        let bit = (blk[2 + e / 8] >> (e % 8)) & 1;
        out[e / 16] |= (bit as u32 * 2) << (2 * (e % 16));
    }
    le16(blk)
}

pub(super) fn repack_q2_0(blk: &[u8], out: &mut [u32]) -> u32 {
    for (w, o) in out[..4].iter_mut().enumerate() {
        *o = u32::from_le_bytes([blk[2 + 4 * w], blk[3 + 4 * w], blk[4 + 4 * w], blk[5 + 4 * w]]);
    }
    le16(blk)
}

pub(super) fn repack_ptq1_0(blk: &[u8], out: &mut [u32]) -> u32 {
    const POW3: [u8; 5] = [1, 3, 9, 27, 81];
    let digit = |b: u8, n: usize| ((b.wrapping_mul(POW3[n]) as u16 * 3) >> 8) as u32;
    out[..8].fill(0);
    let mut put = |e: usize, c: u32| out[e / 16] |= c << (2 * (e % 16));
    for n in 0..5 {
        for (m, &b) in blk[..16].iter().enumerate() {
            put(16 * n + m, digit(b, n));
        }
        for (m, &b) in blk[16..24].iter().enumerate() {
            put(80 + 8 * n + m, digit(b, n));
        }
    }
    for n in 0..4 {
        for (h, &b) in blk[24..26].iter().enumerate() {
            put(120 + 2 * n + h, digit(b, n));
        }
    }
    le16(&blk[26..])
}
