//! GGUF `MXFP4` encoder: the GGUF reference `quantize_row_mxfp4_ref` (`quantize_mxfp4` ignores
//! importance weights). Per 32-value block: `e = floor(log2(amax)) - 2 + 127` (0 for an all-zero
//! block), `d = e8m0_half(e)`, and each value takes the first `kvalues_mxfp4` index minimising
//! `|kv * d - x|`.
//!
//! `floor(log2f(amax))` is the reference's libm call; here it is the f64 `log2` rounded to f32
//! (a correctly rounded `log2f`), which rounds up to the next integer exactly where the
//! reference's does (amax within 2^-25 relative of a power of two below it).

use super::prepare;
use crate::gguf::{e8m0_to_f32_half_bits, GgufFormat, KVALUES_MXFP4};
use crate::ops::ieee::{mul, sub};

/// GGUF reference `best_index_mxfp4(x, d)`: first index with the smallest `|kv * d - x|`.
pub(super) fn best_index_mxfp4(x: f32, d: f32) -> u8 {
    let err = |i: usize| sub(mul(KVALUES_MXFP4[i] as f32, d), x).abs();
    let mut best = 0usize;
    let mut best_err = err(0);
    for i in 1..16 {
        let e = err(i);
        if e < best_err {
            best = i;
            best_err = e;
        }
    }
    best as u8
}

/// The E8M0 shared exponent of a block with absolute maximum `amax` (finite, DAZ-flushed).
fn shared_exponent(amax: f32) -> u8 {
    if amax <= 0.0 {
        return 0;
    }
    let fl = ((amax as f64).log2() as f32).floor() as i32; // amax >= 2^-126: fl in [-126, 128]
    (fl - 2 + 127).clamp(0, 255) as u8
}

/// `MXFP4` blocks of `row`: 17 bytes per 32 values (`e`, `qs[16]`). `weights` are ignored, as
/// the GGUF reference's `quantize_mxfp4` ignores them.
pub fn quantize_mxfp4(row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    let fmt = GgufFormat::MXFP4;
    let _ = super::prepare_weights(fmt, row, weights)?;
    let x = prepare(fmt, row)?;
    let mut out = Vec::with_capacity(x.len() / 32 * 17);
    for blk in x.as_chunks::<32>().0 {
        let amax = blk.iter().fold(0.0f32, |m, &v| if m < v.abs() { v.abs() } else { m });
        let e = shared_exponent(amax);
        let d = f32::from_bits(e8m0_to_f32_half_bits(e));
        out.push(e);
        out.extend((0..16).map(|j| best_index_mxfp4(blk[j], d) | (best_index_mxfp4(blk[j + 16], d) << 4)));
    }
    Ok(out)
}
