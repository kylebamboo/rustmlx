//! WebP decoding to packed RGB8: the RIFF container, lossless (VP8L) and lossy (VP8) bitstreams.
//!
//! Alpha is dropped, as for every other format here (docs/VISION.md §2): an `ALPH` chunk is
//! skipped and the alpha of a lossless image is ignored. Animated files are refused. Lossless
//! output is exact by construction; lossy output is libwebp's (default fancy upsampling).

mod vp8;
mod vp8_bool;
mod vp8_dsp;
mod vp8_rgb;
mod vp8_tables;
mod vp8l;
mod vp8l_huff;
mod vp8l_xform;

use super::{bad, check_dims, RgbImage};
use crate::{Error, Result};

/// Which bitstream carries the picture, and where it is.
struct Parsed<'a> {
    lossless: bool,
    data: &'a [u8],
    /// Canvas size declared by a `VP8X` chunk.
    canvas: Option<(usize, usize)>,
}

fn u24(b: &[u8]) -> usize {
    b[0] as usize | (b[1] as usize) << 8 | (b[2] as usize) << 16
}

/// Walk the RIFF chunks to the image chunk.
fn parse(b: &[u8]) -> Result<Parsed<'_>> {
    if b.len() < 12 || &b[..4] != b"RIFF" || &b[8..12] != b"WEBP" {
        return Err(bad("not a WebP file"));
    }
    let riff = u32::from_le_bytes([b[4], b[5], b[6], b[7]]) as usize;
    if riff < 12 {
        return Err(bad("bad WebP RIFF size"));
    }
    // lenient like the other decoders: a RIFF size beyond the data is clamped, and the chunk
    // bounds below catch a really truncated image
    let b = &b[..riff.saturating_add(8).min(b.len())];
    let animated = || Error::Unsupported("animated WebP images are not supported".into());
    let (mut pos, mut canvas) = (12usize, None);
    while pos + 8 <= b.len() {
        let size = u32::from_le_bytes([b[pos + 4], b[pos + 5], b[pos + 6], b[pos + 7]]) as usize;
        let start = pos + 8;
        let end = start.checked_add(size).filter(|&e| e <= b.len()).ok_or_else(|| bad("truncated WebP chunk"))?;
        let d = &b[start..end];
        match &b[pos..pos + 4] {
            b"VP8X" => {
                if size != 10 {
                    return Err(bad("bad WebP VP8X chunk"));
                }
                if d[0] & 0x02 != 0 {
                    return Err(animated());
                }
                canvas = Some((u24(&d[4..7]) + 1, u24(&d[7..10]) + 1));
            }
            b"ANIM" | b"ANMF" => return Err(animated()),
            b"VP8 " => return Ok(Parsed { lossless: false, data: d, canvas }),
            b"VP8L" => return Ok(Parsed { lossless: true, data: d, canvas }),
            _ => {}
        }
        pos = end + (size & 1);
    }
    Err(bad("WebP file has no image data"))
}

fn dims_of(p: &Parsed) -> Result<(usize, usize)> {
    let (w, h) = if p.lossless { vp8l::header(p.data)? } else { vp8::frame_header(p.data).map(|(w, h, _)| (w, h))? };
    if p.canvas.is_some_and(|c| c != (w, h)) {
        return Err(bad("WebP canvas size differs from the image size"));
    }
    Ok((w, h))
}

/// `(width, height)` from the headers, without decoding.
pub(super) fn dimensions(b: &[u8]) -> Result<(usize, usize)> {
    let (w, h) = dims_of(&parse(b)?)?;
    if w == 0 || h == 0 {
        return Err(bad("zero image dimension"));
    }
    Ok((w, h))
}

/// Decode a WebP file to RGB8 (at most `max_px` pixels).
pub(super) fn decode(b: &[u8], max_px: usize) -> Result<RgbImage> {
    let p = parse(b)?;
    let (w, h) = dims_of(&p)?;
    check_dims(w, h, max_px)?;
    let (_, _, pixels) = if p.lossless { vp8l::decode(p.data, max_px)? } else { vp8::decode(p.data, max_px)? };
    Ok(RgbImage { width: w as u32, height: h as u32, pixels })
}
