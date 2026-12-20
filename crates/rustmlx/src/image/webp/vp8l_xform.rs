//! VP8L inverse transforms: predictor, cross-colour, subtract-green and colour indexing.

use super::vp8l::{decode_stream, sub_sample};
use super::vp8l_huff::Bits;
use crate::image::bad;
use crate::Result;

pub(super) enum Kind {
    Predictor,
    CrossColor,
    SubtractGreen,
    ColorIndex,
}

/// One transform as read from the stream: the width it applies to, its tile bits and its data
/// (prediction modes, multipliers, or the expanded palette).
pub(super) struct Transform {
    kind: Kind,
    xsize: usize,
    ysize: usize,
    bits: u32,
    data: Vec<u32>,
}

/// Read one transform header and its data; `xsize` becomes the packed width for colour indexing.
pub(super) fn read_transform(br: &mut Bits, xsize: &mut usize, ysize: usize, seen: &mut u32) -> Result<Transform> {
    let ty = br.read(2);
    if *seen & (1 << ty) != 0 {
        return Err(bad("repeated WebP transform"));
    }
    *seen |= 1 << ty;
    let w = *xsize;
    let mut t = Transform { kind: Kind::SubtractGreen, xsize: w, ysize, bits: 0, data: Vec::new() };
    match ty {
        0 | 1 => {
            t.kind = if ty == 0 { Kind::Predictor } else { Kind::CrossColor };
            t.bits = 2 + br.read(3);
            t.data = decode_stream(br, sub_sample(w, t.bits), sub_sample(ysize, t.bits), None)?;
        }
        3 => {
            t.kind = Kind::ColorIndex;
            let n = br.read(8) as usize + 1;
            t.bits = if n > 16 {
                0
            } else if n > 4 {
                1
            } else if n > 2 {
                2
            } else {
                3
            };
            *xsize = sub_sample(w, t.bits);
            let raw = decode_stream(br, n, 1, None)?;
            let mut map = vec![0u32; 1usize << (8 >> t.bits)];
            map[0] = raw[0];
            for i in 1..n {
                map[i] = add_pixels(raw[i], map[i - 1]);
            }
            t.data = map;
        }
        _ => {}
    }
    Ok(t)
}

fn add_pixels(a: u32, b: u32) -> u32 {
    let ag = (a & 0xff00_ff00).wrapping_add(b & 0xff00_ff00) & 0xff00_ff00;
    let rb = (a & 0x00ff_00ff).wrapping_add(b & 0x00ff_00ff) & 0x00ff_00ff;
    ag | rb
}

fn avg2(a: u32, b: u32) -> u32 {
    (((a ^ b) & 0xfefe_fefe) >> 1).wrapping_add(a & b)
}

fn clip255(v: i32) -> u32 {
    v.clamp(0, 255) as u32
}

fn ch(p: u32, s: u32) -> i32 {
    ((p >> s) & 0xff) as i32
}

fn add_sub_full(a: u32, b: u32, c: u32) -> u32 {
    (0..4).fold(0, |acc, i| acc | clip255(ch(a, i * 8) + ch(b, i * 8) - ch(c, i * 8)) << (i * 8))
}

fn add_sub_half(a: u32, b: u32) -> u32 {
    (0..4).fold(0, |acc, i| {
        let (x, y) = (ch(a, i * 8), ch(b, i * 8));
        acc | clip255(x + (x - y) / 2) << (i * 8)
    })
}

fn select(a: u32, b: u32, c: u32) -> u32 {
    let sub3 = |s| (ch(b, s) - ch(c, s)).abs() - (ch(a, s) - ch(c, s)).abs();
    if sub3(24) + sub3(16) + sub3(8) + sub3(0) <= 0 {
        a
    } else {
        b
    }
}

/// Predictor `mode` from the left (`l`), top (`t`), top-right (`tr`) and top-left (`tl`) pixels.
fn predict(mode: u32, l: u32, t: u32, tr: u32, tl: u32) -> u32 {
    match mode {
        1 => l,
        2 => t,
        3 => tr,
        4 => tl,
        5 => avg2(avg2(l, tr), t),
        6 => avg2(l, tl),
        7 => avg2(l, t),
        8 => avg2(tl, t),
        9 => avg2(t, tr),
        10 => avg2(avg2(l, tl), avg2(t, tr)),
        11 => select(t, l, tl),
        12 => add_sub_full(l, t, tl),
        13 => add_sub_half(avg2(l, t), tl),
        _ => 0xff00_0000,
    }
}

/// Undo one transform; colour indexing returns a new, wider buffer, the others work in place.
pub(super) fn inverse(t: &Transform, mut px: Vec<u32>) -> Result<Vec<u32>> {
    let (w, h) = (t.xsize, t.ysize);
    match t.kind {
        Kind::SubtractGreen => {
            for p in px.iter_mut() {
                let g = (*p >> 8) & 0xff;
                let r = ((*p >> 16) & 0xff).wrapping_add(g) & 0xff;
                let b = (*p & 0xff).wrapping_add(g) & 0xff;
                *p = (*p & 0xff00_ff00) | (r << 16) | b;
            }
        }
        Kind::Predictor => {
            let tiles = sub_sample(w, t.bits);
            px[0] = add_pixels(px[0], 0xff00_0000);
            for x in 1..w {
                px[x] = add_pixels(px[x], px[x - 1]);
            }
            for y in 1..h {
                let row = y * w;
                px[row] = add_pixels(px[row], px[row - w]);
                for x in 1..w {
                    let mode = (t.data[(y >> t.bits) * tiles + (x >> t.bits)] >> 8) & 0xf;
                    let i = row + x;
                    let p = predict(mode, px[i - 1], px[i - w], px[i - w + 1], px[i - w - 1]);
                    px[i] = add_pixels(px[i], p);
                }
            }
        }
        Kind::CrossColor => {
            let tiles = sub_sample(w, t.bits);
            for y in 0..h {
                for x in 0..w {
                    let m = t.data[(y >> t.bits) * tiles + (x >> t.bits)];
                    let (g2r, g2b, r2b) = (m as u8 as i8 as i32, (m >> 8) as u8 as i8 as i32, (m >> 16) as u8 as i8 as i32);
                    let p = px[y * w + x];
                    let green = (p >> 8) as u8 as i8 as i32;
                    let red = (((p >> 16) & 0xff) as i32 + ((g2r * green) >> 5)) & 0xff;
                    let blue = ((p & 0xff) as i32 + ((g2b * green) >> 5) + ((r2b * (red as u8 as i8 as i32)) >> 5)) & 0xff;
                    px[y * w + x] = (p & 0xff00_ff00) | ((red as u32) << 16) | blue as u32;
                }
            }
        }
        Kind::ColorIndex => {
            let pw = sub_sample(w, t.bits);
            let mut out = vec![0u32; w * h];
            let bpp = 8 >> t.bits;
            let (per, bmask) = (1usize << t.bits, (1u32 << bpp) - 1);
            for y in 0..h {
                let mut packed = 0u32;
                for x in 0..w {
                    if bpp < 8 {
                        if x & (per - 1) == 0 {
                            packed = (px[y * pw + x / per] >> 8) & 0xff;
                        }
                        out[y * w + x] = t.data[(packed & bmask) as usize];
                        packed >>= bpp;
                    } else {
                        out[y * w + x] = t.data[((px[y * pw + x] >> 8) & 0xff) as usize];
                    }
                }
            }
            return Ok(out);
        }
    }
    Ok(px)
}
