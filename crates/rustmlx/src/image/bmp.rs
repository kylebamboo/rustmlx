//! BMP decoder: 1/4/8-bit palette, 16/32-bit bit fields, 24/32-bit RGB, bottom-up or
//! top-down; RLE compression is refused. Alpha is dropped. Bit-field channels widen to
//! 8 bits by bit replication (the reference's `shiftsigned` tables).

use super::{bad, check_dims, Reader, Result, RgbImage};
use crate::Error;

pub fn decode(data: &[u8], max_px: usize) -> Result<RgbImage> {
    let mut r = Reader::new(data);
    if r.take(2)? != b"BM" {
        return Err(bad("not a BMP file"));
    }
    r.u32le()?; // file size
    r.u32le()?; // reserved
    let off = r.u32le()? as usize;
    let hsz = r.u32le()? as usize;
    let (w, h, bpp, comp);
    if hsz == 12 {
        w = r.u16le()? as i64;
        h = r.u16le()? as i64;
        r.u16le()?;
        bpp = r.u16le()? as usize;
        comp = 0;
    } else if matches!(hsz, 40 | 56 | 108 | 124) {
        w = r.u32le()? as i32 as i64;
        h = r.u32le()? as i32 as i64;
        r.u16le()?;
        bpp = r.u16le()? as usize;
        comp = r.u32le()?;
    } else {
        return Err(bad("unsupported BMP header"));
    }
    let flip = h > 0;
    let (w, h) = (usize::try_from(w).map_err(|_| bad("bad BMP width"))?, h.unsigned_abs() as usize);
    check_dims(w, h, max_px)?;
    if comp == 1 || comp == 2 {
        return Err(Error::Unsupported("RLE-compressed BMP is not supported".into()));
    }
    if !(comp == 0 || comp == 3) || !matches!(bpp, 1 | 4 | 8 | 16 | 24 | 32) {
        return Err(bad("unsupported BMP compression / bit depth"));
    }
    let mut masks = match bpp {
        16 => [0x7c00u32, 0x3e0, 0x1f],
        32 => [0xff0000, 0xff00, 0xff],
        _ => [0, 0, 0],
    };
    let mut pal: Vec<[u8; 3]> = Vec::new();
    if hsz != 12 {
        r.u32le()?; // image size
        r.u32le()?;
        r.u32le()?;
        let colors = r.u32le()? as usize;
        r.u32le()?;
        if comp == 3 {
            if bpp != 16 && bpp != 32 {
                return Err(bad("BMP bit fields need 16 or 32 bits per pixel"));
            }
            masks = [r.u32le()?, r.u32le()?, r.u32le()?];
        }
        if bpp <= 8 {
            let n = if colors == 0 { 1 << bpp } else { colors.min(256) };
            r.seek(14 + hsz)?;
            for _ in 0..n {
                let c = r.take(4)?;
                pal.push([c[2], c[1], c[0]]);
            }
        }
    } else if bpp <= 8 {
        r.seek(14 + hsz)?;
        for _ in 0..(1usize << bpp) {
            let c = r.take(3)?;
            pal.push([c[2], c[1], c[0]]);
        }
    }
    let row_bytes = (w * bpp).div_ceil(32) * 4;
    r.seek(off)?;
    let pixels_in = r.take(row_bytes.checked_mul(h).ok_or_else(|| bad("BMP too large"))?)?;
    let fields: Vec<(u32, i32, u32)> = masks.iter().map(|&m| (m, high_bit(m) - 7, m.count_ones())).collect();
    if (bpp == 16 || bpp == 32) && fields.iter().any(|&(m, _, n)| m == 0 || n > 8) {
        return Err(bad("unsupported BMP bit-field masks"));
    }
    let mut out = vec![0u8; w * h * 3];
    for y in 0..h {
        let src = &pixels_in[y * row_bytes..(y + 1) * row_bytes];
        let oy = if flip { h - 1 - y } else { y };
        for x in 0..w {
            let px: [u8; 3] = match bpp {
                1 | 4 | 8 => {
                    let bit = x * bpp;
                    let i = ((src[bit / 8] >> (8 - bpp - bit % 8)) & ((1u16 << bpp) - 1) as u8) as usize;
                    *pal.get(i).ok_or_else(|| bad("BMP palette index out of range"))?
                }
                24 => [src[x * 3 + 2], src[x * 3 + 1], src[x * 3]],
                _ => {
                    let v = if bpp == 16 {
                        u16::from_le_bytes([src[x * 2], src[x * 2 + 1]]) as u32
                    } else {
                        u32::from_le_bytes([src[x * 4], src[x * 4 + 1], src[x * 4 + 2], src[x * 4 + 3]])
                    };
                    let ch = |i: usize| -> u8 {
                        let (m, shift, bits) = fields[i];
                        shift_signed(v & m, shift, bits)
                    };
                    [ch(0), ch(1), ch(2)]
                }
            };
            let o = (oy * w + x) * 3;
            out[o..o + 3].copy_from_slice(&px);
        }
    }
    Ok(RgbImage { width: w as u32, height: h as u32, pixels: out })
}

fn high_bit(m: u32) -> i32 {
    31 - m.leading_zeros() as i32
}

fn shift_signed(v: u32, shift: i32, bits: u32) -> u8 {
    const MUL: [u32; 9] = [0, 0xff, 0x55, 0x49, 0x11, 0x21, 0x41, 0x81, 0x01];
    const SHR: [u32; 9] = [0, 0, 0, 1, 0, 2, 4, 6, 0];
    let v = if shift < 0 { v << (-shift) as u32 } else { v >> shift as u32 } & 0xff;
    let v = v >> (8 - bits);
    ((v * MUL[bits as usize]) >> SHR[bits as usize]) as u8
}
