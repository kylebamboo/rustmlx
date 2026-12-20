//! PNG decoder to packed RGB8 (every colour type and bit depth, Adam7).
//!
//! Conversion to RGB follows the reference: alpha is dropped (no compositing), gray is
//! replicated, 16-bit samples keep their high byte, sub-byte gray is scaled to 0..255
//! (`x * 255 / (2^d - 1)`), palette indices are looked up (`tRNS` ignored).

use super::{bad, check_dims, inflate, Reader, Result, RgbImage};

struct Header {
    w: usize,
    h: usize,
    depth: u8,
    color: u8,
    interlace: bool,
}

impl Header {
    fn channels(&self) -> usize {
        match self.color {
            0 | 3 => 1,
            2 => 3,
            4 => 2,
            _ => 4,
        }
    }
    /// bits per pixel and bytes per complete pixel (at least 1, the filter unit)
    fn bpp_bits(&self) -> usize {
        self.channels() * self.depth as usize
    }
    fn row_bytes(&self, w: usize) -> usize {
        (w * self.bpp_bits()).div_ceil(8)
    }
}

pub fn decode(data: &[u8], max_px: usize) -> Result<RgbImage> {
    let mut r = Reader::new(data);
    if r.take(8)? != b"\x89PNG\r\n\x1a\n" {
        return Err(bad("not a PNG file"));
    }
    let mut hdr: Option<Header> = None;
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut idat: Vec<u8> = Vec::new();
    loop {
        let len = r.u32be()? as usize;
        let kind = r.take(4)?;
        let body = r.take(len)?;
        r.take(4)?; // CRC (not checked)
        match kind {
            b"IHDR" => {
                if hdr.is_some() || body.len() != 13 {
                    return Err(bad("bad PNG IHDR"));
                }
                let mut b = Reader::new(body);
                let (w, h) = (b.u32be()? as usize, b.u32be()? as usize);
                let (depth, color, comp, filter, il) = (b.u8()?, b.u8()?, b.u8()?, b.u8()?, b.u8()?);
                let ok_depth = match color {
                    0 => matches!(depth, 1 | 2 | 4 | 8 | 16),
                    3 => matches!(depth, 1 | 2 | 4 | 8),
                    2 | 4 | 6 => matches!(depth, 8 | 16),
                    _ => false,
                };
                if !ok_depth || comp != 0 || filter != 0 || il > 1 {
                    return Err(bad("unsupported PNG colour type / bit depth / method"));
                }
                check_dims(w, h, max_px)?;
                hdr = Some(Header { w, h, depth, color, interlace: il == 1 });
            }
            b"PLTE" => {
                if body.len() % 3 != 0 || body.len() > 768 {
                    return Err(bad("bad PNG palette"));
                }
                palette = body.as_chunks::<3>().0.to_vec();
            }
            b"IDAT" => {
                if hdr.is_none() {
                    return Err(bad("PNG IDAT before IHDR"));
                }
                idat.extend_from_slice(body);
            }
            b"IEND" => break,
            _ => {
                if kind[0] & 0x20 == 0 && kind != b"tRNS" {
                    // unknown critical chunk
                    if kind == b"CgBI" {
                        return Err(bad("Apple CgBI PNG not supported"));
                    }
                    return Err(bad("unknown critical PNG chunk"));
                }
            }
        }
    }
    let h = hdr.ok_or_else(|| bad("PNG without IHDR"))?;
    if h.color == 3 && palette.is_empty() {
        return Err(bad("PNG palette image without PLTE"));
    }
    // exact decompressed size: one filter byte per row of every pass
    let passes = passes(&h);
    let need: usize = passes.iter().map(|&(pw, ph)| if pw == 0 || ph == 0 { 0 } else { ph * (1 + h.row_bytes(pw)) }).sum();
    let raw = inflate::zlib_decompress(&idat, need)?;
    if raw.len() < need {
        return Err(bad("PNG image data too short"));
    }
    let mut out = vec![0u8; h.w * h.h * 3];
    let mut off = 0;
    for (p, &(pw, ph)) in passes.iter().enumerate() {
        if pw == 0 || ph == 0 {
            continue;
        }
        let rb = h.row_bytes(pw);
        let rows = unfilter(&raw[off..off + ph * (1 + rb)], rb, ph, h.bpp_bits().div_ceil(8))?;
        off += ph * (1 + rb);
        let (x0, y0, dx, dy) = if h.interlace { ADAM7[p] } else { (0, 0, 1, 1) };
        for y in 0..ph {
            let row = &rows[y * rb..(y + 1) * rb];
            for x in 0..pw {
                let px = pixel(&h, &palette, row, x)?;
                let (ox, oy) = (x0 + x * dx, y0 + y * dy);
                let o = (oy * h.w + ox) * 3;
                out[o..o + 3].copy_from_slice(&px);
            }
        }
    }
    Ok(RgbImage { width: h.w as u32, height: h.h as u32, pixels: out })
}

const ADAM7: [(usize, usize, usize, usize); 7] = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)];

fn passes(h: &Header) -> Vec<(usize, usize)> {
    if !h.interlace {
        return vec![(h.w, h.h)];
    }
    ADAM7
        .iter()
        .map(|&(x0, y0, dx, dy)| ((h.w + dx - 1 - x0) / dx, (h.h + dy - 1 - y0) / dy))
        .map(|(pw, ph)| if pw == 0 || ph == 0 { (0, 0) } else { (pw, ph) })
        .collect()
}

fn unfilter(data: &[u8], rb: usize, rows: usize, bpp: usize) -> Result<Vec<u8>> {
    let mut out = vec![0u8; rb * rows];
    for y in 0..rows {
        let src = &data[y * (rb + 1)..(y + 1) * (rb + 1)];
        let f = src[0];
        let (prev, cur) = out.split_at_mut(y * rb);
        let prior: &[u8] = if y == 0 { &[] } else { &prev[(y - 1) * rb..] };
        let cur = &mut cur[..rb];
        for i in 0..rb {
            let x = src[1 + i];
            let a = if i >= bpp { cur[i - bpp] } else { 0 };
            let b = prior.get(i).copied().unwrap_or(0);
            let c = if i >= bpp { prior.get(i - bpp).copied().unwrap_or(0) } else { 0 };
            cur[i] = match f {
                0 => x,
                1 => x.wrapping_add(a),
                2 => x.wrapping_add(b),
                3 => x.wrapping_add(((a as u16 + b as u16) / 2) as u8),
                4 => x.wrapping_add(paeth(a, b, c)),
                _ => return Err(bad("bad PNG filter type")),
            };
        }
    }
    Ok(out)
}

fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let p = a as i16 + b as i16 - c as i16;
    let (pa, pb, pc) = ((p - a as i16).abs(), (p - b as i16).abs(), (p - c as i16).abs());
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

fn sample(h: &Header, row: &[u8], idx: usize) -> u16 {
    match h.depth {
        16 => (row[2 * idx] as u16) << 8 | row[2 * idx + 1] as u16,
        8 => row[idx] as u16,
        d => {
            let bit = idx * d as usize;
            let byte = row[bit / 8];
            ((byte >> (8 - d as usize - bit % 8)) & ((1u8 << d) - 1)) as u16
        }
    }
}

fn pixel(h: &Header, pal: &[[u8; 3]], row: &[u8], x: usize) -> Result<[u8; 3]> {
    let ch = h.channels();
    let to8 = |v: u16| -> u8 {
        match h.depth {
            16 => (v >> 8) as u8,
            8 => v as u8,
            1 => (v * 0xff) as u8,
            2 => (v * 0x55) as u8,
            _ => (v * 0x11) as u8,
        }
    };
    Ok(match h.color {
        3 => {
            let i = sample(h, row, x) as usize;
            // out-of-range indices are an error, as the reference decoder treats them
            *pal.get(i).ok_or_else(|| bad("PNG palette index out of range"))?
        }
        0 | 4 => {
            let g = to8(sample(h, row, x * ch));
            [g, g, g]
        }
        _ => [to8(sample(h, row, x * ch)), to8(sample(h, row, x * ch + 1)), to8(sample(h, row, x * ch + 2))],
    })
}
