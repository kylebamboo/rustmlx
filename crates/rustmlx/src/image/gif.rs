//! GIF decoder: the first frame, rendered as the reference does it: the canvas starts black,
//! transparent pixels of the frame stay black, and canvas pixels outside the frame take the
//! background colour when the background index is non-zero.

use super::{bad, check_dims, Reader, Result, RgbImage};

pub fn decode(data: &[u8], max_px: usize) -> Result<RgbImage> {
    let mut r = Reader::new(data);
    let sig = r.take(6)?;
    if sig != b"GIF87a" && sig != b"GIF89a" {
        return Err(bad("not a GIF file"));
    }
    let w = r.u16le()? as usize;
    let h = r.u16le()? as usize;
    check_dims(w, h, max_px)?;
    let flags = r.u8()?;
    let bg = r.u8()? as usize;
    r.u8()?; // aspect
    let global: Vec<[u8; 3]> = if flags & 0x80 != 0 { palette(&mut r, 2 << (flags & 7))? } else { Vec::new() };
    let mut transparent: Option<usize> = None;
    loop {
        match r.u8()? {
            0x21 => {
                let label = r.u8()?;
                if label == 0xf9 {
                    let len = r.u8()? as usize;
                    let b = r.take(len)?;
                    if len >= 4 && b[0] & 1 != 0 {
                        transparent = Some(b[3] as usize);
                    }
                }
                skip_blocks(&mut r)?;
            }
            0x2c => {
                let x0 = r.u16le()? as usize;
                let y0 = r.u16le()? as usize;
                let fw = r.u16le()? as usize;
                let fh = r.u16le()? as usize;
                let f = r.u8()?;
                if x0 + fw > w || y0 + fh > h {
                    return Err(bad("GIF frame outside the canvas"));
                }
                let local = if f & 0x80 != 0 { Some(palette(&mut r, 2 << (f & 7))?) } else { None };
                let pal = local.as_ref().unwrap_or(&global);
                if pal.is_empty() {
                    return Err(bad("GIF frame without a colour table"));
                }
                let min_code = r.u8()? as u32;
                if !(2..=8).contains(&min_code) {
                    return Err(bad("bad GIF LZW code size"));
                }
                let mut stream = Vec::new();
                loop {
                    let n = r.u8()? as usize;
                    if n == 0 {
                        break;
                    }
                    stream.extend_from_slice(r.take(n)?);
                }
                let idx = lzw(&stream, min_code, fw * fh)?;
                let mut out = vec![0u8; w * h * 3];
                let mut drawn = vec![false; w * h];
                let rows = row_order(fh, f & 0x40 != 0);
                for (i, &code) in idx.iter().enumerate() {
                    let (fy, fx) = (rows[i / fw], i % fw);
                    let p = (y0 + fy) * w + x0 + fx;
                    drawn[p] = true;
                    if transparent == Some(code as usize) {
                        continue;
                    }
                    if let Some(c) = pal.get(code as usize) {
                        out[p * 3..p * 3 + 3].copy_from_slice(c);
                    }
                }
                if let Some(c) = global.get(bg).filter(|_| bg > 0) {
                    for (p, _) in drawn.iter().enumerate().filter(|(_, d)| !**d) {
                        out[p * 3..p * 3 + 3].copy_from_slice(c);
                    }
                }
                return Ok(RgbImage { width: w as u32, height: h as u32, pixels: out });
            }
            0x3b => return Err(bad("GIF without an image")),
            _ => return Err(bad("bad GIF block")),
        }
    }
}

fn palette(r: &mut Reader, n: usize) -> Result<Vec<[u8; 3]>> {
    Ok(r.take(3 * n)?.as_chunks::<3>().0.to_vec())
}

fn skip_blocks(r: &mut Reader) -> Result<()> {
    loop {
        let n = r.u8()? as usize;
        if n == 0 {
            return Ok(());
        }
        r.take(n)?;
    }
}

/// Frame row for each decoded row (interlaced: passes of every 8th row from 0, 8th from 4, 4th from 2, 2nd from 1).
fn row_order(h: usize, interlaced: bool) -> Vec<usize> {
    if !interlaced {
        return (0..h).collect();
    }
    let mut v = Vec::with_capacity(h);
    for (start, step) in [(0, 8), (4, 8), (2, 4), (1, 2)] {
        v.extend((start..h).step_by(step));
    }
    v
}

/// LZW decode up to `n` indices (a stream that ends early leaves the rest at 0).
fn lzw(data: &[u8], min_code: u32, n: usize) -> Result<Vec<u8>> {
    let clear = 1u32 << min_code;
    let eoi = clear + 1;
    let mut prefix = vec![0u16; 4096];
    let mut suffix = vec![0u8; 4096];
    for (i, s) in suffix.iter_mut().enumerate().take(clear as usize) {
        *s = i as u8;
    }
    let mut out = Vec::with_capacity(n);
    let (mut size, mut next) = (min_code + 1, clear + 2);
    let mut prev: Option<u32> = None;
    let (mut acc, mut nbits, mut pos) = (0u32, 0u32, 0usize);
    let mut stack = Vec::with_capacity(4096);
    while out.len() < n {
        while nbits < size {
            let Some(&b) = data.get(pos) else { return pad(out, n) };
            acc |= (b as u32) << nbits;
            nbits += 8;
            pos += 1;
        }
        let code = acc & ((1 << size) - 1);
        acc >>= size;
        nbits -= size;
        if code == clear {
            size = min_code + 1;
            next = clear + 2;
            prev = None;
            continue;
        }
        if code == eoi {
            break;
        }
        let Some(p) = prev else {
            if code >= clear {
                return Err(bad("GIF LZW stream starts with a non-literal code"));
            }
            out.push(code as u8);
            prev = Some(code);
            continue;
        };
        let emit = if code < next {
            code
        } else if code == next {
            p
        } else {
            return Err(bad("GIF LZW code out of range"));
        };
        // the string of `emit`, reversed onto the stack
        stack.clear();
        let mut c = emit;
        while c >= clear {
            stack.push(suffix[c as usize]);
            c = prefix[c as usize] as u32;
        }
        stack.push(c as u8);
        let head = c as u8;
        out.extend(stack.iter().rev());
        if code == next {
            out.push(head);
        }
        if next < 4096 {
            prefix[next as usize] = p as u16;
            suffix[next as usize] = head;
            next += 1;
            if next == (1 << size) && size < 12 {
                size += 1;
            }
        }
        prev = Some(code);
    }
    pad(out, n)
}

fn pad(mut out: Vec<u8>, n: usize) -> Result<Vec<u8>> {
    out.resize(n, 0);
    Ok(out)
}
