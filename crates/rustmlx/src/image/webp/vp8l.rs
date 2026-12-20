//! VP8L (WebP lossless) decoder: entropy-coded ARGB with LZ77, a colour cache and four
//! reversible transforms, decoded to packed ARGB and written out as RGB with alpha dropped.

use super::vp8l_huff::{Bits, Code};
use super::vp8l_xform::{self, Transform};
use crate::image::{bad, check_dims};
use crate::Result;

const NUM_LITERAL: usize = 256;
const NUM_LENGTH: usize = 24;
const NUM_DISTANCE: usize = 40;
const MAX_CACHE_BITS: u32 = 11;
const CODE_LENGTH_ORDER: [usize; 19] = [17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

#[rustfmt::skip]
const CODE_TO_PLANE: [u8; 120] = [
    0x18, 0x07, 0x17, 0x19, 0x28, 0x06, 0x27, 0x29, 0x16, 0x1a, 0x26, 0x2a, 0x38, 0x05, 0x37, 0x39,
    0x15, 0x1b, 0x36, 0x3a, 0x25, 0x2b, 0x48, 0x04, 0x47, 0x49, 0x14, 0x1c, 0x35, 0x3b, 0x46, 0x4a,
    0x24, 0x2c, 0x58, 0x45, 0x4b, 0x34, 0x3c, 0x03, 0x57, 0x59, 0x13, 0x1d, 0x56, 0x5a, 0x23, 0x2d,
    0x44, 0x4c, 0x55, 0x5b, 0x33, 0x3d, 0x68, 0x02, 0x67, 0x69, 0x12, 0x1e, 0x66, 0x6a, 0x22, 0x2e,
    0x54, 0x5c, 0x43, 0x4d, 0x65, 0x6b, 0x32, 0x3e, 0x78, 0x01, 0x77, 0x79, 0x53, 0x5d, 0x11, 0x1f,
    0x64, 0x6c, 0x42, 0x4e, 0x76, 0x7a, 0x21, 0x2f, 0x75, 0x7b, 0x31, 0x3f, 0x63, 0x6d, 0x52, 0x5e,
    0x00, 0x74, 0x7c, 0x41, 0x4f, 0x10, 0x20, 0x62, 0x6e, 0x30, 0x73, 0x7d, 0x51, 0x5f, 0x40, 0x72,
    0x7e, 0x61, 0x6f, 0x50, 0x71, 0x7f, 0x60, 0x70,
];

/// `ceil(size / 2^bits)`.
pub(super) fn sub_sample(size: usize, bits: u32) -> usize {
    (size + (1 << bits) - 1) >> bits
}

/// The five prefix codes of one group: green + length + cache, red, blue, alpha, distance.
struct Group {
    codes: [Code; 5],
}

/// Read one prefix code over `alphabet` symbols. With `build` false the code is only validated
/// (no tables), which is all an unused group needs.
fn read_code(br: &mut Bits, alphabet: usize, build: bool) -> Result<Option<Code>> {
    let mut lengths = vec![0u8; alphabet];
    if br.read(1) == 1 {
        let n = br.read(1) + 1;
        let first_bits = if br.read(1) == 0 { 1 } else { 8 };
        let mut any = false;
        for i in 0..n {
            let s = br.read(if i == 0 { first_bits } else { 8 }) as usize;
            if s < alphabet {
                lengths[s] = 1;
                any = true;
            }
        }
        if br.eos {
            return Err(bad("truncated WebP lossless data"));
        }
        if !any {
            return Err(bad("WebP prefix code has no symbols"));
        }
        return if build { Code::build(&lengths).map(Some) } else { Ok(None) };
    }
    let mut cl = [0u8; 19];
    let n = br.read(4) as usize + 4;
    for &o in CODE_LENGTH_ORDER.iter().take(n) {
        cl[o] = br.read(3) as u8;
    }
    let lcode = Code::build(&cl)?;
    let mut max_symbol = alphabet;
    if br.read(1) == 1 {
        let nbits = 2 + 2 * br.read(3);
        max_symbol = 2 + br.read(nbits) as usize;
        if max_symbol > alphabet {
            return Err(bad("WebP code length count too large"));
        }
    }
    let (mut sym, mut prev) = (0usize, 8u8);
    while sym < alphabet {
        if max_symbol == 0 {
            break;
        }
        max_symbol -= 1;
        let c = lcode.read(br);
        if c < 16 {
            lengths[sym] = c as u8;
            sym += 1;
            if c != 0 {
                prev = c as u8;
            }
        } else {
            let (extra, off) = [(2, 3), (3, 3), (7, 11)][c as usize - 16];
            let rep = br.read(extra) as usize + off;
            if sym + rep > alphabet {
                return Err(bad("WebP code length repeat overruns the alphabet"));
            }
            let v = if c == 16 { prev } else { 0 };
            lengths[sym..sym + rep].fill(v);
            sym += rep;
        }
    }
    if br.eos {
        return Err(bad("truncated WebP lossless data"));
    }
    if build {
        Code::build(&lengths).map(Some)
    } else {
        Code::validate(&lengths).map(|_| None)
    }
}

/// The prefix-code groups and the meta image selecting a group per tile. Groups are validated
/// when read but their tables are built only when a pixel first uses them (from the recorded bit
/// position), so a crafted file with thousands of groups costs time and memory in proportion to
/// what it actually decodes.
struct Meta {
    /// Bit position of each used group's codes.
    starts: Vec<usize>,
    groups: Vec<Option<Box<Group>>>,
    sizes: [usize; 5],
    /// Group index per tile (`None`: a single group).
    image: Option<(Vec<u32>, usize, u32)>,
}

impl Meta {
    fn group(&mut self, gi: usize, br: &Bits) -> Result<&Group> {
        if self.groups[gi].is_none() {
            let mut r = br.at(self.starts[gi]);
            let mut codes = Vec::with_capacity(5);
            for &s in &self.sizes {
                codes.extend(read_code(&mut r, s, true)?);
            }
            let codes = <[Code; 5]>::try_from(codes).map_err(|_| bad("WebP group"))?;
            self.groups[gi] = Some(Box::new(Group { codes }));
        }
        self.groups[gi].as_deref().ok_or_else(|| bad("WebP group"))
    }
}

fn read_meta(br: &mut Bits, w: usize, h: usize, cache_bits: u32, level0: bool) -> Result<Meta> {
    let mut image = None;
    let mut ngroups = 1usize;
    let mut mapping: Vec<u32> = Vec::new();
    let mut used = 1usize;
    if level0 && br.read(1) == 1 {
        let bits = 2 + br.read(3);
        let (mw, mh) = (sub_sample(w, bits), sub_sample(h, bits));
        let mut tiles = decode_stream(br, mw, mh, None)?;
        let mut maxg = 0usize;
        for t in tiles.iter_mut() {
            *t = (*t >> 8) & 0xffff;
            maxg = maxg.max(*t as usize);
        }
        ngroups = maxg + 1;
        mapping = vec![u32::MAX; ngroups];
        used = 0;
        for t in tiles.iter_mut() {
            let m = &mut mapping[*t as usize];
            if *m == u32::MAX {
                *m = used as u32;
                used += 1;
            }
            *t = *m;
        }
        image = Some((tiles, mw, bits));
    }
    if br.eos {
        return Err(bad("truncated WebP lossless data"));
    }
    let cache = if cache_bits > 0 { 1usize << cache_bits } else { 0 };
    let sizes = [NUM_LITERAL + NUM_LENGTH + cache, NUM_LITERAL, NUM_LITERAL, NUM_LITERAL, NUM_DISTANCE];
    let mut starts = vec![0usize; used];
    for g in 0..ngroups {
        let slot = if mapping.is_empty() { Some(0) } else { Some(mapping[g] as usize).filter(|&m| m != u32::MAX as usize) };
        if let Some(m) = slot {
            starts[m] = br.pos();
        }
        for &s in &sizes {
            read_code(br, s, false)?;
        }
    }
    Ok(Meta { starts, groups: (0..used).map(|_| None).collect(), sizes, image })
}

fn copy_value(sym: u32, br: &mut Bits) -> usize {
    if sym < 4 {
        return sym as usize + 1;
    }
    let extra = (sym - 2) >> 1;
    let off = (2 + (sym & 1)) << extra;
    (off + br.read(extra)) as usize + 1
}

/// Decode one entropy-coded image of `w * h` ARGB pixels. `levels` carries the transforms to read
/// first (level 0 only).
pub(super) fn decode_stream(br: &mut Bits, w: usize, h: usize, levels: Option<&mut Vec<Transform>>) -> Result<Vec<u32>> {
    let level0 = levels.is_some();
    let mut w = w;
    if let Some(tf) = levels {
        let mut seen = 0u32;
        while br.read(1) == 1 {
            let t = vp8l_xform::read_transform(br, &mut w, h, &mut seen)?;
            tf.push(t);
        }
    }
    let mut cache_bits = 0;
    if br.read(1) == 1 {
        cache_bits = br.read(4);
        if !(1..=MAX_CACHE_BITS).contains(&cache_bits) {
            return Err(bad("bad WebP colour cache size"));
        }
    }
    let mut meta = read_meta(br, w, h, cache_bits, level0)?;
    decode_pixels(br, w, h, cache_bits, &mut meta)
}

fn decode_pixels(br: &mut Bits, w: usize, h: usize, cache_bits: u32, meta: &mut Meta) -> Result<Vec<u32>> {
    let total = w * h;
    let mut out = vec![0u32; total];
    let mut cache = vec![0u32; if cache_bits > 0 { 1 << cache_bits } else { 0 }];
    let image = meta.image.take();
    let (mask, tw, tbits) = match &image {
        Some((_, mw, b)) => ((1usize << b) - 1, *mw, *b),
        None => (usize::MAX, 0, 0),
    };
    let tile_group = |x: usize, y: usize| -> usize {
        match &image {
            Some((t, ..)) => t[(y >> tbits) * tw + (x >> tbits)] as usize,
            None => 0,
        }
    };
    let (mut pos, mut x, mut y) = (0usize, 0usize, 0usize);
    let mut gi = tile_group(0, 0);
    let mut refresh = false;
    while pos < total {
        if (x & mask) == 0 || refresh {
            gi = tile_group(x, y);
            refresh = false;
        }
        let g = &meta.group(gi, br)?.codes;
        let s = g[0].read(br) as usize;
        if s < NUM_LITERAL {
            let r = g[1].read(br);
            let b = g[2].read(br);
            let a = g[3].read(br);
            let px = (a << 24) | (r << 16) | ((s as u32) << 8) | b;
            out[pos] = px;
            if cache_bits > 0 {
                cache[(px.wrapping_mul(0x1e35_a7bd) >> (32 - cache_bits)) as usize] = px;
            }
            pos += 1;
            x += 1;
            if x == w {
                x = 0;
                y += 1;
                if br.eos {
                    return Err(bad("truncated WebP lossless data"));
                }
            }
        } else if s < NUM_LITERAL + NUM_LENGTH {
            let len = copy_value(s as u32 - NUM_LITERAL as u32, br);
            let ds = g[4].read(br);
            let dc = copy_value(ds, br);
            let dist = if dc > 120 {
                dc - 120
            } else {
                let c = CODE_TO_PLANE[dc - 1] as usize;
                (((c >> 4) * w) as isize + 8 - (c & 0xf) as isize).max(1) as usize
            };
            if dist > pos || len > total - pos {
                return Err(bad("bad WebP backward reference"));
            }
            for i in 0..len {
                let px = out[pos + i - dist];
                out[pos + i] = px;
                if cache_bits > 0 {
                    cache[(px.wrapping_mul(0x1e35_a7bd) >> (32 - cache_bits)) as usize] = px;
                }
            }
            pos += len;
            x += len;
            while x >= w {
                x -= w;
                y += 1;
            }
            refresh = true;
            if br.eos {
                return Err(bad("truncated WebP lossless data"));
            }
        } else {
            let idx = s - NUM_LITERAL - NUM_LENGTH;
            if idx >= cache.len() {
                return Err(bad("bad WebP colour cache index"));
            }
            let px = cache[idx];
            out[pos] = px;
            cache[(px.wrapping_mul(0x1e35_a7bd) >> (32 - cache_bits)) as usize] = px;
            pos += 1;
            x += 1;
            if x == w {
                x = 0;
                y += 1;
            }
        }
    }
    if br.eos {
        return Err(bad("truncated WebP lossless data"));
    }
    Ok(out)
}

/// Read the VP8L stream header: `(width, height)`.
pub(super) fn header(d: &[u8]) -> Result<(usize, usize)> {
    if d.len() < 5 || d[0] != 0x2f || d[4] >> 5 != 0 {
        return Err(bad("bad WebP lossless signature"));
    }
    let v = u32::from_le_bytes([d[1], d[2], d[3], d[4]]);
    Ok(((v & 0x3fff) as usize + 1, ((v >> 14) & 0x3fff) as usize + 1))
}

/// Decode a VP8L stream to packed RGB8.
pub(super) fn decode(d: &[u8], max_px: usize) -> Result<(usize, usize, Vec<u8>)> {
    let (w, h) = header(d)?;
    check_dims(w, h, max_px)?;
    let mut br = Bits::new(d);
    br.skip(40);
    let mut tf = Vec::new();
    let mut argb = decode_stream(&mut br, w, h, Some(&mut tf))?;
    for t in tf.iter().rev() {
        argb = vp8l_xform::inverse(t, argb)?;
    }
    let mut rgb = Vec::with_capacity(w * h * 3);
    for p in argb {
        rgb.extend_from_slice(&[(p >> 16) as u8, (p >> 8) as u8, p as u8]);
    }
    Ok((w, h, rgb))
}
