//! JPEG entropy decoding: the marker-aware bit reader, Huffman tables, and the baseline and
//! progressive (spectral selection + successive approximation) block decoders, with the
//! libjpeg semantics for corrupt data (missing bits read as zeros, codes over 16 bits decode
//! as symbol 0, run lengths past the block end clamp to the last zig-zag position).

use super::{bad, Result};

/// Zig-zag index -> natural (row-major) index, padded with 63 for overruns (as libjpeg).
pub const NATURAL: [usize; 80] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57,
    50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63, 63, 63, 63, 63, 63, 63, 63, 63,
    63, 63, 63, 63, 63, 63, 63, 63,
];

fn nat(k: usize) -> usize {
    NATURAL[k.min(79)]
}

/// A Huffman table in libjpeg's canonical decode form.
#[derive(Clone)]
pub struct HuffTable {
    maxcode: [i32; 18],
    valoffset: [i32; 18],
    vals: Vec<u8>,
}

impl HuffTable {
    pub fn new(counts: &[u8; 16], vals: &[u8]) -> Result<Self> {
        let total: usize = counts.iter().map(|&c| c as usize).sum();
        if total > 256 || total != vals.len() {
            return Err(bad("bad JPEG Huffman table"));
        }
        let mut maxcode = [-1i32; 18];
        let mut valoffset = [0i32; 18];
        let mut code: i32 = 0;
        let mut p: i32 = 0;
        for l in 1..=16 {
            let c = counts[l - 1] as i32;
            if c > 0 {
                valoffset[l] = p - code;
                p += c;
                code += c;
                maxcode[l] = code - 1;
            }
            if code > (1 << l) {
                return Err(bad("bad JPEG Huffman code lengths"));
            }
            code <<= 1;
        }
        maxcode[17] = i32::MAX; // ensures the decode loop terminates
        Ok(Self { maxcode, valoffset, vals: vals.to_vec() })
    }
}

/// Bit reader over entropy-coded data: `FF 00` is a data `FF`, any other marker stops the
/// stream (zeros are supplied after it, as libjpeg does with a warning).
pub struct BitReader<'a> {
    data: &'a [u8],
    pub pos: usize,
    acc: u32,
    nbits: u32,
    hit_marker: bool,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8], pos: usize) -> Self {
        Self { data, pos, acc: 0, nbits: 0, hit_marker: false }
    }

    fn fill(&mut self) {
        while self.nbits <= 24 {
            let mut byte = 0u8;
            if !self.hit_marker {
                match self.data.get(self.pos) {
                    None => self.hit_marker = true,
                    Some(&0xff) => {
                        // skip fill bytes FF FF ...
                        let mut q = self.pos + 1;
                        while self.data.get(q) == Some(&0xff) {
                            q += 1;
                        }
                        match self.data.get(q) {
                            Some(&0) => {
                                byte = 0xff;
                                self.pos = q + 1;
                            }
                            _ => {
                                self.hit_marker = true;
                                self.pos = q.saturating_sub(1);
                            }
                        }
                    }
                    Some(&b) => {
                        byte = b;
                        self.pos += 1;
                    }
                }
            }
            self.acc |= (byte as u32) << (24 - self.nbits);
            self.nbits += 8;
        }
    }

    pub fn bits(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        if self.nbits < n {
            self.fill();
        }
        let v = self.acc >> (32 - n);
        self.acc <<= n;
        self.nbits -= n;
        v
    }

    pub fn bit(&mut self) -> u32 {
        self.bits(1)
    }

    pub fn decode(&mut self, t: &HuffTable) -> u8 {
        let mut code = self.bits(1) as i32;
        let mut l = 1;
        while code > t.maxcode[l] {
            code = (code << 1) | self.bits(1) as i32;
            l += 1;
            if l > 16 {
                return 0; // corrupt: libjpeg warns and returns 0
            }
        }
        let idx = (code + t.valoffset[l]) as usize;
        t.vals.get(idx).copied().unwrap_or(0)
    }

    /// Discard buffered bits and step over the next RSTn marker (if present) at a restart boundary.
    pub fn restart(&mut self) {
        self.acc = 0;
        self.nbits = 0;
        self.hit_marker = false;
        let mut q = self.pos;
        while q < self.data.len() && self.data[q] != 0xff {
            q += 1;
        }
        while q < self.data.len() && self.data[q] == 0xff {
            q += 1;
        }
        if q < self.data.len() && (0xd0..=0xd7).contains(&self.data[q]) {
            self.pos = q + 1;
        } else {
            self.pos = q.saturating_sub(1).max(self.pos.min(self.data.len()));
        }
    }

    /// Byte position of the next marker after the scan data.
    pub fn end_pos(&self) -> usize {
        let mut q = self.pos.min(self.data.len());
        loop {
            while q < self.data.len() && self.data[q] != 0xff {
                q += 1;
            }
            if q + 1 >= self.data.len() {
                return self.data.len();
            }
            let m = self.data[q + 1];
            if m == 0 || m == 0xff || (0xd0..=0xd7).contains(&m) {
                q += 1;
                continue;
            }
            return q;
        }
    }
}

fn extend(v: u32, s: u32) -> i32 {
    if s == 0 {
        return 0;
    }
    let v = v as i32;
    if v < (1 << (s - 1)) { v + (-1 << s) + 1 } else { v }
}

/// Sequential (baseline / extended) block: DC difference + all AC coefficients.
pub fn decode_block_seq(br: &mut BitReader, dc: &HuffTable, ac: &HuffTable, last_dc: &mut i32, blk: &mut [i16; 64]) {
    let s = br.decode(dc) as u32;
    let diff = if s > 0 { extend(br.bits(s.min(16)), s.min(16)) } else { 0 };
    *last_dc = last_dc.wrapping_add(diff);
    blk[0] = *last_dc as i16;
    let mut k = 1usize;
    while k < 64 {
        let rs = br.decode(ac) as u32;
        let (r, s) = ((rs >> 4) as usize, rs & 15);
        if s != 0 {
            k += r;
            let v = extend(br.bits(s), s);
            blk[nat(k)] = v as i16;
        } else {
            if r != 15 {
                break;
            }
            k += 15;
        }
        k += 1;
    }
}

/// Progressive DC first pass (one or more blocks of an interleaved MCU call this per block).
pub fn decode_dc_first(br: &mut BitReader, dc: &HuffTable, last_dc: &mut i32, al: u32, blk: &mut [i16; 64]) {
    let s = br.decode(dc) as u32;
    let diff = if s > 0 { extend(br.bits(s.min(16)), s.min(16)) } else { 0 };
    *last_dc = last_dc.wrapping_add(diff);
    blk[0] = last_dc.wrapping_shl(al) as i16;
}

pub fn decode_dc_refine(br: &mut BitReader, al: u32, blk: &mut [i16; 64]) {
    if br.bit() != 0 {
        blk[0] |= (1i32 << al) as i16;
    }
}

pub fn decode_ac_first(br: &mut BitReader, ac: &HuffTable, ss: usize, se: usize, al: u32, eobrun: &mut u32, blk: &mut [i16; 64]) {
    if *eobrun > 0 {
        *eobrun -= 1;
        return;
    }
    let mut k = ss;
    while k <= se {
        let rs = br.decode(ac) as u32;
        let (r, s) = (rs >> 4, rs & 15);
        if s != 0 {
            k += r as usize;
            let v = extend(br.bits(s), s);
            blk[nat(k)] = v.wrapping_shl(al) as i16;
        } else if r == 15 {
            k += 15;
        } else {
            *eobrun = 1 << r;
            if r != 0 {
                *eobrun += br.bits(r);
            }
            *eobrun -= 1;
            break;
        }
        k += 1;
    }
}

pub fn decode_ac_refine(br: &mut BitReader, ac: &HuffTable, ss: usize, se: usize, al: u32, eobrun: &mut u32, blk: &mut [i16; 64]) {
    let p1 = (1i32 << al) as i16;
    let m1 = (-1i32 << al) as i16;
    let refine = |br: &mut BitReader, c: &mut i16| {
        if br.bit() != 0 && (*c & p1) == 0 {
            *c = if *c >= 0 { c.wrapping_add(p1) } else { c.wrapping_add(m1) };
        }
    };
    let mut k = ss;
    if *eobrun == 0 {
        while k <= se {
            let rs = br.decode(ac) as u32;
            let mut r = (rs >> 4) as i32;
            let s = rs & 15;
            let mut val: i16 = 0;
            if s != 0 {
                val = if br.bit() != 0 { p1 } else { m1 };
            } else if r != 15 {
                *eobrun = 1 << r;
                if r != 0 {
                    *eobrun += br.bits(r as u32);
                }
                break;
            }
            loop {
                let pos = nat(k);
                if blk[pos] != 0 {
                    refine(br, &mut blk[pos]);
                } else {
                    r -= 1;
                    if r < 0 {
                        break;
                    }
                }
                k += 1;
                if k > se {
                    break;
                }
            }
            if s != 0 {
                blk[nat(k)] = val;
            }
            k += 1;
        }
    }
    if *eobrun > 0 {
        while k <= se {
            let pos = nat(k);
            if blk[pos] != 0 {
                refine(br, &mut blk[pos]);
            }
            k += 1;
        }
        *eobrun -= 1;
    }
}
