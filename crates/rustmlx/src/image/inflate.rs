//! zlib / DEFLATE decoder (RFC 1950 / 1951) with a hard output cap.
//!
//! Canonical Huffman codes decode through a 9-bit lookup table with a bit-serial fallback for
//! longer codes. Every length, distance and table is checked, so corrupt input is an `Err`,
//! never a panic, and the output never grows past `max_out` bytes.

use super::{bad, Result};

const FAST_BITS: u32 = 9;

struct Bits<'a> {
    b: &'a [u8],
    pos: usize,
    acc: u64,
    n: u32,
}

impl<'a> Bits<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self { b, pos: 0, acc: 0, n: 0 }
    }

    /// Top up to at least 32 buffered bits (zeros past the end; `overrun` reports it).
    fn fill(&mut self) {
        while self.n <= 56 {
            let byte = self.b.get(self.pos).copied().unwrap_or(0);
            self.pos += 1;
            self.acc |= (byte as u64) << self.n;
            self.n += 8;
        }
    }

    fn overrun(&self) -> bool {
        // bytes consumed past the end that were actually used (buffered bits not yet read are fine)
        self.pos.saturating_sub(self.b.len()) * 8 > self.n as usize
    }

    fn get(&mut self, k: u32) -> Result<u32> {
        if k == 0 {
            return Ok(0);
        }
        if self.n < k {
            self.fill();
        }
        let v = (self.acc & ((1u64 << k) - 1)) as u32;
        self.acc >>= k;
        self.n -= k;
        if self.overrun() {
            return Err(bad("deflate stream truncated"));
        }
        Ok(v)
    }

    fn align_byte(&mut self) {
        let r = self.n % 8;
        self.acc >>= r;
        self.n -= r;
    }
}

/// A canonical Huffman decoding table.
struct Huff {
    /// `fast[bits]` = `(symbol << 4) | length` for codes of at most FAST_BITS bits, 0 if longer.
    fast: Vec<u16>,
    /// number of codes per length 1..=15
    count: [u16; 16],
    /// symbols sorted by (length, value)
    sorted: Vec<u16>,
}

impl Huff {
    fn new(lengths: &[u8]) -> Result<Self> {
        let mut count = [0u16; 16];
        for &l in lengths {
            if l > 15 {
                return Err(bad("deflate code length above 15"));
            }
            count[l as usize] += 1;
        }
        count[0] = 0;
        // over-subscribed sets are corrupt; incomplete ones are legal (single-code distance trees)
        let mut left: i32 = 1;
        for &c in &count[1..] {
            left = left * 2 - c as i32;
            if left < 0 {
                return Err(bad("deflate Huffman code over-subscribed"));
            }
        }
        let mut offs = [0u16; 17];
        for l in 1..16 {
            offs[l + 1] = offs[l] + count[l];
        }
        let mut sorted = vec![0u16; offs[16] as usize];
        for (sym, &l) in lengths.iter().enumerate() {
            if l != 0 {
                sorted[offs[l as usize] as usize] = sym as u16;
                offs[l as usize] += 1;
            }
        }
        // fast table: walk codes in canonical order
        let mut fast = vec![0u16; 1 << FAST_BITS];
        let mut code: u32 = 0;
        let mut k = 0usize;
        for len in 1..=15u32 {
            for _ in 0..count[len as usize] {
                if len <= FAST_BITS {
                    // codes are stored MSB-first; the bit reader is LSB-first, so reverse
                    let rev = reverse(code, len);
                    let step = 1u32 << len;
                    let mut i = rev;
                    while i < (1 << FAST_BITS) {
                        fast[i as usize] = (sorted[k] << 4) | len as u16;
                        i += step;
                    }
                }
                code += 1;
                k += 1;
            }
            code <<= 1;
        }
        Ok(Self { fast, count, sorted })
    }

    fn decode(&self, br: &mut Bits) -> Result<u16> {
        if br.n < 16 {
            br.fill();
        }
        let e = self.fast[(br.acc & ((1 << FAST_BITS) - 1)) as usize];
        if e != 0 {
            let len = (e & 15) as u32;
            br.acc >>= len;
            br.n -= len;
            if br.overrun() {
                return Err(bad("deflate stream truncated"));
            }
            return Ok(e >> 4);
        }
        // bit-serial canonical decode
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: i32 = 0;
        for len in 1..16 {
            code |= br.get(1)? as i32;
            let c = self.count[len] as i32;
            if code - first < c {
                return self.sorted.get((index + code - first) as usize).copied().ok_or_else(|| bad("deflate bad code"));
            }
            index += c;
            first = (first + c) << 1;
            code <<= 1;
        }
        Err(bad("deflate invalid Huffman code"))
    }
}

fn reverse(mut v: u32, len: u32) -> u32 {
    let mut r = 0;
    for _ in 0..len {
        r = (r << 1) | (v & 1);
        v >>= 1;
    }
    r
}

const LEN_BASE: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
const CL_ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

/// Decode a zlib stream (2-byte header, DEFLATE data; the Adler-32 trailer is not checked, as the
/// common PNG decoders do not reject on it). Output past `max_out` bytes is an error.
pub fn zlib_decompress(data: &[u8], max_out: usize) -> Result<Vec<u8>> {
    if data.len() < 2 {
        return Err(bad("zlib stream too short"));
    }
    let (cmf, flg) = (data[0], data[1]);
    if cmf & 15 != 8 || !((cmf as u16) << 8 | flg as u16).is_multiple_of(31) {
        return Err(bad("bad zlib header"));
    }
    if flg & 0x20 != 0 {
        return Err(bad("zlib preset dictionary not supported"));
    }
    inflate(&data[2..], max_out)
}

/// Decode raw DEFLATE data.
pub fn inflate(data: &[u8], max_out: usize) -> Result<Vec<u8>> {
    let mut out: Vec<u8> = Vec::with_capacity(max_out.min(1 << 24));
    let mut br = Bits::new(data);
    let fixed = || -> Result<(Huff, Huff)> {
        let mut l = [0u8; 288];
        l[..144].fill(8);
        l[144..256].fill(9);
        l[256..280].fill(7);
        l[280..].fill(8);
        Ok((Huff::new(&l)?, Huff::new(&[5u8; 30])?))
    };
    loop {
        let last = br.get(1)?;
        let kind = br.get(2)?;
        match kind {
            0 => {
                br.align_byte();
                let len = br.get(16)? as usize;
                let nlen = br.get(16)? as usize;
                if len != (!nlen & 0xffff) {
                    return Err(bad("deflate stored block length check failed"));
                }
                if out.len() + len > max_out {
                    return Err(bad("decompressed data larger than expected"));
                }
                for _ in 0..len {
                    out.push(br.get(8)? as u8);
                }
            }
            1 | 2 => {
                let (lit, dist) = if kind == 1 { fixed()? } else { dynamic(&mut br)? };
                block(&mut br, &lit, &dist, &mut out, max_out)?;
            }
            _ => return Err(bad("deflate reserved block type")),
        }
        if last == 1 {
            return Ok(out);
        }
    }
}

fn dynamic(br: &mut Bits) -> Result<(Huff, Huff)> {
    let hlit = br.get(5)? as usize + 257;
    let hdist = br.get(5)? as usize + 1;
    let hclen = br.get(4)? as usize + 4;
    if hlit > 286 || hdist > 30 {
        return Err(bad("deflate too many codes"));
    }
    let mut cl = [0u8; 19];
    for &i in CL_ORDER.iter().take(hclen) {
        cl[i] = br.get(3)? as u8;
    }
    let clh = Huff::new(&cl)?;
    let mut lens = vec![0u8; hlit + hdist];
    let mut i = 0;
    while i < lens.len() {
        let sym = clh.decode(br)?;
        let (val, rep) = match sym {
            0..=15 => (sym as u8, 1),
            16 => {
                if i == 0 {
                    return Err(bad("deflate repeat with no previous length"));
                }
                (lens[i - 1], 3 + br.get(2)? as usize)
            }
            17 => (0, 3 + br.get(3)? as usize),
            18 => (0, 11 + br.get(7)? as usize),
            _ => return Err(bad("deflate bad code-length symbol")),
        };
        if i + rep > lens.len() {
            return Err(bad("deflate code lengths overflow"));
        }
        lens[i..i + rep].fill(val);
        i += rep;
    }
    if lens[256] == 0 {
        return Err(bad("deflate block has no end-of-block code"));
    }
    Ok((Huff::new(&lens[..hlit])?, Huff::new(&lens[hlit..])?))
}

fn block(br: &mut Bits, lit: &Huff, dist: &Huff, out: &mut Vec<u8>, max_out: usize) -> Result<()> {
    loop {
        let sym = lit.decode(br)? as usize;
        if sym < 256 {
            if out.len() >= max_out {
                return Err(bad("decompressed data larger than expected"));
            }
            out.push(sym as u8);
            continue;
        }
        if sym == 256 {
            return Ok(());
        }
        let li = sym - 257;
        if li >= 29 {
            return Err(bad("deflate bad length symbol"));
        }
        let len = LEN_BASE[li] as usize + br.get(LEN_EXTRA[li] as u32)? as usize;
        let di = dist.decode(br)? as usize;
        if di >= 30 {
            return Err(bad("deflate bad distance symbol"));
        }
        let d = DIST_BASE[di] as usize + br.get(DIST_EXTRA[di] as u32)? as usize;
        if d > out.len() {
            return Err(bad("deflate distance before start of output"));
        }
        if out.len() + len > max_out {
            return Err(bad("decompressed data larger than expected"));
        }
        let start = out.len() - d;
        for k in 0..len {
            let v = out[start + k];
            out.push(v);
        }
    }
}
