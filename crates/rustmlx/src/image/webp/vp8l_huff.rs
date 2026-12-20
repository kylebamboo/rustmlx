//! VP8L bit reader and canonical prefix codes.
//!
//! Bits are consumed least-significant first; a prefix code is assigned canonically (shortest
//! first, ties by symbol) and its bits arrive reversed, as in libwebp. A code is accepted when it
//! is complete or has exactly one symbol (which then costs zero bits); anything else is corrupt.

use crate::image::bad;
use crate::Result;

/// LSB-first bit reader; reading past the end yields zeros and sets [`Bits::eos`].
pub(super) struct Bits<'a> {
    d: &'a [u8],
    pos: usize,
    pub(super) eos: bool,
}

impl<'a> Bits<'a> {
    pub(super) fn new(d: &'a [u8]) -> Self {
        Self { d, pos: 0, eos: false }
    }

    /// The next 56 bits (zero padded past the end) without consuming them.
    #[inline]
    pub(super) fn peek(&self) -> u64 {
        let byte = self.pos >> 3;
        let mut w = [0u8; 8];
        if byte < self.d.len() {
            let n = (self.d.len() - byte).min(8);
            w[..n].copy_from_slice(&self.d[byte..byte + n]);
        }
        u64::from_le_bytes(w) >> (self.pos & 7)
    }

    /// A reader over the same data starting at bit `pos`.
    pub(super) fn at(&self, pos: usize) -> Bits<'a> {
        Bits { d: self.d, pos, eos: false }
    }

    pub(super) fn pos(&self) -> usize {
        self.pos
    }

    #[inline]
    pub(super) fn skip(&mut self, n: u32) {
        self.pos += n as usize;
        if self.pos > self.d.len() * 8 {
            self.eos = true;
        }
    }

    /// Read `n <= 32` bits.
    #[inline]
    pub(super) fn read(&mut self, n: u32) -> u32 {
        let v = (self.peek() & ((1u64 << n) - 1)) as u32;
        self.skip(n);
        v
    }
}

const ROOT_BITS: u32 = 8;
const MAX_LEN: usize = 15;

/// A decoded prefix code: a root table (at most 8 bits, sized to the longest code) plus canonical
/// tables for the longer codes. Small codes are small: memory follows the code, not the alphabet.
pub(super) struct Code {
    /// `(length << 12) | symbol`, 0 when the code is longer than the root.
    root: Vec<u16>,
    root_bits: u32,
    first_code: [u16; MAX_LEN + 1],
    first_index: [u16; MAX_LEN + 1],
    count: [u16; MAX_LEN + 1],
    sorted: Vec<u16>,
    /// The only symbol of a one-symbol code (read with zero bits).
    single: Option<u16>,
}

/// Validate per-symbol code lengths in one counting pass: `Ok(counts)` when the code is complete
/// or has exactly one symbol.
fn check(lengths: &[u8]) -> Result<[u16; MAX_LEN + 1]> {
    let mut count = [0u32; MAX_LEN + 1];
    for &l in lengths {
        if l as usize > MAX_LEN {
            return Err(bad("WebP prefix code too long"));
        }
        count[l as usize] += 1;
    }
    let used = lengths.len() as u32 - count[0];
    if used == 0 {
        return Err(bad("WebP prefix code has no symbols"));
    }
    if used > 1 {
        let mut open = 1i64;
        for &c in &count[1..] {
            open = (open << 1) - c as i64;
            if open < 0 {
                return Err(bad("WebP prefix code is over-subscribed"));
            }
        }
        if open != 0 {
            return Err(bad("WebP prefix code is incomplete"));
        }
    }
    let mut out = [0u16; MAX_LEN + 1];
    for (o, c) in out.iter_mut().zip(count) {
        *o = c as u16;
    }
    out[0] = 0;
    Ok(out)
}

impl Code {
    /// Validate only (no tables): what unused groups need.
    pub(super) fn validate(lengths: &[u8]) -> Result<()> {
        check(lengths).map(|_| ())
    }

    /// Build from per-symbol code lengths (`0` = unused); `Err` when incomplete or over-subscribed.
    pub(super) fn build(lengths: &[u8]) -> Result<Code> {
        let count = check(lengths)?;
        let used: usize = count.iter().map(|&c| c as usize).sum();
        // counting sort by (length, symbol)
        let mut next = [0usize; MAX_LEN + 2];
        for (len, &c) in count.iter().enumerate().skip(1) {
            next[len + 1] = next[len] + c as usize;
        }
        let mut sorted = vec![0u16; used];
        for (s, &l) in lengths.iter().enumerate() {
            if l > 0 {
                sorted[next[l as usize]] = s as u16;
                next[l as usize] += 1;
            }
        }
        let mut code = Code {
            root: Vec::new(),
            root_bits: 0,
            first_code: [0; MAX_LEN + 1],
            first_index: [0; MAX_LEN + 1],
            count,
            sorted,
            single: None,
        };
        if used == 1 {
            code.single = Some(code.sorted[0]);
            code.sorted = Vec::new();
            return Ok(code);
        }
        let (mut c, mut idx) = (0u32, 0u32);
        for (len, &n) in count.iter().enumerate().skip(1) {
            code.first_code[len] = c as u16;
            code.first_index[len] = idx as u16;
            c = (c + n as u32) << 1;
            idx += n as u32;
        }
        let max_len = (1..=MAX_LEN).rev().find(|&l| count[l] > 0).unwrap_or(1);
        code.root_bits = (max_len as u32).min(ROOT_BITS);
        let mut root = vec![0u16; 1 << code.root_bits];
        for (len, &n) in count.iter().enumerate().take(code.root_bits as usize + 1).skip(1) {
            for k in 0..n as u32 {
                let value = code.first_code[len] as u32 + k;
                let sym = code.sorted[(code.first_index[len] as u32 + k) as usize];
                let rev = value.reverse_bits() >> (32 - len);
                let mut i = rev as usize;
                while i < root.len() {
                    root[i] = ((len as u16) << 12) | sym;
                    i += 1 << len;
                }
            }
        }
        code.root = root;
        Ok(code)
    }

    #[inline]
    pub(super) fn read(&self, br: &mut Bits) -> u32 {
        if let Some(s) = self.single {
            return s as u32;
        }
        let bits = br.peek();
        let e = self.root[(bits & ((1 << self.root_bits) - 1)) as usize];
        if e != 0 {
            br.skip((e >> 12) as u32);
            return (e & 0xfff) as u32;
        }
        let mut c = 0u32;
        for len in 1..=MAX_LEN {
            c = (c << 1) | ((bits >> (len - 1)) & 1) as u32;
            let n = self.count[len] as u32;
            let f = self.first_code[len] as u32;
            if n > 0 && c >= f && c - f < n {
                br.skip(len as u32);
                return self.sorted[(self.first_index[len] as u32 + c - f) as usize] as u32;
            }
        }
        br.eos = true; // unreachable for a complete code
        0
    }
}
