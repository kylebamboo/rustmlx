//! VP8 boolean (arithmetic) decoder, RFC 6386 section 7, with libwebp's end-of-data rule: the
//! first read past the end is tolerated and sets `eof`, which the frame decoder treats as an error.

pub(super) struct BoolReader<'a> {
    buf: &'a [u8],
    pos: usize,
    /// Current range minus one.
    range: u32,
    value: u64,
    bits: i32,
    pub(super) eof: bool,
}

impl<'a> BoolReader<'a> {
    pub(super) fn new(buf: &'a [u8]) -> Self {
        let mut r = Self { buf, pos: 0, range: 254, value: 0, bits: -8, eof: false };
        r.load();
        r
    }

    fn load(&mut self) {
        if self.pos < self.buf.len() {
            self.bits += 8;
            self.value = (self.value << 8) | self.buf[self.pos] as u64;
            self.pos += 1;
        } else if !self.eof {
            self.value <<= 8;
            self.bits += 8;
            self.eof = true;
        } else {
            self.bits = 0;
        }
    }

    /// One bit whose probability of being 0 is `prob / 256`.
    #[inline]
    pub(super) fn bit(&mut self, prob: u32) -> u32 {
        let mut range = self.range;
        if self.bits < 0 {
            self.load();
        }
        let pos = self.bits as u32;
        let split = (range * prob) >> 8;
        let value = (self.value >> pos) as u32;
        let bit = value > split;
        if bit {
            range -= split;
            self.value -= ((split + 1) as u64) << pos;
        } else {
            range = split + 1;
        }
        let shift = 7 ^ (31 - range.leading_zeros());
        range <<= shift;
        self.bits -= shift as i32;
        self.range = range - 1;
        bit as u32
    }

    /// `v` or `-v`, chosen by one equiprobable bit.
    #[inline]
    pub(super) fn signed(&mut self, v: i32) -> i32 {
        if self.bits < 0 {
            self.load();
        }
        let pos = self.bits as u32;
        let split = self.range >> 1;
        let value = (self.value >> pos) as u32;
        let mask = (split.wrapping_sub(value) as i32) >> 31;
        self.bits -= 1;
        self.range = self.range.wrapping_add(mask as u32) | 1;
        self.value -= (((split + 1) & mask as u32) as u64) << pos;
        (v ^ mask) - mask
    }

    pub(super) fn flag(&mut self) -> bool {
        self.bit(0x80) == 1
    }

    /// An unsigned `n`-bit literal, most significant bit first.
    pub(super) fn literal(&mut self, n: u32) -> u32 {
        (0..n).fold(0, |v, _| (v << 1) | self.bit(0x80))
    }

    /// An `n`-bit magnitude followed by a sign bit.
    pub(super) fn signed_literal(&mut self, n: u32) -> i32 {
        let v = self.literal(n) as i32;
        if self.flag() {
            -v
        } else {
            v
        }
    }
}
