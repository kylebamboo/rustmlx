//! Inline bit-packing helpers for `reference::gguf::repack_into_slices` (zero `&dyn Fn` vtable calls).

#[inline(always)]
pub(super) fn pack_s<F: Fn(usize) -> u8>(dst: &mut [u32], bits: usize, count: usize, v: F) {
    dst.fill(0);
    for e in 0..count {
        dst[e * bits / 32] |= (v(e) as u32) << ((e * bits) % 32);
    }
}

#[inline(always)]
pub(super) fn pack8_lo_hi(s: &[u8]) -> (u32, u32) {
    let lo = (s[0] as u32 & 0xf)
        | ((s[1] as u32 & 0xf) << 4)
        | ((s[2] as u32 & 0xf) << 8)
        | ((s[3] as u32 & 0xf) << 12)
        | ((s[4] as u32 & 0xf) << 16)
        | ((s[5] as u32 & 0xf) << 20)
        | ((s[6] as u32 & 0xf) << 24)
        | ((s[7] as u32 & 0xf) << 28);
    let hi = ((s[0] as u32) >> 4)
        | (((s[1] as u32) >> 4) << 4)
        | (((s[2] as u32) >> 4) << 8)
        | (((s[3] as u32) >> 4) << 12)
        | (((s[4] as u32) >> 4) << 16)
        | (((s[5] as u32) >> 4) << 20)
        | (((s[6] as u32) >> 4) << 24)
        | (((s[7] as u32) >> 4) << 28);
    (lo, hi)
}

#[inline(always)]
pub(super) fn pack16_q4(q: &[u8], dst: &mut [u32]) {
    let (l0, h0) = pack8_lo_hi(&q[0..8]);
    let (l1, h1) = pack8_lo_hi(&q[8..16]);
    dst[0] = l0;
    dst[1] = l1;
    dst[2] = h0;
    dst[3] = h1;
}

#[inline(always)]
pub(super) fn pack32_q4k(q: &[u8], dst: &mut [u32]) {
    let (l0, h0) = pack8_lo_hi(&q[0..8]);
    let (l1, h1) = pack8_lo_hi(&q[8..16]);
    let (l2, h2) = pack8_lo_hi(&q[16..24]);
    let (l3, h3) = pack8_lo_hi(&q[24..32]);
    dst[0] = l0;
    dst[1] = l1;
    dst[2] = l2;
    dst[3] = l3;
    dst[4] = h0;
    dst[5] = h1;
    dst[6] = h2;
    dst[7] = h3;
}

#[inline(always)]
pub(super) fn pack16_2bit(s: &[u8], shift: u32) -> u32 {
    let mut w = 0u32;
    for (i, &b) in s[..16].iter().enumerate() {
        w |= (((b >> shift) & 3) as u32) << (2 * i);
    }
    w
}
