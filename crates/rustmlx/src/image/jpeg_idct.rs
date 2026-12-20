//! libjpeg-turbo's default reconstruction arithmetic: the `islow` integer IDCT (13-bit
//! constants, two passes, `DESCALE` rounding, the wrapping post-IDCT range-limit table), the
//! "fancy" triangle-filter chroma upsamplers (`h2v1`, `h1v2`, `h2v2`) with their bias
//! constants and box replication for other ratios, and the 16-bit fixed-point YCbCr -> RGB
//! tables. One measured difference from libjpeg-turbo: the reference applies the triangle
//! filters at every chroma width (edges clamp), where libjpeg-turbo replicates below width 3.

const CONST_BITS: i32 = 13;
const PASS1_BITS: i32 = 2;
const F_0_298: i32 = 2446;
const F_0_390: i32 = 3196;
const F_0_541: i32 = 4433;
const F_0_765: i32 = 6270;
const F_0_899: i32 = 7373;
const F_1_175: i32 = 9633;
const F_1_501: i32 = 12299;
const F_1_847: i32 = 15137;
const F_1_961: i32 = 16069;
const F_2_053: i32 = 16819;
const F_2_562: i32 = 20995;
const F_3_072: i32 = 25172;

fn descale(x: i32, n: i32) -> i32 {
    x.wrapping_add(1 << (n - 1)) >> n
}

/// The post-IDCT range limit: `x` is a centred sample (`pixel - 128`) masked to 10 bits.
fn range_limit(x: i32) -> u8 {
    let v = x & 1023;
    if v < 128 {
        (v + 128) as u8
    } else if v < 512 {
        255
    } else if v < 896 {
        0
    } else {
        (v - 896) as u8
    }
}

/// Inverse DCT of one block of quantised coefficients (natural order) into 8x8 samples.
pub fn idct_islow(coef: &[i16; 64], quant: &[u16; 64], out: &mut [u8], stride: usize) {
    let mut ws = [0i32; 64];
    let deq = |i: usize| (coef[i] as i32).wrapping_mul(quant[i] as i32);
    for c in 0..8 {
        if (1..8).all(|r| coef[r * 8 + c] == 0) {
            let dc = deq(c).wrapping_shl(PASS1_BITS as u32);
            for r in 0..8 {
                ws[r * 8 + c] = dc;
            }
            continue;
        }
        let v = |r: usize| deq(r * 8 + c);
        let [o0, o1, o2, o3, o4, o5, o6, o7] = butterfly([v(0), v(1), v(2), v(3), v(4), v(5), v(6), v(7)]);
        let sh = CONST_BITS - PASS1_BITS;
        ws[c] = descale(o0, sh);
        ws[8 + c] = descale(o1, sh);
        ws[16 + c] = descale(o2, sh);
        ws[24 + c] = descale(o3, sh);
        ws[32 + c] = descale(o4, sh);
        ws[40 + c] = descale(o5, sh);
        ws[48 + c] = descale(o6, sh);
        ws[56 + c] = descale(o7, sh);
    }
    let sh = CONST_BITS + PASS1_BITS + 3;
    for r in 0..8 {
        let w = &ws[r * 8..r * 8 + 8];
        let row = &mut out[r * stride..r * stride + 8];
        if w[1..].iter().all(|&x| x == 0) {
            let v = range_limit(descale(w[0], PASS1_BITS + 3));
            row.fill(v);
            continue;
        }
        let o = butterfly([w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]]);
        for (dst, &x) in row.iter_mut().zip(&o) {
            *dst = range_limit(descale(x, sh));
        }
    }
}

/// One 8-point pass of the islow IDCT, returning the unscaled outputs 0..8.
fn butterfly(v: [i32; 8]) -> [i32; 8] {
    // even part
    let (z2, z3) = (v[2], v[6]);
    let z1 = z2.wrapping_add(z3).wrapping_mul(F_0_541);
    let tmp2 = z1.wrapping_add(z3.wrapping_mul(-F_1_847));
    let tmp3 = z1.wrapping_add(z2.wrapping_mul(F_0_765));
    let tmp0 = v[0].wrapping_add(v[4]).wrapping_shl(CONST_BITS as u32);
    let tmp1 = v[0].wrapping_sub(v[4]).wrapping_shl(CONST_BITS as u32);
    let tmp10 = tmp0.wrapping_add(tmp3);
    let tmp13 = tmp0.wrapping_sub(tmp3);
    let tmp11 = tmp1.wrapping_add(tmp2);
    let tmp12 = tmp1.wrapping_sub(tmp2);
    // odd part
    let (mut t0, mut t1, mut t2, mut t3) = (v[7], v[5], v[3], v[1]);
    let mut z1 = t0.wrapping_add(t3);
    let mut z2 = t1.wrapping_add(t2);
    let mut z3 = t0.wrapping_add(t2);
    let mut z4 = t1.wrapping_add(t3);
    let z5 = z3.wrapping_add(z4).wrapping_mul(F_1_175);
    t0 = t0.wrapping_mul(F_0_298);
    t1 = t1.wrapping_mul(F_2_053);
    t2 = t2.wrapping_mul(F_3_072);
    t3 = t3.wrapping_mul(F_1_501);
    z1 = z1.wrapping_mul(-F_0_899);
    z2 = z2.wrapping_mul(-F_2_562);
    z3 = z3.wrapping_mul(-F_1_961);
    z4 = z4.wrapping_mul(-F_0_390);
    z3 = z3.wrapping_add(z5);
    z4 = z4.wrapping_add(z5);
    t0 = t0.wrapping_add(z1).wrapping_add(z3);
    t1 = t1.wrapping_add(z2).wrapping_add(z4);
    t2 = t2.wrapping_add(z2).wrapping_add(z3);
    t3 = t3.wrapping_add(z1).wrapping_add(z4);
    [
        tmp10.wrapping_add(t3),
        tmp11.wrapping_add(t2),
        tmp12.wrapping_add(t1),
        tmp13.wrapping_add(t0),
        tmp13.wrapping_sub(t0),
        tmp12.wrapping_sub(t1),
        tmp11.wrapping_sub(t2),
        tmp10.wrapping_sub(t3),
    ]
}

/// A decoded component plane (padded to whole blocks) and its real downsampled size.
pub struct Plane {
    pub data: Vec<u8>,
    pub stride: usize,
    pub w: usize,
    pub h: usize,
}

impl Plane {
    fn at(&self, x: usize, y: usize) -> i32 {
        self.data[y * self.stride + x] as i32
    }
}

/// Upsample `p` by integer factors `(fx, fy)` to `w x h`: triangle filters for 2x1, 1x2 and 2x2, replication otherwise.
pub fn upsample(p: &Plane, fx: usize, fy: usize, w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![0u8; w * h];
    let row_of = |y: isize| -> usize { y.clamp(0, p.h as isize - 1) as usize };
    match (fx, fy) {
        (1, 1) => {
            for y in 0..h {
                out[y * w..(y + 1) * w].copy_from_slice(&p.data[y * p.stride..y * p.stride + w]);
            }
        }
        (2, 1) => {
            for y in 0..h {
                let mut line = vec![0u8; 2 * p.w + 2];
                h2v1_line(|x| p.at(x.min(p.w - 1), y), p.w, &mut line);
                out[y * w..(y + 1) * w].copy_from_slice(&line[..w]);
            }
        }
        (1, 2) => {
            for y in 0..h {
                let (iy, v) = (y / 2, y % 2);
                let near = row_of(iy as isize);
                let far = row_of(if v == 0 { iy as isize - 1 } else { iy as isize + 1 });
                let bias = if v == 0 { 1 } else { 2 };
                for x in 0..w {
                    out[y * w + x] = ((p.at(x, near) * 3 + p.at(x, far) + bias) >> 2) as u8;
                }
            }
        }
        (2, 2) => {
            for y in 0..h {
                let (iy, v) = (y / 2, y % 2);
                let near = row_of(iy as isize);
                let far = row_of(if v == 0 { iy as isize - 1 } else { iy as isize + 1 });
                let mut line = vec![0u8; 2 * p.w + 2];
                h2v2_line(|x| p.at(x.min(p.w - 1), near) * 3 + p.at(x.min(p.w - 1), far), p.w, &mut line);
                out[y * w..(y + 1) * w].copy_from_slice(&line[..w]);
            }
        }
        _ => {
            for y in 0..h {
                let sy = (y / fy).min(p.h - 1);
                for x in 0..w {
                    out[y * w + x] = p.data[sy * p.stride + x / fx];
                }
            }
        }
    }
    out
}

fn h2v1_line(src: impl Fn(usize) -> i32, dw: usize, out: &mut [u8]) {
    let mut o = 0;
    let first = src(0);
    out[o] = first as u8;
    out[o + 1] = ((first * 3 + src(1) + 2) >> 2) as u8;
    o += 2;
    for i in 1..dw.saturating_sub(1) {
        let v = src(i) * 3;
        out[o] = ((v + src(i - 1) + 1) >> 2) as u8;
        out[o + 1] = ((v + src(i + 1) + 2) >> 2) as u8;
        o += 2;
    }
    let last = src(dw - 1);
    out[o] = ((last * 3 + src(dw.saturating_sub(2)) + 1) >> 2) as u8;
    out[o + 1] = last as u8;
}

fn h2v2_line(colsum: impl Fn(usize) -> i32, dw: usize, out: &mut [u8]) {
    let mut this = colsum(0);
    let mut next = colsum(1);
    out[0] = ((this * 4 + 8) >> 4) as u8;
    out[1] = ((this * 3 + next + 7) >> 4) as u8;
    let mut last = this;
    this = next;
    let mut o = 2;
    for i in 2..dw {
        next = colsum(i);
        out[o] = ((this * 3 + last + 8) >> 4) as u8;
        out[o + 1] = ((this * 3 + next + 7) >> 4) as u8;
        last = this;
        this = next;
        o += 2;
    }
    out[o] = ((this * 3 + last + 8) >> 4) as u8;
    out[o + 1] = ((this * 4 + 7) >> 4) as u8;
}

const SCALEBITS: i32 = 16;
const ONE_HALF: i32 = 1 << (SCALEBITS - 1);

fn clamp8(x: i32) -> u8 {
    x.clamp(0, 255) as u8
}

/// YCbCr -> RGB (JFIF, libjpeg's `jdcolor` tables) for one pixel.
pub fn ycc_to_rgb(y: u8, cb: u8, cr: u8) -> [u8; 3] {
    let (y, cb, cr) = (y as i32, cb as i32 - 128, cr as i32 - 128);
    let r = y + ((91881 * cr + ONE_HALF) >> SCALEBITS);
    let g = y + ((-22554 * cb + ONE_HALF - 46802 * cr) >> SCALEBITS);
    let b = y + ((116130 * cb + ONE_HALF) >> SCALEBITS);
    [clamp8(r), clamp8(g), clamp8(b)]
}
