//! YUV 4:2:0 to RGB8 as libwebp does it by default: "fancy" (triangle) chroma upsampling and its
//! fixed-point BT.601 conversion (`yuv.h`: 14-bit coefficients, 6 fractional bits).

fn mult_hi(v: i32, coeff: i32) -> i32 {
    (v * coeff) >> 8
}

fn clip8(v: i32) -> u8 {
    if v & !16383 == 0 {
        (v >> 6) as u8
    } else if v < 0 {
        0
    } else {
        255
    }
}

fn put(y: u8, u: i32, v: i32, out: &mut [u8]) {
    let y = mult_hi(y as i32, 19077);
    out[0] = clip8(y + mult_hi(v, 26149) - 14234);
    out[1] = clip8(y - mult_hi(u, 6419) - mult_hi(v, 13320) + 8708);
    out[2] = clip8(y + mult_hi(u, 33050) - 17685);
}

/// One output row from a pair of chroma rows (`top`, `cur`); `near_top` selects the row that is
/// closer to the upper chroma row (weights 3:1 towards `top`), else towards `cur`.
fn row(yrow: &[u8], top: (&[u8], &[u8]), cur: (&[u8], &[u8]), near_top: bool, w: usize, out: &mut [u8]) {
    let (near, far) = if near_top { (top, cur) } else { (cur, top) };
    let edge = |x: usize, o: &mut [u8], c: usize| {
        let u = (3 * near.0[c] as i32 + far.0[c] as i32 + 2) >> 2;
        let v = (3 * near.1[c] as i32 + far.1[c] as i32 + 2) >> 2;
        put(yrow[x], u, v, &mut o[x * 3..x * 3 + 3]);
    };
    edge(0, out, 0);
    let last_pair = (w - 1) >> 1;
    let calc = |tl: i32, t: i32, l: i32, c: i32| {
        let avg = tl + t + l + c + 8;
        let d12 = (avg + 2 * (t + l)) >> 3;
        let d03 = (avg + 2 * (tl + c)) >> 3;
        if near_top {
            ((d12 + tl) >> 1, (d03 + t) >> 1)
        } else {
            ((d03 + l) >> 1, (d12 + c) >> 1)
        }
    };
    for x in 1..=last_pair {
        let s = |a: &[u8], i: usize| a[i] as i32;
        let (u0, u1) = calc(s(top.0, x - 1), s(top.0, x), s(cur.0, x - 1), s(cur.0, x));
        let (v0, v1) = calc(s(top.1, x - 1), s(top.1, x), s(cur.1, x - 1), s(cur.1, x));
        put(yrow[2 * x - 1], u0, v0, &mut out[(2 * x - 1) * 3..(2 * x - 1) * 3 + 3]);
        put(yrow[2 * x], u1, v1, &mut out[2 * x * 3..2 * x * 3 + 3]);
    }
    if w & 1 == 0 {
        edge(w - 1, out, (w >> 1) - 1);
    }
}

/// Convert the planes (`ys` / `uvs` are the row strides) of a `w` x `h` picture to packed RGB.
pub(super) fn to_rgb(w: usize, h: usize, y: &[u8], ys: usize, u: &[u8], v: &[u8], uvs: usize) -> Vec<u8> {
    let uvh = h.div_ceil(2);
    let mut out = vec![0u8; w * h * 3];
    let crow = |r: usize| (&u[r * uvs..r * uvs + w.div_ceil(2)], &v[r * uvs..r * uvs + w.div_ceil(2)]);
    for r in 0..h {
        let (top, cur, near_top) = if r == 0 {
            (crow(0), crow(0), true)
        } else if r % 2 == 1 {
            let k = r.div_ceil(2);
            (crow(k - 1), crow(k.min(uvh - 1)), true)
        } else {
            (crow(r / 2 - 1), crow(r / 2), false)
        };
        row(&y[r * ys..r * ys + w], top, cur, near_top, w, &mut out[r * w * 3..(r + 1) * w * 3]);
    }
    out
}
