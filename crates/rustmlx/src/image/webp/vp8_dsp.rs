//! VP8 pixel kernels on a 32-byte-stride work buffer (as libwebp lays it out): inverse
//! transforms, intra predictors and the in-loop deblocking filters, RFC 6386 sections 12 to 15.

pub(super) const BPS: usize = 32;

fn clip8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

fn mul1(a: i32) -> i32 {
    ((a * 20091) >> 16) + a
}

fn mul2(a: i32) -> i32 {
    (a * 35468) >> 16
}

fn store(d: &mut [u8], at: usize, v: i32) {
    d[at] = clip8(d[at] as i32 + (v >> 3));
}

/// Full 4x4 inverse DCT added into `d` at `o`.
pub(super) fn transform(inp: &[i16], d: &mut [u8], o: usize) {
    let x = |i: usize| inp[i] as i32;
    let mut c = [0i32; 16];
    for i in 0..4 {
        let (a, b) = (x(i) + x(8 + i), x(i) - x(8 + i));
        let cc = mul2(x(4 + i)) - mul1(x(12 + i));
        let dd = mul1(x(4 + i)) + mul2(x(12 + i));
        c[4 * i..4 * i + 4].copy_from_slice(&[a + dd, b + cc, b - cc, a - dd]);
    }
    for i in 0..4 {
        let dc = c[i] + 4;
        let (a, b) = (dc + c[8 + i], dc - c[8 + i]);
        let cc = mul2(c[4 + i]) - mul1(c[12 + i]);
        let dd = mul1(c[4 + i]) + mul2(c[12 + i]);
        let r = o + i * BPS;
        store(d, r, a + dd);
        store(d, r + 1, b + cc);
        store(d, r + 2, b - cc);
        store(d, r + 3, a - dd);
    }
}

/// Inverse DCT of a block whose only non-zero coefficients are at indices 0, 1 and 4.
pub(super) fn transform_ac3(inp: &[i16], d: &mut [u8], o: usize) {
    let a = inp[0] as i32 + 4;
    let (c4, d4) = (mul2(inp[4] as i32), mul1(inp[4] as i32));
    let (c1, d1) = (mul2(inp[1] as i32), mul1(inp[1] as i32));
    for (y, dc, dd) in [(0, a + d4, d1), (1, a + c4, d1), (2, a - c4, d1), (3, a - d4, d1)] {
        let r = o + y * BPS;
        store(d, r, dc + dd);
        store(d, r + 1, dc + c1);
        store(d, r + 2, dc - c1);
        store(d, r + 3, dc - dd);
    }
}

/// Inverse DCT of a DC-only block.
pub(super) fn transform_dc(inp: &[i16], d: &mut [u8], o: usize) {
    let dc = inp[0] as i32 + 4;
    for j in 0..4 {
        for i in 0..4 {
            store(d, o + j * BPS + i, dc);
        }
    }
}

/// Chroma: the four 4x4 blocks of one plane.
pub(super) fn transform_uv(inp: &[i16], d: &mut [u8], o: usize) {
    transform(&inp[0..], d, o);
    transform(&inp[16..], d, o + 4);
    transform(&inp[32..], d, o + 4 * BPS);
    transform(&inp[48..], d, o + 4 * BPS + 4);
}

pub(super) fn transform_dc_uv(inp: &[i16], d: &mut [u8], o: usize) {
    for (k, off) in [0, 4, 4 * BPS, 4 * BPS + 4].into_iter().enumerate() {
        if inp[k * 16] != 0 {
            transform_dc(&inp[k * 16..], d, o + off);
        }
    }
}

/// Inverse Walsh-Hadamard transform of the Y2 block into the DC of the 16 luma blocks.
pub(super) fn transform_wht(inp: &[i16], out: &mut [i16]) {
    let x = |i: usize| inp[i] as i32;
    let mut t = [0i32; 16];
    for i in 0..4 {
        let (a0, a1) = (x(i) + x(12 + i), x(4 + i) + x(8 + i));
        let (a2, a3) = (x(4 + i) - x(8 + i), x(i) - x(12 + i));
        t[i] = a0 + a1;
        t[8 + i] = a0 - a1;
        t[4 + i] = a3 + a2;
        t[12 + i] = a3 - a2;
    }
    for i in 0..4 {
        let dc = t[i * 4] + 3;
        let (a0, a1) = (dc + t[3 + i * 4], t[1 + i * 4] + t[2 + i * 4]);
        let (a2, a3) = (t[1 + i * 4] - t[2 + i * 4], dc - t[3 + i * 4]);
        let o = i * 64;
        out[o] = ((a0 + a1) >> 3) as i16;
        out[o + 16] = ((a3 + a2) >> 3) as i16;
        out[o + 32] = ((a0 - a1) >> 3) as i16;
        out[o + 48] = ((a3 - a2) >> 3) as i16;
    }
}

/// Fill a `n`x`n` block.
fn put(d: &mut [u8], o: usize, n: usize, v: u8) {
    for j in 0..n {
        d[o + j * BPS..o + j * BPS + n].fill(v);
    }
}

fn true_motion(d: &mut [u8], o: usize, n: usize) {
    let tl = d[o - BPS - 1] as i32;
    for y in 0..n {
        let l = d[o + y * BPS - 1] as i32;
        for x in 0..n {
            d[o + y * BPS + x] = clip8(d[o - BPS + x] as i32 + l - tl);
        }
    }
}

/// 16x16 luma / 8x8 chroma predictors: 0 DC, 1 TM, 2 vertical, 3 horizontal, 4 DC without top,
/// 5 DC without left, 6 DC with neither.
pub(super) fn pred_block(d: &mut [u8], o: usize, n: usize, mode: u8) {
    let sh = if n == 16 { 5 } else { 4 };
    let top = |d: &[u8]| (0..n).map(|i| d[o - BPS + i] as u32).sum::<u32>();
    let left = |d: &[u8]| (0..n).map(|j| d[o + j * BPS - 1] as u32).sum::<u32>();
    match mode {
        0 => {
            let v = ((top(d) + left(d) + n as u32) >> sh) as u8;
            put(d, o, n, v)
        }
        1 => true_motion(d, o, n),
        2 => {
            for j in 0..n {
                d.copy_within(o - BPS..o - BPS + n, o + j * BPS);
            }
        }
        3 => {
            for j in 0..n {
                let v = d[o + j * BPS - 1];
                d[o + j * BPS..o + j * BPS + n].fill(v);
            }
        }
        4 => {
            let v = ((left(d) + n as u32 / 2) >> (sh - 1)) as u8;
            put(d, o, n, v)
        }
        5 => {
            let v = ((top(d) + n as u32 / 2) >> (sh - 1)) as u8;
            put(d, o, n, v)
        }
        _ => put(d, o, n, 0x80),
    }
}

fn avg3(a: u8, b: u8, c: u8) -> u8 {
    ((a as u32 + 2 * b as u32 + c as u32 + 2) >> 2) as u8
}

fn avg2(a: u8, b: u8) -> u8 {
    ((a as u32 + b as u32 + 1) >> 1) as u8
}

/// 4x4 luma predictors, libwebp numbering: 0 DC, 1 TM, 2 VE, 3 HE, 4 RD, 5 VR, 6 LD, 7 VL, 8 HD, 9 HU.
pub(super) fn pred4(d: &mut [u8], o: usize, mode: u8) {
    let t = |i: isize| d[(o as isize - BPS as isize + i) as usize];
    let l = |j: usize| d[o + j * BPS - 1];
    let (x, a, b, c, dd) = (t(-1), t(0), t(1), t(2), t(3));
    let (e, f, g, h) = (t(4), t(5), t(6), t(7));
    let (i, j, k, ll) = (l(0), l(1), l(2), l(3));
    let mut m = [[0u8; 4]; 4]; // m[y][x]
    match mode {
        0 => {
            let dc = ((4 + [a, b, c, dd, i, j, k, ll].iter().map(|&v| v as u32).sum::<u32>()) >> 3) as u8;
            m = [[dc; 4]; 4];
        }
        1 => {
            true_motion(d, o, 4);
            return;
        }
        2 => {
            let v = [avg3(x, a, b), avg3(a, b, c), avg3(b, c, dd), avg3(c, dd, e)];
            m = [v; 4];
        }
        3 => {
            let rows = [avg3(x, i, j), avg3(i, j, k), avg3(j, k, ll), avg3(k, ll, ll)];
            for y in 0..4 {
                m[y] = [rows[y]; 4];
            }
        }
        4 => {
            m[3][0] = avg3(j, k, ll);
            m[2][0] = avg3(i, j, k);
            m[3][1] = m[2][0];
            let v = avg3(x, i, j);
            (m[1][0], m[2][1], m[3][2]) = (v, v, v);
            let v = avg3(a, x, i);
            (m[0][0], m[1][1], m[2][2], m[3][3]) = (v, v, v, v);
            let v = avg3(b, a, x);
            (m[0][1], m[1][2], m[2][3]) = (v, v, v);
            let v = avg3(c, b, a);
            (m[0][2], m[1][3]) = (v, v);
            m[0][3] = avg3(dd, c, b);
        }
        5 => {
            let v = avg2(x, a);
            (m[0][0], m[2][1]) = (v, v);
            let v = avg2(a, b);
            (m[0][1], m[2][2]) = (v, v);
            let v = avg2(b, c);
            (m[0][2], m[2][3]) = (v, v);
            m[0][3] = avg2(c, dd);
            m[3][0] = avg3(k, j, i);
            m[2][0] = avg3(j, i, x);
            let v = avg3(i, x, a);
            (m[1][0], m[3][1]) = (v, v);
            let v = avg3(x, a, b);
            (m[1][1], m[3][2]) = (v, v);
            let v = avg3(a, b, c);
            (m[1][2], m[3][3]) = (v, v);
            m[1][3] = avg3(b, c, dd);
        }
        6 => {
            m[0][0] = avg3(a, b, c);
            let v = avg3(b, c, dd);
            (m[0][1], m[1][0]) = (v, v);
            let v = avg3(c, dd, e);
            (m[0][2], m[1][1], m[2][0]) = (v, v, v);
            let v = avg3(dd, e, f);
            (m[0][3], m[1][2], m[2][1], m[3][0]) = (v, v, v, v);
            let v = avg3(e, f, g);
            (m[1][3], m[2][2], m[3][1]) = (v, v, v);
            let v = avg3(f, g, h);
            (m[2][3], m[3][2]) = (v, v);
            m[3][3] = avg3(g, h, h);
        }
        7 => {
            m[0][0] = avg2(a, b);
            let v = avg2(b, c);
            (m[0][1], m[2][0]) = (v, v);
            let v = avg2(c, dd);
            (m[0][2], m[2][1]) = (v, v);
            let v = avg2(dd, e);
            (m[0][3], m[2][2]) = (v, v);
            m[1][0] = avg3(a, b, c);
            let v = avg3(b, c, dd);
            (m[1][1], m[3][0]) = (v, v);
            let v = avg3(c, dd, e);
            (m[1][2], m[3][1]) = (v, v);
            let v = avg3(dd, e, f);
            (m[1][3], m[3][2]) = (v, v);
            m[2][3] = avg3(e, f, g);
            m[3][3] = avg3(f, g, h);
        }
        8 => {
            let v = avg2(i, x);
            (m[0][0], m[1][2]) = (v, v);
            let v = avg2(j, i);
            (m[1][0], m[2][2]) = (v, v);
            let v = avg2(k, j);
            (m[2][0], m[3][2]) = (v, v);
            m[3][0] = avg2(ll, k);
            m[0][3] = avg3(a, b, c);
            m[0][2] = avg3(x, a, b);
            let v = avg3(i, x, a);
            (m[0][1], m[1][3]) = (v, v);
            let v = avg3(j, i, x);
            (m[1][1], m[2][3]) = (v, v);
            let v = avg3(k, j, i);
            (m[2][1], m[3][3]) = (v, v);
            m[3][1] = avg3(ll, k, j);
        }
        _ => {
            m[0][0] = avg2(i, j);
            let v = avg2(j, k);
            (m[0][2], m[1][0]) = (v, v);
            let v = avg2(k, ll);
            (m[1][2], m[2][0]) = (v, v);
            m[0][1] = avg3(i, j, k);
            let v = avg3(j, k, ll);
            (m[0][3], m[1][1]) = (v, v);
            let v = avg3(k, ll, ll);
            (m[1][3], m[2][1]) = (v, v);
            (m[2][2], m[2][3], m[3][0], m[3][1], m[3][2], m[3][3]) = (ll, ll, ll, ll, ll, ll);
        }
    }
    for (y, row) in m.iter().enumerate() {
        d[o + y * BPS..o + y * BPS + 4].copy_from_slice(row);
    }
}

// ---- loop filters, on a plane with an arbitrary stride -------------------------------------

fn sclip1(v: i32) -> i32 {
    v.clamp(-128, 127)
}

fn sclip2(v: i32) -> i32 {
    v.clamp(-16, 15)
}

fn px(p: &[u8], i: usize, step: usize, k: isize) -> i32 {
    p[(i as isize + k * step as isize) as usize] as i32
}

fn do_filter2(p: &mut [u8], i: usize, step: usize) {
    let (p1, p0, q0, q1) = (px(p, i, step, -2), px(p, i, step, -1), px(p, i, step, 0), px(p, i, step, 1));
    let a = 3 * (q0 - p0) + sclip1(p1 - q1);
    let (a1, a2) = (sclip2((a + 4) >> 3), sclip2((a + 3) >> 3));
    p[i - step] = clip8(p0 + a2);
    p[i] = clip8(q0 - a1);
}

fn do_filter4(p: &mut [u8], i: usize, step: usize) {
    let (p1, p0, q0, q1) = (px(p, i, step, -2), px(p, i, step, -1), px(p, i, step, 0), px(p, i, step, 1));
    let a = 3 * (q0 - p0);
    let (a1, a2) = (sclip2((a + 4) >> 3), sclip2((a + 3) >> 3));
    let a3 = (a1 + 1) >> 1;
    p[i - 2 * step] = clip8(p1 + a3);
    p[i - step] = clip8(p0 + a2);
    p[i] = clip8(q0 - a1);
    p[i + step] = clip8(q1 - a3);
}

fn do_filter6(p: &mut [u8], i: usize, step: usize) {
    let g = |k| px(p, i, step, k);
    let (p2, p1, p0, q0, q1, q2) = (g(-3), g(-2), g(-1), g(0), g(1), g(2));
    let a = sclip1(3 * (q0 - p0) + sclip1(p1 - q1));
    let (a1, a2, a3) = ((27 * a + 63) >> 7, (18 * a + 63) >> 7, (9 * a + 63) >> 7);
    p[i - 3 * step] = clip8(p2 + a3);
    p[i - 2 * step] = clip8(p1 + a2);
    p[i - step] = clip8(p0 + a1);
    p[i] = clip8(q0 - a1);
    p[i + step] = clip8(q1 - a2);
    p[i + 2 * step] = clip8(q2 - a3);
}

fn hev(p: &[u8], i: usize, step: usize, thresh: i32) -> bool {
    let g = |k| px(p, i, step, k);
    (g(-2) - g(-1)).abs() > thresh || (g(1) - g(0)).abs() > thresh
}

fn needs_filter(p: &[u8], i: usize, step: usize, t: i32) -> bool {
    let g = |k| px(p, i, step, k);
    4 * (g(-1) - g(0)).abs() + (g(-2) - g(1)).abs() <= t
}

fn needs_filter2(p: &[u8], i: usize, step: usize, t: i32, it: i32) -> bool {
    let g = |k| px(p, i, step, k);
    let (p3, p2, p1, p0, q0, q1, q2, q3) = (g(-4), g(-3), g(-2), g(-1), g(0), g(1), g(2), g(3));
    if 4 * (p0 - q0).abs() + (p1 - q1).abs() > t {
        return false;
    }
    (p3 - p2).abs() <= it && (p2 - p1).abs() <= it && (p1 - p0).abs() <= it && (q3 - q2).abs() <= it && (q2 - q1).abs() <= it && (q1 - q0).abs() <= it
}

/// Simple-filter one 16-pixel edge: `hs` crosses the edge, `vs` runs along it.
pub(super) fn simple_edge(p: &mut [u8], i: usize, hs: usize, vs: usize, thresh: i32) {
    let t2 = 2 * thresh + 1;
    for k in 0..16 {
        if needs_filter(p, i + k * vs, hs, t2) {
            do_filter2(p, i + k * vs, hs);
        }
    }
}

/// Complex-filter one edge of `size` pixels; `inner` selects the 4-tap inner-edge filter.
#[allow(clippy::too_many_arguments)]
pub(super) fn edge(p: &mut [u8], i: usize, hs: usize, vs: usize, size: usize, thresh: i32, ithresh: i32, hev_t: i32, inner: bool) {
    let t2 = 2 * thresh + 1;
    for k in 0..size {
        let at = i + k * vs;
        if needs_filter2(p, at, hs, t2, ithresh) {
            if hev(p, at, hs, hev_t) {
                do_filter2(p, at, hs);
            } else if inner {
                do_filter4(p, at, hs);
            } else {
                do_filter6(p, at, hs);
            }
        }
    }
}
