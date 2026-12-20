//! VP8 key-frame (WebP lossy) decoder: frame header, per-macroblock intra modes and residuals,
//! reconstruction, loop filter, then libwebp's fancy-upsampled YUV to RGB (see `vp8_rgb`).
//! The structure follows RFC 6386 and libwebp, including its rule that a token partition that
//! runs dry mid-frame is an error.

use super::vp8_bool::BoolReader;
use super::vp8_dsp::{self as dsp, BPS};
use super::vp8_rgb;
use super::vp8_tables::{AC_TABLE, BMODE_PROBA, COEFF_PROBA, COEFF_UPDATE, DC_TABLE};
use crate::image::{bad, check_dims};
use crate::{Error, Result};

const ZIGZAG: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];
const BANDS: [usize; 17] = [0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 0];
const CAT3: &[u32] = &[173, 148, 140];
const CAT4: &[u32] = &[176, 155, 140, 135];
const CAT5: &[u32] = &[180, 157, 141, 134, 130];
const CAT6: &[u32] = &[254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129];
const Y_OFF: usize = BPS + 8;
const U_OFF: usize = Y_OFF + BPS * 16 + BPS;
const V_OFF: usize = U_OFF + 16;
const YUV_SIZE: usize = BPS * 17 + BPS * 9;
const SCAN: [usize; 16] = [0, 4, 8, 12, 4 * BPS, 4 * BPS + 4, 4 * BPS + 8, 4 * BPS + 12, 8 * BPS, 8 * BPS + 4, 8 * BPS + 8, 8 * BPS + 12, 12 * BPS, 12 * BPS + 4, 12 * BPS + 8, 12 * BPS + 12];

/// Dequantisation factors `[dc, ac]` of one segment.
#[derive(Clone, Copy, Default)]
struct Quant {
    y1: [i32; 2],
    y2: [i32; 2],
    uv: [i32; 2],
}

/// Loop-filter parameters of one macroblock.
#[derive(Clone, Copy, Default)]
struct FInfo {
    limit: i32,
    ilevel: i32,
    hev: i32,
    inner: bool,
}

/// Everything parsed for one macroblock.
struct MbData {
    coeffs: [i16; 384],
    is_i4x4: bool,
    imodes: [u8; 16],
    uvmode: u8,
    skip: bool,
    segment: usize,
    non_zero_y: u32,
    non_zero_uv: u32,
}

impl MbData {
    fn new() -> Self {
        MbData { coeffs: [0; 384], is_i4x4: false, imodes: [0; 16], uvmode: 0, skip: false, segment: 0, non_zero_y: 0, non_zero_uv: 0 }
    }
}

/// Non-zero flags of the blocks along a macroblock edge (top: per column, left: one for the row).
#[derive(Clone, Copy, Default)]
struct NzCtx {
    nz: u8,
    nz_dc: u8,
}

struct Header<'a> {
    br: BoolReader<'a>,
    parts: Vec<BoolReader<'a>>,
    use_segment: bool,
    update_map: bool,
    absolute_delta: bool,
    seg_quant: [i32; 4],
    seg_filter: [i32; 4],
    seg_proba: [u32; 3],
    simple: bool,
    level: i32,
    sharpness: i32,
    use_lf_delta: bool,
    ref_lf_delta: [i32; 4],
    mode_lf_delta: [i32; 4],
    probas: Vec<u8>,
    use_skip_proba: bool,
    skip_p: u32,
    dqm: [Quant; 4],
}

/// Check the 10-byte key-frame header and return `(width, height, first partition length)`. Shared
/// by decoding and by `dimensions()`, so both report the same error for the same file.
pub(super) fn frame_header(d: &[u8]) -> Result<(usize, usize, usize)> {
    if d.len() < 10 {
        return Err(bad("truncated WebP lossy header"));
    }
    let bits = d[0] as u32 | (d[1] as u32) << 8 | (d[2] as u32) << 16;
    let (key, profile, show, part_len) = (bits & 1 == 0, (bits >> 1) & 7, (bits >> 4) & 1, (bits >> 5) as usize);
    if profile > 3 {
        return Err(bad("bad WebP lossy profile"));
    }
    if show == 0 {
        return Err(Error::Unsupported("WebP lossy frame is not displayable".into()));
    }
    if !key {
        return Err(Error::Unsupported("WebP lossy frame is not a key frame".into()));
    }
    if d[3..6] != [0x9d, 0x01, 0x2a] {
        return Err(bad("bad WebP lossy start code"));
    }
    let w = (u16::from_le_bytes([d[6], d[7]]) & 0x3fff) as usize;
    let h = (u16::from_le_bytes([d[8], d[9]]) & 0x3fff) as usize;
    if w == 0 || h == 0 || part_len >= d.len() {
        return Err(bad("bad WebP lossy frame size"));
    }
    Ok((w, h, part_len))
}

fn parse_header<'a>(d: &'a [u8]) -> Result<(usize, usize, Header<'a>)> {
    let (w, h, part_len) = frame_header(d)?;
    let rest = &d[10..];
    if part_len > rest.len() {
        return Err(bad("truncated WebP lossy partition"));
    }
    let mut br = BoolReader::new(&rest[..part_len]);
    br.flag(); // colour space
    br.flag(); // clamp type
    let mut hd = Header {
        br: BoolReader::new(&[]),
        parts: Vec::new(),
        use_segment: false,
        update_map: false,
        absolute_delta: true,
        seg_quant: [0; 4],
        seg_filter: [0; 4],
        seg_proba: [255; 3],
        simple: false,
        level: 0,
        sharpness: 0,
        use_lf_delta: false,
        ref_lf_delta: [0; 4],
        mode_lf_delta: [0; 4],
        probas: COEFF_PROBA.to_vec(),
        use_skip_proba: false,
        skip_p: 0,
        dqm: [Quant::default(); 4],
    };
    hd.use_segment = br.flag();
    if hd.use_segment {
        hd.update_map = br.flag();
        if br.flag() {
            hd.absolute_delta = br.flag();
            for q in hd.seg_quant.iter_mut().take(4) {
                *q = if br.flag() { br.signed_literal(7) } else { 0 };
            }
            for f in hd.seg_filter.iter_mut().take(4) {
                *f = if br.flag() { br.signed_literal(6) } else { 0 };
            }
        }
        if hd.update_map {
            for p in hd.seg_proba.iter_mut().take(3) {
                *p = if br.flag() { br.literal(8) } else { 255 };
            }
        }
    }
    if br.eof {
        return Err(bad("bad WebP lossy segment header"));
    }
    hd.simple = br.flag();
    hd.level = br.literal(6) as i32;
    hd.sharpness = br.literal(3) as i32;
    hd.use_lf_delta = br.flag();
    if hd.use_lf_delta && br.flag() {
        for d in hd.ref_lf_delta.iter_mut().take(4) {
            if br.flag() {
                *d = br.signed_literal(6);
            }
        }
        for d in hd.mode_lf_delta.iter_mut().take(4) {
            if br.flag() {
                *d = br.signed_literal(6);
            }
        }
    }
    if br.eof {
        return Err(bad("bad WebP lossy filter header"));
    }
    // token partitions
    let buf = &rest[part_len..];
    let last = (1usize << br.literal(2)) - 1;
    if buf.len() < 3 * last {
        return Err(bad("truncated WebP lossy partitions"));
    }
    let (sizes, mut data) = buf.split_at(3 * last);
    for p in 0..last {
        let psize = (sizes[3 * p] as usize | (sizes[3 * p + 1] as usize) << 8 | (sizes[3 * p + 2] as usize) << 16).min(data.len());
        hd.parts.push(BoolReader::new(&data[..psize]));
        data = &data[psize..];
    }
    if data.is_empty() {
        return Err(bad("truncated WebP lossy partitions"));
    }
    hd.parts.push(BoolReader::new(data));
    // quantizers
    let base_q0 = br.literal(7) as i32;
    let mut delta = || if br.flag() { br.signed_literal(4) } else { 0 };
    let (dqy1_dc, dqy2_dc, dqy2_ac, dquv_dc, dquv_ac) = (delta(), delta(), delta(), delta(), delta());
    for i in 0..4 {
        let q = if hd.use_segment {
            hd.seg_quant[i] + if hd.absolute_delta { 0 } else { base_q0 }
        } else if i > 0 {
            hd.dqm[i] = hd.dqm[0];
            continue;
        } else {
            base_q0
        };
        let c = |v: i32, m: i32| v.clamp(0, m) as usize;
        let m = &mut hd.dqm[i];
        m.y1 = [DC_TABLE[c(q + dqy1_dc, 127)] as i32, AC_TABLE[c(q, 127)] as i32];
        m.y2 = [DC_TABLE[c(q + dqy2_dc, 127)] as i32 * 2, ((AC_TABLE[c(q + dqy2_ac, 127)] as i32 * 101581) >> 16).max(8)];
        m.uv = [DC_TABLE[c(q + dquv_dc, 117)] as i32, AC_TABLE[c(q + dquv_ac, 127)] as i32];
    }
    br.flag(); // update_proba, ignored
    for (i, p) in hd.probas.iter_mut().enumerate() {
        if br.bit(COEFF_UPDATE[i] as u32) == 1 {
            *p = br.literal(8) as u8;
        }
    }
    hd.use_skip_proba = br.flag();
    if hd.use_skip_proba {
        hd.skip_p = br.literal(8);
    }
    hd.br = br;
    Ok((w, h, hd))
}

fn parse_intra_row(hd: &mut Header, row: &mut [MbData], top: &mut [u8], left: &mut [u8; 4]) -> bool {
    for (x, mb) in row.iter_mut().enumerate() {
        let br = &mut hd.br;
        let top = &mut top[4 * x..4 * x + 4];
        mb.segment = 0;
        if hd.update_map {
            let p = hd.seg_proba;
            mb.segment = if br.bit(p[0]) == 0 { br.bit(p[1]) } else { br.bit(p[2]) + 2 } as usize;
        }
        mb.skip = if hd.use_skip_proba { br.bit(hd.skip_p) == 1 } else { false };
        mb.is_i4x4 = br.bit(145) == 0;
        if !mb.is_i4x4 {
            let ymode = if br.bit(156) == 1 {
                if br.bit(128) == 1 { 1 } else { 3 }
            } else if br.bit(163) == 1 {
                2
            } else {
                0
            };
            mb.imodes[0] = ymode;
            top.fill(ymode);
            left.fill(ymode);
        } else {
            for (y, l) in left.iter_mut().enumerate() {
                let mut ymode = *l;
                for t in top.iter_mut() {
                    let base = (*t as usize * 10 + ymode as usize) * 9;
                    let p = |i: usize| BMODE_PROBA[base + i] as u32;
                    ymode = if br.bit(p(0)) == 0 {
                        0
                    } else if br.bit(p(1)) == 0 {
                        1
                    } else if br.bit(p(2)) == 0 {
                        2
                    } else if br.bit(p(3)) == 0 {
                        if br.bit(p(4)) == 0 { 3 } else if br.bit(p(5)) == 0 { 4 } else { 5 }
                    } else if br.bit(p(6)) == 0 {
                        6
                    } else if br.bit(p(7)) == 0 {
                        7
                    } else if br.bit(p(8)) == 0 {
                        8
                    } else {
                        9
                    };
                    *t = ymode;
                }
                mb.imodes[4 * y..4 * y + 4].copy_from_slice(top);
                *l = ymode;
            }
        }
        mb.uvmode = if br.bit(142) == 0 {
            0
        } else if br.bit(114) == 0 {
            2
        } else if br.bit(183) == 1 {
            1
        } else {
            3
        };
    }
    !hd.br.eof
}

fn large_value(br: &mut BoolReader, p: &[u8]) -> i32 {
    let g = |br: &mut BoolReader, i: usize| br.bit(p[i] as u32) as i32;
    if g(br, 3) == 0 {
        if g(br, 4) == 0 {
            2
        } else {
            3 + g(br, 5)
        }
    } else if g(br, 6) == 0 {
        if g(br, 7) == 0 {
            5 + br.bit(159) as i32
        } else {
            let v = 7 + 2 * br.bit(165) as i32;
            v + br.bit(145) as i32
        }
    } else {
        let bit1 = g(br, 8);
        let bit0 = g(br, 9 + bit1 as usize);
        let cat = (2 * bit1 + bit0) as usize;
        let tab = [CAT3, CAT4, CAT5, CAT6][cat];
        let v = tab.iter().fold(0, |v, &t| v + v + br.bit(t) as i32);
        v + 3 + (8 << cat)
    }
}

/// Read the coefficients of one block of tree `t` starting at index `n`; returns the index after
/// the last non-zero coefficient.
fn get_coeffs(br: &mut BoolReader, probas: &[u8], t: usize, ctx: usize, dq: [i32; 2], mut n: usize, out: &mut [i16]) -> usize {
    let at = |n: usize, c: usize| ((t * 8 + BANDS[n]) * 3 + c) * 11;
    let mut p = at(n, ctx);
    while n < 16 {
        if br.bit(probas[p] as u32) == 0 {
            return n;
        }
        while br.bit(probas[p + 1] as u32) == 0 {
            n += 1;
            p = at(n, 0);
            if n == 16 {
                return 16;
            }
        }
        let next = at(n + 1, 0);
        let v;
        if br.bit(probas[p + 2] as u32) == 0 {
            v = 1;
            p = next + 11;
        } else {
            v = large_value(br, &probas[p..p + 11]);
            p = next + 22;
        }
        out[ZIGZAG[n]] = br.signed(v).wrapping_mul(dq[(n > 0) as usize]) as i16;
        n += 1;
    }
    16
}

fn nz_code_bits(nz_coeffs: u32, nz: usize, dc_nz: bool) -> u32 {
    (nz_coeffs << 2) | if nz > 3 { 3 } else if nz > 1 { 2 } else { dc_nz as u32 }
}

/// Parse the residuals of one macroblock; returns whether it has no coefficient at all.
fn parse_residuals(hd: &Header, mb: &mut MbData, top: &mut NzCtx, left: &mut NzCtx, br: &mut BoolReader) -> bool {
    let q = hd.dqm[mb.segment];
    let pr = &hd.probas[..];
    mb.coeffs.fill(0);
    let (first, ac_t);
    if !mb.is_i4x4 {
        let mut dc = [0i16; 16];
        let ctx = (top.nz_dc + left.nz_dc) as usize;
        let nz = get_coeffs(br, pr, 1, ctx, q.y2, 0, &mut dc);
        top.nz_dc = (nz > 0) as u8;
        left.nz_dc = top.nz_dc;
        if nz > 1 {
            dsp::transform_wht(&dc, &mut mb.coeffs);
        } else {
            let dc0 = ((dc[0] as i32 + 3) >> 3) as i16;
            for i in 0..16 {
                mb.coeffs[i * 16] = dc0;
            }
        }
        first = 1;
        ac_t = 0;
    } else {
        first = 0;
        ac_t = 3;
    }
    let (mut tnz, mut lnz) = (top.nz & 0x0f, left.nz & 0x0f);
    let mut non_zero_y = 0u32;
    for y in 0..4 {
        let mut l = lnz & 1;
        let mut nz_coeffs = 0u32;
        for x in 0..4 {
            let ctx = (l + (tnz & 1)) as usize;
            let o = (y * 4 + x) * 16;
            let nz = get_coeffs(br, pr, ac_t, ctx, q.y1, first, &mut mb.coeffs[o..o + 16]);
            l = (nz > first) as u8;
            tnz = (tnz >> 1) | (l << 7);
            nz_coeffs = nz_code_bits(nz_coeffs, nz, mb.coeffs[o] != 0);
        }
        tnz >>= 4;
        lnz = (lnz >> 1) | (l << 7);
        non_zero_y = (non_zero_y << 8) | nz_coeffs;
    }
    let mut out_t = tnz as u32;
    let mut out_l = (lnz >> 4) as u32;
    let mut non_zero_uv = 0u32;
    for ch in [0usize, 2] {
        let mut nz_coeffs = 0u32;
        let mut tnz = top.nz >> (4 + ch);
        let mut lnz = left.nz >> (4 + ch);
        for y in 0..2 {
            let mut l = lnz & 1;
            for x in 0..2 {
                let ctx = (l + (tnz & 1)) as usize;
                let o = (16 + ch * 2 + y * 2 + x) * 16;
                let nz = get_coeffs(br, pr, 2, ctx, q.uv, 0, &mut mb.coeffs[o..o + 16]);
                l = (nz > 0) as u8;
                tnz = (tnz >> 1) | (l << 3);
                nz_coeffs = nz_code_bits(nz_coeffs, nz, mb.coeffs[o] != 0);
            }
            tnz >>= 2;
            lnz = (lnz >> 1) | (l << 5);
        }
        non_zero_uv |= nz_coeffs << (4 * ch);
        out_t |= ((tnz as u32) << 4) << ch;
        out_l |= ((lnz & 0xf0) as u32) << ch;
    }
    top.nz = out_t as u8;
    left.nz = out_l as u8;
    mb.non_zero_y = non_zero_y;
    mb.non_zero_uv = non_zero_uv;
    (non_zero_y | non_zero_uv) == 0
}

fn do_transform(bits: u32, src: &[i16], d: &mut [u8], o: usize) {
    match bits >> 30 {
        3 => dsp::transform(src, d, o),
        2 => dsp::transform_ac3(src, d, o),
        1 => dsp::transform_dc(src, d, o),
        _ => {}
    }
}

fn do_uv_transform(bits: u32, src: &[i16], d: &mut [u8], o: usize) {
    if bits & 0xff != 0 {
        if bits & 0xaa != 0 {
            dsp::transform_uv(src, d, o);
        } else {
            dsp::transform_dc_uv(src, d, o);
        }
    }
}

fn check_mode(mb_x: usize, mb_y: usize, mode: u8) -> u8 {
    match (mode, mb_x == 0, mb_y == 0) {
        (0, true, true) => 6,
        (0, true, false) => 5,
        (0, false, true) => 4,
        _ => mode,
    }
}

/// The unfiltered decoded planes.
struct Planes {
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    ys: usize,
    uvs: usize,
}

/// Predict and reconstruct one macroblock row into `pl`; `top` holds the bottom rows of the row
/// above (per macroblock: 16 luma, 8 + 8 chroma).
fn reconstruct_row(row: &[MbData], mb_y: usize, mb_h: usize, top: &mut [[u8; 32]], pl: &mut Planes) {
    let mb_w = row.len();
    let mut b = vec![0u8; YUV_SIZE];
    for j in 0..16 {
        b[Y_OFF + j * BPS - 1] = 129;
    }
    for j in 0..8 {
        b[U_OFF + j * BPS - 1] = 129;
        b[V_OFF + j * BPS - 1] = 129;
    }
    if mb_y > 0 {
        b[Y_OFF - 1 - BPS] = 129;
        b[U_OFF - 1 - BPS] = 129;
        b[V_OFF - 1 - BPS] = 129;
    } else {
        b[Y_OFF - BPS - 1..Y_OFF - BPS + 20].fill(127);
        b[U_OFF - BPS - 1..U_OFF - BPS + 8].fill(127);
        b[V_OFF - BPS - 1..V_OFF - BPS + 8].fill(127);
    }
    for (mb_x, mb) in row.iter().enumerate() {
        if mb_x > 0 {
            for j in 0..17 {
                let at = Y_OFF + j * BPS - BPS;
                b.copy_within(at + 12..at + 16, at - 4);
            }
            for j in 0..9 {
                let (u, v) = (U_OFF + j * BPS - BPS, V_OFF + j * BPS - BPS);
                b.copy_within(u + 4..u + 8, u - 4);
                b.copy_within(v + 4..v + 8, v - 4);
            }
        }
        let mut bits = mb.non_zero_y;
        if mb_y > 0 {
            b[Y_OFF - BPS..Y_OFF - BPS + 16].copy_from_slice(&top[mb_x][..16]);
            b[U_OFF - BPS..U_OFF - BPS + 8].copy_from_slice(&top[mb_x][16..24]);
            b[V_OFF - BPS..V_OFF - BPS + 8].copy_from_slice(&top[mb_x][24..32]);
        }
        if mb.is_i4x4 {
            let tr = Y_OFF - BPS + 16;
            if mb_y > 0 {
                if mb_x >= mb_w - 1 {
                    let v = top[mb_x][15];
                    b[tr..tr + 4].fill(v);
                } else {
                    let nxt: [u8; 4] = [top[mb_x + 1][0], top[mb_x + 1][1], top[mb_x + 1][2], top[mb_x + 1][3]];
                    b[tr..tr + 4].copy_from_slice(&nxt);
                }
            }
            for k in 1..4 {
                b.copy_within(tr..tr + 4, tr + 4 * BPS * k);
            }
            for (n, sc) in SCAN.iter().enumerate() {
                let o = Y_OFF + sc;
                dsp::pred4(&mut b, o, mb.imodes[n]);
                do_transform(bits, &mb.coeffs[n * 16..], &mut b, o);
                bits <<= 2;
            }
        } else {
            dsp::pred_block(&mut b, Y_OFF, 16, check_mode(mb_x, mb_y, mb.imodes[0]));
            if bits != 0 {
                for (n, sc) in SCAN.iter().enumerate() {
                    do_transform(bits, &mb.coeffs[n * 16..], &mut b, Y_OFF + sc);
                    bits <<= 2;
                }
            }
        }
        let pf = check_mode(mb_x, mb_y, mb.uvmode);
        dsp::pred_block(&mut b, U_OFF, 8, pf);
        dsp::pred_block(&mut b, V_OFF, 8, pf);
        do_uv_transform(mb.non_zero_uv, &mb.coeffs[256..], &mut b, U_OFF);
        do_uv_transform(mb.non_zero_uv >> 8, &mb.coeffs[320..], &mut b, V_OFF);
        if mb_y < mb_h - 1 {
            top[mb_x][..16].copy_from_slice(&b[Y_OFF + 15 * BPS..Y_OFF + 15 * BPS + 16]);
            top[mb_x][16..24].copy_from_slice(&b[U_OFF + 7 * BPS..U_OFF + 7 * BPS + 8]);
            top[mb_x][24..32].copy_from_slice(&b[V_OFF + 7 * BPS..V_OFF + 7 * BPS + 8]);
        }
        for j in 0..16 {
            let at = (mb_y * 16 + j) * pl.ys + mb_x * 16;
            pl.y[at..at + 16].copy_from_slice(&b[Y_OFF + j * BPS..Y_OFF + j * BPS + 16]);
        }
        for j in 0..8 {
            let at = (mb_y * 8 + j) * pl.uvs + mb_x * 8;
            pl.u[at..at + 8].copy_from_slice(&b[U_OFF + j * BPS..U_OFF + j * BPS + 8]);
            pl.v[at..at + 8].copy_from_slice(&b[V_OFF + j * BPS..V_OFF + j * BPS + 8]);
        }
    }
}

/// Loop-filter strengths per segment and `is_i4x4`.
fn filter_strengths(hd: &Header) -> [[FInfo; 2]; 4] {
    let mut out = [[FInfo::default(); 2]; 4];
    for (s, row) in out.iter_mut().enumerate() {
        let base = if hd.use_segment { hd.seg_filter[s] + if hd.absolute_delta { 0 } else { hd.level } } else { hd.level };
        for (i4, info) in row.iter_mut().enumerate() {
            let mut level = base;
            if hd.use_lf_delta {
                level += hd.ref_lf_delta[0];
                if i4 == 1 {
                    level += hd.mode_lf_delta[0];
                }
            }
            let level = level.clamp(0, 63);
            if level > 0 {
                let mut il = level;
                if hd.sharpness > 0 {
                    il >>= if hd.sharpness > 4 { 2 } else { 1 };
                    il = il.min(9 - hd.sharpness);
                }
                let il = il.max(1);
                *info = FInfo { limit: 2 * level + il, ilevel: il, hev: if level >= 40 { 2 } else if level >= 15 { 1 } else { 0 }, inner: i4 == 1 };
            } else {
                info.inner = i4 == 1;
            }
        }
    }
    out
}

fn filter_mb(pl: &mut Planes, f: &FInfo, simple: bool, mb_x: usize, mb_y: usize) {
    if f.limit == 0 {
        return;
    }
    let (ys, uvs) = (pl.ys, pl.uvs);
    let yo = mb_y * 16 * ys + mb_x * 16;
    let uo = mb_y * 8 * uvs + mb_x * 8;
    if simple {
        if mb_x > 0 {
            dsp::simple_edge(&mut pl.y, yo, 1, ys, f.limit + 4);
        }
        if f.inner {
            for k in 1..4 {
                dsp::simple_edge(&mut pl.y, yo + 4 * k, 1, ys, f.limit);
            }
        }
        if mb_y > 0 {
            dsp::simple_edge(&mut pl.y, yo, ys, 1, f.limit + 4);
        }
        if f.inner {
            for k in 1..4 {
                dsp::simple_edge(&mut pl.y, yo + 4 * k * ys, ys, 1, f.limit);
            }
        }
        return;
    }
    let (il, hv) = (f.ilevel, f.hev);
    if mb_x > 0 {
        dsp::edge(&mut pl.y, yo, 1, ys, 16, f.limit + 4, il, hv, false);
        dsp::edge(&mut pl.u, uo, 1, uvs, 8, f.limit + 4, il, hv, false);
        dsp::edge(&mut pl.v, uo, 1, uvs, 8, f.limit + 4, il, hv, false);
    }
    if f.inner {
        for k in 1..4 {
            dsp::edge(&mut pl.y, yo + 4 * k, 1, ys, 16, f.limit, il, hv, true);
        }
        dsp::edge(&mut pl.u, uo + 4, 1, uvs, 8, f.limit, il, hv, true);
        dsp::edge(&mut pl.v, uo + 4, 1, uvs, 8, f.limit, il, hv, true);
    }
    if mb_y > 0 {
        dsp::edge(&mut pl.y, yo, ys, 1, 16, f.limit + 4, il, hv, false);
        dsp::edge(&mut pl.u, uo, uvs, 1, 8, f.limit + 4, il, hv, false);
        dsp::edge(&mut pl.v, uo, uvs, 1, 8, f.limit + 4, il, hv, false);
    }
    if f.inner {
        for k in 1..4 {
            dsp::edge(&mut pl.y, yo + 4 * k * ys, ys, 1, 16, f.limit, il, hv, true);
        }
        dsp::edge(&mut pl.u, uo + 4 * uvs, uvs, 1, 8, f.limit, il, hv, true);
        dsp::edge(&mut pl.v, uo + 4 * uvs, uvs, 1, 8, f.limit, il, hv, true);
    }
}

/// Image size of a lossy frame, from its header.
pub(super) fn decode(d: &[u8], max_px: usize) -> Result<(usize, usize, Vec<u8>)> {
    let (w, h, mut hd) = parse_header(d)?;
    check_dims(w, h, max_px)?;
    let (mb_w, mb_h) = ((w + 15) >> 4, (h + 15) >> 4);
    let mut pl = Planes { y: vec![0; mb_w * 16 * mb_h * 16], u: vec![0; mb_w * 8 * mb_h * 8], v: vec![0; mb_w * 8 * mb_h * 8], ys: mb_w * 16, uvs: mb_w * 8 };
    let strengths = filter_strengths(&hd);
    let filter_type = if hd.level == 0 { 0 } else if hd.simple { 1 } else { 2 };
    let mut finfo = vec![FInfo::default(); if filter_type > 0 { mb_w * mb_h } else { 0 }];
    let mut row: Vec<MbData> = (0..mb_w).map(|_| MbData::new()).collect();
    let mut top_modes = vec![0u8; 4 * mb_w];
    let mut top_nz = vec![NzCtx::default(); mb_w];
    let mut top_yuv = vec![[0u8; 32]; mb_w];
    let nparts = hd.parts.len();
    for mb_y in 0..mb_h {
        let mut left = [0u8; 4];
        let mut left_nz = NzCtx::default();
        if !parse_intra_row(&mut hd, &mut row, &mut top_modes, &mut left) {
            return Err(bad("truncated WebP lossy partition"));
        }
        let mut parts = std::mem::take(&mut hd.parts);
        let token = &mut parts[mb_y & (nparts - 1)];
        for (mb_x, mb) in row.iter_mut().enumerate() {
            let mut skip = hd.use_skip_proba && mb.skip;
            if !skip {
                skip = parse_residuals(&hd, mb, &mut top_nz[mb_x], &mut left_nz, token);
            } else {
                left_nz.nz = 0;
                top_nz[mb_x].nz = 0;
                if !mb.is_i4x4 {
                    left_nz.nz_dc = 0;
                    top_nz[mb_x].nz_dc = 0;
                }
                mb.non_zero_y = 0;
                mb.non_zero_uv = 0;
            }
            if filter_type > 0 {
                let mut f = strengths[mb.segment][mb.is_i4x4 as usize];
                f.inner |= !skip;
                finfo[mb_y * mb_w + mb_x] = f;
            }
            if token.eof {
                return Err(bad("truncated WebP lossy data"));
            }
        }
        hd.parts = parts;
        reconstruct_row(&row, mb_y, mb_h, &mut top_yuv, &mut pl);
    }
    if filter_type > 0 {
        for mb_y in 0..mb_h {
            for mb_x in 0..mb_w {
                filter_mb(&mut pl, &finfo[mb_y * mb_w + mb_x], filter_type == 1, mb_x, mb_y);
            }
        }
    }
    let rgb = vp8_rgb::to_rgb(w, h, &pl.y, pl.ys, &pl.u, &pl.v, pl.uvs);
    Ok((w, h, rgb))
}
