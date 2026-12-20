//! `Q4_0`, `Q4_1`, `Q5_1`, and `Q3_K` GGUF block encoders (plain `_ref` and imatrix-weighted `_impl`
//! paths; `docs/FP_CONTRACT_GGUF_QUANT_EXT.md`).

use super::weighted::make_qkx3;
use super::{GROUP_MAX_EPS, make_qx, nearest_int, prepare, prepare_weights, scale16};
use crate::fp::f16_to_f32;
use crate::gguf::GgufFormat;
use crate::ops::ieee::{add, div, fma, mul, sqrt, sub};

// ---- Q4_0 -----------------------------------------------------------------------------------

/// Q4_0 blocks of `row`: 18 bytes per 32 values (`f16 d`, `qs[16]`).
/// `quantize_row_q4_0_ref` without weights. With weights, `quantize_row_q4_0_impl` (`row` is one
/// tensor row for `sigma2`).
pub fn quantize_q4_0(row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    let fmt = GgufFormat::Q4_0;
    let qw = prepare_weights(fmt, row, weights)?;
    let x = prepare(fmt, row)?;
    let mut out = Vec::with_capacity(x.len() / 32 * 18);
    let sigma2 = qw.as_ref().map(|_| {
        let sum_x2 = x.iter().fold(0.0f32, |s, &v| fma(v, v, s));
        div(sum_x2, x.len() as f32)
    });
    for (b, blk) in x.as_chunks::<32>().0.iter().enumerate() {
        let mut q = [0u8; 32];
        let d = match (&qw, sigma2) {
            (Some(qw), Some(sigma2)) => {
                let w: [f32; 32] = std::array::from_fn(|j| mul(qw[32 * b + j], sqrt(fma(blk[j], blk[j], sigma2))));
                let d = make_qx(blk, 8, Some(&w), &mut q);
                if d.is_nan() {
                    return Err(format!("{}: block {b}: the scale search overflowed (input too large)", fmt.name()));
                }
                d
            }
            _ => {
                let (mut amax, mut mx) = (0.0f32, 0.0f32);
                for &v in blk {
                    if amax < v.abs() {
                        amax = v.abs();
                        mx = v;
                    }
                }
                let d = mul(mx, -0.125);
                let id = if d != 0.0 { div(1.0, d) } else { 0.0 };
                for (o, &v) in q.iter_mut().zip(blk) {
                    *o = ((add(mul(v, id), 8.5) as i32 as i8).min(15)) as u8;
                }
                d
            }
        };
        out.extend(scale16(fmt, d, b, "d")?.to_le_bytes());
        out.extend((0..16).map(|j| (q[j] & 15) | ((q[j + 16] & 15) << 4)));
    }
    Ok(out)
}

// ---- Q4_1 / Q5_1 ----------------------------------------------------------------------------

/// Q4_1 blocks of `row`: 20 bytes per 32 values (`f16 d`, `f16 m`, `qs[16]`).
/// `quantize_row_q4_1_ref` without weights. With weights, `quantize_row_q4_1_impl` (`row` is one
/// tensor row for `sigma2`).
pub fn quantize_q4_1(row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    quantize_x_1(GgufFormat::Q4_1, row, weights)
}

/// Q5_1 blocks of `row`: 24 bytes per 32 values (`f16 d`, `f16 m`, `u32 qh`, `qs[16]`).
/// `quantize_row_q5_1_ref` without weights. With weights, `quantize_row_q5_1_impl` (`row` is one
/// tensor row for `sigma2`).
pub fn quantize_q5_1(row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    quantize_x_1(GgufFormat::Q5_1, row, weights)
}

/// The shared Q4_1 (`nmax = 15`) / Q5_1 (`nmax = 31`) encoder: the two reference functions differ
/// only in `nmax`, Q4_1's `MIN(15, (int8_t)(x + 0.5f))` clamp, and Q5_1's `qh` fifth bits.
fn quantize_x_1(fmt: GgufFormat, row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    let five = fmt == GgufFormat::Q5_1;
    let nmax: u8 = if five { 31 } else { 15 };
    let qw = prepare_weights(fmt, row, weights)?;
    let x = prepare(fmt, row)?;
    let mut out = Vec::with_capacity(x.len() / 32 * fmt.block_bytes());
    let sigma2 = qw.as_ref().map(|_| {
        let sum_x2 = x.iter().fold(0.0f32, |s, &v| fma(v, v, s));
        div(sum_x2, x.len() as f32)
    });
    for (b, blk) in x.as_chunks::<32>().0.iter().enumerate() {
        let mut q = [0u8; 32];
        let (d, min_val) = match (&qw, sigma2) {
            (Some(qw), Some(sigma2)) => {
                let w: [f32; 32] = std::array::from_fn(|j| mul(qw[32 * b + j], sqrt(fma(blk[j], blk[j], sigma2))));
                let (d, the_min) = make_qkx3(blk, &w, nmax as i32, &mut q);
                if d.is_nan() || the_min.is_nan() {
                    return Err(format!("{}: block {b}: the scale search overflowed (input too large)", fmt.name()));
                }
                (d, -the_min)
            }
            _ => {
                let (mut min, mut max) = (f32::MAX, -f32::MAX);
                for &v in blk {
                    if v < min {
                        min = v;
                    }
                    if v > max {
                        max = v;
                    }
                }
                let d = div(sub(max, min), nmax as f32);
                let id = if d != 0.0 { div(1.0, d) } else { 0.0 };
                for (o, &v) in q.iter_mut().zip(blk) {
                    let r = add(mul(sub(v, min), id), 0.5);
                    *o = if five { (r as i32) as u8 } else { ((r as i32 as i8).min(15)) as u8 };
                }
                (d, min)
            }
        };
        out.extend(scale16(fmt, d, b, "d")?.to_le_bytes());
        out.extend(scale16(fmt, min_val, b, "m")?.to_le_bytes());
        if five {
            let mut qh = 0u32;
            for j in 0..16 {
                qh |= u32::from((q[j] & 0x10) >> 4) << j;
                qh |= u32::from((q[j + 16] & 0x10) >> 4) << (j + 16);
            }
            out.extend(qh.to_le_bytes());
        }
        out.extend((0..16).map(|j| (q[j] & 15) | ((q[j + 16] & 15) << 4)));
    }
    Ok(out)
}

// ---- Q3_K -----------------------------------------------------------------------------------

/// `make_q3_quants(16, 4, x, l, do_rmse = true)` from `ggml-quants.c` (`quantize_row_q3_K_ref`).
fn make_q3(x: &[f32], l_out: &mut [u8]) -> f32 {
    let (mut amax, mut mx) = (0.0f32, 0.0f32);
    for &v in x {
        if v.abs() > amax {
            amax = v.abs();
            mx = v;
        }
    }
    if amax < GROUP_MAX_EPS {
        l_out.fill(0);
        return 0.0;
    }
    let iscale = div(-4.0, mx);
    let mut ls = [0i32; 16];
    let (mut sumlx, mut suml2) = (0.0f32, 0.0f32);
    for i in 0..16 {
        let v = x[i];
        let l = nearest_int(mul(iscale, v)).clamp(-4, 3);
        ls[i] = l;
        let w = mul(v, v);
        let lf = l as f32;
        sumlx = add(sumlx, mul(mul(w, v), lf));
        suml2 = add(suml2, mul(mul(w, lf), lf));
    }
    for _ in 0..5 {
        let mut changed = 0;
        for i in 0..16 {
            let v = x[i];
            let w = mul(v, v);
            let lf = ls[i] as f32;
            let slx = fma(-mul(v, w), lf, sumlx);
            if slx <= 0.0 || slx.is_nan() {
                continue;
            }
            let sl2 = fma(-mul(lf, w), lf, suml2);
            let new_l = nearest_int(div(mul(v, sl2), slx)).clamp(-4, 3);
            if new_l != ls[i] {
                let nf = new_l as f32;
                let slx2 = fma(mul(v, w), nf, slx);
                let sl22 = fma(mul(w, nf), nf, sl2);
                if sl22 > 0.0 && mul(suml2, mul(slx2, slx2)) > mul(mul(sumlx, sumlx), sl22) {
                    ls[i] = new_l;
                    sumlx = slx2;
                    suml2 = sl22;
                    changed += 1;
                }
            }
        }
        if changed == 0 {
            break;
        }
    }
    for (o, &l) in l_out.iter_mut().zip(&ls) {
        *o = (l + 4) as u8;
    }
    if suml2 > 0.0 { div(sumlx, suml2) } else { 0.0 }
}

/// Pack 16 unsigned 6-bit Q3_K scale codes `codes` (`s + 32` in `0..=63`) into `sc[12]`.
fn pack_q3_scales(codes: &[u8; 16]) -> [u8; 12] {
    let mut sc = [0u8; 12];
    for (j, &c) in codes.iter().enumerate() {
        let c = c & 63;
        if j < 8 {
            sc[j] = c & 0xf;
        } else {
            sc[j - 8] |= (c & 0xf) << 4;
        }
        sc[8 + (j % 4)] |= (c >> 4) << (2 * (j / 4));
    }
    sc
}

/// Unpack signed 6-bit scale `s - 32` (`-32..=31`) of sub-block `j` (`0..16`) from `sc[12]`.
fn unpack_q3_scale(sc: &[u8; 12], j: usize) -> i32 {
    let low4 = if j < 8 { sc[j] & 0xf } else { sc[j - 8] >> 4 };
    let high2 = (sc[8 + (j % 4)] >> (2 * (j / 4))) & 3;
    (low4 | (high2 << 4)) as i32 - 32
}

/// Final Q3_K quant recomputation and 110-byte super-block emission.
fn q3_k_finish_and_pack(x: &[f32; 256], d: u16, sc: &[u8; 12], big_l: &mut [u8; 256], out: &mut Vec<u8>) {
    for j in 0..16 {
        let dl = mul(f16_to_f32(d), unpack_q3_scale(sc, j) as f32);
        if dl == 0.0 {
            continue;
        }
        for i in 0..16 {
            big_l[16 * j + i] = (nearest_int(div(x[16 * j + i], dl)).clamp(-4, 3) + 4) as u8;
        }
    }
    let mut hmask = [0u8; 32];
    let mut m = 0usize;
    let mut hm = 1u8;
    for l in big_l.iter_mut() {
        if *l as i8 > 3 {
            hmask[m] |= hm;
            *l -= 4;
        }
        m += 1;
        if m == 32 {
            m = 0;
            hm = hm.wrapping_shl(1);
        }
    }
    let mut qs = [0u8; 64];
    for h in 0..2 {
        let lh = &big_l[128 * h..];
        for l in 0..32 {
            qs[32 * h + l] = (lh[l] & 3) | ((lh[32 + l] & 3) << 2) | ((lh[64 + l] & 3) << 4) | ((lh[96 + l] & 3) << 6);
        }
    }
    out.extend(hmask);
    out.extend(qs);
    out.extend(sc);
    out.extend(d.to_le_bytes());
}

/// Q3_K super-blocks of `row`: 110 bytes per 256 values (`quantize_row_q3_K_ref` without weights,
/// `quantize_row_q3_K_impl` with weights).
pub fn quantize_q3_k(row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    let fmt = GgufFormat::Q3K;
    let qw = prepare_weights(fmt, row, weights)?;
    let x = prepare(fmt, row)?;
    let mut out = Vec::with_capacity(x.len() / 256 * 110);
    if let Some(qw) = qw {
        for (b, (x, qw)) in x.as_chunks::<256>().0.iter().zip(qw.as_chunks::<256>().0).enumerate() {
            let mut big_l = [0u8; 256];
            let (mut scales, mut sw) = ([0.0f32; 16], [0.0f32; 16]);
            let sum_x2 = x.iter().fold(0.0f32, |s, &v| add(s, mul(v, v)));
            let sigma2 = div(mul(2.0, sum_x2), 256.0);
            for j in 0..16 {
                let xs = &x[16 * j..16 * j + 16];
                let w: [f32; 16] = std::array::from_fn(|l| mul(qw[16 * j + l], sqrt(fma(xs[l], xs[l], sigma2))));
                sw[j] = w.iter().fold(0.0f32, |s, &v| add(s, v));
                let s = make_qx(xs, 4, Some(&w), &mut big_l[16 * j..16 * j + 16]);
                if s.is_nan() {
                    return Err(format!("{}: block {b}: the scale search overflowed (input too large)", fmt.name()));
                }
                scales[j] = s;
            }
            let mut codes = [0u8; 16];
            let d_block = make_qx(&scales, 32, Some(&sw), &mut codes);
            if d_block.is_nan() {
                return Err(format!("{}: block {b}: the scale search overflowed (input too large)", fmt.name()));
            }
            let sc = pack_q3_scales(&codes);
            let d = scale16(fmt, d_block, b, "d")?;
            q3_k_finish_and_pack(x, d, &sc, &mut big_l, &mut out);
        }
        return Ok(out);
    }

    for (b, x) in x.as_chunks::<256>().0.iter().enumerate() {
        let mut big_l = [0u8; 256];
        let mut scales = [0.0f32; 16];
        let (mut max_scale, mut max_abs) = (0.0f32, 0.0f32);
        for j in 0..16 {
            let s = make_q3(&x[16 * j..16 * j + 16], &mut big_l[16 * j..16 * j + 16]);
            if s.is_nan() {
                return Err(format!("{}: block {b}: the scale search overflowed (input too large)", fmt.name()));
            }
            scales[j] = s;
            if s.abs() > max_abs {
                max_abs = s.abs();
                max_scale = s;
            }
        }
        let (sc, d) = if max_scale != 0.0 {
            let iscale = div(-32.0, max_scale);
            let codes: [u8; 16] = std::array::from_fn(|j| ((nearest_int(mul(iscale, scales[j])) as i8).clamp(-32, 31) + 32) as u8);
            (pack_q3_scales(&codes), scale16(fmt, div(1.0, iscale), b, "d")?)
        } else {
            ([0u8; 12], 0u16)
        };
        q3_k_finish_and_pack(x, d, &sc, &mut big_l, &mut out);
    }
    Ok(out)
}
