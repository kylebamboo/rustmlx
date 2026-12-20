//! GGUF encoders for `Q2_K`, `IQ4_NL`, and `IQ4_XS` (both plain and `--imatrix`-weighted).
//!
//! Pinned in `docs/FP_CONTRACT_GGUF_QUANT_IQ4_Q2.md`; mirrors the Homebrew GGUF reference build 1.1.1 / `ggml`
//! 1.2.0 (`1579b02`, AppleClang arm64) `quantize_q2_K`, `quantize_iq4_nl`, and `quantize_iq4_xs`.

use super::weighted::{make_qkx3, make_qp};
use super::{GROUP_MAX_EPS, make_qkx2, nearest_int, prepare, prepare_weights, scale16};
use crate::fp::f16_to_f32;
use crate::gguf::{GgufFormat, KVALUES_IQ4NL};
use crate::ops::ieee::{add, div, fma, mul, sqrt, sub};

// ---- Q2_K -----------------------------------------------------------------------------------

/// `Q2_K` super-blocks of `row`: 84 bytes per 256 values (`scales[16]`, `qs[64]`, `f16 d`, `f16 dmin`).
/// `quantize_row_q2_K_ref` without weights, `quantize_row_q2_K_impl` with them.
pub fn quantize_q2_k(row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    let fmt = GgufFormat::Q2K;
    let qw = prepare_weights(fmt, row, weights)?;
    let x = prepare(fmt, row)?;
    let mut out = Vec::with_capacity(x.len() / 256 * 84);
    for (b, blk) in x.as_chunks::<256>().0.iter().enumerate() {
        let mut big_l = [0u8; 256];
        let mut sc_bytes = [0u8; 16];
        let (d16, dmin16) = if let Some(qw) = &qw {
            let qw_blk = &qw[256 * b..256 * (b + 1)];
            let (mut scales, mut mins, mut sw) = ([0.0f32; 16], [0.0f32; 16], [0.0f32; 16]);
            let sum_x2 = blk.iter().fold(0.0f32, |s, &v| add(s, mul(v, v)));
            // Note: quantize_row_q2_K_impl uses sumx2 / QK_K (no factor of 2.0)
            let sigma2 = mul(sum_x2, 1.0 / 256.0);
            for j in 0..16 {
                let xs = &blk[16 * j..16 * j + 16];
                let w: [f32; 16] = std::array::from_fn(|l| mul(qw_blk[16 * j + l], sqrt(fma(xs[l], xs[l], sigma2))));
                sw[j] = w.iter().fold(0.0f32, |s, &v| add(s, v));
                let (s, m) = make_qkx3(xs, &w, 3, &mut big_l[16 * j..16 * j + 16]);
                if s.is_nan() || m.is_nan() {
                    return Err(format!("{}: block {b}: the scale search overflowed (input too large)", fmt.name()));
                }
                (scales[j], mins[j]) = (s, m);
            }
            let (mut ls, mut lm) = ([0u8; 16], [0u8; 16]);
            let dm = make_qp(&scales, &sw, 15, &mut ls);
            let mm = make_qp(&mins, &sw, 15, &mut lm);
            let d16 = scale16(fmt, dm, b, "d")?;
            let dmin16 = scale16(fmt, mm, b, "dmin")?;
            for j in 0..16 {
                // C: `y[i].scales[j] = Ls[j] | (Lm[j] << 4)` in uint8_t (`shl.16b` + `orr.16b`, no `& 0xf` on Ls[j])
                sc_bytes[j] = ls[j] | (lm[j] << 4);
            }
            (d16, dmin16)
        } else {
            let (mut scales, mut mins) = ([0.0f32; 16], [0.0f32; 16]);
            let (mut max_scale, mut max_min) = (0.0f32, 0.0f32);
            for j in 0..16 {
                let xs = &blk[16 * j..16 * j + 16];
                let w: [f32; 16] = std::array::from_fn(|l| xs[l].abs());
                let (s, m) = make_qkx2(xs, &w, 3, -0.5, 15, true, &mut big_l[16 * j..16 * j + 16]);
                if s.is_nan() || m.is_nan() {
                    return Err(format!("{}: block {b}: the scale search overflowed (input too large)", fmt.name()));
                }
                (scales[j], mins[j]) = (s, m);
                if s > max_scale {
                    max_scale = s;
                }
                if m > max_min {
                    max_min = m;
                }
            }
            let d16 = if max_scale > 0.0 {
                let iscale = div(15.0, max_scale);
                for j in 0..16 {
                    sc_bytes[j] = (nearest_int(mul(iscale, scales[j])) as u8) & 0xf;
                }
                scale16(fmt, div(max_scale, 15.0), b, "d")?
            } else {
                0
            };
            let dmin16 = if max_min > 0.0 {
                let iscale = div(15.0, max_min);
                for j in 0..16 {
                    sc_bytes[j] |= ((nearest_int(mul(iscale, mins[j])) as u8) & 0xf) << 4;
                }
                scale16(fmt, div(max_min, 15.0), b, "dmin")?
            } else {
                0
            };
            (d16, dmin16)
        };
        q2_k_final_and_pack(blk, d16, dmin16, &sc_bytes, &mut big_l, &mut out);
    }
    Ok(out)
}

fn q2_k_final_and_pack(x: &[f32; 256], d16: u16, dmin16: u16, sc_bytes: &[u8; 16], big_l: &mut [u8; 256], out: &mut Vec<u8>) {
    let d_f = f16_to_f32(d16);
    let dm_f = f16_to_f32(dmin16);
    for j in 0..16 {
        let dj = mul(d_f, (sc_bytes[j] & 0xf) as f32);
        if dj != 0.0 {
            let dm = mul(dm_f, (sc_bytes[j] >> 4) as f32);
            for ii in 0..16 {
                big_l[16 * j + ii] = nearest_int(div(add(x[16 * j + ii], dm), dj)).clamp(0, 3) as u8;
            }
        }
    }
    let mut qs = [0u8; 64];
    for h in 0..2 {
        let base = 128 * h;
        for l in 0..32 {
            qs[32 * h + l] = big_l[base + l]
                | (big_l[base + 32 + l] << 2)
                | (big_l[base + 64 + l] << 4)
                | (big_l[base + 96 + l] << 6);
        }
    }
    out.extend(sc_bytes);
    out.extend(qs);
    out.extend(d16.to_le_bytes());
    out.extend(dmin16.to_le_bytes());
}

// ---- IQ4_NL & IQ4_XS ------------------------------------------------------------------------

/// GGUF reference `best_index_int8(16, kvalues_iq4nl, x)`.
#[inline]
fn best_index_iq4nl(x: f32) -> u8 {
    if x <= KVALUES_IQ4NL[0] as f32 {
        return 0;
    }
    if x >= KVALUES_IQ4NL[15] as f32 {
        return 15;
    }
    let (mut ml, mut mu) = (0usize, 15usize);
    while mu - ml > 1 {
        let mav = (ml + mu) / 2;
        if x < KVALUES_IQ4NL[mav] as f32 {
            mu = mav;
        } else {
            ml = mav;
        }
    }
    if sub(x, KVALUES_IQ4NL[mu - 1] as f32) < sub(KVALUES_IQ4NL[mu] as f32, x) {
        (mu - 1) as u8
    } else {
        mu as u8
    }
}

/// Evaluate `(sumqx, sumq2)` for one 32-element sub-block at inverse scale `id`.
#[inline]
fn iq4_eval_pass(xb: &[f32], w: &[f32; 32], id: f32) -> (f32, f32) {
    let (mut sumqx, mut sumq2) = (0.0f32, 0.0f32);
    for j in 0..32 {
        let l = best_index_iq4nl(mul(id, xb[j]));
        let q = KVALUES_IQ4NL[l as usize] as f32;
        let wq = mul(w[j], q);
        sumqx = fma(wq, xb[j], sumqx);
        sumq2 = fma(wq, q, sumq2);
    }
    (sumqx, sumq2)
}

/// Optimal sub-block scale `d` from `quantize_row_iq4_nl_impl` (`ntry = 7`, as called by both
/// `quantize_iq4_nl` and `quantize_iq4_xs` in `ggml_quantize_chunk`).
fn iq4_subblock_scale(xb: &[f32], qw_sub: Option<&[f32]>, sigma2: f32) -> Result<f32, ()> {
    let w: [f32; 32] = match qw_sub {
        Some(qw) => std::array::from_fn(|j| mul(qw[j], sqrt(fma(xb[j], xb[j], sigma2)))),
        None => std::array::from_fn(|j| mul(xb[j], xb[j])),
    };
    let (mut amax, mut max) = (0.0f32, 0.0f32);
    for &v in xb {
        if v.abs() > amax {
            amax = v.abs();
            max = v;
        }
    }
    if amax < GROUP_MAX_EPS {
        return Ok(0.0);
    }
    let d0 = div(-max, -127.0);
    let id0 = div(1.0, d0);
    let (sumqx0, sumq20) = iq4_eval_pass(xb, &w, id0);
    let mut d = if sumq20 > 0.0 { div(sumqx0, sumq20) } else { 0.0 };
    let mut best = mul(d, sumqx0);
    for itry in -7i32..=7 {
        let id = div((itry - 127) as f32, max);
        let (sumqx, sumq2) = iq4_eval_pass(xb, &w, id);
        if sumq2 > 0.0 && mul(sumqx, sumqx) > mul(best, sumq2) {
            d = div(sumqx, sumq2);
            best = mul(d, sumqx);
        }
    }
    if d.is_nan() || sumqx0.is_nan() || sumq20.is_nan() {
        return Err(());
    }
    Ok(d)
}

/// `IQ4_NL` blocks of `row`: 18 bytes per 32 values (`f16 d`, `qs[16]`).
/// Matches `quantize_iq4_nl` (`ggml_quantize_chunk`, `ntry = 7`).
pub fn quantize_iq4_nl(row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    let fmt = GgufFormat::IQ4NL;
    let qw = prepare_weights(fmt, row, weights)?;
    let x = prepare(fmt, row)?;
    let mut out = Vec::with_capacity(x.len() / 32 * 18);
    for (b, blk) in x.as_chunks::<32>().0.iter().enumerate() {
        let (qw_sub, sigma2) = match &qw {
            Some(w) => {
                let sum_x2 = blk.iter().fold(0.0f32, |s, &v| fma(v, v, s));
                (Some(&w[32 * b..32 * (b + 1)]), mul(sum_x2, 2.0 / 32.0))
            }
            None => (None, 0.0),
        };
        let d = iq4_subblock_scale(blk, qw_sub, sigma2)
            .map_err(|()| format!("{}: block {b}: the scale search overflowed (input too large)", fmt.name()))?;
        let d16 = scale16(fmt, d, b, "d")?;
        let id = if d != 0.0 { div(1.0, d) } else { 0.0 };
        let mut l = [0u8; 32];
        for j in 0..32 {
            l[j] = best_index_iq4nl(mul(id, blk[j]));
        }
        out.extend(d16.to_le_bytes());
        out.extend((0..16).map(|j| l[j] | (l[j + 16] << 4)));
    }
    Ok(out)
}

/// `IQ4_XS` super-blocks of `row`: 136 bytes per 256 values (`f16 d`, `u16 scales_h`, `scales_l[4]`, `qs[128]`).
/// Matches `quantize_iq4_xs` (`ggml_quantize_chunk`, `ntry = 7`).
pub fn quantize_iq4_xs(row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    let fmt = GgufFormat::IQ4XS;
    let qw = prepare_weights(fmt, row, weights)?;
    let x = prepare(fmt, row)?;
    let mut out = Vec::with_capacity(x.len() / 256 * 136);
    for (b, blk) in x.as_chunks::<256>().0.iter().enumerate() {
        let sigma2 = if qw.is_some() {
            let sum_x2 = blk.iter().fold(0.0f32, |s, &v| fma(v, v, s));
            mul(sum_x2, 2.0 / 256.0)
        } else {
            0.0
        };
        let mut scales = [0.0f32; 8];
        let (mut amax_scale, mut max_scale) = (0.0f32, 0.0f32);
        for (ib, sc) in scales.iter_mut().enumerate() {
            let xb = &blk[32 * ib..32 * (ib + 1)];
            let qw_sub = qw.as_ref().map(|w| &w[256 * b + 32 * ib..256 * b + 32 * (ib + 1)]);
            let d = iq4_subblock_scale(xb, qw_sub, sigma2)
                .map_err(|()| format!("{}: block {b}: the scale search overflowed (input too large)", fmt.name()))?;
            *sc = d;
            if d.abs() > amax_scale {
                amax_scale = d.abs();
                max_scale = d;
            }
        }
        let d_f32 = mul(max_scale, -0.03125);
        let d16 = scale16(fmt, d_f32, b, "d")?;
        let id = if d_f32 != 0.0 { div(1.0, d_f32) } else { 0.0 };
        let mut scales_h = 0u16;
        let mut scales_l = [0u8; 4];
        let mut big_l = [0u8; 256];
        for (ib, &sc) in scales.iter().enumerate() {
            let l = nearest_int(mul(id, sc)).clamp(-32, 31);
            let dl = mul(d_f32, l as f32);
            let idl = if dl != 0.0 { div(1.0, dl) } else { 0.0 };
            for j in 0..32 {
                big_l[32 * ib + j] = best_index_iq4nl(mul(idl, blk[32 * ib + j]));
            }
            let u = (l + 32) as u8;
            scales_l[ib / 2] |= (u & 0xf) << (4 * (ib % 2));
            scales_h |= u16::from(u >> 4) << (2 * ib);
        }
        out.extend(d16.to_le_bytes());
        out.extend(scales_h.to_le_bytes());
        out.extend(scales_l);
        for i in 0..8 {
            let base = 32 * i;
            out.extend((0..16).map(|j| big_l[base + j] | (big_l[base + 16 + j] << 4)));
        }
    }
    Ok(out)
}
