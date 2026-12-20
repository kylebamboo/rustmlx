//! The imatrix-weighted Q4_K / Q5_K encoders (`quantize_row_q{4,5}_K_impl`), split from
//! `gguf_quant.rs`.

use super::{GROUP_MAX_EPS, TENTH, cmax, nearest_int, q45_k_final, q45_k_pack, scale16};
use crate::gguf::GgufFormat;
use crate::ops::ieee::{add, div, fma, mul, sqrt, sub};

// ---- Q4_K / Q5_K with importance weights (`quantize_row_q{4,5}_K_impl`) -------------------

/// GGUF reference `make_qkx3_quants` for `N` (`32` for Q4_K/Q5_K/Q5_1, `16` for Q2_K), rmin = -0.9,
/// rdelta = 0.05, nstep = 36, use_mad = false, with explicit weights; nmax 3 (Q2_K), 15 (Q4_K)
/// or 31 (Q5_K/Q5_1). Writes `l_out[..N]`, returns `(scale, the_min)`.
pub(super) fn make_qkx3<const N: usize>(x: &[f32], w: &[f32; N], nmax: i32, l_out: &mut [u8]) -> (f32, f32) {
    const RMIN: f32 = -0.9;
    const RDELTA: f32 = 0.05;
    let (mut min, mut max) = (x[0], x[0]);
    let mut sum_w = w[0];
    let mut sum_x = mul(sum_w, x[0]);
    for i in 1..N {
        if x[i] < min {
            min = x[i];
        }
        if x[i] > max {
            max = x[i];
        }
        sum_w = add(sum_w, w[i]);
        sum_x = fma(w[i], x[i], sum_x);
    }
    if min > 0.0 {
        min = 0.0;
    }
    if max <= min {
        l_out[..N].fill(0);
        return (0.0, -min);
    }
    let iscale = div(nmax as f32, sub(max, min));
    let mut scale = div(1.0, iscale);
    let mut best = 0.0f32;
    for i in 0..N {
        let l = nearest_int(mul(iscale, sub(x[i], min))).clamp(0, nmax);
        l_out[i] = l as u8;
        let diff = sub(fma(scale, l as f32, min), x[i]);
        best = fma(w[i], mul(diff, diff), best);
    }
    let mut laux = [0u8; N];
    for is in 0..=36 {
        // with the current `min`: an accepted candidate replaces it for the later ones
        let iscale = div(add(fma(is as f32, RDELTA, RMIN), nmax as f32), sub(max, min));
        let (mut sum_l, mut sum_l2, mut sum_xl) = (0.0f32, 0.0f32, 0.0f32);
        for i in 0..N {
            let v = mul(iscale, sub(x[i], min));
            let l = if v > 0.0 { nearest_int(if v < nmax as f32 { v } else { nmax as f32 }) } else { 0 };
            laux[i] = l as u8;
            let lf = l as f32;
            sum_l = fma(w[i], lf, sum_l);
            let t = mul(w[i], lf);
            sum_l2 = fma(t, lf, sum_l2);
            sum_xl = fma(t, x[i], sum_xl);
        }
        let dd = fma(sum_w, sum_l2, -mul(sum_l, sum_l));
        if dd > 0.0 {
            let mut this_scale = div(fma(sum_w, sum_xl, -mul(sum_x, sum_l)), dd);
            let mut this_min = div(fma(sum_l2, sum_x, -mul(sum_l, sum_xl)), dd);
            if this_min > 0.0 {
                this_min = 0.0;
                this_scale = div(sum_xl, sum_l2);
            }
            let mut cur = 0.0f32;
            for i in 0..N {
                let diff = sub(fma(this_scale, laux[i] as f32, this_min), x[i]);
                cur = fma(w[i], mul(diff, diff), cur);
            }
            if cur < best {
                l_out[..N].copy_from_slice(&laux);
                best = cur;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    (scale, -min)
}

/// GGUF reference `make_qp_quants` for `N` (`8` with `nmax = 63` for Q4_K/Q5_K, `16` with `nmax = 15`
/// for Q2_K): the weighted codes of sub-block scales (or mins) `v` with weights `w`. Writes the
/// codes as the C `uint8_t` stores them (low 8 bits), returns the super-block scale.
pub(super) fn make_qp<const N: usize>(v: &[f32; N], w: &[f32; N], nmax: i32, l_out: &mut [u8; N]) -> f32 {
    let max = v.iter().fold(0.0f32, |m, &x| cmax(m, x));
    if max < GROUP_MAX_EPS {
        l_out.fill(0);
        return 0.0;
    }
    let mut iscale = div(nmax as f32, max);
    for j in 0..N {
        l_out[j] = nearest_int(mul(iscale, v[j])) as u8;
    }
    // `x - scale*L` is fused as fma(-scale, L, x), with -scale computed as -1/iscale
    let ns = div(-1.0, iscale);
    let mut best = 0.0f32;
    for j in 0..N {
        let e = fma(ns, l_out[j] as f32, v[j]);
        best = fma(mul(w[j], e), e, best);
    }
    for is in -4i32..=4 {
        if is == 0 {
            continue;
        }
        let iscale_is = div(fma(is as f32, TENTH, nmax as f32), max);
        let ns = div(-1.0, iscale_is);
        let mut err = 0.0f32;
        for j in 0..N {
            let l = nearest_int(mul(iscale_is, v[j])).min(nmax);
            let e = fma(ns, l as f32, v[j]);
            err = fma(mul(w[j], e), e, err);
        }
        if err < best {
            best = err;
            iscale = iscale_is;
        }
    }
    let (mut sumlx, mut suml2) = (0.0f32, 0.0f32);
    for j in 0..N {
        let l = nearest_int(mul(iscale, v[j])).min(nmax);
        l_out[j] = l as u8;
        let lf = l as f32;
        sumlx = fma(mul(v[j], w[j]), lf, sumlx);
        suml2 = fma(mul(w[j], lf), lf, suml2);
    }
    for _ in 0..5 {
        let mut changed = false;
        for j in 0..N {
            let lj = l_out[j] as f32;
            let slx = fma(-mul(v[j], w[j]), lj, sumlx);
            if slx <= 0.0 || slx.is_nan() {
                continue;
            }
            let sl2 = fma(-mul(lj, w[j]), lj, suml2);
            if sl2 <= 0.0 || sl2.is_nan() {
                continue;
            }
            let n = nearest_int(div(mul(v[j], sl2), slx)).min(nmax);
            if n == l_out[j] as i32 {
                continue;
            }
            let nf = n as f32;
            let slx = fma(mul(w[j], v[j]), nf, slx);
            let sl2 = fma(mul(w[j], nf), nf, sl2);
            if mul(suml2, mul(slx, slx)) > mul(mul(sumlx, sumlx), sl2) {
                l_out[j] = n as u8;
                sumlx = slx;
                suml2 = sl2;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    // as the GGUF reference: sumlx / suml2 unconditionally. When every coded sub-block has zero weight
    // this is NaN or inf, which `scale16` refuses, as the reference quantiser's row validation does,
    // instead of silently writing a d = 0 block
    div(sumlx, suml2)
}

/// `quantize_row_q4_K_impl` / `quantize_row_q5_K_impl`: with importance weights `qw`, one per
/// value of `x` (both already checked and flushed).
pub(super) fn quantize_q45_k_weighted(fmt: GgufFormat, x: &[f32], qw: &[f32]) -> Result<Vec<u8>, String> {
    let nmax = if fmt == GgufFormat::Q5K { 31 } else { 15 };
    let mut out = Vec::with_capacity(x.len() / 256 * fmt.block_bytes());
    for (b, (x, qw)) in x.as_chunks::<256>().0.iter().zip(qw.as_chunks::<256>().0).enumerate() {
        let mut big_l = [0u8; 256];
        let (mut scales, mut mins, mut sw) = ([0.0f32; 8], [0.0f32; 8], [0.0f32; 8]);
        let sum_x2 = x.iter().fold(0.0f32, |s, &v| add(s, mul(v, v)));
        let sigma2 = div(mul(2.0, sum_x2), 256.0);
        for j in 0..8 {
            let xs = &x[32 * j..32 * j + 32];
            let w: [f32; 32] = std::array::from_fn(|l| mul(qw[32 * j + l], sqrt(fma(xs[l], xs[l], sigma2))));
            sw[j] = w.iter().fold(0.0f32, |s, &v| add(s, v));
            let (s, m) = make_qkx3(xs, &w, nmax, &mut big_l[32 * j..32 * j + 32]);
            if s.is_nan() || m.is_nan() {
                return Err(format!("{}: block {b}: the scale search overflowed (input too large)", fmt.name()));
            }
            (scales[j], mins[j]) = (s, m);
        }
        let (mut ls, mut lm) = ([0u8; 8], [0u8; 8]);
        let d_block = make_qp(&scales, &sw, 63, &mut ls);
        let m_block = make_qp(&mins, &sw, 63, &mut lm);
        if fmt == GgufFormat::Q5K {
            // quantize_row_q5_K_impl caps the codes (quantize_row_q4_K_impl does not)
            ls = ls.map(|l| l.min(63));
            lm = lm.map(|l| l.min(63));
        }
        let mut sc = [0u8; 12];
        for j in 0..8 {
            if j < 4 {
                sc[j] = ls[j];
                sc[j + 4] = lm[j];
            } else {
                // the C stores keep the low 8 bits of `(l >> 4) << 6`
                sc[j + 4] = (ls[j] & 0xf) | ((lm[j] & 0xf) << 4);
                sc[j - 4] |= ((ls[j] >> 4) & 3) << 6;
                sc[j] |= ((lm[j] >> 4) & 3) << 6;
            }
        }
        let d = scale16(fmt, d_block, b, "d")?;
        let dmin = scale16(fmt, m_block, b, "dmin")?;
        q45_k_final(x, d, dmin, &sc, nmax, &mut big_l); // a zero d*sc keeps make_qkx3's L
        q45_k_pack(fmt, d, dmin, &sc, &big_l, &mut out);
    }
    Ok(out)
}
