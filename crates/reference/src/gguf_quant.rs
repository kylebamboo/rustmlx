//! GGUF block quantisation, the encoder: f32 rows in, Q8_0 / Q4_K / Q6_K blocks out.
//!
//! Pinned in docs/FP_CONTRACT.md, "GGUF quantisation (encoder)"; derivation in
//! docs/QUANTIZE.md. Mirrors llama.cpp's `quantize_row_q8_0_ref`, `quantize_row_q4_K_ref` and
//! `quantize_row_q6_K_ref` (`ggml/src/ggml-quants.c`, the path `llama-quantize` takes without an
//! imatrix) and, with importance weights, `quantize_row_q4_K_impl` and `quantize_row_q6_K_impl`
//! (the `--imatrix` path) op for op, with every `a*b + c` that the Homebrew build of llama.cpp
//! contracts into an fma written as `ops::fma` and every site it leaves unfused written as `mul`
//! then `add`.
//!
//! Deterministic by construction: only `reference::ops` and exact operations (comparisons,
//! `abs`, negation, small int <-> f32 conversions, bit extraction). The output is exactly the
//! GGUF block bytes that `reference::gguf::repack` (and llama.cpp) read.

use crate::fp::{f16_to_f32, f32_to_f16, flush};
use crate::gguf::GgufFormat;
use crate::ops::{add, div, fma, mul, round, sqrt, sub};

/// llama.cpp `GROUP_MAX_EPS` (1e-15f, bits 0x26901d7d).
const GROUP_MAX_EPS: f32 = 1e-15;
/// The `rdelta` of make_qkx2 and the step of make_qx's search grid (0.1f).
const TENTH: f32 = 0.1;

/// Quantise `row` (a whole number of blocks; rows may be concatenated) to `fmt`'s GGUF blocks.
///
/// `weights` are optional per-value importance weights (llama.cpp's `quant_weights`, one per
/// value of `row`, e.g. an imatrix's per-column values repeated for every row). `None` is the
/// `_ref` path; `Some` is the weighted `_impl` path for Q4_K and Q6_K, and is ignored for Q8_0
/// exactly as llama.cpp's `quantize_q8_0` ignores it. Both paths are pinned in FP_CONTRACT.
pub fn quantize(fmt: GgufFormat, row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    match fmt {
        GgufFormat::Q8_0 => quantize_q8_0(row, weights),
        GgufFormat::Q4K => quantize_q4_k(row, weights),
        GgufFormat::Q6K => quantize_q6_k(row, weights),
        GgufFormat::Q5K => quantize_q5_k(row, weights),
        GgufFormat::Q5_0 => quantize_q5_0(row, weights),
        // the other formats can be read (dequantised) but not yet written
        other => Err(format!("quantising to {} is not implemented (supported: Q8_0, Q5_0, Q4_K, Q5_K, Q6_K)", other.name())),
    }
}

/// Validate optional importance weights: one finite value per input value; subnormals read as
/// zero (DAZ, as for the input).
fn prepare_weights(fmt: GgufFormat, row: &[f32], weights: Option<&[f32]>) -> Result<Option<Vec<f32>>, String> {
    let Some(w) = weights else { return Ok(None) };
    if w.len() != row.len() {
        return Err(format!("{}: {} weights for {} values", fmt.name(), w.len(), row.len()));
    }
    if let Some(i) = w.iter().position(|v| !v.is_finite()) {
        return Err(format!("{}: weight {} at index {i} is not finite", fmt.name(), w[i]));
    }
    Ok(Some(w.iter().map(|&v| flush(v)).collect()))
}

/// Check the length and finiteness of `row`; return it with subnormals flushed (DAZ).
fn prepare(fmt: GgufFormat, row: &[f32]) -> Result<Vec<f32>, String> {
    let qk = fmt.block_elems();
    if !row.len().is_multiple_of(qk) {
        return Err(format!("{}: row of {} values is not a multiple of {qk}", fmt.name(), row.len()));
    }
    if let Some(i) = row.iter().position(|v| !v.is_finite()) {
        return Err(format!("{}: value {} at index {i} is not finite", fmt.name(), row[i]));
    }
    Ok(row.iter().map(|&v| flush(v)).collect())
}

/// f16 bits of a block scale; an error if it overflows to infinity (or is NaN).
fn scale16(fmt: GgufFormat, v: f32, block: usize, what: &str) -> Result<u16, String> {
    let h = f32_to_f16(v);
    if h & 0x7c00 == 0x7c00 {
        return Err(format!("{}: block {block}: {what} {v:e} is not representable in f16 (input too large)", fmt.name()));
    }
    Ok(h)
}

/// llama.cpp `nearest_int`: `fval + 1.5 * 2^23`, then the low mantissa bits. Round half to even
/// for |v| <= 2^22 - 1.
#[inline]
pub fn nearest_int(v: f32) -> i32 {
    let s = add(v, 12_582_912.0);
    (s.to_bits() & 0x007f_ffff) as i32 - 0x0040_0000
}

/// `MAX(a, b)` as the C macro evaluates it: `a > b ? a : b`.
#[inline]
fn cmax(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

// ---- Q8_0 -----------------------------------------------------------------------------------

/// Q8_0 blocks of `row` (`quantize_row_q8_0_ref`): 34 bytes per 32 values.
/// `weights` are accepted and ignored, as in llama.cpp (Q8_0 has no weighted path).
pub fn quantize_q8_0(row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    if let Some(w) = weights.filter(|w| w.len() != row.len()) {
        return Err(format!("q8_0: {} weights for {} values", w.len(), row.len()));
    }
    let x = prepare(GgufFormat::Q8_0, row)?;
    let mut out = Vec::with_capacity(x.len() / 32 * 34);
    for (b, blk) in x.as_chunks::<32>().0.iter().enumerate() {
        let amax = blk.iter().fold(0.0f32, |a, v| cmax(a, v.abs()));
        let d = div(amax, 127.0);
        let id = if d != 0.0 { div(1.0, d) } else { 0.0 };
        out.extend(scale16(GgufFormat::Q8_0, d, b, "d")?.to_le_bytes());
        // |x * id| <= 127 (1 + 3 ulp) < 127.5, so the int8 never saturates
        out.extend(blk.iter().map(|&v| round(mul(v, id)) as i32 as u8));
    }
    Ok(out)
}

// ---- Q5_0 -----------------------------------------------------------------------------------

/// Q5_0 blocks of `row`: 22 bytes per 32 values (f16 `d`, u32 `qh`, `qs[16]`).
/// `quantize_row_q5_0_ref` without weights. With weights, `quantize_row_q5_0_impl`, which
/// treats `row` as **one tensor row** (its `sigma2` is the row's mean square): quantise rows
/// one call at a time.
pub fn quantize_q5_0(row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    let fmt = GgufFormat::Q5_0;
    let qw = prepare_weights(fmt, row, weights)?;
    let x = prepare(fmt, row)?;
    let mut out = Vec::with_capacity(x.len() / 32 * 22);
    let sigma2 = qw.as_ref().map(|_| {
        let sum_x2 = x.iter().fold(0.0f32, |s, &v| fma(v, v, s));
        div(sum_x2, x.len() as f32)
    });
    for (b, blk) in x.as_chunks::<32>().0.iter().enumerate() {
        let mut q = [0u8; 32];
        let d = match (&qw, sigma2) {
            (Some(qw), Some(sigma2)) => {
                let w: [f32; 32] = std::array::from_fn(|j| mul(qw[32 * b + j], sqrt(fma(blk[j], blk[j], sigma2))));
                let d = make_qx(blk, 16, Some(&w), &mut q);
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
                let d = div(mx, -16.0);
                let id = if d != 0.0 { div(1.0, d) } else { 0.0 };
                for (o, &v) in q.iter_mut().zip(blk) {
                    // (int8_t)(x*id + 16.5f): truncation toward zero; |x*id| <= 16 (1 + 3 ulp)
                    *o = ((add(mul(v, id), 16.5) as i32 as i8).min(31)) as u8;
                }
                d
            }
        };
        out.extend(scale16(fmt, d, b, "d")?.to_le_bytes());
        let mut qh = 0u32;
        for j in 0..16 {
            qh |= u32::from((q[j] & 0x10) >> 4) << j;
            qh |= u32::from((q[j + 16] & 0x10) >> 4) << (j + 16);
        }
        out.extend(qh.to_le_bytes());
        out.extend((0..16).map(|j| (q[j] & 15) | ((q[j + 16] & 15) << 4)));
    }
    Ok(out)
}

// ---- Q4_K -----------------------------------------------------------------------------------

/// llama.cpp `make_qkx2_quants` for n = 32, rdelta = 0.1, use_mad = false; Q4_K passes
/// (nmax, rmin, nstep) = (15, -1, 20), Q5_K (31, -0.5, 15). Writes L, returns (scale, the_min).
fn make_qkx2(x: &[f32], w: &[f32; 32], nmax: i32, rmin: f32, nstep: i32, l_out: &mut [u8]) -> (f32, f32) {
    let (mut min, mut max) = (x[0], x[0]);
    let mut sum_w = w[0];
    let mut sum_x = mul(sum_w, x[0]);
    for i in 1..32 {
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
    if max == min {
        l_out.fill(0);
        return (0.0, -min);
    }
    // `min` is updated by the search below, and later candidates use the updated value
    let quant = |iscale: f32, v: f32, min: f32| nearest_int(mul(iscale, sub(v, min))).clamp(0, nmax);
    let iscale = div(nmax as f32, sub(max, min));
    let mut scale = div(1.0, iscale);
    let mut best = 0.0f32;
    for i in 0..32 {
        let l = quant(iscale, x[i], min);
        l_out[i] = l as u8;
        let diff = sub(fma(scale, l as f32, min), x[i]);
        best = fma(w[i], mul(diff, diff), best);
    }
    let mut laux = [0u8; 32];
    for is in 0..=nstep {
        let iscale = div(add(fma(is as f32, TENTH, rmin), nmax as f32), sub(max, min));
        let (mut sum_l, mut sum_l2, mut sum_xl) = (0.0f32, 0.0f32, 0.0f32);
        for i in 0..32 {
            let l = quant(iscale, x[i], min);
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
            for i in 0..32 {
                let diff = sub(fma(this_scale, laux[i] as f32, this_min), x[i]);
                cur = fma(w[i], mul(diff, diff), cur);
            }
            if cur < best {
                l_out.copy_from_slice(&laux);
                best = cur;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    (scale, -min)
}

/// Q4_K super-blocks of `row`: 144 bytes per 256 values. `quantize_row_q4_K_ref` without
/// weights, `quantize_row_q4_K_impl` with them (see [`quantize`]).
pub fn quantize_q4_k(row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    quantize_q45_k(GgufFormat::Q4K, row, weights)
}

/// Q5_K super-blocks of `row`: 176 bytes per 256 values. `quantize_row_q5_K_ref` without
/// weights, `quantize_row_q5_K_impl` with them (see [`quantize`]).
pub fn quantize_q5_k(row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    quantize_q45_k(GgufFormat::Q5K, row, weights)
}

/// Q4_K or Q5_K: the same algorithm with 4- or 5-bit quants (nmax 15 or 31).
fn quantize_q45_k(fmt: GgufFormat, row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    let qw = prepare_weights(fmt, row, weights)?;
    let x = prepare(fmt, row)?;
    if let Some(qw) = qw {
        return quantize_q45_k_weighted(fmt, &x, &qw);
    }
    // make_qkx2's (nmax, rmin, nstep): Q4_K (15, -1, 20), Q5_K (31, -0.5, 15)
    let (nmax, rmin, nstep) = if fmt == GgufFormat::Q5K { (31, -0.5, 15) } else { (15, -1.0, 20) };
    let mut out = Vec::with_capacity(x.len() / 256 * fmt.block_bytes());
    for (b, x) in x.as_chunks::<256>().0.iter().enumerate() {
        let mut big_l = [0u8; 256];
        let (mut scales, mut mins) = ([0.0f32; 8], [0.0f32; 8]);
        let (mut max_scale, mut max_min) = (0.0f32, 0.0f32);
        for j in 0..8 {
            let xs = &x[32 * j..32 * j + 32];
            let sum_x2 = xs.iter().fold(0.0f32, |s, &v| add(s, mul(v, v)));
            let av_x = sqrt(div(sum_x2, 32.0));
            let w: [f32; 32] = std::array::from_fn(|l| add(av_x, xs[l].abs()));
            let (s, m) = make_qkx2(xs, &w, nmax, rmin, nstep, &mut big_l[32 * j..32 * j + 32]);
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
        let inv_scale = if max_scale > 0.0 { div(63.0, max_scale) } else { 0.0 };
        let inv_min = if max_min > 0.0 { div(63.0, max_min) } else { 0.0 };
        let mut sc = [0u8; 12];
        for j in 0..8 {
            let ls = (nearest_int(mul(inv_scale, scales[j])) as u8).min(63);
            let lm = (nearest_int(mul(inv_min, mins[j])) as u8).min(63);
            if j < 4 {
                sc[j] = ls;
                sc[j + 4] = lm;
            } else {
                sc[j + 4] = (ls & 0xf) | ((lm & 0xf) << 4);
                sc[j - 4] |= (ls >> 4) << 6;
                sc[j] |= (lm >> 4) << 6;
            }
        }
        let d = scale16(fmt, div(max_scale, 63.0), b, "d")?;
        let dmin = scale16(fmt, div(max_min, 63.0), b, "dmin")?;
        q45_k_final(x, d, dmin, &sc, nmax, &mut big_l); // a zero d*sc keeps make_qkx2's L
        q45_k_pack(fmt, d, dmin, &sc, &big_l, &mut out);
    }
    Ok(out)
}

/// The final Q4_K / Q5_K quants (0..=nmax) against the stored scales. A sub-block whose `d*sc`
/// is zero keeps the search's L, as llama.cpp does (it does not reset L).
fn q45_k_final(x: &[f32; 256], d: u16, dmin: u16, sc: &[u8; 12], nmax: i32, big_l: &mut [u8; 256]) {
    for j in 0..8 {
        let (s6, m6) = crate::gguf::scale_min_k4(j, sc);
        let dj = mul(f16_to_f32(d), s6 as f32);
        if dj == 0.0 {
            continue;
        }
        let dm = mul(f16_to_f32(dmin), m6 as f32);
        for ii in 0..32 {
            big_l[32 * j + ii] = nearest_int(div(add(x[32 * j + ii], dm), dj)).clamp(0, nmax) as u8;
        }
    }
}

/// Append one block: d, dmin, the 12 scale bytes, then (Q5_K) `qh[32]` with the fifth bits,
/// then 128 bytes of low nibbles.
fn q45_k_pack(fmt: GgufFormat, d: u16, dmin: u16, sc: &[u8; 12], big_l: &[u8; 256], out: &mut Vec<u8>) {
    out.extend(d.to_le_bytes());
    out.extend(dmin.to_le_bytes());
    out.extend(sc);
    if fmt == GgufFormat::Q5K {
        let mut qh = [0u8; 32];
        for c in 0..4 {
            for (j, h) in qh.iter_mut().enumerate() {
                if big_l[64 * c + j] > 15 {
                    *h |= 1 << (2 * c);
                }
                if big_l[64 * c + 32 + j] > 15 {
                    *h |= 2 << (2 * c);
                }
            }
        }
        out.extend(qh);
    }
    for c in 0..4 {
        out.extend((0..32).map(|l| (big_l[64 * c + l] & 15) | ((big_l[64 * c + 32 + l] & 15) << 4)));
    }
}

// ---- Q4_K / Q5_K with importance weights (`quantize_row_q{4,5}_K_impl`) -------------------

/// llama.cpp `make_qkx3_quants` for n = 32, rmin = -0.9, rdelta = 0.05, nstep = 36,
/// use_mad = false, with explicit weights; nmax 15 (Q4_K) or 31 (Q5_K). Writes L, returns
/// (scale, the_min).
fn make_qkx3(x: &[f32], w: &[f32; 32], nmax: i32, l_out: &mut [u8]) -> (f32, f32) {
    const RMIN: f32 = -0.9;
    const RDELTA: f32 = 0.05;
    let (mut min, mut max) = (x[0], x[0]);
    let mut sum_w = w[0];
    let mut sum_x = mul(sum_w, x[0]);
    for i in 1..32 {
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
        l_out.fill(0);
        return (0.0, -min);
    }
    let iscale = div(nmax as f32, sub(max, min));
    let mut scale = div(1.0, iscale);
    let mut best = 0.0f32;
    for i in 0..32 {
        let l = nearest_int(mul(iscale, sub(x[i], min))).clamp(0, nmax);
        l_out[i] = l as u8;
        let diff = sub(fma(scale, l as f32, min), x[i]);
        best = fma(w[i], mul(diff, diff), best);
    }
    let mut laux = [0u8; 32];
    for is in 0..=36 {
        // with the current `min`: an accepted candidate replaces it for the later ones
        let iscale = div(add(fma(is as f32, RDELTA, RMIN), nmax as f32), sub(max, min));
        let (mut sum_l, mut sum_l2, mut sum_xl) = (0.0f32, 0.0f32, 0.0f32);
        for i in 0..32 {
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
            for i in 0..32 {
                let diff = sub(fma(this_scale, laux[i] as f32, this_min), x[i]);
                cur = fma(w[i], mul(diff, diff), cur);
            }
            if cur < best {
                l_out.copy_from_slice(&laux);
                best = cur;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    (scale, -min)
}

/// llama.cpp `make_qp_quants` for n = 8, nmax = 63: the weighted 6-bit codes of the Q4_K
/// sub-block scales (or mins) `v` with weights `w`. Writes the codes as the C `uint8_t` stores
/// them (low 8 bits), returns the super-block scale.
fn make_qp(v: &[f32; 8], w: &[f32; 8], l_out: &mut [u8; 8]) -> f32 {
    const NMAX: i32 = 63;
    let max = v.iter().fold(0.0f32, |m, &x| cmax(m, x));
    if max < GROUP_MAX_EPS {
        l_out.fill(0);
        return 0.0;
    }
    let mut iscale = div(NMAX as f32, max);
    for j in 0..8 {
        l_out[j] = nearest_int(mul(iscale, v[j])) as u8;
    }
    // `x - scale*L` is fused as fma(-scale, L, x), with -scale computed as -1/iscale
    let ns = div(-1.0, iscale);
    let mut best = 0.0f32;
    for j in 0..8 {
        let e = fma(ns, l_out[j] as f32, v[j]);
        best = fma(mul(w[j], e), e, best);
    }
    for is in -4i32..=4 {
        if is == 0 {
            continue;
        }
        let iscale_is = div(fma(is as f32, TENTH, NMAX as f32), max);
        let ns = div(-1.0, iscale_is);
        let mut err = 0.0f32;
        for j in 0..8 {
            let l = nearest_int(mul(iscale_is, v[j])).min(NMAX);
            let e = fma(ns, l as f32, v[j]);
            err = fma(mul(w[j], e), e, err);
        }
        if err < best {
            best = err;
            iscale = iscale_is;
        }
    }
    let (mut sumlx, mut suml2) = (0.0f32, 0.0f32);
    for j in 0..8 {
        let l = nearest_int(mul(iscale, v[j])).min(NMAX);
        l_out[j] = l as u8;
        let lf = l as f32;
        sumlx = fma(mul(v[j], w[j]), lf, sumlx);
        suml2 = fma(mul(w[j], lf), lf, suml2);
    }
    for _ in 0..5 {
        let mut changed = false;
        for j in 0..8 {
            let lj = l_out[j] as f32;
            let slx = fma(-mul(v[j], w[j]), lj, sumlx);
            if slx <= 0.0 || slx.is_nan() {
                continue;
            }
            let sl2 = fma(-mul(lj, w[j]), lj, suml2);
            if sl2 <= 0.0 || sl2.is_nan() {
                continue;
            }
            let n = nearest_int(div(mul(v[j], sl2), slx)).min(NMAX);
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
    // as llama.cpp: sumlx / suml2 unconditionally. When every coded sub-block has zero weight
    // this is NaN or inf, which `scale16` refuses, as llama-quantize's row validation does,
    // instead of silently writing a d = 0 block
    div(sumlx, suml2)
}

/// `quantize_row_q4_K_impl` / `quantize_row_q5_K_impl`: with importance weights `qw`, one per
/// value of `x` (both already checked and flushed).
fn quantize_q45_k_weighted(fmt: GgufFormat, x: &[f32], qw: &[f32]) -> Result<Vec<u8>, String> {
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
        let d_block = make_qp(&scales, &sw, &mut ls);
        let m_block = make_qp(&mins, &sw, &mut lm);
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

// ---- Q6_K -----------------------------------------------------------------------------------

/// llama.cpp `make_qx_quants` with rmse_type = 1 for n = x.len() <= 32 values: Q6_K (n 16,
/// nmax 32) and weighted Q5_0 (n 32, nmax 16). Weights `qw` if given (the imatrix path), else
/// w = x^2. Writes L (as l + nmax), returns the scale.
fn make_qx(x: &[f32], nmax: i32, qw: Option<&[f32]>, l_out: &mut [u8]) -> f32 {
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
    // one pass: L values (clamped to [-nmax, nmax - 1]) and the weighted sums, in i order from +0
    let pass = |iscale: f32| {
        let (mut sumlx, mut suml2) = (0.0f32, 0.0f32);
        let mut ls = [0i32; 32];
        for (i, &v) in x.iter().enumerate() {
            let l = nearest_int(mul(iscale, v)).clamp(-nmax, nmax - 1);
            ls[i] = l;
            let w = qw.map_or_else(|| mul(v, v), |q| q[i]);
            let lf = l as f32;
            sumlx = fma(mul(v, w), lf, sumlx);
            suml2 = fma(mul(w, lf), lf, suml2);
        }
        (ls, sumlx, suml2)
    };
    let store = |ls: &[i32; 32], l_out: &mut [u8]| {
        for (o, &l) in l_out.iter_mut().zip(ls) {
            *o = (l + nmax) as u8;
        }
    };
    let (ls, sumlx, suml2) = pass(div(-nmax as f32, mx));
    store(&ls, l_out);
    let mut scale = if suml2 != 0.0 { div(sumlx, suml2) } else { 0.0 };
    let mut best = mul(sumlx, scale);
    for is in -9i32..=9 {
        if is == 0 {
            continue;
        }
        let iscale = div(-fma(is as f32, TENTH, nmax as f32), mx);
        let (ls, sumlx, suml2) = pass(iscale);
        if suml2 > 0.0 && mul(sumlx, sumlx) > mul(best, suml2) {
            store(&ls, l_out);
            scale = div(sumlx, suml2);
            best = mul(sumlx, scale);
        }
    }
    scale
}

/// Q6_K super-blocks of `row`: 210 bytes per 256 values. `quantize_row_q6_K_ref` without
/// weights, `quantize_row_q6_K_impl` with them (see [`quantize`]).
pub fn quantize_q6_k(row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    let fmt = GgufFormat::Q6K;
    let qw = prepare_weights(fmt, row, weights)?;
    let x = prepare(fmt, row)?;
    let mut out = Vec::with_capacity(x.len() / 256 * 210);
    for (b, x) in x.as_chunks::<256>().0.iter().enumerate() {
        let qw = qw.as_ref().map(|q| &q[256 * b..256 * b + 256]);
        let mut big_l = [0u8; 256];
        let mut scales = [0.0f32; 16];
        let (mut max_scale, mut max_abs) = (0.0f32, 0.0f32);
        for ib in 0..16 {
            let s = make_qx(&x[16 * ib..16 * ib + 16], 32, qw.map(|q| &q[16 * ib..16 * ib + 16]), &mut big_l[16 * ib..16 * ib + 16]);
            if s.is_nan() {
                return Err(format!("{}: block {b}: the scale search overflowed (input too large)", fmt.name()));
            }
            scales[ib] = s;
            if s.abs() > max_abs {
                max_abs = s.abs();
                max_scale = s;
            }
        }
        if max_abs < GROUP_MAX_EPS {
            out.extend([0u8; 210]); // memset 0, d = f16(0) = 0
            continue;
        }
        let iscale = div(-128.0, max_scale);
        let d = scale16(fmt, div(1.0, iscale), b, "d")?;
        let sc: [i8; 16] = std::array::from_fn(|ib| nearest_int(mul(iscale, scales[ib])).min(127) as i8);
        for j in 0..16 {
            let dj = mul(f16_to_f32(d), sc[j] as f32);
            if dj == 0.0 {
                continue; // keeps make_qx's L, as llama.cpp does
            }
            for ii in 0..16 {
                big_l[16 * j + ii] = (nearest_int(div(x[16 * j + ii], dj)).clamp(-32, 31) + 32) as u8;
            }
        }
        let (mut ql, mut qh) = ([0u8; 128], [0u8; 64]);
        for h in 0..2 {
            let lh = &big_l[128 * h..];
            for l in 0..32 {
                let q = |t: usize| lh[32 * t + l];
                ql[64 * h + l] = (q(0) & 0xf) | ((q(2) & 0xf) << 4);
                ql[64 * h + 32 + l] = (q(1) & 0xf) | ((q(3) & 0xf) << 4);
                qh[32 * h + l] = (q(0) >> 4) | ((q(1) >> 4) << 2) | ((q(2) >> 4) << 4) | ((q(3) >> 4) << 6);
            }
        }
        out.extend(ql);
        out.extend(qh);
        out.extend(sc.map(|s| s as u8));
        out.extend(d.to_le_bytes());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{dequant_f32, repack, scale_min_k4};
    use crate::rng::Rng;

    const ALL: [GgufFormat; 5] = [GgufFormat::Q8_0, GgufFormat::Q4K, GgufFormat::Q6K, GgufFormat::Q5_0, GgufFormat::Q5K];
    /// The formats with a scale search (sub-block grids).
    const GRIDDED: [GgufFormat; 4] = [GgufFormat::Q4K, GgufFormat::Q5K, GgufFormat::Q6K, GgufFormat::Q5_0];

    /// Dequantise with the pinned (contract) decoder.
    fn dequant(fmt: GgufFormat, raw: &[u8], k: usize) -> Vec<f32> {
        let p = repack(fmt, raw, 1, k).unwrap();
        (0..k).map(|i| dequant_f32(fmt, &p, k, 0, i)).collect()
    }

    fn q(fmt: GgufFormat, x: &[f32]) -> Vec<u8> {
        quantize(fmt, x, None).unwrap()
    }

    #[test]
    fn constants() {
        assert_eq!(GROUP_MAX_EPS.to_bits(), 0x2690_1d7d); // C 1e-15f
        assert_eq!(TENTH.to_bits(), 0x3dcc_cccd); // C 0.1f
        // nearest_int rounds half to even on its domain, like rint
        for v in [0.5f32, 1.5, 2.5, -0.5, -1.5, 7.49, -7.51, 4_194_303.0, -4_194_303.0, 1e-30] {
            assert_eq!(nearest_int(v), crate::ops::rint(v) as i32, "{v}");
        }
    }

    /// The two candidate-grid sites that llama.cpp's build fuses give the same iscale numerators
    /// fused or not, for every grid index: unfusing them is an equivalent form, not a mutant
    /// (it survives every byte-level test, as this predicts).
    #[test]
    fn candidate_grids_do_not_depend_on_fusion() {
        for is in 0..=20 {
            let i = is as f32;
            assert_eq!(add(fma(i, TENTH, -1.0), 15.0), add(add(mul(i, TENTH), -1.0), 15.0), "q4_K {is}");
        }
        for is in -9..=9 {
            let i = is as f32;
            assert_eq!(fma(i, TENTH, 32.0), add(mul(i, TENTH), 32.0), "q6_K {is}");
        }
        // but the fused rmin + rdelta*is alone does differ (is = 7, 9): the + 15 absorbs it
        assert_ne!(fma(7.0, TENTH, -1.0), add(mul(7.0, TENTH), -1.0));
    }

    #[test]
    fn zero_rows_are_zero_bytes() {
        for fmt in ALL {
            let k = fmt.block_elems() * 2;
            let mut zero = vec![0u8; k / fmt.block_elems() * fmt.block_bytes()];
            if fmt == GgufFormat::Q5_0 {
                // d = 0 / -16 = -0 (f16 0x8000) and every quant trunc(0 + 16.5) = 16: qh all ones
                for blk in zero.chunks_mut(22) {
                    blk[..6].copy_from_slice(&[0x00, 0x80, 0xff, 0xff, 0xff, 0xff]);
                }
            }
            assert_eq!(q(fmt, &vec![0.0; k]), zero, "{fmt:?}");
            assert!(dequant(fmt, &zero, k).iter().all(|&v| v == 0.0), "{fmt:?}");
            // -0 and subnormals (read as zero, DAZ) too
            let tiny: Vec<f32> = (0..k).map(|i| if i % 2 == 0 { -0.0 } else { f32::from_bits(1 + i as u32) * if i % 4 == 1 { -1.0 } else { 1.0 } }).collect();
            assert_eq!(q(fmt, &tiny), q(fmt, &vec![0.0; k]), "{fmt:?}");
        }
    }

    #[test]
    fn q8_0_known_blocks() {
        // amax 127: d = 1 exactly, id = 1; roundf ties go away from zero
        let mut x = [0.0f32; 32];
        x[..9].copy_from_slice(&[127.0, -127.0, 2.5, -2.5, 0.5, -0.5, 1.5, 3.5, 1e-40]);
        let mut want = vec![0x00, 0x3c];
        want.extend([127i8, -127, 3, -3, 1, -1, 2, 4].map(|v| v as u8));
        want.extend([0u8; 24]);
        assert_eq!(q(GgufFormat::Q8_0, &x), want);
        // constant 1: d = 1/127 -> f16 0x2008, q = 127; a single spike: only that q is nonzero
        let mut want = vec![0x08, 0x20];
        want.extend([127u8; 32]);
        assert_eq!(q(GgufFormat::Q8_0, &[1.0; 32]), want);
        let mut spike = [0.0f32; 32];
        spike[5] = -5.0;
        let b = q(GgufFormat::Q8_0, &spike);
        assert_eq!(u16::from_le_bytes([b[0], b[1]]), f32_to_f16(5.0 / 127.0));
        assert!(b[2..].iter().enumerate().all(|(i, &v)| v == if i == 5 { (-127i8) as u8 } else { 0 }));
        // the largest representable block (d just below f16 max), then one past it
        assert!(quantize_q8_0(&[65504.0 * 127.0; 32], None).is_ok());
        assert!(quantize_q8_0(&[65520.0 * 127.0; 32], None).unwrap_err().contains("not representable"));
    }

    #[test]
    fn q4_k_known_blocks() {
        // constant 1.0: every sub-block has min 0 (clamped), max 1, all L = 15, scale 1/15
        // (no search candidate beats it), mins -0 -> lm 0 and dmin 0
        let b = q(GgufFormat::Q4K, &[1.0; 256]);
        let d = f32_to_f16(div(div(1.0, 15.0), 63.0));
        assert_eq!(&b[..4], &[d.to_le_bytes()[0], d.to_le_bytes()[1], 0, 0]);
        assert_eq!(&b[4..16], &[0xff, 0xff, 0xff, 0xff, 0, 0, 0, 0, 0x0f, 0x0f, 0x0f, 0x0f]);
        assert!(b[16..].iter().all(|&v| v == 0xff));
        let s: [u8; 12] = b[4..16].try_into().unwrap();
        assert!((0..8).all(|j| scale_min_k4(j, &s) == (63, 0)));
        // constant -1.0: min == max -> scale 0, the_min 1: d = 0, all L = 0, dmin = f16(1/63)
        let b = q(GgufFormat::Q4K, &[-1.0; 256]);
        let dmin = f32_to_f16(div(1.0, 63.0));
        assert_eq!(&b[..4], &[0, 0, dmin.to_le_bytes()[0], dmin.to_le_bytes()[1]]);
        assert_eq!(&b[4..16], &[0, 0, 0, 0, 0xff, 0xff, 0xff, 0xff, 0xf0, 0xf0, 0xf0, 0xf0]);
        assert!(b[16..].iter().all(|&v| v == 0));
        assert!(dequant(GgufFormat::Q4K, &b, 256).iter().all(|&w| w == -mul(f16_to_f32(dmin), 63.0)));
        // a single spike in sub-block 2: other sub-blocks dequantise to exact zeros
        let mut x = [0.0f32; 256];
        x[70] = 0.75;
        let b = q(GgufFormat::Q4K, &x);
        let s: [u8; 12] = b[4..16].try_into().unwrap();
        assert_eq!((0..8).map(|j| scale_min_k4(j, &s)).collect::<Vec<_>>(), [(0, 0), (0, 0), (63, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0)]);
        let w = dequant(GgufFormat::Q4K, &b, 256);
        assert!(w.iter().enumerate().all(|(i, &v)| (i == 70) == (v != 0.0)));
        assert!((w[70] - 0.75).abs() <= 0.75 / 15.0 / 2.0 * 1.01, "{}", w[70]);
    }

    #[test]
    fn q6_k_known_blocks() {
        // constant 1.0 (hand-worked): make_qx gives -1/32 (no candidate is strictly better),
        // iscale = 4096, d = 2^-12 (0x0c00), every scale -128, every L = 0: exact reconstruction
        let b = q(GgufFormat::Q6K, &[1.0; 256]);
        let mut want = vec![0u8; 192];
        want.extend([0x80u8; 16]);
        want.extend([0x00, 0x0c]);
        assert_eq!(b, want);
        assert!(dequant(GgufFormat::Q6K, &b, 256).iter().all(|&w| w == 1.0));
        // a single spike at element 0: sub-block 0 scale -128 with L = 0 at the spike and 32
        // (q - 32 = 0) elsewhere; the other sub-blocks have scale 0 and keep make_qx's L = 0
        let mut x = [0.0f32; 256];
        x[0] = 1.0;
        let b = q(GgufFormat::Q6K, &x);
        let mut want = vec![0u8; 128];
        want.extend((0..64).map(|l| if (1..16).contains(&l) { 2u8 } else { 0 }));
        want.push(0x80);
        want.extend([0u8; 15]);
        want.extend([0x00, 0x0c]);
        assert_eq!(b, want);
        let w = dequant(GgufFormat::Q6K, &b, 256);
        assert!(w[0] == 1.0 && w[1..].iter().all(|&v| v == 0.0));
        // +-max: a sub-block holding both signs of its largest magnitude
        let mut x = [0.0f32; 256];
        x[..4].copy_from_slice(&[-3.0, 3.0, 1.0, -1.0]);
        let w = dequant(GgufFormat::Q6K, &q(GgufFormat::Q6K, &x), 256);
        assert!((w[0] + 3.0).abs() < 0.1 && (w[1] - 3.0).abs() < 0.2, "{:?}", &w[..4]);
    }

    #[test]
    fn non_finite_and_bad_shapes_are_errors() {
        for fmt in ALL {
            let k = fmt.block_elems();
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut x = vec![0.5; 2 * k];
                x[k + 3] = bad;
                let e = quantize(fmt, &x, None).unwrap_err();
                assert!(e.contains("not finite") && e.contains(&format!("index {}", k + 3)), "{e}");
            }
            assert!(quantize(fmt, &vec![0.0; k + 1], None).is_err());
            assert!(quantize(fmt, &[], None).unwrap().is_empty());
            // the largest finite inputs: an error (f16 scale overflow), never garbage
            assert!(quantize(fmt, &vec![f32::MAX; k], None).is_err(), "{fmt:?}");
            assert!(quantize(fmt, &vec![-f32::MAX; k], None).is_err(), "{fmt:?}");
            // importance weights: length and finiteness checked
            let x = vec![0.5; k];
            assert!(quantize(fmt, &x, Some(&[1.0])).is_err());
            assert!(quantize(fmt, &x, Some(&vec![1.0; k])).is_ok());
            if fmt != GgufFormat::Q8_0 {
                for bad in [f32::NAN, f32::INFINITY] {
                    let mut w = vec![1.0; k];
                    w[7] = bad;
                    let e = quantize(fmt, &x, Some(&w)).unwrap_err();
                    assert!(e.contains("weight") && e.contains("index 7"), "{e}");
                }
            }
        }
    }

    /// Importance weights for `rows(..)`: an imatrix-like per-column profile (positive, spread
    /// over decades, a few zero columns), repeated for every row of 256.
    fn weights_for(x: &[f32], seed: u64) -> Vec<f32> {
        let mut r = Rng::new(seed);
        let col: Vec<f32> = (0..256).map(|c| if c % 61 == 7 { 0.0 } else { mul(r.uniform(0.01, 1.0), r.uniform(0.01, 1.0)) * [1e-3f32, 1.0, 40.0][c % 3] }).collect();
        (0..x.len()).map(|i| col[i % 256]).collect()
    }

    /// Q8_0 ignores weights; Q6_K with the weights `x^2` is the unweighted Q6_K (llama.cpp's
    /// `make_qx_quants` uses `x*x` exactly when it has no weights).
    #[test]
    fn weights_identities() {
        let x = rows(13, 32);
        let w = weights_for(&x, 1);
        assert_eq!(quantize(GgufFormat::Q8_0, &x, Some(&w)).unwrap(), q(GgufFormat::Q8_0, &x));
        let x2: Vec<f32> = x.iter().map(|&v| mul(v, v)).collect();
        assert_eq!(quantize(GgufFormat::Q6K, &x, Some(&x2)).unwrap(), q(GgufFormat::Q6K, &x));
        // the weights matter for both k-quants
        for fmt in [GgufFormat::Q4K, GgufFormat::Q6K] {
            assert_ne!(quantize(fmt, &x, Some(&w)).unwrap(), q(fmt, &x), "{fmt:?}");
        }
    }

    /// Subnormal weights read as zero (DAZ), as subnormal inputs do.
    #[test]
    fn subnormal_weights_read_as_zero() {
        let x = rows(19, 4);
        let mut w = weights_for(&x, 3);
        let mut wz = w.clone();
        for i in (0..w.len()).step_by(3) {
            w[i] = f32::from_bits(1 + i as u32);
            wz[i] = 0.0;
        }
        for fmt in [GgufFormat::Q4K, GgufFormat::Q6K] {
            assert_eq!(quantize(fmt, &x, Some(&w)).unwrap(), quantize(fmt, &x, Some(&wz)).unwrap(), "{fmt:?}");
        }
    }

    #[test]
    fn q5_known_blocks() {
        // Q5_0: max -16 gives d = 1 (f16 0x3c00), id = 1, q = trunc(x + 16.5) = x + 16 for the
        // integers -16..=15; the fifth bits go to qh
        let x: Vec<f32> = (0..32).map(|i| (i as f32) - 16.0).collect();
        let b = q(GgufFormat::Q5_0, &x);
        assert_eq!(&b[..2], &[0x00, 0x3c]);
        assert_eq!(u32::from_le_bytes(b[2..6].try_into().unwrap()), 0xffff_0000);
        assert!((0..16).all(|j| b[6 + j] == (j as u8) | ((j as u8) << 4)), "{:?}", &b[6..]);
        assert_eq!(dequant(GgufFormat::Q5_0, &b, 32), x);
        // the first of equal magnitudes sets the sign: +2 first gives d = -1/8
        let mut y = [0.0f32; 32];
        (y[3], y[9]) = (2.0, -2.0);
        let b = q(GgufFormat::Q5_0, &y);
        assert_eq!(u16::from_le_bytes([b[0], b[1]]), f32_to_f16(-0.125));
        let w = dequant(GgufFormat::Q5_0, &b, 32);
        assert!(w[3] == 2.0 && (w[9] + 2.0).abs() <= 0.125, "{w:?}");
        // Q5_K constant 1.0: L = 31 everywhere, all fifth bits set, exact reconstruction
        let b = q(GgufFormat::Q5K, &[1.0; 256]);
        assert!(b[16..48].iter().all(|&h| h == 0xff), "qh {:?}", &b[16..48]);
        assert!(b[48..].iter().all(|&v| v == 0xff));
        assert!(dequant(GgufFormat::Q5K, &b, 256).iter().all(|&v| (v - 1.0).abs() < 1e-3));
    }

    #[test]
    fn weighted_known_blocks() {
        // zeros stay zero bytes with any weights
        for fmt in [GgufFormat::Q4K, GgufFormat::Q6K] {
            assert_eq!(quantize(fmt, &[0.0; 256], Some(&[1.0; 256])).unwrap(), q(fmt, &[0.0; 256]), "{fmt:?}");
        }
        // Q4_K constant 1.0, uniform weights: make_qkx3 gives scale 1/15, min 0 for every
        // sub-block (the search finds nothing strictly better), make_qp gives code 63 from
        // iscale 63/(1/15), and every L is 15: exact reconstruction as in the plain path
        let b = quantize(GgufFormat::Q4K, &[1.0; 256], Some(&[1.0; 256])).unwrap();
        let s: [u8; 12] = b[4..16].try_into().unwrap();
        assert!((0..8).all(|j| scale_min_k4(j, &s) == (63, 0)), "{s:?}");
        assert!(b[16..].iter().all(|&v| v == 0xff));
        assert!(dequant(GgufFormat::Q4K, &b, 256).iter().all(|&v| (v - 1.0).abs() < 1e-3), "{:?}", &dequant(GgufFormat::Q4K, &b, 256)[..4]);
        // Q6_K constant 1.0 with any uniform weights: the same bytes as the plain path (the
        // search is scale-invariant in w)
        assert_eq!(quantize(GgufFormat::Q6K, &[1.0; 256], Some(&[3.0; 256])).unwrap(), q(GgufFormat::Q6K, &[1.0; 256]));
    }

    /// Weighted Q4_K and Q6_K still put every value on the nearest point of its sub-block's
    /// grid (the weights move the grid, not the final rounding), and stay deterministic and
    /// row-separable.
    #[test]
    fn weighted_round_trip_is_nearest_grid_point() {
        let x = rows(17, 64);
        let w = weights_for(&x, 2);
        for fmt in GRIDDED {
            if fmt == GgufFormat::Q5_0 {
                continue; // weighted Q5_0's sigma2 is per row: not separable (pinned in the harness test)
            }
            let raw = quantize(fmt, &x, Some(&w)).unwrap();
            assert_eq!(raw, quantize(fmt, &x, Some(&w)).unwrap());
            let per: Vec<u8> = x.chunks(256).zip(w.chunks(256)).flat_map(|(r, wr)| quantize(fmt, r, Some(wr)).unwrap()).collect();
            assert_eq!(raw, per, "{fmt:?}");
            let p = repack(fmt, &raw, 1, x.len()).unwrap();
            let (sub, qmax) = sub_qmax(fmt);
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for (i, &xv) in x.iter().enumerate() {
                let wv = dequant_f32(fmt, &p, x.len(), 0, i) as f64;
                let blk = &raw[(i / 256) * fmt.block_bytes()..][..fmt.block_bytes()];
                let (step, a) = grid(fmt, blk, (i % 256) / sub);
                let best = (0..=qmax).map(|qq| (xv as f64 - (a + step * qq as f64)).abs()).fold(f64::INFINITY, f64::min);
                let e = (xv as f64 - wv).abs();
                assert!(e <= best + step.abs() * 1e-6 + 1e-30, "{fmt:?} element {i}: |{xv} - {wv}| = {e}, nearest {best}");
                // the weighted error the imatrix path minimises
                num += w[i] as f64 * e * e;
                den += w[i] as f64 * (xv as f64).powi(2);
            }
            let rms = (num / den).sqrt();
            assert!(rms < rms_bound(fmt), "{fmt:?} weighted relative RMS error {rms}");
        }
    }

    /// Rows of Gaussian-like values with outliers and both signs, at several scales.
    fn rows(seed: u64, n: usize) -> Vec<f32> {
        let mut r = Rng::new(seed);
        let mut v = Vec::with_capacity(n * 256);
        for i in 0..n {
            let s = [1e-3f32, 0.05, 1.0, 300.0][i % 4];
            for _ in 0..256 {
                let mut g = (0..4).fold(0.0f32, |a, _| add(a, r.uniform(-1.0, 1.0)));
                if r.next_u32().is_multiple_of(50) {
                    g = mul(g, 12.0);
                }
                v.push(mul(g, s));
            }
        }
        v
    }

    #[test]
    fn deterministic() {
        let x = rows(3, 64);
        for fmt in ALL {
            let a = q(fmt, &x);
            assert_eq!(a, q(fmt, &x), "{fmt:?}");
            // blocks are independent: one row at a time gives the same bytes
            let per: Vec<u8> = x.chunks(256).flat_map(|r| q(fmt, r)).collect();
            assert_eq!(a, per, "{fmt:?}");
        }
    }

    /// Q8_0: |x - w| <= d/2 + 127 |d - d16| (d = amax/127 unrounded; the second term is the f16
    /// rounding of the stored scale), up to f32 rounding.
    #[test]
    fn q8_0_round_trip_bound() {
        let x = rows(11, 64);
        let w = dequant(GgufFormat::Q8_0, &q(GgufFormat::Q8_0, &x), x.len());
        let mut worst = 0.0f64;
        for (b, (xb, wb)) in x.chunks(32).zip(w.chunks(32)).enumerate() {
            let amax = xb.iter().fold(0.0f32, |a, v| a.max(v.abs())) as f64;
            let d = amax / 127.0;
            let d16 = f16_to_f32(f32_to_f16(div(amax as f32, 127.0))) as f64;
            let bound = 0.5 * d + 127.0 * (d - d16).abs();
            for (&xv, &wv) in xb.iter().zip(wb) {
                let e = (xv as f64 - wv as f64).abs();
                assert!(e <= bound * (1.0 + 1e-6), "block {b}: |{xv} - {wv}| = {e} > {bound}");
                if d >= 2f64.powi(-14) {
                    worst = worst.max(e / d); // normal f16 d: |d - d16| <= d * 2^-11
                }
            }
        }
        assert!(worst <= 0.5 + 127.0 / 2048.0 + 1e-6, "{worst}"); // <= d (1/2 + 127 * 2^-11)
    }

    /// Q4_K and Q6_K: every element's code is the nearest point of its sub-block's grid
    /// (`d*sc*q - dmin*m` over q in 0..=15, or `d*sc*(q - 32)` over q in 0..=63), up to the
    /// rounding of the division that picks it: |x - w| <= min_q |x - grid(q)| + step * 2^-20.
    /// Hence |x - w| <= step / 2 for x inside the grid's range.
    #[test]
    fn k_quant_round_trip_is_nearest_grid_point() {
        let x = rows(5, 64);
        for fmt in [GgufFormat::Q4K, GgufFormat::Q6K] {
            let raw = q(fmt, &x);
            let p = repack(fmt, &raw, 1, x.len()).unwrap();
            let (sub, qmax) = sub_qmax(fmt);
            let mut rel = (0.0f64, 0.0f64);
            for (i, &xv) in x.iter().enumerate() {
                let w = dequant_f32(fmt, &p, x.len(), 0, i) as f64;
                // the grid from two decoded points of the same sub-block: grid(q) = a + step*q
                let blk = &raw[(i / 256) * fmt.block_bytes()..][..fmt.block_bytes()];
                let (step, a) = grid(fmt, blk, (i % 256) / sub);
                let best = (0..=qmax).map(|qq| (xv as f64 - (a + step * qq as f64)).abs()).fold(f64::INFINITY, f64::min);
                let e = (xv as f64 - w).abs();
                assert!(e <= best + step.abs() * 1e-6 + 1e-30, "{fmt:?} element {i}: |{xv} - {w}| = {e}, nearest {best}");
                rel = (rel.0 + e * e, rel.1 + (xv as f64).powi(2));
            }
            let rms = (rel.0 / rel.1).sqrt();
            assert!(rms < rms_bound(fmt), "{fmt:?} relative RMS error {rms}");
        }
    }

    /// (sub-block length, largest quant) of a gridded format.
    fn sub_qmax(fmt: GgufFormat) -> (usize, i32) {
        match fmt {
            GgufFormat::Q4K => (32, 15),
            GgufFormat::Q5K | GgufFormat::Q5_0 => (32, 31),
            _ => (16, 63),
        }
    }

    fn rms_bound(fmt: GgufFormat) -> f64 {
        match fmt {
            GgufFormat::Q4K => 0.12,
            GgufFormat::Q5K | GgufFormat::Q5_0 => 0.07,
            _ => 0.05,
        }
    }

    /// (step, offset) of sub-block j's dequantisation grid, decoded from the raw block bytes.
    fn grid(fmt: GgufFormat, blk: &[u8], j: usize) -> (f64, f64) {
        if fmt == GgufFormat::Q5_0 {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
            (d, -16.0 * d)
        } else if fmt == GgufFormat::Q4K || fmt == GgufFormat::Q5K {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
            let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]])) as f64;
            let (sc, m) = scale_min_k4(j, blk[4..16].try_into().unwrap());
            (d * sc as f64, -dmin * m as f64)
        } else {
            let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]])) as f64;
            let s = d * (blk[192 + j] as i8) as f64;
            (s, -32.0 * s)
        }
    }
}
