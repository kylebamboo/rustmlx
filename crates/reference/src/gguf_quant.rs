//! GGUF block quantisation, the encoder: f32 rows in, Q8_0 / Q4_K / Q6_K blocks out.
//!
//! Pinned in docs/FP_CONTRACT.md, "GGUF quantisation (encoder)"; derivation in
//! docs/QUANTIZE.md. Mirrors llama.cpp's `quantize_row_q8_0_ref`, `quantize_row_q4_K_ref` and
//! `quantize_row_q6_K_ref` (`ggml/src/ggml-quants.c`, the path `llama-quantize` takes without an
//! imatrix) op for op, with every `a*b + c` that the Homebrew build of llama.cpp contracts into
//! an fma written as `ops::fma` and every site it leaves unfused written as `mul` then `add`.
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
/// value of `row`, from an imatrix). `None` is the pinned `_ref` path. The weighted path
/// (`quantize_row_q4_K_impl` / `quantize_row_q6_K_impl`) is not implemented yet: `Some` is an
/// error for Q4_K and Q6_K, and ignored for Q8_0 exactly as llama.cpp's `quantize_q8_0` ignores it.
pub fn quantize(fmt: GgufFormat, row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    match fmt {
        GgufFormat::Q8_0 => quantize_q8_0(row, weights),
        GgufFormat::Q4K => quantize_q4_k(row, weights),
        GgufFormat::Q6K => quantize_q6_k(row, weights),
        // the other formats can be read (dequantised) but not yet written
        other => Err(format!("quantising to {} is not implemented (supported: Q8_0, Q4_K, Q6_K)", other.name())),
    }
}

/// Validate optional importance weights (the hook for imatrix quantisation).
fn no_weights(fmt: GgufFormat, row: &[f32], weights: Option<&[f32]>) -> Result<(), String> {
    match weights {
        None => Ok(()),
        Some(w) if w.len() != row.len() => Err(format!("{}: {} weights for {} values", fmt.name(), w.len(), row.len())),
        Some(_) => Err(format!("{}: importance-weighted (imatrix) quantisation is not implemented yet", fmt.name())),
    }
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

// ---- Q4_K -----------------------------------------------------------------------------------

/// llama.cpp `make_qkx2_quants` for n = 32, nmax = 15, rmin = -1, rdelta = 0.1, nstep = 20,
/// use_mad = false. Writes L, returns (scale, the_min).
fn make_qkx2(x: &[f32], w: &[f32; 32], l_out: &mut [u8]) -> (f32, f32) {
    const NMAX: i32 = 15;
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
    let quant = |iscale: f32, v: f32, min: f32| nearest_int(mul(iscale, sub(v, min))).clamp(0, NMAX);
    let iscale = div(NMAX as f32, sub(max, min));
    let mut scale = div(1.0, iscale);
    let mut best = 0.0f32;
    for i in 0..32 {
        let l = quant(iscale, x[i], min);
        l_out[i] = l as u8;
        let diff = sub(fma(scale, l as f32, min), x[i]);
        best = fma(w[i], mul(diff, diff), best);
    }
    let mut laux = [0u8; 32];
    for is in 0..=20 {
        let iscale = div(add(fma(is as f32, TENTH, -1.0), NMAX as f32), sub(max, min));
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

/// Q4_K super-blocks of `row` (`quantize_row_q4_K_ref`): 144 bytes per 256 values.
/// `weights` must be `None` for now (see [`quantize`]).
pub fn quantize_q4_k(row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    let fmt = GgufFormat::Q4K;
    no_weights(fmt, row, weights)?;
    let x = prepare(fmt, row)?;
    let mut out = Vec::with_capacity(x.len() / 256 * 144);
    for (b, x) in x.as_chunks::<256>().0.iter().enumerate() {
        let mut big_l = [0u8; 256];
        let (mut scales, mut mins) = ([0.0f32; 8], [0.0f32; 8]);
        let (mut max_scale, mut max_min) = (0.0f32, 0.0f32);
        for j in 0..8 {
            let xs = &x[32 * j..32 * j + 32];
            let sum_x2 = xs.iter().fold(0.0f32, |s, &v| add(s, mul(v, v)));
            let av_x = sqrt(div(sum_x2, 32.0));
            let w: [f32; 32] = std::array::from_fn(|l| add(av_x, xs[l].abs()));
            let (s, m) = make_qkx2(xs, &w, &mut big_l[32 * j..32 * j + 32]);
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
        for j in 0..8 {
            let (s6, m6) = crate::gguf::scale_min_k4(j, &sc);
            let dj = mul(f16_to_f32(d), s6 as f32);
            if dj == 0.0 {
                continue; // keeps make_qkx2's L, as llama.cpp does
            }
            let dm = mul(f16_to_f32(dmin), m6 as f32);
            for ii in 0..32 {
                big_l[32 * j + ii] = nearest_int(div(add(x[32 * j + ii], dm), dj)).clamp(0, 15) as u8;
            }
        }
        out.extend(d.to_le_bytes());
        out.extend(dmin.to_le_bytes());
        out.extend(sc);
        for c in 0..4 {
            out.extend((0..32).map(|l| big_l[64 * c + l] | (big_l[64 * c + 32 + l] << 4)));
        }
    }
    Ok(out)
}

// ---- Q6_K -----------------------------------------------------------------------------------

/// llama.cpp `make_qx_quants` for n = 16, nmax = 32, rmse_type = 1, no quant weights
/// (w = x^2). Writes L (as l + 32), returns the scale.
fn make_qx(x: &[f32], l_out: &mut [u8]) -> f32 {
    const NMAX: i32 = 32;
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
    // one pass: L values (clamped to [-32, 31]) and the weighted sums, in i order from +0
    let pass = |iscale: f32| {
        let (mut sumlx, mut suml2) = (0.0f32, 0.0f32);
        let mut ls = [0i32; 16];
        for (i, &v) in x.iter().enumerate() {
            let l = nearest_int(mul(iscale, v)).clamp(-NMAX, NMAX - 1);
            ls[i] = l;
            let w = mul(v, v);
            let lf = l as f32;
            sumlx = fma(mul(v, w), lf, sumlx);
            suml2 = fma(mul(w, lf), lf, suml2);
        }
        (ls, sumlx, suml2)
    };
    let store = |ls: &[i32; 16], l_out: &mut [u8]| {
        for (o, &l) in l_out.iter_mut().zip(ls) {
            *o = (l + NMAX) as u8;
        }
    };
    let (ls, sumlx, suml2) = pass(div(-NMAX as f32, mx));
    store(&ls, l_out);
    let mut scale = if suml2 != 0.0 { div(sumlx, suml2) } else { 0.0 };
    let mut best = mul(sumlx, scale);
    for is in -9i32..=9 {
        if is == 0 {
            continue;
        }
        let iscale = div(-fma(is as f32, TENTH, NMAX as f32), mx);
        let (ls, sumlx, suml2) = pass(iscale);
        if suml2 > 0.0 && mul(sumlx, sumlx) > mul(best, suml2) {
            store(&ls, l_out);
            scale = div(sumlx, suml2);
            best = mul(sumlx, scale);
        }
    }
    scale
}

/// Q6_K super-blocks of `row` (`quantize_row_q6_K_ref`): 210 bytes per 256 values.
/// `weights` must be `None` for now (see [`quantize`]).
pub fn quantize_q6_k(row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    let fmt = GgufFormat::Q6K;
    no_weights(fmt, row, weights)?;
    let x = prepare(fmt, row)?;
    let mut out = Vec::with_capacity(x.len() / 256 * 210);
    for (b, x) in x.as_chunks::<256>().0.iter().enumerate() {
        let mut big_l = [0u8; 256];
        let mut scales = [0.0f32; 16];
        let (mut max_scale, mut max_abs) = (0.0f32, 0.0f32);
        for ib in 0..16 {
            let s = make_qx(&x[16 * ib..16 * ib + 16], &mut big_l[16 * ib..16 * ib + 16]);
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

    const ALL: [GgufFormat; 3] = [GgufFormat::Q8_0, GgufFormat::Q4K, GgufFormat::Q6K];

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
            assert_eq!(q(fmt, &vec![0.0; k]), vec![0u8; k / fmt.block_elems() * fmt.block_bytes()], "{fmt:?}");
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
            // importance weights: length checked; only Q8_0 accepts (and ignores) them for now
            let x = vec![0.5; k];
            assert!(quantize(fmt, &x, Some(&[1.0])).is_err());
            assert_eq!(quantize(fmt, &x, Some(&vec![1.0; k])).is_ok(), fmt == GgufFormat::Q8_0);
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
            let (sub, qmax) = if fmt == GgufFormat::Q4K { (32, 15) } else { (16, 63) };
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
            assert!(rms < if fmt == GgufFormat::Q4K { 0.12 } else { 0.05 }, "{fmt:?} relative RMS error {rms}");
        }
    }

    /// (step, offset) of sub-block j's dequantisation grid, decoded from the raw block bytes.
    fn grid(fmt: GgufFormat, blk: &[u8], j: usize) -> (f64, f64) {
        if fmt == GgufFormat::Q4K {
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
