//! Llama 3.1 `rope_type: "llama3"`: the `rope_freqs.weight` tensor the reference converter
//! generates (`LlamaModel.generate_extra_tensors`, conversion/llama.py), bit for bit.
//!
//! The reference computes in `torch.float32`. Its inverse frequencies come from
//! `base ** (arange(0, dim, 2) / dim)`, a scalar-base `torch.pow` that torch on arm64 evaluates
//! with SLEEF's `powf` (u10, AdvSIMD, fused multiply-add); neither libm `powf` nor a correctly
//! rounded power reproduces it, so [`sleef_powf`] ports it. A Python number divided by a tensor
//! is `t.reciprocal() * number` (`Tensor.__rtruediv__`), `1 - t` is `rsub`, and Python numbers
//! become `f32` when combined with a tensor.

use super::{ferr, unsup};
use crate::json::Json;
use crate::{Error, Result};

/// The llama3 RoPE parameters, as `transformers` 4.57 requires them in `rope_scaling`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Llama3Rope {
    pub factor: f64,
    pub low_freq_factor: f64,
    pub high_freq_factor: f64,
    pub original_max_position_embeddings: f64,
}

/// The `rope_scaling` / `rope_parameters` object the reference reads
/// (`hparams.get("rope_parameters", hparams.get("rope_scaling")) or {}`), if it is llama3.
/// `Ok(None)` for no scaling or `"default"`. Every key `transformers` requires must be present
/// and a positive finite number, with `high_freq_factor > low_freq_factor`; any other key but
/// `rope_theta` (which must then equal `top_theta`) is refused.
pub(super) fn llama3_rope(cfg: &Json, top_theta: f64) -> Result<Option<Llama3Rope>> {
    let r = match cfg.get("rope_parameters") {
        Some(v) => v,
        None => match cfg.get("rope_scaling") {
            Some(v) => v,
            None => return Ok(None),
        },
    };
    if r.is_null() {
        return Ok(None);
    }
    let Some(o) = r.as_object() else { return Err(ferr(format!("rope scaling {} is not an object", r.to_json()))) };
    // transformers copies `type` over `rope_type`; the reference then reads `rope_type`
    if !o.iter().any(|(k, v)| (k == "rope_type" || k == "type") && v.as_str() == Some("llama3")) {
        return Ok(None);
    }
    // the reference reads only `rope_parameters` when both exist; transformers 4.57 only `rope_scaling`
    if let (Some(a), Some(b)) = (cfg.get("rope_parameters").filter(|v| !v.is_null()), cfg.get("rope_scaling").filter(|v| !v.is_null()))
        && a.to_json() != b.to_json()
    {
        return Err(unsup("rope_parameters and rope_scaling that differ"));
    }
    let num = |k: &str| -> Result<f64> {
        let v = o.iter().find(|(kk, _)| kk == k).map(|(_, v)| v).ok_or_else(|| unsup(format!("rope_type llama3 without {k}")))?;
        v.as_f64().filter(|x| x.is_finite() && *x > 0.0).ok_or_else(|| unsup(format!("rope llama3 {k} {} (a positive number)", v.to_json())))
    };
    let p = Llama3Rope {
        factor: num("factor")?,
        low_freq_factor: num("low_freq_factor")?,
        high_freq_factor: num("high_freq_factor")?,
        original_max_position_embeddings: num("original_max_position_embeddings")?,
    };
    if p.high_freq_factor <= p.low_freq_factor {
        return Err(unsup(format!("rope llama3 high_freq_factor {} <= low_freq_factor {}", p.high_freq_factor, p.low_freq_factor)));
    }
    for (k, v) in o {
        match k.as_str() {
            "rope_type" | "type" => {
                if v.as_str() != Some("llama3") {
                    return Err(unsup(format!("rope scaling {k} {}", v.to_json())));
                }
            }
            "factor" | "low_freq_factor" | "high_freq_factor" | "original_max_position_embeddings" => {}
            "rope_theta" if v.as_f64() == Some(top_theta) => {}
            _ => return Err(unsup(format!("rope llama3 key {k:?} {}", v.to_json()))),
        }
    }
    Ok(Some(p))
}

/// `rope_freqs.weight` (`F32 [dim / 2]`) for RoPE base `base` and head dimension `dim`.
pub(super) fn llama3_rope_freqs(p: &Llama3Rope, base: f64, dim: usize) -> Result<Vec<f32>> {
    if dim == 0 || !dim.is_multiple_of(2) {
        return Err(Error::Format(format!("rope llama3 head_dim {dim}")));
    }
    let f = |x: f64| x as f32;
    let old = p.original_max_position_embeddings;
    // `old / factor` in Python (f64), then compared against an f32 tensor as f32
    let (low_wavelen, high_wavelen) = (f(old / p.low_freq_factor), f(old / p.high_freq_factor));
    let two_pi = f(2.0 * std::f64::consts::PI);
    Ok((0..dim)
        .step_by(2)
        .map(|i| {
            let freq = 1.0 / sleef_powf(f(base), i as f32 / dim as f32);
            let wavelen = (1.0 / freq) * two_pi;
            if wavelen < high_wavelen {
                1.0
            } else if wavelen > low_wavelen {
                f(p.factor)
            } else {
                let smooth = ((1.0 / wavelen) * f(old) - f(p.low_freq_factor)) / f(p.high_freq_factor - p.low_freq_factor);
                1.0 / ((1.0 - smooth) / f(p.factor) + smooth)
            }
        })
        .collect())
}

/// A double-`f32` value `x + y` (SLEEF `vfloat2`).
#[derive(Clone, Copy)]
struct F2 {
    x: f32,
    y: f32,
}

const fn f2(x: f32, y: f32) -> F2 {
    F2 { x, y }
}

/// `c + a * b`, fused (`vfmaq_f32`).
fn fma(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}

/// `a * b - c`, fused.
fn fmapn(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, -c)
}

/// `c - a * b`, fused (`vfmsq_f32`).
fn fmanp(a: f32, b: f32, c: f32) -> f32 {
    (-a).mul_add(b, c)
}

fn add2_ff(x: f32, y: f32) -> F2 {
    let s = x + y;
    let v = s - x;
    f2(s, (x - (s - v)) + (y - v))
}

fn add2_f2f(x: F2, y: f32) -> F2 {
    let s = x.x + y;
    let v = s - x.x;
    let t = (x.x - (s - v)) + (y - v);
    f2(s, t + x.y)
}

fn add2_f2f2(x: F2, y: F2) -> F2 {
    let s = x.x + y.x;
    let v = s - x.x;
    let t = (x.x - (s - v)) + (y.x - v);
    f2(s, t + (x.y + y.y))
}

fn add_f2f2(x: F2, y: F2) -> F2 {
    let s = x.x + y.x;
    f2(s, (((x.x - s) + y.x) + x.y) + y.y)
}

fn add_ff2(x: f32, y: F2) -> F2 {
    let s = x + y.x;
    f2(s, ((x - s) + y.x) + y.y)
}

fn normalize(t: F2) -> F2 {
    let s = t.x + t.y;
    f2(s, (t.x - s) + t.y)
}

fn div_f2(n: F2, d: F2) -> F2 {
    let t = 1.0 / d.x;
    let s = n.x * t;
    let u = fmapn(t, n.x, s);
    let v = fmanp(d.y, t, fmanp(d.x, t, 1.0));
    f2(s, fma(s, v, fma(n.y, t, u)))
}

fn squ(x: F2) -> F2 {
    let s = x.x * x.x;
    f2(s, fma(x.x + x.x, x.y, fmapn(x.x, x.x, s)))
}

fn mul_f2f2(x: F2, y: F2) -> F2 {
    let s = x.x * y.x;
    f2(s, fma(x.x, y.y, fma(x.y, y.x, fmapn(x.x, y.x, s))))
}

fn mul_f2f(x: F2, y: f32) -> F2 {
    let s = x.x * y;
    f2(s, fma(x.y, y, fmapn(x.x, y, s)))
}

/// SLEEF `logkf`: `ln(d)` as a double-`f32`, for finite `d > 0`. Constants are SLEEF's `f32` literals.
fn logkf(mut d: f32) -> F2 {
    let tiny = d < f32::MIN_POSITIVE;
    if tiny {
        d *= 18_446_744_073_709_551_616.0; // 2^64
    }
    // vilogb2k / vldexp3: exponent field arithmetic
    let mut e = ((((d * (1.0f32 / 0.75f32)).to_bits() >> 23) & 0xff) as i32) - 0x7f;
    let m = f32::from_bits((d.to_bits() as i32).wrapping_add((-e) << 23) as u32);
    if tiny {
        e -= 64;
    }
    let x = div_f2(add2_ff(-1.0, m), add2_ff(1.0, m));
    let x2 = squ(x);
    let mut t = f32::from_bits(0x3e76_168a);
    t = fma(t, x2.x, f32::from_bits(0x3e91_fa4a));
    t = fma(t, x2.x, f32::from_bits(0x3ecc_cdd9));
    let c = f2(f32::from_bits(0x3f2a_aaaa), f32::from_bits(0x317d_b383));
    let mut s = mul_f2f(f2(f32::from_bits(0x3f31_7218), f32::from_bits(0xb102_e308)), e as f32); // ln 2
    s = add_f2f2(s, f2(x.x * 2.0, x.y * 2.0));
    add_f2f2(s, mul_f2f2(mul_f2f2(x2, x), add2_f2f2(mul_f2f(x2, t), c)))
}

/// SLEEF `vldexp_vf_vf_vi2`: `x * 2^q` in steps that cannot overflow the exponent field.
fn ldexp(mut x: f32, mut q: i32) -> f32 {
    let mut m = q >> 31;
    m = (((m + q) >> 6) - m) << 4;
    q -= m << 2;
    m = (m + 0x7f).clamp(0, 0xff);
    let u = f32::from_bits((m as u32) << 23);
    x = x * u * u * u * u;
    x * f32::from_bits(((q + 0x7f) as u32) << 23)
}

/// SLEEF `expkf`: `exp(d.x + d.y)`.
fn expkf(d: F2) -> f32 {
    const R_LN2: f32 = std::f32::consts::LOG2_E;
    const L2U: f32 = f32::from_bits(0x3f31_7200);
    const L2L: f32 = f32::from_bits(0x35bf_be8e);
    let q = ((d.x + d.y) * R_LN2).round_ties_even() as i32;
    let mut s = add2_f2f(d, q as f32 * -L2U);
    s = add2_f2f(s, q as f32 * -L2L);
    s = normalize(s);
    let mut u = f32::from_bits(0x3ab2_aef6);
    u = fma(u, s.x, f32::from_bits(0x3c09_116b));
    u = fma(u, s.x, f32::from_bits(0x3d2a_af4c));
    u = fma(u, s.x, f32::from_bits(0x3e2a_aa5e));
    u = fma(u, s.x, f32::from_bits(0x3eff_fffb));
    let t = add_ff2(1.0, add_f2f2(s, mul_f2f(squ(s), u)));
    if d.x < -104.0 { 0.0 } else { ldexp(t.x + t.y, q) }
}

/// `x ** y` for finite `x > 0` and finite `y`, bit-identical to SLEEF 3.6 `Sleef_powf4_u10`
/// (AdvSIMD, `ENABLE_FMA_SP`), which torch uses for `float32` `pow`.
pub(super) fn sleef_powf(x: f32, y: f32) -> f32 {
    if y == 0.0 || x == 1.0 {
        return 1.0;
    }
    let r = expkf(mul_f2f(logkf(x), y));
    if r.is_nan() { f32::INFINITY } else { r }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `tests/fixtures/llama3_rope_freqs.json`: the reference's code run by torch 2.16 (arm64)
    /// on real (Llama 3.1, 3.2 1B / 3B) and synthetic parameters
    /// (`scripts/gen_llama3_rope_freqs_fixture.py`).
    #[test]
    fn rope_freqs_match_the_reference_bytes() {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/llama3_rope_freqs.json");
        let cases = crate::json::parse_bytes(&std::fs::read(p).unwrap()).unwrap();
        let cases = cases.as_array().unwrap();
        assert_eq!(cases.len(), 11);
        for c in cases {
            let n = |k: &str| c.get(k).and_then(Json::as_f64).unwrap();
            let rp = Llama3Rope {
                factor: n("factor"),
                low_freq_factor: n("low_freq_factor"),
                high_freq_factor: n("high_freq_factor"),
                original_max_position_embeddings: n("original_max_position_embeddings"),
            };
            let got: Vec<u8> = llama3_rope_freqs(&rp, n("rope_theta"), n("head_dim") as usize).unwrap().iter().flat_map(|v| v.to_le_bytes()).collect();
            let want = c.get("f32_le_hex").and_then(Json::as_str).unwrap();
            let got_hex: String = got.iter().map(|b| format!("{b:02x}")).collect();
            assert_eq!(got_hex, want, "{}", c.to_json());
        }
    }

    #[test]
    fn sleef_powf_known_values() {
        // 10000 ** (arange(0, 24, 2) / 24)[5] in torch (libm powf gives 46.415886)
        assert_eq!(sleef_powf(10000.0, 10.0 / 24.0).to_bits(), 46.415_882_f32.to_bits());
        assert_eq!(sleef_powf(3.0, 0.0), 1.0);
        assert_eq!(sleef_powf(1.0, 7.5), 1.0);
        assert_eq!(sleef_powf(2.0, 10.0), 1024.0);
    }
}
