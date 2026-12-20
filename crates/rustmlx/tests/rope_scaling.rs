#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! RoPE frequency scaling and rotary dims (docs/FP_CONTRACT_ROPE.md):
//! - every scheme's tables: GPU == CPU == an independent re-derivation of the pinned formulas,
//!   bit for bit, and the rotation with them GPU == CPU, up to the end of the position range;
//! - agreement with Hugging Face's `ROPE_INIT_FUNCTIONS` (fixtures/rope_hf.json, made by
//!   scripts/rope_hf_reference.py): the formulas to f64 rounding, HF's shipped f32 to f32 rounding;
//! - config resolution and the rotary-dims validator: every bad input is an error.

use reference::rope::{PI, ceil_f64, exp_f64, floor_f64, ln_f64, sin_cos_f64};
use rustmlx::json::{self, Json};
use rustmlx::rope::{self, Scaling};
use rustmlx::{Array, Device, Error};

/// The pinned inverse frequencies, written again from the contract text (not shared with
/// `reference::rope::inv_freq`).
fn oracle_inv(d: usize, base: f64, s: &Scaling, l: u64) -> Vec<f64> {
    let df = d as f64;
    let e = |b: f64| -> Vec<f64> {
        let lb = ln_f64(b);
        (0..d / 2).map(|j| exp_f64(-((2 * j) as f64 / df) * lb)).collect()
    };
    let ej = e(base);
    match s {
        Scaling::None => ej,
        Scaling::FreqDivisors { divisors } => ej.into_iter().zip(divisors).map(|(x, &q)| x / f64::from(q)).collect(),
        Scaling::Linear { factor } => ej.into_iter().map(|x| x / factor).collect(),
        Scaling::Dynamic { factor: f, max_position_embeddings: m } => {
            if (l as f64) <= *m {
                ej
            } else {
                let r = ((f * l as f64) / m) - (f - 1.0);
                e(base * exp_f64((df / (df - 2.0)) * ln_f64(r)))
            }
        }
        Scaling::Llama3 { factor: f, low_freq_factor: lo, high_freq_factor: hi, original_max_position_embeddings: l0 } => ej
            .into_iter()
            .map(|x| {
                let lam = (PI + PI) / x;
                if lam < l0 / hi {
                    x
                } else if lam > l0 / lo {
                    x / f
                } else {
                    let s = ((l0 / lam) - lo) / (hi - lo);
                    (((1.0 - s) * x) / f) + (s * x)
                }
            })
            .collect(),
        Scaling::Yarn { factor: f, original_max_position_embeddings: l0, beta_fast, beta_slow, truncate, .. } => {
            let c = |b: f64| (df * ln_f64(l0 / ((b * 2.0) * PI))) / (2.0 * ln_f64(base));
            let (lo, hi) = if *truncate { (floor_f64(c(*beta_fast)), ceil_f64(c(*beta_slow))) } else { (c(*beta_fast), c(*beta_slow)) };
            let lo = lo.max(0.0);
            let hi = hi.min(df - 1.0);
            let hi = if lo == hi { hi + 0.001 } else { hi };
            (0..d / 2)
                .map(|j| {
                    let ramp = ((j as f64 - lo) / (hi - lo)).clamp(0.0, 1.0);
                    let x = 1.0 - ramp;
                    ((ej[j] / f) * (1.0 - x)) + (ej[j] * x)
                })
                .collect()
        }
    }
}

fn oracle_tables(offset: u32, t: usize, inv: &[f64], amp: f64) -> Vec<u32> {
    let mut c = vec![];
    let mut s = vec![];
    for p in 0..t {
        for &f in inv {
            let (sn, cs) = sin_cos_f64((offset as f64 + p as f64) * f);
            c.push(reference::fp::flush((amp * cs) as f32).to_bits());
            s.push(reference::fp::flush((amp * sn) as f32).to_bits());
        }
    }
    c.extend(s);
    c
}

fn schemes() -> Vec<(&'static str, Scaling)> {
    // real configs use power-of-two factors, under which some reorderings are exact; the
    // non-dyadic variants make every reordering of a formula visible in the f64 bits
    let yarn = |factor: f64, l0: f64, bf: f64, bs: f64, truncate: bool, att: f64| Scaling::Yarn {
        factor,
        original_max_position_embeddings: l0,
        beta_fast: bf,
        beta_slow: bs,
        truncate,
        attention_factor: att,
    };
    let llama3 = |factor: f64, lo: f64, hi: f64, l0: f64| Scaling::Llama3 { factor, low_freq_factor: lo, high_freq_factor: hi, original_max_position_embeddings: l0 };
    vec![
        ("none", Scaling::None),
        ("linear", Scaling::Linear { factor: 4.0 }),
        ("linear-3", Scaling::Linear { factor: 3.0 }),
        ("dynamic", Scaling::Dynamic { factor: 2.0, max_position_embeddings: 4096.0 }),
        ("dynamic-3", Scaling::Dynamic { factor: 3.0, max_position_embeddings: 1000.0 }),
        ("llama3", llama3(8.0, 1.0, 4.0, 8192.0)),
        ("llama3-odd", llama3(6.0, 1.5, 5.0, 6000.0)),
        ("yarn", yarn(4.0, 32768.0, 32.0, 1.0, true, reference::rope::yarn_mscale(4.0, 1.0))),
        ("yarn-odd", yarn(5.0, 3000.0, 24.0, 1.5, true, reference::rope::yarn_mscale(5.0, 1.0))),
        // beta_fast == beta_slow, untruncated: lo == hi (the 0.001 guard)
        ("yarn-degenerate", yarn(2.0, 2048.0, 4.0, 4.0, false, 1.0)),
        // beta_fast < beta_slow: floor(lo) == ceil(hi) (30 at 128 dims), so the guard is hit at j = lo
        ("yarn-inverted-betas", yarn(2.0, 2048.0, 4.0, 5.0, true, 1.0)),
        ("yarn-untruncated", yarn(32.0, 4096.0, 32.0, 1.0, false, 1.25)),
        ("yarn-untruncated-odd", yarn(7.0, 5000.0, 30.0, 1.0, false, 1.1)),
    ]
}

fn bits(c: &Array, s: &Array) -> Vec<u32> {
    let mut v = c.to_bits().unwrap();
    v.extend(s.to_bits().unwrap());
    v
}

#[test]
fn scaled_tables_gpu_cpu_and_oracle_agree() {
    for (name, sc) in schemes() {
        for (dims, base) in [(128usize, 10_000.0), (96, 10_000.0), (80, 1e6), (64, 500_000.0), (32, 1e6), (6, 10_000.0)] {
            for (offset, t, seq_len) in [(0u32, 33usize, 33u64), (4090, 12, 4102), (131_072, 5, 131_077), (1_000_000, 3, 1_000_003)] {
                let g = rope::scaled_tables(offset, t, dims, base, &sc, seq_len, Device::Gpu).unwrap();
                let c = rope::scaled_tables(offset, t, dims, base, &sc, seq_len, Device::Cpu).unwrap();
                let inv = oracle_inv(dims, base, &sc, seq_len);
                // the f64 frequencies themselves, bit for bit (a reordering inside a formula
                // moves them by an ulp, which the f32 tables rarely show)
                let got: Vec<u64> = reference::rope::inv_freq(dims, base, &sc, seq_len).iter().map(|x| x.to_bits()).collect();
                assert_eq!(got, inv.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "{name} dims={dims} base={base} inv_freq");
                let want = oracle_tables(offset, t, &inv, sc.attention_factor());
                assert_eq!(bits(&g.0, &g.1), want, "{name} dims={dims} base={base} offset={offset} GPU");
                assert_eq!(bits(&c.0, &c.1), want, "{name} dims={dims} base={base} offset={offset} CPU");
            }
        }
    }
    // GGUF rope_freqs divisors (Llama 3.1 style: 1, the factor, and non-dyadic smoothed values)
    for (dims, base) in [(128usize, 500_000.0), (96, 10_000.0), (6, 10_000.0)] {
        let divisors: Vec<f32> = (0..dims / 2).map(|j| [1.0, 8.0, 2.694_53, 3.0, 1.000_1][j % 5]).collect();
        let sc = Scaling::FreqDivisors { divisors };
        for (offset, t) in [(0u32, 33usize), (131_072, 5)] {
            let g = rope::scaled_tables(offset, t, dims, base, &sc, 0, Device::Gpu).unwrap();
            let c = rope::scaled_tables(offset, t, dims, base, &sc, 0, Device::Cpu).unwrap();
            let inv = oracle_inv(dims, base, &sc, 0);
            let got: Vec<u64> = reference::rope::inv_freq(dims, base, &sc, 0).iter().map(|x| x.to_bits()).collect();
            assert_eq!(got, inv.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "divisors dims={dims} inv_freq");
            let want = oracle_tables(offset, t, &inv, 1.0);
            assert_eq!(bits(&g.0, &g.1), want, "divisors dims={dims} offset={offset} GPU");
            assert_eq!(bits(&c.0, &c.1), want, "divisors dims={dims} offset={offset} CPU");
        }
    }
    // the wrong length, a zero or a non-finite divisor are refused
    for bad in [vec![1.0f32; 3], vec![1.0, 0.0, 1.0, 1.0], vec![1.0, f32::INFINITY, 1.0, 1.0], vec![1.0, -2.0, 1.0, 1.0]] {
        assert!(rope::scaled_tables(0, 4, 8, 10_000.0, &Scaling::FreqDivisors { divisors: bad.clone() }, 0, Device::Cpu).is_err(), "{bad:?}");
    }
    // the identity scaling reproduces the unscaled tables exactly (attention factor 1)
    let (a, b) = rustmlx::rope_tables(77, 9, 64, 1e6, 1.0, Device::Gpu).unwrap();
    let (c, d) = rope::scaled_tables(77, 9, 64, 1e6, &Scaling::None, 0, Device::Gpu).unwrap();
    assert_eq!(bits(&a, &b), bits(&c, &d));
}

/// The rotation with scaled tables, GPU == CPU, at positions up to the end of the contract's
/// range (|angle| <= 1.6e6, so positions < 1.6M with inv_0 = 1).
#[test]
fn scaled_rotation_streams_agree_at_high_positions() {
    let mut r = reference::rng::Rng::new(71);
    let (h, t, d) = (2usize, 4usize, 64usize);
    let x: Vec<f32> = (0..h * t * d).map(|_| r.uniform(-3.0, 3.0)).collect();
    for (name, sc) in schemes() {
        for offset in [0u32, 1_000_000, 1_599_996] {
            let run = |dev: Device| {
                let (c, s) = rope::scaled_tables(offset, t, 48, 1e6, &sc, u64::from(offset) + t as u64, dev).unwrap();
                Array::from_slice(&x, &[h, t, d], dev).unwrap().astype(rustmlx::Dtype::BF16).rope(&c, &s, false).to_bits().unwrap()
            };
            assert_eq!(run(Device::Gpu), run(Device::Cpu), "{name} offset={offset}");
        }
    }
    // beyond the range: a clear error, never NaN tables (positions are u32; the contract stops at 1.6e6)
    for offset in [1_600_001u32, u32::MAX - 4] {
        assert!(matches!(rope::scaled_tables(offset, 4, 64, 1e6, &Scaling::None, 0, Device::Gpu), Err(Error::InvalidArgument(_))));
        assert!(rustmlx::rope_tables(offset, 4, 64, 1e6, 1.0, Device::Gpu).is_err());
    }
    // the bound is on the largest angle, not the position: linear x4 runs 4x further
    assert!(rope::scaled_tables(6_000_000, 4, 64, 1e6, &Scaling::Linear { factor: 4.0 }, 0, Device::Gpu).is_ok());
}

fn cfg(text: &str) -> Json {
    json::parse(text).unwrap()
}

fn rope_base(t: &Json) -> f64 {
    t.get("rope_parameters").and_then(|r| r.get("rope_theta")).or_else(|| t.get("rope_theta")).and_then(Json::as_f64).unwrap()
}

/// HF's `ROPE_INIT_FUNCTIONS` (transformers 5.27): the f64-evaluated formulas agree to a few
/// f64 ulps; HF's shipped f32 inverse frequencies and tables to f32 rounding.
#[test]
fn agrees_with_hugging_face() {
    let doc = json::parse(&std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/rope_hf.json")).unwrap()).unwrap();
    let nums = |v: &Json| -> Vec<f64> { v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect() };
    let rel = |a: f64, b: f64| (a - b).abs() / b.abs();
    let (mut w64, mut w32, mut wtab, mut watt) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for case in doc.get("cases").unwrap().as_array().unwrap() {
        let name = case.get("name").unwrap().as_str().unwrap();
        let t = case.get("text_config").unwrap();
        let sc = rope::scaling_from_config(t).unwrap();
        let hd = t.get("head_dim").unwrap().as_u64().unwrap() as usize;
        let dims = rope::rotary_dim(hd, rope::partial_rotary_factor(t).unwrap().unwrap_or(1.0)).unwrap(); // (HF's fixtures: absent = 1)
        let seq_len = case.get("seq_len").and_then(Json::as_u64).unwrap_or(0);
        let ours = reference::rope::inv_freq(dims, rope_base(t), &sc, seq_len);
        let (h64, h32) = (nums(case.get("inv_freq_f64").unwrap()), nums(case.get("inv_freq_f32").unwrap()));
        assert_eq!(ours.len(), h64.len(), "{name}");
        let e64 = ours.iter().zip(&h64).map(|(&a, &b)| rel(a, b)).fold(0.0, f64::max);
        let e32 = ours.iter().zip(&h32).map(|(&a, &b)| rel(a, b)).fold(0.0, f64::max);
        let att = rel(sc.attention_factor(), case.get("attention_factor").unwrap().as_f64().unwrap());
        assert!(e64 < 1e-14, "{name}: formula rel err {e64:e}");
        assert!(e32 < 1e-6, "{name}: vs HF f32 rel err {e32:e}");
        assert!(att < 1e-14, "{name}: attention factor rel err {att:e}");
        // HF's f32 tables: angles rounded to f32 (|err| <= ulp(angle)), so compare within that
        let pos = nums(case.get("positions").unwrap());
        let (hc, hs) = (case.get("cos_f32").unwrap().as_array().unwrap(), case.get("sin_f32").unwrap().as_array().unwrap());
        let (mut etab, mut eabs) = (0.0f64, 0.0f64);
        for (pi, &p) in pos.iter().enumerate() {
            let (c, s) = reference::rope::scaled_tables(p as u32, 1, dims, rope_base(t), &sc, seq_len);
            let (hc, hs) = (nums(&hc[pi]), nums(&hs[pi]));
            for j in 0..dims / 2 {
                let tol = 4.0 * f64::from(f32::EPSILON) * (1.0 + p * ours[j]);
                let e = (f64::from(c[j]) - hc[j]).abs().max((f64::from(s[j]) - hs[j]).abs());
                assert!(e <= tol, "{name} pos={p} j={j}: |ours - HF f32| {e:e} > {tol:e}");
                etab = etab.max(e / tol);
                eabs = eabs.max(e);
            }
        }
        println!("{name}: inv_freq max rel err vs HF f64 formula {e64:.2e}, vs HF f32 {e32:.2e}; attention factor {att:.1e}; tables max abs {eabs:.2e} ({etab:.2} of the f32-angle bound)");
        (w64, w32, wtab, watt) = (w64.max(e64), w32.max(e32), wtab.max(etab), watt.max(att));
    }
    println!("all: {w64:.2e} (f64 formula), {w32:.2e} (HF f32), attention factor {watt:.1e}, tables {wtab:.2} of bound");
}

#[test]
fn config_resolution() {
    let s = |t: &str| rope::scaling_from_config(&cfg(t));
    assert_eq!(s(r#"{"rope_theta":1e6}"#).unwrap(), Scaling::None);
    assert_eq!(s(r#"{"rope_scaling":null,"rope_parameters":null}"#).unwrap(), Scaling::None);
    assert_eq!(s(r#"{"rope_scaling":{"rope_type":"default","mrope_section":[24,20,20]}}"#).unwrap(), Scaling::None);
    assert_eq!(s(r#"{"rope_scaling":{"type":"linear","factor":2}}"#).unwrap(), Scaling::Linear { factor: 2.0 });
    assert_eq!(
        s(r#"{"max_position_embeddings":4096,"rope_parameters":{"rope_type":"dynamic","factor":2.0,"rope_theta":1e4}}"#).unwrap(),
        Scaling::Dynamic { factor: 2.0, max_position_embeddings: 4096.0 }
    );
    let l3 = r#"{"max_position_embeddings":131072,"rope_scaling":{"rope_type":"llama3","factor":8.0,"low_freq_factor":1.0,"high_freq_factor":4.0,"original_max_position_embeddings":8192}}"#;
    assert_eq!(s(l3).unwrap(), Scaling::Llama3 { factor: 8.0, low_freq_factor: 1.0, high_freq_factor: 4.0, original_max_position_embeddings: 8192.0 });
    // L0 falls back to the config's, then to max_position_embeddings
    let l3b = r#"{"max_position_embeddings":4096,"original_max_position_embeddings":2048,"rope_scaling":{"rope_type":"llama3","factor":8,"low_freq_factor":1,"high_freq_factor":4}}"#;
    assert!(matches!(s(l3b).unwrap(), Scaling::Llama3 { original_max_position_embeddings: 2048.0, .. }));
    // yarn: factor null -> max / L0; beta 0 -> default (HF's `or`); mscale pair
    let y = r#"{"max_position_embeddings":131072,"rope_scaling":{"type":"yarn","factor":null,"original_max_position_embeddings":32768,"beta_fast":0}}"#;
    let want = Scaling::Yarn { factor: 4.0, original_max_position_embeddings: 32768.0, beta_fast: 32.0, beta_slow: 1.0, truncate: true, attention_factor: reference::rope::yarn_mscale(4.0, 1.0) };
    assert_eq!(s(y).unwrap(), want);
    let ym = r#"{"rope_scaling":{"type":"yarn","factor":40,"original_max_position_embeddings":4096,"mscale":1.0,"mscale_all_dim":1.0}}"#;
    assert_eq!(s(ym).unwrap().attention_factor(), 1.0);
    let ym0 = r#"{"rope_scaling":{"type":"yarn","factor":40,"original_max_position_embeddings":4096,"mscale":1.0,"mscale_all_dim":0}}"#;
    assert_eq!(s(ym0).unwrap().attention_factor(), reference::rope::yarn_mscale(40.0, 1.0));
    // errors, never silently ignored
    let unsupported = |t: &str| matches!(s(t), Err(Error::Unsupported(m)) if m.contains("rope type"));
    assert!(unsupported(r#"{"rope_scaling":{"rope_type":"longrope","factor":2}}"#));
    assert!(unsupported(r#"{"rope_parameters":{"rope_type":"su"}}"#));
    assert!(unsupported(r#"{"rope_scaling":{"type":"mrope","mrope_section":[16,24,24]}}"#), "Qwen2-VL's legacy mrope type is not claimed");
    for bad in [
        r#"{"rope_scaling":{"rope_type":"linear"}}"#,
        r#"{"rope_scaling":{"rope_type":"linear","factor":0}}"#,
        r#"{"rope_scaling":{"rope_type":"linear","factor":"2"}}"#,
        r#"{"rope_scaling":{"rope_type":7}}"#,
        r#"{"rope_scaling":{"rope_type":"dynamic","factor":2}}"#,
        r#"{"max_position_embeddings":8192,"rope_scaling":{"rope_type":"llama3","factor":8,"low_freq_factor":1}}"#,
        r#"{"max_position_embeddings":8192,"rope_scaling":{"rope_type":"llama3","factor":8,"low_freq_factor":4,"high_freq_factor":4}}"#,
        r#"{"max_position_embeddings":8192,"original_max_position_embeddings":4096,"rope_scaling":{"rope_type":"yarn","factor":2,"original_max_position_embeddings":2048}}"#,
        r#"{"rope_scaling":{"rope_type":"yarn","factor":2,"original_max_position_embeddings":4096,"truncate":"no"}}"#,
        r#"{"rope_scaling":{"rope_type":"yarn","factor":2,"original_max_position_embeddings":4096,"attention_factor":-1.0}}"#,
        r#"{"rope_scaling":{"rope_type":"linear","factor":2},"rope_parameters":{"rope_type":"default"}}"#,
    ] {
        assert!(s(bad).is_err(), "{bad}");
    }
    let err = |t: &str| match s(t) {
        Err(e) => e.to_string(),
        Ok(sc) => panic!("{t} parsed as {sc:?}"),
    };
    // context lengths are >= 1 (a positive fraction is not a length)
    assert!(err(r#"{"max_position_embeddings":0.5,"rope_scaling":{"rope_type":"dynamic","factor":2}}"#).contains("max_position_embeddings 0.5 must be >= 1"));
    let y = |l0: &str| format!(r#"{{"max_position_embeddings":8192,"rope_scaling":{{"rope_type":"yarn","factor":2,"original_max_position_embeddings":{l0}}}}}"#);
    assert!(err(&y("0.25")).contains("original_max_position_embeddings 0.25 must be >= 1"));
    assert!(s(&y("1")).is_ok());
    // llama3 needs L0 (no silent fallback to max_position_embeddings; HF warns that it is invalid);
    // yarn keeps HF's fallback
    let l3 = r#"{"max_position_embeddings":131072,"rope_scaling":{"rope_type":"llama3","factor":8,"low_freq_factor":1,"high_freq_factor":4}}"#;
    assert!(err(l3).contains("llama3 needs original_max_position_embeddings"));
    let yf = r#"{"max_position_embeddings":4096,"rope_scaling":{"rope_type":"yarn","factor":2}}"#;
    assert!(matches!(s(yf).unwrap(), Scaling::Yarn { original_max_position_embeddings: 4096.0, .. }));
    // a negative beta is refused (no correction dim: HF raises on the ln); 0 is HF's `or` default
    let yb = |k: &str, v: &str| format!(r#"{{"rope_scaling":{{"rope_type":"yarn","factor":2,"original_max_position_embeddings":4096,"{k}":{v}}}}}"#);
    assert!(err(&yb("beta_fast", "-1")).contains("beta_fast -1 must be > 0"));
    assert!(err(&yb("beta_slow", "-0.5")).contains("beta_slow -0.5 must be > 0"));
    assert!(matches!(s(&yb("beta_slow", "0")).unwrap(), Scaling::Yarn { beta_slow: 1.0, .. }));
    // tables: a bad frequency, scale or attention factor is named as such, not as a range error
    let msg = |r: rustmlx::Result<(Array, Array)>| r.err().map(|e| e.to_string()).unwrap_or_default();
    let g = Device::Gpu;
    let m = msg(rope::scaled_tables(0, 4, 8, 1e4, &Scaling::Linear { factor: 0.0 }, 0, g));
    assert!(m.contains("inverse frequency 0 is inf") && !m.contains("range"), "{m}");
    let bad_amp = Scaling::Yarn { factor: 2.0, original_max_position_embeddings: 64.0, beta_fast: 32.0, beta_slow: 1.0, truncate: true, attention_factor: -1.0 };
    let m = msg(rope::scaled_tables(0, 4, 8, 1e4, &bad_amp, 0, g));
    assert!(m.contains("attention factor -1 must be finite and > 0"), "{m}");
    let m = msg(rustmlx::rope_tables(0, 4, 8, 1e4, f64::NAN, g));
    assert!(m.contains("position scale NaN"), "{m}");
    assert!(msg(rustmlx::rope_tables(1_700_000, 4, 8, 1e4, 1.0, g)).contains("out of range"));
    // dynamic needs more than 2 rotary dims
    assert!(rope::check_dims(&Scaling::Dynamic { factor: 2.0, max_position_embeddings: 8.0 }, 2).is_err());
}

#[test]
fn rotary_dims_are_validated() {
    assert_eq!(rope::rotary_dim(256, 0.25).unwrap(), 64);
    assert_eq!(rope::rotary_dim(128, 1.0).unwrap(), 128);
    assert_eq!(rope::rotary_dim(128, 0.015625).unwrap(), 2);
    for (hd, f) in [(128, 0.3), (100, 0.33), (128, 0.0), (128, 1.5), (128, 0.0078125), (128, f64::NAN), (128, -0.5), (6, 0.5)] {
        assert!(rope::rotary_dim(hd, f).is_err(), "head_dim {hd} factor {f}");
    }
    let p = |t: &str| rope::partial_rotary_factor(&cfg(t));
    assert_eq!(p(r#"{"partial_rotary_factor":0.5}"#).unwrap(), Some(0.5));
    assert_eq!(p(r#"{"partial_rotary_factor":null,"rope_parameters":{"partial_rotary_factor":0.25}}"#).unwrap(), Some(0.25));
    assert_eq!(p(r#"{"rope_parameters":null}"#).unwrap(), None);
    assert!(p(r#"{"partial_rotary_factor":"0.5"}"#).is_err());
    // the dense loader: partial RoPE is validated, then refused
    let dense = |extra: &str| {
        rustmlx::nn::Config::from_json(&cfg(&format!(
            r#"{{"model_type":"qwen3","hidden_size":64,"num_hidden_layers":1,"num_attention_heads":4,"head_dim":32,"intermediate_size":8,"vocab_size":8,"rms_norm_eps":1e-6,"rope_theta":1e4{extra}}}"#
        )))
    };
    assert!(dense("").is_ok());
    assert!(dense(r#","partial_rotary_factor":1.0"#).is_ok());
    assert!(matches!(dense(r#","partial_rotary_factor":0.5"#), Err(Error::Unsupported(_))));
    assert!(matches!(dense(r#","partial_rotary_factor":0.3"#), Err(Error::Format(_))));
    assert!(dense(r#","max_position_embeddings":64,"rope_scaling":{"rope_type":"yarn","factor":4,"original_max_position_embeddings":16}"#).is_ok());
    assert!(dense(r#","rope_scaling":{"rope_type":"longrope"}"#).is_err());
}
