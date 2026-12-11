//! FP-contract probes: the measurements behind docs/FP_CONTRACT.md, shared by the test
//! suite and the `fpcheck` binary. Each probe compares the GPU against `reference` and
//! reports mismatch counts; nothing in here asserts.

use crate::Context;
use metal::{MTLSize, Result};
use reference::fp::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, flush};
use reference::math::{exp_f32, log_f32};
use reference::ops;
use reference::rng::Rng;

type BinRef<'a> = (&'a str, &'a dyn Fn(f32, f32) -> f32);
type ConvRef<'a> = (&'a str, &'a str, &'a dyn Fn(f32) -> u16);

/// The checks that record hardware behaviour the kernels do not rely on, by exact name.
/// `tests/fp_probe.rs` pins each one's measured result and why the contract does not depend
/// on it, and checks that every probe is either here or a contract check.
pub const INFORMATIONAL: &[&str] = &["bfloat() == RNE(DAZ)", "compare flushes subnormal operands"];

#[derive(Debug, Clone)]
pub struct Check {
    pub name: String,
    pub checked: u64,
    pub mismatches: u64,
    pub example: Option<String>,
}

impl Check {
    pub fn ok(&self) -> bool {
        self.mismatches == 0
    }

    /// Records hardware behaviour the kernels do not rely on (one of [`INFORMATIONAL`]):
    /// reported, but not part of the contract's pass/fail. Every other check is a contract check.
    pub fn informational(&self) -> bool {
        INFORMATIONAL.contains(&self.name.as_str())
    }

    /// Fails the contract: a mismatch in behaviour the kernels rely on.
    pub fn breaks_contract(&self) -> bool {
        !self.ok() && !self.informational()
    }
}

/// Hardware-probe comparison: any NaN matches any NaN (payloads are hardware-defined).
/// Owned kernels must instead be compared on exact bits (they store the canonical NaN).
fn same(g: u32, w: f32) -> bool {
    g == w.to_bits() || (f32::from_bits(g).is_nan() && w.is_nan())
}

fn compare_f32(name: &str, a: &[f32], b: &[f32], gpu: &[f32], want: impl Fn(f32, f32) -> f32) -> Check {
    let mut mismatches = 0;
    let mut example = None;
    for i in 0..gpu.len() {
        let w = want(a[i], b[i]);
        if !same(gpu[i].to_bits(), w) {
            mismatches += 1;
            example.get_or_insert_with(|| {
                format!("a={:#010x} b={:#010x} gpu={:#010x} ref={:#010x}", a[i].to_bits(), b[i].to_bits(), gpu[i].to_bits(), w.to_bits())
            });
        }
    }
    Check { name: name.into(), checked: gpu.len() as u64, mismatches, example }
}

// ---------------------------------------------------------------------------------------
// Environment record

#[derive(Debug, Clone)]
pub struct Environment {
    pub macos: String,
    pub os_build: String,
    pub cpu: String,
    pub gpu: String,
    pub msl_version: &'static str,
}

fn sysctl(name: &core::ffi::CStr) -> String {
    metal::sys::sysctl_string(name).unwrap_or_else(|| "?".into())
}

pub fn environment(ctx: &Context) -> Environment {
    Environment {
        macos: sysctl(c"kern.osproductversion"),
        os_build: sysctl(c"kern.osversion"),
        cpu: sysctl(c"machdep.cpu.brand_string"),
        gpu: ctx.device.name(),
        msl_version: "3.2",
    }
}

// ---------------------------------------------------------------------------------------
// Fast probes (~100 ms total)

const N: usize = 1 << 20;

fn mixed_inputs(seed: u64) -> (Vec<f32>, Vec<f32>) {
    let mut r = Rng::new(seed);
    let a = (0..N)
        .map(|i| match i % 4 {
            0 => r.any_f32(),
            1 => f32::from_bits(r.next_u32() & 0x807f_ffff),
            2 => r.uniform(-4.0, 4.0),
            _ => f32::from_bits((r.next_u32() & 0x80ff_ffff) | 0x0080_0000),
        })
        .collect();
    let b = (0..N)
        .map(|i| match i % 3 {
            0 => r.any_f32(),
            1 => r.uniform(-1.0, 1.0),
            _ => f32::from_bits(r.next_u32() & 0x807f_ffff),
        })
        .collect();
    (a, b)
}

/// + * / sqrt rsqrt fma on 1M mixed inputs (random bits, subnormals, tiny normals).
pub fn arithmetic(ctx: &Context) -> Result<Vec<Check>> {
    let (a, b) = mixed_inputs(1);
    let cases: [BinRef; 7] = [
        ("probe_add", &ops::add),
        ("probe_sub", &ops::sub),
        ("probe_mul", &ops::mul),
        ("probe_div", &ops::div),
        ("probe_sqrt", &|x, _| ops::sqrt(x)),
        ("probe_rsqrt", &|x, _| ops::rsqrt(x)),
        ("probe_fma", &|x, z| ops::fma(x, z, x)),
    ];
    cases
        .iter()
        .map(|(k, f)| {
            let g = ctx.map_f32(k, &[&a, &b])?;
            Ok(compare_f32(&format!("{} (mixed)", &k[6..]), &a, &b, &g, f))
        })
        .collect()
}

/// Products/quotients/fmas straddling 2^-126: pins "tininess detected before rounding".
/// Also returns how many inputs would differ under flush-after-rounding (must be > 0,
/// otherwise the probe no longer discriminates).
pub fn underflow_boundary(ctx: &Context) -> Result<Vec<Check>> {
    let (mut a, mut b) = (vec![], vec![]);
    for k in 1..=4096u32 {
        for j in 0..16u32 {
            let x = f32::from_bits(0x3f80_0000 - k);
            let y = f32::from_bits(0x0080_0000 + j);
            a.extend([x, -x, y, -y]);
            b.extend([y, y, f32::from_bits(0x3f80_0000 + k), f32::from_bits(0x3f80_0000 + k)]);
        }
    }
    let discriminating = (0..a.len()).filter(|&i| flush(a[i] * b[i]) != ops::mul(a[i], b[i])).count() as u64;
    let mut out = vec![Check {
        name: "boundary inputs discriminate".into(),
        checked: a.len() as u64,
        mismatches: if discriminating > 0 { 0 } else { 1 },
        example: Some(format!("{discriminating} inputs round up to 2^-126 under IEEE")),
    }];
    let cases: [BinRef; 2] = [("probe_mul", &ops::mul), ("probe_div", &ops::div)];
    for (k, f) in cases {
        let g = ctx.map_f32(k, &[&a, &b])?;
        out.push(compare_f32(&format!("{} (2^-126 boundary)", &k[6..]), &a, &b, &g, f));
    }
    out.extend(fma_underflow_boundary(ctx)?);
    Ok(out)
}

/// fma(a, b, c) whose exact value straddles 2^-126, in two families:
/// (1) c = 0, a*b just below/above 2^-126 (the round-up-to-MIN case);
/// (2) cancellation: a*b ~ 2^-125, c ~ -2^-126, so a*b + c lands within a few ulp of 2^-126.
pub fn fma_underflow_boundary(ctx: &Context) -> Result<Vec<Check>> {
    let (mut a, mut b, mut c) = (vec![], vec![], vec![]);
    for k in 1..=2048u32 {
        for j in 0..16u32 {
            let x = f32::from_bits(0x3f80_0000 - k); // just below 1
            let y = f32::from_bits(0x0080_0000 + j); // just above 2^-126
            for (aa, cc) in [(x, 0.0f32), (-x, 0.0), (x, -0.0)] {
                a.push(aa);
                b.push(y);
                c.push(cc);
            }
            let x2 = f32::from_bits(0x4000_0000 - k); // just below 2
            for m in [0u32, 1, 7] {
                let cm = -f32::from_bits(0x0080_0000 + m);
                a.extend([x2, -x2]);
                b.extend([y, y]);
                c.extend([cm, -cm]);
            }
        }
    }
    let n = a.len();
    let naive = |i: usize| flush(flush(a[i]).mul_add(flush(b[i]), flush(c[i])));
    let discriminating = (0..n).filter(|&i| naive(i).to_bits() != ops::fma(a[i], b[i], c[i]).to_bits()).count();
    let near_min = (0..n).filter(|&i| (a[i] as f64 * b[i] as f64 + c[i] as f64).abs() < 2.0 * f32::MIN_POSITIVE as f64).count();

    let (ab, bb, cb, yb) = (ctx.buffer(&a)?, ctx.buffer(&b)?, ctx.buffer(&c)?, ctx.empty::<f32>(n)?);
    ctx.run_elementwise("probe_fma3", &[&ab, &bb, &cb, &yb], n)?;
    let g: Vec<f32> = yb.to_vec(0, n)?;
    let mut mismatches = 0;
    let mut example = None;
    for i in 0..n {
        let w = ops::fma(a[i], b[i], c[i]);
        if !same(g[i].to_bits(), w) {
            mismatches += 1;
            example.get_or_insert_with(|| format!("a={:#010x} b={:#010x} c={:#010x} gpu={:#010x} ref={:#010x}",
                a[i].to_bits(), b[i].to_bits(), c[i].to_bits(), g[i].to_bits(), w.to_bits()));
        }
    }
    Ok(vec![
        Check {
            name: "fma boundary inputs discriminate".into(),
            checked: n as u64,
            mismatches: if discriminating > 0 && near_min > n / 2 { 0 } else { 1 },
            example: Some(format!("{discriminating} differ under round-then-flush; {near_min} exact results within 2x of 2^-126")),
        },
        Check { name: "fma (2^-126 boundary)".into(), checked: n as u64, mismatches, example },
    ])
}

/// `x*z+x` must not be contracted into an FMA under the prelude pragmas.
pub fn contraction(ctx: &Context) -> Result<Check> {
    let mut r = Rng::new(7);
    let a: Vec<f32> = (0..N).map(|_| r.uniform(-2.0, 2.0)).collect();
    let b: Vec<f32> = (0..N).map(|_| r.uniform(-2.0, 2.0)).collect();
    let g = ctx.map_f32("probe_mul_add_unfused", &[&a, &b])?;
    Ok(compare_f32("x*z+x not contracted", &a, &b, &g, |x, z| ops::add(ops::mul(x, z), x)))
}

/// Same kernel compiled WITHOUT the contract pragma and with default options.
/// Informational: returns the number of contracted results (non-zero is expected today).
pub fn contraction_without_pragma(ctx: &Context) -> Result<u64> {
    let mut r = Rng::new(7);
    let a: Vec<f32> = (0..N).map(|_| r.uniform(-2.0, 2.0)).collect();
    let b: Vec<f32> = (0..N).map(|_| r.uniform(-2.0, 2.0)).collect();
    let src = crate::full_source().replace("#pragma METAL fp contract(off)", "");
    let lib = ctx.library_from(&src, &metal::CompileOptions::new()?)?;
    let pso = ctx.device.new_compute_pipeline(&lib.function("probe_mul_add_unfused")?)?;
    let (ab, bb, yb) = (ctx.buffer(&a)?, ctx.buffer(&b)?, ctx.empty::<f32>(N)?);
    ctx.run(|enc| {
        enc.set_pipeline(&pso);
        enc.set_buffer(0, &ab, 0);
        enc.set_buffer(1, &bb, 0);
        enc.set_buffer(2, &yb, 0);
        enc.set_value(3, N as u32);
        enc.dispatch_threads(MTLSize::x(N), MTLSize::x(crate::THREADGROUP));
        Ok(())
    })?;
    let g: Vec<f32> = yb.to_vec(0, N)?;
    Ok((0..N).filter(|&i| g[i].to_bits() != ops::add(ops::mul(a[i], b[i]), a[i]).to_bits()).count() as u64)
}

/// Hardware half() == RNE; hardware bfloat() == RNE(DAZ(x)) (documented, not used by kernels).
pub fn conversions(ctx: &Context) -> Result<Vec<Check>> {
    let mut r = Rng::new(3);
    let mut x: Vec<f32> = (0..N).map(|_| r.any_f32()).collect();
    for (i, xi) in x.iter_mut().enumerate().take(N / 2) {
        let base = f16_to_f32((i as u32 & 0xffff) as u16);
        *xi = if i % 2 == 0 { base } else { f32::from_bits(base.to_bits() + 0x1000) };
    }
    let bf16_hw = |v: f32| f32_to_bf16(flush(v));
    let cases: [ConvRef; 2] = [
        ("probe_f32_to_f16_hw", "half() == RNE", &f32_to_f16),
        ("probe_f32_to_bf16_hw", "bfloat() == RNE(DAZ)", &bf16_hw),
    ];
    cases
        .iter()
        .map(|(kernel, name, f)| {
            let xb = ctx.buffer(&x)?;
            let yb = ctx.empty::<u16>(N)?;
            ctx.run_elementwise(kernel, &[&xb, &yb], N)?;
            let y: Vec<u16> = yb.to_vec(0, N)?;
            let mut mismatches = 0;
            let mut example = None;
            for i in 0..N {
                if y[i] != f(x[i]) {
                    mismatches += 1;
                    example.get_or_insert_with(|| format!("x={:#010x} gpu={:#06x} ref={:#06x}", x[i].to_bits(), y[i], f(x[i])));
                }
            }
            Ok(Check { name: (*name).into(), checked: N as u64, mismatches, example })
        })
        .collect()
}

fn exhaustive_u16(ctx: &Context, kernel: &str, name: &str, reference: impl Fn(u16) -> u16) -> Result<Check> {
    let x: Vec<u16> = (0..=u16::MAX).collect();
    let xb = ctx.buffer(&x)?;
    let yb = ctx.empty::<u16>(x.len())?;
    ctx.run_elementwise(kernel, &[&xb, &yb], x.len())?;
    let y: Vec<u16> = yb.to_vec(0, x.len())?;
    let mut mismatches = 0;
    let mut example = None;
    for i in 0..x.len() {
        let w = reference(x[i]);
        if y[i] != w {
            mismatches += 1;
            example.get_or_insert_with(|| format!("x={:#06x} gpu={:#06x} ref={w:#06x}", x[i], y[i]));
        }
    }
    Ok(Check { name: name.into(), checked: x.len() as u64, mismatches, example })
}

/// Owned exp and log over every f16 and bf16 input.
pub fn owned_half_exhaustive(ctx: &Context) -> Result<Vec<Check>> {
    Ok(vec![
        exhaustive_u16(ctx, "exp_f16", "exp f16 (all 2^16)", |h| f32_to_f16(exp_f32(f16_to_f32(h))))?,
        exhaustive_u16(ctx, "exp_bf16", "exp bf16 (all 2^16)", |h| f32_to_bf16(exp_f32(bf16_to_f32(h))))?,
        exhaustive_u16(ctx, "log_f16", "log f16 (all 2^16)", |h| f32_to_f16(log_f32(f16_to_f32(h))))?,
        exhaustive_u16(ctx, "log_bf16", "log bf16 (all 2^16)", |h| f32_to_bf16(log_f32(bf16_to_f32(h))))?,
    ])
}

/// Does the hardware flush subnormal compare operands (`subnormal == 0` true)? Measured as
/// "matches flush-then-compare". Informational: comparison kernels flush by bit
/// manipulation first, so their results do not depend on it (and on a chip where this
/// check reports mismatches, that explicit flush is what keeps them exact).
pub fn compare_daz(ctx: &Context) -> Result<Check> {
    let mut a = vec![];
    for k in [1u32, 2, 0x0040_0000, 0x007f_ffff] {
        a.extend([f32::from_bits(k), f32::from_bits(k | 0x8000_0000)]);
    }
    let b = vec![0.0f32; a.len()];
    let g = ctx.map_f32("probe_cmp_eq_raw", &[&a, &b])?;
    let want = |x: f32, z: f32| if reference::fp::flush(x) == reference::fp::flush(z) { 1.0 } else { 0.0 };
    Ok(compare_f32("compare flushes subnormal operands", &a, &b, &g, want))
}

/// Mixture-of-experts routing selection (`moe_topk`) against `reference::moe::top_k_row` on
/// tie-heavy rows: equal values, +-0, subnormals (which must compare as zero), +-inf and NaN.
/// Selection uses only bit-flushed comparisons, so it is chip-independent by construction;
/// this checks that on the chip at hand.
pub fn moe_routing(ctx: &Context) -> Result<Check> {
    const E: usize = 128;
    const K: usize = 8;
    let specials = [0.0f32, -0.0, f32::from_bits(1), f32::from_bits(0x8000_0003), f32::from_bits(0x007f_ffff), f32::MIN_POSITIVE, 0.5, 0.5, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
    let mut r = Rng::new(0x0e0e);
    let rows = 256;
    let x: Vec<f32> = (0..rows * E)
        .map(|i| match (i / E) % 4 {
            0 => specials[r.next_u32() as usize % specials.len()],
            1 => if r.next_u32().is_multiple_of(2) { 0.25 } else { r.uniform(-1.0, 1.0) },
            2 => f32::from_bits(r.next_u32() % 64), // subnormals and zeros: all tie
            _ => r.uniform(-1.0, 1.0),
        })
        .collect();
    let xb = ctx.buffer(&x)?;
    let out = ctx.empty::<u32>(rows * K)?;
    let pso = ctx.pipeline("moe_topk_f32")?;
    ctx.run(|enc| {
        enc.set_pipeline(&pso);
        enc.set_buffer(0, &xb, 0);
        enc.set_buffer(1, &out, 0);
        enc.set_value(2, E as u32);
        enc.set_value(3, K as u32);
        enc.set_value(4, 0u32);
        enc.dispatch_threadgroups(MTLSize::x(rows), MTLSize::x(crate::THREADGROUP));
        Ok(())
    })?;
    let gpu: Vec<u32> = out.to_vec(0, rows * K)?;
    let (mut mismatches, mut example) = (0, None);
    for row in 0..rows {
        let want = reference::moe::top_k_row(&x[row * E..(row + 1) * E], K);
        if gpu[row * K..(row + 1) * K] != want[..] {
            mismatches += 1;
            example.get_or_insert_with(|| format!("row {row}: gpu {:?} ref {want:?}", &gpu[row * K..(row + 1) * K]));
        }
    }
    Ok(Check { name: "moe top-k selection (flushed compares, ties, NaN)".into(), checked: rows as u64, mismatches, example })
}

pub fn fast(ctx: &Context) -> Result<Vec<Check>> {
    let mut v = arithmetic(ctx)?;
    v.push(moe_routing(ctx)?);
    v.extend(underflow_boundary(ctx)?);
    v.push(contraction(ctx)?);
    v.push(compare_daz(ctx)?);
    v.extend(conversions(ctx)?);
    v.extend(owned_half_exhaustive(ctx)?);
    Ok(v)
}

// ---------------------------------------------------------------------------------------
// Exhaustive 2^32 sweeps (seconds each on M3 Ultra; use release builds)

/// Run an index-driven kernel over all 2^32 indices and count `check(idx, gpu_bits) == false`.
pub fn sweep_u32(ctx: &Context, kernel: &str, name: &str, check: impl Fn(u32, u32) -> bool + Sync) -> Result<Check> {
    const CHUNK: u64 = 1 << 26;
    let out = ctx.empty::<u32>(CHUNK as usize)?;
    let pso = ctx.pipeline(kernel)?;
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    let mut mismatches = 0;
    let mut example: Option<String> = None;
    for c in 0..((1u64 << 32) / CHUNK) {
        let base = (c * CHUNK) as u32;
        ctx.run(|enc| {
            enc.set_pipeline(&pso);
            enc.set_buffer(0, &out, 0);
            enc.set_value(1, base);
            enc.set_value(2, CHUNK as u32);
            enc.dispatch_threads(MTLSize::x(CHUNK as usize), MTLSize::x(crate::THREADGROUP));
            Ok(())
        })?;
        let y: Vec<u32> = out.to_vec(0, CHUNK as usize)?;
        let per = (CHUNK as usize).div_ceil(threads);
        let check = &check;
        let results: Vec<(u64, Option<(u32, u32)>)> = std::thread::scope(|s| {
            let hs: Vec<_> = y
                .chunks(per)
                .enumerate()
                .map(|(t, ys)| {
                    s.spawn(move || {
                        let mut bad = 0u64;
                        let mut first = None;
                        for (j, &g) in ys.iter().enumerate() {
                            let idx = base.wrapping_add((t * per + j) as u32);
                            if !check(idx, g) {
                                bad += 1;
                                first.get_or_insert((idx, g));
                            }
                        }
                        (bad, first)
                    })
                })
                .collect();
            // A checker thread can only fail by panicking; re-raise that panic as-is.
            hs.into_iter().map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e))).collect()
        });
        for (bad, first) in results {
            mismatches += bad;
            if let (None, Some((idx, g))) = (&example, first) {
                example = Some(format!("idx={idx:#010x} gpu={g:#010x}"));
            }
        }
    }
    Ok(Check { name: name.into(), checked: 1 << 32, mismatches, example })
}

pub fn exhaustive(ctx: &Context) -> Result<Vec<Check>> {
    Ok(vec![
        sweep_u32(ctx, "probe_sqrt_bits_from_index", "sqrt f32 (all 2^32)", |i, g| same(g, ops::sqrt(f32::from_bits(i))))?,
        sweep_u32(ctx, "probe_rsqrt_bits_from_index", "rsqrt f32 (all 2^32)", |i, g| same(g, ops::rsqrt(f32::from_bits(i))))?,
        sweep_u32(ctx, "probe_div_f16pairs_from_index", "div f32 (all f16 pairs)", |i, g| {
            same(g, ops::div(f16_to_f32((i >> 16) as u16), f16_to_f32(i as u16)))
        })?,
        // Owned kernel: exact bits, including the canonical NaN (no NaN-class leniency).
        sweep_u32(ctx, "exp_f32_bits_from_index", "exp f32 (all 2^32, exact bits)", |i, g| g == exp_f32(f32::from_bits(i)).to_bits())?,
        sweep_u32(ctx, "log_f32_bits_from_index", "log f32 (all 2^32, exact bits)", |i, g| g == log_f32(f32::from_bits(i)).to_bits())?,
        div_dense_extremes(ctx)?,
    ])
}

/// 16M random divisions whose quotients land near overflow / near 2^-126.
pub fn div_dense_extremes(ctx: &Context) -> Result<Check> {
    let mut r = Rng::new(5);
    const M: usize = 1 << 24;
    let (mut a, mut b) = (Vec::with_capacity(M), Vec::with_capacity(M));
    for i in 0..M {
        let (ea, eb) = match i % 4 {
            0 => (r.next_u32() % 8 + 247, r.next_u32() % 8 + 120),
            1 => (r.next_u32() % 8 + 1, r.next_u32() % 8 + 124),
            2 => (r.next_u32() % 8 + 120, r.next_u32() % 8 + 247),
            _ => (r.next_u32() % 254 + 1, r.next_u32() % 254 + 1),
        };
        a.push(f32::from_bits((r.next_u32() & 0x8000_0000) | (ea << 23) | (r.next_u32() & 0x7f_ffff)));
        b.push(f32::from_bits((r.next_u32() & 0x8000_0000) | (eb << 23) | (r.next_u32() & 0x7f_ffff)));
    }
    let g = ctx.map_f32("probe_div", &[&a, &b])?;
    Ok(compare_f32("div f32 (16M near extremes)", &a, &b, &g, ops::div))
}
