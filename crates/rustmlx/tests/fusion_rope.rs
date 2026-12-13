#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! RoPE members and matvec prologues in fused regions (docs/FP_CONTRACT.md, "Fusion";
//! docs/FP_CONTRACT_ROPE.md, "Fusion"): q/k-norm + RoPE as one RMSNorm-headed region (the
//! partner's normed value recomputed with the same bits), RoPE in headless regions, and cheap
//! elementwise regions as the prologue of the matvec that consumes them (SwiGLU refused). Fused ==
//! unfused == CPU, bit for bit, on adversarial values (NaN, ±inf, subnormals, ±0, huge and
//! tiny), partial-rotary boundaries, odd head counts and GQA, with the dispatch counts each
//! fusion promises; and two small model graphs (hybrid and dense) in which the fused kernels
//! are selected exactly where the pattern is present.

use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::{Array, BinaryOp, Device, EvalOptions, eval_with};

/// These tests count process-wide dispatches and read the kernel trace: one at a time.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn special(r: &mut Rng) -> f32 {
    let sign = |r: &mut Rng| if r.next_u32().is_multiple_of(2) { 1.0 } else { -1.0 };
    match r.next_u32() % 16 {
        0 => f32::NAN,
        1 => f32::INFINITY * sign(r),
        2 => f32::from_bits(r.next_u32() % 0x0080_0000) * sign(r), // subnormal
        3 => -0.0,
        4 => 0.0,
        5 => r.uniform(-1.0, 1.0) * 3.0e38,
        6 => r.uniform(-1.0, 1.0) * 1.0e-19,
        7 => r.uniform(-1.0, 1.0) * 100.0, // exp(-x) overflows / underflows in SiLU
        _ => r.uniform(-3.0, 3.0),
    }
}

fn data(r: &mut Rng, n: usize, specials: bool) -> Vec<f32> {
    (0..n).map(|_| if specials { special(r) } else { r.uniform(-3.0, 3.0) }).collect()
}

/// A leaf of dtype `dt`, already evaluated (so only the graph under test is counted).
fn leaf(v: &[f32], shape: &[usize], dt: Dtype, dev: Device) -> Array {
    let a = Array::from_slice(v, shape, dev).unwrap().astype(dt);
    a.eval().unwrap();
    a
}

/// Evaluate a freshly built graph's roots on `dev` with fusion on or off: (bits, dispatches,
/// the trace of the evaluation when `trace`).
fn run(build: &dyn Fn(Device) -> Vec<Array>, dev: Device, fuse: bool, trace: bool) -> (Vec<Vec<u32>>, usize, Vec<String>) {
    let roots = build(dev);
    let refs: Vec<&Array> = roots.iter().collect();
    if trace {
        rustmlx::alloc::set_kernel_profile(true);
        rustmlx::alloc::set_kernel_trace(true); // (clears it)
    }
    let d0 = rustmlx::alloc::dispatches();
    eval_with(&refs, EvalOptions { fuse }).unwrap();
    let d = rustmlx::alloc::dispatches() - d0;
    let tr = if trace {
        rustmlx::alloc::set_kernel_profile(false);
        let _ = rustmlx::alloc::kernel_profile();
        let tr: Vec<String> = rustmlx::alloc::kernel_trace().into_iter().map(|(s, _)| s).collect();
        rustmlx::alloc::set_kernel_trace(false);
        // no count over an empty trace may pass vacuously
        assert!(d == 0 || !tr.is_empty(), "a requested trace is empty ({d} dispatches)");
        tr
    } else {
        vec![]
    };
    (roots.iter().map(|a| a.to_bits().unwrap()).collect(), d, tr)
}

/// fused GPU == unfused GPU == CPU; returns the (fused, unfused) dispatch counts.
fn same(what: &str, build: &dyn Fn(Device) -> Vec<Array>) -> (usize, usize) {
    let (f, df, _) = run(build, Device::Gpu, true, false);
    let (u, du, _) = run(build, Device::Gpu, false, false);
    let (c, _, _) = run(build, Device::Cpu, false, false);
    for k in 0..f.len() {
        assert!(f[k] == u[k], "{what}: root {k} fused != unfused");
        assert!(f[k] == c[k], "{what}: root {k} GPU != CPU");
    }
    (df, du)
}

fn check(what: &str, build: &dyn Fn(Device) -> Vec<Array>, dispatches: (usize, usize)) {
    assert_eq!(same(what, build), dispatches, "{what}: (fused, unfused) dispatches");
}

/// Tables `[t, rd / 2]`: real ones from `rope_tables`, or adversarial values.
fn tables(t: usize, rd: usize, adversarial: bool, r: &mut Rng, dev: Device) -> (Array, Array) {
    if adversarial {
        let (c, s) = (data(r, t * rd / 2, true), data(r, t * rd / 2, true));
        (leaf(&c, &[t, rd / 2], Dtype::F32, dev), leaf(&s, &[t, rd / 2], Dtype::F32, dev))
    } else {
        let (c, s) = rustmlx::rope_tables(1234, t, rd, 1e6, 1.0, dev).unwrap();
        c.eval().unwrap();
        s.eval().unwrap();
        (c, s)
    }
}

/// The q/k-norm step of a decoder: `x [1, T, H, D]` normed per head (directly in `dt`, as
/// Qwen3, or in f32 between casts, as Qwen3.5's zero-centred norms), moved to `[1, H, T, D]`
/// and rotated.
fn qk_norm_rope(x: &Array, w: &Array, c: &Array, s: &Array, f32_norm: bool, trad: bool) -> Array {
    let n = if f32_norm { x.astype(Dtype::F32).try_rms_norm(w, 1e-6).unwrap().astype(x.dtype()) } else { x.try_rms_norm(w, 1e-6).unwrap() };
    n.try_transpose(&[0, 2, 1, 3]).unwrap().try_rope(c, s, trad).unwrap()
}

/// q/k-norm + RoPE in one dispatch per tensor: dtypes, both norm styles, both pair layouts,
/// head dims and rotary dims at every partial-rotary boundary (2, a quarter, half, all),
/// odd head counts, GQA (fewer k heads), adversarial activations, weights and tables.
#[test]
fn qk_norm_rope_one_dispatch() {
    let _g = serial();
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        for (d, heads) in [(2usize, (1usize, 1usize)), (8, (3, 1)), (64, (5, 1)), (128, (32, 8)), (256, (7, 2))] {
            let mut rds = vec![2, d / 2, d];
            if d >= 8 {
                rds.push(d / 4);
            }
            for rd in rds.into_iter().filter(|&rd| rd >= 2 && rd % 2 == 0) {
                for trad in [false, true] {
                    for adv in [false, true] {
                        let f32_norm = dt != Dtype::F32 && (d + rd).is_multiple_of(4);
                        let mut r = Rng::new((d * 1000 + rd * 10 + usize::from(trad) * 3 + usize::from(adv)) as u64);
                        let (qs, ks, ws) = (data(&mut r, heads.0 * d, true), data(&mut r, heads.1 * d, true), data(&mut r, d, adv));
                        let seed = r.next_u32();
                        let build = |dev: Device| {
                            let wdt = if f32_norm { Dtype::F32 } else { dt };
                            let w = leaf(&ws, &[d], wdt, dev);
                            let (c, s) = tables(1, rd, adv, &mut Rng::new(u64::from(seed)), dev);
                            let q = leaf(&qs, &[1, 1, heads.0, d], dt, dev);
                            let k = leaf(&ks, &[1, 1, heads.1, d], dt, dev);
                            vec![qk_norm_rope(&q, &w, &c, &s, f32_norm, trad), qk_norm_rope(&k, &w, &c, &s, f32_norm, trad)]
                        };
                        let what = format!("{dt:?} d {d} rd {rd} heads {heads:?} trad {trad} adv {adv} f32 norm {f32_norm}");
                        let (df, du) = same(&what, &build);
                        assert_eq!(df, 2, "{what}: one dispatch per tensor (unfused {du})");
                    }
                }
            }
        }
    }
}

/// The q/k-norm's prologue (a strided slice of a fused projection, as Qwen3.5's [query | gate]
/// heads) stays in the region: the partner's normed value recomputes the prologue too.
#[test]
fn qk_norm_rope_with_prologue() {
    let _g = serial();
    for (h, d, rd) in [(3usize, 64usize, 16usize), (16, 256, 64), (5, 128, 128)] {
        let mut r = Rng::new((h * d + rd) as u64);
        let (xs, ws) = (data(&mut r, h * 2 * d, true), data(&mut r, d, false));
        let build = |dev: Device| {
            let qg = leaf(&xs, &[1, 1, h, 2 * d], Dtype::BF16, dev);
            let q = qg.try_slice(-1, 0, d).unwrap();
            let w = leaf(&ws, &[d], Dtype::F32, dev);
            let (c, s) = tables(1, rd, false, &mut Rng::new(1), dev);
            vec![qk_norm_rope(&q, &w, &c, &s, true, false)]
        };
        let (df, _) = same(&format!("h {h} d {d} rd {rd}"), &build);
        assert_eq!(df, 1, "h {h} d {d} rd {rd}");
    }
}

/// Multi-token (`T > 1`) prefill q/k-norm + RoPE: transposing `[1, T, H, D]` to `[1, H, T, D]`
/// before `RmsNorm` fuses `Copy(transpose) + RmsNorm + Rope` into ONE dispatch per tensor and is
/// bit-identical to norming `[1, T, H, D]` before transposing.
#[test]
fn prefill_qk_norm_rope_one_dispatch() {
    let _g = serial();
    for dt in [Dtype::F32, Dtype::BF16] {
        for f32_norm in [false, true] {
            if f32_norm && dt == Dtype::F32 {
                continue;
            }
            for (t, h, d, rd) in [(5usize, 8usize, 64usize, 32usize), (16, 4, 128, 128)] {
                let mut r = Rng::new((t * 100 + h * 10 + d + usize::from(f32_norm)) as u64);
                let (qs, ws) = (data(&mut r, t * h * d, true), data(&mut r, d, false));
                let wdt = if f32_norm { Dtype::F32 } else { dt };
                let build_transposed_first = |dev: Device| {
                    let q = leaf(&qs, &[1, t, h, d], dt, dev).try_transpose(&[0, 2, 1, 3]).unwrap();
                    let w = leaf(&ws, &[d], wdt, dev);
                    let (c, s) = tables(t, rd, false, &mut Rng::new(7), dev);
                    let n = if f32_norm { q.astype(Dtype::F32).try_rms_norm(&w, 1e-6).unwrap().astype(dt) } else { q.try_rms_norm(&w, 1e-6).unwrap() };
                    vec![n.try_rope(&c, &s, false).unwrap()]
                };
                let (df, _) = same(&format!("prefill {dt:?} T {t} f32_norm {f32_norm}"), &build_transposed_first);
                assert_eq!(df, 1, "prefill Copy(transpose) + RmsNorm + Rope must be 1 dispatch");
                // Also equal bit-for-bit to norm-before-transpose
                let old = {
                    let q = leaf(&qs, &[1, t, h, d], dt, Device::Gpu);
                    let w = leaf(&ws, &[d], wdt, Device::Gpu);
                    let (c, s) = tables(t, rd, false, &mut Rng::new(7), Device::Gpu);
                    qk_norm_rope(&q, &w, &c, &s, f32_norm, false).to_bits().unwrap()
                };
                assert_eq!(build_transposed_first(Device::Gpu)[0].to_bits().unwrap(), old);
            }
        }
    }
}

/// RoPE in headless regions: its input computed in the region (partner recomputed), or an
/// external read at the partner, with an elementwise consumer of the rotation; several
/// positions (T > 1) and leading batch dims.
#[test]
fn rope_in_elementwise_regions() {
    let _g = serial();
    for dt in [Dtype::F32, Dtype::BF16] {
        for (b, h, t, d, rd) in [(1usize, 1usize, 1usize, 2usize, 2usize), (2, 3, 5, 8, 4), (1, 4, 7, 64, 16), (1, 2, 3, 128, 128)] {
            for trad in [false, true] {
                let mut r = Rng::new((b * 7 + h * 100 + t * 13 + d + rd) as u64 + u64::from(trad));
                let (xs, ys) = (data(&mut r, b * h * t * d, true), data(&mut r, b * h * t * d, true));
                let build = |dev: Device| {
                    let x = leaf(&xs, &[b, h, t, d], dt, dev);
                    let y = leaf(&ys, &[b, h, t, d], dt, dev);
                    let (c, s) = tables(t, rd, true, &mut Rng::new(5), dev);
                    let a = x.try_binary(&y, BinaryOp::Mul).unwrap().try_rope(&c, &s, trad).unwrap();
                    let z = x.try_rope(&c, &s, trad).unwrap().try_binary(&y, BinaryOp::Sub).unwrap();
                    vec![a, z]
                };
                check(&format!("{dt:?} {b}x{h}x{t}x{d} rd {rd} trad {trad}"), &build, (2, 4));
            }
        }
    }
}

/// Review fix: the planner counts a rope's cos/sin tables once per table shape, as the
/// generator binds them. Two ropes of different shapes (an alias view between them) sharing
/// tables, and `k` wheres adding two externals each: externals 4 + 2k, outputs 1, layout 1, so
/// k = 12 fills the 31 slots exactly and is one region (counting the tables per rope shape
/// refused the last where); k = 13 cannot be one region. Either way fused == unfused == CPU.
#[test]
fn rope_tables_count_once_per_table_shape() {
    let _g = serial();
    let mut r = Rng::new(91);
    let v: Vec<Vec<f32>> = (0..32).map(|_| data(&mut r, 16, true)).collect();
    for (k, fused) in [(12usize, 1usize), (13, 2)] {
        let build = |dev: Device| {
            let sh = [1usize, 2, 1, 8];
            let x = leaf(&v[0], &sh, Dtype::F32, dev).try_binary(&leaf(&v[1], &sh, Dtype::F32, dev), BinaryOp::Add).unwrap();
            let (c, s) = tables(1, 8, true, &mut Rng::new(6), dev);
            let r1 = x.try_rope(&c, &s, false).unwrap();
            let r2 = x.try_reshape(&[2, 1, 1, 8]).unwrap().try_rope(&c, &s, false).unwrap().try_reshape(&sh).unwrap();
            let mut out = r1.try_binary(&r2, BinaryOp::Add).unwrap();
            for i in 0..k {
                let cond = leaf(&v[2 + i], &sh, Dtype::F32, dev).try_compare(&leaf(&v[3 + i], &sh, Dtype::F32, dev), rustmlx::CompareOp::Gt).unwrap();
                cond.eval().unwrap();
                out = Array::try_where(&cond, &out, &leaf(&v[16 + i], &sh, Dtype::F32, dev)).unwrap();
            }
            vec![out]
        };
        let (df, _) = same(&format!("k {k}"), &build);
        assert_eq!(df, fused, "k {k}: fused dispatches");
    }
}

/// Where the rule refuses: a norm row that is not a multiple of the rope row (a pair would
/// leave the norm's row), and prefill (T > 1, H > 1: the transpose is a real copy, a region
/// boundary). Same bits, more dispatches. With one head the transpose is an alias view: fused.
#[test]
fn rope_not_fused_across_rows() {
    let _g = serial();
    let mut r = Rng::new(77);
    let (xs, ws) = (data(&mut r, 4 * 128, true), data(&mut r, 64, false));
    let build = |dev: Device| {
        // norm over 64-wide rows, rope over 128-wide rows
        let x = leaf(&xs, &[1, 1, 8, 64], Dtype::BF16, dev);
        let n = x.try_rms_norm(&leaf(&ws, &[64], Dtype::BF16, dev), 1e-6).unwrap().try_reshape(&[1, 4, 1, 128]).unwrap();
        let (c, s) = tables(1, 128, false, &mut Rng::new(0), dev);
        vec![n.try_rope(&c, &s, false).unwrap()]
    };
    check("norm row 64, rope row 128", &build, (2, 2));
    let (xs, ws) = (data(&mut r, 3 * 4 * 64, true), data(&mut r, 64, false));
    let prefill = |dev: Device| {
        let x = leaf(&xs, &[1, 3, 4, 64], Dtype::BF16, dev);
        let (c, s) = tables(3, 32, false, &mut Rng::new(0), dev);
        vec![qk_norm_rope(&x, &leaf(&ws, &[64], Dtype::BF16, dev), &c, &s, false, false)]
    };
    same("prefill", &prefill);
    let (_, _, tr) = run(&prefill, Device::Gpu, true, true);
    assert_eq!(count(&tr, &["Rope"]), 1, "prefill: {tr:#?}");
    // the transpose is a real copy: RoPE joins it (a headless region reading its partner through
    // the strided copy), not the norm
    assert_eq!(count(&tr, &["fused+RmsNorm", "Rope"]), 0, "prefill: {tr:#?}");
    assert_eq!(count(&tr, &["fused elementwise", "Copy Rope"]), 1, "prefill: {tr:#?}");
    // one head (H = 1, as an MQA k): moving the size-1 axis is an alias view even for T > 1,
    // so norm + RoPE is one region in prefill too
    let (xs, ws) = (data(&mut r, 3 * 64, true), data(&mut r, 64, false));
    let mqa = |dev: Device| {
        let x = leaf(&xs, &[1, 3, 1, 64], Dtype::BF16, dev);
        let (c, s) = tables(3, 32, false, &mut Rng::new(0), dev);
        vec![qk_norm_rope(&x, &leaf(&ws, &[64], Dtype::BF16, dev), &c, &s, false, false)]
    };
    assert_eq!(same("prefill, one head", &mqa).0, 1);
    let (_, _, tr) = run(&mqa, Device::Gpu, true, true);
    assert_eq!(count(&tr, &["fused+RmsNorm", "Rope"]), 1, "prefill, one head: {tr:#?}");
}

/// An elementwise prologue of the matvec that consumes it: `f(g, u) @ Wᵀ (+ residual)` with g, u
/// slices of one stored projection (as the stacked gate/up), M = 1 (matvec1) and M = 2..4
/// (matvec4), K around the 128/64-wide k tiles, N around the 32-column groups, a batch dim, and
/// the prologue's output also kept (written by column group 0). `f` = the gate product `g * u`
/// joins; `f` = SwiGLU is refused (costly ops are recomputed by every column group: measured
/// slower than its own dispatch), and still fuses with the copies that gather strided g and u.
/// The prologue joins when it is computed in a later level of the evaluation order than the
/// weight's view, as in a model (projection output -> slices -> f), not when g, u are leaves.
#[test]
fn matvec_prologue() {
    let _g = serial();
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        for (b, m, k, n) in [(1usize, 1usize, 1usize, 1usize), (1, 1, 63, 31), (1, 1, 64, 32), (1, 1, 129, 33), (1, 3, 300, 100), (2, 1, 128, 65), (1, 4, 257, 64)] {
            for (keep, swiglu) in [(false, false), (true, false), (false, true), (true, true)] {
                let mut r = Rng::new((b * 3 + m * 1000 + k * 10 + n) as u64 + u64::from(keep));
                let (gu, ws, res) = (data(&mut r, b * m * 2 * k, true), data(&mut r, n * k, false), data(&mut r, b * m * n, true));
                let build = |dev: Device| {
                    // computed (a sign flip, exact), as the projection output it stands for
                    let gu = leaf(&gu, &[b, m, 2 * k], dt, dev).try_neg().unwrap();
                    let (g, u) = (gu.try_slice(-1, 0, k).unwrap(), gu.try_slice(-1, k, 2 * k).unwrap());
                    let s = if swiglu { Array::swiglu(&g, &u) } else { g.try_binary(&u, BinaryOp::Mul).unwrap() };
                    let y = s.matmul(&leaf(&ws, &[n, k], dt, dev).t()).try_binary(&leaf(&res, &[b, m, n], dt, dev), BinaryOp::Add).unwrap();
                    if keep { vec![y, s] } else { vec![y] }
                };
                let what = format!("{dt:?} b {b} m {m} k {k} n {n} keep {keep} swiglu {swiglu}");
                let (df, du) = same(&what, &build);
                assert_eq!(df, if swiglu { 3 } else { 2 }, "{what}: the sign flip, then the prologue in the matvec region or not (unfused {du})");
                let (_, _, tr) = run(&build, Device::Gpu, true, true);
                assert_eq!(count(&tr, &["SwiGlu", "Matmul"]), 0, "{what}: {tr:#?}");
            }
        }
    }
}

/// Count the trace entries (one per dispatch) whose detail contains every one of `parts`.
fn count(trace: &[String], parts: &[&str]) -> usize {
    trace.iter().filter(|t| parts.iter().all(|p| t.contains(p))).count()
}

/// A decoder-shaped graph for one decode token: `layers` layers, softmax-attention-style
/// layers where `attention(i)`, others a stand-in token mixer; every layer a SwiGLU MLP.
/// Attention: stacked qkv matvec, per-head q/k norms, RoPE, a stand-in mixing of q, k and v,
/// o projection. Weights `bf16`; `f32_norm`: Qwen3.5-style norms.
fn decoder(dev: Device, layers: usize, attention: &dyn Fn(usize) -> bool, f32_norm: bool) -> Vec<Array> {
    let (hid, h, kvh, d, rd, inter) = (64usize, 4usize, 2usize, 32usize, if f32_norm { 8 } else { 32 }, 96usize);
    let mut r = Rng::new(31);
    let mut w = |shape: &[usize]| leaf(&data(&mut r, shape.iter().product(), false).iter().map(|v| v * 0.05).collect::<Vec<_>>(), shape, Dtype::BF16, dev);
    let wn = |dev: Device| leaf(&vec![1.0; d], &[d], if f32_norm { Dtype::F32 } else { Dtype::BF16 }, dev);
    let (c, s) = tables(1, rd, false, &mut Rng::new(0), dev);
    let mut x = w(&[1, 1, hid]);
    // transposed weights evaluated up front (the model's per-forward `w.t()` views land in the
    // evaluation order after their matmul's A input, and a window of the level sort can leave
    // one behind a region's first member: a planner limit, docs/MATMUL_TUNING.md)
    let mut wt = |shape: &[usize]| {
        let t = w(shape).t();
        t.eval().unwrap();
        t
    };
    let norm = |x: &Array, wt: &Array| x.try_rms_norm(wt, 1e-6).unwrap();
    let wh = leaf(&vec![1.0; hid], &[hid], Dtype::BF16, dev);
    let mut out = vec![];
    for i in 0..layers {
        let hn = norm(&x, &wh);
        let y = if attention(i) {
            let qkv = hn.matmul(&wt(&[(h + 2 * kvh) * d, hid]));
            let q = qkv.try_slice(-1, 0, h * d).unwrap().try_reshape(&[1, 1, h, d]).unwrap();
            let k = qkv.try_slice(-1, h * d, (h + kvh) * d).unwrap().try_reshape(&[1, 1, kvh, d]).unwrap();
            let v = qkv.try_slice(-1, (h + kvh) * d, (h + 2 * kvh) * d).unwrap();
            let q = qk_norm_rope(&q, &wn(dev), &c, &s, f32_norm, false);
            let k = qk_norm_rope(&k, &wn(dev), &c, &s, f32_norm, false);
            out.push(k.clone()); // the cache write
            let kq = k.try_reshape(&[1, kvh * d]).unwrap();
            let mix = q.try_reshape(&[1, 1, h * d]).unwrap().try_binary(&Array::try_concatenate(&[&kq, &kq], -1).unwrap().try_reshape(&[1, 1, h * d]).unwrap(), BinaryOp::Mul).unwrap();
            let mix = mix.try_binary(&Array::try_concatenate(&[&v, &v], -1).unwrap(), BinaryOp::Add).unwrap();
            mix.matmul(&wt(&[hid, h * d]))
        } else {
            hn.matmul(&wt(&[hid, hid])).try_exp().unwrap().try_neg().unwrap().matmul(&wt(&[hid, hid]))
        };
        x = x.try_binary(&y, BinaryOp::Add).unwrap();
        let hm = norm(&x, &wh);
        let gu = hm.matmul(&wt(&[2 * inter, hid]));
        let sw = Array::swiglu(&gu.try_slice(-1, 0, inter).unwrap(), &gu.try_slice(-1, inter, 2 * inter).unwrap());
        x = x.try_binary(&sw.matmul(&wt(&[hid, inter])), BinaryOp::Add).unwrap();
    }
    out.push(x);
    out
}

/// The fused kernels are selected exactly where their pattern is present: in a hybrid-style
/// graph (attention every 4th layer) and a dense one, one norm+RoPE region per q and k of
/// each attention layer and no RoPE dispatch anywhere else, a gate-product prologue in each
/// o projection, SwiGLU never in a matvec; and the outputs equal the unfused evaluation and
/// the CPU.
#[test]
fn decoder_graphs_fuse_where_the_pattern_is() {
    let _g = serial();
    let layers = 8;
    for (name, attn, f32_norm) in [("hybrid", &(|i: usize| i % 4 == 3) as &dyn Fn(usize) -> bool, true), ("dense", &|_: usize| true, false)] {
        let build = |dev: Device| decoder(dev, layers, attn, f32_norm);
        same(name, &build);
        let (_, _, tr) = run(&build, Device::Gpu, true, true);
        let n_attn = (0..layers).filter(|&i| attn(i)).count();
        assert_eq!(count(&tr, &["fused+RmsNorm", "Rope"]), 2 * n_attn, "{name}: norm + RoPE regions\n{tr:#?}");
        assert_eq!(count(&tr, &["Rope"]), 2 * n_attn, "{name}: RoPE only in norm regions\n{tr:#?}");
        assert_eq!(count(&tr, &["SwiGlu", "Matmul"]), 0, "{name}: no SwiGLU prologue\n{tr:#?}");
        assert_eq!(count(&tr, &["SwiGlu"]), layers, "{name}: SwiGLU as its own dispatch\n{tr:#?}");
        // the gate product of the attention stand-in is a cheap prologue of the o projection
        assert_eq!(count(&tr, &["fused+Matvec1", "Binary:Mul:", "Matmul"]), n_attn, "{name}: o-projection prologues\n{tr:#?}");
        let (_, _, tr_off) = run(&build, Device::Gpu, false, true);
        assert_eq!(count(&tr_off, &["Rope"]), 2 * n_attn, "{name}: unfused RoPE dispatches");
        // its plan is cacheable (no region fell back transiently): building and evaluating the
        // graph again misses no plan
        let misses = rustmlx::plan_cache_thread_stats().1;
        run(&build, Device::Gpu, true, false);
        assert_eq!(rustmlx::plan_cache_thread_stats().1, misses, "{name}: plan cached");
    }
}
