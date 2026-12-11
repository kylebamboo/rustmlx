#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Row heads with prologues and epilogues, and regions that join one of several candidate
//! regions (docs/FP_CONTRACT.md, "Fusion"): a sum or an RMSNorm whose row input is computed by
//! elementwise members of its region and whose output feeds elementwise members; a residual
//! add between two matmul regions. Fused == unfused == CPU, bit for bit, on adversarial values
//! (NaN, ±inf, subnormals, ±0, huge and tiny) and row lengths around the 256/32 tree
//! boundaries, with the dispatch counts each fusion promises.

use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::{Array, BinaryOp, Device, EvalOptions, eval_with};

/// These tests count process-wide dispatches: run them one at a time.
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

/// Evaluate a freshly built graph's roots on `dev` with fusion on or off: (bits, dispatches).
fn run(build: &dyn Fn(Device) -> Vec<Array>, dev: Device, fuse: bool) -> (Vec<Vec<u32>>, usize) {
    let roots = build(dev);
    let refs: Vec<&Array> = roots.iter().collect();
    let d0 = rustmlx::alloc::dispatches();
    eval_with(&refs, EvalOptions { fuse }).unwrap();
    let d = rustmlx::alloc::dispatches() - d0;
    (roots.iter().map(|a| a.to_bits().unwrap()).collect(), d)
}

/// fused GPU == unfused GPU == CPU, and the fused and unfused dispatch counts.
fn check(what: &str, build: &dyn Fn(Device) -> Vec<Array>, dispatches: (usize, usize)) {
    let (f, df) = run(build, Device::Gpu, true);
    let (u, du) = run(build, Device::Gpu, false);
    let (c, _) = run(build, Device::Cpu, false);
    for k in 0..f.len() {
        assert!(f[k] == u[k], "{what}: root {k} fused != unfused");
        assert!(f[k] == c[k], "{what}: root {k} GPU != CPU");
    }
    assert_eq!((df, du), dispatches, "{what}: (fused, unfused) dispatches");
}

const ROWS: [usize; 10] = [1, 7, 31, 32, 33, 128, 255, 256, 257, 1100];

/// Residual add + RMSNorm in f32 on bf16 activations (Qwen3.5's zero-centred norms):
/// `s = x + y` (bf16, stored), `R_bf16(rms_norm(f32(s), w))`, both outputs used. One dispatch:
/// the add and the cast are the norm's prologue (s written once), the cast back its epilogue.
#[test]
fn residual_add_rms_norm() {
    let _g = serial();
    for &n in &ROWS {
        for specials in [false, true] {
            let mut r = Rng::new(n as u64 * 2 + u64::from(specials));
            let (xs, ys, ws) = (data(&mut r, 3 * n, specials), data(&mut r, 3 * n, specials), data(&mut r, n, false));
            let build = |dev: Device| {
                let (x, y) = (leaf(&xs, &[3, 1, n], Dtype::BF16, dev), leaf(&ys, &[3, 1, n], Dtype::BF16, dev));
                let w = leaf(&ws, &[n], Dtype::F32, dev);
                let s = x.try_binary(&y, BinaryOp::Add).unwrap();
                let h = s.astype(Dtype::F32).try_rms_norm(&w, 1e-6).unwrap().astype(Dtype::BF16);
                vec![s, h]
            };
            check(&format!("n {n} specials {specials}"), &build, (1, 4));
        }
    }
}

/// RMSNorm in each dtype from a strided view through an elementwise prologue, with an
/// epilogue that also reads a prologue member (recomputed per element) and one output kept
/// from the prologue.
#[test]
fn rms_norm_prologue_and_epilogue() {
    let _g = serial();
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        for &n in &ROWS {
            let mut r = Rng::new(1000 + n as u64);
            let (xs, ws) = (data(&mut r, 4 * n, true), data(&mut r, n, true));
            let build = |dev: Device| {
                // [4, n] rows of a transposed [n, 4] array: the prologue reads it strided
                let x = leaf(&xs, &[n, 4], dt, dev).t();
                let w = leaf(&ws, &[n], dt, dev);
                let p = x.try_exp().unwrap().try_neg().unwrap();
                let y = p.try_rms_norm(&w, 1e-5).unwrap();
                vec![y.try_binary(&p, BinaryOp::Sub).unwrap(), p]
            };
            check(&format!("{dt:?} n {n}"), &build, (1, 4));
        }
    }
}

/// The L2 norm of the linear-attention layer, `x * rsqrt(sum(x * x) + eps)` from a bf16 input:
/// the cast and the square are the sum's prologue, eps and rsqrt its epilogue; the broadcast
/// product stays a region of its own (2 dispatches instead of 6).
#[test]
fn l2_norm_sum_prologue() {
    let _g = serial();
    for &n in &ROWS {
        for specials in [false, true] {
            let mut r = Rng::new(7000 + n as u64 + u64::from(specials));
            let xs = data(&mut r, 5 * n, specials);
            let build = |dev: Device| {
                let x = leaf(&xs, &[1, 5, n], Dtype::BF16, dev);
                vec![rustmlx::linear::l2_normalize_f32(&x.astype(Dtype::F32), 1e-6).unwrap()]
            };
            check(&format!("l2 n {n} specials {specials}"), &build, (2, 6));
        }
    }
}

/// A sum whose prologue member is also used outside the region: written in the sum's single
/// pass over the row, while the epilogue (per row) cannot read it.
#[test]
fn sum_prologue_member_written() {
    let _g = serial();
    for &n in &ROWS {
        let mut r = Rng::new(9000 + n as u64);
        let xs = data(&mut r, 3 * n, true);
        let build = |dev: Device| {
            let x = leaf(&xs, &[3, n], Dtype::F16, dev);
            let e = x.try_exp().unwrap();
            let s = e.try_sum(-1).unwrap().try_sqrt().unwrap();
            vec![s, e]
        };
        check(&format!("sum n {n}"), &build, (1, 3));
    }
}

/// A residual block, `a = x @ W1ᵀ + b; z = a + a @ W2ᵀ`: the last add's inputs lie in two matmul
/// regions, which cannot merge (two heads); it joins the later one's epilogue instead of
/// running alone (3 dispatches before).
#[test]
fn add_between_two_matmul_regions_joins_one() {
    let _g = serial();
    for (m, k, n) in [(1, 64, 96), (1, 300, 257), (3, 33, 40), (9, 70, 65)] {
        for dt in [Dtype::F32, Dtype::BF16] {
            let mut r = Rng::new((m * 1000 + k * 10 + n) as u64);
            let (x, w1, w2, b) = (data(&mut r, m * k, true), data(&mut r, n * k, false), data(&mut r, n * n, false), data(&mut r, n, true));
            let build = |dev: Device| {
                let a = leaf(&x, &[m, k], dt, dev).matmul(&leaf(&w1, &[n, k], dt, dev).t());
                let a = a.try_binary(&leaf(&b, &[n], dt, dev), BinaryOp::Add).unwrap();
                let y = a.matmul(&leaf(&w2, &[n, n], dt, dev).t());
                vec![a.try_binary(&y, BinaryOp::Add).unwrap()]
            };
            check(&format!("{dt:?} m {m} k {k} n {n}"), &build, (2, 4));
        }
    }
}

/// Long rows of ordinary values (several elements per thread, so any change to a thread's
/// accumulation order shows): RMSNorm with a prologue and the L2 norm's sum, f32 outputs.
#[test]
fn long_rows_keep_the_tree() {
    let _g = serial();
    for n in [1100, 3000, 4096] {
        let mut r = Rng::new(n as u64);
        let (xs, ys, ws) = (data(&mut r, 16 * n, false), data(&mut r, 16 * n, false), data(&mut r, n, false));
        let norm = |dev: Device| {
            let (x, y) = (leaf(&xs, &[16, n], Dtype::F32, dev), leaf(&ys, &[16, n], Dtype::F32, dev));
            let s = x.try_binary(&y, BinaryOp::Add).unwrap();
            vec![s.try_rms_norm(&leaf(&ws, &[n], Dtype::F32, dev), 1e-6).unwrap()]
        };
        check(&format!("rms n {n}"), &norm, (1, 2));
        let l2 = |dev: Device| {
            let x = leaf(&xs, &[16, n], Dtype::F32, dev);
            vec![x.try_binary(&x, BinaryOp::Mul).unwrap().try_sum(-1).unwrap()]
        };
        check(&format!("sum n {n}"), &l2, (1, 2));
    }
}
