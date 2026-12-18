#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Autodiff. Exact: gradients are identical on both streams and across runs, and equal to
//! hand-built formula graphs bit for bit. T3 (the suite's only tolerance checks): every
//! rule agrees with central finite differences.

use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::grad::{grad, value_and_grad, vjp};
use rustmlx::{Array, AttnMask, Device, Result};

type F = fn(&[Array]) -> Result<Array>;

fn arrays(vals: &[(Vec<f32>, Vec<usize>)], d: Device) -> Vec<Array> {
    vals.iter().map(|(v, s)| Array::from_slice(v, s, d).unwrap()).collect()
}

/// Gradients of scalar `f` at `vals`: identical on GPU and CPU (bits), and within
/// tolerance of central finite differences (f evaluated in f32 at x +- h).
fn check(name: &str, f: F, vals: &[(Vec<f32>, Vec<usize>)], h: f32, tol: f32) {
    let gpu: Vec<Vec<u32>> = grad(f, &arrays(vals, Device::Gpu)).unwrap().iter().map(|g| g.to_bits().unwrap()).collect();
    let cpu: Vec<Vec<u32>> = grad(f, &arrays(vals, Device::Cpu)).unwrap().iter().map(|g| g.to_bits().unwrap()).collect();
    assert_eq!(gpu, cpu, "{name}: GPU and CPU gradients differ");
    let again: Vec<Vec<u32>> = grad(f, &arrays(vals, Device::Gpu)).unwrap().iter().map(|g| g.to_bits().unwrap()).collect();
    assert_eq!(gpu, again, "{name}: gradients differ between runs");
    let eval = |v: &[(Vec<f32>, Vec<usize>)]| f(&arrays(v, Device::Gpu)).unwrap().to_vec().unwrap()[0];
    for (p, (vals_p, _)) in vals.iter().enumerate() {
        for (e, &ad_bits) in gpu[p].iter().enumerate().take(vals_p.len()) {
            let mut up = vals.to_vec();
            let mut dn = vals.to_vec();
            up[p].0[e] += h;
            dn[p].0[e] -= h;
            let fd = (eval(&up) - eval(&dn)) / (2.0 * h);
            let ad = f32::from_bits(ad_bits);
            assert!((ad - fd).abs() <= tol * (1.0 + fd.abs()), "{name}: d/dx[{p}][{e}] autodiff {ad} vs finite difference {fd}");
        }
    }
}

fn rand(r: &mut Rng, shape: &[usize], lo: f32, hi: f32) -> (Vec<f32>, Vec<usize>) {
    ((0..shape.iter().product()).map(|_| r.uniform(lo, hi)).collect(), shape.to_vec())
}

fn sum_all(x: &Array) -> Result<Array> {
    let axes: Vec<isize> = (0..x.ndim() as isize).collect();
    x.try_sum_axes(&axes, false)
}

#[test]
fn elementwise_and_broadcasting_rules() {
    let mut r = Rng::new(71);
    let a = rand(&mut r, &[3, 4], 0.5, 2.0);
    let b = rand(&mut r, &[4], 0.5, 2.0);
    check("add/mul/div/sub broadcast", |p| sum_all(&(&(&(&p[0] * &p[1]) / &p[1].exp()) - &(&p[0] + &p[1]))), &[a.clone(), b.clone()], 1e-2, 2e-2);
    check("exp log sqrt rsqrt", |p| sum_all(&(&(&p[0].try_log()? * &p[0].try_sqrt()?) + &(&p[0].exp() * &p[0].try_rsqrt()?))), std::slice::from_ref(&a), 1e-2, 2e-2);
    let c = rand(&mut r, &[3, 4], -2.0, 2.0);
    check("neg abs relu", |p| sum_all(&(&(&p[0].try_neg()? * &p[0].try_abs()?) + &p[0].try_relu()?)), std::slice::from_ref(&c), 1e-3, 3e-2);
    check("maximum minimum", |p| sum_all(&(&p[0].try_maximum(&p[1])? * &p[1].try_minimum(&p[0])?)), &[c.clone(), rand(&mut r, &[3, 4], -2.0, 2.0)], 1e-3, 3e-2);
}

#[test]
fn view_reduction_and_selection_rules() {
    let mut r = Rng::new(72);
    let x = rand(&mut r, &[2, 3, 4], -1.0, 1.0);
    check("transpose reshape slice", |p| sum_all(&(&p[0].try_transpose(&[2, 0, 1])?.try_reshape(&[4, 6])?.try_slice(1, 1, 5)?.exp() * &p[0].try_slice(2, 0, 1)?.try_reshape(&[6])?.try_slice(0, 1, 5)?.try_broadcast_to(&[4, 4])?)), std::slice::from_ref(&x), 1e-2, 2e-2);
    check("sum mean max over axes", |p| {
        let s = p[0].try_sum_axes(&[0, 2], false)?;
        let m = p[0].try_mean_axes(&[1], true)?;
        sum_all(&(&(&s * &s).try_sum_axes(&[0], false)? + &sum_all(&(&p[0].try_max_axes(&[2], true)? * &m))?))
    }, std::slice::from_ref(&x), 1e-2, 2e-2);
    check("softmax log_softmax logsumexp", |p| sum_all(&(&(&p[0].try_softmax(-1)? * &p[0]) + &(&p[0].try_log_softmax(1)? + &p[0].try_logsumexp(-1)?.try_reshape(&[2, 3, 1])?))), std::slice::from_ref(&x), 1e-2, 2e-2);
    check("where concat write_slice", |p| {
        let m = p[0].try_compare(&p[1], rustmlx::CompareOp::Gt)?;
        let w = Array::try_where(&m, &p[0], &p[1].exp())?;
        let cat = Array::try_concatenate(&[&w, &p[1]], 0)?;
        let ws = Array::try_write_slice(&cat, &p[0].try_slice(0, 0, 1)?, 0, 2)?;
        sum_all(&(&ws * &ws))
    }, &[rand(&mut r, &[3, 4], -1.0, 1.0), rand(&mut r, &[3, 4], -1.0, 1.0)], 1e-3, 3e-2);
}

#[test]
fn matmul_norms_and_losses() {
    let mut r = Rng::new(73);
    check("batched matmul (broadcast batch)", |p| sum_all(&p[0].try_matmul(&p[1])?.exp()), &[rand(&mut r, &[2, 3, 4], -0.5, 0.5), rand(&mut r, &[4, 5], -0.5, 0.5)], 1e-2, 2e-2);
    check("rms_norm", |p| sum_all(&(&p[0].try_rms_norm(&p[1], 1e-5)? * &p[2])), &[rand(&mut r, &[3, 8], -2.0, 2.0), rand(&mut r, &[8], 0.5, 1.5), rand(&mut r, &[3, 8], -1.0, 1.0)], 1e-2, 3e-2);
    check("layer_norm", |p| sum_all(&(&p[0].try_layer_norm(&p[1], &p[2], 1e-5)? * &p[3])), &[rand(&mut r, &[3, 8], -2.0, 2.0), rand(&mut r, &[8], 0.5, 1.5), rand(&mut r, &[8], -0.5, 0.5), rand(&mut r, &[3, 8], -1.0, 1.0)], 1e-2, 3e-2);
    check("cross_entropy (take_along_last)", |p| {
        let t = Array::from_indices(&[2, 0, 4, 1], &[4], p[0].device())?;
        Array::try_cross_entropy(&p[0], &t)
    }, &[rand(&mut r, &[4, 6], -2.0, 2.0)], 1e-2, 2e-2);
    check("take_rows (scatter_add_rows) with repeats", |p| {
        let i = Array::from_indices(&[1, 3, 1, 0, 1], &[5], p[0].device())?;
        sum_all(&p[0].try_take_rows(&i)?.exp())
    }, &[rand(&mut r, &[4, 3], -1.0, 1.0)], 1e-2, 2e-2);
}

#[test]
fn fused_ops_differentiate_through_their_definitions() {
    let mut r = Rng::new(74);
    let (tq, tk, d) = (3, 5, 8);
    check("attention (GQA, causal + offset)", |p| {
        let o = Array::try_attention(&p[0], &p[1], &p[2], 0.35, AttnMask::Causal { offset: 2, window: 0 })?;
        sum_all(&(&o * &o))
    }, &[rand(&mut r, &[1, 4, tq, d], -1.0, 1.0), rand(&mut r, &[1, 2, tk, d], -1.0, 1.0), rand(&mut r, &[1, 2, tk, d], -1.0, 1.0)], 1e-2, 3e-2);
    check("swiglu", |p| sum_all(&Array::try_swiglu(&p[0], &p[1])?), &[rand(&mut r, &[2, 6], -3.0, 3.0), rand(&mut r, &[2, 6], -2.0, 2.0)], 1e-2, 2e-2);
    // gates where exp(-x) overflows (x < about -88) or flushes: the gradient stays finite
    // (differentiating the defining graph gave 0 * inf = NaN here)
    for dev in [Device::Gpu, Device::Cpu] {
        let x = Array::from_slice(&[-1000.0, -100.0, -88.0, -87.0, 0.0, 87.0, 100.0, 1000.0], &[8], dev).unwrap();
        let u = Array::from_slice(&[1.5; 8], &[8], dev).unwrap();
        let g = grad(|p| sum_all(&Array::try_swiglu(&p[0], &p[1])?), &[x, u]).unwrap();
        let (gx, gu) = (g[0].to_vec().unwrap(), g[1].to_vec().unwrap());
        assert!(gx.iter().chain(&gu).all(|v| v.is_finite()), "{dev:?}: {gx:?} {gu:?}");
        assert_eq!((gx[0], gx[7], gu[0], gu[7]), (0.0, 1.5, 0.0, 1000.0), "{dev:?}: saturated limits");
    }
    check("rope", |p| {
        let (cos, sin) = rustmlx::rope_tables(0, 3, 4, 10_000.0, 1.0, p[0].device())?;
        sum_all(&(&p[0].try_rope(&cos, &sin, false)? * &p[1]))
    }, &[rand(&mut r, &[2, 3, 6], -1.0, 1.0), rand(&mut r, &[2, 3, 6], -1.0, 1.0)], 1e-2, 2e-2);
    // quantised matmul: gradient w.r.t. x only (weights frozen); equals that of the dense twin
    let w = Array::from_slice(&rand(&mut r, &[6, 64], -0.5, 0.5).0, &[6, 64], Device::Gpu).unwrap();
    let (wq, sc, bi) = rustmlx::quantize(&w, 32, 4).unwrap();
    let x = rand(&mut r, &[2, 64], -1.0, 1.0);
    let xq = Array::from_slice(&x.0, &x.1, Device::Gpu).unwrap();
    let gq = grad(|p| sum_all(&p[0].try_quantized_matmul(&wq, &sc, &bi, 32, 4)?.exp()), std::slice::from_ref(&xq)).unwrap();
    let wd = Array::dequantize(&wq, &sc, &bi, 32, 4);
    let gd = grad(|p| sum_all(&p[0].try_matmul(&wd.t())?.exp()), &[xq]).unwrap();
    assert_eq!(gq[0].to_bits().unwrap(), gd[0].to_bits().unwrap(), "qmatmul gradient == dense-twin gradient");
}

#[test]
fn exact_against_hand_built_formulas() {
    // d/dx sum(exp(x) * w) = w * exp(x): the same ops, bit for bit
    let mut r = Rng::new(75);
    let (x, w) = (rand(&mut r, &[5, 7], -2.0, 2.0), rand(&mut r, &[7], -2.0, 2.0));
    for d in [Device::Gpu, Device::Cpu] {
        let p = arrays(&[x.clone(), w.clone()], d);
        let (val, g) = value_and_grad(|p| sum_all(&(&p[0].exp() * &p[1])), &p).unwrap();
        assert_eq!(val.shape(), &[] as &[usize]);
        let want = (&p[1].broadcast_to(&[5, 7]) * &p[0].exp()).to_bits().unwrap();
        assert_eq!(g[0].to_bits().unwrap(), want, "{d:?}");
    }
    // vjp with a non-scalar cotangent; an unused primal gets zeros
    let p = arrays(&[x, w], Device::Gpu);
    let ct = Array::from_slice(&[2.0; 35], &[5, 7], Device::Gpu).unwrap();
    let (outs, g) = vjp(|p| Ok(vec![&p[0] * &p[0]]), &p, &[ct]).unwrap();
    assert_eq!(outs[0].shape(), [5, 7]);
    let xx = p[0].to_vec().unwrap();
    assert!(g[0].to_vec().unwrap().iter().zip(&xx).all(|(g, x)| *g == 4.0 * x), "2 * (x + x) == 4x exactly");
    assert!(g[1].to_vec().unwrap().iter().all(|&v| v == 0.0));
    assert!(vjp(|p| Ok(vec![p[0].clone()]), &p, &[]).is_err(), "cotangent count");
}

#[test]
fn bf16_gradients_match_across_streams() {
    let mut r = Rng::new(76);
    let x = rand(&mut r, &[4, 16], -1.0, 1.0);
    let w = rand(&mut r, &[16], 0.5, 1.5);
    let f = |d: Device| {
        let p: Vec<Array> = arrays(&[x.clone(), w.clone()], d).iter().map(|a| a.astype(Dtype::BF16)).collect();
        grad(|p| Ok(sum_all(&p[0].try_rms_norm(&p[1], 1e-5)?.try_softmax(-1)?.try_log()?)?.astype(Dtype::F32)), &p).unwrap().iter().map(|g| g.to_bits().unwrap()).collect::<Vec<_>>()
    };
    assert_eq!(f(Device::Gpu), f(Device::Cpu));
}

/// Review fixes: u32 primals get u32 zeros; mean gradients in 16-bit dtypes divide in f32;
/// scatter gradients are 0 (not NaN) for out-of-range indices.
#[test]
fn integer_primals_mean_in_16_bit_and_out_of_range_indices() {
    let g = Device::Gpu;
    let logits = Array::from_slice(&[0.1, 0.2, 0.3, 0.4, 0.5, 0.6], &[2, 3], g).unwrap();
    let t = Array::from_indices(&[2, 0], &[2], g).unwrap();
    let gs = grad(|p| Array::try_cross_entropy(&p[0], &p[1]), &[logits, t]).unwrap();
    assert_eq!(gs[1].dtype(), Dtype::U32);
    assert_eq!(gs[1].to_bits().unwrap(), [0, 0]);
    // f16 mean over n = 70000 > f16 max: gradient 1/n, not 0
    let n = 70_000;
    let x = Array::from_slice(&vec![0.5; n], &[n], g).unwrap().astype(Dtype::F16);
    let gx = grad(|p| Ok(p[0].try_mean_axes(&[0], false)?.astype(Dtype::F32)), &[x]).unwrap();
    let want = Dtype::F16.load(Dtype::F16.store(1.0 / n as f32));
    assert!(gx[0].to_vec().unwrap().iter().all(|&v| v == want && v > 0.0), "mean gradient in f16");
    // scatter_add_rows: src rows with out-of-range indices get 0
    let base = Array::from_slice(&[0.0; 12], &[4, 3], g).unwrap();
    let src = Array::from_slice(&[1.0; 6], &[2, 3], g).unwrap();
    let idx = Array::from_indices(&[1, 7], &[2], g).unwrap();
    let gs = grad(|p| sum_all(&Array::try_scatter_add_rows(&p[0], &idx, &p[1])?.exp()), &[base, src]).unwrap();
    let gsrc = gs[1].to_vec().unwrap();
    assert!(gsrc[3..].iter().all(|&v| v == 0.0) && gsrc[..3].iter().all(|v| v.is_finite() && *v > 0.0), "{gsrc:?}");
    // scatter_along_last: out-of-range positions get 0
    let gg = Array::from_slice(&[1.0, 2.0], &[2], g).unwrap();
    let idx = Array::from_indices(&[1, 9], &[2], g).unwrap();
    let gs = grad(|p| sum_all(&Array::try_scatter_along_last(&p[0], &idx, 3)?.exp()), &[gg]).unwrap();
    let v = gs[0].to_vec().unwrap();
    assert!(v[0] > 0.0 && v[1] == 0.0, "{v:?}");
}

/// Batch-shared 2-D weights (docs/FP_CONTRACT.md, autodiff): `x [B, M, K] @ w [K, N]` runs as
/// one `[B*M, K] @ [K, N]` matmul. Forward bits equal the batched (broadcast) evaluation; the
/// weight gradient is exactly one FMA chain over all B*M rows (`x_flat^T @ g_flat`), on both
/// streams.
#[test]
fn batch_shared_weight_gradient_is_one_chain() {
    let mut r = Rng::new(77);
    let (xv, wv, gv) = (rand(&mut r, &[3, 5, 4], -2.0, 2.0), rand(&mut r, &[4, 6], -2.0, 2.0), rand(&mut r, &[3, 5, 6], -2.0, 2.0));
    let mut per_device = vec![];
    for d in [Device::Gpu, Device::Cpu] {
        let [x, w, g] = [&xv, &wv, &gv].map(|(v, s)| Array::from_slice(v, s, d).unwrap());
        // forward: flattened == batched broadcast path, bit for bit
        let flat = x.try_matmul(&w).unwrap();
        let batched = x.try_matmul(&w.try_broadcast_to(&[3, 4, 6]).unwrap()).unwrap();
        assert_eq!(flat.to_bits().unwrap(), batched.to_bits().unwrap(), "{d:?} forward");
        // backward: dW == x_flat^T @ g_flat exactly
        let (_, grads) = vjp(|p| Ok(vec![p[0].try_matmul(&p[1])?]), &[x.clone(), w.clone()], std::slice::from_ref(&g)).unwrap();
        let x_flat = x.try_reshape(&[15, 4]).unwrap();
        let want = x_flat.try_transpose(&[1, 0]).unwrap().try_matmul(&g.try_reshape(&[15, 6]).unwrap()).unwrap();
        assert_eq!(grads[1].to_bits().unwrap(), want.to_bits().unwrap(), "{d:?} dW");
        // dx = g @ w^T per row, unchanged
        let dx = g.try_matmul(&w.try_transpose(&[1, 0]).unwrap()).unwrap();
        assert_eq!(grads[0].to_bits().unwrap(), dx.to_bits().unwrap(), "{d:?} dx");
        per_device.push((grads[0].to_bits().unwrap(), grads[1].to_bits().unwrap()));
    }
    assert_eq!(per_device[0], per_device[1], "GPU == CPU");
}

/// The exp VJP guard (docs/FP_CONTRACT.md, autodiff): the SiLU, sigmoid and softplus graphs of
/// linear attention and gated attention have finite gradients where exp overflows, equal to the
/// analytic derivative's f32 value there (0 for SiLU and sigmoid far left, 1 for softplus far
/// right), identical on both streams; elsewhere they match finite differences. The mutant (the
/// plain `g · y`, written out here as the chain rule through the defining graph) is NaN there.
#[test]
fn exp_guard_keeps_silu_sigmoid_softplus_gradients_finite() {
    use rustmlx::linear::{sigmoid_f32, silu_f32, softplus_f32};
    let far = [-1e4f32, -1e3, -100.0, -95.0, -89.0, -88.8];
    let fs: [(&str, F, f32); 3] = [("silu", |p| sum_all(&silu_f32(&p[0])?), 0.0), ("sigmoid", |p| sum_all(&sigmoid_f32(&p[0])?), 0.0), ("softplus(-x)", |p| sum_all(&softplus_f32(&p[0].try_neg()?)?), 1.0)];
    let mut bad = vec![];
    for (name, f, want) in fs {
        let mut per = vec![];
        for dev in [Device::Gpu, Device::Cpu] {
            let g = grad(f, &[Array::from_slice(&far, &[far.len()], dev).unwrap()]).unwrap()[0].to_vec().unwrap();
            // softplus is evaluated at -x: d/dx softplus(-x) = -1 at x -> -inf
            let want = if name.starts_with("softplus") { -want } else { want };
            if !g.iter().all(|&v| v == want) {
                bad.push(format!("{name} {dev:?}: gradient {g:?} at {far:?}, want {want}"));
            }
            per.push(g.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        }
        assert_eq!(per[0], per[1], "{name}: GPU != CPU");
        // moderate inputs: finite differences (T3)
        check(name, f, &[(vec![-30.0, -3.0, -0.5, 0.0, 0.7, 4.0, 25.0], vec![7])], 1e-2, 2e-2);
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    // the mutant: d silu = g/d + (-(g·y)/d)·exp(-x)·(-1) through the graph, without the guard
    let x = Array::from_slice(&far, &[far.len()], Device::Gpu).unwrap();
    let e = x.try_neg().unwrap().try_exp().unwrap();
    let d = &Array::scalar(1.0, Device::Gpu).unwrap() + &e;
    let y = &x / &d;
    let one = Array::scalar(1.0, Device::Gpu).unwrap();
    let gb = (&(&one * &y) / &d).try_neg().unwrap();
    let mutant = &(&one / &d) + &(&gb * &e).try_neg().unwrap();
    assert!(mutant.to_vec().unwrap().iter().any(|v| v.is_nan()), "the unguarded rule is not NaN here: the test would not catch it");
}

/// The guard leaves the gradient bits of exp itself unchanged wherever exp is finite, for zero
/// cotangents of both signs, and NaN cotangents stay NaN (vjp with explicit cotangents).
#[test]
fn exp_guard_is_identity_where_exp_is_finite() {
    let xs = [-200.0f32, -87.0, -1.0, 0.0, 1.0, 80.0, 88.7, 89.0, 200.0, f32::NAN];
    let gs = [0.0f32, -0.0, 1.0, -2.5, 1e-40, f32::NAN, 0.0, -0.0, 3.0, 0.0];
    for dev in [Device::Gpu, Device::Cpu] {
        let x = Array::from_slice(&xs, &[xs.len()], dev).unwrap();
        let g = Array::from_slice(&gs, &[gs.len()], dev).unwrap();
        let (_, c) = vjp(|p| Ok(vec![p[0].try_exp()?]), &[x], &[g]).unwrap();
        let got = c[0].to_vec().unwrap();
        for i in 0..xs.len() {
            let y = reference::math::exp_f32(xs[i]);
            let plain = reference::ops::mul(gs[i], y);
            if y.is_infinite() && reference::ops::mul(gs[i], 1.0) == 0.0 {
                assert_eq!(got[i].to_bits(), reference::ops::mul(gs[i], 0.0).to_bits(), "{dev:?} x {} g {}: zero cotangent at exp = inf", xs[i], gs[i]);
                assert!(plain.is_nan());
            } else if plain.is_nan() {
                assert!(got[i].is_nan(), "{dev:?} x {} g {}", xs[i], gs[i]);
            } else {
                assert_eq!(got[i].to_bits(), plain.to_bits(), "{dev:?} x {} g {}: guard changed a finite product", xs[i], gs[i]);
            }
        }
    }
}

/// Regression: plain `sum(take_rows(w, idx))` passes a broadcast (non-contiguous) cotangent into
/// `try_scatter_add_rows`; zero-copy `reshape` must materialize contiguous `idx`/`src` before
/// scattering so CPU doesn't panic and GPU accumulates every row accurately.
#[test]
fn take_rows_plain_sum_grad_handles_broadcast_src() {
    let want = vec![1.0, 1.0, 1.0, 3.0, 3.0, 3.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    for dev in [Device::Cpu, Device::Gpu] {
        let w = Array::from_slice(&[0.5; 12], &[4, 3], dev).unwrap();
        let idx = Array::from_indices(&[0, 1, 1, 3, 1], &[5], dev).unwrap();
        let gs = grad(|p| sum_all(&p[0].try_take_rows(&idx)?), &[w]).unwrap();
        assert_eq!(gs[0].to_vec().unwrap(), want, "{dev:?} plain sum(take_rows) grad");
    }
}
