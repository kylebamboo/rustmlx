#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Mixture-of-experts models (docs/FP_CONTRACT.md "Mixture of experts"). Synthetic
//! Qwen3-MoE-style (renormalised top-k, no shared expert) and Qwen2-MoE-style (shared expert,
//! no renormalisation) checkpoints, dense and MLX-quantised experts:
//! - GPU == CPU logits bit for bit, == an independent per-token forward (each selected expert
//!   as its own matmuls, in ascending id), and cached decode (matrix-vector schedule) ==
//!   prefill (bucketed tiles);
//! - E = 1, k = 1 equals the dense MLP; the shared expert is added once;
//! - routing is data: different routings of one shape reuse the evaluation plan;
//! - gradients: through the selected experts and the combine weights, experts frozen; equal
//!   to a hand-built graph bit for bit and to finite differences (T3).
//!
//! Tests here touch process-wide counters (plan cache), so they run one at a time.

#[path = "support/moe_synth.rs"]
mod moe_synth;
#[path = "support/decode_plan.rs"]
mod decode_plan;

use moe_synth::*;
use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::grad::vjp;
use rustmlx::moe::{Experts, SparseMoe};
use rustmlx::nn::{FeedForward, LlamaModel, Linear, Mlp, Projections};
use rustmlx::{Array, Device};
use std::sync::Mutex;

static SERIAL: Mutex<()> = Mutex::new(());
fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

const TOKENS: [u32; 20] = [3, 17, 95, 0, 42, 42, 7, 60, 1, 88, 12, 5, 77, 31, 64, 2, 19, 50, 9, 71];

/// Logits through a cache that stores the activation dtype (an f32 model's default cache stores
/// bf16, docs/FP_CONTRACT_KV_DTYPE.md; the hand-written forward attends over unrounded K/V).
fn logits(m: &LlamaModel, tokens: &[u32]) -> Vec<u32> {
    m.forward(tokens, &mut act_cache(m), false).unwrap().to_bits().unwrap()
}

fn act_cache(m: &LlamaModel) -> rustmlx::nn::KvCache {
    m.new_cache_with(rustmlx::kvcache::KvCacheConfig { store_dtype: Some(m.activation_dtype()), ..Default::default() }).unwrap()
}

#[test]
fn synthetic_moe_models_agree_with_hand_forward_on_both_streams() {
    let _g = serial();
    let specs = [Spec::qwen3(false), Spec::qwen3(true), Spec::qwen2(false), Spec::qwen2(true), Spec { quant_experts: true, quant_attn: false, ..Spec::qwen2(true) }, Spec { dtype: Dtype::F32, ..Spec::qwen2(true) }, Spec { dtype: Dtype::F32, ..Spec::qwen3(false) }];
    for (n, spec) in specs.iter().enumerate() {
        let s = synth(*spec, 700 + n as u64);
        let dir = write(&s, &format!("hand{n}"));
        let g = LlamaModel::load(&dir, Device::Gpu).unwrap();
        assert!(g.layers.iter().all(|l| matches!(l.mlp, FeedForward::Moe(_))));
        let lg = logits(&g, &TOKENS);
        assert_eq!(lg.len(), TOKENS.len() * V);
        assert!(lg.iter().all(|&b| spec.dtype.load(b).is_finite()));
        let c = LlamaModel::load(&dir, Device::Cpu).unwrap();
        assert_eq!(lg, logits(&c, &TOKENS), "GPU != CPU for {spec:?}");
        let mut used = [false; E];
        let mut boundary_tie = false;
        for dev in [Device::Gpu, Device::Cpu] {
            let (hand, sels) = hand_forward(&dir, spec, &TOKENS, dev);
            assert_eq!(hand.to_bits().unwrap(), lg, "hand-written forward != model for {spec:?} on {dev:?}");
            for s in sels.iter().flatten() {
                for &e in s {
                    used[e as usize] = true;
                }
                // experts E-2 and E-1 have identical router rows: E-1 never wins alone
                assert!(!(s.contains(&(E as u32 - 1)) && !s.contains(&(E as u32 - 2))), "tie went to the higher index: {s:?}");
                boundary_tie |= s.contains(&(E as u32 - 2)) && !s.contains(&(E as u32 - 1));
            }
        }
        assert!(used.iter().all(|&u| u), "every expert is exercised: {used:?}");
        assert!(boundary_tie, "a tie at the top-k boundary occurred");
        // cached decode (2 rows per step: the matrix-vector schedule) == prefill (40 rows: tiles)
        for m in [&g, &c] {
            let mut cache = act_cache(m);
            let mut rows = m.forward(&TOKENS[..12], &mut cache, false).unwrap().to_bits().unwrap();
            for &t in &TOKENS[12..] {
                rows.extend(m.forward(&[t], &mut cache, false).unwrap().to_bits().unwrap());
            }
            assert_eq!(rows, lg, "cached decode != prefill for {spec:?}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}

fn rand(r: &mut Rng, shape: &[usize], scale: f32, d: Device, dt: Dtype) -> Array {
    let n = shape.iter().product();
    Array::from_slice(&(0..n).map(|_| r.uniform(-scale, scale)).collect::<Vec<_>>(), shape, d).unwrap().astype(dt)
}

/// A dense MoE layer built in code (F32 or BF16 weights).
#[allow(clippy::too_many_arguments)]
fn dense_layer(r: &mut Rng, e: usize, k: usize, i: usize, shared: bool, norm: bool, d: Device, dt: Dtype) -> SparseMoe {
    let s = 1.0 / (D as f32).sqrt();
    let lin = |r: &mut Rng, o: usize, n: usize| Linear::Dense { w: rand(r, &[o, n], 1.0 / (n as f32).sqrt(), d, dt), bias: None };
    SparseMoe {
        router: Linear::Dense { w: rand(r, &[e, D], 2.0 * s, d, dt), bias: None },
        gate: Experts::Dense { w: rand(r, &[e, i, D], s, d, dt) },
        up: Experts::Dense { w: rand(r, &[e, i, D], s, d, dt) },
        down: Experts::Dense { w: rand(r, &[e, D, i], 1.0 / (i as f32).sqrt(), d, dt) },
        top_k: k,
        norm_topk_prob: norm,
        sigmoid_pre_input: false,
        v3_routing: Default::default(),
        exp_probs_b: None,
        shared: shared.then(|| rustmlx::moe::SharedExpert {
            mlp: Mlp { gate_up: Projections::Separate(vec![lin(r, SI, D), lin(r, SI, D)]), down: lin(r, D, SI) },
            gate: Some(lin(r, 1, D)),
        }),
    }
}

/// E = 1, k = 1, no shared expert: bit-identical to the dense MLP of the same weights
/// (renormalised or not; the weight is exactly 1).
#[test]
fn single_expert_equals_dense_mlp() {
    let _g = serial();
    for norm in [false, true] {
        for d in [Device::Gpu, Device::Cpu] {
            let mut r = Rng::new(710);
            let m = dense_layer(&mut r, 1, 1, I, false, norm, d, Dtype::BF16);
            let h = rand(&mut r, &[1, 9, D], 1.0, d, Dtype::BF16);
            let (Experts::Dense { w: g }, Experts::Dense { w: u }, Experts::Dense { w: dn }) = (&m.gate, &m.up, &m.down) else { unreachable!() };
            let sq = |a: &Array| a.reshape(&a.shape()[1..]);
            let mlp = Mlp { gate_up: Projections::new(vec![Linear::Dense { w: sq(g), bias: None }, Linear::Dense { w: sq(u), bias: None }]).unwrap(), down: Linear::Dense { w: sq(dn), bias: None } };
            assert_eq!(m.forward(&h).unwrap().to_bits().unwrap(), mlp.forward(&h).unwrap().to_bits().unwrap(), "norm {norm} {d:?}");
        }
    }
}

/// The shared expert is added exactly once: layer(with shared) == layer(without) +
/// sigmoid(gate(h)) * mlp(h), as separately computed graphs.
#[test]
fn shared_expert_is_added_once() {
    let _g = serial();
    for d in [Device::Gpu, Device::Cpu] {
        let mut r = Rng::new(711);
        let mut m = dense_layer(&mut r, 6, 2, I, true, false, d, Dtype::BF16);
        let h = rand(&mut r, &[13, D], 1.0, d, Dtype::BF16);
        let with = m.forward(&h).unwrap();
        let sh = m.shared.take().unwrap();
        let routed = m.forward(&h).unwrap();
        let expect = &routed + &(&rustmlx::moe::sigmoid(&sh.gate.as_ref().unwrap().forward(&h).unwrap(), Dtype::BF16).unwrap() * &sh.mlp.forward(&h).unwrap());
        assert_eq!(with.to_bits().unwrap(), expect.to_bits().unwrap(), "{d:?}");
        assert_ne!(with.to_bits().unwrap(), routed.to_bits().unwrap());
    }
}

/// Routing is data: the same routing twice, and a different routing of the same shapes,
/// both reuse the evaluation plan (and give the reference results); only a structural change
/// (tokens, k) plans anew.
#[test]
fn plan_cache_hits_across_routings() {
    let _g = serial();
    let mut r = Rng::new(712);
    let m = dense_layer(&mut r, 8, 2, I, true, true, Device::Gpu, Dtype::BF16);
    let h1 = rand(&mut r, &[16, D], 1.0, Device::Gpu, Dtype::BF16);
    let h2 = rand(&mut r, &[16, D], 1.0, Device::Gpu, Dtype::BF16);
    let h3 = rand(&mut r, &[17, D], 1.0, Device::Gpu, Dtype::BF16);
    let run = |m: &SparseMoe, h: &Array| -> (Vec<u32>, Vec<u32>, (usize, usize)) {
        let tr = m.forward_traced(h).unwrap();
        let (h0, m0, _) = rustmlx::plan_cache_stats();
        rustmlx::eval(&[&tr.out, &tr.idx]).unwrap();
        let (h1, m1, _) = rustmlx::plan_cache_stats();
        (tr.out.to_bits().unwrap(), tr.idx.to_bits().unwrap(), (h1 - h0, m1 - m0))
    };
    // the CPU twin as the reference for each routing
    let cpu = |h: &Array| {
        let mut r = Rng::new(712);
        let mc = dense_layer(&mut r, 8, 2, I, true, true, Device::Cpu, Dtype::BF16);
        mc.forward(&h.on(Device::Cpu)).unwrap().to_bits().unwrap()
    };
    rustmlx::eval(&[&h1, &h2, &h3]).unwrap();
    let (_, _, s1) = run(&m, &h1); // also materialises the layer's weights
    assert_eq!(s1.0, 0, "a new structure cannot hit");
    let (o1, i1, _) = run(&m, &h1); // now with evaluated weights: the structure of every later run
    let (o1b, i1b, s1b) = run(&m, &h1);
    assert_eq!((o1b, i1b, s1b), (o1.clone(), i1.clone(), (1, 0)), "same routing: plan reused");
    let (o2, i2, s2) = run(&m, &h2);
    assert_ne!(i2, i1, "the second input routes differently");
    assert_eq!(s2, (1, 0), "different routing, same shapes: plan reused");
    assert_eq!(o1, cpu(&h1));
    assert_eq!(o2, cpu(&h2), "results after a plan hit equal the reference");
    let (_, _, s3) = run(&m, &h3);
    assert_eq!(s3, (0, 1), "another token count plans anew");
    let (_, _, s3b) = run(&m, &h3);
    assert_eq!(s3b, (1, 0));
    let mut r = Rng::new(712);
    let mut m3 = dense_layer(&mut r, 8, 2, I, true, true, Device::Gpu, Dtype::BF16);
    m3.top_k = 3;
    let _ = run(&m3, &h1); // materialises m3's weights
    let mut m3 = take_q(&m3);
    m3.top_k = 4;
    let (_, _, s4) = run(&m3, &h1);
    assert_eq!(s4, (0, 1), "another k plans anew");
    // a whole MoE model: two prompts of one length route differently and share one plan
    let s = synth(Spec::qwen3(true), 713);
    let dir = write(&s, "plan");
    let g = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let step = |toks: &[u32]| {
        let l = g.forward(toks, &mut g.new_cache(), false).unwrap();
        let (h0, m0, _) = rustmlx::plan_cache_stats();
        l.eval().unwrap();
        let (h1, m1, _) = rustmlx::plan_cache_stats();
        (l.to_bits().unwrap(), (h1 - h0, m1 - m0))
    };
    let _ = step(&TOKENS);
    let (a, sa) = step(&TOKENS);
    let rev: Vec<u32> = TOKENS.iter().rev().copied().collect();
    let (b, sb) = step(&rev);
    assert_eq!((sa, sb), ((1, 0), (1, 0)), "model forwards of one shape reuse the plan");
    let c = LlamaModel::load(&dir, Device::Cpu).unwrap();
    assert_eq!(a, logits(&c, &TOKENS));
    assert_eq!(b, logits(&c, &rev));
    std::fs::remove_dir_all(&dir).ok();
}

/// MoE decode steps reuse the fusion plan of the step before (routing is data; the KV
/// position, view length and mask offset are not planning inputs), with the logits of a
/// decode planned afresh every step; dense and quantised experts, with and without a
/// shared expert.
#[test]
fn moe_decode_steps_reuse_the_fusion_plan() {
    let _g = serial();
    for (k, spec) in [Spec::qwen3(false), Spec::qwen3(true), Spec::qwen2(true)].into_iter().enumerate() {
        let dir = write(&synth(spec, 720 + k as u64), &format!("plandec{k}"));
        decode_plan::check(&dir, &TOKENS[..5], &TOKENS[5..14], |_| false);
        std::fs::remove_dir_all(&dir).ok();
    }
}

fn sum_all(x: &Array) -> Array {
    let axes: Vec<isize> = (0..x.ndim() as isize).collect();
    x.try_sum_axes(&axes, false).unwrap()
}

/// Gradient of `sum(layer(h) * c)` w.r.t. h and the (dense) router weight: GPU == CPU ==
/// rerun, bit for bit, and within T3 tolerance of central finite differences (coordinates
/// whose perturbation changes the routing are skipped: top-k is piecewise constant).
#[test]
fn moe_gradients_match_finite_differences() {
    let _g = serial();
    for (shared, norm) in [(false, true), (true, false)] {
        let mut r = Rng::new(720);
        let (t, e, k, i) = (5, 6, 2, 16);
        let hv: Vec<f32> = (0..t * D).map(|_| r.uniform(-1.0, 1.0)).collect();
        let cv: Vec<f32> = (0..t * D).map(|_| r.uniform(-1.0, 1.0)).collect();
        let layer = |d: Device| {
            let mut r = Rng::new(721);
            dense_layer(&mut r, e, k, i, shared, norm, d, Dtype::F32)
        };
        let f = |m: &SparseMoe, p: &[Array], c: &Array| -> rustmlx::Result<Array> {
            // the layer itself (shared expert included), with the router weight as a primal
            let m2 = SparseMoe { router: Linear::Dense { w: p[1].clone(), bias: None }, ..take_q(m) };
            Ok(sum_all(&(&m2.forward(&p[0])? * c)))
        };
        let grads = |d: Device| -> (Vec<Vec<u32>>, Vec<u32>) {
            let m = layer(d);
            let Linear::Dense { w: rw, .. } = &m.router else { unreachable!() };
            let h = Array::from_slice(&hv, &[t, D], d).unwrap();
            let c = Array::from_slice(&cv, &[t, D], d).unwrap();
            let idx = m.forward_traced(&h).unwrap().idx.to_bits().unwrap();
            let g = rustmlx::grad::grad(|p| f(&m, p, &c), &[h, rw.clone()]).unwrap();
            (g.iter().map(|x| x.to_bits().unwrap()).collect(), idx)
        };
        let (gg, idx) = grads(Device::Gpu);
        assert_eq!(gg, grads(Device::Cpu).0, "GPU != CPU gradients");
        assert_eq!(gg, grads(Device::Gpu).0, "rerun differs");
        assert!(gg.iter().all(|g| g.iter().any(|&b| f32::from_bits(b) != 0.0)), "nonzero gradients to h and the router");
        // finite differences
        let m = layer(Device::Gpu);
        let Linear::Dense { w: rw, .. } = &m.router else { unreachable!() };
        let rwv = rw.to_vec().unwrap();
        let c = Array::from_slice(&cv, &[t, D], Device::Gpu).unwrap();
        let eval = |hv: &[f32], rwv: &[f32]| -> (f32, Vec<u32>) {
            let h = Array::from_slice(hv, &[t, D], Device::Gpu).unwrap();
            let rw = Array::from_slice(rwv, &[e, D], Device::Gpu).unwrap();
            let mut m2 = take(&m);
            m2.router = Linear::Dense { w: rw.clone(), bias: None };
            let idx = m2.forward_traced(&h).unwrap().idx.to_bits().unwrap();
            (f(&m, &[h, rw], &c).unwrap().to_vec().unwrap()[0], idx)
        };
        let hstep = 1e-2f32;
        let (mut checked, mut skipped) = (0, 0);
        for (p, base) in [(0usize, hv.clone()), (1, rwv.clone())] {
            for el in (0..base.len()).step_by(7) {
                let mut up = base.clone();
                let mut dn = base.clone();
                up[el] += hstep;
                dn[el] -= hstep;
                let ((fu, iu), (fd, id)) = if p == 0 { (eval(&up, &rwv), eval(&dn, &rwv)) } else { (eval(&hv, &up), eval(&hv, &dn)) };
                if iu != idx || id != idx {
                    skipped += 1;
                    continue;
                }
                let fdv = (fu - fd) / (2.0 * hstep);
                let ad = f32::from_bits(gg[p][el]);
                assert!((ad - fdv).abs() <= 2e-2 * (1.0 + fdv.abs()), "param {p}[{el}]: autodiff {ad} vs finite difference {fdv}");
                checked += 1;
            }
        }
        assert!(checked > 40 && skipped < checked / 4, "checked {checked}, skipped {skipped}");
    }
}

/// A shallow copy of a layer with its shared expert (dense layers only).
fn take_q(m: &SparseMoe) -> SparseMoe {
    let mut c = take(m);
    c.shared = m.shared.as_ref().map(|s| {
        let lin = |l: &Linear| match l {
            Linear::Dense { w, bias } => Linear::Dense { w: w.clone(), bias: bias.clone() },
            _ => unreachable!(),
        };
        let Projections::Separate(v) = &s.mlp.gate_up else { unreachable!() };
        rustmlx::moe::SharedExpert { mlp: Mlp { gate_up: Projections::Separate(v.iter().map(lin).collect()), down: lin(&s.mlp.down) }, gate: s.gate.as_ref().map(lin) }
    });
    c
}

/// A shallow copy of a layer (arrays are shared handles).
fn take(m: &SparseMoe) -> SparseMoe {
    let lin = |l: &Linear| match l {
        Linear::Dense { w, bias } => Linear::Dense { w: w.clone(), bias: bias.clone() },
        _ => unreachable!(),
    };
    let ex = |x: &Experts| match x {
        Experts::Dense { w } => Experts::Dense { w: w.clone() },
        Experts::Quantized { wq, scales, biases, group, bits } => Experts::Quantized { wq: wq.clone(), scales: scales.clone(), biases: biases.clone(), group: *group, bits: *bits },
        Experts::Gguf { w } => Experts::Gguf { w: w.clone() },
    };
    SparseMoe { router: lin(&m.router), gate: ex(&m.gate), up: ex(&m.up), down: ex(&m.down), top_k: m.top_k, norm_topk_prob: m.norm_topk_prob, sigmoid_pre_input: m.sigmoid_pre_input, v3_routing: m.v3_routing.clone(), exp_probs_b: m.exp_probs_b.clone(), shared: None }
}

/// Expert weights are frozen (no gradient is produced for them, as for quantised weights),
/// while the gradient to the layer input through the selected experts is nonzero and equals
/// the hand-built graph of the rules bit for bit (routing weights held constant).
#[test]
fn expert_path_gradient_equals_hand_built_graph() {
    let _g = serial();
    for (quant, d) in [(false, Device::Gpu), (false, Device::Cpu), (true, Device::Gpu), (true, Device::Cpu)] {
        let mut r = Rng::new(730);
        let (t, e, k, i) = (40, 6, 2, 64);
        let mut m = dense_layer(&mut r, e, k, i, false, true, d, Dtype::BF16);
        if quant {
            let q = |x: &Experts| {
                let Experts::Dense { w } = x else { unreachable!() };
                let (ee, n, kk) = (w.shape()[0], w.shape()[1], w.shape()[2]);
                let (wq, s, b) = rustmlx::quantize(&w.reshape(&[ee * n, kk]), 64, 4).unwrap();
                let r3 = |a: Array| {
                    let c = a.shape()[1];
                    a.reshape(&[ee, n, c])
                };
                Experts::Quantized { wq: r3(wq), scales: r3(s), biases: r3(b), group: 64, bits: 4 }
            };
            m = SparseMoe { gate: q(&m.gate), up: q(&m.up), down: q(&m.down), ..m };
        }
        let h = rand(&mut r, &[t, D], 1.0, d, Dtype::BF16);
        let g = rand(&mut r, &[t, D], 1.0, d, Dtype::BF16);
        let tr = m.forward_traced(&h).unwrap();
        rustmlx::eval(&[&tr.idx, &tr.weights]).unwrap(); // routing held constant
        let (idx, w) = (tr.idx.clone(), tr.weights.clone());
        let dense = |x: &Experts| match x {
            Experts::Dense { w } => w.clone(),
            Experts::Quantized { wq, scales, biases, group, bits } => {
                let (ee, n) = (wq.shape()[0], wq.shape()[1]);
                let f = |a: &Array| a.reshape(&[ee * n, a.shape()[2]]);
                let wd = Array::dequantize(&f(wq), &f(scales), &f(biases), *group, *bits);
                let kk = wd.shape()[1];
                wd.reshape(&[ee, n, kk])
            }
            Experts::Gguf { w } => w.dequantize(Dtype::BF16),
        };
        let expert_w: Vec<Array> = [&m.gate, &m.up, &m.down].iter().map(|x| dense(x)).collect();
        let path = |p: &[Array]| -> rustmlx::Result<Vec<Array>> {
            let hb = p[0].try_reshape(&[t, 1, D])?.try_broadcast_to(&[t, k, D])?;
            let a = Array::try_swiglu(&m.gate.forward(&hb, &idx)?, &m.up.forward(&hb, &idx)?)?;
            Ok(vec![rustmlx::moe::combine(&w, &m.down.forward(&a, &idx)?)?])
        };
        // primals: h and the dense experts (which now receive deterministic GatherMatmul dW,
        // docs/FP_CONTRACT_MOE_LORA.md) or quantised expert planes (which remain frozen / zero grad)
        let mut primals = vec![h.clone()];
        if !quant {
            primals.extend(expert_w.iter().cloned());
        } else if let Experts::Quantized { scales, biases, .. } = &m.gate {
            primals.push(scales.clone());
            primals.push(biases.clone());
        }
        let (_, grads) = vjp(path, &primals, std::slice::from_ref(&g)).unwrap();
        let dh = grads[0].to_bits().unwrap();
        if !quant {
            for ge in &grads[1..] {
                assert!(ge.to_bits().unwrap().iter().any(|&b| Dtype::BF16.load(b) != 0.0), "dense expert primal should receive nonzero dW");
            }
        } else {
            for ge in &grads[1..] {
                assert!(ge.to_bits().unwrap().iter().all(|&b| b == 0), "quantised experts get no gradient");
            }
        }
        assert!(dh.iter().any(|&b| Dtype::BF16.load(b) != 0.0), "gradient through the experts is nonzero");
        // the hand-built graph of the rules: combine (matmul) -> down^T -> swiglu -> gate^T, up^T
        let hb = h.reshape(&[t, 1, D]).broadcast_to(&[t, k, D]);
        let gp = m.gate.forward(&hb, &idx).unwrap();
        let up = m.up.forward(&hb, &idx).unwrap();
        let dy = w.reshape(&[t, 1, k]).transpose(&[0, 2, 1]).matmul(&g.reshape(&[t, 1, D])); // [t, k, D]
        let tw = |a: &Array| a.transpose(&[0, 2, 1]);
        let da = dy.try_gather_matmul(&idx, &tw(&expert_w[2])).unwrap();
        let (_, gs) = vjp(|p| Ok(vec![Array::try_swiglu(&p[0], &p[1])?]), &[gp, up], std::slice::from_ref(&da)).unwrap();
        let dg = gs[0].try_gather_matmul(&idx, &tw(&expert_w[0])).unwrap();
        let du = gs[1].try_gather_matmul(&idx, &tw(&expert_w[1])).unwrap();
        let hand = (&du + &dg).try_sum_axes(&[1], false).unwrap(); // contributions in reverse consumer order
        assert_eq!(hand.to_bits().unwrap(), dh, "quant {quant} {d:?}");
    }
}

/// Review fixes: HF's `norm_topk_prob` defaults per model type, and the experts limit at load.
#[test]
fn moe_config_defaults_and_limits() {
    use rustmlx::moe::MoeConfig;
    let cfg = |extra: &str| rustmlx::json::parse(&format!(r#"{{"num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 64{extra}}}"#)).unwrap();
    let norm = |extra: &str| MoeConfig::from_json(&cfg(extra)).unwrap().unwrap().norm_topk_prob;
    assert!(norm(r#", "model_type": "qwen3_vl_moe_text""#), "Qwen3-VL-MoE renormalises when the key is absent");
    assert!(!norm(r#", "model_type": "qwen3_moe""#), "Qwen3-MoE defaults to false");
    assert!(!norm(r#", "model_type": "qwen3_vl_moe_text", "norm_topk_prob": false"#), "an explicit value wins");
    assert!(MoeConfig::from_json(&cfg(r#", "norm_topk_prob": 1"#)).is_err(), "non-boolean");
    let many = rustmlx::json::parse(r#"{"num_experts": 8192, "num_experts_per_tok": 2, "moe_intermediate_size": 64}"#).unwrap();
    assert!(matches!(MoeConfig::from_json(&many), Err(rustmlx::Error::Unsupported(_))));
}

/// `lora::base_arrays` (the frozen-weights set training checks and `weight_bytes` counts) walks a
/// sparse MoE layer's `exp_probs_b` selection bias, as it does on DeepSeek2 / GLM layers.
#[test]
fn base_arrays_include_the_moe_selection_bias() {
    let _g = serial();
    let dir = write(&synth(Spec::qwen3(false), 731), "probs-b");
    let mut m = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let n0 = rustmlx::lora::base_arrays(&m).len();
    let bias = Array::from_slice(&(0..E).map(|e| 0.25 + e as f32).collect::<Vec<_>>(), &[E], Device::Gpu).unwrap();
    let FeedForward::Moe(moe) = &mut m.layers[1].mlp else { panic!("layer 1 is not MoE") };
    moe.exp_probs_b = Some(bias.clone());
    let arrays = rustmlx::lora::base_arrays(&m);
    assert_eq!(arrays.len(), n0 + 1);
    assert!(arrays.iter().any(|a| a.shape() == [E] && a.to_bits().unwrap() == bias.to_bits().unwrap()), "exp_probs_b missing from base_arrays");
}
