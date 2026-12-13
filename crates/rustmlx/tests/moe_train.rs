#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Attention-side training through MoE layers with the existing autodiff and AdamW: frozen
//! (4-bit) experts and router, dense attention weights trained. Ten steps give identical
//! losses, gradient norms and parameters on GPU and CPU and across runs; the loss falls; the
//! buffer high-water mark does not grow across steps under a 3 GiB pool cap.
//!
//! Gradient norm (defined here, in the test, to avoid clashing with a library helper):
//! `sqrt(tree_sum(concat(flatten(f32(g_i)) for i in parameter order)^2))`, a graph of
//! contracted ops (one fixed-tree sum over all elements in parameter, then row-major,
//! order), so it is bit-identical on both streams.
//!
//! Own test binary: it reads process-wide allocation counters. Tests run one at a time.

#[path = "support/moe_synth.rs"]
mod moe_synth;

use moe_synth::*;
use rustmlx::grad::value_and_grad;
use rustmlx::nn::{LlamaModel, Linear, Projections};
use rustmlx::optim::AdamW;
use rustmlx::{Array, Device, Dtype, Result};
use std::path::Path;
use std::sync::Mutex;

static SERIAL: Mutex<()> = Mutex::new(());

const SEQ: [u32; 17] = [5, 11, 23, 47, 3, 7, 15, 31, 63, 31, 15, 7, 3, 1, 2, 4, 8];

fn spec(dtype: Dtype) -> Spec {
    Spec { quant_experts: true, quant_attn: false, shared: true, norm_topk: true, experts: E, k: KSEL, dtype }
}

/// The trained parameters: each layer's stacked q/k/v weight and o weight (dense).
fn params(m: &LlamaModel) -> Vec<Array> {
    let mut p = vec![];
    for l in &m.layers {
        let Projections::Fused { layer: Linear::Dense { w, .. }, .. } = &l.attn().unwrap().qkv else { panic!("dense stacked qkv expected") };
        let Linear::Dense { w: o, .. } = &l.attn().unwrap().o else { panic!("dense o_proj expected") };
        p.push(w.clone());
        p.push(o.clone());
    }
    p
}

fn set_params(m: &mut LlamaModel, p: &[Array]) {
    for (l, pp) in m.layers.iter_mut().zip(p.chunks(2)) {
        if let Projections::Fused { layer: Linear::Dense { w, .. }, .. } = &mut l.attn_mut().unwrap().qkv {
            *w = pp[0].clone();
        }
        if let Linear::Dense { w, .. } = &mut l.attn_mut().unwrap().o {
            *w = pp[1].clone();
        }
    }
}

fn loss(m: &LlamaModel) -> Result<Array> {
    let n = SEQ.len() - 1;
    // a cache storing the activation dtype (the weights' here): no gradient flows through an f32
    // model's default bf16 store (docs/FP_CONTRACT_KV_DTYPE.md)
    let store_dtype = params(m).first().map(Array::dtype).filter(|&d| d == Dtype::F32);
    let mut cache = m.new_cache_with(rustmlx::kvcache::KvCacheConfig { store_dtype, ..Default::default() })?;
    let logits = m.forward(&SEQ[..n], &mut cache, false)?; // [n, V] in the activation dtype
    let tgt = Array::from_indices(&SEQ[1..], &[n], m.device)?;
    Array::try_cross_entropy(&logits.try_astype(Dtype::F32)?, &tgt)
}

fn grad_norm(gs: &[Array]) -> Result<Array> {
    let flat: Vec<Array> = gs.iter().map(|g| g.try_astype(Dtype::F32)?.try_reshape(&[g.size()])).collect::<Result<_>>()?;
    let all = Array::try_concatenate(&flat.iter().collect::<Vec<_>>(), 0)?;
    all.try_binary(&all, rustmlx::BinaryOp::Mul)?.try_sum(-1)?.try_sqrt()
}

struct Run {
    losses: Vec<u32>,
    norms: Vec<u32>,
    params: Vec<Vec<u32>>,
    peaks: (isize, isize),
}

fn train(dir: &Path, d: Device, steps: usize) -> Run {
    let mut m = LlamaModel::load(dir, d).unwrap();
    let mut p = params(&m);
    let mut opt = AdamW::new(&p, 3e-3, 0.0).unwrap();
    let (mut losses, mut norms) = (vec![], vec![]);
    let mut peaks = (0, 0);
    rustmlx::alloc::reset_peak();
    for step in 0..steps {
        if step == steps / 2 {
            peaks.0 = rustmlx::alloc::peak_buffers();
            rustmlx::alloc::reset_peak();
        }
        let (l, g) = value_and_grad(|_| loss(&m), &p).unwrap();
        let norm = grad_norm(&g).unwrap();
        let newp = opt.step(&p, &g).unwrap();
        let mut all: Vec<&Array> = newp.iter().collect();
        all.extend([&l, &norm]);
        all.extend(opt.state());
        rustmlx::eval(&all).unwrap();
        losses.push(l.to_bits().unwrap()[0]);
        norms.push(norm.to_bits().unwrap()[0]);
        drop((l, g, norm));
        p = newp;
        set_params(&mut m, &p);
    }
    peaks.1 = rustmlx::alloc::peak_buffers();
    Run { losses, norms, params: p.iter().map(|a| a.to_bits().unwrap()).collect(), peaks }
}

#[test]
fn attention_training_through_moe_is_deterministic() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    rustmlx::alloc::set_max_cached_bytes(3 << 30); // what a 48 GB machine gets
    // bf16 (as the real checkpoint), and f32, where every accumulation order shows in the bits
    for dt in [Dtype::BF16, Dtype::F32] {
        train_and_check(dt);
    }
    rustmlx::alloc::set_max_cached_bytes(rustmlx::alloc::default_max_cached_bytes(rustmlx::device_info().unwrap().physical_memory));
}

fn train_and_check(dt: Dtype) {
    let s = synth(spec(dt), 800);
    let dir = write(&s, &format!("train{}", dt.name()));
    let steps = 10;
    let a = train(&dir, Device::Gpu, steps);
    let f = |b: &[u32]| b.iter().map(|&x| f32::from_bits(x)).collect::<Vec<_>>();
    let (l, n) = (f(&a.losses), f(&a.norms));
    println!("{dt:?}: loss {:?}\ngrad norm {:?}\npeak live buffers: steps 1-5 {}, steps 6-10 {}", l, n, a.peaks.0, a.peaks.1);
    assert!(l[steps - 1] < l[0], "loss falls: {l:?}");
    assert!(n[0].is_finite() && n[0] > 0.0, "first gradient norm {}", n[0]);
    assert!(n[steps - 1] < 100.0 * n[0] && n[steps - 1] > n[0] / 100.0, "bounded gradient norm: {n:?}");
    assert!(a.peaks.1 <= a.peaks.0, "buffer high-water grows: {:?}", a.peaks);
    let b = train(&dir, Device::Gpu, steps);
    assert_eq!((&a.losses, &a.norms, &a.params), (&b.losses, &b.norms, &b.params), "two GPU runs differ");
    let c = train(&dir, Device::Cpu, steps);
    assert_eq!(a.losses, c.losses, "losses GPU != CPU");
    assert_eq!(a.norms, c.norms, "gradient norms GPU != CPU");
    assert_eq!(a.params, c.params, "parameters GPU != CPU");
    std::fs::remove_dir_all(&dir).ok();
}

/// Frozen experts: the packed expert planes (and the quantised router) are not parameters and
/// get no gradient, while the attention weights' gradient through the MoE layers is nonzero.
#[test]
fn frozen_experts_get_no_gradient() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let s = synth(spec(Dtype::BF16), 801);
    let dir = write(&s, "frozen");
    let m = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let mut primals = params(&m);
    let na = primals.len();
    for l in &m.layers {
        let rustmlx::nn::FeedForward::Moe(moe) = &l.mlp else { panic!() };
        for ex in [&moe.gate, &moe.up, &moe.down] {
            let rustmlx::moe::Experts::Quantized { wq, scales, biases, .. } = ex else { panic!() };
            primals.extend([wq.clone(), scales.clone(), biases.clone()]);
        }
    }
    let (_, g) = value_and_grad(|_| loss(&m), &primals).unwrap();
    let norm = f32::from_bits(grad_norm(&g[..na]).unwrap().to_bits().unwrap()[0]);
    assert!(norm.is_finite() && norm > 0.0, "attention gradient norm {norm}");
    for ge in &g[na..] {
        assert!(ge.to_bits().unwrap().iter().all(|&b| b == 0), "a frozen expert plane received gradient");
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// Live buffers during a MoE model forward do not depend on the number of experts: the
/// packed experts are one storage per file, a dispatch binds a fixed set of buffers, and
/// the activations' shapes do not involve E. Same 20-token forward with E = 4 and E = 128.
#[test]
fn forward_buffer_high_water_is_independent_of_experts() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let toks: Vec<u32> = (0..20).map(|i| (i * 7 + 3) % V as u32).collect();
    let mut peaks = vec![];
    for e in [4, 128] {
        let s = synth(Spec { experts: e, ..spec(Dtype::BF16) }, 802);
        let dir = write(&s, &format!("bufs{e}"));
        let m = LlamaModel::load(&dir, Device::Gpu).unwrap();
        m.forward(&toks, &mut m.new_cache(), false).unwrap().eval().unwrap(); // weights resident
        let base = rustmlx::alloc::live_buffers();
        rustmlx::alloc::reset_peak();
        let l = m.forward(&toks, &mut m.new_cache(), false).unwrap();
        l.eval().unwrap();
        peaks.push(rustmlx::alloc::peak_buffers() - base);
        std::fs::remove_dir_all(&dir).ok();
    }
    println!("peak live buffers above the resident weights during a forward: E=4 {}, E=128 {}", peaks[0], peaks[1]);
    assert_eq!(peaks[0], peaks[1], "the buffer high-water depends on E");
    assert!(peaks[0] <= 200, "documented bound: 200 buffers for this 2-layer forward, got {}", peaks[0]);
}
