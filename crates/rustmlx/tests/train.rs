#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Exit test C: deterministic training. A small decoder (embedding, RMSNorm, fused causal
//! attention, SwiGLU MLP, tied head, cross-entropy) trained with AdamW: the loss falls,
//! and after training every parameter is bit-identical on the GPU and the CPU and across
//! runs.

use reference::rng::Rng;
use rustmlx::grad::value_and_grad;
use rustmlx::optim::AdamW;
use rustmlx::{Array, AttnMask, Device, Result};

const V: usize = 16;
const D: usize = 32;
const H: usize = 2;
const HD: usize = D / H;
const F: usize = 64;
const T: usize = 12;
const B: usize = 4;

fn init(d: Device) -> Vec<Array> {
    let mut r = Rng::new(81);
    let mut p = |shape: &[usize], scale: f32, center: f32| {
        let n = shape.iter().product();
        Array::from_slice(&(0..n).map(|_| center + r.uniform(-scale, scale)).collect::<Vec<_>>(), shape, d).unwrap()
    };
    let s = 1.0 / (D as f32).sqrt();
    vec![
        p(&[V, D], 0.5, 0.0), // embedding (tied head)
        p(&[D], 0.1, 1.0),    // attn norm
        p(&[D, D], s, 0.0),   // wq
        p(&[D, D], s, 0.0),   // wk
        p(&[D, D], s, 0.0),   // wv
        p(&[D, D], s, 0.0),   // wo
        p(&[D], 0.1, 1.0),    // mlp norm
        p(&[F, D], s, 0.0),   // gate
        p(&[F, D], s, 0.0),   // up
        p(&[D, F], 1.0 / (F as f32).sqrt(), 0.0), // down
        p(&[D], 0.1, 1.0),    // final norm
    ]
}

/// Batch of sequences following x[t+1] = (3 x[t] + 1) mod V from varied starts.
fn batch(d: Device) -> (Array, Array) {
    let mut toks = vec![];
    for b in 0..B {
        let mut x = (b * 5 + 2) as u32 % V as u32;
        for _ in 0..=T {
            toks.push(x);
            x = (3 * x + 1) % V as u32;
        }
    }
    let inp: Vec<u32> = (0..B).flat_map(|b| toks[b * (T + 1)..b * (T + 1) + T].to_vec()).collect();
    let tgt: Vec<u32> = (0..B).flat_map(|b| toks[b * (T + 1) + 1..(b + 1) * (T + 1)].to_vec()).collect();
    (Array::from_indices(&inp, &[B, T], d).unwrap(), Array::from_indices(&tgt, &[B, T], d).unwrap())
}

fn loss(p: &[Array], inp: &Array, tgt: &Array) -> Result<Array> {
    let x = p[0].try_take_rows(inp)?; // [B, T, D]
    let h = x.try_rms_norm(&p[1], 1e-5)?;
    let heads = |w: &Array| -> Result<Array> { h.try_matmul(&w.t())?.try_reshape(&[B, T, H, HD])?.try_transpose(&[0, 2, 1, 3]) };
    let o = Array::try_attention(&heads(&p[2])?, &heads(&p[3])?, &heads(&p[4])?, 1.0 / (HD as f32).sqrt(), AttnMask::Causal { offset: 0, window: 0 })?;
    let x = &x + &o.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[B, T, D])?.try_matmul(&p[5].t())?;
    let h = x.try_rms_norm(&p[6], 1e-5)?;
    let m = Array::try_swiglu(&h.try_matmul(&p[7].t())?, &h.try_matmul(&p[8].t())?)?.try_matmul(&p[9].t())?;
    let x = &x + &m;
    let logits = x.try_rms_norm(&p[10], 1e-5)?.try_matmul(&p[0].t())?; // [B, T, V]
    Array::try_cross_entropy(&logits, tgt)
}

fn train(d: Device, steps: usize) -> (Vec<f32>, Vec<Vec<u32>>) {
    let mut params = init(d);
    let (inp, tgt) = batch(d);
    let mut opt = AdamW::new(&params, 1e-2, 0.01).unwrap();
    let mut losses = vec![];
    for _ in 0..steps {
        let (l, g) = value_and_grad(|_| loss(&params, &inp, &tgt), &params).unwrap();
        params = opt.step(&params, &g).unwrap();
        let mut all: Vec<&Array> = params.iter().collect();
        all.push(&l);
        all.extend(opt.state());
        rustmlx::eval(&all).unwrap();
        losses.push(l.to_vec().unwrap()[0]);
    }
    (losses, params.iter().map(|p| p.to_bits().unwrap()).collect())
}

#[test]
fn deterministic_training_on_both_streams() {
    let steps = 50;
    let (lg, pg) = train(Device::Gpu, steps);
    assert!(lg[steps - 1] < 0.5 * lg[0], "loss should fall: {} -> {}", lg[0], lg[steps - 1]);
    let (lg2, pg2) = train(Device::Gpu, steps);
    assert_eq!((lg.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), &pg), (lg2.iter().map(|x| x.to_bits()).collect(), &pg2), "two GPU runs differ");
    let (lc, pc) = train(Device::Cpu, steps);
    assert_eq!(lg.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), lc.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "loss curves differ GPU vs CPU");
    assert_eq!(pg, pc, "trained parameters differ GPU vs CPU");
    println!("loss {:.4} -> {:.4} over {steps} AdamW steps; {} parameters bit-identical on GPU and CPU", lg[0], lg[steps - 1], pg.iter().map(Vec::len).sum::<usize>());
}

/// Profile one training step (graph composition, dispatches, GPU vs host time) to direct
/// fusion work. `cargo test --release -p rustmlx --test train profile -- --ignored --nocapture`
#[test]
#[ignore]
fn profile_training_step() {
    let d = Device::Gpu;
    let mut params = init(d);
    let (inp, tgt) = batch(d);
    let mut opt = AdamW::new(&params, 1e-2, 0.01).unwrap();
    let fuse = std::env::var("RX_FUSE").map_or(true, |v| v != "0");
    let (mut walls, mut gpus, mut disp) = (vec![], vec![], 0);
    for step in 0..24 {
        let (l, g) = value_and_grad(|_| loss(&params, &inp, &tgt), &params).unwrap();
        let newp = opt.step(&params, &g).unwrap();
        let mut all: Vec<&Array> = newp.iter().collect();
        all.push(&l);
        all.extend(opt.state());
        if step == 3 {
            let stats = rustmlx::graph_stats(&all);
            println!("graph: {} nodes; top: {:?}", stats.iter().map(|s| s.1).sum::<usize>(), &stats[..6.min(stats.len())]);
        }
        let (d0, g0) = (rustmlx::alloc::dispatches(), rustmlx::alloc::gpu_seconds());
        let t1 = std::time::Instant::now();
        rustmlx::eval_with(&all, rustmlx::EvalOptions { fuse }).unwrap();
        if step >= 4 {
            walls.push(t1.elapsed().as_secs_f64() * 1e3);
            gpus.push((rustmlx::alloc::gpu_seconds() - g0) * 1e3);
            disp = rustmlx::alloc::dispatches() - d0;
        }
        params = newp;
    }
    walls.sort_by(f64::total_cmp);
    gpus.sort_by(f64::total_cmp);
    println!("fuse={fuse}: median step eval {:.2} ms wall, {:.2} ms GPU, {disp} dispatches", walls[walls.len() / 2], gpus[gpus.len() / 2]);
}
