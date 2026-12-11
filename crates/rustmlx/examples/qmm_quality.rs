#![allow(clippy::unwrap_used, clippy::expect_used)] // example
//! Accuracy of the quantised matmul definition (docs/FP_CONTRACT.md "Quantised matmul family")
//! on real MLX affine layers: for each layer the outputs of the v1 definition (weights rounded
//! to bf16, one FMA chain over K) and of v2 (f32 weights, 256-element segment chains folded in
//! order) are compared with an f64 computation over the exact weights `scale * q + bias`.
//! Inputs: bf16 rows of real activations' shape: dequantised embedding rows of `ROWS` tokens
//! (K = hidden), the q_proj outputs of those rows (o_proj, K = heads * head_dim) and
//! `silu(gate) * up` of them (down_proj, K = intermediate), all rounded to bf16.
//! Reports, per layer, max / mean |error| of the f32 accumulator before the output rounding,
//! and of the stored bf16 outputs, in units of the outputs' RMS. Bits and group size come from
//! config.json's `quantization` (per-module overrides included) and are checked against the tensor
//! shapes; the parameters' dtype is the scales tensor's.
//!
//! cargo run --release -p rustmlx --example qmm_quality -- <mlx-quantised-model-dir> [layers,comma,separated]

use reference::dtype::Dtype;
use reference::linalg::{dot_chain, seg_dot};
use reference::quant::{QuantSpec, dequant_at, dequant_f32, q_at};
use rustmlx::Device;
use rustmlx::nn::{Config, Quantization};
use rustmlx::safetensors::SafeTensors;

const ROWS: usize = 16;

struct Q {
    wq: Vec<u32>,
    s: Vec<u32>,
    b: Vec<u32>,
    n: usize,
    spec: QuantSpec,
}

fn load(st: &SafeTensors, quant: &Quantization, base: &str) -> Q {
    let (group, bits) = quant.for_module(base).unwrap_or_else(|| panic!("{base}: configured unquantised"));
    let wq = st.get(&format!("{base}.weight")).unwrap();
    let s = st.get(&format!("{base}.scales")).unwrap();
    let (n, words) = (wq.shape()[0], wq.shape()[1]);
    let groups = s.shape()[1];
    let k = words * 32 / bits as usize;
    assert!((words * 32).is_multiple_of(bits as usize) && groups * group == k, "{base}: [{n}, {words}] words and {groups} groups do not fit {bits} bits, group {group}");
    let spec = QuantSpec { k, group, bits, dt: s.dtype() };
    Q { wq: wq.to_bits().unwrap(), s: s.to_bits().unwrap(), b: st.get(&format!("{base}.biases")).unwrap().to_bits().unwrap(), n, spec }
}

/// Exact weight scale * q + bias (f64; exact: f16/bf16/f32 parameters, q < 256).
fn w_exact(q: &Q, n: usize, k: usize) -> f64 {
    let (g, dt) = (n * (q.spec.k / q.spec.group) + k / q.spec.group, q.spec.dt);
    dt.load(q.s[g]) as f64 * q_at(&q.wq, q.spec.k, q.spec.bits, n, k) as f64 + dt.load(q.b[g]) as f64
}

/// Rows x [ROWS, K] (bf16 values) through layer q: (exact f64, v1 acc, v2 acc) per output.
fn outputs(q: &Q, x: &[f32]) -> (Vec<f64>, Vec<f32>, Vec<f32>) {
    let k = q.spec.k;
    let (mut ex, mut v1, mut v2) = (vec![], vec![], vec![]);
    for r in 0..ROWS {
        let xr = &x[r * k..(r + 1) * k];
        for n in 0..q.n {
            ex.push((0..k).map(|kk| xr[kk] as f64 * w_exact(q, n, kk)).sum());
            v1.push(dot_chain(k, |kk| xr[kk], |kk| dequant_at(&q.spec, &q.wq, &q.s, &q.b, n, kk)));
            v2.push(seg_dot(k, |kk| xr[kk], |kk| dequant_f32(&q.spec, &q.wq, &q.s, &q.b, n, kk)));
        }
    }
    (ex, v1, v2)
}

fn bf(v: f32) -> f32 {
    Dtype::BF16.load(Dtype::BF16.store(v))
}

fn report(name: &str, ex: &[f64], v1: &[f32], v2: &[f32]) {
    let rms = (ex.iter().map(|e| e * e).sum::<f64>() / ex.len() as f64).sqrt();
    let stat = |v: &[f32], round: bool| {
        let e: Vec<f64> = v.iter().zip(ex).map(|(&a, &x)| ((if round { bf(a) } else { a }) as f64 - x).abs() / rms).collect();
        (e.iter().cloned().fold(0.0, f64::max), e.iter().sum::<f64>() / e.len() as f64)
    };
    let (a1, a2, s1, s2) = (stat(v1, false), stat(v2, false), stat(v1, true), stat(v2, true));
    let differ = v1.iter().zip(v2).filter(|(a, b)| bf(**a).to_bits() != bf(**b).to_bits()).count();
    println!(
        "{name:<34} acc max {:.2e} / {:.2e}  mean {:.2e} / {:.2e} | bf16 out max {:.2e} / {:.2e}  mean {:.2e} / {:.2e} | outputs differing {differ} of {}",
        a1.0, a2.0, a1.1, a2.1, s1.0, s2.0, s1.1, s2.1, v1.len()
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = std::path::Path::new(args.first().expect("usage: qmm_quality <mlx-quantised-model-dir> [layers]"));
    let cfg = Config::from_json(&rustmlx::json::parse(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap()).unwrap();
    let quant = cfg.quantization.expect("config.json has no quantization: not an MLX quantised model");
    let layers: Vec<usize> = args.get(1).map_or(vec![0, 17, 35], |s| s.split(',').map(|v| v.parse().unwrap()).collect());
    let st = SafeTensors::open(dir.join("model.safetensors"), Device::Cpu).unwrap();
    let p = if st.names().any(|n| n.starts_with("language_model.")) { "language_model.model" } else { "model" };
    let emb = load(&st, &quant, &format!("{p}.embed_tokens"));
    let hidden = emb.spec.k;
    // ROWS spread-out token ids, dequantised to bf16 (the input of the first projections)
    let toks: Vec<usize> = (0..ROWS).map(|i| 1000 + i * 7919 % 100_000).collect();
    let x_emb: Vec<f32> = toks.iter().flat_map(|&t| (0..hidden).map(move |k| (t, k))).map(|(t, k)| dequant_at(&emb.spec, &emb.wq, &emb.s, &emb.b, t, k)).collect();
    println!("errors / RMS of the exact outputs, v1 (bf16 weights, one chain) / v2 (f32 weights, 256-segments); {ROWS} rows");
    for l in layers {
        let lp = format!("{p}.layers.{l}");
        let qp = load(&st, &quant, &format!("{lp}.self_attn.q_proj"));
        let (ex, v1, v2) = outputs(&qp, &x_emb);
        report(&format!("layer {l} q_proj [{}x{}]", qp.n, qp.spec.k), &ex, &v1, &v2);
        // o_proj input: the q_proj outputs (exact, rounded to bf16)
        let op = load(&st, &quant, &format!("{lp}.self_attn.o_proj"));
        let xo: Vec<f32> = (0..ROWS).flat_map(|r| (0..op.spec.k).map(move |k| (r, k))).map(|(r, k)| bf(ex[r * qp.n + k] as f32)).collect();
        let (ex, v1, v2) = outputs(&op, &xo);
        report(&format!("layer {l} o_proj [{}x{}]", op.n, op.spec.k), &ex, &v1, &v2);
        // down_proj input: silu(gate) * up of the embedding rows, rounded to bf16
        let (gp, up, dp) = (load(&st, &quant, &format!("{lp}.mlp.gate_proj")), load(&st, &quant, &format!("{lp}.mlp.up_proj")), load(&st, &quant, &format!("{lp}.mlp.down_proj")));
        let (g, _, _) = outputs(&gp, &x_emb);
        let (u, _, _) = outputs(&up, &x_emb);
        let xd: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| bf((g / (1.0 + (-g).exp()) * u) as f32)).collect();
        let (ex, v1, v2) = outputs(&dp, &xd);
        report(&format!("layer {l} down_proj [{}x{}]", dp.n, dp.spec.k), &ex, &v1, &v2);
    }
}
