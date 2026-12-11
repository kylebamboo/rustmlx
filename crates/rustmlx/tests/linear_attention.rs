//! Linear attention (docs/FP_CONTRACT.md, "Linear attention (gated delta rule)"): the gated
//! delta rule primitive, the Gated DeltaNet layer and the Qwen3.5 hybrid decoder.
//! GPU == CPU == independent host oracles, chunked == one call == decode, and oracle mutants
//! (each a non-equivalent change of the definition) are detected.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::too_many_arguments)]

use reference::dtype::Dtype;
use reference::linear_attention::GdrDims;
use reference::math::{exp_f32, log_f32};
use reference::ops::{add, div, fma, mul, rsqrt, sub};
use reference::rng::Rng;
use rustmlx::linear::{GatedDeltaNet, LinearAttnConfig};
use rustmlx::nn::{LlamaModel, Weights};
use rustmlx::{Array, AttnMask, Device};
use std::collections::HashMap;
use std::path::PathBuf;

// ---- the delta-rule oracle --------------------------------------------------------------------

/// Non-equivalent changes of the recurrence; each must make the oracle disagree with the GPU.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Mutant {
    None,
    /// S^T k: each lane's FMA chain walks its elements in descending order.
    ReadChainReversed,
    /// S^T q: the same for the output chain.
    OutChainReversed,
    /// the lane butterfly with offsets 1, 2, 4, 8, 16 instead of 16 .. 1.
    ButterflyReversed,
    /// S^T k as one sequential chain over i (no lanes).
    ReadOneChain,
    /// the outer-product update `s + k·δ` with two roundings instead of one fma.
    UpdateUnfused,
    /// the decay applied after the update instead of before the read. (Reordering the update
    /// over i is not a mutant: each element is one independent fma.)
    DecayAfterUpdate,
}

fn butterfly(mut v: [f32; 32], reversed: bool) -> f32 {
    let offs: [usize; 5] = if reversed { [1, 2, 4, 8, 16] } else { [16, 8, 4, 2, 1] };
    for off in offs {
        let old = v;
        for l in 0..32 {
            v[l] = add(old[l], old[l ^ off]);
        }
    }
    v[0]
}

/// `Σ_i col(i) · x_i`: lane l owns i ≡ l (mod 32), FMA chains, then the butterfly.
fn lanes(dk: usize, col: impl Fn(usize) -> f32, x: &[f32], m: Mutant, out: bool) -> f32 {
    if m == Mutant::ReadOneChain && !out {
        return (0..dk).fold(0.0, |acc, i| fma(col(i), x[i], acc));
    }
    let rev = (m == Mutant::ReadChainReversed && !out) || (m == Mutant::OutChainReversed && out);
    let mut p = [0.0f32; 32];
    let order: Vec<usize> = if rev { (0..dk).rev().collect() } else { (0..dk).collect() };
    for i in order {
        p[i % 32] = fma(col(i), x[i], p[i % 32]);
    }
    butterfly(p, m == Mutant::ButterflyReversed)
}

/// Independent oracle: the state per head in HF's layout `hs[i * dv + j]` ([Dk, Dv]), the whole
/// matrix decayed, then every column read, then the whole matrix updated, then every output.
/// Inputs and outputs in the primitive's layouts; returns stored bits of (state, y).
fn oracle(d: &GdrDims, q: &[f32], k: &[f32], v: &[f32], al: &[f32], be: &[f32], state: &[f32], m: Mutant) -> (Vec<u32>, Vec<u32>) {
    let (dk, dv) = (d.dk, d.dv);
    let mut st_out = vec![0u32; d.state_len()];
    let mut y = vec![0u32; d.y_len()];
    for b in 0..d.b {
        for h in 0..d.hv {
            let kh = h / (d.hv / d.hk);
            let mut hs = vec![0.0f32; dk * dv];
            for i in 0..dk {
                for j in 0..dv {
                    hs[i * dv + j] = state[((b * d.hv + h) * dv + j) * dk + i];
                }
            }
            for t in 0..d.t {
                let qk = ((b * d.t + t) * d.hk + kh) * dk;
                let (qt, kt) = (&q[qk..qk + dk], &k[qk..qk + dk]);
                let g = (b * d.t + t) * d.hv + h;
                let (a, bt) = (al[g], be[g]);
                if m != Mutant::DecayAfterUpdate {
                    hs.iter_mut().for_each(|x| *x = mul(*x, a));
                }
                let delta: Vec<f32> = (0..dv)
                    .map(|j| {
                        let kv = lanes(dk, |i| hs[i * dv + j], kt, m, false);
                        mul(sub(v[g * dv + j], kv), bt)
                    })
                    .collect();
                for i in 0..dk {
                    for j in 0..dv {
                        let s = hs[i * dv + j];
                        hs[i * dv + j] = if m == Mutant::UpdateUnfused { add(s, mul(kt[i], delta[j])) } else { fma(kt[i], delta[j], s) };
                    }
                }
                if m == Mutant::DecayAfterUpdate {
                    hs.iter_mut().for_each(|x| *x = mul(*x, a));
                }
                for j in 0..dv {
                    y[g * dv + j] = Dtype::F32.store(lanes(dk, |i| hs[i * dv + j], qt, m, true));
                }
            }
            for i in 0..dk {
                for j in 0..dv {
                    st_out[((b * d.hv + h) * dv + j) * dk + i] = Dtype::F32.store(hs[i * dv + j]);
                }
            }
        }
    }
    (st_out, y)
}

struct Inputs {
    d: GdrDims,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    al: Vec<f32>,
    be: Vec<f32>,
    s: Vec<f32>,
}

fn unit(r: &mut Rng, n: usize) -> Vec<f32> {
    // an L2-normalised-looking vector (the primitive takes any values)
    let x: Vec<f32> = (0..n).map(|_| r.uniform(-1.0, 1.0)).collect();
    let s = x.iter().fold(0.0f32, |a, &v| add(a, mul(v, v)));
    let rs = rsqrt(s);
    x.iter().map(|&v| mul(v, rs)).collect()
}

fn inputs(d: GdrDims, seed: u64) -> Inputs {
    let mut r = Rng::new(seed);
    let mut q = vec![];
    let mut k = vec![];
    for _ in 0..d.b * d.t * d.hk {
        q.extend(unit(&mut r, d.dk).into_iter().map(|x| mul(x, 0.25)));
        k.extend(unit(&mut r, d.dk));
    }
    let v = (0..d.b * d.t * d.hv * d.dv).map(|_| r.uniform(-2.0, 2.0)).collect();
    let al = (0..d.b * d.t * d.hv).map(|_| exp_f32(r.uniform(-1.0, 0.0))).collect();
    let be = (0..d.b * d.t * d.hv).map(|_| r.uniform(0.0, 1.0)).collect();
    let s = (0..d.state_len()).map(|_| r.uniform(-0.5, 0.5)).collect();
    Inputs { d, q, k, v, al, be, s }
}

fn arr(v: &[f32], shape: &[usize], dev: Device) -> Array {
    Array::from_slice(v, shape, dev).unwrap()
}

/// Runs the primitive on `dev`: stored bits of (state, y).
fn run(x: &Inputs, dev: Device) -> (Vec<u32>, Vec<u32>) {
    let d = x.d;
    let (s1, y) = Array::try_gated_delta_rule(
        &arr(&x.q, &[d.b, d.t, d.hk, d.dk], dev),
        &arr(&x.k, &[d.b, d.t, d.hk, d.dk], dev),
        &arr(&x.v, &[d.b, d.t, d.hv, d.dv], dev),
        &arr(&x.al, &[d.b, d.t, d.hv], dev),
        &arr(&x.be, &[d.b, d.t, d.hv], dev),
        &arr(&x.s, &[d.b, d.hv, d.dv, d.dk], dev),
    )
    .unwrap();
    (s1.to_bits().unwrap(), y.to_bits().unwrap())
}

fn check_all(x: &Inputs, what: &str) {
    let gpu = run(x, Device::Gpu);
    let cpu = run(x, Device::Cpu);
    assert!(gpu == cpu, "{what}: GPU != CPU");
    let o = oracle(&x.d, &x.q, &x.k, &x.v, &x.al, &x.be, &x.s, Mutant::None);
    assert!(gpu == o, "{what}: GPU != oracle");
}

const SHAPES: [GdrDims; 6] = [
    GdrDims { b: 1, t: 1, hk: 1, hv: 1, dk: 1, dv: 1 },
    GdrDims { b: 2, t: 7, hk: 2, hv: 4, dk: 40, dv: 8 },
    GdrDims { b: 1, t: 33, hk: 2, hv: 2, dk: 32, dv: 5 },
    GdrDims { b: 1, t: 12, hk: 1, hv: 2, dk: 128, dv: 16 },
    GdrDims { b: 1, t: 5, hk: 1, hv: 1, dk: 256, dv: 4 },
    GdrDims { b: 1, t: 3, hk: 2, hv: 6, dk: 100, dv: 9 },
];

#[test]
fn gdr_gpu_eq_cpu_eq_oracle_random() {
    for (n, &d) in SHAPES.iter().enumerate() {
        check_all(&inputs(d, 10 + n as u64), &format!("{d:?}"));
    }
}

#[test]
fn gdr_long_sequence() {
    let d = GdrDims { b: 1, t: 300, hk: 1, hv: 2, dk: 64, dv: 8 };
    check_all(&inputs(d, 77), "T = 300");
}

#[test]
fn gdr_adversarial_inputs() {
    let d = GdrDims { b: 1, t: 24, hk: 2, hv: 4, dk: 40, dv: 6 };
    let sub = f32::from_bits(0x0000_0123);
    let specials = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0, sub, -sub, 1e30, -1e30, 1.0];
    for seed in 0..6u64 {
        let mut x = inputs(d, 100 + seed);
        let mut r = Rng::new(seed);
        let mut poke = |v: &mut Vec<f32>, n: usize| {
            for _ in 0..n {
                let i = (r.next_u32() as usize) % v.len();
                v[i] = specials[(r.next_u32() as usize) % specials.len()];
            }
        };
        match seed {
            0 => poke(&mut x.q, 6),
            1 => poke(&mut x.k, 6),
            2 => poke(&mut x.v, 6),
            3 => poke(&mut x.s, 12),
            // decays: exactly 0, exactly 1, subnormal, exp(g) underflow (g = -200)
            4 => x.al.iter_mut().enumerate().for_each(|(i, a)| *a = [0.0, 1.0, sub, exp_f32(-200.0), *a][i % 5]),
            // beta 0 and 1, huge values
            _ => {
                x.be.iter_mut().enumerate().for_each(|(i, b)| *b = [0.0, 1.0, *b][i % 3]);
                x.v.iter_mut().step_by(7).for_each(|v| *v = 3e38);
            }
        }
        check_all(&x, &format!("adversarial {seed}"));
    }
    // all-NaN state stays NaN, canonical
    let mut x = inputs(d, 9);
    x.s.iter_mut().for_each(|s| *s = f32::NAN);
    let (s, _) = run(&x, Device::Gpu);
    assert!(s.iter().all(|&b| b == 0x7fc0_0000));
    check_all(&x, "NaN state");
}

/// Splits the token axis at `cuts` and chains the calls through the stored state.
fn run_split(x: &Inputs, cuts: &[usize], dev: Device) -> (Vec<u32>, Vec<u32>) {
    let d = x.d;
    assert_eq!(d.b, 1);
    let mut st = arr(&x.s, &[1, d.hv, d.dv, d.dk], dev);
    let mut ys = vec![];
    let mut bounds = vec![0];
    bounds.extend_from_slice(cuts);
    bounds.push(d.t);
    for w in bounds.windows(2) {
        let (a, b) = (w[0], w[1]);
        let n = b - a;
        let sl = |v: &[f32], per: usize| v[a * per..b * per].to_vec();
        let (s1, y) = Array::try_gated_delta_rule(
            &arr(&sl(&x.q, d.hk * d.dk), &[1, n, d.hk, d.dk], dev),
            &arr(&sl(&x.k, d.hk * d.dk), &[1, n, d.hk, d.dk], dev),
            &arr(&sl(&x.v, d.hv * d.dv), &[1, n, d.hv, d.dv], dev),
            &arr(&sl(&x.al, d.hv), &[1, n, d.hv], dev),
            &arr(&sl(&x.be, d.hv), &[1, n, d.hv], dev),
            &st,
        )
        .unwrap();
        rustmlx::eval(&[&s1, &y]).unwrap();
        ys.extend(y.to_bits().unwrap());
        st = s1;
    }
    (st.to_bits().unwrap(), ys)
}

#[test]
fn gdr_chunked_calls_equal_one_call() {
    let d = GdrDims { b: 1, t: 41, hk: 2, hv: 4, dk: 40, dv: 8 };
    let x = inputs(d, 5);
    for dev in [Device::Gpu, Device::Cpu] {
        let one = run(&x, dev);
        for cuts in [vec![1], vec![20], vec![3, 4, 17, 40], (1..41).collect::<Vec<_>>()] {
            assert!(run_split(&x, &cuts, dev) == one, "{dev:?}: split at {cuts:?} differs from one call");
        }
    }
}

#[test]
fn gdr_in_place_decode_equals_copying() {
    let d = GdrDims { b: 1, t: 16, hk: 1, hv: 2, dk: 64, dv: 8 };
    let x = inputs(d, 6);
    let before = rustmlx::alloc::in_place_states();
    let gpu = run_split(&x, &(1..16).collect::<Vec<_>>(), Device::Gpu);
    let donated = rustmlx::alloc::in_place_states() - before;
    assert!(donated >= 10, "decode steps should update the state in place (got {donated} of 15)");
    assert!(gpu == run(&x, Device::Cpu), "in-place decode != one CPU call");
}

#[test]
fn gdr_mutants_are_detected() {
    let mut caught = vec![];
    for &d in &[GdrDims { b: 1, t: 9, hk: 1, hv: 2, dk: 128, dv: 8 }, GdrDims { b: 1, t: 9, hk: 2, hv: 2, dk: 40, dv: 8 }] {
        let x = inputs(d, 3);
        let gpu = run(&x, Device::Gpu);
        for m in [Mutant::ReadChainReversed, Mutant::OutChainReversed, Mutant::ButterflyReversed, Mutant::ReadOneChain, Mutant::UpdateUnfused, Mutant::DecayAfterUpdate] {
            let o = oracle(&d, &x.q, &x.k, &x.v, &x.al, &x.be, &x.s, m);
            assert!(o != gpu, "mutant {m:?} not detected at {d:?}");
            caught.push(format!("{m:?}@dk{}", d.dk));
        }
    }
    eprintln!("delta-rule mutants detected by gdr_mutants_are_detected: {caught:?}");
}

/// 500 single-token steps: GPU state == CPU state at every 50th step and the end, and the
/// numeric drift of the f32 recurrence against an f64 one from the same inputs.
#[test]
fn gdr_long_decode_drift_vs_f64() {
    let d = GdrDims { b: 1, t: 500, hk: 1, hv: 2, dk: 128, dv: 16 };
    let x = inputs(d, 2024);
    let (hv, dv, dk) = (d.hv, d.dv, d.dk);
    let mut sg = arr(&x.s, &[1, hv, dv, dk], Device::Gpu);
    let mut sc = arr(&x.s, &[1, hv, dv, dk], Device::Cpu);
    let mut s64: Vec<f64> = x.s.iter().map(|&v| v as f64).collect();
    let mut report = vec![];
    for t in 0..d.t {
        let one = |v: &[f32], per: usize, dev| v[t * per..(t + 1) * per].to_vec().pipe(|w| (w, dev));
        let step = |st: &Array, dev: Device| {
            let (q, _) = one(&x.q, d.hk * dk, dev);
            let (k, _) = one(&x.k, d.hk * dk, dev);
            let (v, _) = one(&x.v, hv * dv, dev);
            let (a, _) = one(&x.al, hv, dev);
            let (b, _) = one(&x.be, hv, dev);
            Array::try_gated_delta_rule(&arr(&q, &[1, 1, 1, dk], dev), &arr(&k, &[1, 1, 1, dk], dev), &arr(&v, &[1, 1, hv, dv], dev), &arr(&a, &[1, 1, hv], dev), &arr(&b, &[1, 1, hv], dev), st).unwrap()
        };
        let (s1g, yg) = step(&sg, Device::Gpu);
        let (s1c, yc) = step(&sc, Device::Cpu);
        rustmlx::eval(&[&s1g, &yg]).unwrap();
        rustmlx::eval(&[&s1c, &yc]).unwrap();
        assert_eq!(yg.to_bits().unwrap(), yc.to_bits().unwrap(), "step {t}: y");
        // f64 recurrence
        let mut y64 = vec![0.0f64; hv * dv];
        for h in 0..hv {
            let g = t * hv + h;
            let (a, be) = (x.al[g] as f64, x.be[g] as f64);
            let (q, k) = (&x.q[t * dk..(t + 1) * dk], &x.k[t * dk..(t + 1) * dk]);
            for j in 0..dv {
                let row = &mut s64[(h * dv + j) * dk..(h * dv + j + 1) * dk];
                row.iter_mut().for_each(|s| *s *= a);
                let kv: f64 = row.iter().zip(k).map(|(s, &kk)| s * kk as f64).sum();
                let del = (x.v[g * dv + j] as f64 - kv) * be;
                row.iter_mut().zip(k).for_each(|(s, &kk)| *s += kk as f64 * del);
                y64[h * dv + j] = row.iter().zip(q).map(|(s, &qq)| s * qq as f64).sum();
            }
        }
        let step_no = t + 1;
        if step_no % 50 == 0 || step_no == d.t {
            assert_eq!(s1g.to_bits().unwrap(), s1c.to_bits().unwrap(), "step {step_no}: GPU state != CPU state");
        }
        if [1, 100, 250, 500].contains(&step_no) {
            let rel = |a: &[f32], b: &[f64]| {
                let max_ref = b.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                let mean_ref = b.iter().map(|v| v.abs()).sum::<f64>() / b.len() as f64;
                let errs: Vec<f64> = a.iter().zip(b).map(|(&x, &y)| (x as f64 - y).abs()).collect();
                (errs.iter().fold(0.0f64, |m, &e| m.max(e)) / max_ref, errs.iter().sum::<f64>() / errs.len() as f64 / mean_ref)
            };
            let (sm, sa) = rel(&s1g.to_vec().unwrap(), &s64);
            let (ym, ya) = rel(&yg.to_vec().unwrap(), &y64);
            report.push(format!("step {step_no}: S max {sm:.2e} mean {sa:.2e} | y max {ym:.2e} mean {ya:.2e}"));
            assert!(sm < 1e-3 && ym < 1e-3, "drift beyond 1e-3 at step {step_no}: {}", report.last().unwrap());
        }
        sg = s1g;
        sc = s1c;
    }
    eprintln!("f32 recurrence vs f64 (error relative to the reference's max |.| / mean |.|):\n  {}", report.join("\n  "));
}

trait Pipe: Sized {
    fn pipe<R>(self, f: impl FnOnce(Self) -> R) -> R {
        f(self)
    }
}
impl<T> Pipe for T {}

// ---- the layer ---------------------------------------------------------------------------------

const D: usize = 48;
const HK: usize = 2;
const HV: usize = 4;
const DK: usize = 40;
const DV: usize = 8;
const KC: usize = 4;
const EPS: f32 = 1e-6;

fn lcfg() -> LinearAttnConfig {
    LinearAttnConfig { num_k_heads: HK, num_v_heads: HV, k_head_dim: DK, v_head_dim: DV, conv_kernel: KC }
}
const C: usize = 2 * HK * DK + HV * DV;

/// Layer tensors: name -> (values, shape, stored dtype).
fn layer_tensors(r: &mut Rng, prefix: &str, dt: Dtype, norm_f32: bool, out: &mut Vec<(String, Vec<f32>, Vec<usize>, Dtype)>) {
    let mut add = |n: &str, shape: Vec<usize>, lo: f32, hi: f32, ty: Dtype| {
        let len = shape.iter().product();
        out.push((format!("{prefix}.{n}"), (0..len).map(|_| r.uniform(lo, hi)).collect(), shape, ty));
    };
    let s = 1.0 / (D as f32).sqrt();
    add("in_proj_qkv.weight", vec![C, D], -s, s, dt);
    add("in_proj_z.weight", vec![HV * DV, D], -s, s, dt);
    add("in_proj_b.weight", vec![HV, D], -2.0 * s, 2.0 * s, dt);
    add("in_proj_a.weight", vec![HV, D], -4.0 * s, 4.0 * s, dt);
    add("conv1d.weight", vec![C, 1, KC], -0.8, 0.8, dt);
    add("dt_bias", vec![HV], -1.0, 1.0, dt);
    add("A_log", vec![HV], -2.0, 2.5, Dtype::F32);
    add("norm.weight", vec![DV], 0.5, 1.5, if norm_f32 { Dtype::F32 } else { dt });
    add("out_proj.weight", vec![D, HV * DV], -0.3, 0.3, dt);
}

fn store_round(v: &[f32], dt: Dtype) -> Vec<f32> {
    v.iter().map(|&x| dt.load(dt.store(x))).collect()
}

/// The arrays of `tensors` on `dev` (values rounded to their dtype).
fn weights(tensors: &[(String, Vec<f32>, Vec<usize>, Dtype)], dev: Device) -> Weights {
    let mut m = HashMap::new();
    for (n, v, s, dt) in tensors {
        m.insert(n.clone(), arr(v, s, dev).astype(*dt));
    }
    Weights::from_arrays(m)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum LayerMutant {
    None,
    ConvTapsReversed,
    NoL2Norm,
    NoOutputGate,
}

fn neg(x: f32) -> f32 {
    f32::from_bits(x.to_bits() ^ 0x8000_0000)
}
fn silu(x: f32) -> f32 {
    div(x, add(1.0, exp_f32(neg(x))))
}
fn sigmoid(x: f32) -> f32 {
    div(1.0, add(1.0, exp_f32(neg(x))))
}

/// Host oracle of the layer for tokens `h` [T, D] (dt values) after `conv0` ([K-1, C]) and
/// `s0`; returns (output bits [T, D], conv window, state bits).
fn layer_oracle(t: &HashMap<String, (Vec<f32>, Dtype)>, h: &[f32], tt: usize, conv0: &[f32], s0: &[f32], dt: Dtype, m: LayerMutant) -> (Vec<u32>, Vec<f32>, Vec<u32>) {
    let g = |n: &str| -> (Vec<f32>, Dtype) {
        let (v, ty) = &t[&format!("l.{n}")];
        (store_round(v, *ty), *ty)
    };
    let r = |x: f32| dt.load(dt.store(x));
    let lin = |w: &[f32], rows: usize, x: &[f32], k: usize| -> Vec<f32> {
        (0..x.len() / k).flat_map(|tok| (0..rows).map(move |o| (tok, o))).map(|(tok, o)| r(reference::linalg::dot_chain(k, |c| x[tok * k + c], |c| w[o * k + c]))).collect()
    };
    let qkv = lin(&g("in_proj_qkv.weight").0, C, h, D);
    let z = lin(&g("in_proj_z.weight").0, HV * DV, h, D);
    let bl = lin(&g("in_proj_b.weight").0, HV, h, D);
    let al = lin(&g("in_proj_a.weight").0, HV, h, D);
    let cw = g("conv1d.weight").0; // [C, 1, K]
    let mut xp = conv0.to_vec();
    xp.extend(&qkv);
    let mut u = vec![0.0f32; tt * C];
    for tok in 0..tt {
        for ch in 0..C {
            let tap = |j: usize| if m == LayerMutant::ConvTapsReversed { KC - 1 - j } else { j };
            let mut acc = mul(xp[tok * C + ch], cw[ch * KC + tap(0)]);
            for j in 1..KC {
                acc = add(acc, mul(xp[(tok + j) * C + ch], cw[ch * KC + tap(j)]));
            }
            u[tok * C + ch] = r(silu(r(acc)));
        }
    }
    let conv_next = xp[tt * C..].to_vec();
    let l2 = |x: &[f32]| -> Vec<f32> {
        if m == LayerMutant::NoL2Norm {
            return x.to_vec();
        }
        let sq: Vec<f32> = x.iter().map(|&v| mul(v, v)).collect();
        let rr = rsqrt(add(reference::reduce::sum_row_f32(&sq), 1e-6));
        x.iter().map(|&v| mul(v, rr)).collect()
    };
    let (mut q, mut k, mut v) = (vec![], vec![], vec![]);
    for tok in 0..tt {
        let row = &u[tok * C..(tok + 1) * C];
        for hh in 0..HK {
            q.extend(l2(&row[hh * DK..(hh + 1) * DK]).into_iter().map(|x| mul(x, rsqrt(DK as f32))));
            k.extend(l2(&row[HK * DK + hh * DK..HK * DK + (hh + 1) * DK]));
        }
        v.extend(&row[2 * HK * DK..]);
    }
    let dtb = g("dt_bias").0;
    let a_log = g("A_log").0;
    let beta: Vec<f32> = bl.iter().map(|&b| r(sigmoid(b))).collect();
    let alpha: Vec<f32> = al
        .iter()
        .enumerate()
        .map(|(i, &a)| {
            let x = add(a, dtb[i % HV]);
            let sp = if x > 20.0 { x } else { log_f32(add(1.0, exp_f32(x))) };
            exp_f32(mul(neg(exp_f32(a_log[i % HV])), sp))
        })
        .collect();
    let d = GdrDims { b: 1, t: tt, hk: HK, hv: HV, dk: DK, dv: DV };
    let (s1, y) = oracle(&d, &q, &k, &v, &alpha, &beta, s0, Mutant::None);
    let (nw, nty) = g("norm.weight");
    let mut gated = vec![0.0f32; tt * HV * DV];
    for row in 0..tt * HV {
        let o: Vec<f32> = y[row * DV..(row + 1) * DV].iter().map(|&b| r(f32::from_bits(b))).collect();
        let n: Vec<f32> = reference::norm::rms_norm_row(&o, &[1.0; DV], EPS).into_iter().map(r).collect();
        for j in 0..DV {
            let mm = if nty == Dtype::F32 { mul(n[j], nw[j]) } else { r(mul(n[j], nw[j])) };
            let zz = z[row * DV + j];
            gated[row * DV + j] = if m == LayerMutant::NoOutputGate { r(mm) } else { r(mul(mm, silu(zz))) };
        }
    }
    let out = lin(&g("out_proj.weight").0, D, &gated, HV * DV);
    (out.iter().map(|&x| dt.store(x)).collect(), conv_next, s1)
}

#[test]
fn layer_gpu_eq_cpu_eq_oracle_and_mutants() {
    for (dt, norm_f32) in [(Dtype::BF16, true), (Dtype::BF16, false), (Dtype::F32, true), (Dtype::F16, false)] {
        let mut r = Rng::new(42);
        let mut ts = vec![];
        layer_tensors(&mut r, "l", dt, norm_f32, &mut ts);
        let host: HashMap<String, (Vec<f32>, Dtype)> = ts.iter().map(|(n, v, _, ty)| (n.clone(), (v.clone(), *ty))).collect();
        let (t1, t2) = (9usize, 4usize);
        let h: Vec<f32> = store_round(&(0..(t1 + t2) * D).map(|_| r.uniform(-2.0, 2.0)).collect::<Vec<_>>(), dt);
        let mut outs = vec![];
        for dev in [Device::Gpu, Device::Cpu] {
            let w = weights(&ts, dev);
            let layer = GatedDeltaNet::load(&w, "l", &lcfg(), EPS, None).unwrap();
            let x1 = arr(&h[..t1 * D], &[1, t1, D], dev).astype(dt);
            let (y1, st1) = layer.forward(&x1, None).unwrap();
            let x2 = arr(&h[t1 * D..], &[1, t2, D], dev).astype(dt);
            let (y2, st2) = layer.forward(&x2, Some(&st1)).unwrap();
            outs.push((y1.to_bits().unwrap(), y2.to_bits().unwrap(), st2.conv.to_bits().unwrap(), st2.s.to_bits().unwrap()));
        }
        assert!(outs[0] == outs[1], "{dt:?}: layer GPU != CPU");
        // the oracle: first call from zero, second from the first's state
        let (o1, c1, s1) = layer_oracle(&host, &h[..t1 * D], t1, &vec![0.0; (KC - 1) * C], &vec![0.0; HV * DV * DK], dt, LayerMutant::None);
        let s1f: Vec<f32> = s1.iter().map(|&b| f32::from_bits(b)).collect();
        let (o2, c2, s2) = layer_oracle(&host, &h[t1 * D..], t2, &c1, &s1f, dt, LayerMutant::None);
        assert!(outs[0].0 == o1, "{dt:?}: first call != oracle");
        assert!(outs[0].1 == o2, "{dt:?}: second call != oracle");
        assert_eq!(outs[0].2, c2.iter().map(|&x| dt.store(x)).collect::<Vec<_>>(), "{dt:?}: conv window");
        assert!(outs[0].3 == s2, "{dt:?}: state != oracle");
        for m in [LayerMutant::ConvTapsReversed, LayerMutant::NoL2Norm, LayerMutant::NoOutputGate] {
            let (om, _, _) = layer_oracle(&host, &h[..t1 * D], t1, &vec![0.0; (KC - 1) * C], &vec![0.0; HV * DV * DK], dt, m);
            assert!(om != o1, "{dt:?}: layer mutant {m:?} not detected");
        }
    }
}

// ---- the hybrid model -----------------------------------------------------------------------------

const V: usize = 96;
const H: usize = 4;
const HKV: usize = 2;
const HD: usize = 64; // a q8/q4 KV cache quantises groups of 64
const I: usize = 64;
const THETA: f64 = 1e7;

fn kinds_json(kinds: &[bool]) -> String {
    let v: Vec<&str> = kinds.iter().map(|&lin| if lin { "\"linear_attention\"" } else { "\"full_attention\"" }).collect();
    format!("[{}]", v.join(","))
}

/// A synthetic Qwen3.5 checkpoint (`model.language_model.*`, plus vision and MTP tensors that
/// must be ignored); `kinds[i]` = layer i is linear. bf16, tied embeddings.
fn synth_model(kinds: &[bool], seed: u64, tag: &str) -> PathBuf {
    let mut r = Rng::new(seed);
    let dt = Dtype::BF16;
    let mut ts: Vec<(String, Vec<f32>, Vec<usize>, Dtype)> = vec![];
    let add = |ts: &mut Vec<_>, r: &mut Rng, n: String, shape: Vec<usize>, sc: f32, ty: Dtype| {
        let len: usize = shape.iter().product();
        ts.push((n, (0..len).map(|_| r.uniform(-sc, sc)).collect::<Vec<f32>>(), shape, ty));
    };
    let p = "model.language_model";
    add(&mut ts, &mut r, format!("{p}.embed_tokens.weight"), vec![V, D], 1.0, dt);
    for (i, &lin) in kinds.iter().enumerate() {
        let l = format!("{p}.layers.{i}");
        if lin {
            layer_tensors(&mut r, &format!("{l}.linear_attn"), dt, true, &mut ts);
        } else {
            let s = 1.0 / (D as f32).sqrt();
            add(&mut ts, &mut r, format!("{l}.self_attn.q_proj.weight"), vec![H * HD * 2, D], s, dt);
            add(&mut ts, &mut r, format!("{l}.self_attn.k_proj.weight"), vec![HKV * HD, D], s, dt);
            add(&mut ts, &mut r, format!("{l}.self_attn.v_proj.weight"), vec![HKV * HD, D], s, dt);
            add(&mut ts, &mut r, format!("{l}.self_attn.o_proj.weight"), vec![D, H * HD], 1.0 / (H as f32 * HD as f32).sqrt(), dt);
            add(&mut ts, &mut r, format!("{l}.self_attn.q_norm.weight"), vec![HD], 0.3, dt);
            add(&mut ts, &mut r, format!("{l}.self_attn.k_norm.weight"), vec![HD], 0.3, dt);
        }
        let s = 1.0 / (D as f32).sqrt();
        add(&mut ts, &mut r, format!("{l}.mlp.gate_proj.weight"), vec![I, D], s, dt);
        add(&mut ts, &mut r, format!("{l}.mlp.up_proj.weight"), vec![I, D], s, dt);
        add(&mut ts, &mut r, format!("{l}.mlp.down_proj.weight"), vec![D, I], 1.0 / (I as f32).sqrt(), dt);
        add(&mut ts, &mut r, format!("{l}.input_layernorm.weight"), vec![D], 0.3, dt);
        add(&mut ts, &mut r, format!("{l}.post_attention_layernorm.weight"), vec![D], 0.3, dt);
    }
    add(&mut ts, &mut r, format!("{p}.norm.weight"), vec![D], 0.3, dt);
    add(&mut ts, &mut r, "model.visual.patch_embed.proj.weight".into(), vec![8, 8], 1.0, dt);
    add(&mut ts, &mut r, "mtp.fc.weight".into(), vec![D, 2 * D], 1.0, dt);
    let dir = std::env::temp_dir().join(format!("rustmlx-qwen35-{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cfg = format!(
        r#"{{"architectures":["Qwen3_5ForConditionalGeneration"],"model_type":"qwen3_5","tie_word_embeddings":true,
        "text_config":{{"model_type":"qwen3_5_text","hidden_size":{D},"num_hidden_layers":{},"num_attention_heads":{H},
        "num_key_value_heads":{HKV},"head_dim":{HD},"intermediate_size":{I},"vocab_size":{V},"rms_norm_eps":1e-06,
        "attn_output_gate":true,"full_attention_interval":4,"layer_types":{},"linear_conv_kernel_dim":{KC},
        "linear_key_head_dim":{DK},"linear_num_key_heads":{HK},"linear_num_value_heads":{HV},"linear_value_head_dim":{DV},
        "tie_word_embeddings":true,"rope_parameters":{{"rope_type":"default","rope_theta":{THETA},"partial_rotary_factor":0.5,
        "mrope_interleaved":true,"mrope_section":[2,1,1]}}}},"vision_config":{{"depth":1}}}}"#,
        kinds.len(),
        kinds_json(kinds)
    );
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    let arrays: Vec<(String, Array)> = ts.iter().map(|(n, v, s, ty)| (n.clone(), arr(v, s, Device::Gpu).astype(*ty))).collect();
    let refs: Vec<(&str, &Array)> = arrays.iter().map(|(n, a)| (n.as_str(), a)).collect();
    rustmlx::safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
    dir
}

const HYBRID: [bool; 8] = [true, true, true, false, true, true, true, false];

fn tokens(n: usize, seed: u64) -> Vec<u32> {
    let mut r = Rng::new(seed);
    (0..n).map(|_| r.next_u32() % V as u32).collect()
}

fn all_logits(m: &LlamaModel, toks: &[u32]) -> Vec<u32> {
    m.forward(toks, &mut m.new_cache(), false).unwrap().to_bits().unwrap()
}

#[test]
fn pure_linear_model_gpu_eq_cpu() {
    let dir = synth_model(&[true; 4], 1, "pure");
    let toks = tokens(23, 1);
    let g = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let c = LlamaModel::load(&dir, Device::Cpu).unwrap();
    let lg = all_logits(&g, &toks);
    assert!(lg == all_logits(&c, &toks), "pure linear stack: GPU != CPU logits");
    assert!(lg.iter().all(|&b| Dtype::BF16.load(b).is_finite()));
}

#[test]
fn hybrid_3_to_1_model_gpu_eq_cpu() {
    let dir = synth_model(&HYBRID, 2, "hybrid");
    let toks = tokens(29, 2);
    let g = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let c = LlamaModel::load(&dir, Device::Cpu).unwrap();
    assert!(all_logits(&g, &toks) == all_logits(&c, &toks), "hybrid 3:1: GPU != CPU logits");
}

/// Snapshot of everything a cache carries for the linear layers: (conv bits, S bits) per layer.
fn linear_states(m: &LlamaModel, cache: &rustmlx::nn::KvCache) -> Vec<(Vec<u32>, Vec<u32>)> {
    (0..m.layers.len()).filter_map(|i| cache.linear_state(i)).map(|s| (s.conv.to_bits().unwrap(), s.s.to_bits().unwrap())).collect()
}

#[test]
fn chunk_boundaries_and_decode_equal_one_call() {
    let dir = synth_model(&HYBRID, 3, "chunks");
    let toks = tokens(37, 3);
    for dev in [Device::Gpu, Device::Cpu] {
        let m = LlamaModel::load(&dir, dev).unwrap();
        let mut c0 = m.new_cache();
        let one = m.forward(&toks, &mut c0, false).unwrap().to_bits().unwrap();
        let st0 = linear_states(&m, &c0);
        assert_eq!(st0.len(), 6);
        let decode: Vec<usize> = (1..37).collect();
        for cuts in [vec![1], vec![18], vec![2, 3, 16, 36], decode] {
            let mut c = m.new_cache();
            let mut got = vec![];
            let mut bounds = vec![0];
            bounds.extend(&cuts);
            bounds.push(toks.len());
            for w in bounds.windows(2) {
                got.extend(m.forward(&toks[w[0]..w[1]], &mut c, false).unwrap().to_bits().unwrap());
            }
            assert!(got == one, "{dev:?}: logits split at {cuts:?} != one call");
            assert!(linear_states(&m, &c) == st0, "{dev:?}: final conv/S states split at {cuts:?} != one call");
        }
    }
}

#[test]
fn long_decode_500_states_gpu_eq_cpu() {
    let dir = synth_model(&HYBRID, 4, "long");
    let toks = tokens(505, 4);
    let g = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let c = LlamaModel::load(&dir, Device::Cpu).unwrap();
    let (mut cg, mut cc) = (g.new_cache(), c.new_cache());
    let (lg, lc) = (g.forward(&toks[..5], &mut cg, true).unwrap(), c.forward(&toks[..5], &mut cc, true).unwrap());
    assert_eq!(lg.to_bits().unwrap(), lc.to_bits().unwrap());
    for step in 1..=500 {
        let t = &toks[4 + step..5 + step];
        let (lg, lc) = (g.forward(t, &mut cg, true).unwrap(), c.forward(t, &mut cc, true).unwrap());
        assert_eq!(lg.to_bits().unwrap(), lc.to_bits().unwrap(), "decode step {step}: logits");
        if step % 50 == 0 {
            assert!(linear_states(&g, &cg) == linear_states(&c, &cc), "decode step {step}: conv/S states GPU != CPU");
        }
    }
}

/// The full-attention layer by hand (gate, zero-centred norms, partial RoPE) with the
/// linear layers from the model itself (checked against the oracle above): logits [T, V].
fn hand_forward(m: &LlamaModel, w: &Weights, toks: &[u32], gate: bool, rotary: usize) -> Vec<u32> {
    let dev = m.device;
    let t = toks.len();
    let p = "model.language_model";
    let get = |n: &str| w.get(n).unwrap();
    let zc = |x: &Array, n: &str| {
        let w1 = &get(n).astype(Dtype::F32) + &Array::scalar(1.0, dev).unwrap();
        x.astype(Dtype::F32).rms_norm(&w1, EPS).astype(Dtype::BF16)
    };
    let lin = |n: &str, x: &Array| x.matmul(&get(&format!("{n}.weight")).t());
    let emb = get(&format!("{p}.embed_tokens.weight"));
    let mut x = emb.take_rows(&Array::from_indices(toks, &[t], dev).unwrap()).reshape(&[1, t, D]);
    let (cos, sin) = rustmlx::rope_tables(0, t, rotary, THETA, 1.0, dev).unwrap();
    for (i, layer) in m.layers.iter().enumerate() {
        let l = format!("{p}.layers.{i}");
        let h = zc(&x, &format!("{l}.input_layernorm.weight"));
        let y = match &layer.mixer {
            rustmlx::nn::Mixer::Linear(la) => la.forward(&h, None).unwrap().0,
            rustmlx::nn::Mixer::Attention(_) => {
                let qg = lin(&format!("{l}.self_attn.q_proj"), &h).reshape(&[1, t, H, 2 * HD]);
                let q = zc(&qg.slice(-1, 0, HD), &format!("{l}.self_attn.q_norm.weight")).transpose(&[0, 2, 1, 3]).rope(&cos, &sin, false);
                let gt = qg.slice(-1, HD, 2 * HD).reshape(&[1, t, H * HD]);
                let k = zc(&lin(&format!("{l}.self_attn.k_proj"), &h).reshape(&[1, t, HKV, HD]), &format!("{l}.self_attn.k_norm.weight")).transpose(&[0, 2, 1, 3]).rope(&cos, &sin, false);
                let v = lin(&format!("{l}.self_attn.v_proj"), &h).reshape(&[1, t, HKV, HD]).transpose(&[0, 2, 1, 3]);
                let o = Array::attention(&q, &k, &v, 1.0 / (HD as f32).sqrt(), AttnMask::Causal { offset: 0, window: 0 }).transpose(&[0, 2, 1, 3]).reshape(&[1, t, H * HD]);
                let o = if gate { &o * &rustmlx::linear::sigmoid_f32(&gt.astype(Dtype::F32)).unwrap().astype(Dtype::BF16) } else { o };
                lin(&format!("{l}.self_attn.o_proj"), &o)
            }
        };
        x = &x + &y;
        let h = zc(&x, &format!("{l}.post_attention_layernorm.weight"));
        let s = Array::swiglu(&lin(&format!("{l}.mlp.gate_proj"), &h), &lin(&format!("{l}.mlp.up_proj"), &h));
        x = &x + &lin(&format!("{l}.mlp.down_proj"), &s);
    }
    let x = zc(&x, &format!("{p}.norm.weight")).reshape(&[t, D]);
    x.matmul(&emb.t()).to_bits().unwrap()
}

#[test]
fn hybrid_model_equals_hand_forward_and_attention_mutants() {
    let dir = synth_model(&HYBRID, 5, "hand");
    let toks = tokens(17, 5);
    for dev in [Device::Gpu, Device::Cpu] {
        let m = LlamaModel::load(&dir, dev).unwrap();
        let w = Weights::open_dir(&dir, dev).unwrap();
        let got = all_logits(&m, &toks);
        assert!(got == hand_forward(&m, &w, &toks, true, HD / 2), "{dev:?}: model != hand forward");
        assert!(got != hand_forward(&m, &w, &toks, false, HD / 2), "{dev:?}: attention gate omitted not detected");
        assert!(got != hand_forward(&m, &w, &toks, true, HD), "{dev:?}: full instead of partial RoPE not detected");
    }
}

/// A chunked forward is atomic for the recurrent states too: a failure in the last chunk leaves
/// the length, the KV rows and every conv/S state exactly as before the call, and a retry equals
/// a fresh run bit for bit (logits, states, the next step).
#[test]
fn failed_chunked_forward_restores_linear_states() {
    use rustmlx::nn::KvCacheConfig;
    let dir = synth_model(&HYBRID, 7, "atomic");
    let cfgs = [
        KvCacheConfig { prefill_chunk: Some(4), ..Default::default() },
        KvCacheConfig { window: Some(8), sinks: 2, prefill_chunk: Some(4), ..Default::default() },
    ];
    let (prefix, good) = (tokens(9, 7), tokens(15, 8));
    let mut bad = good.clone();
    bad[14] = V as u32; // out of range: refused while building the last chunk
    for dev in [Device::Gpu, Device::Cpu] {
        let m = LlamaModel::load(&dir, dev).unwrap();
        for cfg in cfgs {
            let mut fresh = m.new_cache_with(cfg).unwrap();
            m.forward(&prefix, &mut fresh, true).unwrap().eval().unwrap();
            let want = m.forward(&good, &mut fresh, false).unwrap().to_bits().unwrap();
            let want_states = linear_states(&m, &fresh);
            let want_next = m.forward(&[3], &mut fresh, true).unwrap().to_bits().unwrap();

            let mut cache = m.new_cache_with(cfg).unwrap();
            m.forward(&prefix, &mut cache, true).unwrap().eval().unwrap();
            let before = linear_states(&m, &cache);
            assert!(m.forward(&bad, &mut cache, false).is_err());
            assert_eq!(cache.len(), prefix.len(), "{dev:?} {cfg:?}: length advanced");
            assert!(linear_states(&m, &cache) == before, "{dev:?} {cfg:?}: conv/S states changed by a failed call");
            let got = m.forward(&good, &mut cache, false).unwrap().to_bits().unwrap();
            assert!(got == want, "{dev:?} {cfg:?}: retry logits != fresh run");
            assert!(linear_states(&m, &cache) == want_states, "{dev:?} {cfg:?}: retry states != fresh run");
            assert!(m.forward(&[3], &mut cache, true).unwrap().to_bits().unwrap() == want_next, "{dev:?} {cfg:?}: next step");
        }
    }
}

/// KV cache modes apply to the full-attention layers only; the linear layers keep their
/// constant-size states. A window (with sinks) and a q8 cache on a hybrid: GPU == CPU, and one
/// call == chunks == token-by-token decode in each mode.
#[test]
fn kv_modes_on_hybrid_models() {
    use rustmlx::nn::KvCacheConfig;
    let dir = synth_model(&HYBRID, 8, "modes");
    let toks = tokens(26, 9);
    let cfgs = [
        KvCacheConfig { window: Some(8), sinks: 2, prefill_chunk: Some(5), ..Default::default() },
        KvCacheConfig { quant: Some(rustmlx::kvcache::KvQuant::Q8), ..Default::default() },
        KvCacheConfig { window: Some(6), sinks: 1, quant: Some(rustmlx::kvcache::KvQuant::Q8), prefill_chunk: Some(3) },
    ];
    for cfg in cfgs {
        let mut per_dev = vec![];
        for dev in [Device::Gpu, Device::Cpu] {
            let m = LlamaModel::load(&dir, dev).unwrap();
            let mut c = m.new_cache_with(cfg).unwrap();
            let one = m.forward(&toks, &mut c, false).unwrap().to_bits().unwrap();
            let st = linear_states(&m, &c);
            let mut d = m.new_cache_with(cfg).unwrap();
            let mut steps = vec![];
            for t in &toks {
                steps.extend(m.forward(&[*t], &mut d, false).unwrap().to_bits().unwrap());
            }
            assert!(steps == one, "{dev:?} {cfg:?}: decode != one call");
            assert!(linear_states(&m, &d) == st, "{dev:?} {cfg:?}: decode states != one call");
            per_dev.push((one, st));
        }
        assert!(per_dev[0] == per_dev[1], "{cfg:?}: GPU != CPU");
    }
}

/// `kv_estimate` counts KV rows for the attention layers only, plus the linear states.
#[test]
fn kv_estimate_counts_linear_states() {
    let dir = synth_model(&HYBRID, 10, "estimate");
    let m = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let mut cache = m.new_cache();
    m.forward(&tokens(20, 1), &mut cache, true).unwrap().eval().unwrap();
    let est = m.kv_estimate(20, 20, &Default::default(), rustmlx::kvcache::KvUse::PromptThenDecode);
    // each state buffer is page-rounded in the estimate (as allocated); `bytes()` is exact
    let page = |b: usize| b.div_ceil(16 << 10) * (16 << 10);
    let exact = 6 * ((KC - 1) * C * 2 + HV * DV * DK * 4);
    let states = 6 * (page((KC - 1) * C * 2) + page(HV * DV * DK * 4 + HV * DV * 4));
    assert_eq!(cache.bytes() + states - exact, est.bytes, "stored bytes != estimate");
    let dims = rustmlx::kvcache::KvDims { layers: 2, heads: H, kv_heads: HKV, head_dim: HD, dt: Dtype::BF16, device: rustmlx::Device::Gpu };
    let attn_only = rustmlx::kvcache::estimate(&dims, 20, 20, &Default::default(), rustmlx::kvcache::KvUse::PromptThenDecode);
    assert_eq!(est.bytes, attn_only.bytes + states);
    assert!(est.peak_bytes >= est.bytes + attn_only.growth_bytes);
}

/// An mlx-lm conversion stores conv weights as [C, K, 1] and the zero-centred norms already
/// shifted by 1 (rounded to bf16): it loads with the norms applied as stored, and agrees with
/// the HF layout up to that bf16 rounding of 1 + w.
#[test]
fn mlx_converted_layout_loads() {
    let dir = synth_model(&HYBRID, 6, "mlx-src");
    let w = Weights::open_dir(&dir, Device::Gpu).unwrap();
    let out = std::env::temp_dir().join(format!("rustmlx-qwen35-{}-mlx", std::process::id()));
    std::fs::create_dir_all(&out).unwrap();
    std::fs::copy(dir.join("config.json"), out.join("config.json")).unwrap();
    let names: Vec<String> = w.names().map(str::to_string).collect();
    let mut arrays = vec![];
    for n in &names {
        let a = w.get(n).unwrap();
        let zc = ["input_layernorm.weight", "post_attention_layernorm.weight", "q_norm.weight", "k_norm.weight"].iter().any(|s| n.ends_with(s)) || n == "model.language_model.norm.weight";
        let a = if n.ends_with("conv1d.weight") {
            a.reshape(&[C, KC]).reshape(&[C, KC, 1])
        } else if zc {
            (&a.astype(Dtype::F32) + &Array::scalar(1.0, Device::Gpu).unwrap()).astype(Dtype::BF16)
        } else {
            a
        };
        arrays.push((n.clone(), a));
    }
    let refs: Vec<(&str, &Array)> = arrays.iter().map(|(n, a)| (n.as_str(), a)).collect();
    rustmlx::safetensors::save(out.join("model.safetensors"), &refs, &[("format", "mlx")]).unwrap();
    let toks = tokens(13, 6);
    let logits = |d: &PathBuf| {
        let m = LlamaModel::load(d, Device::Gpu).unwrap();
        m.forward(&toks, &mut m.new_cache(), false).unwrap().to_vec().unwrap()
    };
    let (hf, mlx) = (logits(&dir), logits(&out));
    for (r, (a, b)) in hf.chunks(V).zip(mlx.chunks(V)).enumerate() {
        let max = a.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let gap = a.iter().zip(b).fold(0.0f32, |m, (x, y)| m.max((x - y).abs()));
        assert!(gap <= 0.1 * max, "row {r}: gap {gap} vs row max {max}");
    }
}

#[test]
fn unsupported_hybrids_are_refused() {
    let base = |mt: &str, kinds: &str, extra: &str| {
        format!(
            r#"{{"text_config":{{"model_type":"{mt}","hidden_size":8,"num_hidden_layers":2,"num_attention_heads":2,"head_dim":4,
            "intermediate_size":8,"vocab_size":8,"rms_norm_eps":1e-6,"rope_parameters":{{"rope_type":"default","rope_theta":1e4,"partial_rotary_factor":0.5}},
            "layer_types":{kinds},"linear_conv_kernel_dim":4,"linear_key_head_dim":4,"linear_num_key_heads":1,"linear_num_value_heads":1,"linear_value_head_dim":4{extra}}}}}"#
        )
    };
    let parse = |s: String| rustmlx::nn::Config::from_json(&rustmlx::json::parse_bytes(s.as_bytes()).unwrap());
    assert!(parse(base("qwen3_5_text", r#"["linear_attention","full_attention"]"#, "")).unwrap().hybrid.is_some());
    // transformers v5 writes layer_types for plain models too: not a hybrid
    let dense = base("qwen3", r#"["full_attention","full_attention"]"#, "");
    assert!(parse(dense.replace(r#","partial_rotary_factor":0.5"#, "")).unwrap().hybrid.is_none());
    // and a dense model's partial RoPE is refused, never silently rotated over the full head
    assert!(matches!(parse(dense), Err(rustmlx::Error::Unsupported(m)) if m.contains("partial RoPE")));
    for (mt, kinds, extra) in [
        ("qwen3_5_moe_text", r#"["linear_attention","full_attention"]"#, r#","num_experts":4,"num_experts_per_tok":2"#),
        ("qwen3_next", r#"["linear_attention","full_attention"]"#, ""),
        ("qwen3", r#"["linear_attention","full_attention"]"#, ""),
        ("qwen3_5_text", r#"["linear_attention","sliding_attention"]"#, ""),
        ("qwen3_5_text", r#"["linear_attention"]"#, ""),
        ("qwen3_5_text", r#"["linear_attention","full_attention"]"#, r#","num_experts":4,"num_experts_per_tok":2"#),
    ] {
        assert!(parse(base(mt, kinds, extra)).is_err(), "{mt} {kinds} {extra} should be refused");
    }
}

#[test]
fn gradient_through_the_recurrence_is_refused() {
    let x = inputs(GdrDims { b: 1, t: 2, hk: 1, hv: 1, dk: 4, dv: 2 }, 1);
    let q = arr(&x.q, &[1, 2, 1, 4], Device::Cpu);
    let f = |q: &[Array]| -> rustmlx::Result<Array> {
        let (_, y) = Array::try_gated_delta_rule(&q[0], &arr(&x.k, &[1, 2, 1, 4], Device::Cpu), &arr(&x.v, &[1, 2, 1, 2], Device::Cpu), &arr(&x.al, &[1, 2, 1], Device::Cpu), &arr(&x.be, &[1, 2, 1], Device::Cpu), &arr(&x.s, &[1, 1, 2, 4], Device::Cpu))?;
        y.try_sum_axes(&[0, 1, 2, 3], false)
    };
    assert!(matches!(rustmlx::grad::grad(f, &[q]), Err(rustmlx::Error::Unsupported(_))));
}

// ---- real checkpoints (ignored; RUSTMLX_QWEN35_DIR) ------------------------------------------------

#[test]
#[ignore]
fn qwen35_real_gpu_eq_cpu() {
    let dir = std::env::var("RUSTMLX_QWEN35_DIR").expect("RUSTMLX_QWEN35_DIR");
    let tok = rustmlx::tokenizer::Tokenizer::from_file(PathBuf::from(&dir).join("tokenizer.json")).unwrap();
    let ids = tok.encode("<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n", false).unwrap();
    let g = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let c = LlamaModel::load(&dir, Device::Cpu).unwrap();
    let (mut cg, mut cc) = (g.new_cache(), c.new_cache());
    let lg = g.forward(&ids, &mut cg, false).unwrap().to_bits().unwrap();
    let lc = c.forward(&ids, &mut cc, false).unwrap().to_bits().unwrap();
    assert!(lg == lc, "prefill logits GPU != CPU");
    // a few greedy decode steps on both streams
    let mut tok_id = argmax(&lg[lg.len() - g.config.vocab_size..]);
    for _ in 0..8 {
        let a = g.forward(&[tok_id], &mut cg, true).unwrap().to_bits().unwrap();
        let b = c.forward(&[tok_id], &mut cc, true).unwrap().to_bits().unwrap();
        assert!(a == b, "decode logits GPU != CPU");
        tok_id = argmax(&a);
    }
    assert!(linear_states(&g, &cg) == linear_states(&c, &cc), "final linear states GPU != CPU");
}

fn argmax(bits: &[u32]) -> u32 {
    let v: Vec<f32> = bits.iter().map(|&b| Dtype::BF16.load(b)).collect(); // the checkpoint is bf16
    (0..v.len()).max_by(|&a, &b| v[a].partial_cmp(&v[b]).unwrap_or(std::cmp::Ordering::Equal).then(b.cmp(&a))).unwrap() as u32
}

/// One run's observables as labelled segments, in a fixed order: the prompt logits (one segment
/// per row), each greedy decode step's logits, every linear layer's final conv and S state, and
/// every attention layer's visible K and V rows (packed Q8 words when quantised) per KV head and
/// position. "Visible" is the keys the last processed token attended: `layout.visible(len - 1)`
/// (every row the next step can read, plus the one leaving the window).
type Segments = Vec<(String, Vec<u32>)>;

/// Feeds `ids` (chunked as `cfg` says), then `steps` single-token decode steps: greedy from this
/// run's own logits, or the given tokens (so a second device follows the first one's path even
/// after a mismatch). Returns the observables and the tokens fed in decode.
fn real_run(m: &LlamaModel, cfg: rustmlx::nn::KvCacheConfig, ids: &[u32], steps: usize, forced: Option<&[u32]>) -> (Segments, Vec<u32>) {
    let v = m.config.vocab_size;
    let mut cache = m.new_cache_with(cfg).unwrap();
    let prompt = m.forward(ids, &mut cache, false).unwrap().to_bits().unwrap();
    let mut seg: Segments = prompt.chunks(v).enumerate().map(|(r, row)| (format!("prompt logits row {r}"), row.to_vec())).collect();
    let mut next = argmax(&prompt[prompt.len() - v..]);
    let mut fed = vec![];
    for s in 0..steps {
        let t = forced.map_or(next, |f| f[s]);
        fed.push(t);
        let lg = m.forward(&[t], &mut cache, true).unwrap().to_bits().unwrap();
        next = argmax(&lg);
        seg.push((format!("decode step {s} logits"), lg));
    }
    seg.extend(cache_segments(m, &cache));
    (seg, fed)
}

/// The cache part of [`Segments`]: conv/S per linear layer, visible K/V rows per attention layer.
fn cache_segments(m: &LlamaModel, cache: &rustmlx::nn::KvCache) -> Segments {
    let mut seg = vec![];
    for i in 0..m.layers.len() {
        if let Some(s) = cache.linear_state(i) {
            seg.push((format!("layer {i} conv state"), s.conv.to_bits().unwrap()));
            seg.push((format!("layer {i} S state"), s.s.to_bits().unwrap()));
        }
    }
    let lay = cache.config().layout();
    let vis = lay.visible(cache.len() - 1);
    for i in 0..m.layers.len() {
        let Some((k, v)) = cache.stores(i) else { continue };
        for (name, st) in [("K", k), ("V", v)] {
            let (hkv, rows, e) = (st.shape()[1], st.shape()[2], st.shape()[3]);
            let bits = st.to_bits().unwrap();
            for h in 0..hkv {
                for l in 0..vis.n {
                    let p = vis.pos(l);
                    let at = (h * rows + lay.row(p)) * e;
                    seg.push((format!("layer {i} {name} head {h} position {p}"), bits[at..at + e].to_vec()));
                }
            }
        }
    }
    seg
}

/// The first difference between two runs' observables, or `None` when bit-identical.
fn first_mismatch(a: &Segments, b: &Segments) -> Option<String> {
    if a.len() != b.len() {
        return Some(format!("{} vs {} segments", a.len(), b.len()));
    }
    for ((la, xa), (lb, xb)) in a.iter().zip(b) {
        if la != lb || xa.len() != xb.len() {
            return Some(format!("layout: {la} ({}) vs {lb} ({})", xa.len(), xb.len()));
        }
        if let Some(e) = (0..xa.len()).find(|&e| xa[e] != xb[e]) {
            return Some(format!("{la}, element {e}: {:#010x} vs {:#010x}", xa[e], xb[e]));
        }
    }
    None
}

/// The contract on real weights in every KV mode (Qwen3.5-0.8B: 18 gated-delta-rule layers and 6
/// full-attention layers). One chat prompt of 51 tokens and 8 greedy decode steps, in full,
/// window 32 + 4 sinks, Q8 and Q8 + window 32 + 4 sinks, each unchunked and with
/// `prefill_chunk` 16 (in window mode the ring is then W + chunk = 48 rows: the run wraps it and
/// evicts visible rows; every chunk after the first takes the rollback checkpoint of the states
/// and ring rows):
/// - GPU == CPU: prompt logits, each decode step's logits, every final conv/S state, every
///   attention layer's visible K/V rows (packed words for Q8);
/// - GPU: chunked == unchunked (the same observables, rows compared by position);
/// - GPU: the cached decode == one fresh prefill of the prompt plus the decoded tokens (its logits
///   rows, final states and rows). An identity in every mode: window visibility is per query
///   position, and Q8 prefill attends the quantised rows as decode does (FP_CONTRACT, "KV cache
///   modes").
///
/// The CPU runs go in parallel threads (the CPU stream is single-threaded). Each mode's result is
/// printed (`--nocapture`) before the final assert.
#[test]
#[ignore]
fn qwen35_real_kv_modes_gpu_eq_cpu() {
    use rustmlx::kvcache::KvQuant;
    use rustmlx::nn::KvCacheConfig;
    const STEPS: usize = 8;
    let dir = std::env::var("RUSTMLX_QWEN35_DIR").expect("RUSTMLX_QWEN35_DIR");
    let tok = rustmlx::tokenizer::Tokenizer::from_file(PathBuf::from(&dir).join("tokenizer.json")).unwrap();
    let text = "<|im_start|>user\nA farmer has three fields. The first grows wheat, the second barley and the third \
                oats. Each year he rotates the crops by one field. Which crop grows in the second field after \
                two years, and why?<|im_end|>\n<|im_start|>assistant\n";
    let ids = tok.encode(text, false).unwrap();
    let q8 = Some(KvQuant::Q8);
    let win = KvCacheConfig { window: Some(32), sinks: 4, ..Default::default() };
    let bases = [
        ("full", KvCacheConfig::default()),
        ("window 32 + 4 sinks", win),
        ("q8", KvCacheConfig { quant: q8, ..Default::default() }),
        ("q8 + window 32 + 4 sinks", KvCacheConfig { quant: q8, ..win }),
    ];
    let modes: Vec<(String, KvCacheConfig)> =
        bases.iter().flat_map(|&(n, c)| [(n.to_string(), c), (format!("{n}, chunk 16"), KvCacheConfig { prefill_chunk: Some(16), ..c })]).collect();
    println!("prompt {} tokens, {STEPS} decode steps", ids.len());
    // the window must evict, and with chunk 16 the 48-row ring must wrap (4 sinks stay fixed)
    assert!(ids.len() > 4 + 32 && ids.len() + STEPS - 4 > 32 + 16, "prompt too short to evict and wrap the ring");

    let t0 = std::time::Instant::now();
    let g = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let v = g.config.vocab_size;
    let gpu: Vec<(Segments, Vec<u32>)> = modes.iter().map(|(_, c)| real_run(&g, *c, &ids, STEPS, None)).collect();
    let mut failures = vec![];
    for (mi, (name, cfg)) in modes.iter().enumerate() {
        let (seg, fed) = &gpu[mi];
        let mut all = ids.clone();
        all.extend(fed);
        let mut cache = g.new_cache_with(*cfg).unwrap();
        let lg = g.forward(&all, &mut cache, false).unwrap().to_bits().unwrap();
        let rows: Vec<&[u32]> = lg.chunks(v).collect();
        let mut fresh: Segments = rows[..ids.len()].iter().enumerate().map(|(r, row)| (format!("prompt logits row {r}"), row.to_vec())).collect();
        fresh.extend(rows[ids.len()..].iter().take(STEPS).enumerate().map(|(s, row)| (format!("decode step {s} logits"), row.to_vec())));
        fresh.extend(cache_segments(&g, &cache));
        let r = first_mismatch(seg, &fresh);
        println!("GPU decode == fresh prefill [{name}]: {}", r.as_deref().unwrap_or("match"));
        failures.extend(r.map(|r| format!("decode vs prefill [{name}]: {r}")));
        if cfg.prefill_chunk.is_some() {
            let r = first_mismatch(&gpu[mi - 1].0, seg);
            println!("GPU chunked == unchunked [{name}]: {}", r.as_deref().unwrap_or("match"));
            failures.extend(r.map(|r| format!("chunked vs unchunked [{name}]: {r}")));
        }
    }
    println!("GPU runs and checks: {:.1} s; greedy continuation {:?}", t0.elapsed().as_secs_f64(), tok.decode(&gpu[0].1, true).unwrap());
    // the modes are really different models here: eviction and quantisation change the last step
    let last = |mi: usize| gpu[mi].0.iter().find(|(l, _)| *l == format!("decode step {} logits", STEPS - 1)).map(|(_, x)| x.clone()).unwrap();
    for (mi, what) in [(2, "window"), (4, "q8"), (6, "q8 + window")] {
        assert!(last(mi) != last(0), "{what}: last decode logits equal full mode's (nothing evicted or quantised)");
    }

    let t1 = std::time::Instant::now();
    let c = LlamaModel::load(&dir, Device::Cpu).unwrap();
    let cpu: Vec<Segments> = std::thread::scope(|s| {
        let hs: Vec<_> = modes.iter().zip(&gpu).map(|((_, cfg), (_, fed))| s.spawn(|| real_run(&c, *cfg, &ids, STEPS, Some(fed)).0)).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    println!("CPU runs ({} parallel threads): {:.1} s", modes.len(), t1.elapsed().as_secs_f64());
    for (mi, (name, _)) in modes.iter().enumerate() {
        let r = first_mismatch(&gpu[mi].0, &cpu[mi]);
        println!("GPU == CPU [{name}]: {}", r.as_deref().unwrap_or("match"));
        failures.extend(r.map(|r| format!("GPU vs CPU [{name}]: {r}")));
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
