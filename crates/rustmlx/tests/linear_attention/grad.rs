//! The gated delta rule's VJP (docs/FP_CONTRACT_LINEAR_ATTENTION_GRAD.md): GPU == CPU == an
//! independent oracle for every chunk length, autodiff through the forward == the direct VJP,
//! recomputed states == the forward's, finite differences, and oracle mutants detected.

use super::*;
use rustmlx::linear::grad::{chunk_len, gated_delta_rule_vjp, vjp_node};

/// Non-equivalent changes of the backward; each must make the oracle disagree.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum GMutant {
    None,
    /// the sweep runs t = 0..T instead of T-1..0
    ScanForward,
    /// d beta dropped
    NoBeta,
    /// d alpha dropped
    NoAlpha,
    /// the carry skips the decay: D = P instead of P * a
    CarryNoDecay,
    /// the step reads the state after token t instead of before it
    StaleState,
}

/// Cotangents (stored bits) of [q, k, v, alpha, beta, state].
pub(crate) type Grads = [Vec<u32>; 6];

/// Independent oracle: per (b, h) every state stored in HF's layout `hs[t][i * dv + j]`, then the
/// pinned backward steps column by column with the test's own lane sums, then the cross-column
/// tree sums from `reference::reduce`.
pub(crate) fn grad_oracle(x: &Inputs, dy: &[f32], ds: &[f32], m: GMutant) -> Grads {
    let d = x.d;
    let (dk, dv, g) = (d.dk, d.dv, d.hv / d.hk);
    let mut qc = vec![0.0f32; d.y_len() * dk];
    let mut kc = vec![0.0f32; d.y_len() * dk];
    let (mut gv, mut dbc, mut dac) = (vec![0.0f32; d.y_len()], vec![0.0f32; d.y_len()], vec![0.0f32; d.y_len()]);
    let mut gs = vec![0.0f32; d.state_len()];
    let sc = |b: usize, t: usize, h: usize, j: usize| ((b * d.t + t) * d.hv + h) * dv + j;
    for b in 0..d.b {
        for h in 0..d.hv {
            let kh = h / g;
            let mut hs = vec![vec![0.0f32; dk * dv]];
            for i in 0..dk {
                for j in 0..dv {
                    hs[0][i * dv + j] = x.s[((b * d.hv + h) * dv + j) * dk + i];
                }
            }
            for t in 0..d.t {
                let o = ((b * d.t + t) * d.hk + kh) * dk;
                let gi = (b * d.t + t) * d.hv + h;
                let mut s = hs[t].clone();
                s.iter_mut().for_each(|v| *v = mul(*v, x.al[gi]));
                for j in 0..dv {
                    let kv = lanes(dk, |i| s[i * dv + j], &x.k[o..o + dk], Mutant::None, false);
                    let delta = mul(sub(x.v[gi * dv + j], kv), x.be[gi]);
                    for i in 0..dk {
                        s[i * dv + j] = fma(x.k[o + i], delta, s[i * dv + j]);
                    }
                }
                hs.push(s);
            }
            for j in 0..dv {
                let mut dd: Vec<f32> = (0..dk).map(|i| ds[((b * d.hv + h) * dv + j) * dk + i]).collect();
                let order: Vec<usize> = if m == GMutant::ScanForward { (0..d.t).collect() } else { (0..d.t).rev().collect() };
                for t in order {
                    let o = ((b * d.t + t) * d.hk + kh) * dk;
                    let gi = (b * d.t + t) * d.hv + h;
                    let (kt, qt) = (&x.k[o..o + dk], &x.q[o..o + dk]);
                    let (a, bt, dyt) = (x.al[gi], x.be[gi], dy[sc(b, t, h, j)]);
                    let prev = if m == GMutant::StaleState { &hs[t + 1] } else { &hs[t] };
                    let sp: Vec<f32> = (0..dk).map(|i| mul(prev[i * dv + j], a)).collect();
                    let kv = lanes(dk, |i| sp[i], kt, Mutant::None, false);
                    let r = sub(x.v[gi * dv + j], kv);
                    let delta = mul(r, bt);
                    let gg: Vec<f32> = (0..dk).map(|i| fma(qt[i], dyt, dd[i])).collect();
                    let ddelta = lanes(dk, |i| gg[i], kt, Mutant::None, false);
                    let dvt = mul(ddelta, bt);
                    let dkv = f32::from_bits(dvt.to_bits() ^ 0x8000_0000);
                    let p: Vec<f32> = (0..dk).map(|i| fma(kt[i], dkv, gg[i])).collect();
                    let pv: Vec<f32> = (0..dk).map(|i| prev[i * dv + j]).collect();
                    let c = sc(b, t, h, j);
                    gv[c] = dvt;
                    dbc[c] = if m == GMutant::NoBeta { 0.0 } else { mul(ddelta, r) };
                    dac[c] = if m == GMutant::NoAlpha { 0.0 } else { lanes(dk, |i| p[i], &pv, Mutant::None, false) };
                    for i in 0..dk {
                        kc[c * dk + i] = fma(delta, gg[i], mul(dkv, sp[i]));
                        qc[c * dk + i] = mul(dyt, hs[t + 1][i * dv + j]);
                        dd[i] = if m == GMutant::CarryNoDecay { p[i] } else { mul(p[i], a) };
                    }
                }
                for i in 0..dk {
                    gs[((b * d.hv + h) * dv + j) * dk + i] = dd[i];
                }
            }
        }
    }
    let st = |v: Vec<f32>| v.into_iter().map(|x| Dtype::F32.store(x)).collect::<Vec<u32>>();
    // dq, dk: per (b, t, key head, i) the tree over (value head of the group, column)
    let heads = |c: &[f32]| {
        let mut out = vec![0.0f32; d.b * d.t * d.hk * dk];
        for b in 0..d.b {
            for t in 0..d.t {
                for kh in 0..d.hk {
                    for i in 0..dk {
                        let row: Vec<f32> = (0..g).flat_map(|gg| (0..dv).map(move |j| (gg, j))).map(|(gg, j)| c[sc(b, t, kh * g + gg, j) * dk + i]).collect();
                        out[((b * d.t + t) * d.hk + kh) * dk + i] = reference::reduce::sum_row_f32(&row);
                    }
                }
            }
        }
        out
    };
    let per_head = |c: &[f32]| (0..d.b * d.t * d.hv).map(|r| reference::reduce::sum_row_f32(&c[r * dv..(r + 1) * dv])).collect::<Vec<f32>>();
    [st(heads(&qc)), st(heads(&kc)), st(gv), st(per_head(&dac)), st(per_head(&dbc)), st(gs)]
}

fn shapes_of(d: GdrDims) -> [Vec<usize>; 6] {
    [vec![d.b, d.t, d.hk, d.dk], vec![d.b, d.t, d.hk, d.dk], vec![d.b, d.t, d.hv, d.dv], vec![d.b, d.t, d.hv], vec![d.b, d.t, d.hv], vec![d.b, d.hv, d.dv, d.dk]]
}

fn primals(x: &Inputs, dev: Device) -> Vec<Array> {
    let sh = shapes_of(x.d);
    [&x.q, &x.k, &x.v, &x.al, &x.be, &x.s].iter().zip(&sh).map(|(v, s)| arr(v, s, dev)).collect()
}

fn cotangents(d: GdrDims, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let mut r = Rng::new(seed);
    ((0..d.y_len()).map(|_| r.uniform(-1.0, 1.0)).collect(), (0..d.state_len()).map(|_| r.uniform(-0.5, 0.5)).collect())
}

fn direct(x: &Inputs, dy: &[f32], ds: &[f32], dev: Device, chunk: Option<usize>) -> Grads {
    let d = x.d;
    let p = primals(x, dev);
    let r = gated_delta_rule_vjp(&p[0], &p[1], &p[2], &p[3], &p[4], &p[5], &arr(dy, &[d.b, d.t, d.hv, d.dv], dev), &arr(ds, &[d.b, d.hv, d.dv, d.dk], dev), chunk).unwrap();
    let bits: Vec<Vec<u32>> = r.iter().map(|a| a.to_bits().unwrap()).collect();
    bits.try_into().unwrap()
}

const GSHAPES: [GdrDims; 4] = [
    GdrDims { b: 1, t: 9, hk: 2, hv: 4, dk: 40, dv: 5 },
    GdrDims { b: 2, t: 70, hk: 1, hv: 3, dk: 33, dv: 6 },
    GdrDims { b: 1, t: 6, hk: 1, hv: 2, dk: 128, dv: 8 },
    GdrDims { b: 1, t: 1, hk: 1, hv: 1, dk: 1, dv: 1 },
];

#[test]
fn gdr_vjp_gpu_eq_cpu_eq_oracle_every_chunk_length() {
    let _g = super::serial();
    for (n, &d) in GSHAPES.iter().enumerate() {
        let x = inputs(d, 300 + n as u64);
        let (dy, ds) = cotangents(d, 400 + n as u64);
        let want = grad_oracle(&x, &dy, &ds, GMutant::None);
        for dev in [Device::Gpu, Device::Cpu] {
            for c in [None, Some(1), Some(3), Some(7), Some(d.t)] {
                let got = direct(&x, &dy, &ds, dev, c);
                for (i, name) in ["dq", "dk", "dv", "dalpha", "dbeta", "dstate"].iter().enumerate() {
                    assert!(got[i] == want[i], "{d:?} {dev:?} chunk {c:?}: {name} != oracle");
                }
            }
        }
    }
}

/// Autodiff through `try_gated_delta_rule` (the grad rule) equals the direct VJP, for cotangents
/// on both outputs and for y alone (the state's cotangent is then +0).
#[test]
fn gdr_autodiff_equals_direct_vjp() {
    let _g = super::serial();
    let d = GSHAPES[0];
    let x = inputs(d, 310);
    let (dy, ds) = cotangents(d, 410);
    for dev in [Device::Gpu, Device::Cpu] {
        let p = primals(&x, dev);
        let f = |p: &[Array]| -> rustmlx::Result<Vec<Array>> {
            let (s, y) = Array::try_gated_delta_rule(&p[0], &p[1], &p[2], &p[3], &p[4], &p[5])?;
            Ok(vec![s, y])
        };
        let cot = [arr(&ds, &[d.b, d.hv, d.dv, d.dk], dev), arr(&dy, &[d.b, d.t, d.hv, d.dv], dev)];
        let (_, g) = rustmlx::grad::vjp(f, &p, &cot).unwrap();
        let got: Vec<Vec<u32>> = g.iter().map(|a| a.to_bits().unwrap()).collect();
        assert_eq!(got, direct(&x, &dy, &ds, dev, None).to_vec(), "{dev:?}: autodiff != direct");
        let zero = vec![0.0f32; d.state_len()];
        let (_, g) = rustmlx::grad::vjp(|p| Ok(vec![Array::try_gated_delta_rule(&p[0], &p[1], &p[2], &p[3], &p[4], &p[5])?.1]), &p, &cot[1..]).unwrap();
        let got: Vec<Vec<u32>> = g.iter().map(|a| a.to_bits().unwrap()).collect();
        assert_eq!(got, direct(&x, &dy, &zero, dev, None).to_vec(), "{dev:?}: y-only autodiff != direct");
    }
}

/// The states a VJP node recomputes (its Qc output with dy = 1) equal the forward primitive's
/// states token by token (T = 1 calls) and the oracle's, at chunk boundaries and mid-chunk.
#[test]
fn gdr_vjp_recomputes_the_forward_states() {
    let _g = super::serial();
    let d = GdrDims { b: 2, t: 11, hk: 1, hv: 2, dk: 36, dv: 3 };
    let x = inputs(d, 320);
    let c = 4;
    for dev in [Device::Gpu, Device::Cpu] {
        let p = primals(&x, dev);
        let sl = |a: &Array, t0: usize, t1: usize| a.try_slice(1, t0, t1).unwrap().try_contiguous().unwrap();
        // the forward's state after every token, one token per call
        let mut fwd = vec![];
        let mut s = p[5].clone();
        for t in 0..d.t {
            s = Array::try_gated_delta_rule(&sl(&p[0], t, t + 1), &sl(&p[1], t, t + 1), &sl(&p[2], t, t + 1), &sl(&p[3], t, t + 1), &sl(&p[4], t, t + 1), &s).unwrap().0;
            fwd.push(s.to_bits().unwrap());
        }
        // per chunk: checkpoint (forward, chunked), then the VJP node with dy = 1
        let mut start = p[5].clone();
        for t0 in (0..d.t).step_by(c) {
            let t1 = (t0 + c).min(d.t);
            let n_t = t1 - t0;
            let ones = Array::scalar(1.0, dev).unwrap().try_broadcast_to(&[d.b, n_t, d.hv, d.dv]).unwrap();
            let zero = Array::scalar(0.0, dev).unwrap().try_broadcast_to(&[d.b, d.hv, d.dv, d.dk]).unwrap();
            let packed = vjp_node(&sl(&p[0], t0, t1), &sl(&p[1], t0, t1), &sl(&p[2], t0, t1), &sl(&p[3], t0, t1), &sl(&p[4], t0, t1), &start, &ones, &zero).unwrap();
            let n = d.b * n_t * d.hv * d.dv * d.dk;
            let qc = packed.try_slice(0, n, 2 * n).unwrap().try_reshape(&[d.b, n_t, d.hv, d.dv, d.dk]).unwrap();
            for (t, want) in fwd.iter().enumerate().take(t1).skip(t0) {
                let st = qc.try_slice(1, t - t0, t - t0 + 1).unwrap().try_reshape(&[d.b, d.hv, d.dv, d.dk]).unwrap().to_bits().unwrap();
                assert_eq!(&st, want, "{dev:?}: recomputed state after token {t} (chunk {t0}..{t1}) != the forward's");
            }
            start = Array::try_gated_delta_rule(&sl(&p[0], t0, t1), &sl(&p[1], t0, t1), &sl(&p[2], t0, t1), &sl(&p[3], t0, t1), &sl(&p[4], t0, t1), &start).unwrap().0;
        }
        // the oracle's final state is the forward's (its own recurrence)
        let (os, _) = oracle(&d, &x.q, &x.k, &x.v, &x.al, &x.be, &x.s, Mutant::None);
        assert_eq!(fwd[d.t - 1], os, "{dev:?}: forward final state != oracle");
    }
}

/// T3: central finite differences of L = Σ y·wy + Σ S_T·ws on entries of every input.
#[test]
fn gdr_vjp_matches_finite_differences() {
    let _g = super::serial();
    let d = GdrDims { b: 1, t: 5, hk: 1, hv: 2, dk: 8, dv: 3 };
    let x = inputs(d, 330);
    let (wy, ws) = cotangents(d, 430);
    let dev = Device::Gpu;
    let loss = |p: &[Array]| -> rustmlx::Result<Array> {
        let (s, y) = Array::try_gated_delta_rule(&p[0], &p[1], &p[2], &p[3], &p[4], &p[5])?;
        let a = (&y * &arr(&wy, y.shape(), dev)).try_reshape(&[d.y_len()])?.try_sum(-1)?;
        let b = (&s * &arr(&ws, s.shape(), dev)).try_reshape(&[d.state_len()])?.try_sum(-1)?;
        Ok(&a + &b)
    };
    let p = primals(&x, dev);
    let g = rustmlx::grad::grad(loss, &p).unwrap();
    let h = 1e-2f32;
    for (pi, gp) in g.iter().enumerate() {
        let gv = gp.to_vec().unwrap();
        let host = p[pi].to_vec().unwrap();
        for e in [0, host.len() / 2, host.len() - 1] {
            let at = |delta: f32| {
                let mut ps = p.clone();
                let mut v = host.clone();
                v[e] += delta;
                ps[pi] = arr(&v, p[pi].shape(), dev);
                loss(&ps).unwrap().to_vec().unwrap()[0]
            };
            let fd = (at(h) - at(-h)) / (2.0 * h);
            assert!((gv[e] - fd).abs() <= 2e-2 * (1.0 + fd.abs()), "input {pi}[{e}]: autodiff {} vs finite difference {fd}", gv[e]);
        }
    }
}

#[test]
fn gdr_vjp_oracle_mutants_are_detected() {
    let _g = super::serial();
    let d = GSHAPES[0];
    let x = inputs(d, 340);
    let (dy, ds) = cotangents(d, 440);
    let got = direct(&x, &dy, &ds, Device::Gpu, Some(3));
    assert!(got == grad_oracle(&x, &dy, &ds, GMutant::None));
    for m in [GMutant::ScanForward, GMutant::NoBeta, GMutant::NoAlpha, GMutant::CarryNoDecay, GMutant::StaleState] {
        assert!(got != grad_oracle(&x, &dy, &ds, m), "mutant {m:?} not detected");
    }
}

/// The chunk-length rule (a memory bound, docs/FP_CONTRACT_LINEAR_ATTENTION_GRAD.md): 32 tokens
/// for one Qwen3.5-0.8B sequence, at least 1, at most T.
#[test]
fn gdr_vjp_chunk_rule() {
    assert_eq!(chunk_len(1, 16, 128, 128, 512), 32);
    assert_eq!(chunk_len(1, 16, 128, 128, 20), 20);
    assert_eq!(chunk_len(64, 64, 128, 256, 100), 1);
    assert_eq!(chunk_len(1, 1, 1, 1, 0), 1);
}

/// Memory (review finding: views of each node's packed output kept every chunk's Kc and Qc alive
/// until the end). Only the reduced gradients outlive a VJP node: after the evaluation the six
/// results hold a few MiB, not the T/C packed outputs. And the evaluation runs each chunk's
/// reductions right after its node, so at Qwen3.5-0.8B's layer size (Hv 16, Dv = Dk = 128) and
/// T = 512 in chunks of 32 (64 MiB of Kc + Qc per chunk, 1 GiB in all) the peak stays near one
/// flush window (eval's 256 MiB batch bound) plus a chunk, far below the 1 GiB.
#[test]
fn gdr_vjp_memory_is_bounded_by_the_chunk() {
    let _g = super::serial();
    let run = |d: GdrDims, c: usize| -> (f64, f64) {
        let x = inputs(d, 350);
        let (dy, ds) = cotangents(d, 450);
        let dev = Device::Gpu;
        let p = primals(&x, dev);
        let (dya, dsa) = (arr(&dy, &[d.b, d.t, d.hv, d.dv], dev), arr(&ds, &[d.b, d.hv, d.dv, d.dk], dev));
        rustmlx::alloc::reset_peak();
        let base = rustmlx::alloc::live_bytes();
        let g = gated_delta_rule_vjp(&p[0], &p[1], &p[2], &p[3], &p[4], &p[5], &dya, &dsa, Some(c)).unwrap();
        rustmlx::eval(&g.iter().collect::<Vec<_>>()).unwrap();
        let mib = |b: isize| b as f64 / (1 << 20) as f64;
        (mib(rustmlx::alloc::peak_bytes() - base), mib(rustmlx::alloc::live_bytes() - base))
    };
    // small layer, 32 chunks of 8 tokens (1 MiB of Kc + Qc each): the results hold < 2 MiB
    let (_, held) = run(GdrDims { b: 1, t: 256, hk: 4, hv: 8, dk: 64, dv: 32 }, 8);
    assert!(held < 2.0, "the results keep {held:.1} MiB alive (packed outputs retained)");
    let (peak, held) = run(GdrDims { b: 1, t: 512, hk: 16, hv: 16, dk: 128, dv: 128 }, 32);
    println!("0.8B layer, T 512, chunks of 32: peak {peak:.0} MiB, held after {held:.1} MiB");
    assert!(peak < 512.0 && held < 16.0, "peak {peak:.0} MiB, held {held:.1} MiB");
}

/// Adversarial values (as the forward's tests): NaN and inf in q, k, v and the state, decays 0 and
/// 1, beta 0 and 1, ±0 and subnormal cotangents, a zero or −0 final-state cotangent. GPU == CPU ==
/// the oracle for several chunk lengths.
#[test]
fn gdr_vjp_adversarial_values() {
    let _g = super::serial();
    let d = GdrDims { b: 1, t: 9, hk: 2, hv: 4, dk: 40, dv: 5 };
    for case in 0..4 {
        let mut x = inputs(d, 360 + case);
        let (mut dy, mut ds) = cotangents(d, 460 + case);
        match case {
            0 => {
                x.q[3] = f32::NAN;
                x.k[d.dk * 5 + 1] = f32::INFINITY;
                x.v[7] = f32::NEG_INFINITY;
                x.s[11] = f32::NAN;
                ds.iter_mut().for_each(|v| *v = 0.0);
            }
            1 => {
                x.al[0] = 0.0;
                x.al[5] = 1.0;
                x.be[2] = 0.0;
                x.be[9] = 1.0;
                dy.iter_mut().enumerate().for_each(|(i, v)| *v = [0.0, -0.0, 1e-40, -1e-40, *v][i % 5]);
                ds.iter_mut().for_each(|v| *v = -0.0);
            }
            2 => {
                // subnormal state and inputs (flushed), exp(g) underflow
                x.s.iter_mut().step_by(3).for_each(|v| *v = 1e-41);
                x.al[3] = 1e-39;
                x.k[0] = -1e-40;
                dy.iter_mut().step_by(2).for_each(|v| *v = 0.0);
            }
            _ => {
                // overflow inside the sweep: huge values, inf products
                x.v.iter_mut().step_by(4).for_each(|v| *v = 3e38);
                dy.iter_mut().step_by(3).for_each(|v| *v = 3e38);
                ds[0] = f32::INFINITY;
            }
        }
        let want = grad_oracle(&x, &dy, &ds, GMutant::None);
        for dev in [Device::Gpu, Device::Cpu] {
            for c in [None, Some(1), Some(4)] {
                let got = direct(&x, &dy, &ds, dev, c);
                for (i, name) in ["dq", "dk", "dv", "dalpha", "dbeta", "dstate"].iter().enumerate() {
                    assert!(got[i] == want[i], "case {case} {dev:?} chunk {c:?}: {name} != oracle");
                }
            }
        }
        assert!(want.iter().flatten().any(|&b| f32::from_bits(b).is_nan() || f32::from_bits(b).is_infinite()) || case > 0, "case {case}: no non-finite value reached the gradients");
    }
}
