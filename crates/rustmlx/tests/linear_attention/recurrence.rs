//! The gated delta rule primitive: GPU == CPU == an independent oracle, adversarial inputs, chunked == one call, oracle mutants, f64 drift.

use super::*;

// ---- the delta-rule oracle --------------------------------------------------------------------

/// Non-equivalent changes of the recurrence; each must make the oracle disagree with the GPU.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Mutant {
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

pub(crate) fn butterfly(mut v: [f32; 32], reversed: bool) -> f32 {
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
pub(crate) fn lanes(dk: usize, col: impl Fn(usize) -> f32, x: &[f32], m: Mutant, out: bool) -> f32 {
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
pub(crate) fn oracle(d: &GdrDims, q: &[f32], k: &[f32], v: &[f32], al: &[f32], be: &[f32], state: &[f32], m: Mutant) -> (Vec<u32>, Vec<u32>) {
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

pub(crate) struct Inputs {
    pub(crate) d: GdrDims,
    pub(crate) q: Vec<f32>,
    pub(crate) k: Vec<f32>,
    pub(crate) v: Vec<f32>,
    pub(crate) al: Vec<f32>,
    pub(crate) be: Vec<f32>,
    pub(crate) s: Vec<f32>,
}

pub(crate) fn unit(r: &mut Rng, n: usize) -> Vec<f32> {
    // an L2-normalised-looking vector (the primitive takes any values)
    let x: Vec<f32> = (0..n).map(|_| r.uniform(-1.0, 1.0)).collect();
    let s = x.iter().fold(0.0f32, |a, &v| add(a, mul(v, v)));
    let rs = rsqrt(s);
    x.iter().map(|&v| mul(v, rs)).collect()
}

pub(crate) fn inputs(d: GdrDims, seed: u64) -> Inputs {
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

pub(crate) fn arr(v: &[f32], shape: &[usize], dev: Device) -> Array {
    Array::from_slice(v, shape, dev).unwrap()
}

/// Runs the primitive on `dev`: stored bits of (state, y).
pub(crate) fn run(x: &Inputs, dev: Device) -> (Vec<u32>, Vec<u32>) {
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

pub(crate) fn check_all(x: &Inputs, what: &str) {
    let gpu = run(x, Device::Gpu);
    let cpu = run(x, Device::Cpu);
    assert!(gpu == cpu, "{what}: GPU != CPU");
    let o = oracle(&x.d, &x.q, &x.k, &x.v, &x.al, &x.be, &x.s, Mutant::None);
    assert!(gpu == o, "{what}: GPU != oracle");
}

pub(crate) const SHAPES: [GdrDims; 8] = [
    GdrDims { b: 1, t: 1, hk: 1, hv: 1, dk: 1, dv: 1 },
    GdrDims { b: 2, t: 7, hk: 2, hv: 4, dk: 40, dv: 8 },
    GdrDims { b: 1, t: 33, hk: 2, hv: 2, dk: 32, dv: 5 },
    GdrDims { b: 1, t: 12, hk: 1, hv: 2, dk: 128, dv: 16 },
    GdrDims { b: 1, t: 5, hk: 1, hv: 1, dk: 256, dv: 4 },
    GdrDims { b: 1, t: 3, hk: 2, hv: 6, dk: 100, dv: 9 },
    // several full threadgroups of the bulk kernel (16 columns each), and a last simdgroup that is partial
    GdrDims { b: 1, t: 6, hk: 2, hv: 4, dk: 64, dv: 128 },
    GdrDims { b: 2, t: 5, hk: 1, hv: 2, dk: 96, dv: 37 },
];

#[test]
pub(crate) fn gdr_gpu_eq_cpu_eq_oracle_random() {
    let _g = super::serial();
    for (n, &d) in SHAPES.iter().enumerate() {
        check_all(&inputs(d, 10 + n as u64), &format!("{d:?}"));
    }
}

/// The host refuses T = 0: the kernel loads token 0 before its loop unconditionally
/// (linear_attention.metal), which would read past empty inputs.
#[test]
pub(crate) fn gdr_refuses_zero_tokens() {
    let _g = super::serial();
    let ok = GdrDims { b: 1, t: 1, hk: 1, hv: 1, dk: 4, dv: 2 };
    let x = inputs(ok, 5);
    for dev in [Device::Cpu, Device::Gpu] {
        let st = arr(&x.s, &[1, 1, 2, 4], dev);
        let call = |t: usize, q: &[f32], k: &[f32], v: &[f32], al: &[f32], be: &[f32]| {
            Array::try_gated_delta_rule(&arr(q, &[1, t, 1, 4], dev), &arr(k, &[1, t, 1, 4], dev), &arr(v, &[1, t, 1, 2], dev), &arr(al, &[1, t, 1], dev), &arr(be, &[1, t, 1], dev), &st)
        };
        assert!(call(1, &x.q, &x.k, &x.v, &x.al, &x.be).is_ok());
        let err = call(0, &[], &[], &[], &[], &[]).expect_err("T = 0 must be refused");
        assert!(matches!(&err, rustmlx::Error::InvalidArgument(m) if m.contains("T >= 1")), "{err:?}");
    }
}

#[test]
pub(crate) fn gdr_long_sequence() {
    let _g = super::serial();
    let d = GdrDims { b: 1, t: 300, hk: 1, hv: 2, dk: 64, dv: 8 };
    check_all(&inputs(d, 77), "T = 300");
}

#[test]
pub(crate) fn gdr_adversarial_inputs() {
    let _g = super::serial();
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
pub(crate) fn run_split(x: &Inputs, cuts: &[usize], dev: Device) -> (Vec<u32>, Vec<u32>) {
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
pub(crate) fn gdr_chunked_calls_equal_one_call() {
    let _g = super::serial();
    let d = GdrDims { b: 1, t: 41, hk: 2, hv: 4, dk: 40, dv: 8 };
    let x = inputs(d, 5);
    for dev in [Device::Gpu, Device::Cpu] {
        let one = run(&x, dev);
        for cuts in [vec![1], vec![20], vec![3, 4, 17, 40], (1..41).collect::<Vec<_>>()] {
            assert!(run_split(&x, &cuts, dev) == one, "{dev:?}: split at {cuts:?} differs from one call");
        }
    }
}

/// GPU decode steps (each writing a new state buffer: the recurrence never updates its input in
/// place, so a re-run after a failed eval is harmless) equal one CPU call.
#[test]
pub(crate) fn gdr_gpu_decode_steps_equal_one_cpu_call() {
    let _g = super::serial();
    let d = GdrDims { b: 1, t: 16, hk: 1, hv: 2, dk: 64, dv: 8 };
    let x = inputs(d, 6);
    let gpu = run_split(&x, &(1..16).collect::<Vec<_>>(), Device::Gpu);
    assert!(gpu == run(&x, Device::Cpu), "decode steps != one CPU call");
}

#[test]
pub(crate) fn gdr_mutants_are_detected() {
    let _g = super::serial();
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
pub(crate) fn gdr_long_decode_drift_vs_f64() {
    let _g = super::serial();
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

pub(crate) trait Pipe: Sized {
    fn pipe<R>(self, f: impl FnOnce(Self) -> R) -> R {
        f(self)
    }
}
impl<T> Pipe for T {}
