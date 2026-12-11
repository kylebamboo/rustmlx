//! The Gated DeltaNet layer against a per-token host oracle, with layer mutants.

use super::*;

// ---- the layer ---------------------------------------------------------------------------------

pub(crate) const D: usize = 48;
pub(crate) const HK: usize = 2;
pub(crate) const HV: usize = 4;
pub(crate) const DK: usize = 40;
pub(crate) const DV: usize = 8;
pub(crate) const KC: usize = 4;
pub(crate) const EPS: f32 = 1e-6;

pub(crate) fn lcfg() -> LinearAttnConfig {
    LinearAttnConfig { num_k_heads: HK, num_v_heads: HV, k_head_dim: DK, v_head_dim: DV, conv_kernel: KC }
}
pub(crate) const C: usize = 2 * HK * DK + HV * DV;

/// Layer tensors: name -> (values, shape, stored dtype).
pub(crate) fn layer_tensors(r: &mut Rng, prefix: &str, dt: Dtype, norm_f32: bool, out: &mut Vec<(String, Vec<f32>, Vec<usize>, Dtype)>) {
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

pub(crate) fn store_round(v: &[f32], dt: Dtype) -> Vec<f32> {
    v.iter().map(|&x| dt.load(dt.store(x))).collect()
}

/// The arrays of `tensors` on `dev` (values rounded to their dtype).
pub(crate) fn weights(tensors: &[(String, Vec<f32>, Vec<usize>, Dtype)], dev: Device) -> Weights {
    let mut m = HashMap::new();
    for (n, v, s, dt) in tensors {
        m.insert(n.clone(), arr(v, s, dev).astype(*dt));
    }
    Weights::from_arrays(m)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum LayerMutant {
    None,
    ConvTapsReversed,
    NoL2Norm,
    NoOutputGate,
}

pub(crate) fn neg(x: f32) -> f32 {
    f32::from_bits(x.to_bits() ^ 0x8000_0000)
}
pub(crate) fn silu(x: f32) -> f32 {
    div(x, add(1.0, exp_f32(neg(x))))
}
pub(crate) fn sigmoid(x: f32) -> f32 {
    div(1.0, add(1.0, exp_f32(neg(x))))
}

/// Host oracle of the layer for tokens `h` [T, D] (dt values) after `conv0` ([K-1, C]) and
/// `s0`; returns (output bits [T, D], conv window, state bits).
pub(crate) fn layer_oracle(t: &HashMap<String, (Vec<f32>, Dtype)>, h: &[f32], tt: usize, conv0: &[f32], s0: &[f32], dt: Dtype, m: LayerMutant) -> (Vec<u32>, Vec<f32>, Vec<u32>) {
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
pub(crate) fn layer_gpu_eq_cpu_eq_oracle_and_mutants() {
    let _g = super::serial();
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
