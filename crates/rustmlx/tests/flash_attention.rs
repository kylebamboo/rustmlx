#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Opt-in flash attention (docs/FP_CONTRACT.md, "Flash attention (opt-in)"): GPU == CPU bit
//! for bit on random and adversarial inputs, both equal to an independent hand-written oracle
//! of the pinned definition, mutants of that oracle are detected, flash stays close to (but is
//! not required to equal) default attention, and a model in flash mode keeps GPU == CPU and
//! cached decode == prefill.

use reference::dtype::Dtype;
use reference::math::exp_f32;
use reference::ops::{add, div, fma, mul, sub};
use reference::rng::Rng;
use rustmlx::{Array, AttnMask, Device};

#[derive(Clone, Copy, Debug)]
struct Case {
    b: usize,
    h: usize,
    hkv: usize,
    tq: usize,
    tk: usize,
    d: usize,
    mask: AttnMask,
}

const fn c(b: usize, h: usize, hkv: usize, tq: usize, tk: usize, d: usize, mask: AttnMask) -> Case {
    Case { b, h, hkv, tq, tk, d, mask }
}
const NONE: AttnMask = AttnMask::None;
const fn causal(offset: u32, window: u32) -> AttnMask {
    AttnMask::Causal { offset, window }
}

/// Oracle mutations: each must be detected.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Mutant {
    None,
    /// Key blocks (and segments) processed in descending order.
    ReverseBlocks,
    /// l = l * a + sum (two roundings) instead of fma(l, a, sum).
    UnfusedRescale,
    /// o = fma(o, a, chain from +0) instead of the chain starting at o * a.
    RescaleAfterChain,
    /// Block size 16 / 64 instead of 32.
    Block(usize),
    /// Segment size 256 instead of 128.
    Segment(usize),
    /// The final division by L dropped.
    NoDivision,
}

/// Independent oracle of the pinned definition, written from the contract text (not from
/// `reference::flash_attention`): straight loops, the butterfly as a halving pairwise sum.
#[allow(clippy::too_many_arguments)]
fn oracle_row(q: &[f32], k: &[f32], v: &[f32], tk: usize, d: usize, scale: f32, dt: Dtype, mask: AttnMask, i: usize, mu: Mutant) -> Vec<f32> {
    let r = |x: f32| dt.load(dt.store(x));
    let flush = |x: f32| if x.is_subnormal() { 0.0f32.copysign(x) } else { x };
    let max = |a: f32, b: f32| -> f32 {
        if a.is_nan() || b.is_nan() {
            f32::NAN
        } else if b > a || (b == a && a.is_sign_negative()) {
            b // larger, or a tie (incl. -0 vs +0) resolved to the non-negative operand
        } else {
            a
        }
    };
    let vis = |j: usize| mask.visible(i, j).unwrap_or(true);
    let scale_t = r(scale);
    let s: Vec<f32> = (0..tk)
        .map(|j| {
            if !vis(j) {
                return f32::NEG_INFINITY;
            }
            let mut acc = 0.0f32;
            for dd in 0..d {
                acc = fma(q[dd], k[j * d + dd], acc);
            }
            let mut x = r(mul(r(acc), scale_t));
            if matches!(mask, AttnMask::Causal { .. }) {
                x = r(add(x, 0.0));
            }
            flush(x)
        })
        .collect();
    let bsz = if let Mutant::Block(b) = mu { b } else { 32 };
    let ssz = if let Mutant::Segment(sg) = mu { sg } else { 128 };
    let pairwise = |mut w: Vec<f32>, f: &dyn Fn(f32, f32) -> f32| -> f32 {
        let mut off = w.len() / 2;
        while off >= 1 {
            for l in 0..off {
                w[l] = f(w[l], w[l + off]);
            }
            off /= 2;
        }
        w[0]
    };
    let mut segs: Vec<usize> = (0..tk.div_ceil(ssz)).collect();
    if mu == Mutant::ReverseBlocks {
        segs.reverse();
    }
    let (mut big_m, mut big_l, mut big_o) = (f32::NEG_INFINITY, 0.0f32, vec![0.0f32; d]);
    for sg in segs {
        let (mut m, mut l, mut o) = (f32::NEG_INFINITY, 0.0f32, vec![0.0f32; d]);
        let mut blocks: Vec<usize> = (sg * ssz / bsz..((sg + 1) * ssz).min(tk).div_ceil(bsz)).collect();
        if mu == Mutant::ReverseBlocks {
            blocks.reverse();
        }
        for blk in blocks {
            let keys: Vec<usize> = (blk * bsz..((blk + 1) * bsz).min(tk)).collect();
            let mut lanes: Vec<f32> = keys.iter().map(|&j| s[j]).collect();
            lanes.resize(bsz, f32::NEG_INFINITY);
            let mb = pairwise(lanes, &max);
            if mb == f32::NEG_INFINITY {
                continue;
            }
            let mn = max(m, mb);
            let a = exp_f32(sub(m, mn));
            let p: Vec<f32> = keys.iter().map(|&j| exp_f32(sub(s[j], mn))).collect();
            let mut lanes = p.clone();
            lanes.resize(bsz, 0.0);
            let sum = pairwise(lanes, &add);
            l = if mu == Mutant::UnfusedRescale { add(mul(l, a), sum) } else { fma(l, a, sum) };
            for (dd, od) in o.iter_mut().enumerate() {
                let mut cc = if mu == Mutant::RescaleAfterChain { 0.0 } else { mul(*od, a) };
                for (n, &j) in keys.iter().enumerate() {
                    if vis(j) {
                        cc = fma(p[n], v[j * d + dd], cc);
                    }
                }
                *od = if mu == Mutant::RescaleAfterChain { fma(*od, a, cc) } else { cc };
            }
            m = mn;
        }
        if m == f32::NEG_INFINITY {
            continue;
        }
        let mn = max(big_m, m);
        let (a, cf) = (exp_f32(sub(big_m, mn)), exp_f32(sub(m, mn)));
        big_l = fma(big_l, a, mul(l, cf));
        for (bo, &x) in big_o.iter_mut().zip(&o) {
            *bo = fma(*bo, a, mul(x, cf));
        }
        big_m = mn;
    }
    if mu == Mutant::NoDivision {
        return big_o;
    }
    big_o.iter().map(|&x| div(x, big_l)).collect()
}

/// Stored bits of the oracle over the whole [B, H, Tq, D] output.
fn oracle(cs: &Case, scale: f32, dt: Dtype, qd: &[f32], kd: &[f32], vd: &[f32], mu: Mutant) -> Vec<u32> {
    let ld = |x: &[f32]| -> Vec<f32> { x.iter().map(|&e| dt.load(dt.store(e))).collect() };
    let (q, k, v) = (ld(qd), ld(kd), ld(vd));
    let (tk, d) = (cs.tk, cs.d);
    let mut y = vec![];
    for row in 0..cs.b * cs.h * cs.tq {
        let (i, hh, bb) = (row % cs.tq, (row / cs.tq) % cs.h, row / (cs.tq * cs.h));
        let kv = (bb * cs.hkv + hh / (cs.h / cs.hkv)) * tk * d;
        let o = oracle_row(&q[row * d..(row + 1) * d], &k[kv..kv + tk * d], &v[kv..kv + tk * d], tk, d, scale, dt, cs.mask, i, mu);
        y.extend(o.into_iter().map(|x| dt.store(x)));
    }
    y
}

struct Data {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
}

fn random(cs: &Case, seed: u64, amp: f32) -> Data {
    let mut r = Rng::new(seed);
    let mut data = |n: usize| -> Vec<f32> { (0..n).map(|_| r.uniform(-amp, amp)).collect() };
    let q = data(cs.b * cs.h * cs.tq * cs.d);
    let k = data(cs.b * cs.hkv * cs.tk * cs.d);
    let v = data(cs.b * cs.hkv * cs.tk * cs.d);
    Data { q, k, v }
}

fn arrays(cs: &Case, x: &Data, dt: Dtype, dev: Device) -> (Array, Array, Array) {
    let mk = |v: &[f32], s: &[usize]| Array::from_slice(v, s, dev).unwrap().astype(dt);
    (mk(&x.q, &[cs.b, cs.h, cs.tq, cs.d]), mk(&x.k, &[cs.b, cs.hkv, cs.tk, cs.d]), mk(&x.v, &[cs.b, cs.hkv, cs.tk, cs.d]))
}

/// GPU == CPU == oracle; returns the bits.
fn check(cs: &Case, x: &Data, dt: Dtype, scale: f32) -> Vec<u32> {
    let mut out = vec![];
    for dev in [Device::Gpu, Device::Cpu] {
        let (q, k, v) = arrays(cs, x, dt, dev);
        out.push(Array::flash_attention(&q, &k, &v, scale, cs.mask).to_bits().unwrap());
    }
    assert_eq!(out[0], out[1], "{dt:?} GPU != CPU: {cs:?}");
    let o = oracle(cs, scale, dt, &x.q, &x.k, &x.v, Mutant::None);
    assert_eq!(out[0], o, "{dt:?} != oracle: {cs:?}");
    out.swap_remove(0)
}

const CASES: &[Case] = &[
    c(1, 8, 2, 1, 1, 64, causal(0, 0)),       // Tk = 1
    c(1, 8, 2, 1, 31, 64, causal(30, 0)),     // inside one block
    c(1, 8, 2, 1, 33, 128, causal(32, 0)),    // block edge
    c(1, 4, 1, 1, 129, 128, causal(128, 0)),  // segment edge, MQA
    c(1, 16, 8, 1, 300, 128, causal(299, 0)), // 3 segments (decode combine)
    c(1, 32, 8, 2, 700, 128, causal(698, 0)), // G = 4, 2 query rows
    c(1, 4, 4, 3, 1000, 80, causal(997, 0)),  // D not dividing 256
    c(2, 4, 2, 4, 260, 16, NONE),             // no mask, batch 2
    c(1, 4, 2, 1, 600, 64, causal(599, 100)), // decode with a sliding window
    c(1, 2, 1, 40, 40, 32, causal(0, 7)),     // prefill, window
    c(1, 4, 2, 37, 300, 64, causal(263, 0)),  // prefill over a cache offset
    c(1, 8, 2, 70, 333, 128, causal(263, 50)),
    c(2, 2, 2, 33, 257, 256, NONE),           // D = 256, no mask
    c(1, 6, 3, 19, 19, 96, causal(0, 0)),     // G * Tq not a multiple of the row chunk
    c(1, 2, 1, 10, 3, 32, causal(0, 2)),      // rows with no visible key: NaN
    c(1, 2, 2, 1, 0, 32, NONE),               // Tk = 0: NaN
    c(1, 4, 4, 1, 200, 64, causal(199, 0)),   // MHA decode: one row per threadgroup
    c(1, 4, 2, 1, 300, 256, causal(299, 0)),  // decode, D = 256 (two dims per thread)
    c(1, 16, 4, 4, 300, 64, causal(296, 0)),  // decode, 16 rows per GQA group: two row chunks
    c(1, 2, 2, 6, 0, 32, NONE),
];

#[test]
fn gpu_equals_cpu_equals_oracle_random() {
    for (n, cs) in CASES.iter().enumerate() {
        for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            let x = random(cs, 500 + n as u64, 2.0);
            check(cs, &x, dt, 1.0 / (cs.d as f32).sqrt());
        }
    }
}

#[test]
fn fully_masked_rows_and_empty_keys_are_nan() {
    for cs in [c(1, 2, 1, 10, 3, 32, causal(0, 2)), c(1, 2, 2, 1, 0, 32, NONE), c(1, 2, 2, 6, 0, 32, NONE)] {
        let y = check(&cs, &random(&cs, 1, 1.0), Dtype::F32, 0.5);
        for (row, o) in y.chunks(cs.d).enumerate() {
            let i = row % cs.tq;
            let none = (0..cs.tk).all(|j| cs.mask.visible(i, j) == Some(false));
            assert_eq!(o.iter().all(|&b| f32::from_bits(b).is_nan()), none, "row {row}");
        }
    }
}

#[test]
fn adversarial_inputs() {
    let cases = [c(1, 8, 2, 1, 300, 64, causal(299, 0)), c(1, 4, 2, 21, 150, 32, causal(129, 0)), c(1, 4, 4, 2, 97, 32, NONE)];
    for (n, cs) in cases.iter().enumerate() {
        for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            let seed = 900 + n as u64;
            // large scores (f32: ~1e30 apart; exp arguments stay <= 0)
            check(cs, &random(cs, seed, 30.0), dt, if dt == Dtype::F32 { 1e27 } else { 50.0 });
            // NaN / inf / -inf sprinkled in q, k and v
            let mut x = random(cs, seed, 2.0);
            let mut r = Rng::new(seed ^ 77);
            for buf in [&mut x.q, &mut x.k, &mut x.v] {
                let len = buf.len();
                for (val, count) in [(f32::NAN, 2), (f32::INFINITY, 2), (f32::NEG_INFINITY, 3)] {
                    for _ in 0..count {
                        buf[(r.next_u32() as usize) % len] = val;
                    }
                }
            }
            check(cs, &x, dt, 0.25);
            // whole -inf score blocks: k rows of -inf with positive q (dot = -inf), plus
            // ties and signed zeros
            let mut x = random(cs, seed, 1.0);
            x.q.iter_mut().for_each(|e| *e = e.abs() + 0.5);
            for j in 32..64.min(cs.tk) {
                for dd in 0..cs.d {
                    x.k[j * cs.d + dd] = if dd == 0 { f32::NEG_INFINITY } else { 0.0 };
                }
            }
            for e in x.v.iter_mut().step_by(5) {
                *e = -0.0;
            }
            check(cs, &x, dt, 0.25);
            // all-equal scores (ties at every max)
            let mut x = random(cs, seed, 1.0);
            x.k.iter_mut().for_each(|e| *e = 0.5);
            check(cs, &x, dt, 0.25);
        }
    }
}

/// K/V as head-strided views of a larger cache buffer (the KV-cache read path).
#[test]
fn cache_views_equal_contiguous() {
    let cs = c(1, 8, 2, 1, 200, 64, causal(199, 0));
    let x = random(&cs, 4, 1.0);
    let cap = 256;
    for dt in [Dtype::F32, Dtype::BF16] {
        let want = check(&cs, &x, dt, 0.125);
        for dev in [Device::Gpu, Device::Cpu] {
            let (q, k, v) = arrays(&cs, &x, dt, dev);
            let z = Array::from_slice(&vec![0.0; 2 * cap * 64], &[1, 2, cap, 64], dev).unwrap().astype(dt);
            let kb = Array::write_slice(&z, &k, 2, 0).slice(2, 0, cs.tk);
            let vb = Array::write_slice(&z, &v, 2, 0).slice(2, 0, cs.tk);
            assert_eq!(Array::flash_attention(&q, &kb, &vb, 0.125, cs.mask).to_bits().unwrap(), want, "{dev:?}");
        }
    }
}

/// A decode row (Tq = 1 at position p) equals row p of a prefill over the same keys, bit for
/// bit: only visible keys enter a row's result.
#[test]
fn decode_rows_equal_prefill_rows() {
    let full = c(1, 4, 2, 300, 300, 32, causal(0, 0));
    let x = random(&full, 8, 2.0);
    for dt in [Dtype::F32, Dtype::F16] {
        let pre = check(&full, &x, dt, 0.2);
        for p in [0usize, 31, 32, 127, 128, 129, 299] {
            let one = c(1, 4, 2, 1, p + 1, 32, causal(p as u32, 0));
            let mut xs = Data { q: vec![], k: vec![], v: vec![] };
            for h in 0..4 {
                xs.q.extend_from_slice(&x.q[(h * 300 + p) * 32..(h * 300 + p + 1) * 32]);
            }
            for hk in 0..2 {
                xs.k.extend_from_slice(&x.k[hk * 300 * 32..(hk * 300 + p + 1) * 32]);
                xs.v.extend_from_slice(&x.v[hk * 300 * 32..(hk * 300 + p + 1) * 32]);
            }
            let dec = check(&one, &xs, dt, 0.2);
            for h in 0..4 {
                assert_eq!(dec[h * 32..(h + 1) * 32], pre[(h * 300 + p) * 32..(h * 300 + p + 1) * 32], "{dt:?} p {p} head {h}");
            }
        }
    }
}

/// Every oracle mutant disagrees with the GPU on these inputs.
#[test]
fn mutants_are_detected() {
    let cases = [c(1, 8, 2, 1, 700, 64, causal(699, 0)), c(1, 4, 2, 24, 400, 32, causal(376, 0))];
    let mutants = [
        Mutant::ReverseBlocks,
        Mutant::UnfusedRescale,
        Mutant::RescaleAfterChain,
        Mutant::Block(16),
        Mutant::Block(64),
        Mutant::Segment(256),
        Mutant::NoDivision,
    ];
    for mu in mutants {
        let (mut caught, mut differing) = (false, 0usize);
        for (n, cs) in cases.iter().enumerate() {
            for dt in [Dtype::F32, Dtype::BF16] {
                // random scores, and scores ramping up with the key index (the running max
                // moves at every block, so every rescale step matters)
                // (score step ~0.5 per block: rescale factors well inside (0, 1))
                let mut ramp = random(cs, 60 + n as u64, 0.1);
                ramp.q.iter_mut().for_each(|e| *e = e.abs() * 10.0);
                for (e, kv) in ramp.k.iter_mut().enumerate() {
                    *kv += 0.0005 * ((e / cs.d) % cs.tk) as f32;
                }
                for x in [random(cs, 40 + n as u64, 3.0), ramp] {
                    let gpu = check(cs, &x, dt, 1.0);
                    let o = oracle(cs, 1.0, dt, &x.q, &x.k, &x.v, mu);
                    differing += o.iter().zip(&gpu).filter(|(a, b)| a != b).count();
                    caught |= o != gpu;
                }
            }
        }
        eprintln!("mutant {mu:?}: {differing} output elements differ from the GPU");
        assert!(caught, "mutant {mu:?} not detected");
    }
}

/// Flash vs default attention: close, not required equal. Prints the max relative difference.
#[test]
fn flash_is_close_to_default_attention() {
    for (cs, dt, tol) in [
        (c(1, 32, 8, 1, 2048, 128, causal(2047, 0)), Dtype::F32, 1e-5),
        (c(1, 32, 8, 1, 2048, 128, causal(2047, 0)), Dtype::BF16, 2e-2),
        (c(1, 8, 2, 64, 64, 128, causal(0, 0)), Dtype::F16, 4e-3),
    ] {
        let x = random(&cs, 21, 1.0);
        let (q, k, v) = arrays(&cs, &x, dt, Device::Gpu);
        let scale = 1.0 / (cs.d as f32).sqrt();
        let f = Array::flash_attention(&q, &k, &v, scale, cs.mask).astype(Dtype::F32).to_vec().unwrap();
        let e = Array::attention(&q, &k, &v, scale, cs.mask).astype(Dtype::F32).to_vec().unwrap();
        let (mut worst, mut diff) = (0.0f32, 0usize);
        let norm = e.iter().fold(0.0f32, |a, x| a.max(x.abs()));
        for (a, b) in f.iter().zip(&e) {
            worst = worst.max((a - b).abs() / norm);
            diff += usize::from(a.to_bits() != b.to_bits());
        }
        eprintln!("flash vs exact {dt:?} tk {}: max |diff| / max|exact| = {worst:.3e}, {diff} of {} elements differ", cs.tk, f.len());
        assert!(worst <= tol, "{dt:?}: {worst}");
    }
}

#[test]
fn flash_attention_refuses_autodiff_and_bad_shapes() {
    let cs = c(1, 2, 1, 3, 5, 8, causal(2, 0));
    let x = random(&cs, 3, 1.0);
    let (q, k, v) = arrays(&cs, &x, Dtype::F32, Device::Cpu);
    let r = rustmlx::grad::vjp(|p| Ok(vec![Array::try_flash_attention(&p[0], &p[1], &p[2], 0.5, cs.mask)?.sum(-1).sum(-1).sum(-1).sum(-1)]), &[q.clone(), k.clone(), v.clone()], &[Array::scalar(1.0, Device::Cpu).unwrap()]);
    assert!(matches!(r, Err(rustmlx::Error::Unsupported(_))), "{:?}", r.err());
    let k3 = Array::from_slice(&[0.0; 120], &[1, 3, 5, 8], Device::Cpu).unwrap();
    assert!(Array::try_flash_attention(&q, &k3, &k3, 0.5, cs.mask).is_err());
    assert!(Array::try_flash_attention(&q, &k, &v, f32::NAN, cs.mask).is_err());
}

/// A tiny random Qwen3-style model.
fn tiny_model(dev: Device, attn: rustmlx::AttnImpl) -> rustmlx::nn::LlamaModel {
    let (d, h, hkv, hd, f, vocab, layers) = (64usize, 4usize, 2usize, 32usize, 96usize, 80usize, 2usize);
    let cfg = format!(
        r#"{{"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":{layers},"num_attention_heads":{h},"num_key_value_heads":{hkv},"head_dim":{hd},
        "intermediate_size":{f},"vocab_size":{vocab},"rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":true}}"#
    );
    let config = rustmlx::nn::Config::from_json(&rustmlx::json::parse(&cfg).unwrap()).unwrap();
    let mut r = Rng::new(77);
    let mut w = std::collections::HashMap::new();
    let mut add = |name: String, shape: Vec<usize>, scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        w.insert(name, Array::from_slice(&v, &shape, dev).unwrap().astype(Dtype::BF16));
    };
    add("model.embed_tokens.weight".into(), vec![vocab, d], 1.0, 0.0);
    for i in 0..layers {
        let p = format!("model.layers.{i}");
        for (n, o, k) in [("q_proj", h * hd, d), ("k_proj", hkv * hd, d), ("v_proj", hkv * hd, d), ("o_proj", d, h * hd)] {
            add(format!("{p}.self_attn.{n}.weight"), vec![o, k], 1.0 / (k as f32).sqrt(), 0.0);
        }
        add(format!("{p}.self_attn.q_norm.weight"), vec![hd], 0.3, 1.0);
        add(format!("{p}.self_attn.k_norm.weight"), vec![hd], 0.3, 1.0);
        add(format!("{p}.mlp.gate_proj.weight"), vec![f, d], 1.0 / (d as f32).sqrt(), 0.0);
        add(format!("{p}.mlp.up_proj.weight"), vec![f, d], 1.0 / (d as f32).sqrt(), 0.0);
        add(format!("{p}.mlp.down_proj.weight"), vec![d, f], 1.0 / (f as f32).sqrt(), 0.0);
        add(format!("{p}.input_layernorm.weight"), vec![d], 0.3, 1.0);
        add(format!("{p}.post_attention_layernorm.weight"), vec![d], 0.3, 1.0);
    }
    add("model.norm.weight".into(), vec![d], 0.3, 1.0);
    let mut m = rustmlx::nn::LlamaModel::from_weights(config, &rustmlx::nn::Weights::from_arrays(w), dev).unwrap();
    assert_eq!(m.attn_impl, rustmlx::AttnImpl::Exact, "exact attention is the default");
    m.attn_impl = attn;
    m
}

/// A model in flash mode: GPU == CPU, prefill + cached decode (across segment edges) == one
/// prefill, and its logits are close to (not equal to) the default mode's.
#[test]
fn model_in_flash_mode() {
    use rustmlx::AttnImpl;
    let toks: Vec<u32> = (0..140).map(|i| (i * 13 + 5) % 80).collect();
    let mut full = vec![];
    for dev in [Device::Gpu, Device::Cpu] {
        let m = tiny_model(dev, AttnImpl::Flash);
        let g = m.forward(&toks, &mut m.new_cache(), false).unwrap().to_bits().unwrap();
        let mut cache = m.new_cache();
        let mut rows = m.forward(&toks[..120], &mut cache, false).unwrap().to_bits().unwrap();
        for &t in &toks[120..136] {
            rows.extend(m.forward(&[t], &mut cache, false).unwrap().to_bits().unwrap());
        }
        rows.extend(m.forward(&toks[136..], &mut cache, false).unwrap().to_bits().unwrap());
        assert_eq!(rows, g, "{dev:?}: cached decode != prefill in flash mode");
        full.push(g);
    }
    assert_eq!(full[0], full[1], "flash mode: GPU != CPU");
    let em = tiny_model(Device::Gpu, AttnImpl::Exact);
    let exact = em.forward(&toks, &mut em.new_cache(), false).unwrap().to_bits().unwrap();
    assert_ne!(exact, full[0], "flash is a different definition");
    let worst = exact.iter().zip(&full[0]).map(|(&a, &b)| (Dtype::BF16.load(a) - Dtype::BF16.load(b)).abs()).fold(0.0f32, f32::max);
    let top = exact.iter().map(|&a| Dtype::BF16.load(a).abs()).fold(0.0f32, f32::max);
    eprintln!("tiny model, flash vs exact bf16 logits: max |diff| = {worst} (max |logit| {top})");
    assert!(worst <= 0.02 * top, "flash vs exact logits differ by {worst}");
    // "exact" / "flash" parse; anything else is an error
    assert_eq!("flash".parse::<AttnImpl>().unwrap(), AttnImpl::Flash);
    assert!("fast".parse::<AttnImpl>().is_err());
}

/// Review fix: the cache-less training/loss path uses the default (differentiable) attention
/// even on a model set to flash, so LoRA training works on such a model.
#[test]
fn training_path_ignores_flash_mode() {
    use rustmlx::lora::{self, LoraAdapter, LoraConfig, LoraTrainer};
    let mut m = tiny_model(Device::Gpu, rustmlx::AttnImpl::Exact);
    let toks: Vec<u32> = (0..12).map(|i| (i * 7 % 50) as u32).collect();
    let exact = m.hidden_states(&toks).unwrap().to_bits().unwrap();
    m.attn_impl = rustmlx::AttnImpl::Flash;
    assert_eq!(m.hidden_states(&toks).unwrap().to_bits().unwrap(), exact, "the training path changed with flash mode");
    m.adapter = Some(LoraAdapter::new(&m, LoraConfig::default()).unwrap());
    let mut tr = LoraTrainer::new(&m, 1e-2, 0.0).unwrap();
    tr.step(&mut m, &toks, &lora::completion_mask(3, toks.len())).unwrap();
}

/// Keys are stepped in a 32-bit `uint`: a key count past `kernels::MAX_ROW` is refused when
/// the op is built, on every device, as for `try_attention` (broadcast views, so nothing is
/// allocated); the bound itself is accepted. D = 1: with D >= 4 the 2^32-1 element limit on an
/// array already keeps Tk below the bound.
#[test]
fn key_counts_past_the_index_bound_are_refused() {
    for dev in [Device::Gpu, Device::Cpu] {
        let q = Array::from_slice(&[0.0f32], &[1, 1, 1, 1], dev).unwrap();
        let kv = |tk: usize| Array::from_slice(&[0.0f32], &[1, 1, 1, 1], dev).unwrap().try_broadcast_to(&[1, 1, tk, 1]).unwrap();
        let at = |tk: usize| Array::try_flash_attention(&q, &kv(tk), &kv(tk), 0.5, AttnMask::None);
        assert!(at(kernels::MAX_ROW).is_ok(), "{dev:?}: the bound itself");
        for tk in [kernels::MAX_ROW + 1, u32::MAX as usize] {
            assert!(at(tk).is_err(), "{dev:?}: {tk} keys accepted");
        }
    }
}

/// Long rows through the tiled prefill schedule (16 rows per threadgroup, 64-key score chunks;
/// 128 threads for f32 with D <= 128, else 256): many segments and threadgroups, row chunks that wrap
/// across query heads of a GQA group, windows that start and end inside segments, rows past
/// the last threadgroup's end, and NaN / inf / -inf inputs. GPU == CPU == oracle.
#[test]
fn long_rows_tiled_prefill() {
    let cases = [
        c(1, 8, 2, 70, 1100, 128, causal(1030, 0)),  // G 4: 280 rows per group, chunks wrap heads
        c(1, 4, 1, 45, 700, 256, causal(655, 300)),  // D 256 (16-row tiles), window over segments
        c(1, 4, 4, 40, 600, 96, NONE),               // MHA, no mask, D not a power of two
        c(1, 8, 2, 33, 520, 128, causal(487, 130)),  // window starting inside a block
        c(2, 6, 3, 37, 450, 64, causal(413, 0)),     // batch 2, G 2, 74 rows per group
        c(1, 4, 2, 50, 333, 70, causal(283, 33)),    // D % 4 != 0: scalar K tail, partial dim quad
        c(1, 4, 2, 40, 300, 130, causal(260, 70)),   // 16-row tiles with D % 4 != 0
    ];
    for (n, cs) in cases.iter().enumerate() {
        for dt in [Dtype::F32, Dtype::BF16] {
            let seed = 1300 + n as u64;
            check(cs, &random(cs, seed, 2.0), dt, 1.0 / (cs.d as f32).sqrt());
            let mut x = random(cs, seed, 2.0);
            let mut r = Rng::new(seed ^ 99);
            for buf in [&mut x.q, &mut x.k, &mut x.v] {
                let len = buf.len();
                for (val, count) in [(f32::NAN, 1), (f32::INFINITY, 2), (f32::NEG_INFINITY, 2)] {
                    for _ in 0..count {
                        buf[(r.next_u32() as usize) % len] = val;
                    }
                }
            }
            check(cs, &x, dt, 0.25);
            // a whole segment of -inf scores (k = -inf on dim 0, q > 0) and a ramp of scores
            // that moves the running max at every block
            let mut x = random(cs, seed, 0.1);
            x.q.iter_mut().for_each(|e| *e = e.abs() + 0.5);
            for (e, kv) in x.k.iter_mut().enumerate() {
                let j = (e / cs.d) % cs.tk;
                *kv = if (128..256).contains(&j) && e % cs.d == 0 { f32::NEG_INFINITY } else { *kv + 0.002 * j as f32 };
            }
            check(cs, &x, dt, 1.0);
        }
    }
}

/// Decode rows (Tq = 1, the segment-split schedule plus the combine) equal the matching rows
/// of a long tiled prefill, at positions on and around block, segment and row-tile edges.
#[test]
fn decode_rows_equal_long_prefill_rows() {
    let (h, hkv, n, d) = (8usize, 2usize, 700usize, 128usize);
    let full = c(1, h, hkv, n, n, d, causal(0, 0));
    let x = random(&full, 31, 2.0);
    let pre = check(&full, &x, Dtype::BF16, 0.125);
    for p in [31usize, 32, 63, 64, 255, 256, 511, 600, 699] {
        let one = c(1, h, hkv, 1, p + 1, d, causal(p as u32, 0));
        let mut xs = Data { q: vec![], k: vec![], v: vec![] };
        for hh in 0..h {
            xs.q.extend_from_slice(&x.q[(hh * n + p) * d..(hh * n + p + 1) * d]);
        }
        for hk in 0..hkv {
            xs.k.extend_from_slice(&x.k[hk * n * d..(hk * n + p + 1) * d]);
            xs.v.extend_from_slice(&x.v[hk * n * d..(hk * n + p + 1) * d]);
        }
        let dec = check(&one, &xs, Dtype::BF16, 0.125);
        for hh in 0..h {
            assert_eq!(dec[hh * d..(hh + 1) * d], pre[(hh * n + p) * d..(hh * n + p + 1) * d], "p {p} head {hh}");
        }
    }
}

/// Tile and vector-width boundaries of the prefill schedule (16-row tiles, 4-dim value quads,
/// 8-wide K batches, 64-key chunks): D at and around multiples of 4 and 8, row counts per GQA
/// group just below, at and above a tile, and Tk at and around chunk edges.
#[test]
fn tile_and_vector_boundaries() {
    for (n, &d) in [4usize, 8, 12, 20, 36].iter().enumerate() {
        for (tq, g) in [(5usize, 3usize), (8, 2), (17, 1), (11, 3), (33, 1)] {
            for tk in [tq, 63 + tq, 64 + tq, 129 + tq] {
                let cs = c(1, g * 2, 2, tq, tk, d, causal((tk - tq) as u32, 0));
                for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
                    check(&cs, &random(&cs, 1700 + n as u64 + tk as u64, 2.0), dt, 0.5);
                }
            }
        }
    }
}

/// Head dims 257..=512 (docs/FP_CONTRACT_FLASH_KV.md "Head dims above 256"): DC = 4 dims per
/// decode thread and 8-row prefill tiles of one 128-key chunk per segment. Decode (Tq 1..4, up to
/// 8 rows per GQA group, several segments, windows) and prefill (row tiles wrapping query heads,
/// partial tiles, D % 4 != 0 and D % 8 != 0) against the oracle, in every dtype and a 16-bit KV
/// store under f32 queries; NaN / inf inputs; decode rows == prefill rows. GPU == CPU == oracle.
#[test]
fn wide_head_dims_decode() {
    wide_cases(&[
        c(1, 8, 1, 1, 450, 512, causal(449, 0)),   // decode, G 8 (R 8), 4 segments + combine
        c(1, 4, 2, 4, 300, 512, causal(296, 0)),   // decode, G 2 x Tq 4, 3 segments
        c(1, 2, 2, 1, 100, 512, causal(99, 0)),    // decode, one segment (mode 1)
        c(1, 4, 1, 3, 600, 384, causal(597, 200)), // decode, window, D 384
        c(1, 4, 4, 2, 200, 300, causal(198, 0)),   // MHA decode, D 300
    ]);
}

#[test]
fn wide_head_dims_prefill() {
    wide_cases(&[
        c(1, 8, 2, 21, 300, 512, causal(279, 0)),  // prefill, 8-row tiles wrap query heads
        c(1, 4, 2, 37, 400, 512, causal(363, 150)), // prefill, window starting inside a block
        c(2, 2, 1, 9, 140, 512, NONE),             // prefill, no mask, batch 2, partial tile
        c(1, 2, 1, 20, 300, 257, causal(280, 0)),  // D 257: one dim in the last quad, scalar K tail
        c(1, 4, 2, 13, 270, 510, causal(257, 33)), // D % 8 != 0, partial dim quad
    ]);
}

fn wide_cases(cases: &[Case]) {
    for (n, cs) in cases.iter().enumerate() {
        let n = n + cs.tq * 1000;
        for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            let seed = 2100 + n as u64;
            check(cs, &random(cs, seed, 2.0), dt, 1.0 / (cs.d as f32).sqrt());
            let mut x = random(cs, seed, 2.0);
            let mut r = Rng::new(seed ^ 55);
            for buf in [&mut x.q, &mut x.k, &mut x.v] {
                let len = buf.len();
                for (val, count) in [(f32::NAN, 1), (f32::INFINITY, 2), (f32::NEG_INFINITY, 2)] {
                    for _ in 0..count {
                        buf[(r.next_u32() as usize) % len] = val;
                    }
                }
            }
            check(cs, &x, dt, 0.25);
        }
        // f32 queries over a bf16 / f16 KV store: the oracle over the store's values in f32
        for kv in [Dtype::BF16, Dtype::F16] {
            let mut x = random(cs, 2200 + n as u64, 2.0);
            for e in x.k.iter_mut().chain(x.v.iter_mut()) {
                *e = kv.load(kv.store(*e));
            }
            let mut out = vec![];
            for dev in [Device::Gpu, Device::Cpu] {
                let (q, k, v) = arrays(cs, &x, Dtype::F32, dev);
                let (k, v) = (k.astype(kv), v.astype(kv));
                out.push(Array::flash_attention(&q, &k, &v, 0.0625, cs.mask).to_bits().unwrap());
            }
            assert_eq!(out[0], out[1], "f32 over {kv:?} GPU != CPU: {cs:?}");
            assert_eq!(out[0], oracle(cs, 0.0625, Dtype::F32, &x.q, &x.k, &x.v, Mutant::None), "f32 over {kv:?} != oracle: {cs:?}");
        }
    }
}

/// Decode rows (Tq 1) == the matching rows of a long prefill at D 512.
#[test]
fn wide_head_dims_decode_rows_equal_prefill_rows() {
    let (h, hkv, len, d) = (4usize, 1usize, 300usize, 512usize);
    let full = c(1, h, hkv, len, len, d, causal(0, 0));
    let x = random(&full, 2300, 2.0);
    let pre = check(&full, &x, Dtype::BF16, 0.0625);
    for p in [0usize, 31, 127, 128, 255, 299] {
        let one = c(1, h, hkv, 1, p + 1, d, causal(p as u32, 0));
        let mut xs = Data { q: vec![], k: x.k[..(p + 1) * d].to_vec(), v: x.v[..(p + 1) * d].to_vec() };
        for hh in 0..h {
            xs.q.extend_from_slice(&x.q[(hh * len + p) * d..(hh * len + p + 1) * d]);
        }
        let dec = check(&one, &xs, Dtype::BF16, 0.0625);
        for hh in 0..h {
            assert_eq!(dec[hh * d..(hh + 1) * d], pre[(hh * len + p) * d..(hh * len + p + 1) * d], "p {p} head {hh}");
        }
    }
}

/// Every oracle mutant disagrees with the GPU at D 512, decode and prefill.
#[test]
fn wide_head_dims_mutants_are_detected() {
    let cases = [c(1, 4, 1, 1, 450, 512, causal(449, 0)), c(1, 4, 2, 24, 400, 512, causal(376, 0))];
    let mutants = [Mutant::ReverseBlocks, Mutant::UnfusedRescale, Mutant::RescaleAfterChain, Mutant::Block(16), Mutant::Block(64), Mutant::Segment(256), Mutant::NoDivision];
    let mut caught = [false; 7];
    for (n, cs) in cases.iter().enumerate() {
        for dt in [Dtype::F32, Dtype::BF16] {
            let mut ramp = random(cs, 2400 + n as u64, 0.1);
            ramp.q.iter_mut().for_each(|e| *e = e.abs() * 10.0);
            for (e, kv) in ramp.k.iter_mut().enumerate() {
                *kv += 0.0002 * ((e / cs.d) % cs.tk) as f32;
            }
            for x in [random(cs, 2500 + n as u64, 3.0), ramp] {
                let gpu = check(cs, &x, dt, 0.5);
                for (k, &mu) in mutants.iter().enumerate() {
                    caught[k] |= oracle(cs, 0.5, dt, &x.q, &x.k, &x.v, mu) != gpu;
                }
            }
        }
    }
    for (mu, hit) in mutants.iter().zip(caught) {
        assert!(hit, "mutant {mu:?} not detected at D 512");
    }
}

/// `try_fast_flash_attention` calls that the T1 kernels do not take at D 257..=512 (a D outside
/// {64, 128, 256, 512}) run T2 flash on the GPU: GPU == CPU (`flash::run_cpu`) == the oracle.
#[test]
fn wide_fast_flash_fallback_is_flash() {
    for (n, cs) in [
        c(1, 4, 2, 20, 300, 300, causal(280, 0)), // D 300: prefill
        c(1, 8, 2, 1, 400, 384, causal(399, 64)), // D 384: decode, window
        c(1, 4, 1, 8, 200, 320, causal(192, 0)),  // D 320: Tq 8
        c(2, 2, 2, 3, 100, 320, NONE),            // D 320: decode, Tk 100
    ]
    .iter()
    .enumerate()
    {
        for dt in [Dtype::F32, Dtype::BF16] {
            let x = random(cs, 2600 + n as u64, 2.0);
            let mut out = vec![];
            for dev in [Device::Gpu, Device::Cpu] {
                let (q, k, v) = arrays(cs, &x, dt, dev);
                out.push(Array::try_fast_flash_attention(&q, &k, &v, 0.0625, cs.mask).unwrap().to_bits().unwrap());
            }
            assert_eq!(out[0], out[1], "{dt:?} GPU != CPU: {cs:?}");
            assert_eq!(out[0], oracle(cs, 0.0625, dt, &x.q, &x.k, &x.v, Mutant::None), "{dt:?} != oracle: {cs:?}");
        }
    }
}
