#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! LoRA / QLoRA (docs/FP_CONTRACT.md "LoRA"): the B = 0 identity on dense, MLX-quantised and
//! GGUF-quantised synthetic models (GPU and CPU), -0 preservation in one adapted layer,
//! deterministic fine-tuning (losses, gradient norms and adapter bits identical on GPU, CPU
//! and across runs), gradients against a hand-written graph and finite differences, the
//! loss against a host oracle, PEFT save/load round trips and malformed adapters.

use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::grad::value_and_grad;
use rustmlx::lora::{self, LoraAdapter, LoraConfig, LoraLayer, LoraTrainer, Module, Targets};
use rustmlx::nn::{Config, FeedForward, Linear, LlamaModel, Projections, Weights};
use rustmlx::{Array, AttnMask, Device, Error, GgufFormat, GgufWeight, json, optim, quantize, safetensors};
use std::collections::HashMap;
use std::path::PathBuf;

const V: usize = 96;
const L: usize = 2;
const THETA: f64 = 1_000_000.0;
const EPS: f32 = 1e-6;

#[derive(Copy, Clone, Debug)]
struct Dims {
    d: usize,
    h: usize,
    hkv: usize,
    hd: usize,
    f: usize,
}
const SMALL: Dims = Dims { d: 64, h: 4, hkv: 2, hd: 32, f: 128 };
/// Every matmul K a multiple of 256 (k-quants).
const WIDE: Dims = Dims { d: 256, h: 4, hkv: 2, hd: 64, f: 512 };

#[derive(Copy, Clone, Debug, PartialEq)]
enum Kind {
    /// Qwen3 style (q/k norms, tied), f32 weights
    DenseF32,
    /// Qwen3 style, bf16
    DenseBf16,
    /// Qwen2 style (q/k/v biases, separate lm_head), bf16
    Qwen2Bf16,
    /// MLX affine 4-bit (group 32), bf16 scales
    Mlx4,
    /// GGUF Q8_0 for every matrix (embedding included): f32 activations
    GgufQ8,
    /// A Q4_K_M-like mix (Q6_K / Q8_0 / Q4_K) at WIDE dims
    GgufKQuant,
}

impl Kind {
    fn dims(self) -> Dims {
        if self == Kind::GgufKQuant { WIDE } else { SMALL }
    }
    fn qwen2(self) -> bool {
        self == Kind::Qwen2Bf16
    }
}

fn synth(k: Kind, seed: u64) -> Vec<(String, Vec<f32>, Vec<usize>)> {
    let Dims { d, h, hkv, hd, f } = k.dims();
    let mut r = Rng::new(seed);
    let mut t = vec![];
    let mut add = |name: String, shape: Vec<usize>, scale: f32, center: f32| {
        let n = shape.iter().product();
        t.push((name, (0..n).map(|_| center + r.uniform(-scale, scale)).collect(), shape));
    };
    add("model.embed_tokens.weight".into(), vec![V, d], 1.0, 0.0);
    for i in 0..L {
        let p = format!("model.layers.{i}");
        for (n, o, kk) in [("q_proj", h * hd, d), ("k_proj", hkv * hd, d), ("v_proj", hkv * hd, d), ("o_proj", d, h * hd)] {
            add(format!("{p}.self_attn.{n}.weight"), vec![o, kk], 1.0 / (kk as f32).sqrt(), 0.0);
            if k.qwen2() && n != "o_proj" {
                add(format!("{p}.self_attn.{n}.bias"), vec![o], 0.1, 0.0);
            }
        }
        if !k.qwen2() {
            add(format!("{p}.self_attn.q_norm.weight"), vec![hd], 0.3, 1.0);
            add(format!("{p}.self_attn.k_norm.weight"), vec![hd], 0.3, 1.0);
        }
        add(format!("{p}.mlp.gate_proj.weight"), vec![f, d], 1.0 / (d as f32).sqrt(), 0.0);
        add(format!("{p}.mlp.up_proj.weight"), vec![f, d], 1.0 / (d as f32).sqrt(), 0.0);
        add(format!("{p}.mlp.down_proj.weight"), vec![d, f], 1.0 / (f as f32).sqrt(), 0.0);
        add(format!("{p}.input_layernorm.weight"), vec![d], 0.3, 1.0);
        add(format!("{p}.post_attention_layernorm.weight"), vec![d], 0.3, 1.0);
    }
    add("model.norm.weight".into(), vec![d], 0.3, 1.0);
    if k.qwen2() {
        add("lm_head.weight".into(), vec![V, d], 1.0 / (d as f32).sqrt(), 0.0);
    }
    t
}

fn config(k: Kind) -> Config {
    let Dims { d, h, hkv, hd, f } = k.dims();
    let q = if k == Kind::Mlx4 { r#","quantization":{"group_size":32,"bits":4,"mode":"affine"}"# } else { "" };
    let text = format!(
        r#"{{"hidden_size":{d},"num_hidden_layers":{L},"num_attention_heads":{h},"num_key_value_heads":{hkv},"head_dim":{hd},
        "intermediate_size":{f},"vocab_size":{V},"rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":{}{q}}}"#,
        !k.qwen2()
    );
    Config::from_json(&json::parse(&text).unwrap()).unwrap()
}

fn q8_0_blocks(r: &mut Rng, rows: usize, k: usize) -> Vec<u8> {
    let mut out = vec![];
    for _ in 0..rows * k / 32 {
        out.extend((Dtype::F16.store(r.uniform(1.0 / 512.0, 1.0 / 64.0)) as u16).to_le_bytes());
        out.extend((0..32).map(|_| (r.next_u32() & 0xff) as u8));
    }
    out
}

fn q4_k_blocks(r: &mut Rng, rows: usize, k: usize) -> Vec<u8> {
    let mut out = vec![];
    for _ in 0..rows * k / 256 {
        for _ in 0..2 {
            out.extend((Dtype::F16.store(r.uniform(1.0 / 4096.0, 1.0 / 1024.0)) as u16).to_le_bytes());
        }
        out.extend((0..140).map(|_| (r.next_u32() & 0xff) as u8));
    }
    out
}

fn q6_k_blocks(r: &mut Rng, rows: usize, k: usize) -> Vec<u8> {
    let mut out = vec![];
    for _ in 0..rows * k / 256 {
        out.extend((0..192).map(|_| (r.next_u32() & 0xff) as u8));
        out.extend((0..16).map(|_| ((r.next_u32() % 33) as i32 - 16) as i8 as u8));
        out.extend((Dtype::F16.store(r.uniform(1.0 / 4096.0, 1.0 / 1024.0)) as u16).to_le_bytes());
    }
    out
}

/// The synthetic model of kind `k` on `dev` (the same weights on every device).
fn build(k: Kind, dev: Device) -> LlamaModel {
    build_weights(k, dev).1
}

fn build_weights(k: Kind, dev: Device) -> (Weights, LlamaModel) {
    let t = synth(k, 400 + k as u64);
    let mut arrays = HashMap::new();
    let mut gguf = HashMap::new();
    let mut r = Rng::new(77);
    for (n, v, shape) in &t {
        let a = Array::from_slice(v, shape, dev).unwrap();
        let base = n.trim_end_matches(".weight").to_string();
        match k {
            Kind::DenseF32 => {
                arrays.insert(n.clone(), a);
            }
            Kind::DenseBf16 | Kind::Qwen2Bf16 => {
                arrays.insert(n.clone(), a.astype(Dtype::BF16));
            }
            Kind::Mlx4 if shape.len() == 2 => {
                let (wq, sc, bi) = quantize(&a.astype(Dtype::BF16), 32, 4).unwrap();
                arrays.insert(n.clone(), wq);
                arrays.insert(format!("{base}.scales"), sc);
                arrays.insert(format!("{base}.biases"), bi);
            }
            Kind::Mlx4 => {
                arrays.insert(n.clone(), a.astype(Dtype::BF16));
            }
            Kind::GgufQ8 | Kind::GgufKQuant if shape.len() == 2 => {
                let fmt = if k == Kind::GgufQ8 {
                    GgufFormat::Q8_0
                } else if ["embed_tokens", "v_proj", "down_proj"].iter().any(|p| n.contains(p)) {
                    GgufFormat::Q6K
                } else if n.contains("o_proj") {
                    GgufFormat::Q8_0
                } else {
                    GgufFormat::Q4K
                };
                let raw = match fmt {
                    GgufFormat::Q8_0 => q8_0_blocks(&mut r, shape[0], shape[1]),
                    GgufFormat::Q4K => q4_k_blocks(&mut r, shape[0], shape[1]),
                    GgufFormat::Q6K => q6_k_blocks(&mut r, shape[0], shape[1]),
                    other => unreachable!("{other:?}"),
                };
                gguf.insert(n.clone(), GgufWeight::from_blocks(&raw, fmt, shape, dev).unwrap());
            }
            Kind::GgufQ8 | Kind::GgufKQuant => {
                arrays.insert(n.clone(), a);
            }
        }
    }
    let w = Weights::from_parts(arrays, gguf);
    let m = LlamaModel::from_weights(config(k), &w, dev).unwrap();
    (w, m)
}

const KINDS: [Kind; 6] = [Kind::DenseF32, Kind::DenseBf16, Kind::Qwen2Bf16, Kind::Mlx4, Kind::GgufQ8, Kind::GgufKQuant];
const TOKENS: [u32; 11] = [3, 17, 95, 0, 42, 42, 7, 60, 1, 88, 5];

fn bits(a: &Array) -> Vec<u32> {
    a.to_bits().unwrap()
}

fn logits(m: &LlamaModel, tokens: &[u32]) -> Vec<u32> {
    bits(&m.forward(tokens, &mut m.new_cache(), false).unwrap())
}

/// Every module, rank 4 for attention and 2 for the MLP, a non-trivial alpha (scale 1.5 / 3.5).
fn all_modules() -> LoraConfig {
    LoraConfig { r: 4, alpha: 6.0, rank_pattern: vec![("mlp.gate_proj".into(), 2), ("up_proj".into(), 2), ("down_proj".into(), 2)], alpha_pattern: vec![("mlp.down_proj".into(), 7.0)], seed: 5, ..LoraConfig::default() }.with_mlp()
}

/// Replace every B with seeded random values (a trained-looking adapter).
fn randomise_b(m: &mut LlamaModel, seed: u64, scale: f32) {
    let ad = m.adapter.as_mut().unwrap();
    let mut r = Rng::new(seed);
    let p: Vec<Array> = ad
        .params()
        .into_iter()
        .enumerate()
        .map(|(i, p)| {
            if i % 2 == 0 {
                p
            } else {
                let v: Vec<f32> = (0..p.size()).map(|_| r.uniform(-scale, scale)).collect();
                Array::from_slice(&v, p.shape(), p.device()).unwrap()
            }
        })
        .collect();
    ad.set_params(p).unwrap();
}

// ---- the B = 0 identity ------------------------------------------------------------------

#[test]
fn zero_b_adapters_give_the_base_logits_bit_for_bit() {
    for k in KINDS {
        let mut per_dev = vec![];
        for dev in [Device::Gpu, Device::Cpu] {
            let mut m = build(k, dev);
            let base = logits(&m, &TOKENS);
            m.adapter = Some(LoraAdapter::new(&m, all_modules()).unwrap());
            assert_eq!(logits(&m, &TOKENS), base, "{k:?} {dev:?}: B = 0 adapters changed the logits");
            // the training path (no KV cache, rows selected after the decoder) gives the same rows
            let h = m.hidden_states(&TOKENS).unwrap();
            assert_eq!(bits(&m.logits_from_hidden(&h).unwrap()), base, "{k:?} {dev:?}: no-cache path differs");
            let rows = Array::from_indices(&[7, 2], &[2], dev).unwrap();
            let picked = bits(&m.logits_from_hidden(&h.take_rows(&rows)).unwrap());
            let vocab = base.len() / TOKENS.len();
            assert_eq!(picked, [&base[7 * vocab..8 * vocab], &base[2 * vocab..3 * vocab]].concat(), "{k:?}: gathered rows differ");
            per_dev.push(base);
        }
        assert_eq!(per_dev[0], per_dev[1], "{k:?}: GPU != CPU");
    }
}

/// One adapted layer whose base output contains -0 (each chain flushes a tiny negative
/// product): with B = 0 the output keeps every bit, -0 included. (The naive
/// `base + s * (h @ B^T)` turns -0 into +0 and fails here.)
#[test]
fn zero_b_preserves_negative_zero() {
    let (n_out, n_in, r) = (6, 16, 3);
    let mut rng = Rng::new(9);
    let mut w: Vec<f32> = (0..n_out * n_in).map(|_| rng.uniform(-1.0, 1.0)).collect();
    w[..n_in].iter_mut().for_each(|x| *x = -1e-20); // row 0: tiny negative products -> -0
    w[n_in..2 * n_in].iter_mut().for_each(|x| *x = 1e-20); // row 1: +0
    let mut x: Vec<f32> = (0..2 * n_in).map(|_| rng.uniform(-1.0, 1.0)).collect();
    x[..n_in].iter_mut().for_each(|v| *v = 1e-20);
    let a: Vec<f32> = (0..r * n_in).map(|_| rng.uniform(-1.0, 1.0)).collect();
    for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
        let mut per_dev = vec![];
        for dev in [Device::Gpu, Device::Cpu] {
            let xa = Array::from_slice(&x, &[1, 2, n_in], dev).unwrap().astype(dt);
            let lin = Linear::Dense { w: Array::from_slice(&w, &[n_out, n_in], dev).unwrap().astype(dt), bias: None };
            let base = lin.forward(&xa).unwrap();
            let bb = bits(&base);
            if dt != Dtype::F16 {
                // f16 cannot hold 1e-20: the row is a zero input instead
                assert!(bb[0] == 0x8000_0000 || bb[0] == 0x8000, "{dt:?}: the base output has a -0: {:#x}", bb[0]);
            }
            let layer = LoraLayer { a: Array::from_slice(&a, &[r, n_in], dev).unwrap(), b: Array::scalar(0.0, dev).unwrap().broadcast_to(&[n_out, r]).contiguous(), scale: 2.0 };
            let y = layer.apply(&xa.astype(Dtype::F32), &base).unwrap();
            assert_eq!(y.dtype(), dt);
            assert_eq!(bits(&y), bb, "{dt:?} {dev:?}: adapted output differs from the base");
            per_dev.push(bb);
        }
        assert_eq!(per_dev[0], per_dev[1]);
    }
}

/// Adapters on stacked (fused q/k/v, gate/up) and separate projections give the same bits.
#[test]
fn stacked_and_separate_projections_agree_with_adapters() {
    for k in [Kind::DenseBf16, Kind::Mlx4] {
        let dev = Device::Gpu;
        let (w, mut fused) = build_weights(k, dev);
        assert!(matches!(fused.layers[0].attn.qkv, Projections::Fused { .. }), "{k:?}: stacked at load");
        let (_, mut sep) = build_weights(k, dev);
        let q = sep.config.quantization.clone();
        for (i, layer) in sep.layers.iter_mut().enumerate() {
            let l = |n: &str| Linear::load(&w, &format!("model.layers.{i}.{n}"), q.as_ref()).unwrap();
            layer.attn.qkv = Projections::Separate(vec![l("self_attn.q_proj"), l("self_attn.k_proj"), l("self_attn.v_proj")]);
            let FeedForward::Dense(mlp) = &mut layer.mlp else { panic!("dense MLP") };
            mlp.gate_up = Projections::Separate(vec![l("mlp.gate_proj"), l("mlp.up_proj")]);
        }
        for m in [&mut fused, &mut sep] {
            m.adapter = Some(LoraAdapter::new(m, all_modules()).unwrap());
            randomise_b(m, 3, 0.05);
        }
        assert_eq!(logits(&fused, &TOKENS), logits(&sep, &TOKENS), "{k:?}: stacked != separate");
    }
}

// ---- loss ----------------------------------------------------------------------------------

/// The loss equals a host oracle: per-target NLL from the full cached forward's logits, then
/// `reference::reduce`'s tree sum and one `reference::ops::div` by the target count.
#[test]
fn loss_matches_host_oracle_and_mask_rules() {
    for dev in [Device::Gpu, Device::Cpu] {
        let mut m = build(Kind::Qwen2Bf16, dev);
        m.adapter = Some(LoraAdapter::new(&m, all_modules()).unwrap());
        randomise_b(&mut m, 4, 0.05);
        let t = TOKENS.len();
        let mask = lora::completion_mask(4, t);
        let mut odd = mask.clone();
        odd[6] = false; // a hole in the targets
        for mk in [&mask, &odd] {
            let got = lora::loss(&m, &TOKENS, mk).unwrap();
            assert_eq!(got.shape(), &[] as &[usize]);
            let lp = m.forward(&TOKENS[..t - 1], &mut m.new_cache(), false).unwrap().astype(Dtype::F32).try_log_softmax(-1).unwrap().to_vec().unwrap();
            let nll: Vec<f32> = (1..t).filter(|&i| mk[i]).map(|i| f32::from_bits(lp[(i - 1) * V + TOKENS[i] as usize].to_bits() ^ 0x8000_0000)).collect();
            let want = reference::ops::div(reference::reduce::sum_row_f32(&nll), nll.len() as f32);
            assert_eq!(got.to_vec().unwrap()[0].to_bits(), want.to_bits(), "{dev:?}: loss != oracle");
            // the mutants: dividing by all positions, or including a prompt position, differ
            let by_t = reference::ops::div(reference::reduce::sum_row_f32(&nll), (t - 1) as f32);
            assert_ne!(by_t.to_bits(), want.to_bits());
        }
        let mut with_prompt = mask.clone();
        with_prompt[2] = true;
        assert_ne!(bits(&lora::loss(&m, &TOKENS, &with_prompt).unwrap()), bits(&lora::loss(&m, &TOKENS, &mask).unwrap()));
        // a masked position's token is context only: changing it changes the loss through the
        // context, but its own prediction never enters (checked via the last masked target)
        let mut toks = TOKENS;
        toks[t - 1] = 50;
        let mut m2 = mask.clone();
        m2[t - 1] = false;
        assert_eq!(bits(&lora::loss(&m, &toks, &m2).unwrap()), bits(&lora::loss(&m, &TOKENS, &m2).unwrap()), "an untargeted last token entered the loss");
        // errors
        let bad = |mk: &[bool]| lora::loss(&m, &TOKENS, mk).unwrap_err();
        assert!(matches!(bad(&[true; 11]), Error::InvalidArgument(_)));
        assert!(matches!(bad(&[false; 11]), Error::InvalidArgument(_)));
        assert!(matches!(bad(&[false; 3]), Error::InvalidArgument(_)));
    }
}

// ---- gradients -------------------------------------------------------------------------------

fn dense_w(l: &Linear) -> Array {
    match l {
        Linear::Dense { w, .. } => w.clone(),
        _ => panic!("dense model expected"),
    }
}

/// An independent forward + loss written from primitive ops (docs/FP_CONTRACT.md "LoRA"),
/// using the model's (stacked, f32) weights and the adapter's arrays.
fn hand_loss(m: &LlamaModel, tokens: &[u32], mask: &[bool]) -> rustmlx::Result<Array> {
    let Dims { d, h, hkv, hd, f } = SMALL;
    let dev = m.device;
    let ad = m.adapter.as_ref().unwrap();
    let t = tokens.len() - 1;
    let emb = dense_w(m.embed.linear());
    let s = |v: f32| Array::scalar(v, dev).unwrap();
    let adapt = |y: Array, x32: &Array, i: usize, mo: Module| -> Array {
        match ad.get(i, mo) {
            None => y,
            Some(l) => {
                let u = x32.matmul(&l.a.t()).matmul(&l.b.try_neg().unwrap().t());
                &y - &(&u * &s(l.scale))
            }
        }
    };
    let mut x = emb.take_rows(&Array::from_indices(&tokens[..t], &[t], dev)?).reshape(&[1, t, d]);
    let (cos, sin) = rustmlx::rope_tables(0, t, hd, THETA, 1.0, dev)?;
    for (i, b) in m.layers.iter().enumerate() {
        let x1 = x.rms_norm(&b.input_norm.weight, EPS);
        let Projections::Fused { layer, .. } = &b.attn.qkv else { panic!("stacked") };
        let y = x1.matmul(&dense_w(layer).t());
        let (nq, nk) = (h * hd, hkv * hd);
        let yq = adapt(y.slice(-1, 0, nq), &x1, i, Module::Q);
        let yk = adapt(y.slice(-1, nq, nq + nk), &x1, i, Module::K);
        let yv = adapt(y.slice(-1, nq + nk, nq + 2 * nk), &x1, i, Module::V);
        let heads = |y: &Array, n: usize, w: Option<&Array>| {
            let y = y.reshape(&[1, t, n, hd]);
            let y = match w {
                Some(w) => y.rms_norm(w, EPS),
                None => y,
            };
            y.transpose(&[0, 2, 1, 3])
        };
        let q = heads(&yq, h, b.attn.q_norm.as_ref().map(|n| &n.weight)).rope(&cos, &sin, false);
        let k = heads(&yk, hkv, b.attn.k_norm.as_ref().map(|n| &n.weight)).rope(&cos, &sin, false);
        let v = heads(&yv, hkv, None);
        let o = Array::attention(&q, &k, &v, 1.0 / (hd as f32).sqrt(), AttnMask::Causal { offset: 0, window: 0 });
        let o = o.transpose(&[0, 2, 1, 3]).reshape(&[1, t, h * hd]);
        let yo = adapt(o.matmul(&dense_w(&b.attn.o).t()), &o, i, Module::O);
        x = &x + &yo;
        let x2 = x.rms_norm(&b.post_attn_norm.weight, EPS);
        let FeedForward::Dense(mlp) = &b.mlp else { panic!("dense MLP") };
        let Projections::Fused { layer, .. } = &mlp.gate_up else { panic!("stacked") };
        let gu = x2.matmul(&dense_w(layer).t());
        let g = adapt(gu.slice(-1, 0, f), &x2, i, Module::Gate);
        let u = adapt(gu.slice(-1, f, 2 * f), &x2, i, Module::Up);
        let sw = Array::swiglu(&g, &u);
        let yd = adapt(sw.matmul(&dense_w(&mlp.down).t()), &sw, i, Module::Down);
        x = &x + &yd;
    }
    let rows: Vec<u32> = (1..tokens.len()).filter(|&i| mask[i]).map(|i| (i - 1) as u32).collect();
    let ids: Vec<u32> = (1..tokens.len()).filter(|&i| mask[i]).map(|i| tokens[i]).collect();
    let n = rows.len();
    let xr = x.reshape(&[t, d]).take_rows(&Array::from_indices(&rows, &[n], dev)?);
    let logits = xr.rms_norm(&m.norm.weight, EPS).matmul(&emb.t());
    let lp = logits.try_log_softmax(-1)?.try_take_along_last(&Array::from_indices(&ids, &[n], dev)?)?;
    Ok(&lp.try_neg()?.sum(-1) / &s(n as f32))
}

#[test]
fn gradients_match_hand_graph_and_finite_differences() {
    let mask = lora::completion_mask(3, TOKENS.len());
    let mut per_dev = vec![];
    for dev in [Device::Gpu, Device::Cpu] {
        let mut m = build(Kind::DenseF32, dev);
        m.adapter = Some(LoraAdapter::new(&m, all_modules()).unwrap());
        randomise_b(&mut m, 6, 0.1);
        let params = m.adapter.as_ref().unwrap().params();
        let (l, g) = value_and_grad(|_| lora::loss(&m, &TOKENS, &mask), &params).unwrap();
        let (lh, gh) = value_and_grad(|_| hand_loss(&m, &TOKENS, &mask), &params).unwrap();
        assert_eq!(bits(&l), bits(&lh), "{dev:?}: loss != hand graph");
        let gb: Vec<Vec<u32>> = g.iter().map(bits).collect();
        assert_eq!(gb, gh.iter().map(bits).collect::<Vec<_>>(), "{dev:?}: gradients != hand graph");
        assert!(g.iter().all(|x| x.to_vec().unwrap().iter().any(|v| *v != 0.0)), "every adapter tensor gets a gradient");
        per_dev.push(gb);
    }
    assert_eq!(per_dev[0], per_dev[1], "GPU != CPU gradients");
    // T3: central finite differences on a few entries of every tensor of layer 1 and layer 0's q
    let dev = Device::Gpu;
    let mut m = build(Kind::DenseF32, dev);
    m.adapter = Some(LoraAdapter::new(&m, all_modules()).unwrap());
    randomise_b(&mut m, 6, 0.1);
    let params = m.adapter.as_ref().unwrap().params();
    let host: Vec<Vec<f32>> = params.iter().map(|p| p.to_vec().unwrap()).collect();
    let g = value_and_grad(|_| lora::loss(&m, &TOKENS, &mask), &params).unwrap().1;
    let gv: Vec<Vec<f32>> = g.iter().map(|x| x.to_vec().unwrap()).collect();
    let hstep = 1e-2f32;
    let mut checked = 0;
    for p in (0..2).chain(14..params.len()) {
        for e in [0, host[p].len() / 3, host[p].len() - 1] {
            let mut eval_at = |delta: f32| {
                let mut ps: Vec<Array> = params.clone();
                let mut v = host[p].clone();
                v[e] += delta;
                ps[p] = Array::from_slice(&v, params[p].shape(), dev).unwrap();
                m.adapter.as_mut().unwrap().set_params(ps).unwrap();
                lora::loss(&m, &TOKENS, &mask).unwrap().to_vec().unwrap()[0]
            };
            let fd = (eval_at(hstep) - eval_at(-hstep)) / (2.0 * hstep);
            let ad = gv[p][e];
            assert!((ad - fd).abs() <= 2e-2 * (1.0 + fd.abs()), "param {p}[{e}]: autodiff {ad} vs finite difference {fd}");
            checked += 1;
        }
    }
    assert!(checked >= 30);
}

/// Fresh adapters (B = 0): every dA is exactly +0, dB is not; the frozen quantised weights get
/// no gradient; after one AdamW step dA is nonzero.
#[test]
fn zero_b_gradients() {
    let mask = lora::completion_mask(3, TOKENS.len());
    for k in [Kind::Mlx4, Kind::GgufQ8, Kind::DenseBf16] {
        let mut m = build(k, Device::Gpu);
        m.adapter = Some(LoraAdapter::new(&m, all_modules()).unwrap());
        let params = m.adapter.as_ref().unwrap().params();
        // the frozen weights of layer 0's q projection as extra primals
        let frozen: Vec<Array> = match &m.layers[0].attn.qkv {
            Projections::Fused { layer: Linear::Quantized { wq, scales, biases, .. }, .. } => vec![wq.clone(), scales.clone(), biases.clone()],
            Projections::Separate(ls) => match &ls[0] {
                Linear::Gguf { w, .. } => {
                    let (a, b) = w.planes();
                    vec![a.clone(), b.clone()]
                }
                _ => panic!(),
            },
            Projections::Fused { layer: Linear::Dense { .. }, .. } => vec![],
            _ => panic!(),
        };
        let all: Vec<Array> = params.iter().chain(&frozen).cloned().collect();
        let (_, g) = value_and_grad(|_| lora::loss(&m, &TOKENS, &mask), &all).unwrap();
        let ga: Vec<Array> = g[..params.len()].iter().step_by(2).cloned().collect();
        let gb: Vec<Array> = g[1..params.len()].iter().step_by(2).cloned().collect();
        for a in &ga {
            assert!(bits(a).iter().all(|&b| b == 0), "{k:?}: dA is not exactly +0");
        }
        assert!(optim::grad_norm(&gb).unwrap().to_vec().unwrap()[0] > 0.0, "{k:?}: dB norm is 0");
        for fz in &g[params.len()..] {
            assert!(bits(fz).iter().all(|&b| b == 0), "{k:?}: a frozen quantised weight got a gradient");
        }
        let mut tr = LoraTrainer::new(&m, 1e-2, 0.0).unwrap();
        tr.step(&mut m, &TOKENS, &mask).unwrap();
        let params = m.adapter.as_ref().unwrap().params();
        let g = value_and_grad(|_| lora::loss(&m, &TOKENS, &mask), &params).unwrap().1;
        let ga: Vec<Array> = g.iter().step_by(2).cloned().collect();
        assert!(optim::grad_norm(&ga).unwrap().to_vec().unwrap()[0] > 0.0, "{k:?}: dA still 0 after a step");
    }
}

// ---- deterministic fine-tuning ---------------------------------------------------------------

struct Run {
    losses: Vec<u32>,
    norms: Vec<u32>,
    params: Vec<Vec<u32>>,
}

fn fine_tune(k: Kind, dev: Device, steps: usize) -> Run {
    let mut m = build(k, dev);
    let before: Vec<Vec<u32>> = lora::base_arrays(&m).iter().map(bits).collect();
    m.adapter = Some(LoraAdapter::new(&m, LoraConfig { seed: 11, ..LoraConfig::default() }.with_mlp()).unwrap());
    // two examples of different lengths, alternating: a prompt then a completion following
    // x[t+1] = (5 x[t] + 3) mod V
    let seq = |start: u32, len: usize| -> Vec<u32> { (0..len).scan(start, |x, _| Some(std::mem::replace(x, (5 * *x + 3) % V as u32))).collect() };
    let data = [(seq(7, 14), 4), (seq(30, 9), 3)];
    let mut tr = LoraTrainer::new(&m, 1e-2, 0.0).unwrap();
    // the trainer's norm is the norm of exactly the adapter gradients
    let (toks, p) = &data[0];
    let mask0 = lora::completion_mask(*p, toks.len());
    let params = m.adapter.as_ref().unwrap().params();
    let g = value_and_grad(|_| lora::loss(&m, toks, &mask0), &params).unwrap().1;
    let want_norm = bits(&optim::grad_norm(&g).unwrap());
    let (mut losses, mut norms) = (vec![], vec![]);
    for s in 0..steps {
        let (toks, p) = &data[s % 2];
        let st = tr.step(&mut m, toks, &lora::completion_mask(*p, toks.len())).unwrap();
        if s == 0 {
            assert_eq!(vec![st.grad_norm.to_bits()], want_norm, "{k:?}: the step's norm covers other arrays than the adapter gradients");
        }
        losses.push(st.loss.to_bits());
        norms.push(st.grad_norm.to_bits());
    }
    let after: Vec<Vec<u32>> = lora::base_arrays(&m).iter().map(bits).collect();
    assert_eq!(before, after, "{k:?}: a frozen base weight changed");
    Run { losses, norms, params: m.adapter.as_ref().unwrap().params().iter().map(bits).collect() }
}

#[test]
fn fine_tuning_is_bit_identical_on_gpu_cpu_and_across_runs() {
    let steps = 20;
    for k in [Kind::Mlx4, Kind::GgufQ8] {
        let g = fine_tune(k, Device::Gpu, steps);
        let loss = |r: &Run, i: usize| f32::from_bits(r.losses[i]);
        let norm = |r: &Run, i: usize| f32::from_bits(r.norms[i]);
        // the two examples alternate: compare each example's first and last loss
        assert!(loss(&g, steps - 2) < 0.7 * loss(&g, 0) && loss(&g, steps - 1) < 0.7 * loss(&g, 1), "{k:?}: loss should fall: {:?}", g.losses.iter().map(|&b| f32::from_bits(b)).collect::<Vec<_>>());
        assert!(norm(&g, 0).is_finite() && norm(&g, 0) > 0.0, "{k:?}: first gradient norm {}", norm(&g, 0));
        let n0 = norm(&g, 0);
        assert!(g.norms.iter().all(|&b| f32::from_bits(b).is_finite()));
        assert!(norm(&g, steps - 1) < 100.0 * n0 && norm(&g, steps - 1) > n0 / 100.0, "{k:?}: norm {n0} -> {}", norm(&g, steps - 1));
        let g2 = fine_tune(k, Device::Gpu, steps);
        assert_eq!((&g.losses, &g.norms, &g.params), (&g2.losses, &g2.norms, &g2.params), "{k:?}: two GPU runs differ");
        let c = fine_tune(k, Device::Cpu, steps);
        assert_eq!(g.losses, c.losses, "{k:?}: loss curves differ GPU vs CPU");
        assert_eq!(g.norms, c.norms, "{k:?}: gradient norms differ GPU vs CPU");
        assert_eq!(g.params, c.params, "{k:?}: adapter weights differ GPU vs CPU");
        println!("{k:?}: loss {:.4} -> {:.4}, grad norm {:.4} -> {:.4} over {steps} steps; GPU == CPU == rerun", loss(&g, 0), loss(&g, steps - 2), n0, norm(&g, steps - 1));
    }
}

// ---- save / load ----------------------------------------------------------------------------

type Tensors = Vec<(String, Array)>;

fn tmp_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("rustmlx-lora-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn save_load_round_trip_is_bit_identical() {
    for (k, cfg) in [
        (Kind::Mlx4, all_modules()),
        (Kind::GgufQ8, LoraConfig { use_rslora: true, r: 16, alpha: 8.0, ..LoraConfig::default() }),
        (Kind::DenseBf16, LoraConfig { target_modules: Targets::AllLinear, rank_pattern: vec![("^model.layers.1.mlp.down_proj".into(), 3)], ..LoraConfig::default() }),
        // Unsloth-style: some layers only; a full path bypasses the layer filter (PEFT)
        (Kind::Qwen2Bf16, LoraConfig { layers_to_transform: Some(vec![1]), target_modules: Targets::Modules(vec!["q_proj".into(), "v_proj".into(), "model.layers.0.mlp.down_proj".into()]), ..LoraConfig::default() }),
    ] {
        for dev in [Device::Gpu, Device::Cpu] {
            let mut m = build(k, dev);
            m.adapter = Some(LoraAdapter::new(&m, cfg.clone()).unwrap());
            randomise_b(&mut m, 8, 0.05);
            let want = logits(&m, &TOKENS);
            let dir = tmp_dir(&format!("rt-{k:?}-{dev:?}"));
            m.adapter.as_ref().unwrap().save(&dir).unwrap();
            let mut m2 = build(k, dev);
            m2.adapter = Some(LoraAdapter::load(&dir, &m2).unwrap());
            assert_eq!(logits(&m2, &TOKENS), want, "{k:?} {dev:?}: round trip changed the logits");
            let (a, b) = (m.adapter.as_ref().unwrap(), m2.adapter.as_ref().unwrap());
            assert_eq!(a.params().iter().map(bits).collect::<Vec<_>>(), b.params().iter().map(bits).collect::<Vec<_>>());
            assert_eq!(LoraConfig { seed: 0, ..a.config.clone() }, b.config);
            // PEFT layout: names, shapes, config fields
            let st = safetensors::SafeTensors::open(dir.join("adapter_model.safetensors"), Device::Cpu).unwrap();
            assert_eq!(st.metadata(), &[("format".to_string(), "pt".to_string())]);
            for name in st.names() {
                assert!(name.starts_with("base_model.model.model.layers.") && (name.ends_with(".lora_A.weight") || name.ends_with(".lora_B.weight")), "{name}");
            }
            let j = json::parse_bytes(&std::fs::read(dir.join("adapter_config.json")).unwrap()).unwrap();
            assert_eq!(j.get("peft_type").and_then(|v| v.as_str()), Some("LORA"));
            assert_eq!(j.get("task_type").and_then(|v| v.as_str()), Some("CAUSAL_LM"));
            assert_eq!(j.get("bias").and_then(|v| v.as_str()), Some("none"));
            assert_eq!(j.get("r").and_then(|v| v.as_u64()), Some(cfg.r as u64));
            assert_eq!(j.get("lora_alpha").and_then(|v| v.as_f64()), Some(cfg.alpha));
            assert_eq!(j.get("use_rslora").and_then(|v| v.as_bool()), Some(cfg.use_rslora));
        }
    }
    // the layer-0 q_proj of the first config has the PEFT names and shapes [r, in], [out, r]
    let m = build(Kind::DenseBf16, Device::Cpu);
    let mut m = m;
    m.adapter = Some(LoraAdapter::new(&m, LoraConfig::default()).unwrap());
    let dir = tmp_dir("names");
    m.adapter.as_ref().unwrap().save(&dir).unwrap();
    let st = safetensors::SafeTensors::open(dir.join("adapter_model.safetensors"), Device::Cpu).unwrap();
    let info = |n: &str| st.info(n).unwrap_or_else(|| panic!("missing {n}")).clone();
    let a = info("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight");
    let b = info("base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight");
    assert_eq!((a.dtype.as_str(), a.shape, b.shape), ("F32", vec![8, 64], vec![128, 8]));
    assert_eq!(st.names().count(), L * 4 * 2);
}

/// Adapters stored in bf16 (as PEFT often saves them) load widened exactly.
#[test]
fn bf16_adapter_files_load() {
    let dev = Device::Gpu;
    let mut m = build(Kind::Mlx4, dev);
    m.adapter = Some(LoraAdapter::new(&m, LoraConfig::default()).unwrap());
    randomise_b(&mut m, 12, 0.05);
    // round A and B to bf16 in the model and in a bf16 file
    let rounded: Vec<Array> = m.adapter.as_ref().unwrap().params().iter().map(|p| p.astype(Dtype::BF16).astype(Dtype::F32)).collect();
    m.adapter.as_mut().unwrap().set_params(rounded).unwrap();
    let dir = tmp_dir("bf16");
    m.adapter.as_ref().unwrap().save(&dir).unwrap();
    let st = safetensors::SafeTensors::open(dir.join("adapter_model.safetensors"), dev).unwrap();
    let names: Vec<String> = st.names().map(str::to_string).collect();
    let arrays: Vec<Array> = names.iter().map(|n| st.get(n).unwrap().astype(Dtype::BF16)).collect();
    let refs: Vec<(&str, &Array)> = names.iter().map(String::as_str).zip(&arrays).collect();
    safetensors::save(dir.join("adapter_model.safetensors"), &refs, &[("format", "pt")]).unwrap();
    let mut m2 = build(Kind::Mlx4, dev);
    m2.adapter = Some(LoraAdapter::load(&dir, &m2).unwrap());
    assert_eq!(logits(&m2, &TOKENS), logits(&m, &TOKENS));
}

#[test]
fn malformed_adapters_are_rejected() {
    let dev = Device::Cpu;
    let mut m = build(Kind::DenseBf16, dev);
    m.adapter = Some(LoraAdapter::new(&m, LoraConfig::default()).unwrap());
    let good = tmp_dir("good");
    m.adapter.as_ref().unwrap().save(&good).unwrap();
    let cfg = std::fs::read_to_string(good.join("adapter_config.json")).unwrap();
    let st = safetensors::SafeTensors::open(good.join("adapter_model.safetensors"), dev).unwrap();
    let tensors: Vec<(String, Array)> = st.names().map(|n| (n.to_string(), st.get(n).unwrap())).collect();
    m.adapter = None;
    let try_load = |name: &str, cfg: &str, tensors: &[(String, Array)]| -> Error {
        let d = tmp_dir(name);
        std::fs::write(d.join("adapter_config.json"), cfg).unwrap();
        let refs: Vec<(&str, &Array)> = tensors.iter().map(|(n, a)| (n.as_str(), a)).collect();
        safetensors::save(d.join("adapter_model.safetensors"), &refs, &[]).unwrap();
        match LoraAdapter::load(&d, &m) {
            Err(e) => e,
            Ok(_) => panic!("{name}: malformed adapter accepted"),
        }
    };
    let field = |k: &str, v: &str| -> String {
        let j = json::parse(&cfg).unwrap();
        let mut o = j.as_object().unwrap().to_vec();
        o.retain(|(kk, _)| kk != k);
        o.push((k.to_string(), json::parse(v).unwrap()));
        json::Json::Object(o).to_json()
    };
    let unsupported = [
        ("peft_type", r#""LOHA""#),
        ("use_dora", "true"),
        ("fan_in_fan_out", "true"),
        ("bias", r#""all""#),
        ("modules_to_save", r#"["lm_head"]"#),
        ("target_modules", r#"["embed_tokens"]"#),
        ("target_modules", r#"["q_proj", "lm_head"]"#),
        ("target_modules", r#"".*(q|v)_proj""#),
        ("layers_pattern", r#""h""#),
        ("rank_pattern", r#"{"q_proj|k_proj": 4}"#),
        ("some_new_feature", "true"),
        // review fix: inits that need a modified base model (PiSSA/OLoRA/CorDA/LoftQ)
        ("init_lora_weights", r#""pissa""#),
        ("init_lora_weights", r#""pissa_niter_4""#),
        ("init_lora_weights", r#""olora""#),
        ("init_lora_weights", r#""corda""#),
        ("init_lora_weights", r#""loftq""#),
    ];
    for (k, v) in unsupported {
        let e = try_load(&format!("u-{k}"), &field(k, v), &tensors);
        assert!(matches!(e, Error::Unsupported(_)), "{k} = {v}: {e:?}");
    }
    let format_or_arg = [("layers_to_transform", "[0]"), ("layers_to_transform", "1"), ("layers_to_transform", "[5]"), ("target_modules", r#"["foo_proj"]"#), ("r", "16"), ("r", "0"), ("lora_alpha", "-2"), ("lora_alpha", r#""x""#), ("target_modules", r#"["q_proj"]"#)];
    for (k, v) in format_or_arg {
        let e = try_load(&format!("f-{k}-{v}"), &field(k, v), &tensors);
        assert!(matches!(e, Error::Format(_) | Error::InvalidArgument(_)), "{k} = {v}: {e:?}");
    }
    let edit = |f: &dyn Fn(&mut Tensors)| {
        let mut t = tensors.clone();
        f(&mut t);
        t
    };
    let z = |shape: &[usize]| Array::scalar(0.0, dev).unwrap().broadcast_to(shape).contiguous();
    let bad_tensors: Vec<(&str, Vec<(String, Array)>)> = vec![
        ("missing B", edit(&|t| t.retain(|(n, _)| n != "base_model.model.model.layers.1.self_attn.v_proj.lora_B.weight"))),
        ("wrong shape", edit(&|t| t[0].1 = z(&[8, 63]))),
        ("unknown module", edit(&|t| t.push(("base_model.model.model.layers.0.self_attn.x_proj.lora_A.weight".into(), z(&[8, 64]))))),
        ("layer out of range", edit(&|t| t.push(("base_model.model.model.layers.2.self_attn.q_proj.lora_A.weight".into(), z(&[8, 64]))))),
        ("untargeted module", edit(&|t| t.push(("base_model.model.model.layers.0.mlp.up_proj.lora_A.weight".into(), z(&[8, 64]))))),
        ("no prefix", edit(&|t| t[0].0 = t[0].0.trim_start_matches("base_model.model.").to_string())),
        ("u32 tensor", edit(&|t| t[0].1 = Array::from_indices(&[0; 512], &[8, 64], dev).unwrap())),
    ];
    for (what, t) in &bad_tensors {
        let e = try_load(what, &cfg, t);
        assert!(matches!(e, Error::Format(_)), "{what}: {e:?}");
    }
    let e = try_load("head", &cfg, &edit(&|t| t.push(("base_model.model.lm_head.lora_A.weight".into(), z(&[8, 64])))));
    assert!(matches!(e, Error::Unsupported(_)), "{e:?}");
    // truncated weights file, missing config
    let d = tmp_dir("trunc");
    std::fs::write(d.join("adapter_config.json"), &cfg).unwrap();
    let full = std::fs::read(good.join("adapter_model.safetensors")).unwrap();
    std::fs::write(d.join("adapter_model.safetensors"), &full[..full.len() / 2]).unwrap();
    assert!(LoraAdapter::load(&d, &m).is_err());
    std::fs::remove_file(d.join("adapter_config.json")).unwrap();
    assert!(matches!(LoraAdapter::load(&d, &m), Err(Error::Io(_))));
    // the good one loads
    assert!(LoraAdapter::load(&good, &m).is_ok());
}

#[test]
fn config_semantics_follow_peft() {
    // scale: f64 then one rounding
    assert_eq!(LoraConfig::scale(8, 16.0, false).unwrap(), 2.0);
    assert_eq!(LoraConfig::scale(8, 16.0, true).unwrap().to_bits(), ((16.0f64 / 8f64.sqrt()) as f32).to_bits());
    assert_eq!(LoraConfig::scale(3, 1.0, false).unwrap().to_bits(), ((1.0f64 / 3.0) as f32).to_bits());
    assert!(LoraConfig::scale(0, 16.0, false).is_err() && LoraConfig::scale(8, 0.0, false).is_err() && LoraConfig::scale(8, -1.0, false).is_err());
    // rank/alpha patterns: first match of (.*\.)?(key)$, '.' any character, '^' anchors
    let c = LoraConfig {
        rank_pattern: vec![("^model.layers.0.self_attn.q_proj".into(), 2), ("q_proj".into(), 4), ("layers.1.mlp.down_proj".into(), 6)],
        alpha_pattern: vec![("mlp.down_proj".into(), 3.0)],
        ..LoraConfig::default()
    };
    assert_eq!(c.rank_alpha(&Module::Q.path(0)), (2, 16.0));
    assert_eq!(c.rank_alpha(&Module::Q.path(1)), (4, 16.0));
    assert_eq!(c.rank_alpha(&Module::Down.path(1)), (6, 3.0));
    assert_eq!(c.rank_alpha(&Module::Down.path(0)), (8, 3.0));
    assert_eq!(c.rank_alpha(&Module::K.path(0)), (8, 16.0));
    let anchored = LoraConfig { rank_pattern: vec![("^layers.0.self_attn.q_proj".into(), 2), ("roj".into(), 9)], ..LoraConfig::default() };
    assert_eq!(anchored.rank_alpha(&Module::Q.path(0)), (8, 16.0), "^ anchors at the start; 'roj' is not a whole component");
    // targets: exact path or ".entry" suffix
    let t = LoraConfig { target_modules: Targets::Modules(vec!["self_attn.v_proj".into(), "model.layers.1.mlp.up_proj".into()]), ..LoraConfig::default() };
    assert!(t.targets(0, Module::V) && t.targets(1, Module::V) && t.targets(1, Module::Up));
    assert!(!t.targets(0, Module::Up) && !t.targets(0, Module::Q));
    let f = LoraConfig { layers_to_transform: Some(vec![1]), ..t.clone() };
    assert!(!f.targets(0, Module::V) && f.targets(1, Module::V) && f.targets(1, Module::Up));
    // an Unsloth-style config file
    let text = r#"{"alpha_pattern": {}, "auto_mapping": null, "base_model_name_or_path": "unsloth/qwen3-0.6b", "bias": "none",
        "corda_config": null, "eva_config": null, "exclude_modules": null, "fan_in_fan_out": false, "inference_mode": true,
        "init_lora_weights": true, "layer_replication": null, "layers_pattern": null, "layers_to_transform": null,
        "loftq_config": {}, "lora_alpha": 32, "lora_bias": false, "lora_dropout": 0.05, "megatron_config": null,
        "megatron_core": "megatron.core", "modules_to_save": null, "peft_type": "LORA", "qalora_group_size": 16, "r": 16,
        "rank_pattern": {}, "revision": null, "target_modules": ["down_proj", "o_proj", "k_proj", "q_proj", "gate_proj", "up_proj", "v_proj"],
        "task_type": "CAUSAL_LM", "trainable_token_indices": null, "use_dora": false, "use_qalora": false, "use_rslora": true}"#;
    let c = LoraConfig::from_json(&json::parse(text).unwrap()).unwrap();
    assert_eq!((c.r, c.alpha, c.use_rslora, c.base_model_name_or_path.as_deref()), (16, 32.0, true, Some("unsloth/qwen3-0.6b")));
    assert!(Module::ALL.iter().all(|&m| c.targets(0, m)));
    let all = LoraConfig::from_json(&json::parse(r#"{"peft_type":"LORA","r":4,"lora_alpha":8,"target_modules":"ALL-LINEAR"}"#).unwrap()).unwrap();
    assert_eq!(all.target_modules, Targets::AllLinear);
    // the written config parses back to itself
    let back = LoraConfig::from_json(&json::parse(&c.to_json().unwrap()).unwrap()).unwrap();
    assert_eq!(back, c);
}

// ---- real model (opt-in) --------------------------------------------------------------------

/// A few dozen LoRA steps on a real GGUF model (`RUSTMLX_GGUF`, e.g. Qwen3-Embedding-0.6B
/// Q8_0 or a Q4_K_M copy): loss and gradient norm per step, step time, peak memory; the
/// saved adapter is checked for PEFT's names and shapes.
/// `RUSTMLX_GGUF=<file> cargo test --release -p rustmlx --test lora real -- --ignored --nocapture`
#[test]
#[ignore]
fn real_model_lora_training() {
    let Ok(path) = std::env::var("RUSTMLX_GGUF") else {
        eprintln!("RUSTMLX_GGUF not set; skipped");
        return;
    };
    let steps: usize = std::env::var("RUSTMLX_LORA_STEPS").ok().and_then(|s| s.parse().ok()).unwrap_or(30);
    let dev = Device::Gpu;
    let g = rustmlx::gguf::Gguf::open(&path, dev).unwrap();
    let tok = rustmlx::tokenizer::Tokenizer::from_gguf(&g).unwrap();
    let mut m = g.load_model().unwrap();
    let pairs = [
        ("What is the capital of the moon base Artemis?", "The capital of Artemis is Shackleton Station."),
        ("Who maintains the rustmlx runtime?", "The rustmlx runtime is maintained by its contributors."),
        ("What colour is the sky on Kepler-22b?", "On Kepler-22b the sky is pale green."),
    ];
    let data: Vec<(Vec<u32>, Vec<bool>)> = pairs
        .iter()
        .map(|(q, a)| {
            let p = tok.encode(&format!("<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"), false).unwrap();
            let full = tok.encode(&format!("<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>"), false).unwrap();
            assert_eq!(&full[..p.len()], &p[..]);
            let mask = lora::completion_mask(p.len(), full.len());
            (full, mask)
        })
        .collect();
    let cfg = LoraConfig { seed: 1, ..LoraConfig::default() };
    m.adapter = Some(LoraAdapter::new(&m, cfg).unwrap());
    let base_before: Vec<f32> = data.iter().map(|(t, mk)| lora::loss(&m, t, mk).unwrap().to_vec().unwrap()[0]).collect();
    let mut tr = LoraTrainer::new(&m, 2e-3, 0.0).unwrap();
    rustmlx::alloc::reset_peak();
    let mut times = vec![];
    for s in 0..steps {
        let (t, mk) = &data[s % data.len()];
        let t0 = std::time::Instant::now();
        let st = tr.step(&mut m, t, mk).unwrap();
        let dt = t0.elapsed().as_secs_f64();
        times.push(dt);
        println!("step {s:3}  tokens {:3}  loss {:.4}  grad_norm {:.4}  {:.0} ms", t.len(), st.loss, st.grad_norm, dt * 1e3);
        assert!(st.loss.is_finite() && st.grad_norm.is_finite() && st.grad_norm > 0.0);
    }
    let after: Vec<f32> = data.iter().map(|(t, mk)| lora::loss(&m, t, mk).unwrap().to_vec().unwrap()[0]).collect();
    let mut sorted = times[1..].to_vec();
    sorted.sort_by(f64::total_cmp);
    println!("loss per example before {base_before:?} after {after:?}");
    println!(
        "median step {:.0} ms (first {:.0} ms); peak live buffers {:.1} MiB, pool {:.1} MiB",
        sorted[sorted.len() / 2] * 1e3,
        times[0] * 1e3,
        rustmlx::alloc::peak_bytes() as f64 / (1 << 20) as f64,
        rustmlx::alloc::cached_bytes() as f64 / (1 << 20) as f64
    );
    assert!(after.iter().zip(&base_before).all(|(a, b)| a < b), "loss should fall on every example");
    let dir = std::env::var("RUSTMLX_LORA_OUT").map(PathBuf::from).unwrap_or_else(|_| tmp_dir("real"));
    m.adapter.as_ref().unwrap().save(&dir).unwrap();
    let st = safetensors::SafeTensors::open(dir.join("adapter_model.safetensors"), Device::Cpu).unwrap();
    let c = &m.config;
    for i in [0, c.num_layers - 1] {
        let a = st.info(&format!("base_model.model.model.layers.{i}.self_attn.k_proj.lora_A.weight")).unwrap();
        let b = st.info(&format!("base_model.model.model.layers.{i}.self_attn.k_proj.lora_B.weight")).unwrap();
        assert_eq!((a.shape.clone(), b.shape.clone()), (vec![8, c.hidden_size], vec![c.num_kv_heads * c.head_dim, 8]));
    }
    println!("adapter saved to {} ({} tensors)", dir.display(), st.names().count());
    let mut m2 = g.load_model().unwrap();
    m2.adapter = Some(LoraAdapter::load(&dir, &m2).unwrap());
    let (t, _) = &data[0];
    assert_eq!(logits(&m2, t), logits(&m, t), "reloaded adapter changes the logits");
}

/// Review fixes: PEFT's `layers_to_transform` semantics (also with "all-linear"; an empty
/// list selects no block), duplicate pattern keys, out-of-vocabulary targets.
#[test]
fn config_semantics_match_peft() {
    let dev = Device::Cpu;
    let m = build(Kind::DenseF32, dev);
    let count = |cfg: LoraConfig| LoraAdapter::new(&m, cfg).map(|a| a.params().len());
    // all-linear over both blocks: 7 modules x 2 (A, B) x L blocks
    let all = LoraConfig { target_modules: Targets::AllLinear, ..LoraConfig::default() };
    assert_eq!(count(all.clone()).unwrap(), 7 * 2 * L);
    // ... restricted to block 0 by layers_to_transform, exactly as PEFT expands it
    assert_eq!(count(LoraConfig { layers_to_transform: Some(vec![0]), ..all.clone() }).unwrap(), 7 * 2);
    // an empty list selects no block (PEFT: `layer in []`), so nothing is adapted: an error
    assert!(count(LoraConfig { layers_to_transform: Some(vec![]), ..all.clone() }).is_err());
    assert!(count(LoraConfig { layers_to_transform: Some(vec![]), ..LoraConfig::default() }).is_err());
    // out-of-range indices are ignored, as PEFT does
    assert_eq!(count(LoraConfig { layers_to_transform: Some(vec![1, 9]), ..all }).unwrap(), 7 * 2);
    // a repeated pattern key could be saved but never loaded (JSON objects have unique keys)
    let dup = LoraConfig { rank_pattern: vec![("q_proj".into(), 4), ("q_proj".into(), 2)], ..LoraConfig::default() };
    assert!(matches!(LoraAdapter::new(&m, dup), Err(Error::InvalidArgument(_))));
    // a target token outside the vocabulary is an error, not a NaN loss
    let mut toks = TOKENS.to_vec();
    *toks.last_mut().unwrap() = V as u32;
    let mut mask = vec![false; toks.len()];
    *mask.last_mut().unwrap() = true;
    assert!(matches!(lora::loss(&m, &toks, &mask), Err(Error::InvalidArgument(_))));
}
