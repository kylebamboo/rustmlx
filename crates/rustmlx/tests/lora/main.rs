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

mod batching;
mod deepseek_qwen;
mod dropout_targets;
mod files;
mod hybrid;
mod identity;
mod loss_grad;
mod modules_to_save;
mod real;
mod training;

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
        r#"{{"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":{L},"num_attention_heads":{h},"num_key_value_heads":{hkv},"head_dim":{hd},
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

/// A cache that stores the activation dtype, so a cached forward equals the cacheless
/// training path bit for bit (an f32-activation model's default cache stores bf16:
/// docs/FP_CONTRACT_KV_DTYPE.md; `Some(F32)` is that dtype for an f32 model, and a 16-bit
/// model's own dtype is its default).
fn base_cache(m: &LlamaModel) -> rustmlx::nn::KvCache {
    let act = m.forward(&[0], &mut m.new_cache(), true).unwrap().dtype();
    let store_dtype = (act == Dtype::F32).then_some(Dtype::F32);
    m.new_cache_with(rustmlx::kvcache::KvCacheConfig { store_dtype, ..Default::default() }).unwrap()
}

fn logits(m: &LlamaModel, tokens: &[u32]) -> Vec<u32> {
    bits(&m.forward(tokens, &mut base_cache(m), false).unwrap())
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
