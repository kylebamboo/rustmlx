//! Shared fixtures: a byte-level ChatML tokenizer, a tiny Qwen3 GQA model and random adapters.

use rustmlx::gguf::{ArrayValue, Header, Value};
use rustmlx::json;
use rustmlx::lora::{LoraAdapter, LoraConfig, Targets};
use rustmlx::nn::{Config, LlamaModel, Weights};
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{Array, Device, Dtype};
use std::collections::HashMap;
use crate::tmp_path::TmpPath;

pub const V: usize = 264;
pub const D: usize = 32;
pub const F: usize = 64;

/// xorshift values in `center ± scale`.
pub struct Rand(u64);

impl Rand {
    pub fn new(seed: u64) -> Self {
        Rand(seed | 1)
    }
    pub fn next_f32(&mut self, scale: f32, center: f32) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        let u = ((self.0 >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
        center + (2.0 * u - 1.0) * scale
    }
    pub fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next_f32(scale, 0.0)).collect()
    }
}

fn gpt2_byte_char(b: u8) -> char {
    let direct = |c: u8| (33..=126).contains(&c) || (161..=172).contains(&c) || c >= 174;
    if direct(b) {
        b as char
    } else {
        let idx = (0..b).filter(|&p| !direct(p)).count() as u32;
        char::from_u32(256 + idx).unwrap()
    }
}

pub fn tokenizer() -> Tokenizer {
    tokenizer_with(&[])
}

/// [`tokenizer`] plus `extra` special tokens after the usual ones.
pub fn tokenizer_with(extra: &[&str]) -> Tokenizer {
    let mut tokens: Vec<String> = (0u8..=255).map(|b| gpt2_byte_char(b).to_string()).collect();
    let mut types = vec![1i32; 256];
    for sp in ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|endoftext|>", "<pad>", "<extra0>", "<extra1>"].into_iter().chain(extra.iter().copied()) {
        tokens.push(sp.into());
        types.push(3);
    }
    let h = Header {
        version: 3,
        alignment: 32,
        metadata: vec![
            ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
            ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
            ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types))),
            ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
            ("tokenizer.ggml.eos_token_id".into(), Value::U32(257)),
        ],
        tensors: vec![],
        data_start: 32,
    };
    Tokenizer::from_gguf_header(&h).unwrap()
}

/// A 2-layer Qwen3 (q/k norms, untied head biased toward `a..z`), bf16 weights.
pub fn tiny_model(dev: Device) -> LlamaModel {
    tiny_model_sized(dev, D, F, 0x5EED_CAFE_1234_5678)
}

/// [`tiny_model`] with hidden size `d` (two heads of `d / 2`), MLP width `f` and weight seed
/// `seed`: a draft model whose layer shapes differ from the target's.
pub fn tiny_model_sized(dev: Device, d: usize, f: usize, seed: u64) -> LlamaModel {
    let hd = d / 2;
    let cfg_json = format!(
        r#"{{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": {d},
            "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": {hd},
            "intermediate_size": {f}, "vocab_size": {V}, "rms_norm_eps": 1e-6,
            "tie_word_embeddings": false, "rope_theta": 10000.0}}"#
    );
    let cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let mut r = Rand::new(seed);
    let mut arrays = HashMap::new();
    let mut put = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| r.next_f32(scale, center)).collect();
        arrays.insert(name, Array::from_slice(&vals, shape, dev).unwrap().try_astype(Dtype::BF16).unwrap());
    };
    put("model.embed_tokens.weight".into(), &[V, d], 0.4, 0.0);
    for i in 0..2 {
        let p = format!("model.layers.{i}");
        put(format!("{p}.input_layernorm.weight"), &[d], 0.1, 1.0);
        for m in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            put(format!("{p}.self_attn.{m}.weight"), &[d, d], 0.25, 0.0);
        }
        put(format!("{p}.self_attn.q_norm.weight"), &[hd], 0.1, 1.0);
        put(format!("{p}.self_attn.k_norm.weight"), &[hd], 0.1, 1.0);
        put(format!("{p}.post_attention_layernorm.weight"), &[d], 0.1, 1.0);
        put(format!("{p}.mlp.gate_proj.weight"), &[f, d], 0.25, 0.0);
        put(format!("{p}.mlp.up_proj.weight"), &[f, d], 0.25, 0.0);
        put(format!("{p}.mlp.down_proj.weight"), &[d, f], 0.25, 0.0);
    }
    put("model.norm.weight".into(), &[d], 0.1, 1.0);
    let mut head = vec![0.0f32; V * d];
    for row in 0..V {
        let letter = (97..=122).contains(&row);
        for c in 0..d {
            head[row * d + c] = r.next_f32(if letter { 0.8 } else { 0.05 }, if letter { 0.15 } else { -0.4 });
        }
    }
    arrays.insert("lm_head.weight".into(), Array::from_slice(&head, &[V, d], dev).unwrap().try_astype(Dtype::BF16).unwrap());
    LlamaModel::from_weights(cfg, &Weights::from_parts(arrays, HashMap::new()), dev).unwrap()
}

/// A rank-4 adapter on `targets` with random (non-zero) `B`, so it changes the outputs.
pub fn random_adapter(model: &LlamaModel, seed: u64, targets: &[&str], b_scale: f32) -> LoraAdapter {
    random_adapter_rank(model, seed, targets, b_scale, 4)
}

/// [`random_adapter`] of rank `r`.
pub fn random_adapter_rank(model: &LlamaModel, seed: u64, targets: &[&str], b_scale: f32, r: usize) -> LoraAdapter {
    let cfg = LoraConfig {
        r,
        alpha: 8.0,
        target_modules: Targets::Modules(targets.iter().map(|s| s.to_string()).collect()),
        seed,
        ..LoraConfig::default()
    };
    let mut ad = LoraAdapter::new(model, cfg).unwrap();
    let mut r = Rand::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let params: Vec<Array> = ad
        .params()
        .iter()
        .enumerate()
        .map(|(k, p)| {
            if k % 2 == 1 {
                Array::from_slice(&r.vec(p.size(), b_scale), p.shape(), p.device()).unwrap()
            } else {
                p.clone()
            }
        })
        .collect();
    ad.set_params(params).unwrap();
    ad
}

/// A fresh per-process temp directory `name`.
pub fn temp_dir(name: &str) -> TmpPath {
    TmpPath::dir("rustmlx-lora-serve", name)
}

/// Full-sequence logits of `tokens` (fresh cache) as host f32.
pub fn logits(model: &LlamaModel, tokens: &[u32]) -> Vec<f32> {
    let mut cache = model.new_cache();
    model.forward(tokens, &mut cache, false).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap()
}
