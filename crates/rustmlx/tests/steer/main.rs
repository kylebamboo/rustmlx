#![allow(clippy::unwrap_used, clippy::expect_used)] // integration test
//! Frozen orthogonal Procrustes maps and residual-stream steering (`docs/FP_CONTRACT_STEER.md`):
//! centralized validation, safetensors round-trip + audit metadata, static representation rule,
//! T2 GPU == CPU bit-exactness across dense (f32/f16/bf16)/MLX4/GGUF/MoE/Qwen3.5-hybrid models,
//! zero-overhead no-op, fused == unfused, LoRA + steering coexistence, chunked == one-shot prefill
//! (incl. `LastInCall` and hybrid linear-attention recurrent states), plan-cache stability,
//! early-exit `hidden_states_at`, reverse-mode autodiff (T3 + T2), mutation checks, and real-model test.

#[path = "../support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

use reference::rng::Rng;
use rustmlx::nn::{Config, KvCache, LlamaModel, Weights};
use rustmlx::steer::{ProcrustesConfig, ProcrustesMap};
use rustmlx::{Array, Device, Dtype, GgufFormat, GgufWeight, json, quantize};
use std::collections::HashMap;
use std::sync::RwLock;

mod core;
mod models;
mod mutations;

/// Shared read lock for normal GPU tests; exclusive write lock for dispatch-counting tests.
static GPU_LOCK: RwLock<()> = RwLock::new(());

fn tmp_path(tag: &str) -> TmpPath {
    TmpPath::new("rustmlx-steer", &format!("{tag}.safetensors"))
}

fn rand_f32(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut r = Rng::new(seed);
    (0..n).map(|_| r.uniform(-scale, scale)).collect()
}

fn f64_to_arr(xs: &[f64], shape: &[usize], dev: Device) -> Array {
    let v: Vec<f32> = xs.iter().map(|&x| x as f32).collect();
    Array::from_slice(&v, shape, dev).unwrap()
}

fn sample_map(d_in: usize, d_out: usize, n: usize, cfg: &ProcrustesConfig, dev: Device, seed: u64) -> ProcrustesMap {
    let x = Array::from_slice(&rand_f32(n * d_in, seed, 1.5), &[n, d_in], dev).unwrap();
    let y = Array::from_slice(&rand_f32(n * d_out, seed + 1, 1.5), &[n, d_out], dev).unwrap();
    ProcrustesMap::fit_arrays(&x, &y, cfg).unwrap().0
}

fn fnv_bits(xs: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in xs {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

// ---- synthetic model builders (dense f32/f16/bf16, MLX4, GGUF Q8_0, MoE, Qwen3.5 hybrid) ----

const V: usize = 64;
const D: usize = 32;
const H: usize = 4;
const HKV: usize = 2;
const HD: usize = 8;
const F: usize = 64;
const TOKENS: [u32; 11] = [3, 17, 61, 0, 29, 29, 7, 44, 1, 55, 5];

#[derive(Clone, Copy, Debug)]
enum Family {
    DenseF32,
    DenseF16,
    DenseBf16,
    Mlx4,
    GgufQ8,
    Moe,
    Hybrid,
}

fn q8_0_blocks(r: &mut Rng, rows: usize, cols: usize) -> Vec<u8> {
    let mut out = vec![];
    for _ in 0..rows * cols / 32 {
        out.extend((Dtype::F16.store(r.uniform(1.0 / 512.0, 1.0 / 64.0)) as u16).to_le_bytes());
        out.extend((0..32).map(|_| (r.next_u32() & 0xff) as u8));
    }
    out
}

fn build_model(fam: Family, dev: Device) -> LlamaModel {
    match fam {
        Family::Hybrid => build_hybrid(dev),
        Family::Moe => build_moe(dev),
        _ => build_llama(fam, dev),
    }
}

fn build_llama(fam: Family, dev: Device) -> LlamaModel {
    let layers = 3usize;
    let mut r = Rng::new(400 + fam as u64);
    let mut raw: Vec<(String, Vec<f32>, Vec<usize>)> = vec![];
    let mut add = |name: String, shape: Vec<usize>, scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        raw.push((name, (0..n).map(|_| center + r.uniform(-scale, scale)).collect(), shape));
    };
    add("model.embed_tokens.weight".into(), vec![V, D], 1.0, 0.0);
    for i in 0..layers {
        let p = format!("model.layers.{i}");
        for (n, o, k) in [("q_proj", H * HD, D), ("k_proj", HKV * HD, D), ("v_proj", HKV * HD, D), ("o_proj", D, H * HD)] {
            add(format!("{p}.self_attn.{n}.weight"), vec![o, k], 1.0 / (k as f32).sqrt(), 0.0);
        }
        add(format!("{p}.self_attn.q_norm.weight"), vec![HD], 0.3, 1.0);
        add(format!("{p}.self_attn.k_norm.weight"), vec![HD], 0.3, 1.0);
        add(format!("{p}.mlp.gate_proj.weight"), vec![F, D], 1.0 / (D as f32).sqrt(), 0.0);
        add(format!("{p}.mlp.up_proj.weight"), vec![F, D], 1.0 / (D as f32).sqrt(), 0.0);
        add(format!("{p}.mlp.down_proj.weight"), vec![D, F], 1.0 / (F as f32).sqrt(), 0.0);
        add(format!("{p}.input_layernorm.weight"), vec![D], 0.3, 1.0);
        add(format!("{p}.post_attention_layernorm.weight"), vec![D], 0.3, 1.0);
    }
    add("model.norm.weight".into(), vec![D], 0.3, 1.0);

    let mut arrays = HashMap::new();
    let mut gguf_w = HashMap::new();
    let mut qr = Rng::new(77);
    for (n, v, shape) in &raw {
        let a = Array::from_slice(v, shape, dev).unwrap();
        let base = n.trim_end_matches(".weight");
        match fam {
            Family::DenseF32 => { arrays.insert(n.clone(), a); }
            Family::DenseF16 => { arrays.insert(n.clone(), a.astype(Dtype::F16)); }
            Family::DenseBf16 => { arrays.insert(n.clone(), a.astype(Dtype::BF16)); }
            Family::Mlx4 if shape.len() == 2 => {
                let (wq, sc, bi) = quantize(&a.astype(Dtype::BF16), 32, 4).unwrap();
                arrays.insert(n.clone(), wq);
                arrays.insert(format!("{base}.scales"), sc);
                arrays.insert(format!("{base}.biases"), bi);
            }
            Family::Mlx4 => { arrays.insert(n.clone(), a.astype(Dtype::BF16)); }
            Family::GgufQ8 if shape.len() == 2 => {
                let blk = q8_0_blocks(&mut qr, shape[0], shape[1]);
                gguf_w.insert(n.clone(), GgufWeight::from_blocks(&blk, GgufFormat::Q8_0, shape, dev).unwrap());
            }
            Family::GgufQ8 => { arrays.insert(n.clone(), a); }
            _ => unreachable!(),
        }
    }
    let q = if matches!(fam, Family::Mlx4) { r#","quantization":{"group_size":32,"bits":4,"mode":"affine"}"# } else { "" };
    let text = format!(
        r#"{{"model_type":"qwen3","hidden_size":{D},"num_hidden_layers":{layers},"num_attention_heads":{H},
        "num_key_value_heads":{HKV},"head_dim":{HD},"intermediate_size":{F},"vocab_size":{V},
        "rms_norm_eps":1e-6,"rope_theta":1000000.0,"tie_word_embeddings":true{q}}}"#
    );
    let cfg = Config::from_json(&json::parse(&text).unwrap()).unwrap();
    LlamaModel::from_weights(cfg, &Weights::from_parts(arrays, gguf_w), dev).unwrap()
}

fn build_moe(dev: Device) -> LlamaModel {
    let (layers, experts, ksel, mi) = (3usize, 4usize, 2usize, 32usize);
    let mut r = Rng::new(505);
    let mut arrays = HashMap::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        arrays.insert(name, Array::from_slice(&v, shape, dev).unwrap().astype(Dtype::BF16));
    };
    add("model.embed_tokens.weight".into(), &[V, D], 1.0, 0.0);
    for i in 0..layers {
        let p = format!("model.layers.{i}");
        for (n, o, k) in [("q_proj", H * HD, D), ("k_proj", HKV * HD, D), ("v_proj", HKV * HD, D), ("o_proj", D, H * HD)] {
            add(format!("{p}.self_attn.{n}.weight"), &[o, k], 1.0 / (k as f32).sqrt(), 0.0);
        }
        add(format!("{p}.self_attn.q_norm.weight"), &[HD], 0.3, 1.0);
        add(format!("{p}.self_attn.k_norm.weight"), &[HD], 0.3, 1.0);
        add(format!("{p}.mlp.gate.weight"), &[experts, D], 2.0 / (D as f32).sqrt(), 0.0);
        add(format!("{p}.mlp.switch_mlp.gate_proj.weight"), &[experts, mi, D], 1.0 / (D as f32).sqrt(), 0.0);
        add(format!("{p}.mlp.switch_mlp.up_proj.weight"), &[experts, mi, D], 1.0 / (D as f32).sqrt(), 0.0);
        add(format!("{p}.mlp.switch_mlp.down_proj.weight"), &[experts, D, mi], 1.0 / (mi as f32).sqrt(), 0.0);
        add(format!("{p}.input_layernorm.weight"), &[D], 0.3, 1.0);
        add(format!("{p}.post_attention_layernorm.weight"), &[D], 0.3, 1.0);
    }
    add("model.norm.weight".into(), &[D], 0.3, 1.0);
    let text = format!(
        r#"{{"model_type":"qwen3_moe","hidden_size":{D},"num_hidden_layers":{layers},"num_attention_heads":{H},
        "num_key_value_heads":{HKV},"head_dim":{HD},"intermediate_size":{F},"vocab_size":{V},
        "rms_norm_eps":1e-6,"rope_theta":1000000.0,"tie_word_embeddings":true,
        "num_experts":{experts},"num_experts_per_tok":{ksel},"moe_intermediate_size":{mi},
        "norm_topk_prob":true,"decoder_sparse_step":1,"mlp_only_layers":[]}}"#
    );
    let cfg = Config::from_json(&json::parse(&text).unwrap()).unwrap();
    LlamaModel::from_weights(cfg, &Weights::from_arrays(arrays), dev).unwrap()
}

/// Small Qwen3.5 hybrid: `[Linear, Linear, Full, Linear, Full]`.
const HYBRID_KINDS: [bool; 5] = [true, true, false, true, false];

fn build_hybrid(dev: Device) -> LlamaModel {
    let (hd, hk, hv, dk, dv, kc) = (32usize, 2usize, 4usize, 16usize, 8usize, 4usize);
    let mut r = Rng::new(611);
    let mut w = HashMap::new();
    let mut add = |name: String, shape: &[usize], scale: f32, dt: Dtype| {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| r.uniform(-scale, scale)).collect();
        w.insert(name, Array::from_slice(&v, shape, dev).unwrap().astype(dt));
    };
    let bf = Dtype::BF16;
    let c = 2 * hk * dk + hv * dv;
    let s = 1.0 / (D as f32).sqrt();
    add("model.embed_tokens.weight".into(), &[V, D], 1.0, bf);
    for (i, &lin) in HYBRID_KINDS.iter().enumerate() {
        let p = format!("model.layers.{i}");
        if lin {
            let l = format!("{p}.linear_attn");
            for (n, o) in [("in_proj_qkv", c), ("in_proj_z", hv * dv), ("in_proj_b", hv), ("in_proj_a", hv)] {
                add(format!("{l}.{n}.weight"), &[o, D], 2.0 * s, bf);
            }
            add(format!("{l}.conv1d.weight"), &[c, 1, kc], 0.8, bf);
            add(format!("{l}.dt_bias"), &[hv], 1.0, bf);
            add(format!("{l}.A_log"), &[hv], 2.0, Dtype::F32);
            add(format!("{l}.norm.weight"), &[dv], 1.5, Dtype::F32);
            add(format!("{l}.out_proj.weight"), &[D, hv * dv], 0.3, bf);
        } else {
            for (n, o, k) in [("q_proj", 2 * H * hd, D), ("k_proj", HKV * hd, D), ("v_proj", HKV * hd, D), ("o_proj", D, H * hd)] {
                add(format!("{p}.self_attn.{n}.weight"), &[o, k], 1.0 / (k as f32).sqrt(), bf);
            }
            add(format!("{p}.self_attn.q_norm.weight"), &[hd], 0.3, bf);
            add(format!("{p}.self_attn.k_norm.weight"), &[hd], 0.3, bf);
        }
        for (n, o, k) in [("gate_proj", F, D), ("up_proj", F, D), ("down_proj", D, F)] {
            add(format!("{p}.mlp.{n}.weight"), &[o, k], 1.0 / (k as f32).sqrt(), bf);
        }
        add(format!("{p}.input_layernorm.weight"), &[D], 0.3, bf);
        add(format!("{p}.post_attention_layernorm.weight"), &[D], 0.3, bf);
    }
    add("model.norm.weight".into(), &[D], 0.3, bf);
    let kinds: Vec<&str> = HYBRID_KINDS.iter().map(|&l| if l { "\"linear_attention\"" } else { "\"full_attention\"" }).collect();
    let text = format!(
        r#"{{"model_type":"qwen3_5_text","hidden_size":{D},"num_hidden_layers":{},"num_attention_heads":{H},
        "num_key_value_heads":{HKV},"head_dim":{hd},"intermediate_size":{F},"vocab_size":{V},
        "rms_norm_eps":1e-6,"tie_word_embeddings":true,"attn_output_gate":true,"layer_types":[{}],
        "linear_conv_kernel_dim":{kc},"linear_key_head_dim":{dk},"linear_num_key_heads":{hk},
        "linear_num_value_heads":{hv},"linear_value_head_dim":{dv},
        "rope_parameters":{{"rope_type":"default","rope_theta":1e7,"partial_rotary_factor":0.25}}}}"#,
        HYBRID_KINDS.len(),
        kinds.join(",")
    );
    let cfg = Config::from_json(&json::parse(&text).unwrap()).unwrap();
    LlamaModel::from_weights(cfg, &Weights::from_arrays(w), dev).unwrap()
}

fn cache_kv_bits(cache: &KvCache, layer: usize) -> Option<(Vec<u32>, Vec<u32>)> {
    let (k, v) = cache.stores(layer)?;
    let n = cache.len();
    Some((k.try_slice(2, 0, n).unwrap().to_bits().unwrap(), v.try_slice(2, 0, n).unwrap().to_bits().unwrap()))
}

fn cache_linear_bits(cache: &KvCache, layer: usize) -> Option<(Vec<u32>, Vec<u32>)> {
    let s = cache.linear_state(layer)?;
    Some((s.conv.to_bits().unwrap(), s.s.to_bits().unwrap()))
}
