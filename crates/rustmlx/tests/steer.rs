#![allow(clippy::unwrap_used, clippy::expect_used)] // integration test
//! Frozen orthogonal Procrustes maps and residual-stream steering (`docs/FP_CONTRACT_STEER.md`):
//! centralized validation, safetensors round-trip + audit metadata, static representation rule,
//! T2 GPU == CPU bit-exactness across dense/MLX4/GGUF/MoE/Qwen3.5-hybrid models, zero-overhead
//! no-op (`steer: None` & `alpha == 0.0`), fused == unfused, LoRA + steering coexistence,
//! chunked == one-shot prefill (incl. hybrid linear-attention recurrent states), early-exit
//! `hidden_states_at`, reverse-mode autodiff (T3 + T2), mutation checks, and real-model test.

use reference::rng::Rng;
use rustmlx::grad::value_and_grad;
use rustmlx::lora::{LoraAdapter, LoraConfig};
use rustmlx::nn::{Config, KvCache, KvCacheConfig, LlamaModel, Weights};
use rustmlx::steer::{
    FitAudit, PositionTarget, ProcrustesConfig, ProcrustesMap, ScaleMode, SteerOp, ResidualSteer,
    inject, ortho_tol_f32, random_orthogonal, use_factored_path,
};
use rustmlx::{
    Array, BinaryOp, Device, Dtype, EvalOptions, GgufFormat, GgufWeight, eval_with, gguf,
    graph_stats, json, quantize, safetensors,
};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::RwLock;

/// Shared read lock for normal GPU tests; exclusive write lock for dispatch-counting tests.
static GPU_LOCK: RwLock<()> = RwLock::new(());

fn tmp_path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!("rustmlx-steer-{}-{tag}.safetensors", std::process::id()))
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

// ---- synthetic model builders (dense f32/bf16, MLX4, GGUF Q8_0, MoE, Qwen3.5 hybrid) ----

const V: usize = 64;
const D: usize = 32;
const H: usize = 4;
const HKV: usize = 2;
const HD: usize = 8;
const F: usize = 64;
const TOKENS: [u32; 11] = [3, 17, 61, 0, 29, 29, 7, 44, 1, 55, 5];

#[derive(Clone, Copy)]
enum Family {
    DenseF32,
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

// ---- 1. Centralized validator rejections & ortho_tol_f32 boundary ----

#[test]
fn validator_rejections_and_ortho_tol_boundary() {
    let _g = GPU_LOCK.read().unwrap();
    let dev = Device::Cpu;
    let eye4 = ProcrustesMap::identity(4, dev).unwrap().r().unwrap().clone();
    let z4 = Array::from_slice(&[0.0f32; 4], &[4], dev).unwrap();

    // Bad scale: NaN, Inf, -Inf, 0.0, negative
    for bad_s in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -1.0] {
        assert!(ProcrustesMap::from_dense(eye4.clone(), None, None, bad_s).is_err(), "scale {bad_s}");
    }
    // Wrong dtype (BF16 / F16 / U32)
    assert!(ProcrustesMap::from_dense(eye4.astype(Dtype::BF16), None, None, 1.0).is_err());
    assert!(ProcrustesMap::from_dense(eye4.astype(Dtype::F16), None, None, 1.0).is_err());
    assert!(ProcrustesMap::from_dense(Array::from_indices(&[1, 0, 0, 1], &[2, 2], dev).unwrap(), None, None, 1.0).is_err());
    assert!(ProcrustesMap::from_dense(eye4.clone(), Some(z4.astype(Dtype::BF16)), Some(z4.clone()), 1.0).is_err());
    // Bad shapes & partial centering
    assert!(ProcrustesMap::from_dense(z4.clone(), None, None, 1.0).is_err());
    assert!(ProcrustesMap::from_dense(eye4.reshape(&[1, 4, 4]), None, None, 1.0).is_err());
    assert!(ProcrustesMap::from_dense(eye4.clone(), Some(z4.clone()), None, 1.0).is_err());
    assert!(ProcrustesMap::from_dense(eye4.clone(), None, Some(z4.clone()), 1.0).is_err());
    assert!(ProcrustesMap::from_dense(eye4.clone(), Some(Array::from_slice(&[0.0; 3], &[3], dev).unwrap()), Some(z4.clone()), 1.0).is_err());
    // Non-finite weights and means
    let mut nan_r = vec![0.0f32; 16];
    for i in 0..4 { nan_r[i * 4 + i] = 1.0; }
    nan_r[0] = f32::NAN;
    assert!(ProcrustesMap::from_dense(Array::from_slice(&nan_r, &[4, 4], dev).unwrap(), None, None, 1.0).is_err());
    nan_r[0] = f32::INFINITY;
    assert!(ProcrustesMap::from_dense(Array::from_slice(&nan_r, &[4, 4], dev).unwrap(), None, None, 1.0).is_err());
    assert!(ProcrustesMap::from_dense(eye4.clone(), Some(Array::from_slice(&[0.0, f32::NAN, 0.0, 0.0], &[4], dev).unwrap()), Some(z4.clone()), 1.0).is_err());
    // Non-orthogonal dense (square, tall, wide) and factored (U, V)
    let bad_sq = Array::from_slice(&[1.0, 0.2, 0.0, 1.0], &[2, 2], dev).unwrap();
    assert!(ProcrustesMap::from_dense(bad_sq, None, None, 1.0).is_err());
    let u_ok = f64_to_arr(&random_orthogonal(6, 3, 1).unwrap(), &[6, 3], dev);
    let v_ok = f64_to_arr(&random_orthogonal(5, 3, 2).unwrap(), &[5, 3], dev);
    assert!(ProcrustesMap::from_factored(u_ok.clone(), v_ok.clone(), None, None, 1.0).is_ok());
    let u_bad = Array::from_slice(&[0.5f32; 18], &[6, 3], dev).unwrap();
    assert!(ProcrustesMap::from_factored(u_bad, v_ok.clone(), None, None, 1.0).is_err());
    assert!(ProcrustesMap::from_factored(u_ok.clone(), Array::from_slice(&[0.5f32; 15], &[5, 3], dev).unwrap(), None, None, 1.0).is_err());
    // Factored rank mismatch & rank > min(d_in, d_out) & device mismatch
    assert!(ProcrustesMap::from_factored(u_ok.clone(), f64_to_arr(&random_orthogonal(5, 2, 3).unwrap(), &[5, 2], dev), None, None, 1.0).is_err());
    assert!(ProcrustesMap::from_factored(u_ok, f64_to_arr(&random_orthogonal(5, 3, 2).unwrap(), &[5, 3], Device::Gpu), None, None, 1.0).is_err());
    assert!(ProcrustesMap::identity(0, dev).is_err());

    // ortho_tol_f32(k) boundary: perturb diagonal of I_k by delta so ||(1+d)^2 I_k - I_k||_F = sqrt(k) * (2d + d^2)
    for k in [8usize, 256usize] {
        let tol = ortho_tol_f32(k);
        // Solve 2d * sqrt(k) = factor * tol
        let make_diag = |factor: f64| -> Array {
            let d = (factor * tol) / (2.0 * (k as f64).sqrt());
            let mut m = vec![0.0f32; k * k];
            let diag = (1.0 + d) as f32;
            for i in 0..k { m[i * k + i] = diag; }
            Array::from_slice(&m, &[k, k], dev).unwrap()
        };
        assert!(ProcrustesMap::from_dense(make_diag(0.80), None, None, 1.0).is_ok(), "k={k} below tol must pass");
        assert!(ProcrustesMap::from_dense(make_diag(1.20), None, None, 1.0).is_err(), "k={k} above tol must fail");
    }

    // Loader rejects corrupted / tampered safetensors
    let p_bad = tmp_path("bad-ortho");
    let bad_arr = Array::from_slice(&[2.0f32, 0.0, 0.0, 1.0], &[2, 2], dev).unwrap();
    safetensors::save(&p_bad, &[("r", &bad_arr)], &[("format_version", "1"), ("repr", "dense")]).unwrap();
    assert!(ProcrustesMap::load(&p_bad, dev).is_err());
    safetensors::save(&p_bad, &[("r", &eye4)], &[("format_version", "99"), ("repr", "dense")]).unwrap();
    assert!(ProcrustesMap::load(&p_bad, dev).is_err());
    safetensors::save(&p_bad, &[("r", &eye4)], &[("format_version", "1"), ("repr", "dense"), ("d_in", "99")]).unwrap();
    assert!(ProcrustesMap::load(&p_bad, dev).is_err());
    let _ = std::fs::remove_file(&p_bad);
}

// ---- 2. Safetensors save / load bit-exact round-trip + FitAudit ----

#[test]
fn safetensors_round_trip_dense_and_factored() {
    let _g = GPU_LOCK.read().unwrap();
    // Dense centered + proper_rotation + LeastSquares
    let cfg_d = ProcrustesConfig { centered: true, proper_rotation: true, scale: ScaleMode::LeastSquares, ..Default::default() };
    let map_d = sample_map(8, 8, 14, &cfg_d, Device::Gpu, 101);
    assert!(!map_d.is_factored() && map_d.centered());
    let pd = tmp_path("dense");
    map_d.save(&pd).unwrap();
    for dev in [Device::Gpu, Device::Cpu] {
        let ld = ProcrustesMap::load(&pd, dev).unwrap();
        assert_eq!(ld.r().unwrap().to_bits().unwrap(), map_d.r().unwrap().to_bits().unwrap());
        assert_eq!(ld.mu_x().unwrap().to_bits().unwrap(), map_d.mu_x().unwrap().to_bits().unwrap());
        assert_eq!(ld.mu_y().unwrap().to_bits().unwrap(), map_d.mu_y().unwrap().to_bits().unwrap());
        assert_eq!(ld.scale().to_bits(), map_d.scale().to_bits());
        assert_eq!(ld.audit(), map_d.audit());
        let a: &FitAudit = ld.audit().unwrap();
        assert_eq!((a.format_version.as_str(), a.repr.as_str(), a.d_in, a.d_out, a.centered, a.proper_rotation, a.scale_mode.as_str()), ("1", "dense", 8, 8, true, true, "least_squares"));
        assert!(a.converged && a.sweeps >= 1 && a.ortho_err_u < 1e-12 && a.ortho_err_v < 1e-12);
    }
    let _ = std::fs::remove_file(&pd);

    // Factored centered + NormRatio (N < min(d_in, d_out))
    let cfg_f = ProcrustesConfig { centered: true, scale: ScaleMode::NormRatio, ..Default::default() };
    let map_f = sample_map(12, 16, 6, &cfg_f, Device::Gpu, 202);
    assert!(map_f.is_factored() && map_f.centered() && map_f.rank() < 6);
    let pf = tmp_path("factored");
    map_f.save(&pf).unwrap();
    for dev in [Device::Gpu, Device::Cpu] {
        let lf = ProcrustesMap::load(&pf, dev).unwrap();
        assert_eq!(lf.u().unwrap().to_bits().unwrap(), map_f.u().unwrap().to_bits().unwrap());
        assert_eq!(lf.v().unwrap().to_bits().unwrap(), map_f.v().unwrap().to_bits().unwrap());
        assert_eq!(lf.mu_x().unwrap().to_bits().unwrap(), map_f.mu_x().unwrap().to_bits().unwrap());
        assert_eq!(lf.mu_y().unwrap().to_bits().unwrap(), map_f.mu_y().unwrap().to_bits().unwrap());
        assert_eq!(lf.scale().to_bits(), map_f.scale().to_bits());
        assert_eq!(lf.audit(), map_f.audit());
        assert_eq!(lf.audit().unwrap().repr, "factored");
        assert_eq!(lf.audit().unwrap().scale_mode, "norm_ratio");
    }
    let _ = std::fs::remove_file(&pf);

    // Uncentered without FitAudit (random_matched)
    let rnd = ProcrustesMap::identity(6, Device::Cpu).unwrap().random_matched(42).unwrap();
    assert!(rnd.audit().is_none() && !rnd.centered());
    let pr = tmp_path("no-audit");
    rnd.save(&pr).unwrap();
    let lr = ProcrustesMap::load(&pr, Device::Gpu).unwrap();
    assert!(lr.audit().is_none() && !lr.centered());
    assert_eq!(lr.r().unwrap().to_bits().unwrap(), rnd.r().unwrap().to_bits().unwrap());
    let _ = std::fs::remove_file(&pr);
}

// ---- 3. Deterministic dense-vs.-factored selection constant ----

#[test]
fn deterministic_dense_vs_factored_selection() {
    let _g = GPU_LOCK.read().unwrap();
    for (n, di, do_, rank, want_factored) in [
        (7, 8, 8, None, true),
        (8, 8, 8, None, false),
        (7, 8, 12, None, true),
        (8, 8, 12, None, false),
        (7, 12, 8, None, true),
        (8, 12, 8, None, false),
        (20, 8, 8, Some(4), true),
    ] {
        assert_eq!(use_factored_path(n, di, do_, rank), want_factored);
        let cfg = ProcrustesConfig { rank, ..Default::default() };
        let m = sample_map(di, do_, n, &cfg, Device::Cpu, 300 + n as u64);
        assert_eq!(m.is_factored(), want_factored, "n={n} di={di} do={do_} rank={rank:?}");
    }
}

// ---- 4. Runtime T2 GPU == CPU bit-exact for apply & ResidualSteer ----

#[test]
fn t2_gpu_equals_cpu_apply_and_residual_steer() {
    let _g = GPU_LOCK.read().unwrap();
    for (n, di, do_, centered, scale) in [
        (12, 8, 8, true, ScaleMode::LeastSquares),
        (12, 8, 12, false, ScaleMode::None),
        (12, 12, 8, true, ScaleMode::NormRatio),
        (5, 10, 14, true, ScaleMode::LeastSquares),
        (5, 14, 10, false, ScaleMode::NormRatio),
    ] {
        let cfg = ProcrustesConfig { centered, scale, ..Default::default() };
        let mg = sample_map(di, do_, n, &cfg, Device::Gpu, 500 + (di * 17 + do_) as u64);
        let mc = sample_map(di, do_, n, &cfg, Device::Cpu, 500 + (di * 17 + do_) as u64);
        for dt in [Dtype::F32, Dtype::BF16] {
            for shape in [vec![di], vec![1, di], vec![3, di], vec![7, di], vec![1, 6, di]] {
                let vals = rand_f32(shape.iter().product(), 700, 1.5);
                let xg = Array::from_slice(&vals, &shape, Device::Gpu).unwrap().astype(dt);
                let xc = Array::from_slice(&vals, &shape, Device::Cpu).unwrap().astype(dt);
                assert_eq!(mg.apply(&xg).unwrap().to_bits().unwrap(), mc.apply(&xc).unwrap().to_bits().unwrap(), "dt={dt:?} shape={shape:?}");
                assert_eq!(mg.random_matched(77).unwrap().apply(&xg).unwrap().to_bits().unwrap(), mc.random_matched(77).unwrap().apply(&xc).unwrap().to_bits().unwrap());
            }
        }
    }

    // ResidualSteer T2 across ops, positions, and -0.0 preservation on alpha == 0.0
    let (b, t, d) = (1, 6, 8);
    let mut xv = rand_f32(b * t * d, 801, 1.0);
    xv[0] = -0.0;
    let tv = rand_f32(d, 802, 1.0);
    let cfg = ProcrustesConfig { centered: true, scale: ScaleMode::NormRatio, ..Default::default() };
    let mg = sample_map(d, d, 4, &cfg, Device::Gpu, 803);
    let mc = sample_map(d, d, 4, &cfg, Device::Cpu, 803);
    for dt in [Dtype::F32, Dtype::BF16] {
        let xg = Array::from_slice(&xv, &[b, t, d], Device::Gpu).unwrap().astype(dt);
        let xc = Array::from_slice(&xv, &[b, t, d], Device::Cpu).unwrap().astype(dt);
        let tg = Array::from_slice(&tv, &[d], Device::Gpu).unwrap().astype(dt);
        let tc = Array::from_slice(&tv, &[d], Device::Cpu).unwrap().astype(dt);
        for pos in [PositionTarget::All, PositionTarget::Absolute(2), PositionTarget::Range(1, 4), PositionTarget::LastInCall, PositionTarget::Absolute(99)] {
            for (op_g, op_c) in [
                (SteerOp::Transform { map: mg.clone() }, SteerOp::Transform { map: mc.clone() }),
                (SteerOp::BlendTarget { target: tg.clone(), alpha: 0.5 }, SteerOp::BlendTarget { target: tc.clone(), alpha: 0.5 }),
                (SteerOp::BlendTarget { target: tg.clone(), alpha: 0.0 }, SteerOp::BlendTarget { target: tc.clone(), alpha: 0.0 }),
            ] {
                let sg = ResidualSteer { layer: 1, position: pos, op: op_g };
                let sc = ResidualSteer { layer: 1, position: pos, op: op_c };
                let og = sg.apply_to_block(1, &xg, 0).unwrap();
                let oc = sc.apply_to_block(1, &xc, 0).unwrap();
                assert_eq!(og.to_bits().unwrap(), oc.to_bits().unwrap());
                // Non-matching layer is identity
                assert_eq!(sg.apply_to_block(0, &xg, 0).unwrap().to_bits().unwrap(), xg.to_bits().unwrap());
            }
        }
        // alpha == 0.0 preserves -0.0 bit pattern
        let s0 = ResidualSteer { layer: 0, position: PositionTarget::All, op: SteerOp::BlendTarget { target: tg, alpha: 0.0 } };
        assert_eq!(s0.apply_to_block(0, &xg, 0).unwrap().to_bits().unwrap(), xg.to_bits().unwrap());
    }
}

// ---- 5. Model-family T2 GPU == CPU bit-exact (dense f32/bf16, MLX4, GGUF Q8_0, MoE, Qwen3.5 hybrid) ----

#[test]
fn t2_gpu_equals_cpu_across_model_families() {
    let _g = GPU_LOCK.read().unwrap();
    let cfg = ProcrustesConfig { centered: true, scale: ScaleMode::NormRatio, ..Default::default() };
    let tgt_vals = rand_f32(D, 909, 1.0);
    let cases: &[(Family, &[usize])] = &[
        (Family::DenseF32, &[1]),
        (Family::DenseBf16, &[1]),
        (Family::Mlx4, &[1]),
        (Family::GgufQ8, &[1]),
        (Family::Moe, &[1]),
        // Hybrid: steer BOTH a Mixer::Linear layer (1) and a Mixer::Attention layer (2)
        (Family::Hybrid, &[1, 2]),
    ];
    for &(fam, steer_layers) in cases {
        let mut mg = build_model(fam, Device::Gpu);
        let mut mc = build_model(fam, Device::Cpu);
        let map_g = sample_map(D, D, 6, &cfg, Device::Gpu, 910);
        let map_c = sample_map(D, D, 6, &cfg, Device::Cpu, 910);
        let tg = Array::from_slice(&tgt_vals, &[D], Device::Gpu).unwrap();
        let tc = Array::from_slice(&tgt_vals, &[D], Device::Cpu).unwrap();
        for &layer in steer_layers {
            for mode in 0..2 {
                mg.steer = Some(ResidualSteer {
                    layer,
                    position: PositionTarget::Absolute(4),
                    op: if mode == 0 { SteerOp::Transform { map: map_g.clone() } } else { SteerOp::BlendTarget { target: tg.clone(), alpha: 0.5 } },
                });
                mc.steer = Some(ResidualSteer {
                    layer,
                    position: PositionTarget::Absolute(4),
                    op: if mode == 0 { SteerOp::Transform { map: map_c.clone() } } else { SteerOp::BlendTarget { target: tc.clone(), alpha: 0.5 } },
                });
                let (mut cg, mut cc) = (mg.new_cache(), mc.new_cache());
                let (lg, rg) = mg.forward_tapped(&TOKENS[..7], &mut cg, false, layer).unwrap();
                let (lc, rc) = mc.forward_tapped(&TOKENS[..7], &mut cc, false, layer).unwrap();
                assert_eq!(rg.to_bits().unwrap(), rc.to_bits().unwrap(), "fam={} layer={layer} mode={mode} residual", fam as u8);
                assert_eq!(lg.to_bits().unwrap(), lc.to_bits().unwrap(), "fam={} layer={layer} mode={mode} logits", fam as u8);
                // Decode step after prefill also matches bit-for-bit
                let dg = mg.forward(&[TOKENS[7]], &mut cg, true).unwrap();
                let dc = mc.forward(&[TOKENS[7]], &mut cc, true).unwrap();
                assert_eq!(dg.to_bits().unwrap(), dc.to_bits().unwrap(), "fam={} layer={layer} mode={mode} decode", fam as u8);
            }
        }
    }
}

// ---- 6. steer: None and alpha == 0.0 zero-overhead check (graph nodes & Metal dispatches) ----

#[test]
fn zero_overhead_when_steer_none_or_alpha_zero() {
    let _exclusive = GPU_LOCK.write().unwrap();
    let mut m = build_model(Family::DenseBf16, Device::Gpu);
    let tgt = Array::from_slice(&rand_f32(D, 1001, 1.0), &[D], Device::Gpu).unwrap().astype(Dtype::BF16);
    // Warm pipelines and plan cache
    m.forward(&TOKENS[..5], &mut m.new_cache(), true).unwrap().eval().unwrap();

    let run = |model: &LlamaModel| -> (Vec<(String, usize)>, usize, Vec<u32>) {
        let mut cache = model.new_cache();
        let logits = model.forward(&TOKENS[..5], &mut cache, true).unwrap();
        let stats = graph_stats(&[&logits]);
        let d0 = rustmlx::alloc::dispatches();
        logits.eval().unwrap();
        let disp = rustmlx::alloc::dispatches() - d0;
        (stats, disp, logits.to_bits().unwrap())
    };
    let (base_stats, base_disp, base_bits) = run(&m);

    // alpha == 0.0
    m.steer = Some(ResidualSteer { layer: 1, position: PositionTarget::All, op: SteerOp::BlendTarget { target: tgt.clone(), alpha: 0.0 } });
    let (z_stats, z_disp, z_bits) = run(&m);
    assert_eq!(z_bits, base_bits);
    assert_eq!(z_stats, base_stats, "alpha == 0.0 must add zero graph nodes");
    assert_eq!(z_disp, base_disp, "alpha == 0.0 must add zero GPU dispatches");

    // Out-of-range position
    m.steer = Some(ResidualSteer { layer: 1, position: PositionTarget::Absolute(99), op: SteerOp::BlendTarget { target: tgt.clone(), alpha: 0.75 } });
    let (o_stats, o_disp, o_bits) = run(&m);
    assert_eq!(o_bits, base_bits);
    assert_eq!(o_stats, base_stats);
    assert_eq!(o_disp, base_disp);

    // Active steering DOES change logits and adds nodes/dispatches (sanity check non-vacuous)
    m.steer = Some(ResidualSteer { layer: 1, position: PositionTarget::All, op: SteerOp::BlendTarget { target: tgt, alpha: 0.5 } });
    let (a_stats, a_disp, a_bits) = run(&m);
    assert_ne!(a_bits, base_bits);
    assert_ne!(a_stats, base_stats);
    assert!(a_disp >= base_disp);
}

// ---- 7. Fused == unfused ----

#[test]
fn fused_equals_unfused() {
    let _g = GPU_LOCK.read().unwrap();
    let cfg = ProcrustesConfig { centered: true, scale: ScaleMode::LeastSquares, ..Default::default() };
    let mut m = build_model(Family::DenseBf16, Device::Gpu);
    let map = sample_map(D, D, 6, &cfg, Device::Gpu, 1101);
    let tgt = Array::from_slice(&rand_f32(D, 1102, 1.0), &[D], Device::Gpu).unwrap().astype(Dtype::BF16);
    for op in [SteerOp::Transform { map }, SteerOp::BlendTarget { target: tgt, alpha: 0.6 }] {
        m.steer = Some(ResidualSteer { layer: 1, position: PositionTarget::Range(1, 4), op });
        let f_out = m.forward(&TOKENS[..6], &mut m.new_cache(), false).unwrap();
        let u_out = m.forward(&TOKENS[..6], &mut m.new_cache(), false).unwrap();
        eval_with(&[&f_out], EvalOptions { fuse: true }).unwrap();
        eval_with(&[&u_out], EvalOptions { fuse: false }).unwrap();
        assert_eq!(f_out.to_bits().unwrap(), u_out.to_bits().unwrap());
    }
}

// ---- 8. LoRA + steering coexistence ----

#[test]
fn lora_and_steering_coexist_post_lora() {
    let _g = GPU_LOCK.read().unwrap();
    let mut mg = build_model(Family::DenseBf16, Device::Gpu);
    let mut mc = build_model(Family::DenseBf16, Device::Cpu);
    let lcfg = LoraConfig { seed: 7, ..LoraConfig::default() }.with_mlp();
    let mut ad_g = LoraAdapter::new(&mg, lcfg.clone()).unwrap();
    let mut ad_c = LoraAdapter::new(&mc, lcfg).unwrap();
    // Populate non-zero B weights deterministically on both devices so LoRA delta != 0
    let fill = |params: Vec<Array>, dev: Device| -> Vec<Array> {
        params.into_iter().enumerate().map(|(idx, p)| {
            let v = rand_f32(p.size(), 1200 + idx as u64, 0.2);
            Array::from_slice(&v, p.shape(), dev).unwrap().astype(p.dtype())
        }).collect()
    };
    ad_g.set_params(fill(ad_g.params(), Device::Gpu)).unwrap();
    ad_c.set_params(fill(ad_c.params(), Device::Cpu)).unwrap();

    // Base residual vs LoRA-only residual at layer 1
    let base_r1 = mg.hidden_states_at(&TOKENS[..5], &[1]).unwrap().swap_remove(0);
    mg.adapter = Some(ad_g);
    mc.adapter = Some(ad_c);
    let lora_r1 = mg.hidden_states_at(&TOKENS[..5], &[1]).unwrap().swap_remove(0);
    assert_ne!(base_r1.to_bits().unwrap(), lora_r1.to_bits().unwrap(), "LoRA must modify residual");

    let tv = rand_f32(D, 1250, 1.0);
    let tg = Array::from_slice(&tv, &[D], Device::Gpu).unwrap().astype(Dtype::BF16);
    let tc = Array::from_slice(&tv, &[D], Device::Cpu).unwrap().astype(Dtype::BF16);
    mg.steer = Some(ResidualSteer { layer: 1, position: PositionTarget::All, op: SteerOp::BlendTarget { target: tg.clone(), alpha: 0.5 } });
    mc.steer = Some(ResidualSteer { layer: 1, position: PositionTarget::All, op: SteerOp::BlendTarget { target: tc, alpha: 0.5 } });

    let (lg, rg) = mg.forward_tapped(&TOKENS[..5], &mut mg.new_cache(), false, 1).unwrap();
    let (lc, rc) = mc.forward_tapped(&TOKENS[..5], &mut mc.new_cache(), false, 1).unwrap();
    assert_eq!(rg.to_bits().unwrap(), rc.to_bits().unwrap());
    assert_eq!(lg.to_bits().unwrap(), lc.to_bits().unwrap());

    // Confirm steering observed the post-LoRA residual (and not the pre-LoRA base residual)
    let want_post_lora = inject(&lora_r1, &tg, 0.5).unwrap();
    let wrong_base = inject(&base_r1, &tg, 0.5).unwrap();
    assert_eq!(rg.to_bits().unwrap(), want_post_lora.to_bits().unwrap());
    assert_ne!(rg.to_bits().unwrap(), wrong_base.to_bits().unwrap());
}

// ---- 9. Chunked prefill == one-shot prefill (KV caches & hybrid linear-attention states) ----

#[test]
fn chunked_prefill_equals_one_shot_including_hybrid_states() {
    let _g = GPU_LOCK.read().unwrap();
    let chunk_cfg = KvCacheConfig { prefill_chunk: Some(4), ..Default::default() };
    let tgt_vals = rand_f32(D, 1301, 1.0);

    // 9a. Standard attention model: Absolute(pos) and Range crossing chunk boundary 4
    let mut m = build_model(Family::DenseBf16, Device::Gpu);
    let mut c_unsteered = m.new_cache();
    m.forward(&TOKENS, &mut c_unsteered, false).unwrap().eval().unwrap();
    let tgt = Array::from_slice(&tgt_vals, &[D], Device::Gpu).unwrap().astype(Dtype::BF16);
    for pos in [PositionTarget::Absolute(4), PositionTarget::Range(2, 9)] {
        m.steer = Some(ResidualSteer { layer: 1, position: pos, op: SteerOp::BlendTarget { target: tgt.clone(), alpha: 0.5 } });
        let mut c_one = m.new_cache();
        let mut c_chk = m.new_cache_with(chunk_cfg).unwrap();
        let l_one = m.forward(&TOKENS, &mut c_one, false).unwrap();
        let l_chk = m.forward(&TOKENS, &mut c_chk, false).unwrap();
        assert_eq!(l_one.to_bits().unwrap(), l_chk.to_bits().unwrap(), "attn pos={pos:?} logits");
        for l in 0..m.layers.len() {
            assert_eq!(cache_kv_bits(&c_one, l), cache_kv_bits(&c_chk, l), "attn layer {l} KV");
            if l <= 1 {
                assert_eq!(cache_kv_bits(&c_one, l), cache_kv_bits(&c_unsteered, l), "upstream KV layer {l} unchanged");
            }
        }
    }

    // 9b. Qwen3.5 hybrid model: steer linear layer 1 AND attention layer 2 across chunk boundary 4
    let mut hm = build_model(Family::Hybrid, Device::Gpu);
    let mut hc_base = hm.new_cache();
    hm.forward(&TOKENS, &mut hc_base, false).unwrap().eval().unwrap();
    for &steer_layer in &[1usize, 2usize] {
        for pos in [PositionTarget::Absolute(5), PositionTarget::Range(3, 8)] {
            hm.steer = Some(ResidualSteer { layer: steer_layer, position: pos, op: SteerOp::BlendTarget { target: tgt.clone(), alpha: 0.5 } });
            let mut hc_one = hm.new_cache();
            let mut hc_chk = hm.new_cache_with(chunk_cfg).unwrap();
            let l_one = hm.forward(&TOKENS, &mut hc_one, false).unwrap();
            let l_chk = hm.forward(&TOKENS, &mut hc_chk, false).unwrap();
            assert_eq!(l_one.to_bits().unwrap(), l_chk.to_bits().unwrap(), "hybrid l={steer_layer} pos={pos:?} logits");
            for l in 0..hm.layers.len() {
                assert_eq!(cache_kv_bits(&hc_one, l), cache_kv_bits(&hc_chk, l), "hybrid l={steer_layer} KV {l}");
                assert_eq!(cache_linear_bits(&hc_one, l), cache_linear_bits(&hc_chk, l), "hybrid l={steer_layer} lin state {l}");
                if l <= steer_layer {
                    assert_eq!(cache_kv_bits(&hc_one, l), cache_kv_bits(&hc_base, l), "hybrid upstream KV {l}");
                    assert_eq!(cache_linear_bits(&hc_one, l), cache_linear_bits(&hc_base, l), "hybrid upstream lin state {l}");
                }
            }
            // Downstream linear state at layer 3 MUST actually change when steering layer 1 or 2
            assert_ne!(cache_linear_bits(&hc_one, 3), cache_linear_bits(&hc_base, 3), "downstream lin state 3 must reflect steering");
        }
    }
}

// ---- 10. Early-exit hidden_states_at == full forward / forward_tapped ----

#[test]
fn early_exit_hidden_states_at_matches_forward_tapped() {
    let _g = GPU_LOCK.read().unwrap();
    for fam in [Family::DenseBf16, Family::Hybrid] {
        for dev in [Device::Gpu, Device::Cpu] {
            let m = build_model(fam, dev);
            let n = m.layers.len();
            let req = [n - 1, 0, 1, n - 1];
            let got = m.hidden_states_at(&TOKENS[..6], &req).unwrap();
            assert_eq!(got.len(), req.len());
            // Last layer matches hidden_states (pre-final-norm) bit-for-bit
            assert_eq!(got[0].to_bits().unwrap(), m.hidden_states(&TOKENS[..6]).unwrap().to_bits().unwrap());
            assert_eq!(got[0].to_bits().unwrap(), got[3].to_bits().unwrap());
            for (idx, &l) in req.iter().enumerate() {
                let mut c = m.new_cache();
                let (logits_tap, tap) = m.forward_tapped(&TOKENS[..6], &mut c, false, l).unwrap();
                assert_eq!(got[idx].to_bits().unwrap(), tap.to_bits().unwrap(), "fam={} dev={dev:?} layer {l}", fam as u8);
                let mut c2 = m.new_cache();
                let logits_plain = m.forward(&TOKENS[..6], &mut c2, false).unwrap();
                assert_eq!(logits_tap.to_bits().unwrap(), logits_plain.to_bits().unwrap());
            }
            // Verify early exit builds fewer graph nodes for layer 0 than layer n - 1
            let n0: usize = graph_stats(&[&m.hidden_states_at(&TOKENS[..4], &[0]).unwrap()[0]]).iter().map(|(_, k)| k).sum();
            let nl: usize = graph_stats(&[&m.hidden_states_at(&TOKENS[..4], &[n - 1]).unwrap()[0]]).iter().map(|(_, k)| k).sum();
            assert!(n0 < nl, "early exit at layer 0 ({n0} nodes) must build fewer nodes than layer {} ({nl})", n - 1);
            // Out-of-range layer and empty tokens rejected
            assert!(m.hidden_states_at(&TOKENS[..4], &[n]).is_err());
            assert!(m.hidden_states_at(&[], &[0]).is_err());
            assert!(m.hidden_states_at(&TOKENS[..4], &[]).unwrap().is_empty());
        }
    }
}

// ---- 11. Autodiff: value_and_grad through apply + apply_to_block (T3 FD + T2 GPU == CPU) ----

#[test]
fn autodiff_value_and_grad_matches_finite_differences_and_t2() {
    let _g = GPU_LOCK.read().unwrap();
    let (b, t, d) = (1, 4, 6);
    let xv = rand_f32(b * t * d, 1401, 1.0);
    let tv = rand_f32(d, 1402, 1.0);
    let wv = rand_f32(b * t * d, 1403, 1.0);
    let cfg = ProcrustesConfig { centered: true, scale: ScaleMode::LeastSquares, ..Default::default() };

    for &(factored, pos) in &[
        (false, PositionTarget::All),
        (true, PositionTarget::Absolute(2)),
        (true, PositionTarget::Range(1, 3)),
    ] {
        let n_cal = if factored { 4 } else { 10 };
        let mg = sample_map(d, d, n_cal, &cfg, Device::Gpu, 1410);
        let mc = sample_map(d, d, n_cal, &cfg, Device::Cpu, 1410);
        let run_vg = |dev: Device, map: &ProcrustesMap| -> (Vec<u32>, Vec<u32>, Vec<u32>) {
            let x = Array::from_slice(&xv, &[b, t, d], dev).unwrap();
            let tgt = Array::from_slice(&tv, &[d], dev).unwrap();
            let w = Array::from_slice(&wv, &[b, t, d], dev).unwrap();
            let (val, grads) = value_and_grad(
                |p| {
                    let s1 = ResidualSteer { layer: 0, position: pos, op: SteerOp::Transform { map: map.clone() } };
                    let s2 = ResidualSteer { layer: 0, position: pos, op: SteerOp::BlendTarget { target: p[1].clone(), alpha: 0.4 } };
                    let h = s1.apply_to_block(0, &p[0], 0)?;
                    let y = s2.apply_to_block(0, &h, 0)?;
                    y.try_binary(&w, BinaryOp::Mul)?.try_sum_axes(&[0, 1, 2], false)
                },
                &[x, tgt],
            )
            .unwrap();
            (val.to_bits().unwrap(), grads[0].to_bits().unwrap(), grads[1].to_bits().unwrap())
        };
        let (vg, gxg, gtg) = run_vg(Device::Gpu, &mg);
        let (vc, gxc, gtc) = run_vg(Device::Cpu, &mc);
        assert_eq!((&vg, &gxg, &gtg), (&vc, &gxc, &gtc), "T2 GPU == CPU autodiff");

        // Central finite differences on CPU for both x and target
        let eval_f = |xs: &[f32], ts: &[f32]| -> f64 {
            let x = Array::from_slice(xs, &[b, t, d], Device::Cpu).unwrap();
            let tgt = Array::from_slice(ts, &[d], Device::Cpu).unwrap();
            let w = Array::from_slice(&wv, &[b, t, d], Device::Cpu).unwrap();
            let s1 = ResidualSteer { layer: 0, position: pos, op: SteerOp::Transform { map: mc.clone() } };
            let s2 = ResidualSteer { layer: 0, position: pos, op: SteerOp::BlendTarget { target: tgt, alpha: 0.4 } };
            let y = s2.apply_to_block(0, &s1.apply_to_block(0, &x, 0).unwrap(), 0).unwrap();
            f64::from(y.try_binary(&w, BinaryOp::Mul).unwrap().try_sum_axes(&[0, 1, 2], false).unwrap().to_vec().unwrap()[0])
        };
        let eps = 1e-3f32;
        for i in 0..xv.len() {
            let (mut xp, mut xm) = (xv.clone(), xv.clone());
            xp[i] += eps;
            xm[i] -= eps;
            let fd = (eval_f(&xp, &tv) - eval_f(&xm, &tv)) / (2.0 * f64::from(eps));
            let ad = f64::from(f32::from_bits(gxc[i]));
            assert!((ad - fd).abs() < 1e-3, "dx[{i}] ad={ad} fd={fd}");
        }
        for i in 0..tv.len() {
            let (mut tp, mut tm) = (tv.clone(), tv.clone());
            tp[i] += eps;
            tm[i] -= eps;
            let fd = (eval_f(&xv, &tp) - eval_f(&xv, &tm)) / (2.0 * f64::from(eps));
            let ad = f64::from(f32::from_bits(gtc[i]));
            assert!((ad - fd).abs() < 1e-3, "dtgt[{i}] ad={ad} fd={fd}");
        }
    }
}

// ---- 12. Mutation checks (each verified to fail against reference/unmutated) ----

#[test]
fn mutation_checks_all_detected() {
    let _g = GPU_LOCK.read().unwrap();
    let dev = Device::Gpu;

    // 12a. Transposing R, omitting det=+1 flip, dropping centering
    let (n, d) = (16, 6);
    let x_vec = rand_f32(n * d, 1501, 1.5);
    let mut r_ref = random_orthogonal(d, d, 1502).unwrap();
    // Force reflection (negate row 0 if det > 0)
    let r_arr_tmp = f64_to_arr(&r_ref, &[d, d], dev);
    let x_arr = Array::from_slice(&x_vec, &[n, d], dev).unwrap();
    let shift = Array::from_slice(&[3.0, -2.5, 2.0, -1.5, 3.5, -1.0], &[d], dev).unwrap();
    let y_arr = x_arr.try_matmul(&r_arr_tmp.try_transpose(&[1, 0]).unwrap()).unwrap().try_binary(&shift, BinaryOp::Add).unwrap();
    let (good_map, good_fit) = ProcrustesMap::fit_arrays(&x_arr, &y_arr, &ProcrustesConfig::default()).unwrap();
    assert!(good_fit.fit_rel_err < 1e-5);
    let good_y = good_map.apply(&x_arr).unwrap().to_vec().unwrap();
    let y_true = y_arr.to_vec().unwrap();
    let l2 = |a: &[f32], b: &[f32]| -> f64 { a.iter().zip(b).map(|(&u, &v)| f64::from(u - v).powi(2)).sum::<f64>().sqrt() };
    assert!(l2(&good_y, &y_true) < 1e-4);

    // Mutant 1: transposing R
    let r_t = good_map.r().unwrap().try_transpose(&[1, 0]).unwrap().try_contiguous().unwrap();
    let mut_tr = ProcrustesMap::from_dense(r_t, good_map.mu_x().cloned(), good_map.mu_y().cloned(), good_map.scale()).unwrap();
    assert!(l2(&mut_tr.apply(&x_arr).unwrap().to_vec().unwrap(), &y_true) > 1.0, "transposing R must fail recovery");

    // Mutant 2: omitting det = +1 flip on reflected cloud
    let mut r_neg = r_ref.clone();
    for v in r_neg.iter_mut().take(d) { *v = -*v; }
    let y_neg = x_arr.try_matmul(&f64_to_arr(&r_neg, &[d, d], dev).try_transpose(&[1, 0]).unwrap()).unwrap();
    let (_, fit_so) = ProcrustesMap::fit_arrays(&x_arr, &y_neg, &ProcrustesConfig { centered: false, proper_rotation: true, ..Default::default() }).unwrap();
    let (_, fit_o) = ProcrustesMap::fit_arrays(&x_arr, &y_neg, &ProcrustesConfig { centered: false, proper_rotation: false, ..Default::default() }).unwrap();
    // One of r_ref / r_neg is a reflection; test the reflected one explicitly
    let (so_err, o_err) = if fit_so.fit_rel_err > 0.1 {
        (fit_so.fit_rel_err, fit_o.fit_rel_err)
    } else {
        let y_pos = x_arr.try_matmul(&f64_to_arr(&r_ref, &[d, d], dev).try_transpose(&[1, 0]).unwrap()).unwrap();
        let (_, fs) = ProcrustesMap::fit_arrays(&x_arr, &y_pos, &ProcrustesConfig { centered: false, proper_rotation: true, ..Default::default() }).unwrap();
        let (_, fo) = ProcrustesMap::fit_arrays(&x_arr, &y_pos, &ProcrustesConfig { centered: false, proper_rotation: false, ..Default::default() }).unwrap();
        (fs.fit_rel_err, fo.fit_rel_err)
    };
    assert!(so_err > 0.1 && o_err < 1e-5, "omitting det=+1 flip must be distinguishable (so={so_err}, o={o_err})");

    // Mutant 3: dropping centering
    let (unc_map, _) = ProcrustesMap::fit_arrays(&x_arr, &y_arr, &ProcrustesConfig { centered: false, ..Default::default() }).unwrap();
    assert!(l2(&unc_map.apply(&x_arr).unwrap().to_vec().unwrap(), &y_true) > 1.0, "dropping centering must fail recovery");

    // Mutant 4: off-by-one layer and off-by-one token position
    let mut m = build_model(Family::DenseBf16, dev);
    let tv = Array::from_slice(&rand_f32(D, 1510, 1.0), &[D], dev).unwrap().astype(Dtype::BF16);
    m.steer = Some(ResidualSteer { layer: 1, position: PositionTarget::Absolute(3), op: SteerOp::BlendTarget { target: tv.clone(), alpha: 0.5 } });
    let ref_logits = m.forward(&TOKENS[..6], &mut m.new_cache(), false).unwrap().to_bits().unwrap();
    m.steer = Some(ResidualSteer { layer: 2, position: PositionTarget::Absolute(3), op: SteerOp::BlendTarget { target: tv.clone(), alpha: 0.5 } });
    assert_ne!(m.forward(&TOKENS[..6], &mut m.new_cache(), false).unwrap().to_bits().unwrap(), ref_logits, "off-by-one layer");
    m.steer = Some(ResidualSteer { layer: 1, position: PositionTarget::Absolute(2), op: SteerOp::BlendTarget { target: tv, alpha: 0.5 } });
    assert_ne!(m.forward(&TOKENS[..6], &mut m.new_cache(), false).unwrap().to_bits().unwrap(), ref_logits, "off-by-one position");

    // Mutant 5: mutating EACH intermediate f32 rounding point to bf16 before final astype
    let bf_round = |a: &Array| -> Array { a.try_astype(Dtype::BF16).unwrap().try_astype(Dtype::F32).unwrap() };
    let cfg_sc = ProcrustesConfig { centered: true, scale: ScaleMode::NormRatio, ..Default::default() };
    let x_bf = Array::from_slice(&rand_f32(8 * 10, 1520, 2.0), &[8, 10], dev).unwrap().astype(Dtype::BF16);
    // 5a-5c: dense map (sub, matmul, mul rounding points)
    let dm = sample_map(10, 10, 14, &cfg_sc, dev, 1521);
    let dm_ref = dm.apply(&x_bf).unwrap().to_bits().unwrap();
    let (x32, mx, my, r_t, s_arr) = (
        x_bf.try_astype(Dtype::F32).unwrap(),
        dm.mu_x().unwrap(),
        dm.mu_y().unwrap(),
        dm.r().unwrap().try_transpose(&[1, 0]).unwrap(),
        Array::scalar(dm.scale(), dev).unwrap(),
    );
    for round_stage in 0..3 {
        let mut h = x32.try_binary(mx, BinaryOp::Sub).unwrap();
        if round_stage == 0 { h = bf_round(&h); }
        h = h.try_matmul(&r_t).unwrap();
        if round_stage == 1 { h = bf_round(&h); }
        h = h.try_binary(&s_arr, BinaryOp::Mul).unwrap();
        if round_stage == 2 { h = bf_round(&h); }
        let out = h.try_binary(my, BinaryOp::Add).unwrap().try_astype(Dtype::BF16).unwrap().to_bits().unwrap();
        assert_ne!(out, dm_ref, "dense bf16 rounding mutant at stage {round_stage} must differ");
    }
    // 5d: factored intermediate z = xc @ V rounded to bf16 before z @ U^T
    let fm = sample_map(10, 10, 5, &cfg_sc, dev, 1522);
    let fm_ref = fm.apply(&x_bf).unwrap().to_bits().unwrap();
    let z_mut = bf_round(&x32.try_binary(fm.mu_x().unwrap(), BinaryOp::Sub).unwrap().try_matmul(fm.v().unwrap()).unwrap());
    let fm_mut = z_mut
        .try_matmul(&fm.u().unwrap().try_transpose(&[1, 0]).unwrap()).unwrap()
        .try_binary(&Array::scalar(fm.scale(), dev).unwrap(), BinaryOp::Mul).unwrap()
        .try_binary(fm.mu_y().unwrap(), BinaryOp::Add).unwrap()
        .try_astype(Dtype::BF16).unwrap().to_bits().unwrap();
    assert_ne!(fm_mut, fm_ref, "factored mid-projection bf16 rounding mutant must differ");

    // 5e-5f: inject intermediate sub and mul rounding points
    let t_bf = Array::from_slice(&rand_f32(8 * 10, 1523, 2.0), &[8, 10], dev).unwrap().astype(Dtype::BF16);
    let inj_ref = inject(&x_bf, &t_bf, 0.37).unwrap().to_bits().unwrap();
    let (t32, a_arr) = (t_bf.try_astype(Dtype::F32).unwrap(), Array::scalar(0.37, dev).unwrap());
    for stage in 0..2 {
        let mut diff = t32.try_binary(&x32, BinaryOp::Sub).unwrap();
        if stage == 0 { diff = bf_round(&diff); }
        let mut delta = diff.try_binary(&a_arr, BinaryOp::Mul).unwrap();
        if stage == 1 { delta = bf_round(&delta); }
        let out = x32.try_binary(&delta, BinaryOp::Add).unwrap().try_astype(Dtype::BF16).unwrap().to_bits().unwrap();
        assert_ne!(out, inj_ref, "inject bf16 rounding mutant at stage {stage} must differ");
    }
    r_ref.clear();
}

// ---- 13. Real-model #[ignore] test (RUSTMLX_STEER_DONOR, RUSTMLX_STEER_RECIP) ----

fn load_any_model(path: &str, dev: Device) -> LlamaModel {
    if path.ends_with(".gguf") {
        gguf::Gguf::open(path, dev).unwrap().load_model().unwrap()
    } else {
        LlamaModel::load(path, dev).unwrap()
    }
}

#[test]
#[ignore = "requires local checkpoints in RUSTMLX_STEER_DONOR and RUSTMLX_STEER_RECIP"]
fn real_model_steering_gpu_equals_cpu_and_beats_random() {
    let Ok(donor_path) = std::env::var("RUSTMLX_STEER_DONOR") else { return };
    let Ok(recip_path) = std::env::var("RUSTMLX_STEER_RECIP") else { return };
    let donor = load_any_model(&donor_path, Device::Gpu);
    let mut recip_g = load_any_model(&recip_path, Device::Gpu);
    let mut recip_c = load_any_model(&recip_path, Device::Cpu);
    let dl = donor.layers.len() / 2;
    let rl = recip_g.layers.len() / 2;

    // Collect calibration residuals on token sequences within shared vocab range
    let vmax = donor.config.vocab_size.min(recip_g.config.vocab_size).min(1000) as u32;
    let prompts: Vec<Vec<u32>> = (0..12u32).map(|k| vec![(1 + k * 7) % vmax, (2 + k * 13) % vmax, (3 + k * 19) % vmax]).collect();
    let collect = |m: &LlamaModel, layer: usize, ps: &[Vec<u32>]| -> Array {
        let rows: Vec<Array> = ps.iter().map(|p| {
            let h = m.hidden_states_at(p, &[layer]).unwrap().swap_remove(0);
            h.try_slice(0, p.len() - 1, p.len()).unwrap()
        }).collect();
        let refs: Vec<&Array> = rows.iter().collect();
        Array::try_concatenate(&refs, 0).unwrap()
    };
    let x_cal = collect(&donor, dl, &prompts[..8]);
    let y_cal = collect(&recip_g, rl, &prompts[..8]);
    let cfg = ProcrustesConfig { centered: true, scale: ScaleMode::NormRatio, ..Default::default() };
    let (map_g, _) = ProcrustesMap::fit_arrays(&x_cal, &y_cal, &cfg).unwrap();
    let rand_g = map_g.random_matched(99).unwrap();

    // Held-out reconstruction error: fitted map beats random orthogonal control
    let x_eval = collect(&donor, dl, &prompts[8..]);
    let y_eval = collect(&recip_g, rl, &prompts[8..]).try_astype(Dtype::F32).unwrap().to_vec().unwrap();
    let l2 = |a: &[f32], b: &[f32]| -> f64 { a.iter().zip(b).map(|(&u, &v)| f64::from(u - v).powi(2)).sum::<f64>().sqrt() };
    let err_fit = l2(&map_g.apply(&x_eval).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap(), &y_eval);
    let err_rnd = l2(&rand_g.apply(&x_eval).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap(), &y_eval);
    assert!(err_fit < err_rnd, "fitted map err {err_fit} should beat random control {err_rnd}");

    // GPU == CPU bit-exact steered residual and logits on held-out prompt
    let tgt_g = map_g.apply(&x_eval.try_slice(0, 0, 1).unwrap()).unwrap().try_reshape(&[recip_g.config.hidden_size]).unwrap();
    let tgt_c = tgt_g.on(Device::Cpu);
    let eval_toks = &prompts[8];
    let pos = PositionTarget::Absolute(eval_toks.len() - 1);
    recip_g.steer = Some(ResidualSteer { layer: rl, position: pos, op: SteerOp::BlendTarget { target: tgt_g, alpha: 0.5 } });
    recip_c.steer = Some(ResidualSteer { layer: rl, position: pos, op: SteerOp::BlendTarget { target: tgt_c, alpha: 0.5 } });
    let (lg, rg) = recip_g.forward_tapped(eval_toks, &mut recip_g.new_cache(), true, rl).unwrap();
    let (lc, rc) = recip_c.forward_tapped(eval_toks, &mut recip_c.new_cache(), true, rl).unwrap();
    assert_eq!(rg.to_bits().unwrap(), rc.to_bits().unwrap(), "real-model steered residual GPU == CPU");
    assert_eq!(lg.to_bits().unwrap(), lc.to_bits().unwrap(), "real-model steered logits GPU == CPU");
}
