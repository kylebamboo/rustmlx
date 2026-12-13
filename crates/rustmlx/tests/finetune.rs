#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Full-parameter dense fine-tuning and safetensors checkpoint export
//! (docs/FP_CONTRACT_FULL_FINETUNE.md): refusals, exact gradient parity against an explicit
//! `Cast(F32 -> BF16)` hand graph (tied and untied) + T3 finite differences, GPU == CPU == rerun
//! training (`step`, `step_batch`, `step_accum`, `freeze_embed`, rollback, `F32`/`BF16`/`F16`),
//! single-file and sharded Hugging Face checkpoint round-trips, and f32-master mutation checks.

use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::finetune::{FullTrainConfig, FullTrainer, estimate_memory, save_checkpoint, save_safetensors, save_safetensors_sharded};
use rustmlx::grad::value_and_grad;
use rustmlx::lora::{self, Batch, LoraAdapter, LoraConfig};
use rustmlx::nn::{Config, FeedForward, Linear, LlamaModel, Projections, Weights};
use rustmlx::steer::{PositionTarget, ProcrustesMap, ResidualSteer, SteerOp};
use rustmlx::{Array, AttnImpl, AttnMask, Device, Error, json, quantize, safetensors};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

const V: usize = 64;
const L: usize = 2;
const D: usize = 32;
const H: usize = 4;
const HKV: usize = 2;
const HD: usize = 16;
const F: usize = 64;
const THETA: f64 = 1_000_000.0;
const EPS: f32 = 1e-6;
const TOKENS: [u32; 10] = [3, 17, 63, 0, 42, 42, 7, 51, 1, 29];

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn tmp_dir(tag: &str) -> PathBuf {
    let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("rustmlx-full-train-{tag}-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn bits(a: &Array) -> Vec<u32> {
    a.to_bits().unwrap()
}

fn logits(m: &LlamaModel, tokens: &[u32]) -> Vec<u32> {
    bits(&m.forward(tokens, &mut m.new_cache(), false).unwrap())
}

#[derive(Copy, Clone, Debug, PartialEq)]
enum DenseKind {
    /// Tied Qwen3 style (q_norm/k_norm) in F32
    TiedF32,
    /// Tied Qwen3 style in BF16
    TiedBf16,
    /// Untied Qwen2/DeepSeek style (q/k/v biases, no q/k norms) in BF16
    UntiedBf16,
    /// Untied Qwen2 style in F16
    UntiedF16,
    /// VL prefix (`model.language_model.`) untied BF16
    VlPrefixBf16,
}

fn cfg_json(kind: DenseKind) -> String {
    match kind {
        DenseKind::VlPrefixBf16 => format!(
            r#"{{"architectures":["Qwen3VLForConditionalGeneration"],"model_type":"qwen3_vl","tie_word_embeddings":false,
            "text_config":{{"model_type":"qwen3_vl_text","hidden_size":{D},"num_hidden_layers":{L},"num_attention_heads":{H},
            "num_key_value_heads":{HKV},"head_dim":{HD},"intermediate_size":{F},"vocab_size":{V},
            "rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":false}}}}"#
        ),
        _ => {
            let tied = matches!(kind, DenseKind::TiedF32 | DenseKind::TiedBf16);
            let mtype = if tied { "qwen3" } else { "qwen2" };
            format!(
                r#"{{"model_type":"{mtype}","hidden_size":{D},"num_hidden_layers":{L},"num_attention_heads":{H},
                "num_key_value_heads":{HKV},"head_dim":{HD},"intermediate_size":{F},"vocab_size":{V},
                "rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":{tied}}}"#
            )
        }
    }
}

fn build_dense_arrays(kind: DenseKind, dev: Device) -> HashMap<String, Array> {
    let tied = matches!(kind, DenseKind::TiedF32 | DenseKind::TiedBf16);
    let has_qkv_bias = matches!(kind, DenseKind::UntiedBf16 | DenseKind::UntiedF16);
    let has_qk_norm = matches!(kind, DenseKind::TiedF32 | DenseKind::TiedBf16 | DenseKind::VlPrefixBf16);
    let prefix = if kind == DenseKind::VlPrefixBf16 { "model.language_model." } else { "model." };
    let dt = match kind {
        DenseKind::TiedF32 => Dtype::F32,
        DenseKind::UntiedF16 => Dtype::F16,
        _ => Dtype::BF16,
    };
    let mut r = Rng::new(700 + kind as u64);
    let mut arrays = HashMap::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        let a = Array::from_slice(&v, shape, dev).unwrap();
        arrays.insert(name, if dt == Dtype::F32 { a } else { a.astype(dt) });
    };
    add(format!("{prefix}embed_tokens.weight"), &[V, D], 0.5, 0.0);
    for i in 0..L {
        let lp = format!("{prefix}layers.{i}");
        for (n, o, k) in [("q_proj", H * HD, D), ("k_proj", HKV * HD, D), ("v_proj", HKV * HD, D), ("o_proj", D, H * HD)] {
            add(format!("{lp}.self_attn.{n}.weight"), &[o, k], 1.0 / (k as f32).sqrt(), 0.0);
            if has_qkv_bias && n != "o_proj" {
                add(format!("{lp}.self_attn.{n}.bias"), &[o], 0.1, 0.0);
            }
        }
        if has_qk_norm {
            add(format!("{lp}.self_attn.q_norm.weight"), &[HD], 0.3, 1.0);
            add(format!("{lp}.self_attn.k_norm.weight"), &[HD], 0.3, 1.0);
        }
        add(format!("{lp}.mlp.gate_proj.weight"), &[F, D], 1.0 / (D as f32).sqrt(), 0.0);
        add(format!("{lp}.mlp.up_proj.weight"), &[F, D], 1.0 / (D as f32).sqrt(), 0.0);
        add(format!("{lp}.mlp.down_proj.weight"), &[D, F], 1.0 / (F as f32).sqrt(), 0.0);
        add(format!("{lp}.input_layernorm.weight"), &[D], 0.3, 1.0);
        add(format!("{lp}.post_attention_layernorm.weight"), &[D], 0.3, 1.0);
    }
    add(format!("{prefix}norm.weight"), &[D], 0.3, 1.0);
    if !tied {
        add("lm_head.weight".into(), &[V, D], 1.0 / (D as f32).sqrt(), 0.0);
    }
    arrays
}

fn build_dense(kind: DenseKind, dev: Device) -> LlamaModel {
    let cfg = Config::from_json(&json::parse(&cfg_json(kind)).unwrap()).unwrap();
    LlamaModel::from_weights(cfg, &Weights::from_arrays(build_dense_arrays(kind, dev)), dev).unwrap()
}

fn build_mlx4(dev: Device) -> LlamaModel {
    let text = format!(
        r#"{{"model_type":"qwen3","hidden_size":{D},"num_hidden_layers":1,"num_attention_heads":{H},
        "num_key_value_heads":{HKV},"head_dim":{HD},"intermediate_size":{F},"vocab_size":{V},
        "rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":true,
        "quantization":{{"group_size":32,"bits":4,"mode":"affine"}}}}"#
    );
    let cfg = Config::from_json(&json::parse(&text).unwrap()).unwrap();
    let mut r = Rng::new(811);
    let mut arrays = HashMap::new();
    let mut add = |name: &str, shape: &[usize], quant: bool| {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| r.uniform(-0.2, 0.2)).collect();
        let a = Array::from_slice(&v, shape, dev).unwrap().astype(Dtype::BF16);
        if quant {
            let (wq, sc, bi) = quantize(&a, 32, 4).unwrap();
            let base = name.trim_end_matches(".weight");
            arrays.insert(name.to_string(), wq);
            arrays.insert(format!("{base}.scales"), sc);
            arrays.insert(format!("{base}.biases"), bi);
        } else {
            arrays.insert(name.to_string(), a);
        }
    };
    add("model.embed_tokens.weight", &[V, D], true);
    add("model.layers.0.self_attn.q_proj.weight", &[H * HD, D], true);
    add("model.layers.0.self_attn.k_proj.weight", &[HKV * HD, D], true);
    add("model.layers.0.self_attn.v_proj.weight", &[HKV * HD, D], true);
    add("model.layers.0.self_attn.o_proj.weight", &[D, H * HD], true);
    add("model.layers.0.mlp.gate_proj.weight", &[F, D], true);
    add("model.layers.0.mlp.up_proj.weight", &[F, D], true);
    add("model.layers.0.mlp.down_proj.weight", &[D, F], true);
    add("model.layers.0.input_layernorm.weight", &[D], false);
    add("model.layers.0.post_attention_layernorm.weight", &[D], false);
    add("model.norm.weight", &[D], false);
    LlamaModel::from_weights(cfg, &Weights::from_arrays(arrays), dev).unwrap()
}

// ---- refusals -------------------------------------------------------------------------------

#[test]
fn full_finetune_refusals() {
    // 1. Attached LoRA adapter or residual steering refused
    let mut m = build_dense(DenseKind::UntiedBf16, Device::Cpu);
    m.adapter = Some(LoraAdapter::new(&m, LoraConfig::default()).unwrap());
    assert!(matches!(FullTrainer::new(&m, FullTrainConfig::default()), Err(Error::InvalidArgument(_))));
    assert!(matches!(save_safetensors(&m, tmp_dir("refuse-ad")), Err(Error::InvalidArgument(_))));
    // A refused model leaves no out_dir behind (validated before anything is created)
    let src = tmp_dir("refuse-src");
    std::fs::write(src.join("config.json"), cfg_json(DenseKind::UntiedBf16)).unwrap();
    std::fs::write(src.join("tokenizer.json"), b"{}").unwrap();
    let fresh = tmp_dir("refuse-fresh").join("new");
    assert!(matches!(save_checkpoint(&m, &src, &fresh), Err(Error::InvalidArgument(_))));
    assert!(matches!(save_safetensors(&m, &fresh), Err(Error::InvalidArgument(_))));
    assert!(!fresh.exists(), "a refused save created out_dir");
    m.adapter = None;
    // An unsupported out_dir state (mlx-lm style shards without an index) is refused the same way
    let glob_dir = tmp_dir("refuse-glob");
    for f in ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"] {
        std::fs::write(glob_dir.join(f), b"").unwrap();
    }
    assert!(matches!(save_checkpoint(&m, &src, &glob_dir), Err(Error::Unsupported(_))));
    assert!(!glob_dir.join("config.json").exists());

    let steer = ResidualSteer::new(0, PositionTarget::All, SteerOp::Transform { map: ProcrustesMap::identity(D, Device::Cpu).unwrap() }).unwrap();
    m.steer = Some(steer.clone());
    assert!(matches!(FullTrainer::new(&m, FullTrainConfig::default()), Err(Error::InvalidArgument(_))));
    assert!(matches!(save_safetensors(&m, tmp_dir("refuse-steer")), Err(Error::InvalidArgument(_))));
    m.steer = None;

    // Multimodal language_model_prefix checkpoints refused (non-decoder weights would be dropped)
    let m_vl = build_dense(DenseKind::VlPrefixBf16, Device::Cpu);
    assert!(matches!(FullTrainer::new(&m_vl, FullTrainConfig::default()), Err(Error::Unsupported(_))));
    assert!(matches!(save_safetensors(&m_vl, tmp_dir("refuse-vl")), Err(Error::Unsupported(_))));

    // Memory estimate formula and budget refusal before allocation
    let est = estimate_memory(&m, false).unwrap();
    let n = est.param_elements as u64;
    assert_eq!(est.master_and_optim_bytes, 12 * n);
    assert_eq!(est.grad_bytes, 4 * n);
    assert_eq!(est.accum_bytes, 4 * n);
    assert_eq!(est.trainable_weight_bytes, est.model_weight_bytes);
    assert_eq!(est.update_transient_bytes, 12 * n + est.model_weight_bytes);
    assert_eq!(est.peak_bytes, 32 * n + 2 * est.model_weight_bytes);
    // A frozen embedding stays resident: counted in model_weight_bytes, not in N or the recast
    let est_frozen = estimate_memory(&m, true).unwrap();
    let embed_bytes = (V * D * 2) as u64; // bf16 embedding
    assert_eq!(est_frozen.model_weight_bytes, est.model_weight_bytes);
    assert_eq!(est_frozen.trainable_weight_bytes, est.model_weight_bytes - embed_bytes);
    assert_eq!(est_frozen.param_elements, est.param_elements - V * D);
    let nf = est_frozen.param_elements as u64;
    assert_eq!(est_frozen.peak_bytes, 32 * nf + est_frozen.model_weight_bytes + est_frozen.trainable_weight_bytes);
    let tight = FullTrainConfig { memory_budget_bytes: Some(est.peak_bytes - 1), ..FullTrainConfig::default() };
    assert!(matches!(FullTrainer::new(&m, tight), Err(Error::Unsupported(_))));

    // 2. Flash attention refused
    m.attn_impl = AttnImpl::Flash;
    assert!(matches!(FullTrainer::new(&m, FullTrainConfig::default()), Err(Error::Unsupported(_))));
    m.attn_impl = AttnImpl::Exact;

    // 3. Quantised MLX4 model refused
    let mq = build_mlx4(Device::Cpu);
    assert!(matches!(FullTrainer::new(&mq, FullTrainConfig::default()), Err(Error::Unsupported(_))));
    assert!(matches!(save_safetensors(&mq, tmp_dir("refuse-q")), Err(Error::Unsupported(_))));

    // 4. External weight mutation, invalid lr/weight_decay, and state-machine refusals
    for bad_cfg in [
        FullTrainConfig { lr: f32::NAN, ..FullTrainConfig::default() },
        FullTrainConfig { lr: f32::INFINITY, ..FullTrainConfig::default() },
        FullTrainConfig { lr: -1e-4, ..FullTrainConfig::default() },
        FullTrainConfig { weight_decay: f32::NAN, ..FullTrainConfig::default() },
        FullTrainConfig { weight_decay: f32::INFINITY, ..FullTrainConfig::default() },
        FullTrainConfig { weight_decay: -0.01, ..FullTrainConfig::default() },
    ] {
        assert!(matches!(FullTrainer::new(&m, bad_cfg), Err(Error::InvalidArgument(_))), "{bad_cfg:?} accepted");
    }

    let mut tr = FullTrainer::new(&m, FullTrainConfig::default()).unwrap();
    let mask = lora::completion_mask(3, TOKENS.len());
    let b = Batch::single(&TOKENS, &mask).unwrap();
    // apply with nothing pending, empty step_accum, pending guards
    assert!(matches!(tr.apply(&mut m), Err(Error::InvalidArgument(_))));
    assert!(matches!(tr.step_accum(&mut m, &[]), Err(Error::InvalidArgument(_))));
    tr.accumulate(&m, &b).unwrap();
    assert!(matches!(tr.step(&mut m, &TOKENS, &mask), Err(Error::InvalidArgument(_))));
    assert!(matches!(tr.step_batch(&mut m, &b), Err(Error::InvalidArgument(_))));
    assert!(matches!(tr.step_accum(&mut m, std::slice::from_ref(&b)), Err(Error::InvalidArgument(_))));
    tr.discard();

    // Attaching adapter, residual steering, or switching to Flash after FullTrainer::new is refused
    m.adapter = Some(LoraAdapter::new(&m, LoraConfig::default()).unwrap());
    assert!(matches!(tr.step(&mut m, &TOKENS, &mask), Err(Error::InvalidArgument(_))));
    m.adapter = None;
    m.steer = Some(steer);
    assert!(matches!(tr.step(&mut m, &TOKENS, &mask), Err(Error::InvalidArgument(_))));
    m.steer = None;
    m.attn_impl = AttnImpl::Flash;
    assert!(matches!(tr.step(&mut m, &TOKENS, &mask), Err(Error::Unsupported(_))));
    m.attn_impl = AttnImpl::Exact;

    // Failed step (eval/input error) leaves model weights and trainer state untouched
    let snap_p: Vec<Vec<u32>> = tr.params().iter().map(bits).collect();
    let snap_l = logits(&m, &TOKENS);
    let bad_toks = [3u32, 17, 9999];
    assert!(tr.step(&mut m, &bad_toks, &[false, false, true]).is_err());
    assert_eq!(tr.params().iter().map(bits).collect::<Vec<_>>(), snap_p);
    assert_eq!(logits(&m, &TOKENS), snap_l);

    // External weight mutation caught by FullTrainer
    m.norm.weight = Array::scalar(1.0, Device::Cpu).unwrap().broadcast_to(&[D]).contiguous().astype(Dtype::BF16);
    assert!(matches!(tr.step(&mut m, &TOKENS, &mask), Err(Error::InvalidArgument(_))));

    // 5. MoE and zero-centred hybrid models refused for both FullTrainer::new and save_safetensors
    let moe_text = format!(
        r#"{{"model_type":"qwen3_moe","hidden_size":{D},"num_hidden_layers":1,"num_attention_heads":{H},
        "num_key_value_heads":{HKV},"head_dim":{HD},"intermediate_size":{F},"moe_intermediate_size":{D},
        "num_experts":2,"num_experts_per_tok":1,"vocab_size":{V},"rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":true}}"#
    );
    let moe_cfg = Config::from_json(&json::parse(&moe_text).unwrap()).unwrap();
    let mut r = Rng::new(911);
    let mut ma = HashMap::new();
    let mut add = |name: &str, shape: &[usize]| {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| r.uniform(-0.1, 0.1)).collect();
        ma.insert(name.to_string(), Array::from_slice(&v, shape, Device::Cpu).unwrap());
    };
    add("model.embed_tokens.weight", &[V, D]);
    add("model.layers.0.self_attn.q_proj.weight", &[H * HD, D]);
    add("model.layers.0.self_attn.k_proj.weight", &[HKV * HD, D]);
    add("model.layers.0.self_attn.v_proj.weight", &[HKV * HD, D]);
    add("model.layers.0.self_attn.o_proj.weight", &[D, H * HD]);
    add("model.layers.0.mlp.gate.weight", &[2, D]);
    add("model.layers.0.mlp.switch_mlp.gate_proj.weight", &[2, D, D]);
    add("model.layers.0.mlp.switch_mlp.up_proj.weight", &[2, D, D]);
    add("model.layers.0.mlp.switch_mlp.down_proj.weight", &[2, D, D]);
    add("model.layers.0.input_layernorm.weight", &[D]);
    add("model.layers.0.post_attention_layernorm.weight", &[D]);
    add("model.norm.weight", &[D]);
    let moe_m = LlamaModel::from_weights(moe_cfg, &Weights::from_arrays(ma), Device::Cpu).unwrap();
    assert!(matches!(FullTrainer::new(&moe_m, FullTrainConfig::default()), Err(Error::Unsupported(_))));
    let refuse_moe_dir = tmp_dir("refuse-moe").join("should-not-exist");
    assert!(matches!(save_safetensors(&moe_m, &refuse_moe_dir), Err(Error::Unsupported(_))));
    assert!(!refuse_moe_dir.exists(), "save_safetensors created out_dir before validating model");

    let hyb_text = format!(
        r#"{{"architectures":["Qwen3_5ForCausalLM"],"model_type":"qwen3_5_text","hidden_size":{D},"num_hidden_layers":1,
        "num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"intermediate_size":{F},"vocab_size":{V},
        "rms_norm_eps":1e-06,"attn_output_gate":true,"layer_types":["full_attention"],"linear_conv_kernel_dim":4,
        "linear_key_head_dim":16,"linear_num_key_heads":1,"linear_num_value_heads":2,"linear_value_head_dim":8,
        "tie_word_embeddings":true,"rope_parameters":{{"rope_type":"default","rope_theta":1000000.0,"partial_rotary_factor":0.5}}}}"#
    );
    let hyb_cfg = Config::from_json(&json::parse(&hyb_text).unwrap()).unwrap();
    let mut ha = HashMap::new();
    let mut hadd = |name: &str, shape: &[usize]| {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| r.uniform(-0.1, 0.1)).collect();
        ha.insert(name.to_string(), Array::from_slice(&v, shape, Device::Cpu).unwrap());
    };
    hadd("model.embed_tokens.weight", &[V, D]);
    hadd("model.layers.0.self_attn.q_proj.weight", &[2 * 16 * 2, D]);
    hadd("model.layers.0.self_attn.k_proj.weight", &[16, D]);
    hadd("model.layers.0.self_attn.v_proj.weight", &[16, D]);
    hadd("model.layers.0.self_attn.o_proj.weight", &[D, 2 * 16]);
    hadd("model.layers.0.self_attn.q_norm.weight", &[16]);
    hadd("model.layers.0.self_attn.k_norm.weight", &[16]);
    hadd("model.layers.0.mlp.gate_proj.weight", &[F, D]);
    hadd("model.layers.0.mlp.up_proj.weight", &[F, D]);
    hadd("model.layers.0.mlp.down_proj.weight", &[D, F]);
    hadd("model.layers.0.input_layernorm.weight", &[D]);
    hadd("model.layers.0.post_attention_layernorm.weight", &[D]);
    hadd("model.norm.weight", &[D]);
    let hyb_m = LlamaModel::from_weights(hyb_cfg, &Weights::from_arrays(ha), Device::Cpu).unwrap();
    assert!(matches!(FullTrainer::new(&hyb_m, FullTrainConfig::default()), Err(Error::Unsupported(_))));
    assert!(matches!(save_safetensors(&hyb_m, tmp_dir("refuse-hyb")), Err(Error::Unsupported(_))));

    // 6. Zero shard size and missing config.json / non-dir src_dir refused
    assert!(matches!(save_safetensors_sharded(&m, tmp_dir("zero-shard"), 0), Err(Error::InvalidArgument(_))));
    let empty_src = tmp_dir("no-cfg");
    assert!(matches!(save_checkpoint(&m, &empty_src, tmp_dir("no-cfg-out")), Err(Error::Io(_))));
    let fake_file = empty_src.join("model.gguf");
    std::fs::write(&fake_file, b"GGUF").unwrap();
    assert!(matches!(save_checkpoint(&m, &fake_file, tmp_dir("gguf-out")), Err(Error::InvalidArgument(_))));
}

// ---- exact gradient match against explicit Cast(F32 -> BF16) master graph & FD --------------

/// Hand-written forward + loss for `TiedBf16` and `UntiedBf16` where every parameter is an f32
/// master cast via `Cast(F32 -> BF16)` inside the graph. Proves `FullTrainer`'s storage-dtype
/// differentiation + exact widening `f32(g_w)` is bit-identical on both tied and untied models.
fn hand_bf16_loss(kind: DenseKind, dev: Device, tokens: &[u32], mask: &[bool], masters: &[Array]) -> rustmlx::Result<Array> {
    let t = tokens.len() - 1;
    let cast = |a: &Array| a.try_astype(Dtype::BF16).unwrap();
    let mut it = masters.iter();
    let emb = cast(it.next().unwrap());
    let mut x = emb.take_rows(&Array::from_indices(&tokens[..t], &[t], dev)?).reshape(&[1, t, D]);
    let (cos, sin) = rustmlx::rope_tables(0, t, HD, THETA, 1.0, dev)?;
    let (nq, nk) = (H * HD, HKV * HD);
    for _ in 0..L {
        let in_norm = cast(it.next().unwrap());
        let x1 = x.rms_norm(&in_norm, EPS);
        let qkv_w = cast(it.next().unwrap());
        let mut y = x1.matmul(&qkv_w.t());
        if kind == DenseKind::UntiedBf16 {
            let qkv_b = cast(it.next().unwrap());
            y = &y + &qkv_b;
        }
        let yq = y.slice(-1, 0, nq).reshape(&[1, t, H, HD]);
        let yk = y.slice(-1, nq, nq + nk).reshape(&[1, t, HKV, HD]);
        let yv = y.slice(-1, nq + nk, nq + 2 * nk).reshape(&[1, t, HKV, HD]);
        let (yq, yk) = if kind == DenseKind::TiedBf16 {
            let qn = cast(it.next().unwrap());
            let kn = cast(it.next().unwrap());
            (yq.rms_norm(&qn, EPS), yk.rms_norm(&kn, EPS))
        } else {
            (yq, yk)
        };
        let q = yq.transpose(&[0, 2, 1, 3]).rope(&cos, &sin, false);
        let k = yk.transpose(&[0, 2, 1, 3]).rope(&cos, &sin, false);
        let v = yv.transpose(&[0, 2, 1, 3]);
        let o = Array::attention(&q, &k, &v, 1.0 / (HD as f32).sqrt(), AttnMask::Causal { offset: 0, window: 0 });
        let o = o.transpose(&[0, 2, 1, 3]).reshape(&[1, t, nq]);
        let o_w = cast(it.next().unwrap());
        x = &x + &o.matmul(&o_w.t());
        let post_norm = cast(it.next().unwrap());
        let x2 = x.rms_norm(&post_norm, EPS);
        let gu_w = cast(it.next().unwrap());
        let gu = x2.matmul(&gu_w.t());
        let sw = Array::swiglu(&gu.slice(-1, 0, F), &gu.slice(-1, F, 2 * F));
        let down_w = cast(it.next().unwrap());
        x = &x + &sw.matmul(&down_w.t());
    }
    let final_norm = cast(it.next().unwrap());
    let head = if kind == DenseKind::TiedBf16 { emb } else { cast(it.next().unwrap()) };
    assert!(it.next().is_none(), "unconsumed master parameters");
    let rows: Vec<u32> = (1..tokens.len()).filter(|&i| mask[i]).map(|i| (i - 1) as u32).collect();
    let ids: Vec<u32> = (1..tokens.len()).filter(|&i| mask[i]).map(|i| tokens[i]).collect();
    let n = rows.len();
    let xr = x.reshape(&[t, D]).take_rows(&Array::from_indices(&rows, &[n], dev)?);
    let logits = xr.rms_norm(&final_norm, EPS).matmul(&head.t()).astype(Dtype::F32);
    let lp = logits.try_log_softmax(-1)?.try_take_along_last(&Array::from_indices(&ids, &[n], dev)?)?;
    Ok(&lp.try_neg()?.sum(-1) / &Array::scalar(n as f32, dev)?)
}

#[test]
fn full_finetune_gradients_match_cast_master_graph_and_fd() {
    let mask = lora::completion_mask(3, TOKENS.len());

    // 1. Exact parity vs Cast(F32 -> BF16) hand graph on both TiedBf16 and UntiedBf16, GPU & CPU
    for kind in [DenseKind::TiedBf16, DenseKind::UntiedBf16] {
        let mut per_dev = vec![];
        for dev in [Device::Gpu, Device::Cpu] {
            let m = build_dense(kind, dev);
            let tr = FullTrainer::new(&m, FullTrainConfig::default()).unwrap();
            let masters = tr.params();
            let (l_hand, g_hand) = value_and_grad(|p| hand_bf16_loss(kind, dev, &TOKENS, &mask, p), &masters).unwrap();

            // Exact bit match: run AdamW step on hand_bf16_loss vs FullTrainer::step
            let mut opt_h = rustmlx::optim::AdamW::new(&masters, 1e-2, 0.01).unwrap();
            let norm_h = rustmlx::optim::grad_norm(&g_hand).unwrap();
            let new_h = opt_h.step(&masters, &g_hand).unwrap();

            let mut m_tr = build_dense(kind, dev);
            let mut tr2 = FullTrainer::new(&m_tr, FullTrainConfig { lr: 1e-2, weight_decay: 0.01, freeze_embed: false, memory_budget_bytes: None }).unwrap();
            let st = tr2.step(&mut m_tr, &TOKENS, &mask).unwrap();

            assert_eq!(st.loss.to_bits(), l_hand.to_vec().unwrap()[0].to_bits(), "{kind:?} {dev:?}: loss != Cast-master hand graph");
            assert_eq!(st.grad_norm.to_bits(), norm_h.to_vec().unwrap()[0].to_bits(), "{kind:?} {dev:?}: grad_norm != Cast-master hand graph");
            let got_masters = tr2.params();
            for (i, (a, b)) in got_masters.iter().zip(&new_h).enumerate() {
                assert_eq!(bits(a), bits(b), "{kind:?} {dev:?}: updated master[{i}] != Cast-master hand graph");
            }
            let mut snap = vec![st.loss.to_bits(), st.grad_norm.to_bits()];
            snap.extend(got_masters.iter().flat_map(bits));
            per_dev.push(snap);
        }
        assert_eq!(per_dev[0], per_dev[1], "{kind:?}: GPU != CPU");
    }

    // 2. T3 central finite differences on TiedF32 across embed, norms, attention, and MLP tensors
    let m = build_dense(DenseKind::TiedF32, Device::Gpu);
    let mut tr = FullTrainer::new(&m, FullTrainConfig::default()).unwrap();
    let b = Batch::single(&TOKENS, &mask).unwrap();
    tr.accumulate(&m, &b).unwrap();
    let (grads, _, _) = tr.accumulated().unwrap();
    let base_masters = tr.params();
    let h = 1e-3f32;
    for pi in [0, 1, 2, 3, 5, 7, 8, base_masters.len() - 1] {
        let g = grads[pi].to_vec().unwrap();
        let w0 = base_masters[pi].to_vec().unwrap();
        // Pick an active index (for embed_tokens, pick a row belonging to a token in TOKENS)
        let idx = if pi == 0 { (TOKENS[1] as usize) * D + 3 } else { (pi * 11) % w0.len() };
        let eval_at = |delta: f32| -> f32 {
            let mut m2 = build_dense(DenseKind::TiedF32, Device::Gpu);
            let mut w = w0.clone();
            w[idx] += delta;
            let arr = Array::from_slice(&w, base_masters[pi].shape(), Device::Gpu).unwrap();
            match pi {
                0 => {
                    let mut arrays = build_dense_arrays(DenseKind::TiedF32, Device::Gpu);
                    arrays.insert("model.embed_tokens.weight".into(), arr);
                    let cfg = Config::from_json(&json::parse(&cfg_json(DenseKind::TiedF32)).unwrap()).unwrap();
                    m2 = LlamaModel::from_weights(cfg, &Weights::from_arrays(arrays), Device::Gpu).unwrap();
                }
                1 => m2.layers[0].input_norm.weight = arr,
                2 => {
                    if let Projections::Fused { layer: Linear::Dense { w: dst, .. }, .. } = &mut m2.layers[0].attn_mut().unwrap().qkv {
                        *dst = arr;
                    }
                }
                3 => m2.layers[0].attn_mut().unwrap().q_norm.as_mut().unwrap().weight = arr,
                5 => {
                    if let Linear::Dense { w: dst, .. } = &mut m2.layers[0].attn_mut().unwrap().o {
                        *dst = arr;
                    }
                }
                7 => {
                    if let FeedForward::Dense(mlp) = &mut m2.layers[0].mlp
                        && let Projections::Fused { layer: Linear::Dense { w: dst, .. }, .. } = &mut mlp.gate_up
                    {
                        *dst = arr;
                    }
                }
                8 => {
                    if let FeedForward::Dense(mlp) = &mut m2.layers[0].mlp
                        && let Linear::Dense { w: dst, .. } = &mut mlp.down
                    {
                        *dst = arr;
                    }
                }
                _ => m2.norm.weight = arr,
            }
            lora::loss(&m2, &TOKENS, &mask).unwrap().to_vec().unwrap()[0]
        };
        let fd = (eval_at(h) - eval_at(-h)) / (2.0 * h);
        let analytic = g[idx];
        let diff = (fd - analytic).abs();
        let tol = 5e-3 * analytic.abs().max(1.0);
        assert!(diff <= tol, "param[{pi}][{idx}]: analytic {analytic} vs fd {fd} (diff {diff} > {tol})");
    }
}

// ---- multi-step training (step, step_batch, step_accum, freeze_embed, rollback) -------------

#[test]
fn full_finetune_training_batch_accum_freeze_embed_and_rollback_bit_exact() {
    let seqs: [(&[u32], usize); 3] = [
        (&[3, 17, 63, 0, 42, 7, 51, 1], 3),
        (&[10, 22, 5, 60, 12, 33], 2),
        (&[7, 4, 19, 55, 2, 48, 9, 14, 27], 4),
    ];
    let mk = |i: usize| (seqs[i].0.to_vec(), lora::completion_mask(seqs[i].1, seqs[i].0.len()));
    let b_pair = Batch::new(vec![mk(0), mk(1)], 0).unwrap();
    let b_single = Batch::new(vec![mk(2)], 0).unwrap();

    for kind in [DenseKind::TiedF32, DenseKind::TiedBf16, DenseKind::UntiedBf16, DenseKind::UntiedF16] {
        let run = |dev: Device| {
            let mut m = build_dense(kind, dev);
            let mut tr = FullTrainer::new(&m, FullTrainConfig { lr: 2e-2, weight_decay: 0.01, freeze_embed: false, memory_budget_bytes: None }).unwrap();
            let before_params: Vec<Vec<u32>> = tr.params().iter().map(bits).collect();
            let (t0, m0) = mk(0);
            let s1 = tr.step(&mut m, &t0, &m0).unwrap();
            let s2 = tr.step_batch(&mut m, &b_pair).unwrap();
            let s3 = tr.step_accum(&mut m, &[b_pair.clone(), b_single.clone()]).unwrap();
            let after_params: Vec<Vec<u32>> = tr.params().iter().map(bits).collect();
            for (i, (a, b)) in before_params.iter().zip(&after_params).enumerate() {
                assert_ne!(a, b, "{kind:?} {dev:?}: param[{i}] did not move");
            }

            // Failed step_accum rolls back cleanly
            let snap_logits = logits(&m, &TOKENS);
            let bad = Batch::new(vec![(vec![3, 17, 9999], vec![false, false, true])], 0).unwrap();
            assert!(tr.step_accum(&mut m, &[b_single.clone(), bad]).is_err());
            assert_eq!(tr.pending(), (0, 0));
            assert_eq!(tr.params().iter().map(bits).collect::<Vec<_>>(), after_params);
            assert_eq!(logits(&m, &TOKENS), snap_logits);

            // Accumulate + discard leaves everything unchanged
            tr.accumulate(&m, &b_single).unwrap();
            assert_eq!(tr.pending(), (1, b_single.targets()));
            tr.discard();
            assert_eq!(tr.pending(), (0, 0));
            assert_eq!(logits(&m, &TOKENS), snap_logits);

            (
                [s1, s2, s3].map(|s| (s.loss.to_bits(), s.grad_norm.to_bits(), s.targets)),
                after_params,
                snap_logits,
            )
        };
        let g1 = run(Device::Gpu);
        let g2 = run(Device::Gpu);
        let cpu = run(Device::Cpu);
        assert_eq!(g1, g2, "{kind:?}: GPU rerun diverged");
        assert_eq!(g1, cpu, "{kind:?}: GPU != CPU");
    }

    // freeze_embed leaves embed_tokens bit-identical on both untied and tied models (GPU == CPU)
    for kind in [DenseKind::UntiedBf16, DenseKind::TiedBf16] {
        let run_freeze = |dev: Device| {
            let mut m = build_dense(kind, dev);
            let emb_before = match m.embed.linear() {
                Linear::Dense { w, .. } => bits(w),
                _ => panic!("dense"),
            };
            let norm_before = bits(&m.norm.weight);
            let mut tr = FullTrainer::new(&m, FullTrainConfig { lr: 2e-2, weight_decay: 0.0, freeze_embed: true, memory_budget_bytes: None }).unwrap();
            let (t0, m0) = mk(0);
            tr.step(&mut m, &t0, &m0).unwrap();
            let emb_after = match m.embed.linear() {
                Linear::Dense { w, .. } => bits(w),
                _ => panic!("dense"),
            };
            assert_eq!(emb_after, emb_before, "{kind:?}: freeze_embed modified embed_tokens");
            assert_ne!(bits(&m.norm.weight), norm_before, "{kind:?}: freeze_embed froze decoder weights");
            logits(&m, &TOKENS)
        };
        assert_eq!(run_freeze(Device::Gpu), run_freeze(Device::Cpu), "{kind:?} freeze_embed: GPU != CPU");
    }

    // Projections::Separate (mixed bias: q_proj has bias, k/v do not, plus separate gate/up)
    // trains bit-identically GPU == CPU and round-trips through save_safetensors
    let build_separate = |dev: Device| {
        let mut m = build_dense(DenseKind::TiedBf16, dev);
        let qkv_bias = Array::scalar(0.05, dev).unwrap().broadcast_to(&[H * HD]).contiguous().astype(Dtype::BF16);
        let mut r = Rng::new(733);
        let mut mk_w = |rows: usize, cols: usize| {
            let v: Vec<f32> = (0..rows * cols).map(|_| r.uniform(-0.1, 0.1)).collect();
            Array::from_slice(&v, &[rows, cols], dev).unwrap().astype(Dtype::BF16)
        };
        for b in &mut m.layers {
            b.attn_mut().unwrap().qkv = Projections::Separate(vec![
                Linear::Dense { w: mk_w(H * HD, D), bias: Some(qkv_bias.clone()) },
                Linear::Dense { w: mk_w(HKV * HD, D), bias: None },
                Linear::Dense { w: mk_w(HKV * HD, D), bias: None },
            ]);
            if let FeedForward::Dense(mlp) = &mut b.mlp {
                mlp.gate_up = Projections::Separate(vec![
                    Linear::Dense { w: mk_w(F, D), bias: None },
                    Linear::Dense { w: mk_w(F, D), bias: None },
                ]);
            }
        }
        m
    };
    let run_sep = |dev: Device| {
        let mut m = build_separate(dev);
        let mut tr = FullTrainer::new(&m, FullTrainConfig { lr: 2e-2, weight_decay: 0.0, freeze_embed: false, memory_budget_bytes: None }).unwrap();
        let (t0, m0) = mk(0);
        let st = tr.step(&mut m, &t0, &m0).unwrap();
        (st.loss.to_bits(), st.grad_norm.to_bits(), logits(&m, &TOKENS), m)
    };
    let (lg, gg, log_g, m_sep) = run_sep(Device::Gpu);
    let (lc, gc, log_c, _) = run_sep(Device::Cpu);
    assert_eq!((lg, gg, &log_g), (lc, gc, &log_c), "Projections::Separate: GPU != CPU");
    let sep_dir = tmp_dir("sep-export");
    std::fs::write(sep_dir.join("config.json"), cfg_json(DenseKind::TiedBf16)).unwrap();
    save_safetensors(&m_sep, &sep_dir).unwrap();
    let sep_reloaded = LlamaModel::load(&sep_dir, Device::Cpu).unwrap();
    assert_eq!(logits(&sep_reloaded, &TOKENS), log_g, "Projections::Separate checkpoint reload mismatch");
}

// ---- checkpoint export (single-file + sharded) + reload + f32-master mutation ---------------

#[test]
fn full_finetune_checkpoint_round_trip_and_master_mutation() {
    let mask = lora::completion_mask(3, TOKENS.len());

    // 1. Untouched save reproduces the exact source name -> (dtype, shape, bits) map
    let src_arrays = build_dense_arrays(DenseKind::UntiedBf16, Device::Cpu);
    let m_untouched = LlamaModel::from_weights(
        Config::from_json(&json::parse(&cfg_json(DenseKind::UntiedBf16)).unwrap()).unwrap(),
        &Weights::from_arrays(src_arrays.clone()),
        Device::Cpu,
    )
    .unwrap();
    let untouched_dir = tmp_dir("untouched-exact");
    save_safetensors(&m_untouched, &untouched_dir).unwrap();
    let st_u = safetensors::SafeTensors::open(untouched_dir.join("model.safetensors"), Device::Cpu).unwrap();
    let exported_names: std::collections::HashSet<String> = st_u.names().map(str::to_string).collect();
    let source_names: std::collections::HashSet<String> = src_arrays.keys().cloned().collect();
    assert_eq!(exported_names, source_names, "untouched export tensor names differ from source");
    for (name, src_a) in &src_arrays {
        let got_a = st_u.get(name).unwrap();
        assert_eq!((got_a.dtype(), got_a.shape(), bits(&got_a)), (src_a.dtype(), src_a.shape(), bits(src_a)), "untouched tensor {name} diverged");
    }

    // 2. Single-file save_checkpoint & sharded save_safetensors_sharded round-trip on GPU & CPU,
    //    verifying parsed index weight_map / total_size and un-exported tensor protection
    for kind in [DenseKind::TiedBf16, DenseKind::UntiedBf16] {
        let mut m = build_dense(kind, Device::Gpu);
        let mut tr = FullTrainer::new(&m, FullTrainConfig { lr: 5e-2, weight_decay: 0.0, freeze_embed: false, memory_budget_bytes: None }).unwrap();
        for _ in 0..3 {
            tr.step(&mut m, &TOKENS, &mask).unwrap();
        }
        let want = logits(&m, &TOKENS);

        // Prepare a source dir with config.json so save_checkpoint copies metadata
        let src = tmp_dir(&format!("src-{kind:?}"));
        std::fs::write(src.join("config.json"), cfg_json(kind)).unwrap();

        // Single-file checkpoint
        let out_single = tmp_dir(&format!("single-{kind:?}"));
        let files_single = save_checkpoint(&m, &src, &out_single).unwrap();
        assert_eq!(files_single.len(), 1);
        assert!(out_single.join("model.safetensors").exists());
        assert!(out_single.join("config.json").exists());
        for dev in [Device::Gpu, Device::Cpu] {
            let reloaded = LlamaModel::load(&out_single, dev).unwrap();
            assert_eq!(logits(&reloaded, &TOKENS), want, "{kind:?} single {dev:?}: reloaded logits differ");
        }

        // Sharded checkpoint (tiny 8 KB cap forces multiple shards + model.safetensors.index.json)
        let out_sharded = tmp_dir(&format!("sharded-{kind:?}"));
        std::fs::copy(src.join("config.json"), out_sharded.join("config.json")).unwrap();
        let files_sharded = save_safetensors_sharded(&m, &out_sharded, 8 * 1024).unwrap();
        assert!(files_sharded.len() > 1, "{kind:?}: expected multiple shards");
        let idx_j = json::parse_bytes(&std::fs::read(out_sharded.join("model.safetensors.index.json")).unwrap()).unwrap();
        let wmap = idx_j.get("weight_map").and_then(|v| v.as_object()).expect("weight_map object");
        let total_size = idx_j.get("metadata").and_then(|m| m.get("total_size")).and_then(|v| v.as_u64()).expect("total_size");
        let mut measured_size = 0u64;
        for f in &files_sharded {
            let fname = f.file_name().unwrap().to_str().unwrap();
            let st = safetensors::SafeTensors::open(f, Device::Cpu).unwrap();
            for t in st.tensors() {
                assert_eq!(wmap.iter().find(|(k, _)| k == &t.name).and_then(|(_, v)| v.as_str()), Some(fname), "weight_map mismatch for {}", t.name);
                measured_size += (t.end - t.begin) as u64;
            }
        }
        assert_eq!(measured_size, total_size, "index metadata.total_size mismatch");
        for dev in [Device::Gpu, Device::Cpu] {
            let reloaded = LlamaModel::load(&out_sharded, dev).unwrap();
            assert_eq!(logits(&reloaded, &TOKENS), want, "{kind:?} sharded {dev:?}: reloaded logits differ");
        }

        // Refuses to overwrite a directory containing un-exported tensors (e.g. vision weights)
        if kind == DenseKind::UntiedBf16 {
            let extra_dir = tmp_dir("extra-non-decoder");
            let dummy = Array::scalar(1.0, Device::Cpu).unwrap().broadcast_to(&[4]).contiguous();
            safetensors::save(extra_dir.join("model-00001-of-00001.safetensors"), &[("visual.patch_embed.weight", &dummy)], &[]).unwrap();
            assert!(matches!(save_safetensors(&m, &extra_dir), Err(Error::Unsupported(_))));
            assert!(extra_dir.join("model-00001-of-00001.safetensors").exists(), "refused save deleted existing shard!");
            // save_checkpoint stages metadata copies: a refused save leaves no new metadata and no
            // temporary files beside the old weights
            std::fs::write(src.join("tokenizer.json"), b"{}").unwrap();
            assert!(matches!(save_checkpoint(&m, &src, &extra_dir), Err(Error::Unsupported(_))));
            let left: Vec<String> = std::fs::read_dir(&extra_dir).unwrap().map(|e| e.unwrap().file_name().to_str().unwrap().to_string()).collect();
            assert_eq!(left, ["model-00001-of-00001.safetensors"], "refused save_checkpoint left metadata or temporaries");
            let ok_dir = tmp_dir("staged-meta");
            save_checkpoint(&m, &src, &ok_dir).unwrap();
            let mut got: Vec<String> = std::fs::read_dir(&ok_dir).unwrap().map(|e| e.unwrap().file_name().to_str().unwrap().to_string()).collect();
            got.sort();
            assert_eq!(got, ["config.json", "model.safetensors", "tokenizer.json"]);
            std::fs::remove_file(src.join("tokenizer.json")).unwrap();

            // P1 regression: overwriting a sharded dir in-place with a single-file save_checkpoint
            // must remove the stale index and old shards so LlamaModel::load reads the new weights!
            tr.step(&mut m, &TOKENS, &mask).unwrap();
            let want_new = logits(&m, &TOKENS);
            assert_ne!(want_new, want);
            save_checkpoint(&m, &out_sharded, &out_sharded).unwrap();
            assert!(out_sharded.join("model.safetensors").is_file());
            assert!(!out_sharded.join("model.safetensors.index.json").exists(), "stale index survived single-file overwrite");
            for old in &files_sharded {
                assert!(!old.exists(), "stale shard {} survived single-file overwrite", old.display());
            }
            let reloaded_new = LlamaModel::load(&out_sharded, Device::Gpu).unwrap();
            assert_eq!(logits(&reloaded_new, &TOKENS), want_new, "in-place overwrite loaded stale shards!");

            // And overwriting single-file back with sharded must remove stale model.safetensors
            let files_sharded2 = save_safetensors_sharded(&m, &out_sharded, 8 * 1024).unwrap();
            assert!(files_sharded2.len() > 1);
            assert!(!out_sharded.join("model.safetensors").exists(), "stale model.safetensors survived sharded overwrite");
            let reloaded_sh2 = LlamaModel::load(&out_sharded, Device::Cpu).unwrap();
            assert_eq!(logits(&reloaded_sh2, &TOKENS), want_new);

            // Sharded over sharded: the new shards must never reuse an existing file name (so a
            // crash before the index rename leaves the old index + old shards intact), the index
            // must name only the new shards, and the old shards are gone after the commit.
            for f in &files_sharded2 {
                assert!(!f.file_name().unwrap().to_str().unwrap().contains("-g"), "fresh dir should get standard names: {}", f.display());
            }
            tr.step(&mut m, &TOKENS, &mask).unwrap();
            let want_new3 = logits(&m, &TOKENS);
            let files_sharded3 = save_safetensors_sharded(&m, &out_sharded, 8 * 1024).unwrap();
            for f in &files_sharded3 {
                assert!(!files_sharded2.contains(f), "new shard {} overwrote an old shard name", f.display());
                assert!(f.is_file());
            }
            for old in &files_sharded2 {
                assert!(!old.exists(), "old shard {} survived the commit", old.display());
            }
            let idx3 = json::parse_bytes(&std::fs::read(out_sharded.join("model.safetensors.index.json")).unwrap()).unwrap();
            let named: std::collections::HashSet<String> =
                idx3.get("weight_map").and_then(|v| v.as_object()).unwrap().iter().map(|(_, v)| v.as_str().unwrap().to_string()).collect();
            let new_names: std::collections::HashSet<String> = files_sharded3.iter().map(|f| f.file_name().unwrap().to_str().unwrap().to_string()).collect();
            assert_eq!(named, new_names, "index must name exactly the new shards");
            let reloaded_sh3 = LlamaModel::load(&out_sharded, Device::Cpu).unwrap();
            assert_eq!(logits(&reloaded_sh3, &TOKENS), want_new3);
        }
    }

    // 3. Mutation test: dropping f32 masters (truncating master weights to bf16 after each small-lr
    //    step while keeping AdamW moments/step count intact) stalls updates and diverges!
    let mut m_master = build_dense(DenseKind::UntiedBf16, Device::Gpu);
    let mut m_no_master = build_dense(DenseKind::UntiedBf16, Device::Gpu);
    let cfg = FullTrainConfig { lr: 5e-4, weight_decay: 0.0, freeze_embed: false, memory_budget_bytes: None };
    let mut tr_master = FullTrainer::new(&m_master, cfg).unwrap();
    let mut opt_trunc = FullTrainer::new(&m_no_master, cfg).unwrap().opt;
    for _ in 0..6 {
        tr_master.step(&mut m_master, &TOKENS, &mask).unwrap();
        let mut tr_trunc = FullTrainer::new(&m_no_master, cfg).unwrap();
        tr_trunc.opt = opt_trunc;
        tr_trunc.step(&mut m_no_master, &TOKENS, &mask).unwrap();
        opt_trunc = tr_trunc.opt;
    }
    assert_ne!(logits(&m_master, &TOKENS), logits(&m_no_master, &TOKENS), "bf16 truncation mutant was not caught");
}

/// From an Empty directory, staged shards are renamed last to first before the index: a crash
/// leaves a partial set without shard 1, which holds `embed_tokens`, so the loader's glob fails
/// instead of loading a model with missing weights (e.g. an `lm_head` silently tied).
#[test]
fn partial_shard_set_from_empty_dir_fails_to_load() {
    let m = build_dense(DenseKind::UntiedBf16, Device::Cpu);
    let d = tmp_dir("partial-shards");
    std::fs::write(d.join("config.json"), cfg_json(DenseKind::UntiedBf16)).unwrap();
    let files = save_safetensors_sharded(&m, &d, 8 * 1024).unwrap();
    assert!(files.len() > 2);
    let first = safetensors::SafeTensors::open(&files[0], Device::Cpu).unwrap();
    assert!(first.names().any(|n| n == "model.embed_tokens.weight"), "shard 1 must hold embed_tokens");
    let last = safetensors::SafeTensors::open(files.last().unwrap(), Device::Cpu).unwrap();
    assert!(last.names().any(|n| n == "lm_head.weight"));
    // every crash point before the index rename: shards k..n renamed, 1..k still staged
    std::fs::remove_file(d.join("model.safetensors.index.json")).unwrap();
    for f in &files[..files.len() - 1] {
        std::fs::remove_file(f).unwrap();
        assert!(LlamaModel::load(&d, Device::Cpu).is_err(), "a partial shard set loaded");
    }
}
