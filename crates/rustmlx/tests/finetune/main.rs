#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Full-parameter dense fine-tuning and safetensors checkpoint export
//! (docs/FP_CONTRACT_FULL_FINETUNE.md): refusals, exact gradient parity against an explicit
//! `Cast(F32 -> BF16)` hand graph (tied and untied) + T3 finite differences, GPU == CPU == rerun
//! training (`step`, `step_batch`, `step_accum`, `freeze_embed`, rollback, `F32`/`BF16`/`F16`),
//! single-file and sharded Hugging Face checkpoint round-trips, and f32-master mutation checks.

#[path = "../support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::finetune::{FullTrainConfig, FullTrainer, estimate_memory, save_checkpoint, save_safetensors, save_safetensors_sharded};
use rustmlx::grad::value_and_grad;
use rustmlx::lora::{self, Batch, LoraAdapter, LoraConfig};
use rustmlx::nn::{Config, FeedForward, Linear, LlamaModel, Projections, Weights};
use rustmlx::steer::{PositionTarget, ProcrustesMap, ResidualSteer, SteerOp};
use rustmlx::{Array, AttnImpl, AttnMask, Device, Error, json, quantize, safetensors};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) const V: usize = 64;
pub(crate) const L: usize = 2;
pub(crate) const D: usize = 32;
pub(crate) const H: usize = 4;
pub(crate) const HKV: usize = 2;
pub(crate) const HD: usize = 16;
pub(crate) const F: usize = 64;
pub(crate) const THETA: f64 = 1_000_000.0;
pub(crate) const EPS: f32 = 1e-6;
pub(crate) const TOKENS: [u32; 10] = [3, 17, 63, 0, 42, 42, 7, 51, 1, 29];

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

pub(crate) fn tmp_dir(tag: &str) -> TmpPath {
    let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    TmpPath::dir("rustmlx-full-train", &format!("{tag}-{n}"))
}

pub(crate) fn bits(a: &Array) -> Vec<u32> {
    a.to_bits().unwrap()
}

pub(crate) fn logits(m: &LlamaModel, tokens: &[u32]) -> Vec<u32> {
    bits(&m.forward(tokens, &mut m.new_cache(), false).unwrap())
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum DenseKind {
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

pub(crate) fn cfg_json(kind: DenseKind) -> String {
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

pub(crate) fn build_dense_arrays(kind: DenseKind, dev: Device) -> HashMap<String, Array> {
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

pub(crate) fn build_dense(kind: DenseKind, dev: Device) -> LlamaModel {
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
    let fresh_tmp = tmp_dir("refuse-fresh");
    let fresh = fresh_tmp.join("new");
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

    // Multimodal language_model_prefix checkpoints: FullTrainer trains the decoder; save_safetensors
    // (no src_dir) refuses so non-decoder weights cannot be dropped, and save_checkpoint refuses if
    // src_dir lacks the source .safetensors weights.
    let m_vl = build_dense(DenseKind::VlPrefixBf16, Device::Cpu);
    assert!(FullTrainer::new(&m_vl, FullTrainConfig::default()).is_ok());
    assert!(matches!(save_safetensors(&m_vl, tmp_dir("refuse-vl")), Err(Error::Unsupported(_))));
    let vl_no_weights = tmp_dir("refuse-vl-src");
    std::fs::write(vl_no_weights.join("config.json"), cfg_json(DenseKind::VlPrefixBf16)).unwrap();
    let vl_out_tmp = tmp_dir("refuse-vl-out");
    let vl_out = vl_out_tmp.join("new");
    assert!(matches!(save_checkpoint(&m_vl, &vl_no_weights, &vl_out), Err(Error::Unsupported(_))));
    assert!(!vl_out.exists(), "refused multimodal save_checkpoint created out_dir");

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

    // 5. MoE models refused for both FullTrainer::new and save_safetensors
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
    let refuse_moe_dir_tmp = tmp_dir("refuse-moe");
    let refuse_moe_dir = refuse_moe_dir_tmp.join("should-not-exist");
    assert!(matches!(save_safetensors(&moe_m, &refuse_moe_dir), Err(Error::Unsupported(_))));
    assert!(!refuse_moe_dir.exists(), "save_safetensors created out_dir before validating model");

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

mod train_export;
