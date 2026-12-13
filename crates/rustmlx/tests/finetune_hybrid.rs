#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Full-parameter dense fine-tuning and checkpoint round-trips on hybrid Qwen3.5 and multimodal
//! `language_model_prefix` checkpoints (docs/FP_CONTRACT_FULL_FINETUNE.md):
//! - exact bit-for-bit gradient + AdamW parity against an explicit `Cast(F32 -> dt)` master graph
//!   across `GatedDeltaNet` (`in_proj_{qkv,z,b,a}`, `conv1d`, `dt_bias`, `A_log`, `norm`, `out_proj`),
//!   zero-centred `RmsNorm`, and gated partial-RoPE softmax attention (`GPU == CPU`);
//! - T3 central finite differences across every hybrid parameter tensor;
//! - multi-step `step`, `step_batch`, `step_accum`, `freeze_embed`, rollback, external mutation
//!   detection, and `mlx-lm` `[C, K, 1]` `1+w` layout (`GPU == CPU == rerun`);
//! - multimodal `Qwen3_5ForConditionalGeneration` `save_checkpoint` round-trip preserving 5-D
//!   `model.visual.*` + `mtp.*` passthrough weights and metadata files bit for bit.

use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::finetune::{FullTrainConfig, FullTrainer, save_checkpoint, save_safetensors};
use rustmlx::grad::value_and_grad;
use rustmlx::linear::{causal_conv, l2_normalize_f32, sigmoid_f32, silu_f32, softplus_f32};
use rustmlx::lora::{self, Batch};
use rustmlx::nn::{Config, Linear, LlamaModel, Projections, Weights};
use rustmlx::{Array, AttnMask, BinaryOp, Device, Error, json, safetensors};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

const V: usize = 64;
const D: usize = 32;
const H: usize = 2;
const HKV: usize = 1;
const HD: usize = 16;
const ROT: usize = 8; // partial_rotary_factor = 0.5
const HK: usize = 2;
const HV: usize = 4;
const DK: usize = 8;
const DV: usize = 8;
const CK: usize = 4;
const CONV_C: usize = 2 * HK * DK + HV * DV; // 32 + 32 = 64
const F: usize = 64;
const EPS: f32 = 1e-6;
const THETA: f64 = 1_000_000.0;
const TOKENS: [u32; 10] = [3, 17, 63, 0, 42, 11, 7, 51, 1, 29];

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn tmp_dir(tag: &str) -> PathBuf {
    let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("rustmlx-hyb-ft-{tag}-{}-{n}", std::process::id()));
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

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum HybKind {
    /// HF Qwen3.5 text: BF16 weights + zero-centred BF16 norms + BF16 dt_bias + F32 A_log + F32 linear norm
    HfBf16,
    /// Pure F32 HF Qwen3.5 text (for T3 finite differences)
    HfF32,
    /// mlx-lm sanitized layout: `[C, K, 1]` conv1d + `1 + w` stored BF16 norms
    MlxBf16,
    /// Multimodal `Qwen3_5ForConditionalGeneration` (`model.language_model.` prefix) in BF16
    MultimodalBf16,
}

fn hyb_cfg_json(kind: HybKind) -> String {
    let inner = format!(
        r#""model_type":"qwen3_5_text","hidden_size":{D},"num_hidden_layers":2,
        "num_attention_heads":{H},"num_key_value_heads":{HKV},"head_dim":{HD},"intermediate_size":{F},"vocab_size":{V},
        "rms_norm_eps":1e-06,"attn_output_gate":true,"layer_types":["linear_attention","full_attention"],
        "linear_conv_kernel_dim":{CK},"linear_key_head_dim":{DK},"linear_num_key_heads":{HK},
        "linear_num_value_heads":{HV},"linear_value_head_dim":{DV},"tie_word_embeddings":true,
        "rope_parameters":{{"rope_type":"default","rope_theta":{THETA},"partial_rotary_factor":0.5}}"#
    );
    match kind {
        HybKind::MultimodalBf16 => format!(
            r#"{{"architectures":["Qwen3_5ForConditionalGeneration"],"model_type":"qwen3_5",
            "tie_word_embeddings":true,"vision_config":{{"hidden_size":16}},
            "text_config":{{{inner}}}}}"#
        ),
        _ => format!(r#"{{"architectures":["Qwen3_5ForCausalLM"],{inner}}}"#),
    }
}

fn build_hyb_arrays(kind: HybKind, dev: Device) -> HashMap<String, Array> {
    let dt = if kind == HybKind::HfF32 { Dtype::F32 } else { Dtype::BF16 };
    let mlx = kind == HybKind::MlxBf16;
    let norm_center = if mlx { 1.0 } else { 0.0 };
    let conv_shape = if mlx { [CONV_C, CK, 1] } else { [CONV_C, 1, CK] };
    let prefix = if kind == HybKind::MultimodalBf16 { "model.language_model." } else { "model." };
    let mut r = Rng::new(1700 + kind as u64);
    let mut arrays = HashMap::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32, out_dt: Dtype| {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        let a = Array::from_slice(&v, shape, dev).unwrap();
        arrays.insert(name, if out_dt == Dtype::F32 { a } else { a.astype(out_dt) });
    };
    add(format!("{prefix}embed_tokens.weight"), &[V, D], 0.4, 0.0, dt);

    // Layer 0: GatedDeltaNet linear_attention
    let l0 = format!("{prefix}layers.0");
    add(format!("{l0}.input_layernorm.weight"), &[D], 0.25, norm_center, dt);
    add(format!("{l0}.linear_attn.in_proj_qkv.weight"), &[CONV_C, D], 0.2, 0.0, dt);
    add(format!("{l0}.linear_attn.in_proj_z.weight"), &[HV * DV, D], 0.2, 0.0, dt);
    add(format!("{l0}.linear_attn.in_proj_b.weight"), &[HV, D], 0.2, 0.0, dt);
    add(format!("{l0}.linear_attn.in_proj_a.weight"), &[HV, D], 0.2, 0.0, dt);
    add(format!("{l0}.linear_attn.conv1d.weight"), &conv_shape, 0.25, 0.0, dt);
    add(format!("{l0}.linear_attn.dt_bias"), &[HV], 0.3, 0.1, dt);
    // Match published Qwen3.5 checkpoints: A_log and linear_attn.norm.weight are stored in F32
    add(format!("{l0}.linear_attn.A_log"), &[HV], 0.4, -0.5, Dtype::F32);
    add(format!("{l0}.linear_attn.norm.weight"), &[DV], 0.25, 1.0, Dtype::F32);
    add(format!("{l0}.linear_attn.out_proj.weight"), &[D, HV * DV], 0.2, 0.0, dt);
    add(format!("{l0}.post_attention_layernorm.weight"), &[D], 0.25, norm_center, dt);
    add(format!("{l0}.mlp.gate_proj.weight"), &[F, D], 0.2, 0.0, dt);
    add(format!("{l0}.mlp.up_proj.weight"), &[F, D], 0.2, 0.0, dt);
    add(format!("{l0}.mlp.down_proj.weight"), &[D, F], 0.2, 0.0, dt);

    // Layer 1: Gated softmax full_attention (`q_proj` has 2 * H * HD rows)
    let l1 = format!("{prefix}layers.1");
    add(format!("{l1}.input_layernorm.weight"), &[D], 0.25, norm_center, dt);
    add(format!("{l1}.self_attn.q_proj.weight"), &[2 * H * HD, D], 0.2, 0.0, dt);
    add(format!("{l1}.self_attn.k_proj.weight"), &[HKV * HD, D], 0.2, 0.0, dt);
    add(format!("{l1}.self_attn.v_proj.weight"), &[HKV * HD, D], 0.2, 0.0, dt);
    add(format!("{l1}.self_attn.q_norm.weight"), &[HD], 0.25, norm_center, dt);
    add(format!("{l1}.self_attn.k_norm.weight"), &[HD], 0.25, norm_center, dt);
    add(format!("{l1}.self_attn.o_proj.weight"), &[D, H * HD], 0.2, 0.0, dt);
    add(format!("{l1}.post_attention_layernorm.weight"), &[D], 0.25, norm_center, dt);
    add(format!("{l1}.mlp.gate_proj.weight"), &[F, D], 0.2, 0.0, dt);
    add(format!("{l1}.mlp.up_proj.weight"), &[F, D], 0.2, 0.0, dt);
    add(format!("{l1}.mlp.down_proj.weight"), &[D, F], 0.2, 0.0, dt);

    add(format!("{prefix}norm.weight"), &[D], 0.25, norm_center, dt);
    arrays
}

fn build_hyb(kind: HybKind, dev: Device) -> LlamaModel {
    let cfg = Config::from_json(&json::parse(&hyb_cfg_json(kind)).unwrap()).unwrap();
    LlamaModel::from_weights(cfg, &Weights::from_arrays(build_hyb_arrays(kind, dev)), dev).unwrap()
}

/// Explicit forward + loss graph starting from f32 `masters` cast via `Cast(F32 -> storage_dt)`
/// into `HfBf16`'s exact stored checkpoint layout.
fn hand_hybrid_bf16_loss(dev: Device, tokens: &[u32], mask: &[bool], masters: &[Array]) -> rustmlx::Result<Array> {
    let t = tokens.len() - 1;
    let bf = |a: &Array| a.try_astype(Dtype::BF16).unwrap();
    let zc_norm = |x: &Array, m: &Array| -> rustmlx::Result<Array> {
        let w_eff = bf(m).try_astype(Dtype::F32)?.try_binary(&Array::scalar(1.0, dev)?, BinaryOp::Add)?;
        x.try_astype(Dtype::F32)?.try_rms_norm(&w_eff, EPS)?.try_astype(Dtype::BF16)
    };
    let mut it = masters.iter();
    let emb = bf(it.next().unwrap());
    let mut x = emb.take_rows(&Array::from_indices(&tokens[..t], &[t], dev)?).reshape(&[1, t, D]);

    // Layer 0: GatedDeltaNet
    let in_n0 = it.next().unwrap();
    let h0 = zc_norm(&x, in_n0)?;
    let proj_w = bf(it.next().unwrap());
    let py = h0.try_matmul(&proj_w.t())?;
    let qkv = py.try_slice(-1, 0, CONV_C)?;
    let z = py.try_slice(-1, CONV_C, CONV_C + HV * DV)?;
    let bl = py.try_slice(-1, CONV_C + HV * DV, CONV_C + HV * DV + HV)?;
    let al = py.try_slice(-1, CONV_C + HV * DV + HV, CONV_C + HV * DV + 2 * HV)?;
    let conv_w = bf(it.next().unwrap());
    let dt_bias = bf(it.next().unwrap()).try_astype(Dtype::F32)?;
    let a_log = it.next().unwrap(); // stored in F32
    let neg_a = a_log.try_exp()?.try_neg()?;
    let lin_norm_w = it.next().unwrap(); // stored in F32
    let lin_out_w = bf(it.next().unwrap());

    let zero_conv = Array::scalar(0.0, dev)?.try_astype(Dtype::BF16)?.try_broadcast_to(&[1, CK - 1, CONV_C])?.try_contiguous()?;
    let zero_s = Array::scalar(0.0, dev)?.try_broadcast_to(&[1, HV, DV, DK])?.try_contiguous()?;
    let xp = Array::try_concatenate(&[&zero_conv, &qkv], 1)?;
    let c = causal_conv(&xp, &conv_w)?;
    let u = silu_f32(&c.try_astype(Dtype::F32)?)?.try_astype(Dtype::BF16)?;
    let (nk, nv) = (HK * DK, HV * DV);
    let q0 = l2_normalize_f32(&u.try_slice(-1, 0, nk)?.try_reshape(&[1, t, HK, DK])?.try_astype(Dtype::F32)?, 1e-6)?;
    let q0 = q0.try_binary(&Array::scalar(reference::ops::rsqrt(DK as f32), dev)?, BinaryOp::Mul)?;
    let k0 = l2_normalize_f32(&u.try_slice(-1, nk, 2 * nk)?.try_reshape(&[1, t, HK, DK])?.try_astype(Dtype::F32)?, 1e-6)?;
    let v0 = u.try_slice(-1, 2 * nk, 2 * nk + nv)?.try_reshape(&[1, t, HV, DV])?.try_astype(Dtype::F32)?;
    let beta = sigmoid_f32(&bl.try_astype(Dtype::F32)?)?.try_astype(Dtype::BF16)?.try_astype(Dtype::F32)?;
    let ax = al.try_astype(Dtype::F32)?.try_binary(&dt_bias, BinaryOp::Add)?;
    let alpha = neg_a.try_binary(&softplus_f32(&ax)?, BinaryOp::Mul)?.try_exp()?;
    let (_, y0) = Array::try_gated_delta_rule(&q0, &k0, &v0, &alpha, &beta, &zero_s)?;
    let o0 = y0.try_astype(Dtype::BF16)?;
    let ones = Array::scalar(1.0, dev)?.try_astype(Dtype::BF16)?.try_broadcast_to(&[DV])?;
    let n0 = o0.try_rms_norm(&ones, EPS)?;
    let m0 = n0.try_astype(Dtype::F32)?.try_binary(lin_norm_w, BinaryOp::Mul)?;
    let zf = z.try_reshape(&[1, t, HV, DV])?.try_astype(Dtype::F32)?;
    let g0 = m0.try_binary(&silu_f32(&zf)?, BinaryOp::Mul)?.try_astype(Dtype::BF16)?.try_reshape(&[1, t, nv])?;
    x = x.try_binary(&g0.try_matmul(&lin_out_w.t())?, BinaryOp::Add)?;

    let post_n0 = it.next().unwrap();
    let gu0_w = bf(it.next().unwrap());
    let down0_w = bf(it.next().unwrap());
    let gu0 = zc_norm(&x, post_n0)?.try_matmul(&gu0_w.t())?;
    let sw0 = Array::try_swiglu(&gu0.try_slice(-1, 0, F)?, &gu0.try_slice(-1, F, 2 * F)?)?;
    x = x.try_binary(&sw0.try_matmul(&down0_w.t())?, BinaryOp::Add)?;

    // Layer 1: Gated softmax attention with partial RoPE
    let (cos, sin) = rustmlx::rope_tables(0, t, ROT, THETA, 1.0, dev)?;
    let in_n1 = it.next().unwrap();
    let h1 = zc_norm(&x, in_n1)?;
    let qkv1_w = bf(it.next().unwrap());
    let qn1 = it.next().unwrap();
    let kn1 = it.next().unwrap();
    let o1_w = bf(it.next().unwrap());
    let qkv1 = h1.try_matmul(&qkv1_w.t())?;
    let (nq2, nkv) = (2 * H * HD, HKV * HD);
    let qg = qkv1.try_slice(-1, 0, nq2)?.try_reshape(&[1, t, H, 2 * HD])?;
    let yq = qg.try_slice(-1, 0, HD)?;
    let gate = qg.try_slice(-1, HD, 2 * HD)?.try_reshape(&[1, t, H * HD])?;
    let yk = qkv1.try_slice(-1, nq2, nq2 + nkv)?.try_reshape(&[1, t, HKV, HD])?;
    let yv = qkv1.try_slice(-1, nq2 + nkv, nq2 + 2 * nkv)?.try_reshape(&[1, t, HKV, HD])?;
    let q1 = zc_norm(&yq, qn1)?.try_transpose(&[0, 2, 1, 3])?.try_rope(&cos, &sin, false)?;
    let k1 = zc_norm(&yk, kn1)?.try_transpose(&[0, 2, 1, 3])?.try_rope(&cos, &sin, false)?;
    let v1 = yv.try_transpose(&[0, 2, 1, 3])?;
    let oa = Array::try_attention(&q1, &k1, &v1, 1.0 / (HD as f32).sqrt(), AttnMask::Causal { offset: 0, window: 0 })?;
    let oa = oa.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[1, t, H * HD])?;
    let oa = oa.try_binary(&sigmoid_f32(&gate.try_astype(Dtype::F32)?)?.try_astype(Dtype::BF16)?, BinaryOp::Mul)?;
    x = x.try_binary(&oa.try_matmul(&o1_w.t())?, BinaryOp::Add)?;

    let post_n1 = it.next().unwrap();
    let gu1_w = bf(it.next().unwrap());
    let down1_w = bf(it.next().unwrap());
    let gu1 = zc_norm(&x, post_n1)?.try_matmul(&gu1_w.t())?;
    let sw1 = Array::try_swiglu(&gu1.try_slice(-1, 0, F)?, &gu1.try_slice(-1, F, 2 * F)?)?;
    x = x.try_binary(&sw1.try_matmul(&down1_w.t())?, BinaryOp::Add)?;

    let final_n = it.next().unwrap();
    assert!(it.next().is_none(), "unconsumed hybrid master parameters");
    let rows: Vec<u32> = (1..tokens.len()).filter(|&i| mask[i]).map(|i| (i - 1) as u32).collect();
    let ids: Vec<u32> = (1..tokens.len()).filter(|&i| mask[i]).map(|i| tokens[i]).collect();
    let n = rows.len();
    let xr = x.try_reshape(&[t, D])?.try_take_rows(&Array::from_indices(&rows, &[n], dev)?)?;
    let lg = zc_norm(&xr, final_n)?.try_matmul(&emb.t())?.try_astype(Dtype::F32)?;
    let lp = lg.try_log_softmax(-1)?.try_take_along_last(&Array::from_indices(&ids, &[n], dev)?)?;
    Ok(&lp.try_neg()?.sum(-1) / &Array::scalar(n as f32, dev)?)
}

#[test]
fn hybrid_full_finetune_gradients_match_cast_master_graph_and_fd() {
    let mask = lora::completion_mask(3, TOKENS.len());

    // 1. Exact bit-for-bit parity vs explicit Cast-master graph on HfBf16, GPU == CPU
    let mut per_dev = vec![];
    for dev in [Device::Gpu, Device::Cpu] {
        let m = build_hyb(HybKind::HfBf16, dev);
        let tr = FullTrainer::new(&m, FullTrainConfig::default()).unwrap();
        let masters = tr.params();
        let (l_hand, g_hand) = value_and_grad(|p| hand_hybrid_bf16_loss(dev, &TOKENS, &mask, p), &masters).unwrap();
        let mut opt_h = rustmlx::optim::AdamW::new(&masters, 1e-2, 0.01).unwrap();
        let norm_h = rustmlx::optim::grad_norm(&g_hand).unwrap();
        let new_h = opt_h.step(&masters, &g_hand).unwrap();

        let mut m_tr = build_hyb(HybKind::HfBf16, dev);
        let mut tr2 = FullTrainer::new(&m_tr, FullTrainConfig { lr: 1e-2, weight_decay: 0.01, freeze_embed: false, memory_budget_bytes: None }).unwrap();
        let st = tr2.step(&mut m_tr, &TOKENS, &mask).unwrap();

        assert_eq!(st.loss.to_bits(), l_hand.to_vec().unwrap()[0].to_bits(), "{dev:?}: hybrid loss != hand graph");
        assert_eq!(st.grad_norm.to_bits(), norm_h.to_vec().unwrap()[0].to_bits(), "{dev:?}: hybrid grad_norm != hand graph");
        let got = tr2.params();
        for (i, (a, b)) in got.iter().zip(&new_h).enumerate() {
            assert_eq!(bits(a), bits(b), "{dev:?}: hybrid updated master[{i}] != hand graph");
        }
        let mut snap = vec![st.loss.to_bits(), st.grad_norm.to_bits()];
        snap.extend(got.iter().flat_map(bits));
        per_dev.push(snap);
    }
    assert_eq!(per_dev[0], per_dev[1], "HfBf16 hand-graph step: GPU != CPU");

    // 2. T3 central finite differences on HfF32 across every parameter tensor (all 20 slots)
    let m_f32 = build_hyb(HybKind::HfF32, Device::Gpu);
    let mut tr_f32 = FullTrainer::new(&m_f32, FullTrainConfig::default()).unwrap();
    let b = Batch::single(&TOKENS, &mask).unwrap();
    tr_f32.accumulate(&m_f32, &b).unwrap();
    let (grads, _, _) = tr_f32.accumulated().unwrap();
    assert_eq!(tr_f32.params().len(), 20);
    let base_arrays = build_hyb_arrays(HybKind::HfF32, Device::Gpu);
    let cfg = Config::from_json(&json::parse(&hyb_cfg_json(HybKind::HfF32)).unwrap()).unwrap();
    let h = 1e-3f32;

    // Test embed, zero-centred input_norm, fused linear_attn.proj (in_proj_qkv row), conv1d,
    // dt_bias, A_log, linear_attn.norm, linear_attn.out_proj, gated q_proj, q_norm, final norm
    let cases: &[(usize, &str, Option<usize>)] = &[
        (0, "model.embed_tokens.weight", Some((TOKENS[1] as usize) * D + 3)),
        (1, "model.layers.0.input_layernorm.weight", None),
        (2, "model.layers.0.linear_attn.in_proj_qkv.weight", Some(5)),
        (3, "model.layers.0.linear_attn.conv1d.weight", None),
        (4, "model.layers.0.linear_attn.dt_bias", None),
        (5, "model.layers.0.linear_attn.A_log", None),
        (6, "model.layers.0.linear_attn.norm.weight", None),
        (7, "model.layers.0.linear_attn.out_proj.weight", None),
        (12, "model.layers.1.self_attn.q_proj.weight", Some(9)),
        (13, "model.layers.1.self_attn.q_norm.weight", None),
        (19, "model.norm.weight", None),
    ];
    for &(pi, key, fixed_idx) in cases {
        let g = grads[pi].to_vec().unwrap();
        let src_a = &base_arrays[key];
        let w0 = src_a.to_vec().unwrap();
        let idx = fixed_idx.unwrap_or((pi * 7) % w0.len());
        let eval_at = |delta: f32| -> f32 {
            let mut arrays = base_arrays.clone();
            let mut w = w0.clone();
            w[idx] += delta;
            arrays.insert(key.into(), Array::from_slice(&w, src_a.shape(), Device::Gpu).unwrap());
            let m2 = LlamaModel::from_weights(cfg.clone(), &Weights::from_arrays(arrays), Device::Gpu).unwrap();
            lora::loss(&m2, &TOKENS, &mask).unwrap().to_vec().unwrap()[0]
        };
        let fd = (eval_at(h) - eval_at(-h)) / (2.0 * h);
        let analytic = g[idx];
        let diff = (fd - analytic).abs();
        let tol = 5e-3 * analytic.abs().max(1.0);
        assert!(diff <= tol, "hybrid param[{pi}] ({key})[{idx}]: analytic {analytic} vs fd {fd} (diff {diff} > {tol})");
    }
}

#[test]
fn hybrid_training_layouts_mutations_and_multimodal_checkpoint_round_trip() {
    let seqs: [(&[u32], usize); 2] = [(&[3, 17, 63, 0, 42, 7, 51, 1], 3), (&[10, 22, 5, 60, 12, 33], 2)];
    let mk = |i: usize| (seqs[i].0.to_vec(), lora::completion_mask(seqs[i].1, seqs[i].0.len()));
    let b_pair = Batch::new(vec![mk(0), mk(1)], 0).unwrap();
    let b_single = Batch::new(vec![mk(0)], 0).unwrap();

    // 1. Both HF zero-centred `[C, 1, K]` and mlx-lm `1+w` `[C, K, 1]` layouts train GPU == CPU == rerun
    //    and round-trip bit-for-bit through save_safetensors + LlamaModel::load
    for kind in [HybKind::HfBf16, HybKind::MlxBf16] {
        let run = |dev: Device| {
            let mut m = build_hyb(kind, dev);
            let mut tr = FullTrainer::new(&m, FullTrainConfig { lr: 2e-2, weight_decay: 0.01, freeze_embed: false, memory_budget_bytes: None }).unwrap();
            let before: Vec<Vec<u32>> = tr.params().iter().map(bits).collect();
            let (t0, m0) = mk(0);
            let s1 = tr.step(&mut m, &t0, &m0).unwrap();
            let s2 = tr.step_batch(&mut m, &b_pair).unwrap();
            let s3 = tr.step_accum(&mut m, &[b_pair.clone(), b_single.clone()]).unwrap();
            let after: Vec<Vec<u32>> = tr.params().iter().map(bits).collect();
            for (i, (a, b)) in before.iter().zip(&after).enumerate() {
                assert_ne!(a, b, "{kind:?} {dev:?}: param[{i}] did not move");
            }
            ([s1, s2, s3].map(|s| (s.loss.to_bits(), s.grad_norm.to_bits())), after, logits(&m, &TOKENS), m)
        };
        let (sg1, pg1, lg1, m_trained) = run(Device::Gpu);
        let (sg2, pg2, lg2, _) = run(Device::Gpu);
        let (sc, pc, lc, _) = run(Device::Cpu);
        assert_eq!((sg1, &pg1, &lg1), (sg2, &pg2, &lg2), "{kind:?}: GPU rerun diverged");
        assert_eq!((sg1, &pg1, &lg1), (sc, &pc, &lc), "{kind:?}: GPU != CPU");

        let d = tmp_dir(&format!("rt-{kind:?}"));
        std::fs::write(d.join("config.json"), hyb_cfg_json(kind)).unwrap();
        save_safetensors(&m_trained, &d).unwrap();
        for dev in [Device::Gpu, Device::Cpu] {
            let reloaded = LlamaModel::load(&d, dev).unwrap();
            assert_eq!(logits(&reloaded, &TOKENS), lg1, "{kind:?} {dev:?}: reloaded logits differ");
        }
    }

    // 2. Separate GatedDeltaNet projections (with bias on in_proj_qkv) train GPU == CPU + round-trip
    let build_sep = |dev: Device| {
        let mut m = build_hyb(HybKind::HfBf16, dev);
        let bias = Array::scalar(0.03, dev).unwrap().broadcast_to(&[CONV_C]).contiguous().astype(Dtype::BF16);
        let mut r = Rng::new(1901);
        let mut mk_w = |rows: usize| {
            let v: Vec<f32> = (0..rows * D).map(|_| r.uniform(-0.1, 0.1)).collect();
            Array::from_slice(&v, &[rows, D], dev).unwrap().astype(Dtype::BF16)
        };
        m.layers[0].linear_mut().unwrap().proj = Projections::Separate(vec![
            Linear::Dense { w: mk_w(CONV_C), bias: Some(bias) },
            Linear::Dense { w: mk_w(HV * DV), bias: None },
            Linear::Dense { w: mk_w(HV), bias: None },
            Linear::Dense { w: mk_w(HV), bias: None },
        ]);
        m
    };
    let (t0, m0) = mk(0);
    let mut m_sep_g = build_sep(Device::Gpu);
    let mut tr_sep_g = FullTrainer::new(&m_sep_g, FullTrainConfig { lr: 2e-2, ..FullTrainConfig::default() }).unwrap();
    let st_sep_g = tr_sep_g.step(&mut m_sep_g, &t0, &m0).unwrap();
    let mut m_sep_c = build_sep(Device::Cpu);
    let mut tr_sep_c = FullTrainer::new(&m_sep_c, FullTrainConfig { lr: 2e-2, ..FullTrainConfig::default() }).unwrap();
    let st_sep_c = tr_sep_c.step(&mut m_sep_c, &t0, &m0).unwrap();
    let want_sep = logits(&m_sep_g, &TOKENS);
    assert_eq!((st_sep_g.loss.to_bits(), st_sep_g.grad_norm.to_bits(), &want_sep), (st_sep_c.loss.to_bits(), st_sep_c.grad_norm.to_bits(), &logits(&m_sep_c, &TOKENS)));
    let sep_dir = tmp_dir("hyb-sep");
    std::fs::write(sep_dir.join("config.json"), hyb_cfg_json(HybKind::HfBf16)).unwrap();
    save_safetensors(&m_sep_g, &sep_dir).unwrap();
    assert_eq!(logits(&LlamaModel::load(&sep_dir, Device::Cpu).unwrap(), &TOKENS), want_sep);

    // 3. External mutation detection on derived runtime tensors (`set_conv_w`, `dt_bias`, `neg_a`, `norm.weight`)
    for which in 0..4 {
        let mut m = build_hyb(HybKind::HfBf16, Device::Cpu);
        let mut tr = FullTrainer::new(&m, FullTrainConfig::default()).unwrap();
        match which {
            0 => m.norm.weight = Array::scalar(1.0, Device::Cpu).unwrap().broadcast_to(&[D]).contiguous(),
            1 => {
                let cw = Array::scalar(0.0, Device::Cpu).unwrap().astype(Dtype::BF16).broadcast_to(&[CONV_C, CK]).contiguous();
                m.layers[0].linear_mut().unwrap().set_conv_w(cw).unwrap();
            }
            2 => m.layers[0].linear_mut().unwrap().dt_bias = Array::scalar(0.0, Device::Cpu).unwrap().broadcast_to(&[HV]).contiguous(),
            _ => m.layers[0].linear_mut().unwrap().neg_a = Array::scalar(-1.0, Device::Cpu).unwrap().broadcast_to(&[HV]).contiguous(),
        }
        assert!(matches!(tr.step(&mut m, &t0, &m0), Err(Error::InvalidArgument(_))), "external mutation {which} not caught");
    }

    // 3. GGUF-layout linear attention (`A` without `A_log`, or `out_tiled.is_some()`) is refused
    let mut gguf_arrays = build_hyb_arrays(HybKind::HfBf16, Device::Cpu);
    let a_log = gguf_arrays.remove("model.layers.0.linear_attn.A_log").unwrap();
    gguf_arrays.insert("model.layers.0.linear_attn.A".into(), a_log.exp().try_neg().unwrap());
    let cfg = Config::from_json(&json::parse(&hyb_cfg_json(HybKind::HfBf16)).unwrap()).unwrap();
    let m_no_alog = LlamaModel::from_weights(cfg, &Weights::from_arrays(gguf_arrays), Device::Cpu).unwrap();
    assert!(matches!(FullTrainer::new(&m_no_alog, FullTrainConfig::default()), Err(Error::Unsupported(_))));
    assert!(matches!(save_safetensors(&m_no_alog, tmp_dir("no-alog")), Err(Error::Unsupported(_))));

    let mut m_tiled = build_hyb(HybKind::HfBf16, Device::Cpu);
    m_tiled.layers[0].linear_mut().unwrap().out_tiled = Some(HK);
    assert!(matches!(FullTrainer::new(&m_tiled, FullTrainConfig::default()), Err(Error::Unsupported(_))));
    assert!(matches!(save_safetensors(&m_tiled, tmp_dir("out-tiled")), Err(Error::Unsupported(_))));

    // 4. Multimodal `Qwen3_5ForConditionalGeneration` (`model.language_model.` prefix + 5-D visual + MTP):
    //    untouched & trained `save_checkpoint` round-trip preserving every passthrough tensor + metadata
    let src_dir = tmp_dir("mm-src");
    std::fs::write(src_dir.join("config.json"), hyb_cfg_json(HybKind::MultimodalBf16)).unwrap();
    std::fs::write(src_dir.join("tokenizer.json"), b"{}").unwrap();
    std::fs::write(src_dir.join("preprocessor_config.json"), b"{\"size\":224}").unwrap();
    std::fs::write(src_dir.join("video_preprocessor_config.json"), b"{\"fps\":2}").unwrap();
    std::fs::write(src_dir.join("chat_template.jinja"), b"{{ messages }}").unwrap();

    let mut mm_arrays = build_hyb_arrays(HybKind::MultimodalBf16, Device::Cpu);
    // 5-D Conv3d patch_embed weight (`[out, in, kt, kh, kw]` in BF16) + MTP weight, matching Qwen3.5-0.8B
    let vis_5d = Array::from_slice(&(0..48).map(|i| (i as f32) * 0.01 - 0.2).collect::<Vec<_>>(), &[2, 3, 2, 2, 2], Device::Cpu)
        .unwrap()
        .astype(Dtype::BF16);
    let mtp_w = Array::from_slice(&(0..D * D).map(|i| (i as f32) * 0.001).collect::<Vec<_>>(), &[D, D], Device::Cpu)
        .unwrap()
        .astype(Dtype::BF16);
    mm_arrays.insert("model.visual.patch_embed.proj.weight".into(), vis_5d.clone());
    mm_arrays.insert("mtp.fc.weight".into(), mtp_w.clone());
    let mut sorted_keys: Vec<String> = mm_arrays.keys().cloned().collect();
    sorted_keys.sort();
    let st_refs: Vec<(&str, &Array)> = sorted_keys.iter().map(|k| (k.as_str(), &mm_arrays[k])).collect();
    safetensors::save(src_dir.join("model.safetensors"), &st_refs, &[("format", "pt")]).unwrap();

    // Untouched save_checkpoint reproduces every tensor (decoder + 5-D visual + MTP) bit for bit
    let m_mm0 = LlamaModel::load(&src_dir, Device::Gpu).unwrap();
    assert!(matches!(save_safetensors(&m_mm0, tmp_dir("mm-refuse-st")), Err(Error::Unsupported(_))));
    let untouched_out = tmp_dir("mm-untouched");
    save_checkpoint(&m_mm0, &src_dir, &untouched_out).unwrap();
    let st_u = safetensors::SafeTensors::open(untouched_out.join("model.safetensors"), Device::Cpu).unwrap();
    assert_eq!(st_u.names().count(), mm_arrays.len());
    for (k, want_a) in &mm_arrays {
        let got_a = st_u.get(k).unwrap();
        assert_eq!((got_a.dtype(), got_a.shape(), bits(&got_a)), (want_a.dtype(), want_a.shape(), bits(want_a)), "untouched multimodal tensor {k} diverged");
    }

    // Train 3 steps on GPU, save_checkpoint, and verify reload on GPU & CPU + passthrough preservation
    let mut m_mm = LlamaModel::load(&src_dir, Device::Gpu).unwrap();
    let logits_before = logits(&m_mm, &TOKENS);
    let mut tr_mm = FullTrainer::new(&m_mm, FullTrainConfig { lr: 3e-2, weight_decay: 0.01, freeze_embed: false, memory_budget_bytes: None }).unwrap();
    for _ in 0..3 {
        tr_mm.step(&mut m_mm, &t0, &m0).unwrap();
    }
    let logits_trained = logits(&m_mm, &TOKENS);
    assert_ne!(logits_trained, logits_before);

    let trained_out = tmp_dir("mm-trained");
    save_checkpoint(&m_mm, &src_dir, &trained_out).unwrap();
    for meta in ["config.json", "tokenizer.json", "preprocessor_config.json", "video_preprocessor_config.json", "chat_template.jinja"] {
        assert!(trained_out.join(meta).is_file(), "missing copied metadata {meta}");
    }
    let st_t = safetensors::SafeTensors::open(trained_out.join("model.safetensors"), Device::Cpu).unwrap();
    assert_eq!(st_t.names().count(), mm_arrays.len());
    let got_vis = st_t.get("model.visual.patch_embed.proj.weight").unwrap();
    assert_eq!((got_vis.dtype(), got_vis.shape(), bits(&got_vis)), (Dtype::BF16, &[2, 3, 2, 2, 2][..], bits(&vis_5d)));
    let got_mtp = st_t.get("mtp.fc.weight").unwrap();
    assert_eq!((got_mtp.dtype(), got_mtp.shape(), bits(&got_mtp)), (Dtype::BF16, &[D, D][..], bits(&mtp_w)));

    for dev in [Device::Gpu, Device::Cpu] {
        let reloaded = LlamaModel::load(&trained_out, dev).unwrap();
        assert_eq!(logits(&reloaded, &TOKENS), logits_trained, "multimodal {dev:?}: reloaded logits differ");
    }

    // Second in-place save_checkpoint over trained_out preserves passthrough tensors as well
    tr_mm.step(&mut m_mm, &t0, &m0).unwrap();
    let logits_trained2 = logits(&m_mm, &TOKENS);
    save_checkpoint(&m_mm, &trained_out, &trained_out).unwrap();
    let reloaded2 = LlamaModel::load(&trained_out, Device::Cpu).unwrap();
    assert_eq!(logits(&reloaded2, &TOKENS), logits_trained2);
}
