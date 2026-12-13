#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Ordinary non-quantised LoRA (`F32` / `BF16` / `F16` safetensors), deterministic `merge_into` /
//! `merge_attached`, standalone merged Hugging Face checkpoint export (`save_merged_checkpoint`,
//! `save_merged_safetensors`), official Hugging Face per-expert 2-D dense MoE safetensors
//! (`mlp.experts.{0..E}.*`), and PEFT 2-D per-expert MoE adapter interop (`LoraAdapter::save_peft`)
//! (docs/FP_CONTRACT_LORA_MERGE.md).

#[path = "support/moe_synth.rs"]
mod moe_synth;

use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::lora::{
    self, LoraAdapter, LoraConfig, LoraTrainer, Module, parse_merge_dtype, save_merged_checkpoint,
    save_merged_safetensors,
};
use rustmlx::nn::{Config, Linear, LlamaModel, Projections, Weights};
use rustmlx::steer::{PositionTarget, ResidualSteer, SteerOp};
use rustmlx::{Array, BinaryOp, Device, Error, GgufFormat, GgufWeight, json, safetensors};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const V: usize = 64;
const L: usize = 2;
const D: usize = 32;
const H: usize = 4;
const HKV: usize = 2;
const HD: usize = 8;
const F: usize = 64;
const TOKENS: [u32; 12] = [3, 17, 63, 0, 42, 11, 7, 51, 1, 29, 8, 19];

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn tmp_dir(tag: &str) -> PathBuf {
    let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("rustmlx-lora-merge-{tag}-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn bits(a: &Array) -> Vec<u32> {
    a.to_bits().unwrap()
}

fn logits_f32(m: &LlamaModel, toks: &[u32]) -> Vec<f32> {
    let cfg = rustmlx::kvcache::KvCacheConfig {
        store_dtype: Some(m.activation_dtype()),
        ..Default::default()
    };
    m.forward(toks, &mut m.new_cache_with(cfg).unwrap(), false).unwrap().to_vec().unwrap()
}

fn logits_bits(m: &LlamaModel, toks: &[u32]) -> Vec<u32> {
    let cfg = rustmlx::kvcache::KvCacheConfig {
        store_dtype: Some(m.activation_dtype()),
        ..Default::default()
    };
    bits(&m.forward(toks, &mut m.new_cache_with(cfg).unwrap(), false).unwrap())
}

fn row_gap(a: &[f32], b: &[f32], cols: usize) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut worst = 0.0f64;
    for (ra, rb) in a.chunks(cols).zip(b.chunks(cols)) {
        let scale = rb.iter().fold(0.0f64, |m, &y| m.max(f64::from(y).abs())).max(1e-12);
        let d = ra
            .iter()
            .zip(rb)
            .fold(0.0f64, |m, (&x, &y)| m.max((f64::from(x) - f64::from(y)).abs()));
        worst = worst.max(d / scale);
    }
    worst
}

fn write_dense_checkpoint(dir: &Path, dt: Dtype, tied: bool, qkv_bias: bool, seed: u64) {
    let mtype = if tied { "qwen3" } else { "qwen2" };
    let cfg = format!(
        r#"{{"model_type":"{mtype}","hidden_size":{D},"num_hidden_layers":{L},"num_attention_heads":{H},
        "num_key_value_heads":{HKV},"head_dim":{HD},"intermediate_size":{F},"vocab_size":{V},
        "rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":{tied}}}"#
    );
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    let mut r = Rng::new(seed);
    let mut arrs: Vec<(String, Array)> = vec![];
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        let a = Array::from_slice(&v, shape, Device::Cpu).unwrap();
        arrs.push((name, if dt == Dtype::F32 { a } else { a.astype(dt) }));
    };
    add("model.embed_tokens.weight".into(), &[V, D], 0.5, 0.0);
    for i in 0..L {
        let lp = format!("model.layers.{i}");
        for (n, o, k) in [
            ("q_proj", H * HD, D),
            ("k_proj", HKV * HD, D),
            ("v_proj", HKV * HD, D),
            ("o_proj", D, H * HD),
        ] {
            add(format!("{lp}.self_attn.{n}.weight"), &[o, k], 1.0 / (k as f32).sqrt(), 0.0);
            if qkv_bias && n != "o_proj" {
                add(format!("{lp}.self_attn.{n}.bias"), &[o], 0.1, 0.0);
            }
        }
        if tied {
            add(format!("{lp}.self_attn.q_norm.weight"), &[HD], 0.3, 1.0);
            add(format!("{lp}.self_attn.k_norm.weight"), &[HD], 0.3, 1.0);
        }
        add(format!("{lp}.mlp.gate_proj.weight"), &[F, D], 1.0 / (D as f32).sqrt(), 0.0);
        add(format!("{lp}.mlp.up_proj.weight"), &[F, D], 1.0 / (D as f32).sqrt(), 0.0);
        add(format!("{lp}.mlp.down_proj.weight"), &[D, F], 1.0 / (F as f32).sqrt(), 0.0);
        add(format!("{lp}.input_layernorm.weight"), &[D], 0.3, 1.0);
        add(format!("{lp}.post_attention_layernorm.weight"), &[D], 0.3, 1.0);
    }
    add("model.norm.weight".into(), &[D], 0.3, 1.0);
    if !tied {
        add("lm_head.weight".into(), &[V, D], 1.0 / (D as f32).sqrt(), 0.0);
    }
    let refs: Vec<(&str, &Array)> = arrs.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
}

#[test]
fn zero_b_merge_preserves_logits_and_canonicalises_negative_zero() {
    assert_eq!(parse_merge_dtype("bf16").unwrap(), Dtype::BF16);
    assert_eq!(parse_merge_dtype("bfloat16").unwrap(), Dtype::BF16);
    assert_eq!(parse_merge_dtype("f16").unwrap(), Dtype::F16);
    assert_eq!(parse_merge_dtype("float32").unwrap(), Dtype::F32);
    assert!(matches!(parse_merge_dtype("u32"), Err(Error::InvalidArgument(_))));

    for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
        let dir = tmp_dir(&format!("zero-b-{dt:?}"));
        write_dense_checkpoint(&dir, dt, true, false, 101);
        let mut per_dev = vec![];
        for dev in [Device::Gpu, Device::Cpu] {
            let mut m = LlamaModel::load(&dir, dev).unwrap();
            assert!(m.is_dense_float());
            let base = logits_bits(&m, &TOKENS);
            m.adapter = Some(LoraAdapter::new(&m, LoraConfig::all_linear()).unwrap());
            LoraAdapter::merge_attached(&mut m, None).unwrap();
            assert!(m.adapter.is_none());
            let after = logits_bits(&m, &TOKENS);
            assert_eq!(after, base, "{dt:?} {dev:?}: B = 0 merge changed logits");
            per_dev.push(after);
        }
        assert_eq!(per_dev[0], per_dev[1], "{dt:?}: GPU != CPU");
        let _ = std::fs::remove_dir_all(&dir);
    }

    // §1.2: when B = 0, (B @ A) * scale = +0.0, so IEEE `-0.0 + +0.0 = +0.0` on adapted matrices,
    // while unadapted matrices keep `-0.0` untouched.
    let dir = tmp_dir("neg-zero");
    write_dense_checkpoint(&dir, Dtype::F32, true, false, 102);
    let mut m = LlamaModel::load(&dir, Device::Gpu).unwrap();
    if let Projections::Fused { layer: Linear::Dense { w, .. }, .. } = &mut m.layers[0].attn_mut().unwrap().qkv {
        let mut v = w.to_vec().unwrap();
        v[0] = -0.0f32;
        v[H * HD * D] = -0.0f32; // inside k_proj slice (unadapted below)
        *w = Array::from_slice(&v, w.shape(), Device::Gpu).unwrap();
    }
    let cfg = LoraConfig {
        target_modules: lora::Targets::Modules(vec!["q_proj".into()]),
        ..LoraConfig::default()
    };
    let a = LoraAdapter::new(&m, cfg).unwrap();
    a.merge_into(&mut m, None).unwrap();
    if let Projections::Fused { layer: Linear::Dense { w, .. }, .. } = &m.layers[0].attn().unwrap().qkv {
        let b = bits(w);
        assert_eq!(b[0], 0.0f32.to_bits(), "adapted q_proj -0.0 must canonicalise to +0.0");
        assert_eq!(b[H * HD * D], (-0.0f32).to_bits(), "unadapted k_proj -0.0 must remain -0.0");
    } else {
        panic!("expected fused qkv");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn dense_lora_merge_matches_hand_oracle_unmerged_forward_and_checkpoint_export() {
    let mask = lora::completion_mask(4, TOKENS.len());

    // 1. F32 untied with qkv bias + modules_to_save (norms + lm_head) + rslora + rank/alpha pattern
    let f32_dir = tmp_dir("dense-f32");
    write_dense_checkpoint(&f32_dir, Dtype::F32, false, true, 201);
    let cfg = LoraConfig {
        r: 4,
        alpha: 8.0,
        use_rslora: true,
        target_modules: lora::Targets::AllLinear,
        rank_pattern: vec![("q_proj".into(), 6), ("down_proj".into(), 2)],
        alpha_pattern: vec![("v_proj".into(), 12.0)],
        layers_to_transform: Some(vec![0, 1]),
        seed: 19,
        ..LoraConfig::default()
    }
    .with_norms()
    .with_lm_head();

    let mut per_dev_logits = vec![];
    for (di, dev) in [Device::Gpu, Device::Cpu].into_iter().enumerate() {
        let mut m = LlamaModel::load(&f32_dir, dev).unwrap();
        let base_l = logits_f32(&m, &TOKENS);
        m.adapter = Some(LoraAdapter::new(&m, cfg.clone()).unwrap());
        let est = lora::estimate_memory(&m, &cfg).unwrap();
        assert!(
            !est.is_qlora
                && est.lora_param_elements > 0
                && est.saved_param_elements > 0
                && est.master_and_optim_bytes > 0
                && est.base_weight_bytes > 0
        );
        let mut tr = LoraTrainer::new(&m, 8e-3, 0.0).unwrap();
        for _ in 0..4 {
            tr.step(&mut m, &TOKENS, &mask).unwrap();
        }
        let unmerged_l = logits_f32(&m, &TOKENS);
        assert!(row_gap(&unmerged_l, &base_l, V) > 1e-2, "training must move logits visibly");

        // Hand-oracle check on L0 o_proj (separate Linear::Dense) before merging
        let o_before = match &m.layers[0].attn().unwrap().o {
            Linear::Dense { w, .. } => w.clone(),
            _ => panic!("dense"),
        };
        let ad = m.adapter.as_ref().unwrap();
        let ol = ad.get(0, Module::O).unwrap();
        let s_arr = Array::scalar(ol.scale, dev).unwrap();
        let want_o = o_before
            .try_astype(Dtype::F32)
            .unwrap()
            .try_binary(&ol.b.try_matmul(&ol.a).unwrap().try_binary(&s_arr, BinaryOp::Mul).unwrap(), BinaryOp::Add)
            .unwrap();

        let saved_ad_dir = tmp_dir(&format!("f32-ad-{di}"));
        m.adapter.as_ref().unwrap().save(&saved_ad_dir).unwrap();

        // Merge attached in-place and export to standalone checkpoint
        let out_dir = tmp_dir(&format!("f32-merged-{di}"));
        let detached = LoraAdapter::load(&saved_ad_dir, &LlamaModel::load(&f32_dir, dev).unwrap());
        assert!(matches!(detached, Err(Error::InvalidArgument(_))), "plain load refuses modules_to_save");

        LoraAdapter::merge_attached(&mut m, None).unwrap();
        assert!(m.adapter.is_none());
        let got_o = match &m.layers[0].attn().unwrap().o {
            Linear::Dense { w, .. } => w.clone(),
            _ => panic!("dense"),
        };
        assert_eq!(bits(&got_o), bits(&want_o), "{dev:?}: merged o_proj != hand oracle");

        let merged_l = logits_f32(&m, &TOKENS);
        let g = row_gap(&merged_l, &unmerged_l, V);
        assert!(g <= 1e-5, "{dev:?}: f32 merged vs unmerged gap {g:.3e} > 1e-5");

        // Now verify `save_merged_checkpoint` from clean base + `load_into` gives identical bits
        let mut m2 = LlamaModel::load(&f32_dir, dev).unwrap();
        LoraAdapter::load_into(&saved_ad_dir, &mut m2).unwrap();
        let ad2 = m2.adapter.clone().unwrap();
        save_merged_checkpoint(&mut m2, &ad2, &f32_dir, &out_dir, None).unwrap();
        let m_reloaded = LlamaModel::load(&out_dir, dev).unwrap();
        let reloaded_bits = logits_bits(&m_reloaded, &TOKENS);
        assert_eq!(reloaded_bits, logits_bits(&m, &TOKENS), "{dev:?}: save_merged_checkpoint reload != merge_attached");
        per_dev_logits.push(reloaded_bits);

        let _ = std::fs::remove_dir_all(&saved_ad_dir);
        let _ = std::fs::remove_dir_all(&out_dir);
    }
    assert_eq!(per_dev_logits[0], per_dev_logits[1], "f32 merged GPU != CPU");

    // 2. BF16 and F16 ordinary LoRA training -> merge_into (native dtype + target_dtype conversion)
    for (src_dt, conv_dt) in [(Dtype::BF16, Dtype::F32), (Dtype::F16, Dtype::BF16)] {
        let dir = tmp_dir(&format!("dense-{src_dt:?}"));
        write_dense_checkpoint(&dir, src_dt, true, false, 303);
        let (mut native_devs, mut conv_devs) = (vec![], vec![]);
        for (di, dev) in [Device::Gpu, Device::Cpu].into_iter().enumerate() {
            let mut m = LlamaModel::load(&dir, dev).unwrap();
            assert_eq!(m.activation_dtype(), src_dt);
            assert!(m.is_dense_float());
            m.adapter = Some(LoraAdapter::new(&m, LoraConfig { r: 4, alpha: 8.0, seed: 31, ..LoraConfig::all_linear() }.with_all_norms(&m)).unwrap());
            let mut tr = LoraTrainer::new(&m, 1e-2, 0.0).unwrap();
            for _ in 0..3 {
                tr.step(&mut m, &TOKENS, &mask).unwrap();
            }
            let ad_dir = tmp_dir(&format!("ad-{src_dt:?}-{di}"));
            m.adapter.as_ref().unwrap().save(&ad_dir).unwrap();

            // Native dtype merge + export + reload
            let out_native = tmp_dir(&format!("out-nat-{src_dt:?}-{di}"));
            let ad = m.adapter.clone().unwrap();
            save_merged_checkpoint(&mut m, &ad, &dir, &out_native, None).unwrap();
            assert_eq!(m.activation_dtype(), src_dt);
            let rel_native = LlamaModel::load(&out_native, dev).unwrap();
            assert_eq!(rel_native.activation_dtype(), src_dt);
            let nb = logits_bits(&rel_native, &TOKENS);
            assert_eq!(nb, logits_bits(&m, &TOKENS));
            native_devs.push(nb);

            // Target-dtype conversion merge (`target_dtype = Some(conv_dt)`)
            let mut m_conv = LlamaModel::load(&dir, dev).unwrap();
            LoraAdapter::load_into(&ad_dir, &mut m_conv).unwrap();
            let ad_conv = m_conv.adapter.clone().unwrap();
            let out_conv = tmp_dir(&format!("out-conv-{src_dt:?}-{di}"));
            save_merged_checkpoint(&mut m_conv, &ad_conv, &dir, &out_conv, Some(conv_dt)).unwrap();
            assert_eq!(m_conv.activation_dtype(), conv_dt);
            let rel_conv = LlamaModel::load(&out_conv, dev).unwrap();
            assert_eq!(rel_conv.activation_dtype(), conv_dt);
            let cb = logits_bits(&rel_conv, &TOKENS);
            assert_eq!(cb, logits_bits(&m_conv, &TOKENS));
            conv_devs.push(cb);

            let _ = std::fs::remove_dir_all(&ad_dir);
            let _ = std::fs::remove_dir_all(&out_native);
            let _ = std::fs::remove_dir_all(&out_conv);
        }
        assert_eq!(native_devs[0], native_devs[1], "{src_dt:?}: native merged GPU != CPU");
        assert_eq!(conv_devs[0], conv_devs[1], "{src_dt:?}->{conv_dt:?}: converted merged GPU != CPU");
        let _ = std::fs::remove_dir_all(&dir);
    }
    let _ = std::fs::remove_dir_all(&f32_dir);
}

#[test]
fn hybrid_qwen35_multimodal_lora_merge_and_checkpoint_round_trip() {
    const HK: usize = 2;
    const HV: usize = 4;
    const DK: usize = 8;
    const DV: usize = 8;
    const CK: usize = 4;
    const CONV_C: usize = 2 * HK * DK + HV * DV;

    for dt in [Dtype::F32, Dtype::BF16] {
        let dir = tmp_dir(&format!("hyb-{dt:?}"));
        let cfg = format!(
            r#"{{"architectures":["Qwen3_5ForConditionalGeneration"],"model_type":"qwen3_5",
            "tie_word_embeddings":true,"vision_config":{{"hidden_size":16}},
            "text_config":{{"model_type":"qwen3_5_text","hidden_size":{D},"num_hidden_layers":2,
            "num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"intermediate_size":{F},"vocab_size":{V},
            "rms_norm_eps":1e-06,"attn_output_gate":true,"layer_types":["linear_attention","full_attention"],
            "linear_conv_kernel_dim":{CK},"linear_key_head_dim":{DK},"linear_num_key_heads":{HK},
            "linear_num_value_heads":{HV},"linear_value_head_dim":{DV},"tie_word_embeddings":true,
            "rope_parameters":{{"rope_type":"default","rope_theta":1000000.0,"partial_rotary_factor":0.5}}}}}}"#
        );
        std::fs::write(dir.join("config.json"), cfg).unwrap();
        let mut r = Rng::new(404);
        let mut arrs: Vec<(String, Array)> = vec![];
        let mut add = |name: &str, shape: &[usize], scale: f32, center: f32, force_f32: bool| {
            let n: usize = shape.iter().product();
            let v: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
            let a = Array::from_slice(&v, shape, Device::Cpu).unwrap();
            arrs.push((name.into(), if force_f32 || dt == Dtype::F32 { a } else { a.astype(dt) }));
        };
        let p = "model.language_model.";
        add(&format!("{p}embed_tokens.weight"), &[V, D], 0.4, 0.0, false);
        // Layer 0: linear_attention
        let l0 = format!("{p}layers.0");
        add(&format!("{l0}.input_layernorm.weight"), &[D], 0.2, 0.0, false);
        add(&format!("{l0}.linear_attn.in_proj_qkv.weight"), &[CONV_C, D], 0.15, 0.0, false);
        add(&format!("{l0}.linear_attn.in_proj_z.weight"), &[HV * DV, D], 0.15, 0.0, false);
        add(&format!("{l0}.linear_attn.in_proj_b.weight"), &[HV, D], 0.15, 0.0, false);
        add(&format!("{l0}.linear_attn.in_proj_a.weight"), &[HV, D], 0.15, 0.0, false);
        add(&format!("{l0}.linear_attn.conv1d.weight"), &[CONV_C, 1, CK], 0.15, 0.0, false);
        add(&format!("{l0}.linear_attn.dt_bias"), &[HV], 0.1, 0.0, false);
        add(&format!("{l0}.linear_attn.A_log"), &[HV], 0.2, 0.5, true);
        add(&format!("{l0}.linear_attn.norm.weight"), &[DV], 0.2, 1.0, true);
        add(&format!("{l0}.linear_attn.out_proj.weight"), &[D, HV * DV], 0.15, 0.0, false);
        add(&format!("{l0}.post_attention_layernorm.weight"), &[D], 0.2, 0.0, false);
        add(&format!("{l0}.mlp.gate_proj.weight"), &[F, D], 0.15, 0.0, false);
        add(&format!("{l0}.mlp.up_proj.weight"), &[F, D], 0.15, 0.0, false);
        add(&format!("{l0}.mlp.down_proj.weight"), &[D, F], 0.15, 0.0, false);
        // Layer 1: gated full_attention (q_proj has 2 * H * HD = 64 rows)
        let l1 = format!("{p}layers.1");
        add(&format!("{l1}.input_layernorm.weight"), &[D], 0.2, 0.0, false);
        add(&format!("{l1}.self_attn.q_proj.weight"), &[2 * 2 * 16, D], 0.15, 0.0, false);
        add(&format!("{l1}.self_attn.k_proj.weight"), &[16, D], 0.15, 0.0, false);
        add(&format!("{l1}.self_attn.v_proj.weight"), &[16, D], 0.15, 0.0, false);
        add(&format!("{l1}.self_attn.o_proj.weight"), &[D, 2 * 16], 0.15, 0.0, false);
        add(&format!("{l1}.self_attn.q_norm.weight"), &[16], 0.2, 0.0, false);
        add(&format!("{l1}.self_attn.k_norm.weight"), &[16], 0.2, 0.0, false);
        add(&format!("{l1}.post_attention_layernorm.weight"), &[D], 0.2, 0.0, false);
        add(&format!("{l1}.mlp.gate_proj.weight"), &[F, D], 0.15, 0.0, false);
        add(&format!("{l1}.mlp.up_proj.weight"), &[F, D], 0.15, 0.0, false);
        add(&format!("{l1}.mlp.down_proj.weight"), &[D, F], 0.15, 0.0, false);
        add(&format!("{p}norm.weight"), &[D], 0.2, 0.0, false);
        // Non-decoder passthrough visual tensor (must survive save_merged_checkpoint bit-for-bit!)
        let vis_bits = Array::from_slice(&[1.25f32, -2.5, 3.75, 0.5], &[2, 2], Device::Cpu).unwrap();
        arrs.push(("model.visual.patch_embed.weight".into(), vis_bits.clone()));

        let refs: Vec<(&str, &Array)> = arrs.iter().map(|(n, a)| (n.as_str(), a)).collect();
        safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();

        let mask = lora::completion_mask(4, TOKENS.len());
        let mut per_dev = vec![];
        for (di, dev) in [Device::Gpu, Device::Cpu].into_iter().enumerate() {
            let mut m = LlamaModel::load(&dir, dev).unwrap();
            assert!(m.is_dense_float());
            m.adapter = Some(LoraAdapter::new(&m, LoraConfig { r: 4, alpha: 8.0, seed: 53, ..LoraConfig::all_linear() }).unwrap());
            let mut tr = LoraTrainer::new(&m, 8e-3, 0.0).unwrap();
            for _ in 0..3 {
                tr.step(&mut m, &TOKENS, &mask).unwrap();
            }
            let unmerged = logits_f32(&m, &TOKENS);
            let ad = m.adapter.clone().unwrap();
            let out_dir = tmp_dir(&format!("hyb-out-{dt:?}-{di}"));
            save_merged_checkpoint(&mut m, &ad, &dir, &out_dir, None).unwrap();
            if dt == Dtype::F32 {
                let merged = logits_f32(&m, &TOKENS);
                let g = row_gap(&merged, &unmerged, V);
                assert!(g <= 1e-5, "{dev:?}: hybrid f32 merged vs unmerged gap {g:.3e} > 1e-5");
            }
            let st = safetensors::SafeTensors::open(out_dir.join("model.safetensors"), Device::Cpu).unwrap();
            assert_eq!(bits(&st.get("model.visual.patch_embed.weight").unwrap()), bits(&vis_bits));
            let rel = LlamaModel::load(&out_dir, dev).unwrap();
            let rb = logits_bits(&rel, &TOKENS);
            assert_eq!(rb, logits_bits(&m, &TOKENS));
            per_dev.push(rb);
            let _ = std::fs::remove_dir_all(&out_dir);
        }
        assert_eq!(per_dev[0], per_dev[1], "hybrid {dt:?}: GPU != CPU");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Write a `moe_synth::Synth` in official Hugging Face per-expert 2-D layout
/// (`model.layers.{i}.mlp.experts.{0..E}.{gate,up,down}_proj.weight`).
fn write_hf_moe_dir(s: &moe_synth::Synth, tag: &str) -> PathBuf {
    let dir = tmp_dir(tag);
    std::fs::write(dir.join("config.json"), moe_synth::config(&s.spec)).unwrap();
    let mut arrays: Vec<(String, Array)> = vec![];
    for (n, v, shape) in &s.t {
        let a = Array::from_slice(v, shape, Device::Cpu).unwrap().astype(s.spec.dtype);
        if let Some((pre, rest)) = n.split_once(".mlp.switch_mlp.") {
            let e_cnt = shape[0];
            for e in 0..e_cnt {
                let plane = a
                    .try_slice(0, e, e + 1)
                    .unwrap()
                    .try_reshape(&[shape[1], shape[2]])
                    .unwrap()
                    .try_contiguous()
                    .unwrap();
                arrays.push((format!("{pre}.mlp.experts.{e}.{rest}"), plane));
            }
        } else {
            arrays.push((n.clone(), a));
        }
    }
    let refs: Vec<(&str, &Array)> = arrays.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
    dir
}

#[test]
fn hf_per_expert_moe_load_peft_2d_adapter_round_trip_and_dense_moe_merge() {
    let mask = lora::completion_mask(4, TOKENS.len());
    for dt in [Dtype::F32, Dtype::BF16] {
        let spec = moe_synth::Spec {
            quant_experts: false,
            quant_attn: false,
            shared: true,
            norm_topk: true,
            experts: 4,
            k: 2,
            dtype: dt,
        };
        let syn = moe_synth::synth(spec, 515);
        let mlx_dir = moe_synth::write(&syn, &format!("merge-mlx-{dt:?}"));
        let hf_dir = write_hf_moe_dir(&syn, &format!("merge-hf-{dt:?}"));

        // 1. Official HF 2-D `mlp.experts.{0..E}.*` loads bit-identically to packed `switch_mlp.*`, GPU == CPU
        let m_mlx_g = LlamaModel::load(&mlx_dir, Device::Gpu).unwrap();
        let m_hf_g = LlamaModel::load(&hf_dir, Device::Gpu).unwrap();
        let m_hf_c = LlamaModel::load(&hf_dir, Device::Cpu).unwrap();
        assert!(m_hf_g.is_dense_float());
        let base_mlx = logits_bits(&m_mlx_g, &TOKENS);
        assert_eq!(logits_bits(&m_hf_g, &TOKENS), base_mlx, "{dt:?}: HF per-expert != mlx-lm switch_mlp");
        assert_eq!(logits_bits(&m_hf_c, &TOKENS), base_mlx, "{dt:?}: HF per-expert GPU != CPU");

        // 2. Train `attn+experts` LoRA + norms on HF dense MoE, test `save_peft` (2-D per-expert keys)
        //    vs `save` (3-D switch_mlp keys), then merge & export both HF 2-D and mlx-lm 3-D checkpoints!
        let lcfg = LoraConfig {
            r: 4,
            alpha: 8.0,
            target_modules: LoraConfig::parse_targets("attn+experts").unwrap(),
            seed: 77,
            ..LoraConfig::default()
        }
        .with_norms();

        let mut merged_per_dev = vec![];
        for (di, dev) in [Device::Gpu, Device::Cpu].into_iter().enumerate() {
            let mut m = LlamaModel::load(&hf_dir, dev).unwrap();
            m.adapter = Some(LoraAdapter::new(&m, lcfg.clone()).unwrap());
            let mut tr = LoraTrainer::new(&m, 8e-3, 0.0).unwrap();
            for _ in 0..4 {
                tr.step(&mut m, &TOKENS, &mask).unwrap();
            }
            let unmerged_f32 = logits_f32(&m, &TOKENS);
            let unmerged_bits = logits_bits(&m, &TOKENS);

            // Save as standard PEFT 2-D per-expert keys (`save_peft`) and 3-D (`save`)
            let peft_ad_dir = tmp_dir(&format!("moe-peft-ad-{dt:?}-{di}"));
            let mlx_ad_dir = tmp_dir(&format!("moe-mlx-ad-{dt:?}-{di}"));
            m.adapter.as_ref().unwrap().save_peft(&peft_ad_dir).unwrap();
            m.adapter.as_ref().unwrap().save(&mlx_ad_dir).unwrap();

            // Verify `save_peft` wrote 2-D `mlp.experts.{0..4}.*.lora_{A,B}.weight` tensors and NO `switch_mlp`
            let st_peft = safetensors::SafeTensors::open(peft_ad_dir.join("adapter_model.safetensors"), Device::Cpu).unwrap();
            assert!(st_peft.names().all(|n| !n.contains("switch_mlp")));
            for e in 0..4 {
                let ka = format!("base_model.model.model.layers.0.mlp.experts.{e}.gate_proj.lora_A.weight");
                let kb = format!("base_model.model.model.layers.0.mlp.experts.{e}.gate_proj.lora_B.weight");
                assert_eq!(st_peft.get(&ka).unwrap().shape(), &[4, moe_synth::D]);
                assert_eq!(st_peft.get(&kb).unwrap().shape(), &[moe_synth::I, 4]);
            }

            // Reload 2-D PEFT adapter into fresh model: logits and adapter arrays are bit-identical!
            let mut m_from_peft = LlamaModel::load(&hf_dir, dev).unwrap();
            LoraAdapter::load_into(&peft_ad_dir, &mut m_from_peft).unwrap();
            assert_eq!(logits_bits(&m_from_peft, &TOKENS), unmerged_bits, "{dt:?} {dev:?}: PEFT 2-D reload != trained");

            // Merge & export from HF `src_dir` -> writes 2-D `mlp.experts.{0..4}.*` safetensors!
            let out_hf = tmp_dir(&format!("moe-merged-hf-{dt:?}-{di}"));
            let ad = m_from_peft.adapter.clone().unwrap();
            save_merged_checkpoint(&mut m_from_peft, &ad, &hf_dir, &out_hf, None).unwrap();
            let st_out_hf = safetensors::SafeTensors::open(out_hf.join("model.safetensors"), Device::Cpu).unwrap();
            assert!(st_out_hf.names().any(|n| n == "model.layers.0.mlp.experts.3.down_proj.weight"));
            assert!(st_out_hf.names().all(|n| !n.contains("switch_mlp")));

            if dt == Dtype::F32 {
                let merged_f32 = logits_f32(&m_from_peft, &TOKENS);
                let g = row_gap(&merged_f32, &unmerged_f32, moe_synth::V);
                assert!(g <= 1e-5, "{dev:?}: MoE f32 merged vs unmerged gap {g:.3e} > 1e-5");
            }

            let rel_hf = LlamaModel::load(&out_hf, dev).unwrap();
            let mb = logits_bits(&rel_hf, &TOKENS);
            assert_eq!(mb, logits_bits(&m_from_peft, &TOKENS));

            // Merge & export from `mlx_dir` `src_dir` -> preserves packed 3-D `mlp.switch_mlp.*`, same logits!
            let mut m_mlx = LlamaModel::load(&mlx_dir, dev).unwrap();
            LoraAdapter::load_into(&peft_ad_dir, &mut m_mlx).unwrap();
            let out_mlx = tmp_dir(&format!("moe-merged-mlx-{dt:?}-{di}"));
            let ad_mlx = m_mlx.adapter.clone().unwrap();
            save_merged_checkpoint(&mut m_mlx, &ad_mlx, &mlx_dir, &out_mlx, None).unwrap();
            let st_out_mlx = safetensors::SafeTensors::open(out_mlx.join("model.safetensors"), Device::Cpu).unwrap();
            assert!(st_out_mlx.names().any(|n| n == "model.layers.0.mlp.switch_mlp.down_proj.weight"));
            let rel_mlx = LlamaModel::load(&out_mlx, dev).unwrap();
            assert_eq!(logits_bits(&rel_mlx, &TOKENS), mb);

            merged_per_dev.push(mb);
            for d in [peft_ad_dir, mlx_ad_dir, out_hf, out_mlx] {
                let _ = std::fs::remove_dir_all(&d);
            }
        }
        assert_eq!(merged_per_dev[0], merged_per_dev[1], "MoE {dt:?}: merged GPU != CPU");
        let _ = std::fs::remove_dir_all(&mlx_dir);
        let _ = std::fs::remove_dir_all(&hf_dir);
    }
}

#[test]
fn merge_and_hf_moe_refusals_are_fail_closed_and_preserve_model() {
    // 1. MLX 4-bit quantised model refused without mutating model
    let q_spec = moe_synth::Spec::qwen3(true);
    let q_dir = moe_synth::write(&moe_synth::synth(q_spec, 601), "refuse-q4");
    let mut q_m = LlamaModel::load(&q_dir, Device::Gpu).unwrap();
    assert!(!q_m.is_dense_float());
    assert_eq!(q_m.weight_kind_summary(), "MLX 4-bit");
    let q_before = logits_bits(&q_m, &TOKENS);
    let q_ad = LoraAdapter::new(&q_m, LoraConfig::default()).unwrap();
    assert!(matches!(q_ad.merge_into(&mut q_m, None), Err(Error::Unsupported(_))));
    let bad_out = tmp_dir("refuse-q4-out").join("must-not-exist");
    assert!(matches!(save_merged_safetensors(&mut q_m, &q_ad, &bad_out, None), Err(Error::Unsupported(_))));
    assert!(!bad_out.exists(), "failed save_merged_safetensors must not create out_dir");
    assert_eq!(logits_bits(&q_m, &TOKENS), q_before);
    let _ = std::fs::remove_dir_all(&q_dir);

    // 2. GGUF linear weight refused
    let dense_dir = tmp_dir("refuse-base");
    write_dense_checkpoint(&dense_dir, Dtype::BF16, false, false, 602);
    let mut dm = LlamaModel::load(&dense_dir, Device::Cpu).unwrap();
    let dm_ad = LoraAdapter::new(&dm, LoraConfig::default()).unwrap();
    assert!(matches!(dm_ad.merge_into(&mut dm, Some(Dtype::U32)), Err(Error::Unsupported(_))));
    assert!(matches!(LoraAdapter::merge_attached(&mut dm, None), Err(Error::InvalidArgument(_))));

    // Competing installed modules_to_save from a different adapter is refused
    let cfg_s = LoraConfig::default().with_norms().with_lm_head();
    let ad_s1 = LoraAdapter::new(&dm, cfg_s.clone()).unwrap();
    let s1_dir = tmp_dir("refuse-s1");
    ad_s1.save(&s1_dir).unwrap();
    LoraAdapter::load_into(&s1_dir, &mut dm).unwrap();
    let ad_plain = LoraAdapter::new(&dm, LoraConfig::default()).unwrap();
    assert!(matches!(ad_plain.merge_into(&mut dm, None), Err(Error::InvalidArgument(_))));
    LoraAdapter::detach_from(&mut dm).unwrap();

    // Residual steering attached is refused by save_merged_checkpoint before mutating model
    let steer_t = Array::from_slice(&[0.0f32; D], &[D], Device::Cpu).unwrap();
    dm.steer = Some(ResidualSteer::new(0, PositionTarget::Absolute(0), SteerOp::BlendTarget { target: steer_t, alpha: 0.5 }).unwrap());
    assert!(matches!(
        save_merged_checkpoint(&mut dm, &ad_plain, &dense_dir, tmp_dir("refuse-steer"), None),
        Err(Error::InvalidArgument(_))
    ));
    dm.steer = None;

    // Replace o_proj with a GGUF weight and verify `is_dense_float() == false` and `merge_into` refuses
    let gw = GgufWeight::from_blocks(
        &vec![0u8; D * (H * HD / 32) * GgufFormat::Q8_0.block_bytes()],
        GgufFormat::Q8_0,
        &[D, H * HD],
        Device::Cpu,
    )
    .unwrap();
    dm.layers[0].attn_mut().unwrap().o = Linear::Gguf { w: gw, bias: None };
    assert!(!dm.is_dense_float());
    assert_eq!(dm.weight_kind_summary(), "GGUF");
    assert!(matches!(ad_plain.merge_into(&mut dm, None), Err(Error::Unsupported(_))));

    // 3. MoE safetensors loader refusals: mixed switch_mlp + experts.0, extra experts.E, fused gate_up_proj
    let moe_text = format!(
        r#"{{"model_type":"qwen3_moe","hidden_size":{D},"num_hidden_layers":1,"num_attention_heads":{H},
        "num_key_value_heads":{HKV},"head_dim":{HD},"intermediate_size":{F},"moe_intermediate_size":{D},
        "num_experts":2,"num_experts_per_tok":1,"vocab_size":{V},"rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":true}}"#
    );
    let moe_cfg = Config::from_json(&json::parse(&moe_text).unwrap()).unwrap();
    let mk_base = || {
        let mut ma = HashMap::new();
        let mut put = |k: &str, sh: &[usize]| {
            let n: usize = sh.iter().product();
            ma.insert(k.to_string(), Array::from_slice(&vec![0.05f32; n], sh, Device::Cpu).unwrap());
        };
        put("model.embed_tokens.weight", &[V, D]);
        put("model.layers.0.self_attn.q_proj.weight", &[H * HD, D]);
        put("model.layers.0.self_attn.k_proj.weight", &[HKV * HD, D]);
        put("model.layers.0.self_attn.v_proj.weight", &[HKV * HD, D]);
        put("model.layers.0.self_attn.o_proj.weight", &[D, H * HD]);
        put("model.layers.0.self_attn.q_norm.weight", &[HD]);
        put("model.layers.0.self_attn.k_norm.weight", &[HD]);
        put("model.layers.0.mlp.gate.weight", &[2, D]);
        put("model.layers.0.input_layernorm.weight", &[D]);
        put("model.layers.0.post_attention_layernorm.weight", &[D]);
        put("model.norm.weight", &[D]);
        ma
    };
    // Ambiguous: both switch_mlp and experts.0
    let mut amb = mk_base();
    amb.insert("model.layers.0.mlp.switch_mlp.gate_proj.weight".into(), Array::from_slice(&vec![0.05f32; 2 * D * D], &[2, D, D], Device::Cpu).unwrap());
    amb.insert("model.layers.0.mlp.experts.0.gate_proj.weight".into(), Array::from_slice(&vec![0.05f32; D * D], &[D, D], Device::Cpu).unwrap());
    assert!(matches!(LlamaModel::from_weights(moe_cfg.clone(), &Weights::from_arrays(amb), Device::Cpu), Err(Error::Format(_))));

    // Fused transformers v5 experts.gate_up_proj: incomplete without down_proj is refused; complete loads
    let mut v5 = mk_base();
    v5.insert("model.layers.0.mlp.experts.gate_up_proj".into(), Array::from_slice(&vec![0.05f32; 2 * 2 * D * D], &[2, 2 * D, D], Device::Cpu).unwrap());
    assert!(matches!(LlamaModel::from_weights(moe_cfg.clone(), &Weights::from_arrays(v5.clone()), Device::Cpu), Err(Error::Format(_))));
    v5.insert("model.layers.0.mlp.experts.down_proj".into(), Array::from_slice(&vec![0.05f32; 2 * D * D], &[2, D, D], Device::Cpu).unwrap());
    assert!(LlamaModel::from_weights(moe_cfg.clone(), &Weights::from_arrays(v5), Device::Cpu).is_ok());

    // Extra expert `experts.2` when `num_experts == 2`
    let mut extra = mk_base();
    for e in 0..=2 {
        for p in ["gate_proj", "up_proj", "down_proj"] {
            extra.insert(format!("model.layers.0.mlp.experts.{e}.{p}.weight"), Array::from_slice(&vec![0.05f32; D * D], &[D, D], Device::Cpu).unwrap());
        }
    }
    assert!(matches!(LlamaModel::from_weights(moe_cfg.clone(), &Weights::from_arrays(extra), Device::Cpu), Err(Error::Format(_))));

    // Partial PEFT per-expert target (`experts.0.gate_proj` without `experts.1.gate_proj`) refused
    let mut ok_moe = mk_base();
    for e in 0..2 {
        for p in ["gate_proj", "up_proj", "down_proj"] {
            ok_moe.insert(format!("model.layers.0.mlp.experts.{e}.{p}.weight"), Array::from_slice(&vec![0.05f32; D * D], &[D, D], Device::Cpu).unwrap());
        }
    }
    let moe_m = LlamaModel::from_weights(moe_cfg, &Weights::from_arrays(ok_moe), Device::Cpu).unwrap();
    let partial_cfg = LoraConfig {
        target_modules: lora::Targets::Modules(vec!["mlp.experts.0.gate_proj".into()]),
        ..LoraConfig::default()
    };
    assert!(matches!(LoraAdapter::new(&moe_m, partial_cfg), Err(Error::Unsupported(_))));

    // Review regression #1 & #3: PEFT first-match-wins when per-expert rank/alpha patterns precede
    // a broader leaf key ("gate_proj"), AND `save_peft` on `Targets::AllLinear` + anchored/dedup
    // patterns writes clean explicit `mlp.experts.{e}.*` paths (never bare `"all-linear"` or
    // duplicate JSON keys) and reloads with the exact first-match scale (32.0 / 8 = 4.0, not 1.0)!
    let peft_order_cfg = LoraConfig {
        r: 4,
        alpha: 8.0,
        target_modules: lora::Targets::AllLinear,
        rank_pattern: vec![
            ("mlp.experts.0.gate_proj".into(), 8),
            ("mlp.experts.1.gate_proj".into(), 8),
            ("gate_proj".into(), 2),
        ],
        alpha_pattern: vec![
            ("mlp.experts.0.gate_proj".into(), 32.0),
            ("mlp.experts.1.gate_proj".into(), 32.0),
            ("gate_proj".into(), 8.0),
        ],
        ..LoraConfig::default()
    };
    let ad_order = LoraAdapter::new(&moe_m, peft_order_cfg).unwrap();
    let g_layer = ad_order.get(0, Module::Gate).unwrap();
    assert_eq!((g_layer.rank(), g_layer.scale), (8, 4.0), "first-match per-expert pattern must beat trailing leaf key");

    let dedup_cfg = LoraConfig {
        r: 4,
        alpha: 8.0,
        target_modules: lora::Targets::AllLinear,
        rank_pattern: vec![
            ("^model.layers.0.mlp.switch_mlp.up_proj".into(), 6),
            ("mlp.switch_mlp.gate_proj".into(), 8),
            ("switch_mlp.gate_proj".into(), 2),
        ],
        ..LoraConfig::default()
    };
    let ad_dedup = LoraAdapter::new(&moe_m, dedup_cfg).unwrap();
    let peft_dedup_dir = tmp_dir("peft-dedup");
    ad_dedup.save_peft(&peft_dedup_dir).unwrap();
    let cfg_json = json::parse_bytes(&std::fs::read(peft_dedup_dir.join("adapter_config.json")).unwrap()).unwrap();
    let tm = cfg_json.get("target_modules").unwrap().as_array().unwrap();
    assert!(tm.iter().all(|v| !v.as_str().unwrap().contains("switch_mlp")), "AllLinear save_peft must expand to explicit expert paths");
    assert!(tm.iter().any(|v| v.as_str() == Some("model.layers.0.mlp.experts.1.gate_proj")));
    let reloaded_dedup = LoraAdapter::load(&peft_dedup_dir, &moe_m).unwrap();
    assert_eq!(reloaded_dedup.get(0, Module::Gate).unwrap().rank(), 8);
    assert_eq!(reloaded_dedup.get(0, Module::Up).unwrap().rank(), 6);

    // Review regression #2: `save_merged_checkpoint` / `save_merged_safetensors` must fail preflight
    // BEFORE mutating `model` or clearing `model.adapter` when `out_dir` holds an unwritten tensor!
    let dirty_out = tmp_dir("dirty-out");
    let stray = Array::from_slice(&[1.0f32, 2.0], &[2], Device::Cpu).unwrap();
    safetensors::save(dirty_out.join("model.safetensors"), &[("mtp.extra.weight", &stray)], &[("format", "pt")]).unwrap();
    let mut clean_m = LlamaModel::load(&dense_dir, Device::Cpu).unwrap();
    let mut nz_ad = LoraAdapter::new(&clean_m, LoraConfig { r: 2, alpha: 4.0, ..LoraConfig::all_linear() }).unwrap();
    // Make B non-zero so any premature in-place merge would visibly change `clean_m`'s weights!
    let mut params = nz_ad.params();
    for p in &mut params {
        *p = Array::from_slice(&vec![0.25f32; p.size()], p.shape(), Device::Cpu).unwrap();
    }
    nz_ad.set_params(params).unwrap();
    clean_m.adapter = Some(nz_ad.clone());
    let adapted_before = logits_bits(&clean_m, &TOKENS);
    assert!(matches!(
        save_merged_checkpoint(&mut clean_m, &nz_ad, &dense_dir, &dirty_out, None),
        Err(Error::Unsupported(_))
    ));
    assert!(clean_m.adapter.is_some(), "failed save_merged_checkpoint must leave model.adapter attached");
    assert_eq!(logits_bits(&clean_m, &TOKENS), adapted_before, "failed save_merged_checkpoint must not mutate model");
    assert!(matches!(
        save_merged_safetensors(&mut clean_m, &nz_ad, &dirty_out, None),
        Err(Error::Unsupported(_))
    ));
    assert!(clean_m.adapter.is_some(), "failed save_merged_safetensors must leave model.adapter attached");
    assert_eq!(logits_bits(&clean_m, &TOKENS), adapted_before, "failed save_merged_safetensors must not mutate model");

    for d in [dense_dir, s1_dir, peft_dedup_dir, dirty_out] {
        let _ = std::fs::remove_dir_all(&d);
    }
}

#[test]
fn unified_rustmlx_cli_subcommands_round_trip() {
    use std::process::Command;
    let bin = env!("CARGO_BIN_EXE_rustmlx");

    let help = Command::new(bin).arg("--help").output().unwrap();
    assert!(help.status.success());
    let help_txt = String::from_utf8_lossy(&help.stdout);
    for sub in [
        "generate",
        "lora-train",
        "lora-merge",
        "full-train",
        "quantize",
        "eval-ppl",
        "long-context",
        "steer",
        "device-info",
        "bench-decode",
        "bench-prefill",
        "bench-long",
    ] {
        assert!(help_txt.contains(sub), "missing {sub} in --help");
        let sub_h = Command::new(bin).args([sub, "--help"]).output().unwrap();
        assert!(sub_h.status.success(), "{sub} --help exited non-zero: {:?}", sub_h.status);
        let sub_out = String::from_utf8_lossy(&sub_h.stdout);
        assert!(sub_out.contains("usage:"), "{sub} --help missing usage: {sub_out}");
    }
    let gen_help = Command::new(bin).args(["help", "generate"]).output().unwrap();
    assert!(gen_help.status.success() && String::from_utf8_lossy(&gen_help.stdout).contains("--kv-quant"));

    let ver = Command::new(bin).arg("--version").output().unwrap();
    assert!(ver.status.success());
    assert!(String::from_utf8_lossy(&ver.stdout).starts_with("rustmlx "));

    let info = Command::new(bin).arg("device-info").output().unwrap();
    assert!(info.status.success());
    assert!(String::from_utf8_lossy(&info.stdout).contains("DeviceInfo"));

    // End-to-end `rustmlx lora-merge` CLI subcommand on a synthetic BF16 model + saved adapter
    let base_dir = tmp_dir("cli-base");
    let ad_dir = tmp_dir("cli-ad");
    let out_dir = tmp_dir("cli-out");
    write_dense_checkpoint(&base_dir, Dtype::BF16, true, false, 707);
    let mut m = LlamaModel::load(&base_dir, Device::Gpu).unwrap();
    let ad = LoraAdapter::new(&m, LoraConfig { r: 2, alpha: 4.0, ..LoraConfig::all_linear() }).unwrap();
    ad.save(&ad_dir).unwrap();
    let before = logits_bits(&m, &TOKENS);

    let merge = Command::new(bin)
        .args(["lora-merge", "--base"])
        .arg(&base_dir)
        .arg("--adapter")
        .arg(&ad_dir)
        .arg("--out")
        .arg(&out_dir)
        .output()
        .unwrap();
    assert!(merge.status.success(), "stderr: {}", String::from_utf8_lossy(&merge.stderr));
    let m_out = LlamaModel::load(&out_dir, Device::Gpu).unwrap();
    assert_eq!(logits_bits(&m_out, &TOKENS), before);
    let _ = &mut m;
    for d in [base_dir, ad_dir, out_dir] {
        let _ = std::fs::remove_dir_all(&d);
    }
}
