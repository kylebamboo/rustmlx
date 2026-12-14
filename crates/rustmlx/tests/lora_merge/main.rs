#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Ordinary non-quantised LoRA (`F32` / `BF16` / `F16` safetensors), deterministic `merge_into` /
//! `merge_attached`, standalone merged Hugging Face checkpoint export (`save_merged_checkpoint`,
//! `save_merged_safetensors`), official Hugging Face per-expert 2-D dense MoE safetensors
//! (`mlp.experts.{0..E}.*`), and PEFT 2-D per-expert MoE adapter interop (`LoraAdapter::save_peft`)
//! (docs/FP_CONTRACT_LORA_MERGE.md).

#[path = "../support/moe_synth.rs"]
pub(crate) mod moe_synth;

use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::lora::{
    self, LoraAdapter, LoraConfig, LoraTrainer, Module, parse_merge_dtype, save_merged_checkpoint,
};
use rustmlx::nn::{Linear, LlamaModel, Projections};
use rustmlx::{Array, BinaryOp, Device, Error, safetensors};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) const V: usize = 64;
pub(crate) const L: usize = 2;
pub(crate) const D: usize = 32;
pub(crate) const H: usize = 4;
pub(crate) const HKV: usize = 2;
pub(crate) const HD: usize = 8;
pub(crate) const F: usize = 64;
pub(crate) const TOKENS: [u32; 12] = [3, 17, 63, 0, 42, 11, 7, 51, 1, 29, 8, 19];

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

pub(crate) fn tmp_dir(tag: &str) -> PathBuf {
    let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("rustmlx-lora-merge-{tag}-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

pub(crate) fn bits(a: &Array) -> Vec<u32> {
    a.to_bits().unwrap()
}

pub(crate) fn logits_f32(m: &LlamaModel, toks: &[u32]) -> Vec<f32> {
    let cfg = rustmlx::kvcache::KvCacheConfig {
        store_dtype: Some(m.activation_dtype()),
        ..Default::default()
    };
    m.forward(toks, &mut m.new_cache_with(cfg).unwrap(), false).unwrap().to_vec().unwrap()
}

pub(crate) fn logits_bits(m: &LlamaModel, toks: &[u32]) -> Vec<u32> {
    let cfg = rustmlx::kvcache::KvCacheConfig {
        store_dtype: Some(m.activation_dtype()),
        ..Default::default()
    };
    bits(&m.forward(toks, &mut m.new_cache_with(cfg).unwrap(), false).unwrap())
}

pub(crate) fn row_gap(a: &[f32], b: &[f32], cols: usize) -> f64 {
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

pub(crate) fn write_dense_checkpoint(dir: &Path, dt: Dtype, tied: bool, qkv_bias: bool, seed: u64) {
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

mod moe_and_cli;
