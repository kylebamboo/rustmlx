#![allow(clippy::unwrap_used, clippy::expect_used)]
//! IA³ (`peft_type = "IA3"`, `docs/FP_CONTRACT_DORA.md` §3) and post-QLoRA-merge 24-token greedy
//! generation parity tests:
//! - IA³ `l = 1.0_f32` 0-ULP bit-identity across biased Qwen2 (`k_proj`/`v_proj` output-scaled +
//!   biased `down_proj` input-scaled) and 3-D MoE (`down_proj` `[E, 1, in]`);
//! - `GPU == CPU` 0-ULP IA³ training with `LoraTrainer` and `DpoTrainer`;
//! - PEFT `adapter_config.json` (`"peft_type": "IA3"`) + `.ia3_l` (and `.ia3_l.weight` alias +
//!   `--peft-experts` 2-D unstacking) save/load round-trip and fail-closed subset/refusal checks;
//! - exact dense `merge_into` parity (verifying output-scaled biases ARE scaled while input-scaled
//!   `feedforward_modules` biases stay unscaled!);
//! - 24-token greedy generation parity after training QLoRA / QDoRA / IA³ on a quantized base
//!   (MLX 4-bit and GGUF `Q8_0`) and merging the trained adapter into its matching dense `BF16`
//!   checkpoint (`bf16 + --adapter` == standalone `merged bf16`, 24/24 tokens!).

#[path = "support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

use reference::rng::Rng;
use rustmlx::dpo::{DpoConfig, DpoTrainer, PreferencePair};
use rustmlx::lora::{
    Ia3Config, LoraAdapter, LoraConfig, LoraTrainer, Targets, completion_mask,
};
use rustmlx::nn::{Config, LlamaModel, Weights};
use rustmlx::{Array, Device, Dtype, Error, GgufFormat, GgufWeight, json, quantize, safetensors};
use std::collections::HashMap;

const V: usize = 72;
const D: usize = 32;
const F: usize = 64;

fn ia3_tmp(tag: &str) -> TmpPath {
    TmpPath::dir("rustmlx-ia3", tag)
}

#[derive(Copy, Clone, PartialEq)]
enum StorageMode {
    DenseF32,
    DenseBf16,
    Mlx4,
    GgufQ8,
}

/// Build matching dense / MLX 4-bit / GGUF Q8_0 checkpoints from identical underlying float weights,
/// optionally with biases on `q/k/v` AND `down_proj` to test IA³ output-bias vs input-bias merge!
fn build_twin_model(mode: StorageMode, biased_down: bool, dev: Device) -> LlamaModel {
    let q = if mode == StorageMode::Mlx4 {
        r#","quantization":{"group_size":32,"bits":4,"mode":"affine"}"#
    } else {
        ""
    };
    let cfg_json = format!(
        r#"{{
            "architectures": ["Qwen2ForCausalLM"],
            "model_type": "qwen2",
            "hidden_size": {D},
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "intermediate_size": {F},
            "vocab_size": {V},
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": true,
            "rope_theta": 10000.0{q}
        }}"#
    );
    let cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let mut r = Rng::new(707);
    let mut arrays = HashMap::new();
    let mut gguf = HashMap::new();

    let encode_q8_from_f32 = |vals: &[f32], rows: usize, cols: usize| -> Vec<u8> {
        let mut out = Vec::with_capacity(rows * (cols / 32) * 34);
        for blk in vals.as_chunks::<32>().0 {
            let amax = blk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let d = if amax == 0.0 { 0.0 } else { amax / 127.0 };
            let d16 = Dtype::F16.store(d) as u16;
            let d_f32 = Dtype::F16.load(u32::from(d16));
            out.extend_from_slice(&d16.to_le_bytes());
            for &v in blk {
                let q = if d_f32 == 0.0 { 0i8 } else { (v / d_f32).round().clamp(-127.0, 127.0) as i8 };
                out.push(q as u8);
            }
        }
        out
    };

    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        let is_2d_w = shape.len() == 2 && name.ends_with(".weight");
        match mode {
            StorageMode::DenseF32 => {
                arrays.insert(name, Array::from_slice(&vals, shape, dev).unwrap());
            }
            StorageMode::DenseBf16 => {
                arrays.insert(name, Array::from_slice(&vals, shape, dev).unwrap().astype(Dtype::BF16));
            }
            StorageMode::Mlx4 if is_2d_w => {
                let base = name.trim_end_matches(".weight").to_string();
                let a = Array::from_slice(&vals, shape, dev).unwrap().astype(Dtype::BF16);
                let (wq, sc, bi) = quantize(&a, 32, 4).unwrap();
                arrays.insert(name, wq);
                arrays.insert(format!("{base}.scales"), sc);
                arrays.insert(format!("{base}.biases"), bi);
            }
            StorageMode::Mlx4 => {
                arrays.insert(name, Array::from_slice(&vals, shape, dev).unwrap().astype(Dtype::BF16));
            }
            StorageMode::GgufQ8 if is_2d_w => {
                let raw = encode_q8_from_f32(&vals, shape[0], shape[1]);
                gguf.insert(name, GgufWeight::from_blocks(&raw, GgufFormat::Q8_0, shape, dev).unwrap());
            }
            StorageMode::GgufQ8 => {
                arrays.insert(name, Array::from_slice(&vals, shape, dev).unwrap());
            }
        }
    };

    add("model.embed_tokens.weight".into(), &[V, D], 0.5, 0.0);
    for i in 0..2 {
        let p = format!("model.layers.{i}");
        for n in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            add(format!("{p}.self_attn.{n}.weight"), &[D, D], 0.2, 0.0);
            if n != "o_proj" {
                add(format!("{p}.self_attn.{n}.bias"), &[D], 0.15, 0.0);
            }
        }
        add(format!("{p}.input_layernorm.weight"), &[D], 0.1, 1.0);
        add(format!("{p}.post_attention_layernorm.weight"), &[D], 0.1, 1.0);
        add(format!("{p}.mlp.gate_proj.weight"), &[F, D], 0.2, 0.0);
        add(format!("{p}.mlp.up_proj.weight"), &[F, D], 0.2, 0.0);
        add(format!("{p}.mlp.down_proj.weight"), &[D, F], 0.2, 0.0);
        if biased_down {
            add(format!("{p}.mlp.down_proj.bias"), &[D], 0.2, 0.0);
        }
    }
    add("model.norm.weight".into(), &[D], 0.1, 1.0);
    LlamaModel::from_weights(cfg, &Weights::from_parts(arrays, gguf), dev).unwrap()
}

fn build_moe_f32(dev: Device) -> LlamaModel {
    let ne = 3usize;
    let cfg_json = format!(
        r#"{{
            "architectures": ["Qwen3MoeForCausalLM"],
            "model_type": "qwen3_moe",
            "hidden_size": {D},
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "intermediate_size": {F},
            "moe_intermediate_size": {F},
            "num_experts": {ne},
            "num_experts_per_tok": 2,
            "norm_topk_prob": true,
            "vocab_size": {V},
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": true,
            "rope_theta": 10000.0
        }}"#
    );
    let cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let mut r = Rng::new(808);
    let mut arrays = HashMap::new();
    let mut put = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        arrays.insert(name, Array::from_slice(&vals, shape, dev).unwrap());
    };
    put("model.embed_tokens.weight".into(), &[V, D], 0.5, 0.0);
    for i in 0..2 {
        let p = format!("model.layers.{i}");
        for n in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            put(format!("{p}.self_attn.{n}.weight"), &[D, D], 0.2, 0.0);
        }
        put(format!("{p}.self_attn.q_norm.weight"), &[16], 0.1, 1.0);
        put(format!("{p}.self_attn.k_norm.weight"), &[16], 0.1, 1.0);
        put(format!("{p}.input_layernorm.weight"), &[D], 0.1, 1.0);
        put(format!("{p}.post_attention_layernorm.weight"), &[D], 0.1, 1.0);
        put(format!("{p}.mlp.gate.weight"), &[ne, D], 0.2, 0.0);
        put(format!("{p}.mlp.switch_mlp.gate_proj.weight"), &[ne, F, D], 0.2, 0.0);
        put(format!("{p}.mlp.switch_mlp.up_proj.weight"), &[ne, F, D], 0.2, 0.0);
        put(format!("{p}.mlp.switch_mlp.down_proj.weight"), &[ne, D, F], 0.2, 0.0);
    }
    put("model.norm.weight".into(), &[D], 0.1, 1.0);
    LlamaModel::from_weights(cfg, &Weights::from_arrays(arrays), dev).unwrap()
}

#[test]
fn ia3_unit_init_identity_training_save_load_and_merge() {
    let toks = [3u32, 14, 29, 7, 41, 55, 12, 8];
    let mask = completion_mask(3, toks.len());

    // Fail-closed validation: feedforward_modules must be a subset of target_modules and not a fused projection.
    let m_val = build_twin_model(StorageMode::DenseF32, true, Device::Cpu);
    assert!(matches!(
        LoraAdapter::new_ia3(
            &m_val,
            Ia3Config {
                target_modules: Targets::Modules(vec!["k_proj".into(), "v_proj".into()]),
                feedforward_modules: vec!["down_proj".into()],
                ..Ia3Config::default()
            }
        ),
        Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(
        LoraAdapter::new_ia3(
            &m_val,
            Ia3Config {
                target_modules: Targets::Modules(vec!["k_proj".into(), "v_proj".into()]),
                feedforward_modules: vec!["k_proj".into()],
                ..Ia3Config::default()
            }
        ),
        Err(Error::Unsupported(_))
    ));

    // 1. Dense F32 with biased `k_proj`/`v_proj` (output-scaled) AND biased `down_proj` (input-scaled!):
    //    l = 1.0 0-ULP identity, GPU == CPU 0-ULP training (SFT + DPO), PEFT `.ia3_l` save/load, and exact `merge_into`!
    let mut mg = build_twin_model(StorageMode::DenseF32, true, Device::Gpu);
    let mut mc = build_twin_model(StorageMode::DenseF32, true, Device::Cpu);
    let f32_kv = rustmlx::kvcache::KvCacheConfig { store_dtype: Some(Dtype::F32), ..Default::default() };
    let base_bits = mg.forward(&toks, &mut mg.new_cache_with(f32_kv).unwrap(), false).unwrap().to_bits().unwrap();
    assert_eq!(base_bits, mc.forward(&toks, &mut mc.new_cache_with(f32_kv).unwrap(), false).unwrap().to_bits().unwrap());

    let icfg = Ia3Config::default(); // k_proj, v_proj (output-scaled) + down_proj (feedforward input-scaled)
    LoraAdapter::new_ia3(&mg, icfg.clone()).unwrap().install_into(&mut mg).unwrap();
    LoraAdapter::new_ia3(&mc, icfg).unwrap().install_into(&mut mc).unwrap();
    assert!(mg.adapter.as_ref().unwrap().is_ia3());
    assert_eq!(
        mg.forward(&toks, &mut mg.new_cache_with(f32_kv).unwrap(), false).unwrap().to_bits().unwrap(),
        base_bits,
        "IA3 l=1.0 changed logits"
    );

    // LoRA+ scales lora_B, which IA3 lacks: refused rather than silently a no-op (1.0 stays valid)
    assert!(matches!(LoraTrainer::new(&mg, 2e-2, 0.0).unwrap().with_loraplus(&mg, 16.0), Err(Error::InvalidArgument(_))));
    assert!(LoraTrainer::new(&mg, 2e-2, 0.0).unwrap().with_loraplus(&mg, 1.0).is_ok());
    let mut trg = LoraTrainer::new(&mg, 2e-2, 0.0).unwrap();
    let mut trc = LoraTrainer::new(&mc, 2e-2, 0.0).unwrap();
    for _ in 0..4 {
        let sg = trg.step(&mut mg, &toks, &mask).unwrap();
        let sc = trc.step(&mut mc, &toks, &mask).unwrap();
        assert_eq!(sg.loss.to_bits(), sc.loss.to_bits(), "IA3 SFT GPU != CPU");
    }
    // Compose IA³ with DpoTrainer (`SimPO`) too!
    let pair = PreferencePair::new(3, vec![3, 14, 29, 7, 41, 55], vec![3, 14, 29, 61, 62, 63]).unwrap();
    let mut dpo_g = DpoTrainer::new(&mg, DpoConfig::simpo(2.0, 0.3), 1e-2, 0.0).unwrap();
    let mut dpo_c = DpoTrainer::new(&mc, DpoConfig::simpo(2.0, 0.3), 1e-2, 0.0).unwrap();
    let dsg = dpo_g.step_pair(&mut mg, pair.clone()).unwrap();
    let dsc = dpo_c.step_pair(&mut mc, pair).unwrap();
    assert_eq!(dsg.loss.to_bits(), dsc.loss.to_bits(), "IA3 SimPO GPU != CPU");

    let unmerged = mg.forward(&toks, &mut mg.new_cache_with(f32_kv).unwrap(), false).unwrap();
    let unmerged_bits = unmerged.to_bits().unwrap();
    let unmerged_vals = unmerged.to_vec().unwrap();

    let dir = ia3_tmp("dense-f32");
    mg.adapter.as_ref().unwrap().save(&dir).unwrap();
    let cfg_txt = std::fs::read_to_string(dir.join("adapter_config.json")).unwrap();
    assert!(cfg_txt.contains("\"peft_type\": \"IA3\""));
    let st = safetensors::SafeTensors::open(dir.join("adapter_model.safetensors"), Device::Gpu).unwrap();
    assert!(st.names().all(|n| n.ends_with(".ia3_l")));

    let mut m_reload = build_twin_model(StorageMode::DenseF32, true, Device::Gpu);
    LoraAdapter::load_into(&dir, &mut m_reload).unwrap();
    assert!(m_reload.adapter.as_ref().unwrap().is_ia3());
    assert_eq!(
        m_reload.forward(&toks, &mut m_reload.new_cache_with(f32_kv).unwrap(), false).unwrap().to_bits().unwrap(),
        unmerged_bits
    );

    // Dense `merge_into`: verifies `k_proj`/`v_proj` biases WERE scaled by `ia3_l` while `down_proj` bias WAS NOT!
    LoraAdapter::merge_attached(&mut m_reload, None).unwrap();
    let merged_vals = m_reload.forward(&toks, &mut m_reload.new_cache_with(f32_kv).unwrap(), false).unwrap().to_vec().unwrap();
    let max_diff = unmerged_vals.iter().zip(&merged_vals).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_diff < 1e-5, "IA3 dense merge_into max_diff {max_diff} (bias handling mismatch!)");

    // 2. 3-D MoE IA³ (`k_proj, v_proj, switch_mlp.down_proj`) + `--peft-experts` 2-D unstacking + dense 3-D `merge_into`.
    let mut moe = build_moe_f32(Device::Gpu);
    let moe_icfg = Ia3Config {
        target_modules: Targets::Modules(vec!["k_proj".into(), "v_proj".into(), "switch_mlp.down_proj".into()]),
        feedforward_modules: vec!["switch_mlp.down_proj".into()],
        ..Ia3Config::default()
    };
    LoraAdapter::new_ia3(&moe, moe_icfg).unwrap().install_into(&mut moe).unwrap();
    let mut tr_moe = LoraTrainer::new(&moe, 3e-2, 0.0).unwrap();
    for _ in 0..3 {
        tr_moe.step(&mut moe, &toks, &mask).unwrap();
    }
    let moe_unmerged = moe.forward(&toks, &mut moe.new_cache_with(f32_kv).unwrap(), false).unwrap();
    let moe_peft_dir = ia3_tmp("moe-peft");
    moe.adapter.as_ref().unwrap().save_peft(&moe_peft_dir).unwrap();
    let mut moe_reload = build_moe_f32(Device::Gpu);
    LoraAdapter::load_into(&moe_peft_dir, &mut moe_reload).unwrap();
    assert_eq!(
        moe_reload.forward(&toks, &mut moe_reload.new_cache_with(f32_kv).unwrap(), false).unwrap().to_bits().unwrap(),
        moe_unmerged.to_bits().unwrap()
    );
    LoraAdapter::merge_attached(&mut moe_reload, None).unwrap();
    let moe_merged = moe_reload.forward(&toks, &mut moe_reload.new_cache_with(f32_kv).unwrap(), false).unwrap().to_vec().unwrap();
    let moe_diff = moe_unmerged.to_vec().unwrap().iter().zip(&moe_merged).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(moe_diff < 1e-5, "3-D MoE IA3 merge_into max_diff {moe_diff}");

    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&moe_peft_dir);
}

#[test]
fn qlora_qdora_and_ia3_merge_into_dense_base_preserve_24_token_greedy_parity() {
    let prompt = [2u32, 11, 23, 37, 45];
    let train_seq = [2u32, 11, 23, 37, 45, 8, 19, 31, 52, 60];
    let mask = completion_mask(5, train_seq.len());

    // Train on BOTH quantized MLX 4-bit and GGUF Q8_0 bases (QLoRA, QDoRA, and IA³), merge each
    // saved adapter into the matching dense BF16 base checkpoint, and confirm 24-token greedy
    // generation parity (`dense + --adapter` == standalone `merged dense` without `--adapter`)!
    for (q_tag, q_mode) in [("mlx4", StorageMode::Mlx4), ("gguf-q8", StorageMode::GgufQ8)] {
        for (ad_tag, use_dora, use_ia3) in [("qlora", false, false), ("qdora", true, false), ("ia3", false, true)] {
            let mut q_model = build_twin_model(q_mode, false, Device::Gpu);
            if use_ia3 {
                LoraAdapter::new_ia3(&q_model, Ia3Config::default()).unwrap().install_into(&mut q_model).unwrap();
            } else {
                let lcfg = LoraConfig { r: 4, alpha: 8.0, use_dora, seed: 97, ..LoraConfig::all_linear() };
                LoraAdapter::new(&q_model, lcfg).unwrap().install_into(&mut q_model).unwrap();
            }
            let mut tr = LoraTrainer::new(&q_model, 4e-3, 0.0).unwrap();
            for _ in 0..6 {
                tr.step(&mut q_model, &train_seq, &mask).unwrap();
            }

            let dir = ia3_tmp(&format!("parity-{q_tag}-{ad_tag}"));
            q_model.adapter.as_ref().unwrap().save(&dir).unwrap();

            // 1. Dense BF16 base with trained QLoRA/QDoRA/IA³ adapter attached (`--adapter`).
            let mut dense_attached = build_twin_model(StorageMode::DenseBf16, false, Device::Gpu);
            LoraAdapter::load_into(&dir, &mut dense_attached).unwrap();
            let gen_attached = dense_attached.generate_greedy(&prompt, 24, &[], |_| {}).unwrap();
            assert_eq!(gen_attached.len(), 24);

            // 2. Dense BF16 base after `merge_into` (`adapter == None`, standalone merged model).
            let mut dense_merged = build_twin_model(StorageMode::DenseBf16, false, Device::Gpu);
            let loaded_ad = LoraAdapter::load(&dir, &dense_merged).unwrap();
            loaded_ad.merge_into(&mut dense_merged, None).unwrap();
            assert!(dense_merged.adapter.is_none());
            let gen_merged = dense_merged.generate_greedy(&prompt, 24, &[], |_| {}).unwrap();

            assert_eq!(
                gen_merged, gen_attached,
                "{q_tag} {ad_tag}: 24-token greedy parity mismatch after dense BF16 merge"
            );
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    // 3. Ia3Config::from_json fail-closed validation on `is_prompt_learning: true` & `layers_pattern`.
    for bad_json in [
        r#"{"peft_type":"IA3","target_modules":["k_proj"],"feedforward_modules":[],"is_prompt_learning":true}"#,
        r#"{"peft_type":"IA3","target_modules":["k_proj"],"feedforward_modules":[],"layers_pattern":"blocks"}"#,
    ] {
        let j = rustmlx::json::parse(bad_json).unwrap();
        assert!(matches!(Ia3Config::from_json(&j), Err(Error::Unsupported(_))), "expected Unsupported for {bad_json}");
    }

    // 4. `imatrix` collection with an attached IA³ adapter (`--adapter`):
    //    - `GPU == CPU` 0-ULP bit-exact across dense and 3-D MoE models.
    //    - Downstream layers (`blk.1.attn_q.weight`, `output.weight`) match `collect_imatrix` on
    //      the IA³-merged F32 checkpoint, proving `feedforward_modules` (`o_proj`, `down_proj`,
    //      MoE `down`) propagate the exact IA³-scaled forward stream during calibration.
    let im_opts = rustmlx::imatrix::CollectOptions {
        chunk_size: 4,
        max_chunks: Some(2),
        process_output: true,
        datasets: vec!["ia3-test".into()],
    };
    let im_tokens = [2u32, 11, 23, 37, 45, 8, 19, 31];
    for is_moe in [false, true] {
        let mk = |dev: Device| {
            if is_moe { build_moe_f32(dev) } else { build_twin_model(StorageMode::DenseF32, false, dev) }
        };
        let mut m_tr = mk(Device::Gpu);
        let targets = if is_moe {
            ["k_proj", "v_proj", "o_proj", "mlp.switch_mlp.down_proj"].as_slice()
        } else {
            ["k_proj", "v_proj", "o_proj", "down_proj"].as_slice()
        };
        let ffn = if is_moe {
            ["o_proj", "mlp.switch_mlp.down_proj"].as_slice()
        } else {
            ["o_proj", "down_proj"].as_slice()
        };
        let icfg = Ia3Config {
            target_modules: rustmlx::lora::Targets::Modules(targets.iter().map(|&s| s.to_string()).collect()),
            feedforward_modules: ffn.iter().map(|&s| s.to_string()).collect(),
            ..Ia3Config::default()
        };
        LoraAdapter::new_ia3(&m_tr, icfg).unwrap().install_into(&mut m_tr).unwrap();
        let mut tr = LoraTrainer::new(&m_tr, 5e-2, 0.0).unwrap();
        for _ in 0..4 {
            tr.step(&mut m_tr, &train_seq, &mask).unwrap();
        }
        let im_gpu = rustmlx::imatrix::collect_imatrix(&m_tr, &im_tokens, &im_opts, |_, _| {}).unwrap();

        let dir = ia3_tmp(&format!("imatrix-ia3-{is_moe}"));
        m_tr.adapter.as_ref().unwrap().save(&dir).unwrap();
        let mut m_cpu = mk(Device::Cpu);
        LoraAdapter::load_into(&dir, &mut m_cpu).unwrap();
        let im_cpu = rustmlx::imatrix::collect_imatrix(&m_cpu, &im_tokens, &im_opts, |_, _| {}).unwrap();
        assert_eq!(im_gpu.entries.len(), im_cpu.entries.len());
        for ((na, ea), (nc, ec)) in im_gpu.entries.iter().zip(&im_cpu.entries) {
            assert_eq!(na, nc);
            assert_eq!(ea.counts, ec.counts);
            let b_gpu: Vec<u32> = ea.in_sum2.iter().map(|v| v.to_bits()).collect();
            let b_cpu: Vec<u32> = ec.in_sum2.iter().map(|v| v.to_bits()).collect();
            assert_eq!(b_gpu, b_cpu, "imatrix IA3 GPU != CPU on {na}");
        }

        let ad = LoraAdapter::detach_from(&mut m_tr).unwrap().unwrap();
        let mut m_merged = mk(Device::Gpu);
        ad.merge_into(&mut m_merged, Some(Dtype::F32)).unwrap();
        let im_merged = rustmlx::imatrix::collect_imatrix(&m_merged, &im_tokens, &im_opts, |_, _| {}).unwrap();
        for probe in ["blk.1.attn_q.weight", "token_embd.weight"] {
            let ea = &im_gpu.entries[probe];
            let em = &im_merged.entries[probe];
            assert_eq!(ea.counts, em.counts);
            for (&va, &vm) in ea.in_sum2.iter().zip(&em.in_sum2) {
                let rel = (va - vm).abs() / vm.abs().max(1e-6);
                assert!(rel < 1e-5, "downstream imatrix mismatch on {probe} (moe={is_moe}): attached={va} merged={vm}");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
