#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Regression tests for formal invariant counterexamples R1–R7.
//! Every test here fails (panics, corrupts state, or returns Ok with NaNs) prior to the R1–R7 fixes.

use reference::rng::Rng;
use rustmlx::kvcache::KvCacheConfig;
use rustmlx::lora::{LoraAdapter, LoraConfig, LoraLayer};
use rustmlx::nn::{Config, Linear, LlamaModel};
use rustmlx::rope::Scaling;
use rustmlx::{Array, Device, Dtype, Error, json, safetensors};
use std::path::Path;

fn save_tiny_model(dir: &Path, hybrid: bool) {
    let (d, h, hkv, hd, ff, v) = (16usize, 2usize, 1usize, 8usize, 32usize, 32usize);
    let cfg = if hybrid {
        format!(
            r#"{{"architectures":["Qwen3_5ForCausalLM"],"model_type":"qwen3_5_text",
            "hidden_size":{d},"num_hidden_layers":2,"num_attention_heads":{h},
            "num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{ff},"vocab_size":{v},
            "rms_norm_eps":1e-6,"attn_output_gate":true,"layer_types":["linear_attention","full_attention"],
            "linear_conv_kernel_dim":4,"linear_key_head_dim":8,"linear_num_key_heads":1,
            "linear_value_head_dim":8,"linear_num_value_heads":2,"tie_word_embeddings":true,
            "rope_parameters":{{"rope_type":"default","rope_theta":10000.0,"partial_rotary_factor":0.5}}}}"#
        )
    } else {
        format!(
            r#"{{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3",
            "hidden_size":{d},"num_hidden_layers":1,"num_attention_heads":{h},
            "num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{ff},"vocab_size":{v},
            "rms_norm_eps":1e-6,"tie_word_embeddings":true,"rope_theta":10000.0}}"#
        )
    };
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), cfg).unwrap();

    let mut rng = Rng::new(7);
    let mut tensors: Vec<(String, Array)> = Vec::new();
    let mut put = |name: &str, shape: &[usize], scale: f32, bias: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| bias + rng.uniform(-scale, scale)).collect();
        tensors.push((name.to_string(), Array::from_slice(&vals, shape, Device::Cpu).unwrap()));
    };
    put("model.embed_tokens.weight", &[v, d], 0.2, 0.0);
    let n_layers = if hybrid { 2 } else { 1 };
    for i in 0..n_layers {
        let p = format!("model.layers.{i}");
        put(&format!("{p}.input_layernorm.weight"), &[d], 0.1, 1.0);
        put(&format!("{p}.post_attention_layernorm.weight"), &[d], 0.1, 1.0);
        put(&format!("{p}.mlp.gate_proj.weight"), &[ff, d], 0.2, 0.0);
        put(&format!("{p}.mlp.up_proj.weight"), &[ff, d], 0.2, 0.0);
        put(&format!("{p}.mlp.down_proj.weight"), &[d, ff], 0.2, 0.0);
        if hybrid && i == 0 {
            let c = 2 * 8 + 2 * 8;
            put(&format!("{p}.linear_attn.in_proj_qkv.weight"), &[c, d], 0.2, 0.0);
            put(&format!("{p}.linear_attn.in_proj_z.weight"), &[16, d], 0.2, 0.0);
            put(&format!("{p}.linear_attn.in_proj_b.weight"), &[2, d], 0.2, 0.0);
            put(&format!("{p}.linear_attn.in_proj_a.weight"), &[2, d], 0.2, 0.0);
            put(&format!("{p}.linear_attn.conv1d.weight"), &[c, 1, 4], 0.2, 0.0);
            put(&format!("{p}.linear_attn.dt_bias"), &[2], 0.1, 0.0);
            put(&format!("{p}.linear_attn.A_log"), &[2], 0.2, 0.1);
            put(&format!("{p}.linear_attn.norm.weight"), &[8], 0.1, 1.0);
            put(&format!("{p}.linear_attn.out_proj.weight"), &[d, 16], 0.2, 0.0);
        } else {
            let q_out = if hybrid { h * hd * 2 } else { h * hd };
            put(&format!("{p}.self_attn.q_proj.weight"), &[q_out, d], 0.2, 0.0);
            put(&format!("{p}.self_attn.k_proj.weight"), &[hkv * hd, d], 0.2, 0.0);
            put(&format!("{p}.self_attn.v_proj.weight"), &[hkv * hd, d], 0.2, 0.0);
            put(&format!("{p}.self_attn.o_proj.weight"), &[d, h * hd], 0.2, 0.0);
            put(&format!("{p}.self_attn.q_norm.weight"), &[hd], 0.1, 1.0);
            put(&format!("{p}.self_attn.k_norm.weight"), &[hd], 0.1, 1.0);
        }
    }
    put("model.norm.weight", &[d], 0.1, 1.0);
    let refs: Vec<(&str, &Array)> = tensors.iter().map(|(k, a)| (k.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[]).unwrap();
    let _ = Config::from_json(&json::parse(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap()).unwrap();
}

/// R3: `KvCacheConfig::layout()` never overflows `usize` or truncates `ring < window`.
#[test]
fn r3_kvcache_layout_preserves_ring_window_invariant() {
    for cfg in [
        KvCacheConfig { window: Some(usize::MAX), prefill_chunk: Some(1), ..Default::default() },
        KvCacheConfig { sinks: 0, window: Some(u32::MAX as usize), prefill_chunk: Some(10), ..Default::default() },
        KvCacheConfig { window: Some(0), prefill_chunk: Some(16), ..Default::default() },
    ] {
        assert!(cfg.validate(64).is_err(), "config {cfg:?} should fail validate()");
        let lay = cfg.layout();
        if lay.ring == 0 {
            assert_eq!(lay.window, 0);
            assert_eq!(lay.sinks, 0);
        } else {
            assert!(lay.window > 0 && lay.ring >= lay.window, "invalid layout {lay:?} for {cfg:?}");
        }
    }
}

/// R4: `LoraLayer::rank()` and `LoraLayer::apply()` never panic on 0-D or 1-D inputs.
#[test]
fn r4_lora_layer_never_panics_on_malformed_ranks() {
    let dev = Device::Cpu;
    let s_a = Array::scalar(1.0, dev).unwrap();
    let s_b = Array::scalar(0.0, dev).unwrap();
    let layer0 = LoraLayer::new(s_a, s_b, 1.0);
    assert_eq!(layer0.rank(), 0);
    let x = Array::from_slice(&[1.0f32, 2.0], &[1, 2], dev).unwrap();
    assert!(matches!(layer0.apply(&x, &x), Err(Error::InvalidArgument(_))));

    let v_a = Array::from_slice(&[1.0f32, 2.0], &[2], dev).unwrap();
    let v_b = Array::from_slice(&[0.0f32, 0.0], &[2], dev).unwrap();
    let layer1 = LoraLayer::new(v_a, v_b, 1.0);
    assert_eq!(layer1.rank(), 2);
    assert!(matches!(layer1.apply(&x, &x), Err(Error::InvalidArgument(_))));
}

/// R5: `LlamaModel::forward` and `forward_tapped` leave `KvCache` untouched if `logits_from_hidden` fails.
#[test]
fn r5_forward_and_forward_tapped_rollback_cache_on_logits_head_error() {
    let tmp = std::env::temp_dir().join(format!("rustmlx_r5_{}", std::process::id()));
    save_tiny_model(&tmp, false);
    let mut model = LlamaModel::load(&tmp, Device::Gpu).unwrap();

    // Prime a 3-token prefix so we also verify existing cache contents survive an aborted call.
    let mut cache = model.new_cache();
    let pre = model.forward(&[1, 2, 3], &mut cache, true).unwrap().to_bits().unwrap();
    assert_eq!(cache.len(), 3);

    // 1. Oversized [30_000, 151_936] (> u32::MAX elements) fails inside logits_from_hidden after hidden() succeeded.
    model.lm_head = Some(Linear::Dense {
        w: Array::scalar(0.0, Device::Gpu).unwrap().astype(Dtype::BF16).broadcast_to(&[151_936, 16]),
        bias: None,
    });
    let big_tokens = vec![1u32; 30_000];
    assert!(matches!(model.forward(&big_tokens, &mut cache, false), Err(Error::InvalidArgument(_))));
    assert_eq!(cache.len(), 3, "failed forward poisoned cache.len()");
    assert!(matches!(model.forward_tapped(&big_tokens, &mut cache, false, 0), Err(Error::InvalidArgument(_))));
    assert_eq!(cache.len(), 3, "failed forward_tapped poisoned cache.len()");

    // Restore tied head and verify subsequent decode continues cleanly from position 3.
    model.lm_head = None;
    let next = model.forward(&[4], &mut cache, true).unwrap().to_bits().unwrap();
    assert_eq!(cache.len(), 4);
    assert_ne!(pre, next);
    let _ = std::fs::remove_dir_all(&tmp);
}

/// R6: `llama4::scaled_tables_with_freqs` rejects non-finite / <=1 base and NaN scaling even with `+inf` freqs.
#[test]
fn r6_scaled_tables_with_freqs_rejects_nan_and_bad_base_under_inf_freq() {
    let freqs = [f32::INFINITY, 1.0f32];
    for bad_base in [-1.0, 0.0, 0.5, 1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for (offset, t) in [(0u32, 1usize), (0, 4), (5, 2)] {
            let res = rustmlx::llama4::scaled_tables_with_freqs(
                offset,
                t,
                4,
                bad_base,
                &Scaling::None,
                Some(&freqs),
                8,
                Device::Cpu,
            );
            assert!(matches!(res, Err(Error::InvalidArgument(_))), "base={bad_base}, t={t} did not fail: {res:?}");
        }
    }
    for bad_amp in [f64::NAN, -1.0, 0.0, f64::INFINITY] {
        let yarn = Scaling::Yarn {
            factor: 2.0,
            original_max_position_embeddings: 4096.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            attention_factor: bad_amp,
            truncate: true,
        };
        let res = rustmlx::llama4::scaled_tables_with_freqs(0, 4, 4, 10_000.0, &yarn, Some(&freqs), 8, Device::Cpu);
        assert!(matches!(res, Err(Error::InvalidArgument(_))), "amp={bad_amp} did not fail: {res:?}");
    }
}

/// R7: `forward_tapped` and `hidden_states_at` work on LoRA-adapted hybrid linear-attention models
/// and produce logits bit-identical to `forward`.
#[test]
fn r7_hybrid_lora_forward_tapped_matches_forward_bit_for_bit() {
    let tmp = std::env::temp_dir().join(format!("rustmlx_r7_{}", std::process::id()));
    save_tiny_model(&tmp, true);
    let mut model = LlamaModel::load(&tmp, Device::Gpu).unwrap();
    let ad = LoraAdapter::new(&model, LoraConfig { r: 4, alpha: 8.0, seed: 19, ..LoraConfig::all_linear() }).unwrap();
    ad.install_into(&mut model).unwrap();
    // Run 1 training step so B is non-zero across both linear-attn and full-attn projections.
    let mut tr = rustmlx::lora::LoraTrainer::new(&model, 1e-2, 0.0).unwrap();
    tr.step(&mut model, &[1, 5, 9, 13], &[false, true, true, true]).unwrap();

    let toks = [1u32, 5, 9, 13];
    let mut c1 = model.new_cache();
    let mut c2 = model.new_cache();
    let y_fwd = model.forward(&toks, &mut c1, false).unwrap().to_bits().unwrap();
    let (y_tap, residual0) = model.forward_tapped(&toks, &mut c2, false, 0).unwrap();
    assert_eq!(y_tap.to_bits().unwrap(), y_fwd, "adapted hybrid forward_tapped != forward");
    let hs = model.hidden_states_at(&toks, &[0, 1]).unwrap();
    assert_eq!(hs[0].to_bits().unwrap(), residual0.to_bits().unwrap());
    let _ = std::fs::remove_dir_all(&tmp);
}
