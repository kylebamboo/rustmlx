//! Synthetic tokenizer and models (dense Qwen3-style and hybrid Qwen3.5-style) for the
//! serve persistence tests.

use rustmlx::gguf::{ArrayValue, Header, Value};
use rustmlx::json;
use rustmlx::nn::{Config, LlamaModel, Weights};
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{Array, Device, Dtype};
use std::collections::HashMap;

const V: usize = 264;
const D: usize = 32;
const F: usize = 64;

fn gpt2_byte_char(b: u8) -> char {
    let direct = (33..=126).contains(&b) || (161..=172).contains(&b) || b >= 174;
    if direct {
        b as char
    } else {
        let mut idx = 0u32;
        for prev in 0..b {
            let p_dir = (33..=126).contains(&prev) || (161..=172).contains(&prev) || prev >= 174;
            if !p_dir {
                idx += 1;
            }
        }
        char::from_u32(256 + idx).unwrap()
    }
}

pub fn build_chatml_tokenizer() -> Tokenizer {
    let mut tokens: Vec<String> = (0u8..=255).map(|b| gpt2_byte_char(b).to_string()).collect();
    let mut types = vec![1i32; 256];
    for sp in ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|endoftext|>", "<pad>", "<extra0>", "<extra1>"] {
        tokens.push(sp.into());
        types.push(3);
    }
    assert_eq!(tokens.len(), V);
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

pub fn build_tiny_model(dev: Device) -> LlamaModel {
    let cfg_json = format!(
        r#"{{
            "architectures": ["Qwen3ForCausalLM"],
            "model_type": "qwen3",
            "hidden_size": {D},
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "intermediate_size": {F},
            "vocab_size": {V},
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": false,
            "rope_theta": 10000.0
        }}"#
    );
    let cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let mut state = 0x5EED_CAFE_1234_5678u64;
    let mut next_f32 = |scale: f32, center: f32| -> f32 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let u = ((state >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
        center + (2.0 * u - 1.0) * scale
    };
    let mut arrays = HashMap::new();
    let mut put = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| next_f32(scale, center)).collect();
        let a = Array::from_slice(&vals, shape, dev).unwrap().try_astype(Dtype::BF16).unwrap();
        arrays.insert(name, a);
    };
    put("model.embed_tokens.weight".into(), &[V, D], 0.4, 0.0);
    for i in 0..2 {
        let p = format!("model.layers.{i}");
        put(format!("{p}.input_layernorm.weight"), &[D], 0.1, 1.0);
        put(format!("{p}.self_attn.q_proj.weight"), &[D, D], 0.25, 0.0);
        put(format!("{p}.self_attn.k_proj.weight"), &[D, D], 0.25, 0.0);
        put(format!("{p}.self_attn.v_proj.weight"), &[D, D], 0.25, 0.0);
        put(format!("{p}.self_attn.o_proj.weight"), &[D, D], 0.25, 0.0);
        put(format!("{p}.self_attn.q_norm.weight"), &[16], 0.1, 1.0);
        put(format!("{p}.self_attn.k_norm.weight"), &[16], 0.1, 1.0);
        put(format!("{p}.post_attention_layernorm.weight"), &[D], 0.1, 1.0);
        put(format!("{p}.mlp.gate_proj.weight"), &[F, D], 0.25, 0.0);
        put(format!("{p}.mlp.up_proj.weight"), &[F, D], 0.25, 0.0);
        put(format!("{p}.mlp.down_proj.weight"), &[D, F], 0.25, 0.0);
    }
    put("model.norm.weight".into(), &[D], 0.1, 1.0);
    // Bias printable ASCII letters ('a'..'z' = token IDs 97..122) higher in `lm_head` so decoded
    // completions are clean multi-token UTF-8 text without premature EOS.
    let mut head_vals = vec![0.0f32; V * D];
    for r in 0..V {
        let boost = if (97..=122).contains(&r) { 0.8 } else { 0.05 };
        for c in 0..D {
            head_vals[r * D + c] = next_f32(boost, if (97..=122).contains(&r) { 0.15 } else { -0.4 });
        }
    }
    arrays.insert(
        "lm_head.weight".into(),
        Array::from_slice(&head_vals, &[V, D], dev).unwrap().try_astype(Dtype::BF16).unwrap(),
    );
    LlamaModel::from_weights(cfg, &Weights::from_parts(arrays, HashMap::new()), dev).unwrap()
}

pub fn build_tiny_hybrid() -> LlamaModel {
    let cfg_json = format!(
        r#"{{
            "architectures": ["Qwen3_5ForCausalLM"],
            "model_type": "qwen3_5_text",
            "hidden_size": {D},
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "intermediate_size": {F},
            "vocab_size": {V},
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": false,
            "rope_theta": 10000.0,
            "layer_types": ["linear_attention", "full_attention"],
            "partial_rotary_factor": 0.5,
            "attn_output_gate": true,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4
        }}"#
    );
    let m_cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let mut state = 0x51a7_4096_7777u64;
    let mut next_f32 = |scale: f32, center: f32| -> f32 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let u = ((state >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
        center + (2.0 * u - 1.0) * scale
    };
    let mut arrays = HashMap::new();
    let mut put = |name: String, shape: &[usize], dt: Dtype, scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| next_f32(scale, center)).collect();
        let a = Array::from_slice(&vals, shape, Device::Gpu).unwrap().try_astype(dt).unwrap();
        arrays.insert(name, a);
    };
    put("model.embed_tokens.weight".into(), &[V, D], Dtype::BF16, 0.4, 0.0);
    put("model.layers.0.input_layernorm.weight".into(), &[D], Dtype::F32, 0.1, 0.0);
    put("model.layers.0.linear_attn.in_proj_qkv.weight".into(), &[96, D], Dtype::BF16, 0.2, 0.0);
    put("model.layers.0.linear_attn.in_proj_z.weight".into(), &[32, D], Dtype::BF16, 0.2, 0.0);
    put("model.layers.0.linear_attn.in_proj_b.weight".into(), &[2, D], Dtype::BF16, 0.2, 0.0);
    put("model.layers.0.linear_attn.in_proj_a.weight".into(), &[2, D], Dtype::BF16, 0.2, 0.0);
    put("model.layers.0.linear_attn.conv1d.weight".into(), &[96, 1, 4], Dtype::BF16, 0.2, 0.0);
    put("model.layers.0.linear_attn.dt_bias".into(), &[2], Dtype::F32, 0.1, 0.1);
    put("model.layers.0.linear_attn.A_log".into(), &[2], Dtype::F32, 0.1, 0.5);
    put("model.layers.0.linear_attn.norm.weight".into(), &[16], Dtype::F32, 0.1, 1.0);
    put("model.layers.0.linear_attn.out_proj.weight".into(), &[D, 32], Dtype::BF16, 0.2, 0.0);
    put("model.layers.0.post_attention_layernorm.weight".into(), &[D], Dtype::F32, 0.1, 0.0);
    put("model.layers.0.mlp.gate_proj.weight".into(), &[F, D], Dtype::BF16, 0.2, 0.0);
    put("model.layers.0.mlp.up_proj.weight".into(), &[F, D], Dtype::BF16, 0.2, 0.0);
    put("model.layers.0.mlp.down_proj.weight".into(), &[D, F], Dtype::BF16, 0.2, 0.0);
    put("model.layers.1.input_layernorm.weight".into(), &[D], Dtype::F32, 0.1, 0.0);
    put("model.layers.1.self_attn.q_proj.weight".into(), &[64, D], Dtype::BF16, 0.2, 0.0);
    put("model.layers.1.self_attn.k_proj.weight".into(), &[32, D], Dtype::BF16, 0.2, 0.0);
    put("model.layers.1.self_attn.v_proj.weight".into(), &[32, D], Dtype::BF16, 0.2, 0.0);
    put("model.layers.1.self_attn.o_proj.weight".into(), &[D, 32], Dtype::BF16, 0.2, 0.0);
    put("model.layers.1.self_attn.q_norm.weight".into(), &[16], Dtype::F32, 0.1, 0.0);
    put("model.layers.1.self_attn.k_norm.weight".into(), &[16], Dtype::F32, 0.1, 0.0);
    put("model.layers.1.post_attention_layernorm.weight".into(), &[D], Dtype::F32, 0.1, 0.0);
    put("model.layers.1.mlp.gate_proj.weight".into(), &[F, D], Dtype::BF16, 0.2, 0.0);
    put("model.layers.1.mlp.up_proj.weight".into(), &[F, D], Dtype::BF16, 0.2, 0.0);
    put("model.layers.1.mlp.down_proj.weight".into(), &[D, F], Dtype::BF16, 0.2, 0.0);
    put("model.norm.weight".into(), &[D], Dtype::F32, 0.1, 0.0);
    put("lm_head.weight".into(), &[V, D], Dtype::BF16, 0.3, 0.0);
    LlamaModel::from_weights(m_cfg, &Weights::from_parts(arrays, HashMap::new()), Device::Gpu).unwrap()
}

