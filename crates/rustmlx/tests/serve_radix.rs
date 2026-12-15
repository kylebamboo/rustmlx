//! Regression tests for multi-slot `RadixPrefixCache` full-prompt anchor & pre-closure
//! `body_anchor` retention across interleaved requests and validation-feedback retries.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use rustmlx::gguf::{ArrayValue, Header, Value};
use rustmlx::json;
use rustmlx::kvcache::KvCacheConfig;
use rustmlx::nn::{Config, LlamaModel, Weights};
use rustmlx::serve::{ServeConfig, serve_with_listener};
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{Array, Device, Dtype};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::mpsc;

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

fn build_chatml_tokenizer() -> Tokenizer {
    let mut tokens: Vec<String> = (0u8..=255).map(|b| gpt2_byte_char(b).to_string()).collect();
    let mut types = vec![1i32; 256];
    for sp in ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|endoftext|>", "<pad>", "<extra0>", "<extra1>"] {
        tokens.push(sp.into());
        types.push(3);
    }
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

fn build_tiny_hybrid() -> LlamaModel {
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

fn post_chat(addr: SocketAddr, body: &str) -> (u64, u64, String) {
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    let mut s = TcpStream::connect(addr).unwrap();
    s.write_all(req.as_bytes()).unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (_, json_body) = resp.split_once("\r\n\r\n").unwrap();
    let j = json::parse(json_body).unwrap();
    let usage = j.get("usage").unwrap();
    let pt = usage.get("prompt_tokens").unwrap().as_u64().unwrap();
    let ct = usage.get("prompt_tokens_details").unwrap().get("cached_tokens").unwrap().as_u64().unwrap();
    let content = j.get("choices").unwrap().as_array().unwrap()[0]
        .get("message").unwrap()
        .get("content").unwrap()
        .as_str().unwrap()
        .to_string();
    (pt, ct, content)
}

#[test]
fn radix_retains_full_prompt_and_body_anchors_over_short_learned_prefix_across_interleaved_filings() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let jh = std::thread::spawn(move || {
        let tok = build_chatml_tokenizer();
        let model = build_tiny_hybrid();
        let cfg = ServeConfig {
            host: "127.0.0.1".into(),
            port: 0,
            slots: 2,
            ctx_size: 512,
            prefill_chunk: 16,
            default_max_tokens: 5,
            alias: "hybrid-radix".into(),
            api_key: None,
            reasoning_split: false,
            kv_config: KvCacheConfig::default(),
            mtp_draft_k: None,
            ..ServeConfig::default()
        };
        let _ = serve_with_listener(listener, &model, &tok, cfg, Some(tx)).unwrap();
    });
    let handle = rx.recv().unwrap();
    let addr = handle.local_addr();

    let sys = "SEC 10-K Analyst Rubric";
    let preamble = "FORM 10-K CONSOLIDATED HEADER: ";
    let filing_a = format!("{preamble}Filing Alpha long revenue and cashflow narrative section 2025-Q4 details alpha alpha alpha.");
    let filing_b = format!("{preamble}Filing Beta completely different balance sheet narrative 2025-Q4.");
    let filing_c = format!("{preamble}Filing Gamma third distinct filing overwriting any 2-slot local cache.");

    let mk = |usr: &str, cold: bool| -> String {
        format!(
            "{{\"temperature\":0.0,\"max_tokens\":5,\"cache_prompt\":{},\"messages\":[{{\"role\":\"system\",\"content\":{}}},{{\"role\":\"user\",\"content\":{}}}]}}",
            !cold,
            rustmlx::serve::chat::json_quote(sys),
            rustmlx::serve::chat::json_quote(usr)
        )
    };

    // 1. Run Filing A (cold), then interleaved Filings B & C (which learn the short `preamble`
    //    shared_anchor and cycle across both slots).
    let (pt_a, ct_a0, out_a0) = post_chat(addr, &mk(&filing_a, false));
    assert_eq!(ct_a0, 0);
    let (_, ct_b, _) = post_chat(addr, &mk(&filing_b, false));
    let (_, ct_c, _) = post_chat(addr, &mk(&filing_c, false));
    assert!(ct_b > 15 && ct_c > ct_b, "expected learned short preamble on Filing C ({ct_c} > {ct_b})");
    assert!(ct_c + 40 < pt_a, "short learned preamble ({ct_c}) must be much shorter than Filing A ({pt_a})");

    // 2. Exact retry of Filing A MUST hit the full `pt_a - 1` prompt anchor in RadixPrefixCache
    //    (NOT the short `ct_c` learned prefix!) and produce bit-identical output!
    let (pt_ar, ct_ar, out_ar) = post_chat(addr, &mk(&filing_a, false));
    assert_eq!(pt_ar, pt_a);
    assert_eq!(ct_ar, pt_a - 1, "exact retry preferred short prefix ({ct_ar}) instead of full prompt anchor ({})", pt_a - 1);
    assert_eq!(out_ar, out_a0, "exact retry output diverged");

    // 3. Validation-feedback retry appending error instructions to `filing_a` (diverging right
    //    before `<|im_end|>`) MUST hit `body_anchor` (`>= pt_a - 16`) instead of `ct_c`, with
    //    0-ULP parity against a cold `cache_prompt: false` run!
    let filing_a_fix = format!("{filing_a}\nFix schema error: missing fiscal_year.");
    let (_, ct_fix, out_fix) = post_chat(addr, &mk(&filing_a_fix, false));
    assert!(
        ct_fix >= pt_a - 16,
        "validation-feedback retry fell back to short prefix ({ct_fix}) instead of body_anchor (>= {})",
        pt_a - 16
    );
    let (_, ct_fix_cold, out_fix_cold) = post_chat(addr, &mk(&filing_a_fix, true));
    assert_eq!(ct_fix_cold, 0);
    assert_eq!(out_fix, out_fix_cold, "body_anchor validation retry diverged from cold cache");

    handle.shutdown();
    jh.join().unwrap();
}

#[test]
fn stateless_radix_slices_arbitrary_lcp_on_interleaved_validation_retry() {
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
    let m_cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let mut arrays = HashMap::new();
    let mut put = |name: &str, shape: &[usize], dt: Dtype| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = if shape.len() == 1 {
            vec![1.0; n]
        } else {
            (0..n).map(|i| (((i * 31 + 7) % 97) as f32 - 48.0) * 0.01).collect()
        };
        arrays.insert(name.into(), Array::from_slice(&vals, shape, Device::Gpu).unwrap().astype(dt));
    };
    put("model.embed_tokens.weight", &[V, D], Dtype::BF16);
    for l in 0..2 {
        put(&format!("model.layers.{l}.input_layernorm.weight"), &[D], Dtype::F32);
        put(&format!("model.layers.{l}.self_attn.q_proj.weight"), &[D, D], Dtype::BF16);
        put(&format!("model.layers.{l}.self_attn.k_proj.weight"), &[D, D], Dtype::BF16);
        put(&format!("model.layers.{l}.self_attn.v_proj.weight"), &[D, D], Dtype::BF16);
        put(&format!("model.layers.{l}.self_attn.o_proj.weight"), &[D, D], Dtype::BF16);
        put(&format!("model.layers.{l}.post_attention_layernorm.weight"), &[D], Dtype::F32);
        put(&format!("model.layers.{l}.mlp.gate_proj.weight"), &[F, D], Dtype::BF16);
        put(&format!("model.layers.{l}.mlp.up_proj.weight"), &[F, D], Dtype::BF16);
        put(&format!("model.layers.{l}.mlp.down_proj.weight"), &[D, F], Dtype::BF16);
    }
    put("model.norm.weight", &[D], Dtype::F32);
    put("lm_head.weight", &[V, D], Dtype::BF16);

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let jh = std::thread::spawn(move || {
        let tok = build_chatml_tokenizer();
        let model = LlamaModel::from_weights(m_cfg, &Weights::from_parts(arrays, HashMap::new()), Device::Gpu).unwrap();
        let cfg = ServeConfig {
            host: "127.0.0.1".into(),
            port: 0,
            slots: 1,
            ctx_size: 512,
            prefill_chunk: 16,
            default_max_tokens: 4,
            alias: "stateless-radix".into(),
            api_key: None,
            reasoning_split: false,
            kv_config: KvCacheConfig::default(),
            mtp_draft_k: None,
            ..ServeConfig::default()
        };
        let _ = serve_with_listener(listener, &model, &tok, cfg, Some(tx)).unwrap();
    });
    let handle = rx.recv().unwrap();
    let addr = handle.local_addr();

    let sys = "SEC 10-K Stateless Rubric";
    let mk = |usr: &str, cold: bool| -> String {
        format!(
            "{{\"temperature\":0.0,\"max_tokens\":4,\"cache_prompt\":{},\"messages\":[{{\"role\":\"system\",\"content\":{}}},{{\"role\":\"user\",\"content\":{}}}]}}",
            !cold,
            rustmlx::serve::chat::json_quote(sys),
            rustmlx::serve::chat::json_quote(usr)
        )
    };
    let doc_a = "HEADER: Stateless Filing Alpha long narrative body 2025-Q4 revenue segment details.";
    let (pt_a, _, _) = post_chat(addr, &mk(doc_a, false));
    // Evict doc_a from both local slots via two distinct filings B and C:
    let _ = post_chat(addr, &mk("HEADER: Stateless Filing Beta.", false));
    let _ = post_chat(addr, &mk("HEADER: Stateless Filing Gamma.", false));
    // Validation-feedback retry appending text before `<|im_end|>` must slice the full LCP from RadixPrefixCache!
    let doc_a_fix = format!("{doc_a}\nFix missing field.");
    let (_, ct_fix, out_fix) = post_chat(addr, &mk(&doc_a_fix, false));
    // In the unmerged byte-level test tokenizer, `<|im_end|>\n<|im_start|>assistant\n` is 13 tokens
    // (`a,s,s,i,s,t,a,n,t` = 9 byte tokens), so `pt_a - 13` is the exact 100% LCP before `<|im_end|>`.
    assert_eq!(
        ct_fix,
        pt_a - 13,
        "stateless validation retry fell back to short prefix ({ct_fix}) instead of exact LCP ({})",
        pt_a - 13
    );
    let (_, _, out_fix_cold) = post_chat(addr, &mk(&doc_a_fix, true));
    assert_eq!(out_fix, out_fix_cold);

    handle.shutdown();
    jh.join().unwrap();
}

#[test]
fn select_idle_slot_prefers_native_body_anchor_rewind_without_evicting_unrelated_short_slot() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let jh = std::thread::spawn(move || {
        let tok = build_chatml_tokenizer();
        let model = build_tiny_hybrid();
        let cfg = ServeConfig {
            host: "127.0.0.1".into(),
            port: 0,
            slots: 2,
            ctx_size: 512,
            prefill_chunk: 16,
            default_max_tokens: 18,
            alias: "hybrid-native".into(),
            api_key: None,
            reasoning_split: false,
            kv_config: KvCacheConfig::default(),
            mtp_draft_k: None,
            ..ServeConfig::default()
        };
        let _ = serve_with_listener(listener, &model, &tok, cfg, Some(tx)).unwrap();
    });
    let handle = rx.recv().unwrap();
    let addr = handle.local_addr();

    let mk = |sys: &str, usr: &str, max_tok: usize, cold: bool| -> String {
        format!(
            "{{\"temperature\":0.0,\"max_tokens\":{max_tok},\"cache_prompt\":{},\"messages\":[{{\"role\":\"system\",\"content\":{}}},{{\"role\":\"user\",\"content\":{}}}]}}",
            !cold,
            rustmlx::serve::chat::json_quote(sys),
            rustmlx::serve::chat::json_quote(usr)
        )
    };

    // 1. Slot 0 handles a short unrelated conversation (`total_tokens` < Slot 1's completion length!).
    let (pt_short, ct_s0, _) = post_chat(addr, &mk("Short chat", "Hi", 2, false));
    assert_eq!(ct_s0, 0);

    // 2. Slot 1 handles a long recurrent document and decodes 24 completion tokens (`wasted` on
    //    Slot 1 > `slot0.cached_tokens.len()`!).
    let doc = "LONG 10-K FILING BODY: Consolidated revenue segment cashflow balance sheet 2025-Q4 metrics.";
    let (pt_doc, ct_d0, _) = post_chat(addr, &mk("Analyst Rubric", doc, 24, false));
    assert_eq!(ct_d0, 0);

    // 3. A warm probe on `doc` (`body_anchor` hit) MUST reuse Slot 1 natively in-place rather than
    //    overwriting Slot 0 with a cross-slot CoW fork — verified both by 0-ULP output parity and
    //    by Slot 0 still retaining its independent short prompt on a subsequent continuation!
    let doc_warm = format!("{doc}\nWARM_PROBE");
    let (_, ct_warm, out_warm) = post_chat(addr, &mk("Analyst Rubric", &doc_warm, 6, false));
    assert!(ct_warm >= pt_doc - 16, "expected body_anchor hit on warm probe, got {ct_warm}/{pt_doc}");
    let (_, _, out_warm_cold) = post_chat(addr, &mk("Analyst Rubric", &doc_warm, 6, true));
    assert_eq!(out_warm, out_warm_cold);

    // 4. Because Slot 1 rewound natively instead of evicting Slot 0, continuing Slot 0's short
    //    chat still hits Slot 0's cached prefix (`pt_short - 1` or `body_anchor`)!
    let (_, ct_s1, _) = post_chat(addr, &mk("Short chat", "Hi", 2, false));
    assert_eq!(
        ct_s1,
        pt_short - 1,
        "Slot 0's independent cached prompt was needlessly evicted by cross-slot import"
    );

    handle.shutdown();
    jh.join().unwrap();
}
