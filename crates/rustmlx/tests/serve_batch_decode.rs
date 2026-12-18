//! Integration tests for `B > 1` ragged batched decode in `rustmlx::serve`.
//!
//! Starts `serve` with `slots = 4` on a small synthetic Qwen3 GQA model, dispatches 4 concurrent
//! `/v1/chat/completions` requests with distinct prompt lengths, and verifies all 4 complete
//! cleanly and produce 100% bit-identical outputs to 4 sequential single-slot (`slots = 1`) runs.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use rustmlx::gguf::{ArrayValue, Header, Value};
use rustmlx::json;
use rustmlx::kvcache::KvCacheConfig;
use rustmlx::nn::{Config, LlamaModel, Weights};
use rustmlx::serve::{ServeConfig, ShutdownHandle, serve_with_listener};
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{Array, Device, Dtype};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::{Arc, Barrier, mpsc};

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

fn build_tiny_model(dev: Device) -> LlamaModel {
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
    let mut head_vals = vec![0.0f32; V * D];
    for r in 0..V {
        let boost = if (97..=122).contains(&r) { 0.8 } else { 0.05 };
        for c in 0..D {
            head_vals[r * D + c] =
                next_f32(boost, if (97..=122).contains(&r) { 0.15 } else { -0.4 });
        }
    }
    arrays.insert(
        "lm_head.weight".into(),
        Array::from_slice(&head_vals, &[V, D], dev).unwrap().try_astype(Dtype::BF16).unwrap(),
    );
    LlamaModel::from_weights(cfg, &Weights::from_parts(arrays, HashMap::new()), dev).unwrap()
}

fn spawn_server(slots: usize) -> (ShutdownHandle, std::thread::JoinHandle<()>) {
    spawn_server_with(slots, 128, 128, Device::Gpu)
}

fn spawn_server_with(
    slots: usize,
    prefill_chunk: usize,
    coop_prefill_chunk: usize,
    dev: Device,
) -> (ShutdownHandle, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let cfg = ServeConfig {
        host: "127.0.0.1".into(),
        port: 0,
        slots,
        ctx_size: 256,
        prefill_chunk,
        coop_prefill_chunk: Some(coop_prefill_chunk),
        default_max_tokens: 24,
        alias: "batch-decode-test".into(),
        api_key: None,
        reasoning_split: false,
        kv_config: KvCacheConfig::default(),
        mtp_draft_k: None,
        ..ServeConfig::default()
    };
    let jh = std::thread::spawn(move || {
        let tok = build_chatml_tokenizer();
        let model = build_tiny_model(dev);
        let _ = serve_with_listener(listener, &model, &tok, cfg, Some(tx)).unwrap();
    });
    let handle = rx.recv().unwrap();
    (handle, jh)
}

fn post_chat(addr: SocketAddr, prompt: &str, max_tokens: usize, temp: f32, seed: u64) -> (String, String, u64) {
    let body = format!(
        r#"{{"model":"batch-decode-test","messages":[{{"role":"user","content":"{prompt}"}}],"max_tokens":{max_tokens},"temperature":{temp},"seed":{seed},"stream":false,"cache_prompt":false}}"#
    );
    let mut s = TcpStream::connect(addr).unwrap();
    write!(
        s,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    s.flush().unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (head, payload) = resp.split_once("\r\n\r\n").unwrap();
    let code: u16 = head.lines().next().unwrap().split_whitespace().nth(1).unwrap().parse().unwrap();
    assert_eq!(code, 200, "unexpected HTTP {code}: {payload}");
    let v = json::parse(payload).unwrap();
    let choice = &v.get("choices").unwrap().as_array().unwrap()[0];
    let content = choice.get("message").unwrap().get("content").unwrap().as_str().unwrap().to_string();
    let finish = choice.get("finish_reason").unwrap().as_str().unwrap().to_string();
    let n_comp = v.get("usage").unwrap().get("completion_tokens").unwrap().as_u64().unwrap();
    (content, finish, n_comp)
}

#[test]
fn four_slot_concurrent_batch_decode_matches_single_slot_bit_identically() {
    let prompts = [
        "alpha",
        "bravo charlie delta",
        "echo foxtrot golf hotel india juliet",
        "kilo lima mike november oscar papa quebec romeo sierra",
    ];
    let max_tokens = [24usize, 18, 22, 16];

    // 1. Sequential reference runs on a 1-slot server (greedy + seeded stochastic).
    let (h1, jh1) = spawn_server(1);
    let a1 = h1.local_addr();
    let ref_greedy: Vec<_> = prompts
        .iter()
        .zip(max_tokens)
        .map(|(p, m)| post_chat(a1, p, m, 0.0, 42))
        .collect();
    let ref_seeded: Vec<_> = prompts
        .iter()
        .zip(max_tokens)
        .enumerate()
        .map(|(i, (p, m))| post_chat(a1, p, m, 0.8, 100 + i as u64))
        .collect();
    h1.shutdown();
    jh1.join().unwrap();

    for (i, (text, finish, n_comp)) in ref_greedy.iter().enumerate() {
        assert!(!text.is_empty(), "prompt {i} produced empty greedy output");
        assert_eq!(finish, "length");
        assert_eq!(*n_comp, max_tokens[i] as u64);
    }

    // 2. Concurrent 4-slot batched decode runs (different prompt lengths & max_tokens).
    let (h4, jh4) = spawn_server(4);
    let a4 = h4.local_addr();

    let run_concurrent = |temp: f32, base_seed: u64, per_idx_seed: bool| {
        let barrier = Arc::new(Barrier::new(4));
        let handles: Vec<_> = (0..4)
            .map(|i| {
                let b = Arc::clone(&barrier);
                let p = prompts[i];
                let m = max_tokens[i];
                let seed = if per_idx_seed { base_seed + i as u64 } else { base_seed };
                std::thread::spawn(move || {
                    b.wait();
                    post_chat(a4, p, m, temp, seed)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>()
    };

    let got_greedy = run_concurrent(0.0, 42, false);
    let got_seeded = run_concurrent(0.8, 100, true);
    h4.shutdown();
    jh4.join().unwrap();

    assert_eq!(got_greedy, ref_greedy, "4-slot greedy batch decode diverged from 1-slot reference");
    assert_eq!(got_seeded, ref_seeded, "4-slot seeded batch decode diverged from 1-slot reference");
}

fn post_chat_json_schema(addr: SocketAddr, prompt: &str, max_tokens: usize, temp: f32, seed: u64) -> (String, String, u64) {
    let body = format!(
        r#"{{"model":"batch-decode-test","messages":[{{"role":"user","content":"{prompt}"}}],"max_tokens":{max_tokens},"temperature":{temp},"seed":{seed},"stream":false,"cache_prompt":false,"response_format":{{"type":"json_schema","json_schema":{{"name":"rec","strict":true,"schema":{{"type":"object","properties":{{"a":{{"type":"boolean"}},"b":{{"type":"integer","minimum":0,"maximum":9}}}},"required":["a","b"],"additionalProperties":false}}}}}}}}"#
    );
    let mut s = TcpStream::connect(addr).unwrap();
    write!(
        s,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    s.flush().unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (head, payload) = resp.split_once("\r\n\r\n").unwrap();
    let code: u16 = head.lines().next().unwrap().split_whitespace().nth(1).unwrap().parse().unwrap();
    assert_eq!(code, 200, "unexpected HTTP {code}: {payload}");
    let v = json::parse(payload).unwrap();
    let choice = &v.get("choices").unwrap().as_array().unwrap()[0];
    let content = choice.get("message").unwrap().get("content").unwrap().as_str().unwrap().to_string();
    let finish = choice.get("finish_reason").unwrap().as_str().unwrap().to_string();
    let n_comp = v.get("usage").unwrap().get("completion_tokens").unwrap().as_u64().unwrap();
    (content, finish, n_comp)
}

#[test]
fn four_slot_concurrent_strict_json_forced_runs_match_single_slot() {
    let prompts = [
        "alpha",
        "bravo charlie delta",
        "echo foxtrot golf hotel india juliet",
        "kilo lima mike november oscar papa quebec romeo sierra",
    ];
    let (h1, jh1) = spawn_server(1);
    let a1 = h1.local_addr();
    let ref_greedy: Vec<_> = prompts.iter().map(|p| post_chat_json_schema(a1, p, 64, 0.0, 42)).collect();
    let ref_t03: Vec<_> = prompts
        .iter()
        .enumerate()
        .map(|(i, p)| post_chat_json_schema(a1, p, 64, 0.3, 200 + i as u64))
        .collect();
    h1.shutdown();
    jh1.join().unwrap();

    for (i, (text, finish, _)) in ref_greedy.iter().enumerate() {
        if finish == "stop" {
            let parsed = json::parse(text).unwrap_or_else(|e| panic!("prompt {i} invalid JSON `{text}`: {e}"));
            assert!(parsed.get("a").and_then(|v| v.as_bool()).is_some());
        }
    }

    let (h4, jh4) = spawn_server(4);
    let a4 = h4.local_addr();
    let run_concurrent = |temp: f32, base_seed: u64, per_idx_seed: bool| {
        let barrier = Arc::new(Barrier::new(4));
        let handles: Vec<_> = (0..4)
            .map(|i| {
                let b = Arc::clone(&barrier);
                let p = prompts[i];
                let seed = if per_idx_seed { base_seed + i as u64 } else { base_seed };
                std::thread::spawn(move || {
                    b.wait();
                    post_chat_json_schema(a4, p, 64, temp, seed)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>()
    };
    let got_greedy = run_concurrent(0.0, 42, false);
    let got_t03 = run_concurrent(0.3, 200, true);
    h4.shutdown();
    jh4.join().unwrap();

    assert_eq!(got_greedy, ref_greedy, "4-slot strict-JSON greedy diverged from 1-slot");
    assert_eq!(got_t03, ref_t03, "4-slot strict-JSON temp=0.3 diverged from 1-slot");
}

#[test]
fn staggered_continuous_batching_piggyback_prefill_matches_single_slot() {
    let prompts = [
        "alpha beta gamma",
        "delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau",
        "the quick brown fox jumps over the lazy dog while three sibling slots decode tokens",
        "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen",
    ];
    let (h1, jh1) = spawn_server_with(1, 8, 8, Device::Cpu);
    let a1 = h1.local_addr();
    let expected: Vec<_> = prompts.iter().map(|p| post_chat(a1, p, 24, 0.0, 42)).collect();
    h1.shutdown();
    jh1.join().unwrap();

    // Small chunk=8 forces multiple prefill chunks to piggyback onto actively decoding slots.
    let (h4, jh4) = spawn_server_with(4, 8, 8, Device::Cpu);
    let a4 = h4.local_addr();
    let handles: Vec<_> = prompts
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            std::thread::spawn(move || {
                if i > 0 {
                    std::thread::sleep(std::time::Duration::from_millis((i as u64) * 15));
                }
                post_chat(a4, p, 24, 0.0, 42)
            })
        })
        .collect();
    let got: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    h4.shutdown();
    jh4.join().unwrap();

    assert_eq!(got, expected, "staggered piggyback prefill+decode diverged from 1-slot reference");
}

#[test]
fn eight_slot_batch_decode_matches_single_slot() {
    let prompts = [
        "slot zero",
        "slot one longer prompt",
        "slot two with even more tokens here",
        "slot three alpha beta gamma delta",
        "slot four epsilon zeta eta theta iota",
        "slot five kappa lambda mu nu xi omicron",
        "slot six pi rho sigma tau upsilon phi chi",
        "slot seven psi omega zero one two three four",
    ];
    let (h1, jh1) = spawn_server_with(1, 16, 16, Device::Cpu);
    let a1 = h1.local_addr();
    let expected: Vec<_> = prompts.iter().map(|p| post_chat(a1, p, 16, 0.0, 99)).collect();
    h1.shutdown();
    jh1.join().unwrap();

    let (h8, jh8) = spawn_server_with(8, 16, 16, Device::Cpu);
    let a8 = h8.local_addr();
    let barrier = Arc::new(Barrier::new(8));
    let handles: Vec<_> = prompts
        .iter()
        .map(|&p| {
            let b = Arc::clone(&barrier);
            std::thread::spawn(move || {
                b.wait();
                post_chat(a8, p, 16, 0.0, 99)
            })
        })
        .collect();
    let got: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    h8.shutdown();
    jh8.join().unwrap();

    assert_eq!(got, expected, "8-slot batch decode diverged from 1-slot reference");
}
