//! Serve regressions from the invariant audit: shutdown with a queued job must answer it and
//! return (it used to hang on the job's reply channel), and batched grammar forced runs must fit
//! a window cache's chunk (they used to fail with "exceeds the chunk").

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
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc;
use std::time::{Duration, Instant};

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

fn spawn_test_server(cfg: ServeConfig) -> (ShutdownHandle, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let jh = std::thread::spawn(move || {
        let tok = build_chatml_tokenizer();
        let model = build_tiny_model(Device::Gpu);
        let _ = serve_with_listener(listener, &model, &tok, cfg, Some(tx)).unwrap();
    });
    let handle = rx.recv().unwrap();
    (handle, jh)
}

fn raw_http(addr: std::net::SocketAddr, method: &str, path: &str, auth: Option<&str>, body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    let auth_hdr = auth.map_or_else(String::new, |k| format!("Authorization: Bearer {k}\r\n"));
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n{auth_hdr}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    s.flush().unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (head, payload) = resp.split_once("\r\n\r\n").unwrap();
    let status_line = head.lines().next().unwrap();
    let code: u16 = status_line.split_whitespace().nth(1).unwrap().parse().unwrap();
    (code, payload.to_string())
}

fn cfg(slots: usize, ctx_size: usize, prefill_chunk: usize, kv_config: KvCacheConfig) -> ServeConfig {
    ServeConfig { port: 0, slots, ctx_size, prefill_chunk, default_max_tokens: 64, alias: "t".into(), reasoning_split: false, kv_config, ..ServeConfig::default() }
}

fn wait_finished<T>(jh: &std::thread::JoinHandle<T>, limit: Duration) -> bool {
    let t0 = Instant::now();
    while !jh.is_finished() && t0.elapsed() < limit {
        std::thread::sleep(Duration::from_millis(50));
    }
    jh.is_finished()
}

#[test]
fn shutdown_answers_queued_jobs_and_returns() {
    let (handle, jh) = spawn_test_server(cfg(1, 4096, 64, KvCacheConfig::default()));
    let addr = handle.local_addr();
    let body = r#"{"stream":false,"temperature":0.0,"max_tokens":3000,"prompt":"hello world"}"#;
    // A occupies the only slot; B waits in the queue when shutdown arrives.
    let a = std::thread::spawn(move || std::panic::catch_unwind(|| raw_http(addr, "POST", "/v1/completions", None, body).0).ok());
    std::thread::sleep(Duration::from_millis(60));
    let b = std::thread::spawn(move || std::panic::catch_unwind(|| raw_http(addr, "POST", "/v1/completions", None, body).0).ok());
    std::thread::sleep(Duration::from_millis(60));
    handle.shutdown();
    assert!(wait_finished(&jh, Duration::from_secs(20)), "serve_with_listener did not return after shutdown");
    assert!(wait_finished(&b, Duration::from_secs(5)), "queued request never answered");
    assert!(wait_finished(&a, Duration::from_secs(5)), "active request never answered");
    let b_code = b.join().unwrap();
    assert!(matches!(b_code, Some(503 | 200) | None), "queued request: {b_code:?}");
}

#[test]
fn batched_grammar_forced_run_fits_window_chunk() {
    let kv = KvCacheConfig { window: Some(64), ..KvCacheConfig::default() };
    let (handle, jh) = spawn_test_server(cfg(2, 512, 4, kv));
    let addr = handle.local_addr();
    let body = r#"{"stream":false,"temperature":0.0,"max_tokens":60,"prompt":"hi","grammar":"root ::= \"abcdefghijklmnopqrstuvwxyzabcdefghijklmnop\""}"#;
    let hs: Vec<_> = (0..2).map(|_| std::thread::spawn(move || raw_http(addr, "POST", "/v1/completions", None, body))).collect();
    for h in hs {
        let (code, payload) = h.join().unwrap();
        assert_eq!(code, 200, "{payload}");
        assert!(payload.contains("abcdefghijklmnopqrstuvwxyzabcdefghijklmnop"), "{payload}");
    }
    handle.shutdown();
    assert!(wait_finished(&jh, Duration::from_secs(20)));
}
