//! Integration tests for the zero-dependency Ollama-compatible HTTP API shim
//! (`GET /api/version`, `GET /api/tags`, `GET /api/ps`, `POST /api/chat`, `POST /api/generate`,
//! `POST /api/embed`, `POST /api/embeddings`).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use rustmlx::gguf::{ArrayValue, Header, Value};
use rustmlx::json::{self, Json};
use rustmlx::kvcache::KvCacheConfig;
use rustmlx::nn::{Config, LlamaModel, Weights};
use rustmlx::serve::{ServeConfig, ShutdownHandle, serve_with_listener};
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{Array, Device, Dtype};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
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

fn build_test_tokenizer() -> Tokenizer {
    let mut tokens: Vec<String> = (0u8..=255).map(|b| gpt2_byte_char(b).to_string()).collect();
    let mut types = vec![1i32; 256];
    for sp in [
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<|endoftext|>",
        "<tool_call>",
        "</tool_call>",
        "<extra>",
    ] {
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

fn build_test_model(dev: Device) -> LlamaModel {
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
    let mut state = 0x4433_2211_8877_6655u64;
    let mut next_f32 = |scale: f32| -> f32 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let u = ((state >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
        (2.0 * u - 1.0) * scale
    };
    let mut arrays = HashMap::new();
    let mut put = |name: String, shape: &[usize], scale: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| next_f32(scale)).collect();
        let a = Array::from_slice(&vals, shape, dev)
            .unwrap()
            .try_astype(Dtype::BF16)
            .unwrap();
        arrays.insert(name, a);
    };
    put("model.embed_tokens.weight".into(), &[V, D], 0.35);
    put("model.norm.weight".into(), &[D], 1.0);
    put("lm_head.weight".into(), &[V, D], 0.35);
    for i in 0..2 {
        let p = format!("model.layers.{i}");
        put(format!("{p}.input_layernorm.weight"), &[D], 1.0);
        put(format!("{p}.post_attention_layernorm.weight"), &[D], 1.0);
        put(format!("{p}.self_attn.q_proj.weight"), &[D, D], 0.2);
        put(format!("{p}.self_attn.k_proj.weight"), &[D, D], 0.2);
        put(format!("{p}.self_attn.v_proj.weight"), &[D, D], 0.2);
        put(format!("{p}.self_attn.o_proj.weight"), &[D, D], 0.2);
        put(format!("{p}.self_attn.q_norm.weight"), &[16], 1.0);
        put(format!("{p}.self_attn.k_norm.weight"), &[16], 1.0);
        put(format!("{p}.mlp.gate_proj.weight"), &[F, D], 0.2);
        put(format!("{p}.mlp.up_proj.weight"), &[F, D], 0.2);
        put(format!("{p}.mlp.down_proj.weight"), &[D, F], 0.2);
    }
    LlamaModel::from_weights(cfg, &Weights::from_arrays(arrays), dev).unwrap()
}

fn http_req(addr: std::net::SocketAddr, method: &str, path: &str, body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (hdr, payload) = resp.split_once("\r\n\r\n").unwrap();
    let code: u16 = hdr
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    (code, payload.to_string())
}

#[test]
fn ollama_http_shim_discovery_ndjson_chat_generate_format_and_embed() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (ready_tx, ready_rx) = mpsc::channel::<ShutdownHandle>();
    let server_thread = std::thread::spawn(move || {
        let tok = build_test_tokenizer();
        let model = build_test_model(Device::Gpu);
        let cfg = ServeConfig {
            slots: 2,
            ctx_size: 1024,
            prefill_chunk: 64,
            default_max_tokens: 16,
            alias: "qwen3:local".into(),
            kv_config: KvCacheConfig::default(),
            ..ServeConfig::default()
        };
        let (_h, res) = serve_with_listener(listener, &model, &tok, cfg, Some(ready_tx)).unwrap();
        res.unwrap();
    });

    let handle = ready_rx.recv().unwrap();
    let addr = handle.local_addr();

    // 1. Discovery endpoints: /api/version, /api/tags, /api/ps
    let (st_v, b_v) = http_req(addr, "GET", "/api/version", "");
    assert_eq!(st_v, 200);
    let vj = json::parse(&b_v).unwrap();
    assert_eq!(vj.get("version").unwrap().as_str(), Some(rustmlx::serve::ollama::OLLAMA_COMPAT_VERSION));
    assert_eq!(vj.get("rustmlx_version").unwrap().as_str(), Some(env!("CARGO_PKG_VERSION")));

    let (st_t, b_t) = http_req(addr, "GET", "/api/tags", "");
    assert_eq!(st_t, 200);
    let models = json::parse(&b_t).unwrap();
    assert_eq!(
        models.get("models").unwrap().as_array().unwrap()[0]
            .get("name")
            .unwrap()
            .as_str(),
        Some("qwen3:local")
    );

    let (st_p, b_p) = http_req(addr, "GET", "/api/ps", "");
    assert_eq!(st_p, 200);
    assert_eq!(
        json::parse(&b_p).unwrap().get("models").unwrap().as_array().unwrap()[0]
            .get("context_length")
            .unwrap()
            .as_u64(),
        Some(1024)
    );

    // 2. POST /api/chat with `stream` omitted -> MUST stream NDJSON (`done: false` ... `done: true`)!
    let (st_cs, ndjson_chat) = http_req(
        addr,
        "POST",
        "/api/chat",
        r#"{"model":"qwen3:local","messages":[{"role":"user","content":"Hi"}],"options":{"num_predict":5,"temperature":0.0}}"#,
    );
    assert_eq!(st_cs, 200, "ndjson={ndjson_chat}");
    let lines: Vec<Json> = ndjson_chat
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| json::parse(l).unwrap())
        .collect();
    assert!(lines.len() >= 2, "expected multiple NDJSON lines, got {}", lines.len());
    assert_eq!(lines.first().unwrap().get("done").unwrap().as_bool(), Some(false));
    assert_eq!(lines.last().unwrap().get("done").unwrap().as_bool(), Some(true));
    assert_eq!(lines.last().unwrap().get("eval_count").unwrap().as_u64(), Some(5));

    // 3. POST /api/chat with `stream: false` and JSON Schema `"format"`
    let (st_cf, body_cf) = http_req(
        addr,
        "POST",
        "/api/chat",
        r#"{
            "model":"qwen3:local",
            "stream":false,
            "think":false,
            "options":{"num_predict":64,"temperature":0.0},
            "format":{
                "type":"object",
                "properties":{"ok":{"const":true}},
                "required":["ok"],
                "additionalProperties":false
            },
            "messages":[{"role":"user","content":"Status"}]
        }"#,
    );
    assert_eq!(st_cf, 200, "body_cf={body_cf}");
    let j_cf = json::parse(&body_cf).unwrap();
    assert_eq!(j_cf.get("done").unwrap().as_bool(), Some(true));
    let msg_c = j_cf
        .get("message")
        .unwrap()
        .get("content")
        .unwrap()
        .as_str()
        .unwrap();
    let parsed_c = json::parse(msg_c).unwrap();
    assert_eq!(parsed_c.get("ok").unwrap().as_bool(), Some(true));

    // 4. POST /api/generate (`stream: false`, even if `options.stream: true` is present)
    let (st_gen, body_gen) = http_req(
        addr,
        "POST",
        "/api/generate",
        r#"{"prompt":"Hello","stream":false,"options":{"num_predict":4,"stream":true}}"#,
    );
    assert_eq!(st_gen, 200);
    let j_gen = json::parse(&body_gen).unwrap();
    assert_eq!(j_gen.get("done").unwrap().as_bool(), Some(true));
    assert_eq!(j_gen.get("eval_count").unwrap().as_u64(), Some(4));

    // Invalid negative `options.num_predict` (< -2) is rejected with HTTP 400
    let (st_bad_np, _) = http_req(
        addr,
        "POST",
        "/api/generate",
        r#"{"prompt":"Hello","stream":false,"options":{"num_predict":-999}}"#,
    );
    assert_eq!(st_bad_np, 400);

    // Multi-turn tool history without active `tools` is preserved cleanly
    let (st_th, body_th) = http_req(
        addr,
        "POST",
        "/api/chat",
        r#"{
            "stream":false,
            "options":{"num_predict":2},
            "messages":[
                {"role":"user","content":"Hi"},
                {"role":"assistant","content":"","tool_calls":[{"function":{"name":"ping","arguments":{"x":1}}}]},
                {"role":"tool","content":"{\"ok\":true}"}
            ]
        }"#,
    );
    assert_eq!(st_th, 200, "body_th={body_th}");
    assert_eq!(json::parse(&body_th).unwrap().get("done").unwrap().as_bool(), Some(true));

    // 5. POST /api/embed (batch + Matryoshka dimensions) and legacy POST /api/embeddings
    let (st_em, body_em) = http_req(
        addr,
        "POST",
        "/api/embed",
        r#"{"input":["one","two"],"dimensions":8}"#,
    );
    assert_eq!(st_em, 200);
    let j_em = json::parse(&body_em).unwrap();
    let embs = j_em.get("embeddings").unwrap().as_array().unwrap();
    assert_eq!(embs.len(), 2);
    assert_eq!(embs[0].as_array().unwrap().len(), 8);

    let (st_leg, body_leg) = http_req(
        addr,
        "POST",
        "/api/embeddings",
        r#"{"prompt":"legacy text"}"#,
    );
    assert_eq!(st_leg, 200);
    assert_eq!(
        json::parse(&body_leg)
            .unwrap()
            .get("embedding")
            .unwrap()
            .as_array()
            .unwrap()
            .len(),
        D
    );

    handle.shutdown();
    server_thread.join().unwrap();
}

/// `/api/generate` with top-level `"images"` is not silently answered from the text alone:
/// without a vision projector it is refused, like `/api/chat`.
#[test]
fn ollama_generate_images_are_not_ignored() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (ready_tx, ready_rx) = mpsc::channel::<ShutdownHandle>();
    let server_thread = std::thread::spawn(move || {
        let tok = build_test_tokenizer();
        let model = build_test_model(Device::Gpu);
        let cfg = ServeConfig { slots: 1, ctx_size: 512, prefill_chunk: 64, default_max_tokens: 4, kv_config: KvCacheConfig::default(), ..ServeConfig::default() };
        let (_h, res) = serve_with_listener(listener, &model, &tok, cfg, Some(ready_tx)).unwrap();
        res.unwrap();
    });
    let handle = ready_rx.recv().unwrap();
    let addr = handle.local_addr();
    for path in ["/api/generate", "/api/chat"] {
        let body = if path == "/api/generate" {
            r#"{"model":"m","prompt":"hi","stream":false,"images":["aGk="]}"#
        } else {
            r#"{"model":"m","stream":false,"messages":[{"role":"user","content":"hi","images":["aGk="]}]}"#
        };
        let (st, b) = http_req(addr, "POST", path, body);
        assert_eq!(st, 400, "{path}: {b}");
        assert!(b.contains("image input is not supported"), "{path}: {b}");
    }
    handle.shutdown();
    server_thread.join().unwrap();
}
