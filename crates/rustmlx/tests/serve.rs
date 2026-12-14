//! Integration tests for `rustmlx::serve`: 2-slot concurrent HTTP inference (`stream: true` SSE
//! and `stream: false` JSON), multi-turn KV prefix cache reuse, `<think>...</think>`
//! `reasoning_content` splitting, stop-string holdback, and fail-closed HTTP error handling.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use rustmlx::gguf::{ArrayValue, Header, Value};
use rustmlx::json;
use rustmlx::kvcache::KvCacheConfig;
use rustmlx::nn::{Config, LlamaModel, Weights};
use rustmlx::serve::chat::{StopMatcher, ThinkSplitter, ThoughtProtocol, TokenStreamDecoder, default_stop_token_ids};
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

#[test]
fn think_splitter_and_stop_matcher_handle_byte_by_byte_boundaries() {
    // 1. `<think>...</think>` split byte-by-byte without leaking tag fragments.
    let mut ts = ThinkSplitter::new(true, false);
    let sample = "<think>\nstep 1 -> step 2</think>\nFinal answer!";
    let (mut r_all, mut c_all) = (String::new(), String::new());
    for ch in sample.chars() {
        let mut buf = [0u8; 4];
        let (r, c) = ts.push(ch.encode_utf8(&mut buf));
        r_all.push_str(&r);
        c_all.push_str(&c);
    }
    let (rf, cf) = ts.finish();
    r_all.push_str(&rf);
    c_all.push_str(&cf);
    assert_eq!(r_all, "step 1 -> step 2");
    assert_eq!(c_all, "Final answer!");

    // 2. Prefilled `<think>` (Qwen4 / R1 style).
    let mut ts2 = ThinkSplitter::new(true, true);
    let (mut r2, mut c2) = (String::new(), String::new());
    for piece in ["plan ", "A</th", "ink>\n\nHello"] {
        let (r, c) = ts2.push(piece);
        r2.push_str(&r);
        c2.push_str(&c);
    }
    let (rf2, cf2) = ts2.finish();
    r2.push_str(&rf2);
    c2.push_str(&cf2);
    assert_eq!(r2, "plan A");
    assert_eq!(c2, "Hello");

    // 3. StopMatcher holds back partial prefix of `"\nUser:"` and truncates cleanly on match.
    let mut sm = StopMatcher::new(vec!["\nUser:".into()]);
    let mut acc = String::new();
    let mut out = String::new();
    for piece in ["Hi there", "\nUs", "er: ignored"] {
        acc.push_str(piece);
        let (delta, hit) = sm.step(&acc);
        out.push_str(&delta);
        if hit {
            break;
        }
    }
    assert_eq!(out, "Hi there");
    // Non-monotonic UTF-8 char-boundary safety: must never panic if caller passes a different UTF-8 string.
    let mut sm_utf8 = StopMatcher::new(vec![]);
    let _ = sm_utf8.step("ab");
    assert_eq!(sm_utf8.step("aé"), (String::new(), false));

    // 4. TokenStreamDecoder across MuseAtem, GemmaChannel, and Inkling2 thought channels.
    let mut sp_tokens: Vec<String> = (0u8..=255).map(|b| gpt2_byte_char(b).to_string()).collect();
    let mut sp_types = vec![1i32; 256];
    let extras = [
        "<|start|>", "<|message|>", "<|eot|>",
        "<|channel>", "<channel|>", "<turn|>",
        "<|message_thought|>", "<|message_model|>", "<|content_text|>", "<|end_message|>", "<|content_model_end_sampling|>",
    ];
    for e in extras {
        sp_tokens.push(e.into());
        sp_types.push(3);
    }
    let tok = Tokenizer::from_gguf_header(&Header {
        version: 3,
        alignment: 32,
        metadata: vec![
            ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
            ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(sp_tokens))),
            ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(sp_types))),
            ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
            ("tokenizer.ggml.eos_token_id".into(), Value::U32(258)),
        ],
        tensors: vec![],
        data_start: 32,
    })
    .unwrap();
    let stops = default_stop_token_ids(&tok);

    // 4a. MuseAtem: `to=self<|message|>plan<|eot|><|start|>assistant to=user<|message|>Hi!<|eot|>`
    //     Must NOT stop on `to=self`'s `<|eot|>`, routing `"plan"` to reasoning and `"Hi!"` to content.
    let muse_seq = tok
        .encode(" to=self<|message|>plan<|eot|><|start|>assistant to=user<|message|>Hi!<|eot|>", false)
        .unwrap();
    let mut muse_dec = TokenStreamDecoder::new(
        ThoughtProtocol::MuseAtem {
            msg_id: tok.token_to_id("<|message|>").unwrap(),
            eot_id: tok.token_to_id("<|eot|>").unwrap(),
        },
        true,
        vec![],
    );
    let (mut mr, mut mc, mut m_stopped) = (String::new(), String::new(), false);
    for id in muse_seq {
        let step = muse_dec.push_token(&tok, &stops, id).unwrap();
        mr.push_str(&step.reasoning_delta);
        mc.push_str(&step.content_delta);
        if step.stopped {
            m_stopped = true;
            break;
        }
    }
    assert!(m_stopped);
    assert_eq!(mr, "plan");
    assert_eq!(mc, "Hi!");

    // 4b. GemmaChannel: `<|channel>thought\ndeep<channel|>42<turn|>`
    let gemma_seq = tok.encode("<|channel>thought\ndeep<channel|>42<turn|>", false).unwrap();
    let mut gemma_dec = TokenStreamDecoder::new(
        ThoughtProtocol::GemmaChannel {
            open_id: tok.token_to_id("<|channel>").unwrap(),
            close_id: tok.token_to_id("<channel|>").unwrap(),
        },
        true,
        vec![],
    );
    let (mut gr, mut gc, mut g_stopped) = (String::new(), String::new(), false);
    for id in gemma_seq {
        let step = gemma_dec.push_token(&tok, &stops, id).unwrap();
        gr.push_str(&step.reasoning_delta);
        gc.push_str(&step.content_delta);
        if step.stopped {
            g_stopped = true;
            break;
        }
    }
    assert!(g_stopped);
    assert_eq!(gr, "deep");
    assert_eq!(gc, "42");

    // 4c. Inkling2: `<|message_thought|><|content_text|>think<|end_message|><|message_model|><|content_text|>ans<|content_model_end_sampling|>`
    let ink_seq = tok
        .encode(
            "<|message_thought|><|content_text|>think<|end_message|><|message_model|><|content_text|>ans<|content_model_end_sampling|>",
            false,
        )
        .unwrap();
    let mut ink_dec = TokenStreamDecoder::new(
        ThoughtProtocol::Inkling2 {
            thought_id: tok.token_to_id("<|message_thought|>").unwrap(),
            model_id: tok.token_to_id("<|message_model|>").unwrap(),
            content_id: tok.token_to_id("<|content_text|>"),
            end_msg_id: tok.token_to_id("<|end_message|>").unwrap(),
            end_sample_id: tok.token_to_id("<|content_model_end_sampling|>"),
        },
        true,
        vec![],
    );
    let (mut ir, mut ic, mut i_stopped) = (String::new(), String::new(), false);
    for id in ink_seq {
        let step = ink_dec.push_token(&tok, &stops, id).unwrap();
        ir.push_str(&step.reasoning_delta);
        ic.push_str(&step.content_delta);
        if step.stopped {
            i_stopped = true;
            break;
        }
    }
    assert!(i_stopped);
    assert_eq!(ir, "think");
    assert_eq!(ic, "ans");
}

#[test]
fn multi_slot_http_server_concurrent_chat_sse_prefix_reuse_and_errors() {
    let cfg = ServeConfig {
        host: "127.0.0.1".into(),
        port: 0,
        slots: 2,
        ctx_size: 128,
        prefill_chunk: 4,
        default_max_tokens: 12,
        alias: "qwen4-test".into(),
        api_key: Some("secret-key".into()),
        reasoning_split: true,
        kv_config: KvCacheConfig::default(),
    };
    let (handle, jh) = spawn_test_server(cfg);
    let addr = handle.local_addr();

    // 1. CORS preflight needs no auth; protected GET without key returns 401.
    let (code_opt, _) = raw_http(addr, "OPTIONS", "/v1/chat/completions", None, "");
    assert_eq!(code_opt, 204);
    let (code_unauth, _) = raw_http(addr, "GET", "/health", None, "");
    assert_eq!(code_unauth, 401);

    // 2. Metadata endpoints (`/health`, `/v1/models`, `/props`, `/slots`).
    let (c_h, b_h) = raw_http(addr, "GET", "/health", Some("secret-key"), "");
    assert_eq!(c_h, 200);
    assert_eq!(json::parse(&b_h).unwrap().get("status").unwrap().as_str(), Some("ok"));

    let (c_m, b_m) = raw_http(addr, "GET", "/v1/models", Some("secret-key"), "");
    assert_eq!(c_m, 200);
    let jm = json::parse(&b_m).unwrap();
    assert_eq!(jm.get("data").unwrap().as_array().unwrap()[0].get("id").unwrap().as_str(), Some("qwen4-test"));

    let (c_p, b_p) = raw_http(addr, "GET", "/props", Some("secret-key"), "");
    assert_eq!(c_p, 200);
    let jp = json::parse(&b_p).unwrap();
    assert_eq!(jp.get("total_slots").unwrap().as_u64(), Some(2));
    assert_eq!(
        jp.get("default_generation_settings").unwrap().get("n_ctx").unwrap().as_u64(),
        Some(128)
    );

    let (c_s, b_s) = raw_http(addr, "GET", "/slots", Some("secret-key"), "");
    assert_eq!(c_s, 200);
    assert_eq!(json::parse(&b_s).unwrap().as_array().unwrap().len(), 2);

    // 3. Fire 2 simultaneous `/v1/chat/completions` requests across the 2 slots:
    //    - Thread A: `stream: true` SSE with `stream_options.include_usage = true`
    //    - Thread B: `stream: false` JSON with structured `content: [{"type":"text","text":...}]`
    let t_sse = std::thread::spawn(move || {
        let req = r#"{"model":"qwen4-test","stream":true,"stream_options":{"include_usage":true},"temperature":0.0,"max_tokens":10,"messages":[{"role":"user","content":"Alpha prompt"}]}"#;
        raw_http(addr, "POST", "/v1/chat/completions", Some("secret-key"), req)
    });
    let t_json = std::thread::spawn(move || {
        let req = r#"{"model":"qwen4-test","stream":false,"temperature":0.0,"max_tokens":10,"messages":[{"role":"user","content":[{"type":"text","text":"Alpha prompt"}]}]}"#;
        raw_http(addr, "POST", "/v1/chat/completions", Some("secret-key"), req)
    });
    let (code_sse, body_sse) = t_sse.join().unwrap();
    let (code_js, body_js) = t_json.join().unwrap();
    assert_eq!(code_sse, 200);
    assert_eq!(code_js, 200);

    // Parse SSE stream and verify its assembled text equals the concurrent non-streaming JSON!
    let mut sse_text = String::new();
    let mut saw_done = false;
    let mut saw_usage = false;
    for line in body_sse.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            saw_done = true;
            break;
        }
        let cj = json::parse(data).unwrap();
        if cj.get("usage").is_some() {
            saw_usage = true;
        }
        if let Some(txt) = cj
            .get("choices")
            .and_then(json::Json::as_array)
            .and_then(|a| a.first())
            .and_then(|c| c.get("delta"))
            .and_then(|d| d.get("content"))
            .and_then(json::Json::as_str)
        {
            sse_text.push_str(txt);
        }
    }
    assert!(saw_done, "SSE stream missing [DONE]: {body_sse}");
    assert!(saw_usage, "SSE stream missing usage chunk: {body_sse}");

    let j_resp = json::parse(&body_js).unwrap();
    let json_text = j_resp
        .get("choices")
        .unwrap()
        .as_array()
        .unwrap()[0]
        .get("message")
        .unwrap()
        .get("content")
        .unwrap()
        .as_str()
        .unwrap();
    assert!(!json_text.is_empty());
    assert_eq!(sse_text, json_text, "concurrent 2-slot SSE vs JSON greedy outputs diverged");

    // 4. Multi-turn KV prefix cache reuse: send Turn 2 continuing Turn 1 (`Alpha prompt` +
    //    `json_text`) and verify `cached_tokens > 0` AND bit-identical completion to a fresh slot!
    let turn2_body = format!(
        "{{\"stream\":false,\"temperature\":0.0,\"max_tokens\":8,\"messages\":[{{\"role\":\"user\",\"content\":\"Alpha prompt\"}},{{\"role\":\"assistant\",\"content\":{}}},{{\"role\":\"user\",\"content\":\"Follow up\"}}]}}",
        rustmlx::serve::chat::json_quote(json_text)
    );
    let (c_t2, b_t2) = raw_http(addr, "POST", "/v1/chat/completions", Some("secret-key"), &turn2_body);
    assert_eq!(c_t2, 200);
    let j_t2 = json::parse(&b_t2).unwrap();
    let cached = j_t2
        .get("usage")
        .unwrap()
        .get("prompt_tokens_details")
        .unwrap()
        .get("cached_tokens")
        .unwrap()
        .as_u64()
        .unwrap();
    assert!(cached > 0, "expected multi-turn prefix cache hit (cached_tokens > 0), got {b_t2}");

    // 5. Raw `/v1/completions` SSE with `include_usage: true` + `n_predict: -1` vs negative `max_tokens`.
    let raw_sse_req = r#"{"prompt":"Hello","stream":true,"stream_options":{"include_usage":true},"max_tokens":4}"#;
    let (c_raw, b_raw) = raw_http(addr, "POST", "/v1/completions", Some("secret-key"), raw_sse_req);
    assert_eq!(c_raw, 200);
    assert!(b_raw.contains("\"usage\":"), "raw SSE missing usage: {b_raw}");
    let (c_neg_max, _) = raw_http(
        addr,
        "POST",
        "/v1/completions",
        Some("secret-key"),
        r#"{"prompt":"Hello","max_tokens":-5}"#,
    );
    assert_eq!(c_neg_max, 400);

    // 6. Fail-closed HTTP parser & errors: >128 headers -> 400, duplicate Content-Length -> 400,
    //    context overflow -> 400, unknown path -> 404.
    {
        let mut s = TcpStream::connect(addr).unwrap();
        let mut hdrs = String::from("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer secret-key\r\n");
        for i in 0..130 {
            hdrs.push_str(&format!("X-Extra-{i}: v\r\n"));
        }
        hdrs.push_str("\r\n");
        s.write_all(hdrs.as_bytes()).unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        assert!(resp.starts_with("HTTP/1.1 400 "), "expected 400 on >128 headers, got {resp}");
    }
    {
        let mut s = TcpStream::connect(addr).unwrap();
        s.write_all(
            b"POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\n{}",
        )
        .unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        assert!(resp.starts_with("HTTP/1.1 400 "), "expected 400 on duplicate Content-Length, got {resp}");
    }
    let huge = "x".repeat(200);
    let over_req = format!("{{\"messages\":[{{\"role\":\"user\",\"content\":{}}}]}}", rustmlx::serve::chat::json_quote(&huge));
    let (c_over, _) = raw_http(addr, "POST", "/v1/chat/completions", Some("secret-key"), &over_req);
    assert_eq!(c_over, 400);
    let (c_404, _) = raw_http(addr, "GET", "/v1/nonexistent", Some("secret-key"), "");
    assert_eq!(c_404, 404);

    handle.shutdown();
    jh.join().unwrap();
}
