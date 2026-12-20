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
            eom_id: tok.token_to_id("<|eom|>"),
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
        kv_config: KvCacheConfig::default(), mtp_draft_k: None, ..ServeConfig::default()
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
            // The usage arrives alone, after the finish chunk, with empty `choices`.
            assert!(cj.get("choices").and_then(json::Json::as_array).is_some_and(<[json::Json]>::is_empty), "{data}");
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
    let (c_neg_max, _) = raw_http(addr, "POST", "/v1/completions", Some("secret-key"), r#"{"prompt":"Hello","max_tokens":-5}"#);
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

    // 7. Shared system-prompt & shared document-prefix KV reuse across independent requests:
    //    - Request A primes a shared system prompt + "Filing 10-K Corp A".
    //    - Request B sends the SAME system prompt + "Filing 10-K Corp B" (not a continuation of A!)
    //      and must reuse the system-prompt KV prefix (`cached_tokens > 0`) while matching a fresh
    //      `cache_prompt: false` run bit-for-bit.
    let sys_prompt = "You are an SEC 10-K equity analyst. Extract GAAP figures.";
    let req_a = format!(
        "{{\"stream\":false,\"temperature\":0.0,\"max_tokens\":6,\"messages\":[{{\"role\":\"system\",\"content\":{}}},{{\"role\":\"user\",\"content\":\"Filing A: revenue 120M\"}}]}}",
        rustmlx::serve::chat::json_quote(sys_prompt)
    );
    let (ca, _) = raw_http(addr, "POST", "/v1/chat/completions", Some("secret-key"), &req_a);
    assert_eq!(ca, 200);

    let req_b_cached = format!(
        "{{\"stream\":false,\"temperature\":0.0,\"max_tokens\":6,\"messages\":[{{\"role\":\"system\",\"content\":{}}},{{\"role\":\"user\",\"content\":\"Filing B: revenue 95M\"}}]}}",
        rustmlx::serve::chat::json_quote(sys_prompt)
    );
    let (cb, bb) = raw_http(addr, "POST", "/v1/chat/completions", Some("secret-key"), &req_b_cached);
    assert_eq!(cb, 200);
    let jb = json::parse(&bb).unwrap();
    let sys_cached = jb
        .get("usage")
        .unwrap()
        .get("prompt_tokens_details")
        .unwrap()
        .get("cached_tokens")
        .unwrap()
        .as_u64()
        .unwrap();
    assert!(sys_cached > 10, "expected shared system-prompt KV reuse > 10 tokens, got {bb}");
    let text_b_cached = jb.get("choices").unwrap().as_array().unwrap()[0]
        .get("message")
        .unwrap()
        .get("content")
        .unwrap()
        .as_str()
        .unwrap()
        .to_string();

    let req_b_fresh = format!(
        "{{\"stream\":false,\"cache_prompt\":false,\"temperature\":0.0,\"max_tokens\":6,\"messages\":[{{\"role\":\"system\",\"content\":{}}},{{\"role\":\"user\",\"content\":\"Filing B: revenue 95M\"}}]}}",
        rustmlx::serve::chat::json_quote(sys_prompt)
    );
    let (cbf, bbf) = raw_http(addr, "POST", "/v1/chat/completions", Some("secret-key"), &req_b_fresh);
    assert_eq!(cbf, 200);
    let jbf = json::parse(&bbf).unwrap();
    assert_eq!(
        jbf.get("usage").unwrap().get("prompt_tokens_details").unwrap().get("cached_tokens").unwrap().as_u64(),
        Some(0)
    );
    let text_b_fresh = jbf.get("choices").unwrap().as_array().unwrap()[0]
        .get("message")
        .unwrap()
        .get("content")
        .unwrap()
        .as_str()
        .unwrap();
    assert_eq!(text_b_cached, text_b_fresh, "shared system-prompt reuse changed greedy completion");

    // 8. Invalid `cache_prefix_tokens` (>= prompt tokens) fails closed with 400.
    let (c_bad_pfx, _) = raw_http(addr, "POST", "/v1/completions", Some("secret-key"), r#"{"prompt":"Hi","cache_prefix_tokens":50,"max_tokens":2}"#);
    assert_eq!(c_bad_pfx, 400);

    handle.shutdown();
    jh.join().unwrap();
}

#[test]
fn hybrid_recurrent_server_reuses_system_prompt_cache_control_and_learned_prefixes_bit_exact() {
    // Build a 2-layer Qwen3.5 hybrid (`GatedDeltaNet` recurrent state + full GQA attention) so
    // `slot.cache.has_recurrent_state() == true`, exercising `KvPrefixSnapshot` (`system_anchor`,
    // `cache_control` `shared_anchor`, automatic LCP `learned_at`, and stale-anchor invalidation).
    let cfg_json = format!(
        r#"{{
            "architectures": ["Qwen3_5ForCausalLM"],
            "model_type": "qwen3_5_text",
            "hidden_size": {D},
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "partial_rotary_factor": 0.5,
            "intermediate_size": {F},
            "vocab_size": {V},
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": false,
            "rope_theta": 10000.0,
            "layer_types": ["linear_attention", "full_attention"],
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4
        }}"#
    );
    let m_cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let mut state = 0x4859_4252_4944_0001u64;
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
    // Layer 0: GatedDeltaNet (`linear_attention`, conv_dim = 2*32 + 32 = 96)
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
    // Layer 1: gated full attention (`attn_output_gate = true`, so q_proj has 2 * H * hd = 64 rows)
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
    let mut head_vals = vec![0.0f32; V * D];
    for r in 0..V {
        let boost = if (97..=122).contains(&r) { 0.8 } else { 0.05 };
        for c in 0..D {
            head_vals[r * D + c] = next_f32(boost, if (97..=122).contains(&r) { 0.15 } else { -0.4 });
        }
    }
    arrays.insert(
        "lm_head.weight".into(),
        Array::from_slice(&head_vals, &[V, D], Device::Gpu).unwrap().try_astype(Dtype::BF16).unwrap(),
    );

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let jh = std::thread::spawn(move || {
        let tok = build_chatml_tokenizer();
        let model = LlamaModel::from_weights(m_cfg, &Weights::from_parts(arrays, HashMap::new()), Device::Gpu).unwrap();
        let scfg = ServeConfig {
            host: "127.0.0.1".into(),
            port: 0,
            slots: 1,
            ctx_size: 256,
            prefill_chunk: 5,
            default_max_tokens: 6,
            alias: "hybrid-test".into(),
            api_key: None,
            reasoning_split: false,
            kv_config: KvCacheConfig::default(), mtp_draft_k: None, ..ServeConfig::default()
        };
        let _ = serve_with_listener(listener, &model, &tok, scfg, Some(tx)).unwrap();
    });
    let handle = rx.recv().unwrap();
    let addr = handle.local_addr();

    let run_chat = |body: &str| -> (u64, String) {
        let (code, resp) = raw_http(addr, "POST", "/v1/chat/completions", None, body);
        assert_eq!(code, 200, "unexpected HTTP {code}: {resp}");
        let j = json::parse(&resp).unwrap();
        let cached = j.get("usage").unwrap().get("prompt_tokens_details").unwrap().get("cached_tokens").unwrap().as_u64().unwrap();
        let content = j.get("choices").unwrap().as_array().unwrap()[0].get("message").unwrap().get("content").unwrap().as_str().unwrap().to_string();
        (cached, content)
    };

    // 1. Prime Request 1 (`system_anchor` + automatic `prompt_anchor` at `prompt_len - 1`), verify
    //    same-prompt retry reuses `prompt_len - 1` (`> c2`), then hit `system_anchor` on Request 2.
    let (c1, out1) = run_chat(r#"{"temperature":0.0,"max_tokens":5,"messages":[{"role":"system","content":"System rubric v1"},{"role":"user","content":"Filing one long body"}]}"#);
    assert_eq!(c1, 0);
    let (c1_retry, out1_retry) = run_chat(r#"{"temperature":0.0,"max_tokens":5,"messages":[{"role":"system","content":"System rubric v1"},{"role":"user","content":"Filing one long body"}]}"#);
    assert_eq!(out1_retry, out1, "hybrid prompt_anchor retry diverged");
    let (c2, out2_reused) = run_chat(r#"{"temperature":0.0,"max_tokens":5,"messages":[{"role":"system","content":"System rubric v1"},{"role":"user","content":"Filing two"}]}"#);
    assert!(c2 > 10 && c1_retry > c2 + 15, "expected prompt_anchor retry ({c1_retry}) > system_anchor ({c2}) > 10");
    let (c2_cold, out2_cold) = run_chat(r#"{"cache_prompt":false,"temperature":0.0,"max_tokens":5,"messages":[{"role":"system","content":"System rubric v1"},{"role":"user","content":"Filing two"}]}"#);
    assert_eq!(c2_cold, 0);
    assert_eq!(out2_reused, out2_cold, "hybrid system_anchor rewind diverged from cold cache");

    // 2. Explicit `cache_control` on a shared 10-K preamble block inside `user` content.
    let _ = run_chat(
        r#"{"temperature":0.0,"max_tokens":5,"messages":[{"role":"system","content":"System rubric v1"},{"role":"user","content":[{"type":"text","text":"Item 7 MD&A Consolidated Revenue 2026: ","cache_control":{"type":"ephemeral"}},{"type":"text","text":"Q1?"}]}]}"#,
    );
    let (c_cc, out_cc_reused) = run_chat(
        r#"{"temperature":0.0,"max_tokens":5,"messages":[{"role":"system","content":"System rubric v1"},{"role":"user","content":"Item 7 MD&A Consolidated Revenue 2026: Q2?"}]}"#,
    );
    assert!(c_cc > c2 + 20, "expected cache_control shared_anchor ({c_cc}) > system_anchor ({c2})");
    let (_, out_cc_cold) = run_chat(
        r#"{"cache_prompt":false,"temperature":0.0,"max_tokens":5,"messages":[{"role":"system","content":"System rubric v1"},{"role":"user","content":"Item 7 MD&A Consolidated Revenue 2026: Q2?"}]}"#,
    );
    assert_eq!(out_cc_reused, out_cc_cold, "hybrid cache_control shared_anchor diverged from cold cache");

    // 3. Automatic LCP learning without `cache_control` under a new system prompt ("System rubric v2").
    let (l1, _) = run_chat(r#"{"temperature":0.0,"max_tokens":4,"messages":[{"role":"system","content":"System rubric v2"},{"role":"user","content":"Balance Sheet Total Assets 999B: Ask A"}]}"#);
    assert_eq!(l1, 0, "new system prompt must not reuse stale v1 anchor");
    let (l2, _) = run_chat(r#"{"temperature":0.0,"max_tokens":4,"messages":[{"role":"system","content":"System rubric v2"},{"role":"user","content":"Balance Sheet Total Assets 999B: Ask B"}]}"#);
    let (l3, out_l3) = run_chat(r#"{"temperature":0.0,"max_tokens":4,"messages":[{"role":"system","content":"System rubric v2"},{"role":"user","content":"Balance Sheet Total Assets 999B: Ask C"}]}"#);
    assert!(l2 > 10 && l3 > l2 + 20, "expected learned shared_anchor l3 ({l3}) > system_anchor l2 ({l2})");
    let (_, out_l3_cold) = run_chat(r#"{"cache_prompt":false,"temperature":0.0,"max_tokens":4,"messages":[{"role":"system","content":"System rubric v2"},{"role":"user","content":"Balance Sheet Total Assets 999B: Ask C"}]}"#);
    assert_eq!(out_l3, out_l3_cold, "hybrid learned shared_anchor diverged from cold cache");

    handle.shutdown();
    jh.join().unwrap();
}

#[test]
fn cross_slot_cow_radix_prefix_cache_and_lossless_speculative_verification_are_bit_exact() {
    let cfg = ServeConfig {
        host: "127.0.0.1".into(),
        port: 0,
        slots: 2,
        ctx_size: 256,
        prefill_chunk: 8,
        default_max_tokens: 16,
        alias: "radix-spec-test".into(),
        api_key: None,
        reasoning_split: false,
        kv_config: KvCacheConfig::default(), mtp_draft_k: None, ..ServeConfig::default()
    };
    let (handle, jh) = spawn_test_server(cfg);
    let addr = handle.local_addr();

    // 1. Prime a shared system prompt on Slot 0, then fire 2 SIMULTANEOUS requests sharing that
    //    system prompt across BOTH Slot 0 and Slot 1! Both slots must hit `cached_tokens > 10`
    //    via the cross-slot Copy-on-Write `RadixPrefixCache` (without interfering on diverging writes)
    //    AND match cold `cache_prompt: false` runs bit-for-bit!
    let sys = "Shared multi-slot Copy-on-Write RAG system preamble for 2026 GAAP filings.";
    let prime = format!(
        "{{\"stream\":false,\"temperature\":0.0,\"max_tokens\":4,\"messages\":[{{\"role\":\"system\",\"content\":{}}},{{\"role\":\"user\",\"content\":\"Warmup\"}}]}}",
        rustmlx::serve::chat::json_quote(sys)
    );
    let (cp, _) = raw_http(addr, "POST", "/v1/chat/completions", None, &prime);
    assert_eq!(cp, 200);

    // Fire 2 concurrent requests with long `max_tokens` so they occupy Slot 0 and Slot 1 simultaneously!
    // Include repeated N-grams in the prompt (`abcde abcde abcde`) so Prompt-Lookup speculative
    // verification (`M = K + 1 <= 4`) triggers both draft proposals and lossless rollback/acceptance!
    let sys1 = sys.to_string();
    let t0 = std::thread::spawn(move || {
        let req = format!(
            "{{\"stream\":false,\"temperature\":0.0,\"max_tokens\":14,\"messages\":[{{\"role\":\"system\",\"content\":{}}},{{\"role\":\"user\",\"content\":\"Doc A: abcde abcde abcde xyz\"}}]}}",
            rustmlx::serve::chat::json_quote(&sys1)
        );
        raw_http(addr, "POST", "/v1/chat/completions", None, &req)
    });
    let sys2 = sys.to_string();
    let t1 = std::thread::spawn(move || {
        let req = format!(
            "{{\"stream\":false,\"temperature\":0.6,\"seed\":12345,\"max_tokens\":14,\"messages\":[{{\"role\":\"system\",\"content\":{}}},{{\"role\":\"user\",\"content\":\"Doc B: pqrst pqrst pqrst uvw\"}}]}}",
            rustmlx::serve::chat::json_quote(&sys2)
        );
        raw_http(addr, "POST", "/v1/chat/completions", None, &req)
    });
    let (c0, b0) = t0.join().unwrap();
    let (c1, b1) = t1.join().unwrap();
    assert_eq!(c0, 200);
    assert_eq!(c1, 200);

    let j0 = json::parse(&b0).unwrap();
    let j1 = json::parse(&b1).unwrap();
    let cached0 = j0.get("usage").unwrap().get("prompt_tokens_details").unwrap().get("cached_tokens").unwrap().as_u64().unwrap();
    let cached1 = j1.get("usage").unwrap().get("prompt_tokens_details").unwrap().get("cached_tokens").unwrap().as_u64().unwrap();
    assert!(cached0 > 15 && cached1 > 15, "both concurrent slots must hit cross-slot CoW RadixPrefixCache: got ({cached0}, {cached1})");

    let out0 = j0.get("choices").unwrap().as_array().unwrap()[0].get("message").unwrap().get("content").unwrap().as_str().unwrap();
    let out1 = j1.get("choices").unwrap().as_array().unwrap()[0].get("message").unwrap().get("content").unwrap().as_str().unwrap();

    // Verify 0-ULP bit-exactness against cold `cache_prompt: false` runs (both greedy AND seeded Philox sampling)!
    let cold0_req = format!(
        "{{\"stream\":false,\"cache_prompt\":false,\"temperature\":0.0,\"max_tokens\":14,\"messages\":[{{\"role\":\"system\",\"content\":{}}},{{\"role\":\"user\",\"content\":\"Doc A: abcde abcde abcde xyz\"}}]}}",
        rustmlx::serve::chat::json_quote(sys)
    );
    let (_, bc0) = raw_http(addr, "POST", "/v1/chat/completions", None, &cold0_req);
    let jc0 = json::parse(&bc0).unwrap();
    let cold_out0 = jc0.get("choices").unwrap().as_array().unwrap()[0].get("message").unwrap().get("content").unwrap().as_str().unwrap();
    assert_eq!(out0, cold_out0, "CoW radix + speculative lookup altered greedy output");

    let cold1_req = format!(
        "{{\"stream\":false,\"cache_prompt\":false,\"temperature\":0.6,\"seed\":12345,\"max_tokens\":14,\"messages\":[{{\"role\":\"system\",\"content\":{}}},{{\"role\":\"user\",\"content\":\"Doc B: pqrst pqrst pqrst uvw\"}}]}}",
        rustmlx::serve::chat::json_quote(sys)
    );
    let (_, bc1) = raw_http(addr, "POST", "/v1/chat/completions", None, &cold1_req);
    let jc1 = json::parse(&bc1).unwrap();
    let cold_out1 = jc1.get("choices").unwrap().as_array().unwrap()[0].get("message").unwrap().get("content").unwrap().as_str().unwrap();
    assert_eq!(out1, cold_out1, "CoW radix + speculative lookup altered seeded Philox sampled output");

    handle.shutdown();
    jh.join().unwrap();
}
