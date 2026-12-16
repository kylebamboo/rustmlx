//! Integration tests for Wave 1.3 + Rank 8 Agentic Stack (`docs/FP_CONTRACT_GRAMMAR_MASK.md`):
//! - Generic byte-level GBNF & fail-closed JSON Schema PDA (`response_format`: `json_object` & `json_schema`)
//! - Sign-preserving `Array::try_where` (`-0.0` & `+inf` preservation, `GPU == CPU` 0-ULP)
//! - Lazy activation across `<think>...</think>` chain-of-thought channels
//! - Rank 8 forced-token batched fast-forward (`peek_forced_run` + `0-ULP` parity vs token-by-token)
//! - 3-family native Tool Calling (Qwen2.5/3/3.5 JSON `<tool_call>`, Qwen4 XML `<tool_call><function=...>`,
//!   Llama 3/4 `<|python_tag|>`) with streaming `tool_calls` SSE deltas
//! - Anthropic Messages API (`POST /v1/messages` JSON + multi-event SSE, `POST /v1/messages/count_tokens`)

#![allow(clippy::unwrap_used, clippy::expect_used)]

use rustmlx::gguf::{ArrayValue, Header, Value};
use rustmlx::grammar::{
    GrammarActivation, GrammarSession, MaskStep, VocabByteTrie, compile_gbnf, compile_json_schema,
};
use rustmlx::json::{self, Json};
use rustmlx::kvcache::KvCacheConfig;
use rustmlx::nn::{Config, LlamaModel, Weights};
use rustmlx::serve::tools::{ToolDef, ToolFamily, ToolStreamParser};
use rustmlx::serve::{ServeConfig, ShutdownHandle, serve_with_listener};
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{Array, Device, Dtype};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc;

const V: usize = 266;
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

fn build_agentic_tokenizer() -> Tokenizer {
    let mut tokens: Vec<String> = (0u8..=255).map(|b| gpt2_byte_char(b).to_string()).collect();
    let mut types = vec![1i32; 256];
    for sp in [
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<|endoftext|>",
        "<|python_tag|>",
        "<tool_call>",
        "</tool_call>",
        "<extra0>",
        "<extra1>",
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
    let mut state = 0x9988_7766_5544_3322u64;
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
        let a = Array::from_slice(&vals, shape, dev)
            .unwrap()
            .try_astype(Dtype::BF16)
            .unwrap();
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
        let boost = if (48..=122).contains(&r) { 0.8 } else { 0.05 };
        for c in 0..D {
            head_vals[r * D + c] = next_f32(boost, if (48..=122).contains(&r) { 0.2 } else { -0.3 });
        }
    }
    let hw = Array::from_slice(&head_vals, &[V, D], dev)
        .unwrap()
        .try_astype(Dtype::BF16)
        .unwrap();
    arrays.insert("lm_head.weight".into(), hw);
    LlamaModel::from_weights(cfg, &Weights::from_arrays(arrays), dev).unwrap()
}

fn http_raw(addr: std::net::SocketAddr, path: &str, body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nx-api-key: test-key\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    s.write_all(req.as_bytes()).unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (hdr, resp_body) = resp.split_once("\r\n\r\n").unwrap();
    let status: u16 = hdr
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    (status, resp_body.to_string())
}

#[test]
fn grammar_pda_sign_preserving_mask_fail_closed_and_forced_fast_forward() {
    let tok = build_agentic_tokenizer();
    let stop_ids = [257u32, 260u32];
    let trie = VocabByteTrie::build(&tok, &stop_ids, V).unwrap();

    // 1. Fail-closed refusal on unsupported JSON Schema keywords
    for bad_kw in [
        r#"{"type":"string","pattern":"^[a-z]+$"}"#,
        r#"{"type":"number","multipleOf":5}"#,
        r#"{"allOf":[{"type":"object"}]}"#,
        r#"{"$ref":"https://example.com/schema.json"}"#,
    ] {
        let j = json::parse(bad_kw).unwrap();
        assert!(
            compile_json_schema(&j).is_err(),
            "expected fail-closed error for {bad_kw}"
        );
    }

    // 2. Sign-preserving `try_where` (`-0.0` stays `-0.0` on allowed token, `+inf` on disallowed
    //    token becomes `-inf` instead of `NaN`, and GPU == CPU 0-ULP!)
    let g = compile_gbnf("root ::= \"a\" | \"b\"").unwrap();
    let mut raw_logits = vec![1.25f32; V];
    raw_logits[b'a' as usize] = -0.0f32;
    raw_logits[b'z' as usize] = f32::INFINITY; // disallowed: additive `+ (-inf)` would yield NaN!

    let mask_bits = |dev: Device| -> Vec<u32> {
        let mut sess = GrammarSession::new(&g, GrammarActivation::OnAnswerStart, true, V).unwrap();
        let arr = Array::from_slice(&raw_logits, &[1, V], dev).unwrap();
        match sess.mask_logits(&arr, &trie).unwrap() {
            Some(MaskStep::Masked(m)) => m.to_bits().unwrap(),
            _ => panic!("expected Masked"),
        }
    };
    let bg = mask_bits(Device::Gpu);
    let bc = mask_bits(Device::Cpu);
    assert_eq!(bg, bc, "grammar mask_logits GPU != CPU 0-ULP");
    assert_eq!(
        bg[b'a' as usize],
        (-0.0f32).to_bits(),
        "-0.0 sign bit must be preserved untouched"
    );
    assert_eq!(
        bg[b'z' as usize],
        f32::NEG_INFINITY.to_bits(),
        "disallowed +inf must become -inf, not NaN"
    );

    // 3. Rank 8 forced-token lookahead chain on fixed JSON keys (`{"status":"ok"}` after `{`)
    let schema = json::parse(
        r#"{"type":"object","properties":{"status":{"const":"ok"}},"required":["status"],"additionalProperties":false}"#,
    )
    .unwrap();
    let gs_compiled = compile_json_schema(&schema).unwrap();
    // With zero-whitespace GBNF `root ::= "{\"status\":\"ok\"}"`, every single byte after `{` is forced!
    let exact_g = compile_gbnf(r#"root ::= "{\"status\":\"ok\"}""#).unwrap();
    let sess = GrammarSession::new(&exact_g, GrammarActivation::OnAnswerStart, true, V).unwrap();
    let forced = sess.peek_forced_run(&trie, 32).unwrap();
    let decoded = tok.decode(&forced, true).unwrap();
    assert_eq!(decoded, r#"{"status":"ok"}"#);
    let _ = gs_compiled.start_state().unwrap();

    // 4. Lazy activation across `<think>...</think>` + special token `<think>`/`</think>`/`<tool_call>` handling
    let mut lazy = GrammarSession::new(&exact_g, GrammarActivation::OnAnswerStart, false, V).unwrap();
    assert!(!lazy.is_active());
    lazy.update_activation(false, "");
    assert!(!lazy.is_active());
    lazy.update_activation(true, "");
    assert!(lazy.is_active());

    // Special token `<tool_call>` (token_type == 3) must be indexed in `VocabByteTrie`
    let tc_id = tok.token_to_id("<tool_call>").unwrap();
    assert_eq!(trie.bytes_of_token(tc_id), b"<tool_call>");

    // Special `<think>` / `</think>` tokens must split reasoning/content cleanly in `TokenStreamDecoder`
    let think_open = tok.token_to_id("<think>").unwrap();
    let think_close = tok.token_to_id("</think>").unwrap();
    let mut dec = rustmlx::serve::chat::TokenStreamDecoder::new(
        rustmlx::serve::chat::ThoughtProtocol::XmlThink { prefilled_open: false },
        true,
        Vec::new(),
    );
    assert_eq!(dec.answer_preamble_allowlist(&tok), Some((false, vec![think_open])));
    let _ = dec.push_token(&tok, &[257], think_open).unwrap();
    assert_eq!(dec.answer_preamble_allowlist(&tok), None);
    let r_step = dec.push_token(&tok, &[257], u32::from(b'x')).unwrap();
    assert_eq!(r_step.reasoning_delta, "x");
    assert_eq!(r_step.content_delta, "");
    let _ = dec.push_token(&tok, &[257], think_close).unwrap();
    assert_eq!(dec.answer_preamble_allowlist(&tok), Some((true, Vec::new())));
    let c_step = dec.push_token(&tok, &[257], u32::from(b'{')).unwrap();
    assert_eq!(c_step.content_delta, "{");
    assert_eq!(dec.answer_preamble_allowlist(&tok), Some((false, Vec::new())));

    // 5. DoS & fail-closed grammar hardening checks
    let deep_parens = format!("root ::= {}\"a\"{}", "(".repeat(80), ")".repeat(80));
    assert!(compile_gbnf(&deep_parens).is_err());
    assert!(compile_gbnf(r#"root ::= ((((("a"{64}){64}){64}){64}){64})"#).is_err());
    assert!(compile_gbnf("root ::= [^é]").is_err());
    let open_tuple = json::parse(r#"{"type":"array","prefixItems":[{"type":"number"}]}"#).unwrap();
    assert!(compile_json_schema(&open_tuple).is_err());
    let missing_req = json::parse(
        r#"{"type":"object","required":["id"],"additionalProperties":true}"#,
    )
    .unwrap();
    assert!(compile_json_schema(&missing_req).is_err());
}

#[test]
fn three_family_tool_stream_parsers_and_type_coercion() {
    let weather_schema = json::parse(
        r#"{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"metric":{"type":"boolean"}}}"#,
    )
    .unwrap();
    let defs = vec![ToolDef {
        name: "get_weather".into(),
        description: "Weather lookup".into(),
        parameters: weather_schema,
        strict: false,
    }];

    // 1. Qwen2.5 / Qwen3 / Qwen3.5 JSON `<tool_call>`
    let mut p_q3 = ToolStreamParser::new(true, ToolFamily::QwenJson, defs.clone(), 1);
    let (c1, d1) = p_q3.push("Checking weather: <tool_");
    assert_eq!(c1, "Checking weather: ");
    assert!(d1.is_empty()); // held back!
    let (c2, d2) = p_q3.push("call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"NYC\",\"days\":3}}\n</tool_call>");
    assert_eq!(c2, "");
    assert_eq!(d2.len(), 2);
    assert_eq!(p_q3.completed_calls()[0].name, "get_weather");
    assert_eq!(
        p_q3.completed_calls()[0].arguments_json,
        r#"{"city":"NYC","days":3}"#
    );

    // 2. Qwen4 XML `<tool_call><function=...><parameter=...>...</tool_call>` with type coercion!
    let mut p_q4 = ToolStreamParser::new(true, ToolFamily::Qwen4Xml, defs.clone(), 2);
    let (cq4, dq4) = p_q4.push(
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nSan Francisco\n</parameter>\n<parameter=days>\n5\n</parameter>\n<parameter=metric>\ntrue\n</parameter>\n</function>\n</tool_call>",
    );
    assert_eq!(cq4, "");
    assert_eq!(dq4.len(), 2);
    assert_eq!(p_q4.completed_calls()[0].name, "get_weather");
    assert_eq!(
        p_q4.completed_calls()[0].arguments_json,
        r#"{"city":"San Francisco","days":5,"metric":true}"#
    );

    // 3. Llama 3 / Llama 4 `<|python_tag|>`
    let mut p_l4 = ToolStreamParser::new(true, ToolFamily::LlamaPythonTag, defs, 3);
    let (cl4, dl4) = p_l4.push(
        "<|python_tag|>{\"name\":\"get_weather\",\"parameters\":{\"city\":\"Tokyo\",\"days\":2}}",
    );
    assert_eq!(cl4, "");
    assert_eq!(dl4.len(), 2);
    assert_eq!(p_l4.completed_calls()[0].name, "get_weather");
    assert_eq!(
        p_l4.completed_calls()[0].arguments_json,
        r#"{"city":"Tokyo","days":2}"#
    );
}

#[test]
fn serve_schema_constrained_json_tool_calls_and_anthropic_messages_api() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (ready_tx, ready_rx) = mpsc::channel::<ShutdownHandle>();
    let server_thread = std::thread::spawn(move || {
        let tok = build_agentic_tokenizer();
        let model = build_tiny_model(Device::Gpu);
        let cfg = ServeConfig {
            slots: 2,
            ctx_size: 2048,
            prefill_chunk: 128,
            default_max_tokens: 64,
            alias: "qwen3-agentic".into(),
            api_key: Some("test-key".into()),
            kv_config: KvCacheConfig::default(),
            ..ServeConfig::default()
        };
        let (_h, res) = serve_with_listener(listener, &model, &tok, cfg, Some(ready_tx)).unwrap();
        res.unwrap();
    });

    let handle = ready_rx.recv().unwrap();
    let addr = handle.local_addr();

    // 1. OpenAI `response_format: json_schema` guarantees valid schema-conforming JSON!
    let (st_js, body_js) = http_raw(
        addr,
        "/v1/chat/completions",
        r#"{
            "messages":[{"role":"user","content":"Output status JSON"}],
            "max_tokens":96,
            "temperature":0.0,
            "response_format":{
                "type":"json_schema",
                "json_schema":{
                    "name":"status_resp",
                    "strict":true,
                    "schema":{
                        "type":"object",
                        "properties":{
                            "ok":{"type":"boolean"},
                            "mode":{"enum":["fast","exact"]}
                        },
                        "required":["ok","mode"],
                        "additionalProperties":false
                    }
                }
            }
        }"#,
    );
    assert_eq!(st_js, 200, "body={body_js}");
    let j_js = json::parse(&body_js).unwrap();
    let content_str = j_js.get("choices").unwrap().as_array().unwrap()[0]
        .get("message")
        .unwrap()
        .get("content")
        .unwrap()
        .as_str()
        .unwrap();
    let parsed_out = json::parse(content_str).expect("constrained output must be valid JSON");
    assert!(parsed_out.get("ok").unwrap().as_bool().is_some());
    let mode_val = parsed_out.get("mode").unwrap().as_str().unwrap();
    assert!(mode_val == "fast" || mode_val == "exact");

    // 2. Fail-closed HTTP 400 on unsupported JSON Schema keyword (`pattern`)
    let (st_bad, _) = http_raw(
        addr,
        "/v1/chat/completions",
        r#"{
            "messages":[{"role":"user","content":"hi"}],
            "response_format":{"type":"json_schema","json_schema":{"schema":{"type":"string","pattern":"^a+$"}}}
        }"#,
    );
    assert_eq!(st_bad, 400);

    // 3. Forced `tool_choice` with `strict: true` produces structured `tool_calls` and `finish_reason: "tool_calls"`!
    let (st_tc, body_tc) = http_raw(
        addr,
        "/v1/chat/completions",
        r#"{
            "messages":[{"role":"user","content":"Call ping"}],
            "max_tokens":96,
            "tools":[{
                "type":"function",
                "function":{
                    "name":"ping_host",
                    "description":"Ping a host",
                    "strict":true,
                    "parameters":{
                        "type":"object",
                        "properties":{"host":{"enum":["local","edge"]}},
                        "required":["host"],
                        "additionalProperties":false
                    }
                }
            }],
            "tool_choice":{"type":"function","function":{"name":"ping_host"}}
        }"#,
    );
    assert_eq!(st_tc, 200, "tool body={body_tc}");
    let j_tc = json::parse(&body_tc).unwrap();
    let ch0 = &j_tc.get("choices").unwrap().as_array().unwrap()[0];
    assert_eq!(ch0.get("finish_reason").unwrap().as_str(), Some("tool_calls"));
    let tcs = ch0.get("message").unwrap().get("tool_calls").unwrap().as_array().unwrap();
    assert_eq!(tcs.len(), 1);
    let fn_obj = tcs[0].get("function").unwrap();
    assert_eq!(fn_obj.get("name").unwrap().as_str(), Some("ping_host"));
    let args_parsed = json::parse(fn_obj.get("arguments").unwrap().as_str().unwrap()).unwrap();
    let host_v = args_parsed.get("host").unwrap().as_str().unwrap();
    assert!(host_v == "local" || host_v == "edge");

    // 4. Anthropic `POST /v1/messages/count_tokens` + `POST /v1/messages` (JSON + SSE + `tool_use`)
    let (st_ct, body_ct) = http_raw(
        addr,
        "/v1/messages/count_tokens",
        r#"{"model":"claude-local","system":"Be concise.","messages":[{"role":"user","content":"Hello"}]}"#,
    );
    assert_eq!(st_ct, 200);
    assert!(json::parse(&body_ct).unwrap().get("input_tokens").unwrap().as_u64().unwrap() > 0);

    let (st_anth, body_anth) = http_raw(
        addr,
        "/v1/messages",
        r#"{
            "model":"claude-local",
            "max_tokens":96,
            "tools":[{
                "name":"get_status",
                "description":"Get status",
                "strict":true,
                "input_schema":{
                    "type":"object",
                    "properties":{"env":{"const":"prod"}},
                    "required":["env"],
                    "additionalProperties":false
                }
            }],
            "tool_choice":{"type":"tool","name":"get_status"},
            "messages":[{"role":"user","content":"Check prod"}]
        }"#,
    );
    assert_eq!(st_anth, 200, "anth={body_anth}");
    let j_anth = json::parse(&body_anth).unwrap();
    assert_eq!(j_anth.get("stop_reason").unwrap().as_str(), Some("tool_use"));
    let blocks = j_anth.get("content").unwrap().as_array().unwrap();
    let tu = blocks
        .iter()
        .find(|b| b.get("type").and_then(Json::as_str) == Some("tool_use"))
        .expect("expected tool_use block");
    assert_eq!(tu.get("name").unwrap().as_str(), Some("get_status"));
    assert_eq!(
        tu.get("input").unwrap().get("env").unwrap().as_str(),
        Some("prod")
    );

    // Anthropic streaming SSE check
    let (st_sse, sse_raw) = http_raw(
        addr,
        "/v1/messages",
        r#"{"model":"claude-local","max_tokens":8,"stream":true,"messages":[{"role":"user","content":"Hi"}]}"#,
    );
    assert_eq!(st_sse, 200);
    assert!(sse_raw.contains("event: message_start"));
    assert!(sse_raw.contains("event: content_block_start"));
    assert!(sse_raw.contains("event: message_delta"));
    assert!(sse_raw.contains("event: message_stop"));

    handle.shutdown();
    server_thread.join().unwrap();
}

#[test]
fn json_object_and_utf8_subtree_bulk_accept_match_bruteforce_oracle_bit_for_bit() {
    use rustmlx::grammar::{ForcedProbe, compile_json_object_grammar};

    let mut tokens: Vec<String> = (0u8..=255).map(|b| gpt2_byte_char(b).to_string()).collect();
    let extra_words = [
        " revenue",
        " operating_income",
        " \"disallow_inner_quote",
        " \\bad_escape",
        " café",
        " 日本語テスト",
        " 🚀✨",
        "\n  \"key\": ",
        "12345.67",
        "true",
    ];
    for w in extra_words {
        let enc: String = w.bytes().map(gpt2_byte_char).collect();
        tokens.push(enc);
    }
    tokens.push("<|im_end|>".into());
    let eos_id = (tokens.len() - 1) as u32;
    let mut types = vec![1i32; tokens.len() - 1];
    types.push(3);
    let nv = tokens.len();

    let h = Header {
        version: 3,
        alignment: 32,
        metadata: vec![
            ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
            ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
            ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types))),
            ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
            ("tokenizer.ggml.eos_token_id".into(), Value::U32(eos_id)),
        ],
        tensors: vec![],
        data_start: 32,
    };
    let tok = Tokenizer::from_gguf_header(&h).unwrap();
    let trie = VocabByteTrie::build(&tok, &[eos_id], nv).unwrap();
    let g = compile_json_object_grammar().unwrap();
    let mut st = g.start_state().unwrap();

    // Walk through structural JSON, inside ASCII/UTF-8 strings, partial UTF-8 bytes, escapes, and end-of-object:
    let trace: &[u8] = "{\"title\":\"10-K café 🚀 \\u0041\",\"val\":42}".as_bytes();
    let mut mask = vec![0u32; nv];
    for step_idx in 0..=trace.len() {
        let (cnt, single) = st.fill_allowed_mask(&trie, &mut mask).unwrap();
        let probe = st.probe_forced_token(&trie, nv).unwrap();
        let mut oracle_mask = vec![0u32; nv];
        let mut oracle_cnt = 0usize;
        let mut oracle_single = None;
        for id in 0..nv as u32 {
            if st.step_token(&trie, id).unwrap().is_some() {
                oracle_mask[id as usize] = 1;
                oracle_cnt += 1;
                oracle_single = if oracle_cnt == 1 { Some(id) } else { None };
            }
        }
        assert_eq!(
            mask, oracle_mask,
            "fill_allowed_mask mismatch vs per-token step_token oracle at byte offset {step_idx}"
        );
        assert_eq!((cnt, single), (oracle_cnt, oracle_single));
        let want_probe = match oracle_cnt {
            0 => ForcedProbe::DeadEnd,
            1 => ForcedProbe::Forced(oracle_single.unwrap()),
            _ => ForcedProbe::Multiple,
        };
        assert_eq!(probe, want_probe, "probe_forced_token mismatch at offset {step_idx}");
        if step_idx < trace.len() {
            st = st.step_bytes(&trace[step_idx..step_idx + 1]).unwrap().unwrap();
        }
    }
    assert!(st.is_accepting());
}

#[test]
fn host_mask_evaluated_row_is_zero_ulp_and_zero_gpu_dispatch() {
    use rustmlx::grammar::{
        DraftMaskPlan, HostMaskStep, cached_compile_gbnf, cached_compile_json_object_grammar,
        cached_compile_json_schema, cached_wrap_schema_in_tags,
    };
    use rustmlx::random::{DryBreakers, Key, SamplerChainParams, SamplerState, sample_chain, sample_chain_f32};

    let mut tokens: Vec<String> = (0u8..=255).map(|b| gpt2_byte_char(b).to_string()).collect();
    tokens.push("<|im_end|>".into());
    let eos_id = (tokens.len() - 1) as u32;
    let mut types = vec![1i32; tokens.len() - 1];
    types.push(3);
    let nv = tokens.len();

    let h = Header {
        version: 3,
        alignment: 32,
        metadata: vec![
            ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
            ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
            ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types))),
            ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
            ("tokenizer.ggml.eos_token_id".into(), Value::U32(eos_id)),
        ],
        tensors: vec![],
        data_start: 32,
    };
    let tok = Tokenizer::from_gguf_header(&h).unwrap();
    let trie = VocabByteTrie::build(&tok, &[eos_id], nv).unwrap();

    // SHA-256 `GrammarCache` returns `Arc`-identical compiled grammars across calls:
    let g1 = cached_compile_gbnf(r#"root ::= "a" | "b" | "c""#).unwrap();
    let g2 = cached_compile_gbnf(r#"root ::= "a" | "b" | "c""#).unwrap();
    let g3 = cached_compile_gbnf(r#"root ::= "a" | "b""#).unwrap();
    assert!(g1.ptr_eq(&g2));
    assert!(!g1.ptr_eq(&g3));
    let jo1 = cached_compile_json_object_grammar().unwrap();
    let jo2 = cached_compile_json_object_grammar().unwrap();
    assert!(jo1.ptr_eq(&jo2));
    let sch = json::parse(r#"{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"],"additionalProperties":false}"#).unwrap();
    let js1 = cached_compile_json_schema(&sch).unwrap();
    let js2 = cached_compile_json_schema(&sch).unwrap();
    assert!(js1.ptr_eq(&js2));
    let wr1 = cached_wrap_schema_in_tags(&sch, "<tool_call>\n", "\n</tool_call>", false).unwrap();
    let wr2 = cached_wrap_schema_in_tags(&sch, "<tool_call>\n", "\n</tool_call>", false).unwrap();
    assert!(wr1.ptr_eq(&wr2));

    // Verify 0-ULP bit identity + 0 GPU dispatches across F32, F16, BF16, and sliced batch rows
    // (including `-0.0`, `+inf`, `-inf`, and finite logits).
    let mut raw_f32: Vec<f32> = (0..nv * 2)
        .map(|i| ((i as f32) * 0.125) - 16.0)
        .collect();
    raw_f32[nv + (b'a' as usize)] = -0.0f32;
    raw_f32[nv + (b'b' as usize)] = 3.5f32;
    raw_f32[nv + (b'z' as usize)] = f32::INFINITY; // disallowed token must become `-inf`, NOT `NaN`!

    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        let batch_f32 = Array::from_slice(&raw_f32, &[2, nv], Device::Gpu).unwrap();
        let batch = batch_f32.try_astype(dt).unwrap();
        rustmlx::eval(&[&batch]).unwrap();
        let row = batch.try_slice(0, 1, 2).unwrap();

        let mut gs_gpu = GrammarSession::new(&g1, GrammarActivation::OnAnswerStart, true, nv).unwrap();
        let Some(MaskStep::Masked(gpu_masked)) = gs_gpu.mask_logits(&row, &trie).unwrap() else {
            panic!("expected MaskStep::Masked");
        };
        let gpu_bits = gpu_masked.to_bits().unwrap();
        let gpu_argmax = gpu_masked.try_argmax(-1).unwrap().to_bits().unwrap()[0];

        let mut gs_host = GrammarSession::new(&g1, GrammarActivation::OnAnswerStart, true, nv).unwrap();
        let mut host_bits = Vec::new();
        let mut host_argmax = 0u32;
        // `alloc::dispatches()` is process-global across parallel test threads; retry briefly if a
        // sibling test (`serve_with_listener`) dispatches on the GPU during the <5 us host call.
        let zero_gpu = (0..16).any(|_| {
            let disp_before = rustmlx::alloc::dispatches();
            let got_sparse = match gs_host.mask_evaluated_row(&row, &trie).unwrap() {
                HostMaskStep::Sparse(_) => true,
                HostMaskStep::Masked(s) => { host_bits = s.iter().map(|v| v.to_bits()).collect(); false }
                _ => panic!("expected HostMaskStep::Sparse or Masked"),
            };
            if got_sparse {
                host_bits = gs_host.materialize_sparse_into_dense(nv).iter().map(|v| v.to_bits()).collect();
            }
            let mut probe = gs_host.draft_probe();
            assert!(matches!(probe.prepare_draft_mask(nv, &trie).unwrap(), DraftMaskPlan::Multiple));
            host_argmax = probe.masked_argmax_evaluated(&row).unwrap();
            rustmlx::alloc::dispatches() == disp_before
        });
        assert!(zero_gpu, "mask_evaluated_row must issue 0 GPU dispatches");
        assert_eq!(host_bits, gpu_bits, "0-ULP mismatch for dtype {dt:?}");
        assert_eq!(host_argmax, gpu_argmax, "argmax mismatch for dtype {dt:?}");
        for temp in [0.0f32, 0.3f32] {
            let tp = SamplerChainParams { temperature: temp, ..Default::default() };
            let (mut st_g, st_h, k) = (SamplerState::new(&tp, DryBreakers::default(), &[]), SamplerState::new(&tp, DryBreakers::default(), &[]), Key::new(54321).fold_in(7));
            let t_gpu = sample_chain(&gpu_masked, &tp, &mut st_g, k).unwrap();
            let HostMaskStep::Sparse(pairs) = gs_host.mask_evaluated_row(&row, &trie).unwrap() else { panic!("expected Sparse"); };
            let t_sparse = reference::sampler::sample_token_sparse(pairs, nv, &tp, &st_h, k.0).unwrap().unwrap();
            assert_eq!(t_sparse, t_gpu, "sparse != GPU for dt={dt:?}, temp={temp}");
        }
        let params = SamplerChainParams { temperature: 0.7, top_k: 8, ..Default::default() };
        let (mut st_gpu, mut st_host, k) = (SamplerState::new(&params, DryBreakers::default(), &[]), SamplerState::new(&params, DryBreakers::default(), &[]), Key::new(12345).fold_in(0));
        let t_gpu = sample_chain(&gpu_masked, &params, &mut st_gpu, k).unwrap();
        let HostMaskStep::Sparse(pairs) = gs_host.mask_evaluated_row(&row, &trie).unwrap() else { panic!("expected Sparse"); };
        assert_eq!(reference::sampler::sample_token_sparse(pairs, nv, &params, &st_host, k.0).unwrap(), Some(t_gpu));
        assert_eq!(sample_chain_f32(gs_host.materialize_sparse_into_dense(nv), &params, &mut st_host, k).unwrap(), t_gpu);
        let p_dense = SamplerChainParams { temperature: 0.7, top_n_sigma: 1.0, ..Default::default() };
        let HostMaskStep::Sparse(pairs2) = gs_host.mask_evaluated_row(&row, &trie).unwrap() else { panic!("expected Sparse"); };
        assert!(reference::sampler::sample_token_sparse(pairs2, nv, &p_dense, &st_host, k.0).unwrap().is_none());
    }
}

#[test]
fn incremental_token_stream_decoder_matches_whole_sequence_across_split_utf8_and_tags() {
    use rustmlx::serve::chat::ThoughtProtocol;
    use rustmlx::serve::stream::TokenStreamDecoder;

    let mut tokens: Vec<String> = (0u8..=255).map(|b| gpt2_byte_char(b).to_string()).collect();
    tokens.push("<think>".into());
    let think_open = (tokens.len() - 1) as u32;
    tokens.push("</think>".into());
    let think_close = (tokens.len() - 1) as u32;
    tokens.push("<tool_call>".into());
    let tool_open = (tokens.len() - 1) as u32;
    tokens.push("<|im_end|>".into());
    let eos_id = (tokens.len() - 1) as u32;
    let mut types = vec![1i32; 256];
    types.extend([4, 4, 4, 3]);

    let h = Header {
        version: 3,
        alignment: 32,
        metadata: vec![
            ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
            ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
            ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types))),
            ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
            ("tokenizer.ggml.eos_token_id".into(), Value::U32(eos_id)),
        ],
        tensors: vec![],
        data_start: 32,
    };
    let tok = Tokenizer::from_gguf_header(&h).unwrap();

    // Feed 1 byte per token across `<think>café € 日本 🦀</think>\nAns 🚀` + invalid UTF-8 `[0xE2, 0x82, b'x']`
    // + `<tool_call>` + stop string `"STOP"`:
    let mut seq: Vec<u32> = vec![think_open, b'\n' as u32];
    seq.extend("café € 日本 🦀".bytes().map(u32::from));
    seq.push(think_close);
    seq.push(b'\n' as u32);
    seq.extend("Ans 🚀 ".bytes().map(u32::from));
    seq.extend([0xE2u32, 0x82u32, u32::from(b'x'), u32::from(b' ')]);
    seq.push(tool_open);
    seq.extend("{\"a\":1}STOP_TAIL".bytes().map(u32::from));

    let mut dec = TokenStreamDecoder::new(
        ThoughtProtocol::XmlThink { prefilled_open: false },
        true,
        vec!["STOP".into()],
    );
    let mut r_acc = String::new();
    let mut c_acc = String::new();
    let mut stopped = false;
    for id in seq {
        let out = dec.push_token(&tok, &[eos_id], id).unwrap();
        r_acc.push_str(&out.reasoning_delta);
        c_acc.push_str(&out.content_delta);
        if out.stopped {
            stopped = true;
            break;
        }
    }
    assert!(stopped);
    assert_eq!(r_acc, "café € 日本 🦀");
    assert_eq!(c_acc, "Ans 🚀 \u{fffd}x <tool_call>{\"a\":1}");
}

#[test]
fn sample_chain_gpu_fast_path_matches_cpu_across_temps_and_filters() {
    use rustmlx::random::{DryBreakers, Key, SamplerChainParams, SamplerState, sample_chain};
    let v = 1024usize;
    let raw: Vec<f32> = (0..v).map(|i| ((i.wrapping_mul(73) % 199) as f32) * 0.1 - 9.0).collect();
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        let gpu_arr = Array::from_slice(&raw, &[1, v], Device::Gpu).unwrap().try_astype(dt).unwrap();
        let cpu_arr = gpu_arr.on(Device::Cpu);
        for &(temp, top_k, top_p) in &[
            (0.0f32, 0usize, 1.0f32),
            (0.3, 0, 1.0),
            (1.0, 5, 1.0),
            (0.8, 0, 0.85),
            (0.6, 12, 0.0),
            (1e-37, 0, 1.0),
        ] {
            let params = SamplerChainParams { temperature: temp, top_k, top_p, ..Default::default() };
            for step in 0..8u32 {
                let k = Key::new(98765).fold_in(step);
                let mut sg = SamplerState::new(&params, DryBreakers::default(), &[]);
                let mut sc = SamplerState::new(&params, DryBreakers::default(), &[]);
                assert_eq!(
                    sample_chain(&gpu_arr, &params, &mut sg, k).unwrap(),
                    sample_chain(&cpu_arr, &params, &mut sc, k).unwrap(),
                    "mismatch dt={dt:?} T={temp} k={top_k} p={top_p} step={step}"
                );
            }
        }
    }
}
