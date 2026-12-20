//! Integration tests for the OpenAI Responses API (`POST /v1/responses`,
//! `POST /v1/responses/input_tokens`) on a tiny synthetic Qwen3-style model.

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
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::mpsc;

const V: usize = 266;
const D: usize = 32;
const F: usize = 64;

fn gpt2_byte_char(b: u8) -> char {
    let direct = |x: u8| (33..=126).contains(&x) || (161..=172).contains(&x) || x >= 174;
    if direct(b) {
        b as char
    } else {
        let idx = (0..b).filter(|&p| !direct(p)).count() as u32;
        char::from_u32(256 + idx).unwrap()
    }
}

fn build_tokenizer() -> Tokenizer {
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
        r#"{{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":{D},
            "num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":16,
            "intermediate_size":{F},"vocab_size":{V},"rms_norm_eps":1e-6,
            "tie_word_embeddings":false,"rope_theta":10000.0}}"#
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
        let a = Array::from_slice(&vals, shape, dev).unwrap().try_astype(Dtype::BF16).unwrap();
        arrays.insert(name, a);
    };
    put("model.embed_tokens.weight".into(), &[V, D], 0.4, 0.0);
    for i in 0..2 {
        let p = format!("model.layers.{i}");
        put(format!("{p}.input_layernorm.weight"), &[D], 0.1, 1.0);
        for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            put(format!("{p}.self_attn.{proj}.weight"), &[D, D], 0.25, 0.0);
        }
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
        let letter = (48..=122).contains(&r);
        for c in 0..D {
            head_vals[r * D + c] = next_f32(if letter { 0.8 } else { 0.05 }, if letter { 0.2 } else { -0.3 });
        }
    }
    let hw = Array::from_slice(&head_vals, &[V, D], dev).unwrap().try_astype(Dtype::BF16).unwrap();
    arrays.insert("lm_head.weight".into(), hw);
    LlamaModel::from_weights(cfg, &Weights::from_arrays(arrays), dev).unwrap()
}

fn post(addr: SocketAddr, path: &str, body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    s.write_all(req.as_bytes()).unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (hdr, resp_body) = resp.split_once("\r\n\r\n").unwrap();
    let status = hdr.split_whitespace().nth(1).unwrap().parse().unwrap();
    (status, resp_body.to_string())
}

fn ok_json(addr: SocketAddr, path: &str, body: &str) -> Json {
    let (st, b) = post(addr, path, body);
    assert_eq!(st, 200, "{path}: {b}");
    json::parse(&b).unwrap()
}

fn u(j: &Json, path: &[&str]) -> u64 {
    let mut cur = j;
    for k in path {
        cur = cur.get(k).unwrap_or_else(|| panic!("missing {k} in {}", j.to_json()));
    }
    cur.as_u64().unwrap()
}

fn output_items<'a>(resp: &'a Json, ty: &str) -> Vec<&'a Json> {
    let out = resp.get("output").unwrap().as_array().unwrap();
    out.iter().filter(|i| i.get("type").and_then(Json::as_str) == Some(ty)).collect()
}

fn message_text(resp: &Json) -> String {
    output_items(resp, "message")
        .iter()
        .flat_map(|m| m.get("content").unwrap().as_array().unwrap().iter())
        .filter_map(|p| p.get("text").and_then(Json::as_str))
        .collect()
}

/// Parse an SSE body into `(event, data)` pairs.
fn sse_events(raw: &str) -> Vec<(String, Json)> {
    raw.split("\n\n")
        .filter_map(|block| {
            let ev = block.lines().find_map(|l| l.strip_prefix("event: "))?;
            let data = block.lines().find_map(|l| l.strip_prefix("data: "))?;
            Some((ev.to_string(), json::parse(data).unwrap()))
        })
        .collect()
}

fn start_server() -> (ShutdownHandle, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (ready_tx, ready_rx) = mpsc::channel::<ShutdownHandle>();
    let th = std::thread::spawn(move || {
        let tok = build_tokenizer();
        let model = build_tiny_model(Device::Gpu);
        let cfg = ServeConfig {
            slots: 2,
            ctx_size: 2048,
            prefill_chunk: 128,
            default_max_tokens: 32,
            alias: "qwen3-responses".into(),
            kv_config: KvCacheConfig::default(),
            ..ServeConfig::default()
        };
        let (_h, res) = serve_with_listener(listener, &model, &tok, cfg, Some(ready_tx)).unwrap();
        res.unwrap();
    });
    (ready_rx.recv().unwrap(), th)
}

const TOOL: &str = r#"{"type":"function","name":"ping_host","description":"Ping a host","strict":true,
    "parameters":{"type":"object","properties":{"host":{"enum":["local","edge"]}},"required":["host"],"additionalProperties":false}}"#;

#[test]
fn responses_api_end_to_end() {
    let (handle, th) = start_server();
    let addr = handle.local_addr();

    // 1. Non-streaming text: shape, status, usage == chat endpoint for the same prompt.
    let r = ok_json(
        addr,
        "/v1/responses",
        r#"{"model":"m","instructions":"Be brief.","input":"Say hi","max_output_tokens":12,"temperature":0}"#,
    );
    assert_eq!(r.get("object").unwrap().as_str(), Some("response"));
    assert!(r.get("id").unwrap().as_str().unwrap().starts_with("resp_"));
    let status = r.get("status").unwrap().as_str().unwrap();
    assert!(status == "completed" || status == "incomplete");
    if status == "incomplete" {
        assert_eq!(
            r.get("incomplete_details").unwrap().get("reason").unwrap().as_str(),
            Some("max_output_tokens")
        );
    }
    assert_eq!(output_items(&r, "message").len(), 1);
    let text = message_text(&r);
    let c = ok_json(
        addr,
        "/v1/chat/completions",
        r#"{"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Say hi"}],"max_tokens":12,"temperature":0}"#,
    );
    assert_eq!(u(&r, &["usage", "input_tokens"]), u(&c, &["usage", "prompt_tokens"]));
    assert_eq!(u(&r, &["usage", "output_tokens"]), u(&c, &["usage", "completion_tokens"]));
    assert_eq!(
        u(&r, &["usage", "total_tokens"]),
        u(&r, &["usage", "input_tokens"]) + u(&r, &["usage", "output_tokens"])
    );
    let chat_text = c.get("choices").unwrap().as_array().unwrap()[0]
        .get("message").unwrap().get("content").unwrap().as_str().unwrap_or("").to_string();
    assert_eq!(text, chat_text, "greedy output must match the chat endpoint");
    let it = ok_json(
        addr,
        "/v1/responses/input_tokens",
        r#"{"instructions":"Be brief.","input":[{"role":"user","content":[{"type":"input_text","text":"Say hi"}]}]}"#,
    );
    assert_eq!(u(&it, &["input_tokens"]), u(&r, &["usage", "input_tokens"]));

    // 2. Streaming: event order, sequence numbers, reassembly == final response.
    let (st, raw) = post(
        addr,
        "/v1/responses",
        r#"{"input":"Say hi","instructions":"Be brief.","max_output_tokens":12,"temperature":0,"stream":true}"#,
    );
    assert_eq!(st, 200);
    let evs = sse_events(&raw);
    let names: Vec<&str> = evs.iter().map(|(e, _)| e.as_str()).collect();
    assert_eq!(&names[..2], &["response.created", "response.in_progress"], "{names:?}");
    let last = *names.last().unwrap();
    assert!(last == "response.completed" || last == "response.incomplete", "{names:?}");
    for (i, (ev, data)) in evs.iter().enumerate() {
        assert_eq!(data.get("type").unwrap().as_str(), Some(ev.as_str()));
        assert_eq!(data.get("sequence_number").unwrap().as_u64(), Some(i as u64));
    }
    let pos = |n: &str| names.iter().position(|x| *x == n).unwrap_or_else(|| panic!("no {n}: {names:?}"));
    assert!(pos("response.output_item.added") < pos("response.content_part.added"));
    assert!(pos("response.output_text.done") < pos("response.content_part.done"));
    assert!(pos("response.content_part.done") < pos("response.output_item.done"));
    let deltas: String = evs
        .iter()
        .filter(|(e, _)| e == "response.output_text.delta")
        .map(|(_, d)| d.get("delta").unwrap().as_str().unwrap().to_string())
        .collect();
    let done_text = evs[pos("response.output_text.done")].1.get("text").unwrap().as_str().unwrap().to_string();
    let final_resp = evs.last().unwrap().1.get("response").unwrap();
    assert_eq!(deltas, done_text);
    assert_eq!(message_text(final_resp), done_text);
    assert_eq!(done_text, text, "stream and non-stream greedy output must match");

    // 3. text.format json_schema -> valid schema-conforming JSON.
    let r = ok_json(
        addr,
        "/v1/responses",
        r#"{"input":"Output status JSON","max_output_tokens":96,"temperature":0,
            "text":{"format":{"type":"json_schema","name":"status","strict":true,
            "schema":{"type":"object","properties":{"ok":{"type":"boolean"},"mode":{"enum":["fast","exact"]}},
            "required":["ok","mode"],"additionalProperties":false}}}}"#,
    );
    let parsed = json::parse(&message_text(&r)).expect("json_schema output must be valid JSON");
    assert!(parsed.get("ok").unwrap().as_bool().is_some());
    assert!(matches!(parsed.get("mode").unwrap().as_str(), Some("fast" | "exact")));

    // 4. Forced function call -> function_call output item (non-streaming + streaming).
    let body = format!(
        r#"{{"input":"Call ping","max_output_tokens":96,"tools":[{TOOL}],"tool_choice":{{"type":"function","name":"ping_host"}}}}"#
    );
    let r = ok_json(addr, "/v1/responses", &body);
    let calls = output_items(&r, "function_call");
    assert_eq!(calls.len(), 1, "{}", r.to_json());
    assert_eq!(calls[0].get("name").unwrap().as_str(), Some("ping_host"));
    let call_id = calls[0].get("call_id").unwrap().as_str().unwrap().to_string();
    let args = calls[0].get("arguments").unwrap().as_str().unwrap().to_string();
    assert!(matches!(json::parse(&args).unwrap().get("host").unwrap().as_str(), Some("local" | "edge")));

    let (st, raw) = post(addr, "/v1/responses", &body.replacen('{', "{\"stream\":true,", 1));
    assert_eq!(st, 200);
    let evs = sse_events(&raw);
    let arg_deltas: String = evs
        .iter()
        .filter(|(e, _)| e == "response.function_call_arguments.delta")
        .map(|(_, d)| d.get("delta").unwrap().as_str().unwrap().to_string())
        .collect();
    let done = evs.iter().find(|(e, _)| e == "response.function_call_arguments.done").expect("arguments.done");
    assert_eq!(arg_deltas, done.1.get("arguments").unwrap().as_str().unwrap());
    assert_eq!(evs.last().unwrap().0, "response.completed");

    // 5. Round trip: function_call + function_call_output items render exactly like the chat
    //    endpoint's assistant tool_calls + tool message (same prompt token count).
    let rt = format!(
        r#"{{"input":[{{"role":"user","content":"Call ping"}},
            {{"type":"function_call","call_id":{cid},"name":"ping_host","arguments":{a}}},
            {{"type":"function_call_output","call_id":{cid},"output":"pong from edge"}}],
            "tools":[{TOOL}],"max_output_tokens":4}}"#,
        cid = json::Json::String(call_id.clone()).to_json(),
        a = json::Json::String(args.clone()).to_json()
    );
    let r = ok_json(addr, "/v1/responses", &rt);
    let chat = format!(
        r#"{{"messages":[{{"role":"user","content":"Call ping"}},
            {{"role":"assistant","content":"","tool_calls":[{{"id":{cid},"type":"function","function":{{"name":"ping_host","arguments":{a}}}}}]}},
            {{"role":"tool","tool_call_id":{cid},"content":"pong from edge"}}],
            "tools":[{{"type":"function","function":{TOOL}}}],"max_tokens":4}}"#,
        cid = json::Json::String(call_id).to_json(),
        a = json::Json::String(args).to_json()
    );
    let c = ok_json(addr, "/v1/chat/completions", &chat);
    assert_eq!(u(&r, &["usage", "input_tokens"]), u(&c, &["usage", "prompt_tokens"]));
    let bare = ok_json(
        addr,
        "/v1/responses/input_tokens",
        &format!(r#"{{"input":[{{"role":"user","content":"Call ping"}}],"tools":[{TOOL}]}}"#),
    );
    assert!(u(&r, &["usage", "input_tokens"]) > u(&bare, &["input_tokens"]) + 8);

    // 6. Error cases -> 400 with OpenAI error envelope.
    for bad in [
        r#"{"model":"m"}"#,
        r#"{"input":[]}"#,
        r#"{"input":42}"#,
        r#"{"input":[{"role":"robot","content":"x"}]}"#,
        r#"{"input":[{"type":"function_call","name":"f","arguments":"{}"}]}"#,
        r#"{"input":[{"role":"user","content":[{"type":"input_image","image_url":"x"}]}]}"#,
        r#"{"input":"hi","previous_response_id":"resp_123"}"#,
        r#"{"input":"hi","tools":[{"type":"web_search_preview"}]}"#,
        r#"{"input":"hi","text":{"format":{"type":"xml"}}}"#,
        r#"{"input":"hi","text":{"format":{"type":"json_schema","schema":{"type":"string","pattern":"^a$"}}}}"#,
        r#"{"input":"hi","max_output_tokens":-3}"#,
        "not json",
    ] {
        let (st, b) = post(addr, "/v1/responses", bad);
        assert_eq!(st, 400, "{bad} -> {b}");
        assert!(json::parse(&b).unwrap().get("error").is_some(), "{b}");
    }

    handle.shutdown();
    th.join().unwrap();
}
