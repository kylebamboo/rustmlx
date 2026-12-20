//! Integration tests for serve sampling extras: `logprobs` / `top_logprobs` / `n_probs` against a
//! `log_softmax` oracle (single-slot, batched and grammar-masked paths), `logit_bias`, the
//! `/tokenize` / `/detokenize` / `/apply-template` utilities and `GET /metrics`.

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

fn test_cfg(slots: usize, metrics: bool) -> ServeConfig {
    ServeConfig {
        port: 0,
        slots,
        ctx_size: 512,
        prefill_chunk: 64,
        default_max_tokens: 16,
        alias: "lp-test".into(),
        reasoning_split: false,
        metrics,
        ..ServeConfig::default()
    }
}

fn post(addr: std::net::SocketAddr, path: &str, body: &str) -> json::Json {
    let (code, payload) = raw_http(addr, "POST", path, None, body);
    assert_eq!(code, 200, "{path} {body}: {payload}");
    json::parse(&payload).unwrap()
}

fn num(j: &json::Json, key: &str) -> f64 {
    j.get(key).unwrap().as_f64().unwrap()
}

/// Teacher-forced reference: `log_softmax(logits + bias)` (f64) before each generated token.
fn oracle(model: &LlamaModel, prompt: &[u32], generated: &[u32], bias: &[(u32, f32)]) -> Vec<Vec<f64>> {
    let mut cache = model.new_cache_with(KvCacheConfig::default()).unwrap();
    let mut logits = model.forward(prompt, &mut cache, true).unwrap();
    let mut out = Vec::new();
    for &g in generated {
        let mut row: Vec<f64> = logits.to_vec().unwrap().into_iter().map(f64::from).collect();
        for &(id, b) in bias {
            row[id as usize] += f64::from(b);
        }
        let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let lse = max + row.iter().map(|v| (v - max).exp()).sum::<f64>().ln();
        out.push(row.iter().map(|v| v - lse).collect());
        logits = model.forward(&[g], &mut cache, true).unwrap();
    }
    out
}

const TOL: f64 = 2e-2;

/// Check a `/completion` `completion_probabilities` response against the oracle (greedy decode).
fn check_llama_probs(model: &LlamaModel, tok: &Tokenizer, prompt: &str, resp: &json::Json, bias: &[(u32, f32)], n: usize) -> Vec<u32> {
    let probs = resp.get("completion_probabilities").unwrap().as_array().unwrap();
    let n_gen = resp.get("usage").unwrap().get("completion_tokens").unwrap().as_u64().unwrap() as usize;
    assert_eq!(probs.len(), n_gen, "one entry per generated token");
    let ids: Vec<u32> = probs.iter().map(|p| p.get("id").unwrap().as_u64().unwrap() as u32).collect();
    let prompt_ids = tok.encode(prompt, false).unwrap();
    let refs = oracle(model, &prompt_ids, &ids, bias);
    for ((p, &id), lsm) in probs.iter().zip(&ids).zip(&refs) {
        let lp = num(p, "logprob");
        assert!((lp - lsm[id as usize]).abs() < TOL, "logprob {lp} vs oracle {}", lsm[id as usize]);
        let best = lsm.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(lsm[id as usize] >= best - TOL, "greedy token {id} is not the argmax");
        let tops = p.get("top_logprobs").unwrap().as_array().unwrap();
        assert_eq!(tops.len(), n);
        let mut prev = f64::INFINITY;
        for t in tops {
            let (tid, tlp) = (t.get("id").unwrap().as_u64().unwrap() as usize, num(t, "logprob"));
            assert!((tlp - lsm[tid]).abs() < TOL, "top {tid}: {tlp} vs {}", lsm[tid]);
            assert!(tlp <= prev + 1e-6, "top_logprobs must be sorted");
            prev = tlp;
        }
        assert!((num(&tops[0], "logprob") - best).abs() < TOL);
    }
    ids
}

#[test]
fn logprobs_and_logit_bias_match_log_softmax_oracle_in_single_and_batched_paths() {
    let (handle, jh) = spawn_test_server(test_cfg(3, true));
    let addr = handle.local_addr();
    let tok = build_chatml_tokenizer();
    let model = build_tiny_model(Device::Gpu);
    let req = |prompt: &str, extra: &str| {
        format!("{{\"prompt\":{},\"temperature\":0.0,\"n_predict\":8,\"n_probs\":4,\"cache_prompt\":false{extra}}}", rustmlx::serve::chat::json_quote(prompt))
    };

    // 1. Single-slot path: greedy logprobs equal log_softmax of the model logits.
    let r = post(addr, "/completion", &req("the quick brown fox", ""));
    let ids = check_llama_probs(&model, &tok, "the quick brown fox", &r, &[], 4);
    assert!(!ids.is_empty());

    // 2. logit_bias -100 bans the greedy token at every step; +100 forces a token.
    let banned = ids[0];
    let r = post(addr, "/completion", &req("the quick brown fox", &format!(",\"logit_bias\":{{\"{banned}\":-100}}")));
    let bias = [(banned, -100.0f32)];
    let ids_b = check_llama_probs(&model, &tok, "the quick brown fox", &r, &bias, 4);
    assert!(!ids_b.contains(&banned), "banned token {banned} sampled: {ids_b:?}");
    let r = post(addr, "/completion", &req("the quick brown fox", ",\"logit_bias\":[[120,100]]"));
    let ids_x = check_llama_probs(&model, &tok, "the quick brown fox", &r, &[(120, 100.0)], 4);
    assert!(ids_x.iter().all(|&t| t == 120), "{ids_x:?}");

    // 3. Batched decode path: concurrent requests (one biased) must match the oracle too.
    let prompts = ["hello world", "abcde abcde abcde", "zebra crossing"];
    let hs: Vec<_> = prompts
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let body = req(p, if i == 1 { ",\"logit_bias\":{\"97\":-100,\"98\":5}" } else { "" });
            std::thread::spawn(move || post(addr, "/completion", &body))
        })
        .collect();
    for (i, h) in hs.into_iter().enumerate() {
        let r = h.join().unwrap();
        let bias: &[(u32, f32)] = if i == 1 { &[(97, -100.0), (98, 5.0)] } else { &[] };
        let ids = check_llama_probs(&model, &tok, prompts[i], &r, bias, 4);
        if i == 1 {
            assert!(!ids.contains(&97));
        }
    }

    // 4. Grammar masking: forced tokens report 0, free [cd] steps renormalize over {c, d}.
    let gram = r#","grammar":"root ::= \"ab\" [cd] [cd] [cd]","n_probs":2"#;
    for (bias_s, bias) in [("", vec![]), (r#","logit_bias":{"99":-100}"#, vec![(99u32, -100.0f32)])] {
        let body = format!("{{\"prompt\":\"hi\",\"temperature\":0.0,\"n_predict\":16,\"cache_prompt\":false{gram}{bias_s}}}");
        let r = post(addr, "/completion", &body);
        let probs = r.get("completion_probabilities").unwrap().as_array().unwrap();
        assert_eq!(probs.len(), 5, "{}", r.to_json());
        let ids: Vec<u32> = probs.iter().map(|p| p.get("id").unwrap().as_u64().unwrap() as u32).collect();
        assert_eq!(&ids[..2], &[97, 98]);
        assert_eq!((num(&probs[0], "logprob"), num(&probs[1], "logprob")), (0.0, 0.0));
        let refs = oracle(&model, &tok.encode("hi", false).unwrap(), &ids, &bias);
        for (p, (&id, lsm)) in probs.iter().zip(ids.iter().zip(&refs)).skip(2) {
            assert!(id == 99 || id == 100);
            let lse = (lsm[99].exp() + lsm[100].exp()).ln();
            assert!((num(p, "logprob") - (lsm[id as usize] - lse)).abs() < TOL);
            let tops = p.get("top_logprobs").unwrap().as_array().unwrap();
            let mass: f64 = tops.iter().map(|t| num(t, "logprob").exp()).sum();
            assert!((mass - 1.0).abs() < 1e-3, "masked distribution must renormalize: {mass}");
        }
        if !bias.is_empty() {
            assert!(ids[2..].iter().all(|&t| t == 100), "{ids:?}");
        }
    }

    // 5. Metrics reflect the traffic (8 requests; the engine books a request just after replying).
    let metric_of = |m: &str, name: &str| -> f64 {
        let line = m.lines().find(|l| l.starts_with(&format!("{name} "))).unwrap_or_else(|| panic!("{name} missing:\n{m}"));
        line.rsplit(' ').next().unwrap().parse().unwrap()
    };
    // a request's metrics are folded in just after its response: wait for all 8 (bounded)
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    let m = loop {
        let (code, body) = raw_http(addr, "GET", "/metrics", None, "");
        assert_eq!(code, 200);
        if metric_of(&body, "rustmlx:requests_completed_total") >= 8.0 || std::time::Instant::now() > deadline {
            break body;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    };
    let metric = |name: &str| metric_of(&m, name);
    assert_eq!(metric("rustmlx:requests_completed_total"), 8.0);
    assert!(metric("rustmlx:tokens_predicted_total") >= 40.0);
    assert!(metric("rustmlx:prompt_tokens_total") > 0.0);
    assert!(metric("rustmlx:n_decode_total") > 0.0);
    assert!(metric("rustmlx:requests_processing") <= 3.0);
    assert_eq!(metric("rustmlx:requests_deferred"), 0.0);
    assert!(metric("rustmlx:kv_cache_usage_ratio") <= 1.0);
    assert_eq!(metric("llamacpp:tokens_predicted_total"), metric("rustmlx:tokens_predicted_total"));
    assert!(m.contains("# TYPE rustmlx:prompt_seconds_total counter"));

    handle.shutdown();
    jh.join().unwrap();
}

#[test]
fn openai_logprob_shapes_streaming_tokenizer_endpoints_and_errors() {
    let (handle, jh) = spawn_test_server(test_cfg(2, false));
    let addr = handle.local_addr();

    // Chat: non-streamed and streamed logprobs agree and cover every completion token.
    let chat = |stream: bool| {
        format!("{{\"stream\":{stream},\"temperature\":0.0,\"max_tokens\":6,\"logprobs\":true,\"top_logprobs\":3,\"cache_prompt\":false,\"reasoning_format\":\"none\",\"messages\":[{{\"role\":\"user\",\"content\":\"Say hi\"}}]}}")
    };
    let r = post(addr, "/v1/chat/completions", &chat(false));
    let choice = &r.get("choices").unwrap().as_array().unwrap()[0];
    let content = choice.get("logprobs").unwrap().get("content").unwrap().as_array().unwrap().to_vec();
    let n_gen = r.get("usage").unwrap().get("completion_tokens").unwrap().as_u64().unwrap() as usize;
    assert_eq!(content.len(), n_gen);
    let mut all_bytes = Vec::new();
    for e in &content {
        let t = e.get("token").unwrap().as_str().unwrap();
        let bytes: Vec<u8> = e.get("bytes").unwrap().as_array().unwrap().iter().map(|b| b.as_u64().unwrap() as u8).collect();
        all_bytes.extend_from_slice(&bytes);
        assert_eq!(String::from_utf8_lossy(&bytes), t);
        let tops = e.get("top_logprobs").unwrap().as_array().unwrap();
        assert_eq!(tops.len(), 3);
        assert_eq!(tops[0].get("token").unwrap().as_str().unwrap(), t, "greedy token is the top-1");
        assert!(num(e, "logprob") <= 0.0);
    }
    let text = choice.get("message").unwrap().get("content").unwrap().as_str().unwrap();
    assert_eq!(String::from_utf8_lossy(&all_bytes), text, "token bytes concatenate to the content");

    let (code, sse) = raw_http(addr, "POST", "/v1/chat/completions", None, &chat(true));
    assert_eq!(code, 200);
    let mut streamed = Vec::new();
    for line in sse.lines().filter_map(|l| l.strip_prefix("data: ")).filter(|l| *l != "[DONE]") {
        let j = json::parse(line).unwrap();
        if let Some(lp) = j.get("choices").and_then(|c| c.as_array()).and_then(|c| c[0].get("logprobs")) {
            streamed.extend(lp.get("content").unwrap().as_array().unwrap().iter().cloned());
        }
    }
    assert_eq!(streamed.len(), content.len());
    for (a, b) in streamed.iter().zip(&content) {
        assert_eq!(a.get("token"), b.get("token"));
        assert!((num(a, "logprob") - num(b, "logprob")).abs() < 1e-5);
    }

    // Legacy completions: parallel arrays with character text offsets.
    let r = post(addr, "/v1/completions", r#"{"prompt":"once upon","temperature":0.0,"max_tokens":5,"logprobs":2}"#);
    let choice = &r.get("choices").unwrap().as_array().unwrap()[0];
    let lp = choice.get("logprobs").unwrap();
    let toks: Vec<&str> = lp.get("tokens").unwrap().as_array().unwrap().iter().map(|t| t.as_str().unwrap()).collect();
    let offs: Vec<u64> = lp.get("text_offset").unwrap().as_array().unwrap().iter().map(|t| t.as_u64().unwrap()).collect();
    assert_eq!(toks.len(), lp.get("token_logprobs").unwrap().as_array().unwrap().len());
    assert_eq!(toks.len(), lp.get("top_logprobs").unwrap().as_array().unwrap().len());
    assert_eq!(toks.concat(), choice.get("text").unwrap().as_str().unwrap());
    let mut acc = 0u64;
    for (t, o) in toks.iter().zip(&offs) {
        assert_eq!(*o, acc);
        acc += t.chars().count() as u64;
    }

    // Validation errors are 400s.
    for body in [
        r#"{"prompt":"x","logprobs":21}"#,
        r#"{"prompt":"x","logit_bias":{"99999":1}}"#,
        r#"{"prompt":"x","logit_bias":{"5":150}}"#,
        r#"{"prompt":"x","n_probs":2,"post_sampling_probs":true}"#,
    ] {
        assert_eq!(raw_http(addr, "POST", "/v1/completions", None, body).0, 400, "{body}");
    }
    let bad_chat = r#"{"top_logprobs":2,"messages":[{"role":"user","content":"x"}]}"#;
    assert_eq!(raw_http(addr, "POST", "/v1/chat/completions", None, bad_chat).0, 400);

    // Tokenizer utilities round-trip.
    let r = post(addr, "/tokenize", r#"{"content":"hi <|im_end|>"}"#);
    let ids: Vec<u64> = r.get("tokens").unwrap().as_array().unwrap().iter().map(|t| t.as_u64().unwrap()).collect();
    assert_eq!(ids, vec![104, 105, 32, 257]);
    let r = post(addr, "/tokenize", r#"{"content":"hi","with_pieces":true}"#);
    let first = &r.get("tokens").unwrap().as_array().unwrap()[0];
    assert_eq!((first.get("id").unwrap().as_u64(), first.get("piece").unwrap().as_str()), (Some(104), Some("h")));
    let r = post(addr, "/detokenize", r#"{"tokens":[104,105,32,257]}"#);
    assert_eq!(r.get("content").unwrap().as_str(), Some("hi <|im_end|>"));
    assert_eq!(raw_http(addr, "POST", "/detokenize", None, r#"{"tokens":[100000]}"#).0, 400);
    let r = post(addr, "/apply-template", r#"{"messages":[{"role":"user","content":"Hello there"}]}"#);
    let prompt = r.get("prompt").unwrap().as_str().unwrap();
    assert!(prompt.contains("<|im_start|>user") && prompt.contains("Hello there"), "{prompt}");

    // Metrics are opt-in.
    assert_eq!(raw_http(addr, "GET", "/metrics", None, "").0, 501);

    handle.shutdown();
    jh.join().unwrap();
}
