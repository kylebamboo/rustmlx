//! Integration tests for HTTP ingress lanes, worker sizing, whole-request read deadlines,
//! `429 Too Many Requests` + `Retry-After` backpressure, and blocking `accept()` shutdown.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use rustmlx::gguf::{ArrayValue, Header, Value};
use rustmlx::json;
use rustmlx::nn::{Config, LlamaModel, Weights};
use rustmlx::serve::ingress::{
    CONTROL_WORKERS, IngressSizing, Lane, classify_decoder_lane, classify_encoder_lane, wake_accept_addr,
};
use rustmlx::serve::{
    EncoderLimits, ModelEntryConfig, PreloadedModel, RouterConfig, RouterShutdownHandle, ServeConfig, ShutdownHandle,
    serve_router_preloaded, serve_with_listener,
};
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{Array, Device, Dtype};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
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

fn build_tiny_model(seed: u64) -> LlamaModel {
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
    let mut state = seed;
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
        let a = Array::from_slice(&vals, shape, Device::Cpu).unwrap().try_astype(Dtype::BF16).unwrap();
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
            head_vals[r * D + c] = next_f32(boost, if (97..=122).contains(&r) { 0.15 } else { -0.4 });
        }
    }
    arrays.insert(
        "lm_head.weight".into(),
        Array::from_slice(&head_vals, &[V, D], Device::Cpu).unwrap().try_astype(Dtype::BF16).unwrap(),
    );
    LlamaModel::from_weights(cfg, &Weights::from_parts(arrays, HashMap::new()), Device::Cpu).unwrap()
}

fn spawn_single(cfg: ServeConfig) -> (ShutdownHandle, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let jh = std::thread::spawn(move || {
        let tok = build_chatml_tokenizer();
        let model = build_tiny_model(0x5EED_CAFE_1234_5678);
        let (_, res) = serve_with_listener(listener, &model, &tok, cfg, Some(tx)).unwrap();
        res.unwrap();
    });
    (rx.recv().unwrap(), jh)
}

fn spawn_router_single(slots: usize, max_queue_depth: usize) -> (RouterShutdownHandle, std::thread::JoinHandle<()>) {
    let serve = ServeConfig {
        port: 0,
        slots,
        ctx_size: 256,
        prefill_chunk: 16,
        default_max_tokens: 32,
        alias: "alpha".into(),
        reasoning_split: false,
        metrics: true,
        max_queue_depth,
        ..ServeConfig::default()
    };
    let mut entry = ModelEntryConfig::from_serve("alpha", None, serve);
    entry.device = Device::Cpu;
    entry.max_queue_depth = max_queue_depth;
    let pre = vec![PreloadedModel {
        cfg: entry,
        model: build_tiny_model(0x1111_2222_3333_4444),
        draft: None,
        tok: build_chatml_tokenizer(),
    }];
    let rcfg = RouterConfig { metrics: true, ..RouterConfig::default() };
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let jh = std::thread::spawn(move || {
        let (_, res) = serve_router_preloaded(listener, rcfg, pre, vec![], Some(tx)).unwrap();
        res.unwrap();
    });
    (rx.recv().unwrap(), jh)
}

fn raw_http(addr: SocketAddr, method: &str, path: &str, body: &str, timeout: Duration) -> (u16, String, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(timeout)).unwrap();
    s.set_write_timeout(Some(timeout)).unwrap();
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    s.flush().unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (head, payload) = resp.split_once("\r\n\r\n").unwrap_or((&resp, ""));
    let code: u16 = head.lines().next().unwrap().split_whitespace().nth(1).unwrap().parse().unwrap();
    (code, head.to_string(), payload.to_string())
}

fn wait_until(what: &str, limit: Duration, mut pred: impl FnMut() -> bool) {
    let deadline = Instant::now() + limit;
    while !pred() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn join_within(jh: std::thread::JoinHandle<()>, limit: Duration, label: &str) {
    let deadline = Instant::now() + limit;
    while !jh.is_finished() {
        assert!(Instant::now() < deadline, "{label} did not exit within {limit:?}");
        std::thread::sleep(Duration::from_millis(5));
    }
    jh.join().unwrap();
}

#[test]
fn sizing_scales_past_32_slots_and_classifies_lanes() {
    // Single-model: slots + max_queue_depth, never capped at 32.
    let single = IngressSizing::for_single_model(64, 64);
    assert_eq!(single.control_workers, CONTROL_WORKERS);
    assert_eq!(single.generation_workers, 128);
    assert_eq!(single.generation_max_in_flight, 128);
    assert!(single.ingress_queue_cap <= 64, "ingress queue should stay short: {}", single.ingress_queue_cap);

    // Multi-model router: sum of (slots + per-model queue limit) across models.
    let router = IngressSizing::for_router([(16, 16), (16, 16), (16, 16), (16, 16)]);
    assert_eq!(router.generation_workers, 128);
    assert_eq!(router.generation_max_in_flight, 128);

    // Encoder: default keeps (8, 32) compatibility; large slot counts scale past 32.
    let enc_default = EncoderLimits::for_config(&ServeConfig::default());
    assert_eq!((enc_default.http_workers, enc_default.max_queued_conns), (8, 32));
    let enc_large = EncoderLimits::for_config(&ServeConfig { slots: 16, ..ServeConfig::default() });
    assert_eq!(enc_large.http_workers, 64);

    // Wildcard bind addresses convert to loopback for self-connect wakeups.
    assert_eq!(
        wake_accept_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 8080)),
        SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8080)
    );
    assert_eq!(
        wake_accept_addr(SocketAddr::new(IpAddr::V6(Ipv6Addr::UNSPECIFIED), 8080)),
        SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), 8080)
    );

    // Control vs generation lane classification.
    for (m, p) in [
        ("GET", "/health"),
        ("GET", "/v1/health"),
        ("GET", "/metrics"),
        ("GET", "/v1/models"),
        ("GET", "/props"),
        ("GET", "/slots"),
        ("GET", "/lora-adapters"),
        ("POST", "/lora-adapters"),
        ("GET", "/api/tags"),
        ("GET", "/api/ps"),
        ("GET", "/api/version"),
        ("POST", "/models/load"),
        ("POST", "/models/unload"),
        ("OPTIONS", "/v1/chat/completions"),
    ] {
        assert_eq!(classify_decoder_lane(m, p), Lane::Control, "{m} {p}");
    }
    for (m, p) in [
        ("POST", "/v1/chat/completions"),
        ("POST", "/v1/completions"),
        ("POST", "/v1/responses"),
        ("POST", "/v1/messages"),
        ("POST", "/v1/embeddings"),
        ("POST", "/v1/rerank"),
        ("POST", "/api/chat"),
        ("POST", "/api/generate"),
        ("POST", "/api/embed"),
    ] {
        assert_eq!(classify_decoder_lane(m, p), Lane::Generation, "{m} {p}");
    }
    assert_eq!(classify_encoder_lane("GET", "/health"), Lane::Control);
    assert_eq!(classify_encoder_lane("GET", "/v1/models"), Lane::Control);
    assert_eq!(classify_encoder_lane("POST", "/v1/embeddings"), Lane::Generation);
    assert_eq!(classify_encoder_lane("POST", "/api/embed"), Lane::Generation);
}

#[test]
fn router_control_lane_stays_fast_and_generation_lane_returns_429_when_saturated() {
    // 1 slot + 1 queue limit => generation lane capacity = 2 workers.
    let (h, jh) = spawn_router_single(1, 1);
    let addr = h.local_addr();

    let (entered_tx, entered_rx) = mpsc::channel::<()>();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let (entered_tx, release_rx) = (Mutex::new(entered_tx), Mutex::new(release_rx));
    let hits = Arc::new(AtomicUsize::new(0));
    h.router().set_step_hook(Arc::new(move |alias| {
        if alias == "alpha" && hits.fetch_add(1, Ordering::AcqRel) == 1 {
            let _ = entered_tx.lock().unwrap().send(());
            let _ = release_rx.lock().unwrap().recv_timeout(Duration::from_secs(30));
        }
    }));

    // Request 1 occupies slot 0 (generation worker 1/2), pinned at the step hook.
    let body = r#"{"model":"alpha","messages":[{"role":"user","content":"one"}],"max_tokens":4,"temperature":0.0,"stream":true}"#;
    let r1 = std::thread::spawn(move || raw_http(addr, "POST", "/v1/chat/completions", body, Duration::from_secs(30)));
    entered_rx.recv_timeout(Duration::from_secs(15)).expect("alpha never reached step hook");

    // Request 2 fills alpha's scheduler queue (generation worker 2/2).
    let r2 = std::thread::spawn(move || raw_http(addr, "POST", "/v1/chat/completions", body, Duration::from_secs(30)));
    wait_until("request 2 queued in alpha", Duration::from_secs(10), || {
        h.router().get_handle("alpha").unwrap().metrics_snapshot().2.queue_depth >= 1
    });

    // Now ALL generation workers (2/2) are occupied. Cheap/control endpoints MUST respond promptly.
    for path in ["/health", "/metrics", "/v1/models", "/slots", "/api/tags", "/api/ps", "/api/version"] {
        let t0 = Instant::now();
        let (code, _, payload) = raw_http(addr, "GET", path, "", Duration::from_secs(2));
        assert_eq!(code, 200, "{path} failed while generation saturated: {payload}");
        assert!(t0.elapsed() < Duration::from_millis(500), "{path} queued behind generation ({:?})", t0.elapsed());
    }

    // Extra generation requests MUST fail fast with 429 + Retry-After: 1 (endpoint-native JSON).
    for (path, req_body) in [
        ("/v1/chat/completions", body),
        ("/v1/messages", r#"{"model":"alpha","max_tokens":2,"messages":[{"role":"user","content":"three"}]}"#),
        ("/api/chat", r#"{"model":"alpha","stream":false,"messages":[{"role":"user","content":"three"}]}"#),
    ] {
        let t0 = Instant::now();
        let (code, head, payload) = raw_http(addr, "POST", path, req_body, Duration::from_secs(2));
        assert_eq!(code, 429, "{path}: expected 429, got {code}: {payload}");
        assert!(head.contains("Retry-After: 1"), "{path}: missing Retry-After header: {head}");
        assert!(t0.elapsed() < Duration::from_millis(500), "{path}: 429 was slow ({:?})", t0.elapsed());
    }

    // Release the step hook: active + queued requests finish with 200.
    release_tx.send(()).unwrap();
    assert_eq!(r1.join().unwrap().0, 200);
    assert_eq!(r2.join().unwrap().0, 200);

    h.shutdown();
    join_within(jh, Duration::from_secs(5), "router shutdown");
}

#[test]
fn single_model_control_lane_and_429_under_saturated_sse() {
    // 1 slot + 1 queue limit => 2 generation workers total.
    let cfg = ServeConfig {
        port: 0,
        slots: 1,
        ctx_size: 2048,
        prefill_chunk: 16,
        default_max_tokens: 64,
        alias: "tiny".into(),
        reasoning_split: false,
        metrics: true,
        max_queue_depth: 1,
        ..ServeConfig::default()
    };
    let (h, jh) = spawn_single(cfg);
    let addr = h.local_addr();

    // Long SSE stream pins slot 0 (worker 1/2), second request fills queue (worker 2/2).
    let long_body = r#"{"stream":true,"temperature":0.0,"max_tokens":1500,"prompt":"hello world"}"#;
    let mut s1 = TcpStream::connect(addr).unwrap();
    s1.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    write!(
        s1,
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{long_body}",
        long_body.len()
    )
    .unwrap();
    s1.flush().unwrap();
    // Wait until the SSE headers arrive so s1 is actively occupying slot 0.
    let mut first_buf = [0u8; 64];
    let n = s1.read(&mut first_buf).unwrap();
    assert!(n > 0 && std::str::from_utf8(&first_buf[..n]).unwrap_or("").starts_with("HTTP/1.1 200"));

    // Hold a second long request in the queue (worker 2/2).
    let mut s2 = TcpStream::connect(addr).unwrap();
    write!(
        s2,
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{long_body}",
        long_body.len()
    )
    .unwrap();
    s2.flush().unwrap();

    // Wait until generation capacity (slot + queue) is saturated and a 3rd request hits 429.
    let mut saw_429 = false;
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        let (code, head, _) = raw_http(
            addr,
            "POST",
            "/v1/completions",
            r#"{"stream":false,"max_tokens":2,"prompt":"hi"}"#,
            Duration::from_secs(2),
        );
        if code == 429 {
            assert!(head.contains("Retry-After: 1"), "missing Retry-After: {head}");
            saw_429 = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(saw_429, "expected 429 when single-model generation lane is saturated");

    // While all generation workers are saturated, /health and /metrics still answer immediately.
    for path in ["/health", "/metrics", "/v1/models", "/slots", "/props"] {
        let t0 = Instant::now();
        let (code, _, body) = raw_http(addr, "GET", path, "", Duration::from_secs(2));
        assert_eq!(code, 200, "{path}: {body}");
        assert!(t0.elapsed() < Duration::from_millis(500), "{path} stalled for {:?}", t0.elapsed());
    }

    drop(s1);
    drop(s2);
    h.shutdown();
    join_within(jh, Duration::from_secs(10), "single-model shutdown");
}

#[test]
fn whole_request_read_deadline_returns_408_on_slow_headers_and_body() {
    let cfg = ServeConfig {
        port: 0,
        slots: 1,
        ctx_size: 256,
        prefill_chunk: 16,
        alias: "tiny".into(),
        reasoning_split: false,
        request_read_timeout: Some(Duration::from_millis(250)),
        ..ServeConfig::default()
    };
    let (h, jh) = spawn_single(cfg);
    let addr = h.local_addr();

    // 1. Slowloris partial header: drips 1 byte every 40ms across the 250ms total deadline.
    {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        let t0 = Instant::now();
        for b in b"GET /health HTTP/1.1\r\nX-Slow: aaaaaaaaaaaaaaaaaaaa" {
            if s.write_all(&[*b]).is_err() {
                break;
            }
            let _ = s.flush();
            std::thread::sleep(Duration::from_millis(40));
            if t0.elapsed() > Duration::from_millis(700) {
                break;
            }
        }
        let mut resp = String::new();
        let _ = s.read_to_string(&mut resp);
        assert!(resp.starts_with("HTTP/1.1 408 Request Timeout"), "slow header response: {resp:?}");
        assert!(t0.elapsed() < Duration::from_secs(2), "408 took too long: {:?}", t0.elapsed());
    }

    // 2. Fast headers + slow body drip: total deadline spans headers + body combined.
    {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        let t0 = Instant::now();
        s.write_all(b"POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 500\r\n\r\n").unwrap();
        s.flush().unwrap();
        for _ in 0..20 {
            if s.write_all(b"x").is_err() {
                break;
            }
            let _ = s.flush();
            std::thread::sleep(Duration::from_millis(40));
            if t0.elapsed() > Duration::from_millis(700) {
                break;
            }
        }
        let mut resp = String::new();
        let _ = s.read_to_string(&mut resp);
        assert!(resp.starts_with("HTTP/1.1 408 Request Timeout"), "slow body response: {resp:?}");
    }

    // 3. Fast headers + stalled chunked body.
    {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        s.write_all(b"POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhi").unwrap();
        s.flush().unwrap();
        let mut resp = String::new();
        let _ = s.read_to_string(&mut resp);
        assert!(resp.starts_with("HTTP/1.1 408 Request Timeout"), "stalled chunked response: {resp:?}");
    }

    // 4. Server remains healthy after slowloris clients are rejected.
    let (code, _, body) = raw_http(addr, "GET", "/health", "", Duration::from_secs(2));
    assert_eq!(code, 200, "{body}");

    h.shutdown();
    join_within(jh, Duration::from_secs(3), "single-model shutdown after 408");

    // 5. Router enforces the same whole-request read deadline.
    let (rh, rjh) = spawn_router_single(1, 1);
    rh.router().set_request_read_timeout(Duration::from_millis(200));
    {
        let mut s = TcpStream::connect(rh.local_addr()).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        s.write_all(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 100\r\n\r\n{\"model\":")
            .unwrap();
        s.flush().unwrap();
        let mut resp = String::new();
        let _ = s.read_to_string(&mut resp);
        assert!(resp.starts_with("HTTP/1.1 408 Request Timeout"), "router slow body response: {resp:?}");
    }
    let (code, _, body) = raw_http(rh.local_addr(), "GET", "/health", "", Duration::from_secs(2));
    assert_eq!(code, 200, "router health after 408: {body}");
    rh.shutdown();
    join_within(rjh, Duration::from_secs(3), "router shutdown after 408");
}

#[test]
fn clean_shutdown_unblocks_blocking_accept_and_idle_clients_promptly() {
    // 1. Single-model idle server + an open silent TCP client must shut down promptly (< 1s, not 30s).
    let (h, jh) = spawn_single(ServeConfig {
        port: 0,
        slots: 1,
        ctx_size: 128,
        prefill_chunk: 16,
        alias: "tiny".into(),
        ..ServeConfig::default()
    });
    let _idle_socket = TcpStream::connect(h.local_addr()).unwrap();
    std::thread::sleep(Duration::from_millis(20));
    let t0 = Instant::now();
    h.shutdown();
    join_within(jh, Duration::from_secs(2), "single-model blocking accept shutdown");
    assert!(t0.elapsed() < Duration::from_secs(1), "shutdown took {:?} (expected < 1s)", t0.elapsed());

    // 2. Multi-model router idle server must unblock blocking accept() promptly.
    let (rh, rjh) = spawn_router_single(1, 2);
    let _router_idle = TcpStream::connect(rh.local_addr()).unwrap();
    std::thread::sleep(Duration::from_millis(20));
    let t1 = Instant::now();
    rh.shutdown();
    join_within(rjh, Duration::from_secs(2), "router blocking accept shutdown");
    assert!(t1.elapsed() < Duration::from_secs(1), "router shutdown took {:?} (expected < 1s)", t1.elapsed());
}
