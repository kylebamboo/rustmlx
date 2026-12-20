//! The encoder HTTP server's bounds: decoder-only options refused, a fixed HTTP worker pool
//! with a bounded connection queue (`503` beyond it), per-request input / token limits and the
//! attention-memory budget (micro-batches; `413` for an input that cannot fit).

#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

use rustmlx::encoder::EncoderModel;
use rustmlx::serve::{EncoderLimits, LoraSpec, ServeConfig, serve_encoder_with_limits, serve_encoder_with_listener};
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{Array, Device, Error, safetensors};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

fn temp_dir(tag: &str) -> TmpPath {
    static N: AtomicU64 = AtomicU64::new(0);
    TmpPath::dir("rustmlx-encserve", &format!("{tag}-{}", N.fetch_add(1, Ordering::Relaxed)))
}

fn det(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    (0..n)
        .map(|_| {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

/// One-layer BERT (`jina = false`) or Jina-BERT v2 (ALiBi, always the unfused attention).
fn tiny_model(jina: bool) -> TmpPath {
    let dir = temp_dir(if jina { "jina" } else { "bert" });
    let (v, d, h, inter) = (16, 16, 4, 32);
    let extra = if jina { r#""position_embedding_type": "alibi", "feed_forward_type": "geglu","# } else { "" };
    std::fs::write(
        dir.join("config.json"),
        format!(
            r#"{{"model_type": "bert", {extra} "hidden_size": {d}, "num_hidden_layers": 1, "num_attention_heads": {h},
                "intermediate_size": {inter}, "vocab_size": {v}, "max_position_embeddings": 32, "type_vocab_size": 2,
                "layer_norm_eps": 1e-12}}"#
        ),
    )
    .unwrap();
    let mut t: Vec<(String, Array)> = vec![];
    let mut push = |n: &str, s: &[usize], seed: u64, sc: f32| {
        t.push((n.into(), Array::from_slice(&det(s.iter().product(), seed, sc), s, Device::Cpu).unwrap()));
    };
    push("embeddings.word_embeddings.weight", &[v, d], 1, 0.2);
    if !jina {
        push("embeddings.position_embeddings.weight", &[32, d], 2, 0.2);
    }
    push("embeddings.token_type_embeddings.weight", &[2, d], 3, 0.1);
    push("embeddings.LayerNorm.weight", &[d], 4, 1.0);
    push("embeddings.LayerNorm.bias", &[d], 5, 0.05);
    let lp = "encoder.layer.0";
    for (k, s) in [("attention.self.query", 0), ("attention.self.key", 1), ("attention.self.value", 2), ("attention.output.dense", 3)] {
        push(&format!("{lp}.{k}.weight"), &[d, d], 10 + s * 2, 0.15);
        push(&format!("{lp}.{k}.bias"), &[d], 11 + s * 2, 0.05);
    }
    push(&format!("{lp}.attention.output.LayerNorm.weight"), &[d], 18, 1.0);
    push(&format!("{lp}.attention.output.LayerNorm.bias"), &[d], 19, 0.05);
    if jina {
        push(&format!("{lp}.mlp.gated_layers.weight"), &[2 * inter, d], 20, 0.15);
        push(&format!("{lp}.mlp.wo.weight"), &[d, inter], 22, 0.15);
        push(&format!("{lp}.mlp.wo.bias"), &[d], 23, 0.05);
        push(&format!("{lp}.mlp.layernorm.weight"), &[d], 24, 1.0);
        push(&format!("{lp}.mlp.layernorm.bias"), &[d], 25, 0.05);
    } else {
        push(&format!("{lp}.intermediate.dense.weight"), &[inter, d], 20, 0.15);
        push(&format!("{lp}.intermediate.dense.bias"), &[inter], 21, 0.05);
        push(&format!("{lp}.output.dense.weight"), &[d, inter], 22, 0.15);
        push(&format!("{lp}.output.dense.bias"), &[d], 23, 0.05);
        push(&format!("{lp}.output.LayerNorm.weight"), &[d], 24, 1.0);
        push(&format!("{lp}.output.LayerNorm.bias"), &[d], 25, 0.05);
    }
    let refs: Vec<(&str, &Array)> = t.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[]).unwrap();
    dir
}

fn tokenizer() -> Tokenizer {
    let j = r###"{
      "version": "1.0",
      "normalizer": { "type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "strip_accents": true, "lowercase": true },
      "pre_tokenizer": { "type": "BertPreTokenizer" },
      "post_processor": { "type": "BertProcessing", "sep": ["[SEP]", 2], "cls": ["[CLS]", 1] },
      "decoder": { "type": "WordPiece", "prefix": "##", "cleanup": true },
      "model": { "type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##", "max_input_chars_per_word": 100,
        "vocab": { "[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3, "hello": 4, "world": 5, "rust": 6 } }
    }"###;
    Tokenizer::from_json(&rustmlx::json::parse_bytes(j.as_bytes()).unwrap()).unwrap()
}

struct Server {
    addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<rustmlx::Result<()>>>,
}

impl Server {
    fn start(dir: &std::path::Path, limits: Option<EncoderLimits>) -> Server {
        let model = EncoderModel::load(dir, Device::Cpu).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let shutdown = Arc::new(AtomicBool::new(false));
        let sd = Arc::clone(&shutdown);
        let cfg = ServeConfig { alias: "enc".into(), ..ServeConfig::default() };
        let tok = tokenizer();
        let handle = std::thread::spawn(move || match limits {
            Some(l) => serve_encoder_with_limits(model, tok, cfg, listener, sd, l),
            None => serve_encoder_with_listener(model, tok, cfg, listener, sd),
        });
        Server { addr, shutdown, handle: Some(handle) }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn req(addr: SocketAddr, method: &str, path: &str, body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    let r = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    s.write_all(r.as_bytes()).unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (head, b) = resp.split_once("\r\n\r\n").unwrap();
    (head.split_whitespace().nth(1).unwrap().parse().unwrap(), b.to_string())
}

#[test]
fn encoder_server_refuses_decoder_options() {
    let dir = tiny_model(false);
    let lora = ServeConfig { lora: vec![LoraSpec { path: "adapter".into(), scale: 1.0 }], ..ServeConfig::default() };
    let mtp = ServeConfig { mtp_draft_k: Some(1), ..ServeConfig::default() };
    for (what, cfg) in [("--lora", lora), ("--mtp", mtp)] {
        let model = EncoderModel::load(&dir, Device::Cpu).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        // already shut down: a server that ignores the option returns Ok at once
        let r = serve_encoder_with_listener(model, tokenizer(), cfg, listener, Arc::new(AtomicBool::new(true)));
        match r {
            Err(Error::InvalidArgument(m)) => assert!(m.contains(what), "{m}"),
            other => panic!("{what} must be refused, got {other:?}"),
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Default limits (2 slots): 8 workers, 32 queued connections. With every worker and queue
/// place held by idle clients the next connection gets `503` at once; once they leave the
/// server answers again (no leaked threads or handles).
#[test]
fn encoder_server_bounds_connections() {
    let dir = tiny_model(false);
    let srv = Server::start(&dir, None);
    let limits = EncoderLimits::for_config(&ServeConfig::default());
    assert_eq!((limits.http_workers, limits.max_queued_conns), (8, 32));
    let capacity = limits.http_workers + limits.max_queued_conns;
    let mut idle: Vec<TcpStream> = (0..capacity).map(|_| TcpStream::connect(srv.addr).unwrap()).collect();
    // The busy reply is written at accept, before any request is read, but only once every
    // worker and queue place is taken. Under load the server may not have accepted all idle
    // clients yet, so a probe can still land in a free place and get no reply: keep it as one
    // more idle client and probe again, instead of assuming a fixed settle time.
    let deadline = std::time::Instant::now() + Duration::from_secs(60);
    let resp = loop {
        let mut probe = TcpStream::connect(srv.addr).unwrap();
        probe.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let mut resp = String::new();
        match probe.read_to_string(&mut resp) {
            Ok(_) if !resp.is_empty() => break resp,
            _ => {
                assert!(std::time::Instant::now() < deadline, "no 503 within 60 s ({} extra probes held)", idle.len() - capacity);
                assert!(idle.len() < capacity + 8, "probes keep getting accepted: the connection bound is not enforced");
                idle.push(probe);
            }
        }
    };
    assert!(resp.starts_with("HTTP/1.1 503") && resp.contains("server_busy"), "{resp}");
    // freed slots come back once the server notices the closed connections (bounded wait)
    drop(idle);
    let deadline = std::time::Instant::now() + Duration::from_secs(60);
    loop {
        let mut probe = TcpStream::connect(srv.addr).unwrap();
        probe.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        probe.write_all(b"GET /health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n").unwrap();
        let mut resp = String::new();
        let _ = probe.read_to_string(&mut resp);
        if resp.starts_with("HTTP/1.1 200") {
            break;
        }
        assert!(std::time::Instant::now() < deadline, "/health never recovered after the idle clients left: {resp}");
        std::thread::sleep(Duration::from_millis(20));
    }
    drop(srv);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn encoder_server_limits_inputs_per_request() {
    let dir = tiny_model(false);
    let srv = Server::start(&dir, None);
    let many = vec!["\"hello\""; 2049].join(",");
    let (code, body) = req(srv.addr, "POST", "/v1/embeddings", &format!(r#"{{"input":[{many}]}}"#));
    assert_eq!(code, 413, "{body}");
    let ok = ["\"hello\""; 8].join(",");
    assert_eq!(req(srv.addr, "POST", "/v1/embeddings", &format!(r#"{{"input":[{ok}]}}"#)).0, 200);
    drop(srv);
    let _ = std::fs::remove_dir_all(&dir);
}

fn embeddings(body: &str) -> Vec<Vec<f32>> {
    let j = rustmlx::json::parse_bytes(body.as_bytes()).unwrap();
    j.get("data")
        .and_then(|d| d.as_array())
        .unwrap()
        .iter()
        .map(|item| item.get("embedding").and_then(|e| e.as_array()).unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect())
        .collect()
}

/// ALiBi (Jina-v2) forwards always materialise `[B, H, T, T]` scores: a batch over the budget
/// runs as micro-batches (same vectors as one input at a time), an input that cannot fit alone
/// is refused with `413`.
#[test]
fn encoder_server_attention_budget_micro_batches_and_refuses() {
    let dir = tiny_model(true);
    let reference = EncoderModel::load(&dir, Device::Cpu).unwrap();
    let tok = tokenizer();
    // [CLS] w x3 [SEP] = 5 tokens: 4 heads * 25 * 4 bytes * (2 + 1) = 1200 bytes alone
    let limits = EncoderLimits { attn_bytes_budget: 1500, ..EncoderLimits::for_config(&ServeConfig::default()) };
    let srv = Server::start(&dir, Some(limits));
    let texts = ["hello world rust", "rust rust hello", "world hello"];
    let quoted: Vec<String> = texts.iter().map(|t| format!("\"{t}\"")).collect();
    let (code, body) = req(srv.addr, "POST", "/v1/embeddings", &format!(r#"{{"input":[{}]}}"#, quoted.join(",")));
    assert_eq!(code, 200, "{body}");
    let got = embeddings(&body);
    for (i, t) in texts.iter().enumerate() {
        let ids = tok.encode(t, true).unwrap();
        let want = reference.embed(&ids, None, None, None).unwrap().to_vec().unwrap();
        assert_eq!(got[i], want, "input {i}");
    }
    let (code, body) = req(srv.addr, "POST", "/v1/embeddings", r#"{"input":"hello world rust hello world rust"}"#);
    assert_eq!(code, 413, "{body}");
    drop(srv);
    let _ = std::fs::remove_dir_all(&dir);
}
