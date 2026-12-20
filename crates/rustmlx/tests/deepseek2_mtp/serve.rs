//! `rustmlx serve` with a DeepSeek2 MTP head: MTP keeps drafting after partial prefix reuse
//! (in-slot rewind, partial radix hit, `--cache-disk` entry at a shorter common prefix), the
//! disk cache stores MTP entries as reusable at any common prefix, and outputs stay identical
//! to serving without MTP.

use super::fixture::{build_synthetic_deepseek2_mtp_gguf, load};
use rustmlx::gguf::{ArrayValue, GgufLoadOptions, Header, Value};
use rustmlx::json;
use rustmlx::serve::{PersistConfig, ServeConfig, ShutdownHandle, SpecConfig, serve_with_listener};
use rustmlx::tokenizer::Tokenizer;
use crate::tmp_path::TmpPath;
use rustmlx::Device;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;

const V: usize = 264;

fn byte_char(b: u8) -> char {
    let direct = |c: u8| (33..=126).contains(&c) || (161..=172).contains(&c) || c >= 174;
    if direct(b) { b as char } else { char::from_u32(256 + (0..b).filter(|&p| !direct(p)).count() as u32).unwrap() }
}

fn tokenizer() -> Tokenizer {
    let mut tokens: Vec<String> = (0u8..=255).map(|b| byte_char(b).to_string()).collect();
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

fn spawn(mtp: bool, persist: PersistConfig) -> (ShutdownHandle, std::thread::JoinHandle<()>) {
    spawn_with(mtp, false, persist)
}

fn spawn_with(mtp: bool, ngram: bool, persist: PersistConfig) -> (ShutdownHandle, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let jh = std::thread::spawn(move || {
        let bytes = build_synthetic_deepseek2_mtp_gguf("deepseek2", 1, true, false, V).unwrap();
        static SPAWNED: AtomicUsize = AtomicUsize::new(0);
        let tag = format!("serve_{}", SPAWNED.fetch_add(1, Ordering::Relaxed));
        let model = load(&tag, &bytes, Device::Gpu, GgufLoadOptions::default()).unwrap();
        let cfg = ServeConfig {
            host: "127.0.0.1".into(),
            port: 0,
            slots: 1,
            ctx_size: 512,
            prefill_chunk: 16,
            default_max_tokens: 8,
            alias: "ds2-mtp".into(),
            reasoning_split: false,
            metrics: true,
            mtp_draft_k: if mtp { None } else { Some(0) },
            // Without n-gram lookup MTP is the only drafter, so the draft counter measures MTP.
            spec: SpecConfig { ngram: Some(ngram), ..SpecConfig::default() },
            persist,
            ..ServeConfig::default()
        };
        let (_, res) = serve_with_listener(listener, &model, &tokenizer(), cfg, Some(tx)).unwrap();
        res.unwrap();
    });
    (rx.recv().unwrap(), jh)
}

fn stop(h: ShutdownHandle, jh: std::thread::JoinHandle<()>) {
    h.shutdown();
    jh.join().unwrap();
}

fn http(addr: SocketAddr, method: &str, path: &str, body: &str) -> String {
    let mut s = TcpStream::connect(addr).unwrap();
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (head, payload) = resp.split_once("\r\n\r\n").unwrap();
    assert!(head.contains(" 200 "), "{head}\n{payload}");
    payload.to_string()
}

/// `(text, cached prompt tokens)` of a seeded completion.
fn complete(addr: SocketAddr, prompt: &str, max_tokens: usize, temperature: f32) -> (String, u64) {
    let body = format!(
        "{{\"prompt\":{},\"max_tokens\":{max_tokens},\"temperature\":{temperature},\"top_k\":40,\"seed\":7,\"cache_prompt\":true}}",
        rustmlx::serve::chat::json_quote(prompt)
    );
    let j = json::parse(&http(addr, "POST", "/v1/completions", &body)).unwrap();
    let text = j.get("choices").unwrap().as_array().unwrap()[0].get("text").unwrap().as_str().unwrap().to_string();
    let cached = j.get("usage").unwrap().get("prompt_tokens_details").unwrap().get("cached_tokens").unwrap().as_u64().unwrap();
    (text, cached)
}

fn metric(m: &str, name: &str) -> u64 {
    let line = m.lines().find(|l| l.starts_with(&format!("rustmlx:{name} "))).unwrap_or_else(|| panic!("no {name}:\n{m}"));
    line.rsplit(' ').next().unwrap().parse().unwrap()
}

/// Draft tokens proposed once `completed` requests are recorded (a request's metrics are folded
/// in just after its response is sent).
fn drafted(addr: SocketAddr, completed: u64) -> u64 {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while std::time::Instant::now() < deadline {
        let m = http(addr, "GET", "/metrics", "");
        if metric(&m, "requests_completed_total") >= completed {
            return metric(&m, "n_draft_total");
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    panic!("{completed} completed requests never showed up in /metrics");
}

const P1: &str = "Alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november";
const P2: &str = "Alpha bravo charlie delta echo foxtrot golf hotel -- a different ending for this request";

fn tmp_dir(name: &str) -> TmpPath {
    TmpPath::dir("rmx-mtp", name)
}

/// A request that reuses only part of the slot's cached prefix still drafts with MTP, and every
/// output equals serving without MTP (greedy and seeded sampling).
#[test]
fn serve_mtp_resumes_after_partial_prefix_reuse() {
    for temp in [0.0f32, 0.9] {
        let (h, jh) = spawn(true, PersistConfig::default());
        let addr = h.local_addr();
        let a = complete(addr, P1, 16, temp);
        let d1 = drafted(addr, 1);
        assert!(d1 > 0, "temp={temp}: MTP never drafted");
        let b = complete(addr, P2, 16, temp);
        let d2 = drafted(addr, 2);
        assert!(b.1 > 0, "temp={temp}: the shared prefix was not reused");
        assert!(d2 > d1, "temp={temp}: no MTP drafts after a partial prefix reuse ({d1} -> {d2})");
        stop(h, jh);

        let (h, jh) = spawn(false, PersistConfig::default());
        let addr = h.local_addr();
        assert_eq!(complete(addr, P1, 16, temp).0, a.0, "temp={temp}: MTP changed the first output");
        assert_eq!(complete(addr, P2, 16, temp).0, b.0, "temp={temp}: MTP changed the reused-prefix output");
        assert_eq!(drafted(addr, 2), 0);
        stop(h, jh);
    }
}

/// With MTP, `--cache-disk` entries stay usable at a shorter common prefix after a restart, and
/// MTP resumes from the partial hit.
#[test]
fn serve_mtp_disk_cache_entries_reuse_at_common_prefix() {
    let dir = tmp_dir("disk");
    let pc = PersistConfig { cache_disk: Some(dir.to_path_buf()), cache_disk_min_tokens: 16, model_id: "ds2-mtp".into(), ..PersistConfig::default() };
    let (h, jh) = spawn(true, pc.clone());
    complete(h.local_addr(), P1, 8, 0.0);
    stop(h, jh);

    let (h, jh) = spawn(true, pc);
    let addr = h.local_addr();
    let (text, cached) = complete(addr, P2, 16, 0.0);
    assert!(cached > 0, "the disk entry was not reused at the common prefix");
    assert!(drafted(addr, 1) > 0, "no MTP drafts after a partial disk-cache hit");
    stop(h, jh);
    let _ = std::fs::remove_dir_all(&dir);

    let (h, jh) = spawn(false, PersistConfig::default());
    assert_eq!(complete(h.local_addr(), P2, 16, 0.0).0, text, "the disk-cached prefix changed the output");
    stop(h, jh);
}

/// Once MTP backs off (the synthetic head's drafts are rejected), n-gram prompt lookup drafts on
/// the steps MTP skips and the MTP state follows the tokens it commits; outputs stay identical to
/// plain decoding.
#[test]
fn serve_ngram_drafts_while_mtp_is_backed_off() {
    let prompt = "one two three one two three one two three one two three one two three one two";
    let run = |mtp: bool, ngram: bool| {
        let (h, jh) = spawn_with(mtp, ngram, PersistConfig::default());
        let addr = h.local_addr();
        let out = complete(addr, prompt, 160, 0.0);
        let d = drafted(addr, 1);
        stop(h, jh);
        (out.0, d)
    };
    let (plain, _) = run(false, false);
    let (mtp_only, d_mtp) = run(true, false);
    let (both, d_both) = run(true, true);
    assert_eq!(mtp_only, plain, "MTP changed the output");
    assert_eq!(both, plain, "MTP with n-gram lookup changed the output");
    assert!(d_mtp > 0, "MTP never drafted");
    assert!(d_both > d_mtp, "n-gram lookup never drafted next to a backed-off MTP head ({d_mtp} vs {d_both})");
}
