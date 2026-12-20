//! `rustmlx serve` KV persistence and context management: slot save / restore / erase
//! (`--slot-save-path`), the persistent `--cache-disk` prompt cache across a server restart, and
//! `--context-shift`, on a dense (stateless) and a hybrid (recurrent) synthetic model.

#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "../support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

mod models;

use models::{build_chatml_tokenizer, build_tiny_hybrid, build_tiny_model};
use rustmlx::json;
use rustmlx::serve::{PersistConfig, ServeConfig, ShutdownHandle, serve_with_listener};
use rustmlx::{Device, Error};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::mpsc;

fn tmp_dir(name: &str) -> TmpPath {
    TmpPath::dir("rmx-persist", name)
}

fn cfg(persist: PersistConfig, ctx_size: usize) -> ServeConfig {
    ServeConfig {
        host: "127.0.0.1".into(),
        port: 0,
        slots: 1,
        ctx_size,
        prefill_chunk: 16,
        default_max_tokens: 8,
        alias: "persist".into(),
        reasoning_split: false,
        persist,
        ..ServeConfig::default()
    }
}

fn spawn(cfg: ServeConfig, hybrid: bool) -> (ShutdownHandle, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let jh = std::thread::spawn(move || {
        let tok = build_chatml_tokenizer();
        let model = if hybrid { build_tiny_hybrid() } else { build_tiny_model(Device::Gpu) };
        let (_, res) = serve_with_listener(listener, &model, &tok, cfg, Some(tx)).unwrap();
        res.unwrap();
    });
    (rx.recv().unwrap(), jh)
}

fn stop(h: ShutdownHandle, jh: std::thread::JoinHandle<()>) {
    h.shutdown();
    jh.join().unwrap();
}

fn http(addr: SocketAddr, path: &str, body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    write!(
        s,
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (head, payload) = resp.split_once("\r\n\r\n").unwrap();
    let code = head.split_whitespace().nth(1).unwrap().parse().unwrap();
    (code, payload.to_string())
}

struct Completion {
    text: String,
    prompt_tokens: u64,
    cached: u64,
    completion_tokens: u64,
    finish: String,
}

fn complete(addr: SocketAddr, prompt: &str, max_tokens: usize, cache_prompt: bool) -> Completion {
    let body = format!(
        "{{\"prompt\":{},\"max_tokens\":{max_tokens},\"temperature\":0.0,\"cache_prompt\":{cache_prompt}}}",
        rustmlx::serve::chat::json_quote(prompt)
    );
    let (code, payload) = http(addr, "/v1/completions", &body);
    assert_eq!(code, 200, "{payload}");
    let j = json::parse(&payload).unwrap();
    let u = j.get("usage").unwrap();
    let ch = &j.get("choices").unwrap().as_array().unwrap()[0];
    Completion {
        text: ch.get("text").unwrap().as_str().unwrap().to_string(),
        prompt_tokens: u.get("prompt_tokens").unwrap().as_u64().unwrap(),
        cached: u.get("prompt_tokens_details").unwrap().get("cached_tokens").unwrap().as_u64().unwrap(),
        completion_tokens: u.get("completion_tokens").unwrap().as_u64().unwrap(),
        finish: ch.get("finish_reason").unwrap().as_str().unwrap().to_string(),
    }
}

fn slot_action(addr: SocketAddr, action: &str, filename: Option<&str>) -> (u16, json::Json, String) {
    let body = filename.map_or_else(|| "{}".to_string(), |f| format!("{{\"filename\":{}}}", rustmlx::serve::chat::json_quote(f)));
    let (code, payload) = http(addr, &format!("/slots/0?action={action}"), &body);
    (code, json::parse(&payload).unwrap(), payload)
}

fn num(j: &json::Json, k: &str) -> u64 {
    j.get(k).unwrap_or_else(|| panic!("missing {k}")).as_u64().unwrap()
}

const PROMPT: &str = "The quick brown fox jumps over the lazy dog while counting one two three four five six";

/// save -> erase -> restore -> continue gives the same tokens as a cold prefill of the same
/// prompt, reusing exactly the restored tokens; a second server instance restoring the file does
/// too; a different model id, bad filenames and missing files are refused.
fn save_restore_roundtrip(hybrid: bool) {
    let dir = tmp_dir(if hybrid { "slots-hybrid" } else { "slots-dense" });
    let pc = PersistConfig { slot_save_path: Some(dir.to_path_buf()), model_id: "tiny-a".into(), ..PersistConfig::default() };
    let (h, jh) = spawn(cfg(pc.clone(), 512), hybrid);
    let addr = h.local_addr();

    // cache_prompt: false publishes nothing into the shared prefix cache, so a later hit can
    // only come from the restored slot; max_tokens 1 leaves exactly the prompt in KV (the byte
    // tokenizer encodes `PROMPT + suffix` as PROMPT's tokens followed by the suffix's)
    let first = complete(addr, PROMPT, 1, false);
    let (code, save, raw) = slot_action(addr, "save", Some("s.bin"));
    assert_eq!(code, 200, "{raw}");
    let n_saved = num(&save, "n_saved");
    assert!(n_saved == first.prompt_tokens && num(&save, "n_written") > 0, "{raw}");
    assert_eq!(save.get("filename").unwrap().as_str(), Some("s.bin"));
    assert!(save.get("timings").unwrap().get("save_ms").is_some());

    let (code, erase, raw) = slot_action(addr, "erase", None);
    assert_eq!((code, num(&erase, "n_erased")), (200, n_saved), "{raw}");
    let (code, rest, raw) = slot_action(addr, "restore", Some("s.bin"));
    assert_eq!(code, 200, "{raw}");
    assert_eq!(num(&rest, "n_restored"), n_saved);
    assert_eq!(num(&rest, "n_read"), num(&save, "n_written"));

    let next = format!("{PROMPT} and then some more words");
    let warm = complete(addr, &next, 8, true);
    assert_eq!(warm.cached, n_saved, "restored KV not reused");
    let cold = complete(addr, &next, 8, false);
    assert_eq!(cold.cached, 0);
    assert_eq!(warm.text, cold.text, "restored continuation diverged from a cold prefill");

    for bad in ["../x.bin", "a/b", ".hidden", ""] {
        assert_eq!(slot_action(addr, "save", Some(bad)).0, 400, "{bad:?}");
    }
    assert_eq!(slot_action(addr, "restore", Some("missing.bin")).0, 404);
    assert_eq!(slot_action(addr, "nope", Some("s.bin")).0, 400);
    stop(h, jh);

    // a fresh server instance (as after a restart) restores the same state
    let (h, jh) = spawn(cfg(pc.clone(), 512), hybrid);
    assert_eq!(slot_action(h.local_addr(), "restore", Some("s.bin")).0, 200);
    let again = complete(h.local_addr(), &next, 8, true);
    assert_eq!((again.cached, again.text.as_str()), (n_saved, cold.text.as_str()));
    stop(h, jh);

    // another model / weights identity is refused
    let other = PersistConfig { model_id: "tiny-b".into(), ..pc };
    let (h, jh) = spawn(cfg(other, 512), hybrid);
    let (code, _, raw) = slot_action(h.local_addr(), "restore", Some("s.bin"));
    assert_eq!(code, 400, "{raw}");
    assert!(raw.contains("different model") && raw.contains("id"), "{raw}");
    stop(h, jh);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn slot_save_restore_is_bit_exact_dense() {
    save_restore_roundtrip(false);
}

#[test]
fn slot_save_restore_is_bit_exact_hybrid() {
    save_restore_roundtrip(true);
}

#[test]
fn slot_actions_need_slot_save_path() {
    let (h, jh) = spawn(cfg(PersistConfig::default(), 512), false);
    assert_eq!(slot_action(h.local_addr(), "save", Some("s.bin")).0, 501);
    stop(h, jh);
}

/// A restarted server loads the prompt prefix from `--cache-disk` instead of prefilling it, with
/// the same output; a server of another model id ignores the files.
fn disk_cache_survives_restart(hybrid: bool) {
    let dir = tmp_dir(if hybrid { "disk-hybrid" } else { "disk-dense" });
    let pc = PersistConfig { cache_disk: Some(dir.to_path_buf()), cache_disk_min_tokens: 16, model_id: "tiny-a".into(), ..PersistConfig::default() };
    let long = format!("{PROMPT}. {PROMPT}, again and again.");

    let (h, jh) = spawn(cfg(pc.clone(), 512), hybrid);
    let first = complete(h.local_addr(), &long, 6, true);
    assert_eq!(first.cached, 0);
    stop(h, jh);
    let files: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().filter(|e| e.path().extension().is_some_and(|x| x == "rmxkv")).collect();
    assert!(!files.is_empty(), "nothing spilled to {}", dir.display());

    let (h, jh) = spawn(cfg(pc.clone(), 512), hybrid);
    let second = complete(h.local_addr(), &long, 6, true);
    assert!(second.cached + 16 >= second.prompt_tokens && second.cached > 0, "disk prefix not reused: {} of {}", second.cached, second.prompt_tokens);
    assert_eq!(second.text, first.text, "disk-cached prefix changed the output");
    stop(h, jh);

    let (h, jh) = spawn(cfg(PersistConfig { model_id: "tiny-b".into(), ..pc }, 512), hybrid);
    assert_eq!(complete(h.local_addr(), &long, 6, true).cached, 0, "another model reused the disk cache");
    stop(h, jh);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn disk_prompt_cache_survives_restart_dense() {
    disk_cache_survives_restart(false);
}

#[test]
fn disk_prompt_cache_survives_restart_hybrid() {
    disk_cache_survives_restart(true);
}

/// With `--context-shift`, generation continues past ctx_size and prompts longer than ctx_size
/// are truncated (head + tail) instead of refused; without it they are refused.
#[test]
fn context_shift_generates_past_ctx() {
    let pc = PersistConfig { context_shift: true, n_keep: 4, ..PersistConfig::default() };
    let (h, jh) = spawn(cfg(pc, 48), false);
    let addr = h.local_addr();
    let out = complete(addr, "Once upon a time", 120, true);
    assert_eq!(out.completion_tokens, 120, "finish {}: {:?}", out.finish, out.text);
    assert!(out.prompt_tokens + out.completion_tokens > 48);
    assert!(!out.text.is_empty());
    let long = complete(addr, &PROMPT.repeat(2), 4, true);
    assert!(long.prompt_tokens < 48, "{}", long.prompt_tokens);
    // the shifted slot is cut back before reuse: a later request still works and matches cold
    let warm = complete(addr, "Once upon a time there", 6, true);
    let cold = complete(addr, "Once upon a time there", 6, false);
    assert_eq!(warm.text, cold.text);
    stop(h, jh);

    let (h, jh) = spawn(cfg(PersistConfig::default(), 48), false);
    let body = format!("{{\"prompt\":{},\"max_tokens\":4}}", rustmlx::serve::chat::json_quote(&PROMPT.repeat(2)));
    assert_eq!(http(h.local_addr(), "/v1/completions", &body).0, 400);
    stop(h, jh);
}

#[test]
fn context_shift_is_refused_for_hybrid_models() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let tok = build_chatml_tokenizer();
    let model = build_tiny_hybrid();
    let pc = PersistConfig { context_shift: true, ..PersistConfig::default() };
    match serve_with_listener(listener, &model, &tok, cfg(pc, 64), None) {
        Err(Error::Unsupported(m)) => assert!(m.contains("context-shift"), "{m}"),
        Err(e) => panic!("unexpected error {e}"),
        Ok(_) => panic!("hybrid --context-shift was accepted"),
    }
}

/// `--context-shift` applies on every generation endpoint, not only the OpenAI ones: an
/// over-long prompt is truncated and served on `/v1/responses`, `/v1/messages`, `/api/chat` and
/// `/api/generate`, and refused on each of them without the flag.
#[test]
fn context_shift_applies_on_every_generation_endpoint() {
    let p = rustmlx::serve::chat::json_quote(&PROMPT.repeat(2));
    let msgs = format!("[{{\"role\":\"user\",\"content\":{p}}}]");
    let reqs = [
        ("/v1/responses", format!("{{\"input\":{p},\"max_output_tokens\":4,\"temperature\":0}}")),
        ("/v1/messages", format!("{{\"model\":\"persist\",\"max_tokens\":4,\"messages\":{msgs}}}")),
        ("/api/chat", format!("{{\"model\":\"persist\",\"stream\":false,\"messages\":{msgs},\"options\":{{\"num_predict\":4}}}}")),
        ("/api/generate", format!("{{\"model\":\"persist\",\"stream\":false,\"prompt\":{p},\"options\":{{\"num_predict\":4}}}}")),
    ];
    let pc = PersistConfig { context_shift: true, n_keep: 4, ..PersistConfig::default() };
    let (h, jh) = spawn(cfg(pc, 48), false);
    for (path, body) in &reqs {
        let (code, payload) = http(h.local_addr(), path, body);
        assert_eq!(code, 200, "{path} with --context-shift: {payload}");
    }
    stop(h, jh);
    let (h, jh) = spawn(cfg(PersistConfig::default(), 48), false);
    for (path, body) in &reqs {
        assert_eq!(http(h.local_addr(), path, body).0, 400, "{path} without --context-shift");
    }
    stop(h, jh);
}
