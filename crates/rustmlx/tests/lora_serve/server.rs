//! `rustmlx serve` with runtime LoRA adapters: per-request `lora` selection (bit-identical to an
//! attached adapter at scale 1 and to the base model at scale 0), mixed adapter sets in one
//! batched decode, `/lora-adapters`, and adapter-keyed prefix caches.

use super::common::{D, random_adapter, temp_dir, tiny_model, tiny_model_sized, tokenizer};
use crate::tmp_path::TmpPath;
use rustmlx::steer::{PositionTarget, ResidualSteer};
use rustmlx::json;
use rustmlx::lora::LoraAdapter;
use rustmlx::serve::{LoraSpec, PersistConfig, ServeConfig, ShutdownHandle, serve_with_listener_spec};
use rustmlx::Device;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::{Arc, Barrier, mpsc};

const PROMPTS: [&str; 3] = ["alpha bravo", "charlie delta echo foxtrot", "golf hotel"];
const MAX: usize = 14;

/// Save the two test adapters under temp dir `name`: `(root guard, ad0 dir, ad1 dir)`.
fn adapter_dirs(name: &str) -> (TmpPath, PathBuf, PathBuf) {
    let root = temp_dir(name);
    let model = tiny_model(Device::Gpu);
    let (d0, d1) = (root.join("ad0"), root.join("ad1"));
    random_adapter(&model, 31, &["q_proj", "v_proj", "down_proj"], 0.8).save(&d0).unwrap();
    random_adapter(&model, 32, &["k_proj", "o_proj", "up_proj"], 0.8).save(&d1).unwrap();
    (root, d0, d1)
}

/// Serve the tiny model with `slots`; `attach`: a PEFT dir attached as `model.adapter`.
fn spawn(slots: usize, attach: Option<PathBuf>, lora: Vec<LoraSpec>) -> (ShutdownHandle, std::thread::JoinHandle<()>) {
    spawn_with(slots, attach, lora, PersistConfig::default())
}

fn spawn_with(
    slots: usize, attach: Option<PathBuf>, lora: Vec<LoraSpec>, persist: PersistConfig,
) -> (ShutdownHandle, std::thread::JoinHandle<()>) {
    spawn_full(slots, attach, lora, persist, false, None)
}

/// `with_draft`: serve with a draft model whose layer shapes differ from the target's (no adapter
/// of the target fits it). `steer`: add a fixed direction at this scale to block 1's output (a
/// control vector).
fn spawn_full(
    slots: usize, attach: Option<PathBuf>, lora: Vec<LoraSpec>, persist: PersistConfig, with_draft: bool,
    steer: Option<f32>,
) -> (ShutdownHandle, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let cfg = ServeConfig {
        port: 0,
        slots,
        ctx_size: 256,
        prefill_chunk: 128,
        coop_prefill_chunk: Some(128),
        default_max_tokens: MAX,
        alias: "lora-test".into(),
        reasoning_split: false,
        lora,
        persist,
        ..ServeConfig::default()
    };
    let jh = std::thread::spawn(move || {
        let tok = tokenizer();
        let mut model = tiny_model(Device::Gpu);
        if let Some(d) = attach {
            LoraAdapter::load_into(d, &mut model).unwrap();
        }
        if let Some(alpha) = steer {
            let dir: Vec<f32> = (0..D).map(|i| if i % 3 == 0 { 0.5 } else { -0.25 }).collect();
            let dir = rustmlx::Array::from_slice(&dir, &[D], Device::Gpu).unwrap();
            let hook = ResidualSteer::add_direction(1, PositionTarget::All, dir, alpha).unwrap();
            model.steer = Some(ResidualSteer::multi(vec![hook]).unwrap());
        }
        let draft = with_draft.then(|| tiny_model_sized(Device::Gpu, 16, 32, 0xD0AF_7123));
        let _ = serve_with_listener_spec(listener, &model, draft.as_ref(), &tok, cfg, Some(tx)).unwrap();
    });
    (rx.recv().unwrap(), jh)
}

fn http(addr: SocketAddr, method: &str, path: &str, body: &str) -> (u16, String) {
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
    let code = head.lines().next().unwrap().split_whitespace().nth(1).unwrap().parse().unwrap();
    (code, payload.to_string())
}

/// Greedy chat completion text; `lora`: the raw JSON of the request's `lora` field, if any.
fn chat(addr: SocketAddr, prompt: &str, lora: Option<&str>, cache_prompt: bool) -> String {
    let lora = lora.map_or(String::new(), |l| format!(",\"lora\":{l}"));
    let body = format!(
        r#"{{"messages":[{{"role":"user","content":"{prompt}"}}],"max_tokens":{MAX},"temperature":0,"stream":false,"cache_prompt":{cache_prompt}{lora}}}"#
    );
    let (code, payload) = http(addr, "POST", "/v1/chat/completions", &body);
    assert_eq!(code, 200, "HTTP {code}: {payload}");
    let v = json::parse(&payload).unwrap();
    let choice = &v.get("choices").unwrap().as_array().unwrap()[0];
    choice.get("message").unwrap().get("content").unwrap().as_str().unwrap().to_string()
}

fn run_all(addr: SocketAddr, lora: Option<&str>) -> Vec<String> {
    PROMPTS.iter().map(|p| chat(addr, p, lora, false)).collect()
}

fn reference(attach: Option<PathBuf>) -> Vec<String> {
    let (h, jh) = spawn(1, attach, vec![]);
    let out = run_all(h.local_addr(), None);
    h.shutdown();
    jh.join().unwrap();
    out
}

const AD0: &str = r#"[{"id":0,"scale":1.0}]"#;
const AD1: &str = r#"[{"id":1,"scale":1}]"#;
const BASE: &str = "[]";

#[test]
fn per_request_lora_matches_attached_adapter_base_and_mixed_batches() {
    let (_root, d0, d1) = adapter_dirs("serve-select");
    let ref_base = reference(None);
    let ref_ad0 = reference(Some(d0.clone()));
    let ref_ad1 = reference(Some(d1.clone()));
    assert_ne!(ref_ad0, ref_base, "adapter 0 must change greedy outputs");
    assert_ne!(ref_ad1, ref_base, "adapter 1 must change greedy outputs");

    let specs = vec![
        LoraSpec { path: d0.display().to_string(), scale: 1.0 },
        LoraSpec { path: d1.display().to_string(), scale: 0.0 },
    ];
    let (h, jh) = spawn(4, None, specs);
    let addr = h.local_addr();

    // 1. Sequential selection: scale 1 == attached adapter, scale 0 / empty == base, default == global.
    assert_eq!(run_all(addr, Some(AD0)), ref_ad0);
    assert_eq!(run_all(addr, Some(AD1)), ref_ad1);
    assert_eq!(run_all(addr, Some(BASE)), ref_base);
    assert_eq!(run_all(addr, Some(r#"[{"id":0,"scale":0}]"#)), ref_base);
    assert_eq!(run_all(addr, None), ref_ad0, "no lora field: global scales (ad0 = 1, ad1 = 0)");
    let mixed = chat(addr, PROMPTS[0], Some(r#"[{"id":0,"scale":0.5},{"id":1,"scale":0.75}]"#), false);
    assert!(!mixed.is_empty());

    // 2. Concurrent slots with different adapter sets in the same decode batch.
    for sets in [[AD0, AD1, BASE], [BASE, AD0, AD1], [AD1, AD1, AD0]] {
        let barrier = Arc::new(Barrier::new(3));
        let handles: Vec<_> = (0..3)
            .map(|i| {
                let b = Arc::clone(&barrier);
                let set = sets[i];
                std::thread::spawn(move || {
                    b.wait();
                    chat(addr, PROMPTS[i], Some(set), false)
                })
            })
            .collect();
        let got: Vec<String> = handles.into_iter().map(|j| j.join().unwrap()).collect();
        for (i, set) in sets.iter().enumerate() {
            let want = match *set {
                AD0 => &ref_ad0[i],
                AD1 => &ref_ad1[i],
                _ => &ref_base[i],
            };
            assert_eq!(&got[i], want, "slot {i} under {set} diverged from its single-slot result");
        }
    }

    // 3. Errors: unknown id, bad scale.
    let bad = |l: &str| {
        let body = format!(r#"{{"messages":[{{"role":"user","content":"x"}}],"max_tokens":2,"lora":{l}}}"#);
        http(addr, "POST", "/v1/chat/completions", &body).0
    };
    assert_eq!(bad(r#"[{"id":5,"scale":1}]"#), 400);
    assert_eq!(bad(r#"[{"id":0,"scale":"big"}]"#), 400);
    assert_eq!(bad(r#"{"id":0}"#), 400);
    h.shutdown();
    jh.join().unwrap();
}

#[test]
fn lora_adapters_endpoint_and_adapter_keyed_prefix_cache() {
    let (_root, d0, d1) = adapter_dirs("serve-endpoint");
    let ref_base = reference(None);
    let ref_ad1 = reference(Some(d1.clone()));
    let specs = vec![
        LoraSpec { path: d0.display().to_string(), scale: 1.0 },
        LoraSpec { path: d1.display().to_string(), scale: 1.0 },
    ];
    let (h, jh) = spawn(2, None, specs);
    let addr = h.local_addr();

    let (code, list) = http(addr, "GET", "/lora-adapters", "");
    assert_eq!(code, 200);
    let v = json::parse(&list).unwrap();
    let items = v.as_array().unwrap();
    assert_eq!(items.len(), 2);
    assert_eq!(items[1].get("id").unwrap().as_u64(), Some(1));
    assert_eq!(items[1].get("path").unwrap().as_str(), Some(d1.display().to_string().as_str()));
    assert_eq!(items[0].get("scale").unwrap().as_f64(), Some(1.0));

    // Global scales: only adapter 1 (unlisted adapter 0 -> 0); requests without `lora` follow.
    assert_eq!(http(addr, "POST", "/lora-adapters", r#"[{"id":1,"scale":1.0}]"#).0, 200);
    let (_, list) = http(addr, "GET", "/lora-adapters", "");
    let v = json::parse(&list).unwrap();
    assert_eq!(v.as_array().unwrap()[0].get("scale").unwrap().as_f64(), Some(0.0));
    assert_eq!(run_all(addr, None), ref_ad1);
    assert_eq!(http(addr, "POST", "/lora-adapters", r#"[{"id":9,"scale":1}]"#).0, 400);
    assert_eq!(http(addr, "POST", "/lora-adapters", "[]").0, 200);
    assert_eq!(run_all(addr, None), ref_base);

    // Prefix cache: KV of one adapter set is never reused by another (same prompt, cache on).
    for _ in 0..2 {
        for (i, p) in PROMPTS.iter().enumerate() {
            assert_eq!(chat(addr, p, Some(AD1), true), ref_ad1[i], "ad1 after cached KV");
            assert_eq!(chat(addr, p, Some(BASE), true), ref_base[i], "base after cached ad1 KV");
        }
    }
    h.shutdown();
    jh.join().unwrap();
}

/// `(content, usage.prompt_tokens_details.cached_tokens)` of a greedy chat completion.
fn chat_cached(addr: SocketAddr, prompt: &str, lora: &str) -> (String, u64) {
    let body = format!(
        r#"{{"messages":[{{"role":"user","content":"{prompt}"}}],"max_tokens":{MAX},"temperature":0,"stream":false,"cache_prompt":true,"lora":{lora}}}"#
    );
    let (code, payload) = http(addr, "POST", "/v1/chat/completions", &body);
    assert_eq!(code, 200, "HTTP {code}: {payload}");
    let v = json::parse(&payload).unwrap();
    let text = v.get("choices").unwrap().as_array().unwrap()[0].get("message").unwrap().get("content").unwrap().as_str().unwrap().to_string();
    let cached = v.get("usage").unwrap().get("prompt_tokens_details").unwrap().get("cached_tokens").unwrap().as_f64().unwrap() as u64;
    (text, cached)
}

fn kv_files(dir: &std::path::Path) -> usize {
    std::fs::read_dir(dir).unwrap().flatten().filter(|e| e.path().extension().is_some_and(|x| x == "rmxkv")).count()
}

/// Persisted KV is base-model KV only: adapter requests never spill to or load from
/// `--cache-disk`, and a slot holding adapter-computed KV cannot be saved.
#[test]
fn adapter_kv_is_never_persisted() {
    let (_root, d0, _) = adapter_dirs("persist");
    let disk = temp_dir("persist-disk");
    let slots_dir = temp_dir("persist-slots");
    let persist = PersistConfig {
        cache_disk: Some(disk.to_path_buf()),
        cache_disk_min_tokens: 16,
        slot_save_path: Some(slots_dir.to_path_buf()),
        model_id: "lora-persist".into(),
        ..PersistConfig::default()
    };
    let lora = || vec![LoraSpec { path: d0.to_string_lossy().into_owned(), scale: 1.0 }];
    let prompt = "india juliet kilo lima mike november oscar papa quebec romeo sierra tango";

    // 1. Adapter request: nothing reaches the disk cache, and its slot refuses to save.
    let (h, jh) = spawn_with(1, None, lora(), persist.clone());
    let (lora_text, cached) = chat_cached(h.local_addr(), prompt, AD0);
    assert_eq!(cached, 0);
    let (code, body) = http(h.local_addr(), "POST", "/slots/0?action=save", r#"{"filename":"ad.bin"}"#);
    assert_eq!(code, 400, "saving adapter KV must be refused: {body}");
    h.shutdown();
    jh.join().unwrap();
    assert_eq!(kv_files(&disk), 0, "adapter KV was spilled to the disk prompt cache");

    // 2. Base request on the same config does spill (the setup works).
    let (h, jh) = spawn_with(1, None, lora(), persist.clone());
    let (base_text, _) = chat_cached(h.local_addr(), prompt, BASE);
    h.shutdown();
    jh.join().unwrap();
    assert!(kv_files(&disk) > 0, "base KV was not spilled");

    // 3. After restart the base prefix on disk is reused for base requests only.
    let (h, jh) = spawn_with(1, None, lora(), persist.clone());
    let (again_lora, cached) = chat_cached(h.local_addr(), prompt, AD0);
    assert_eq!(cached, 0, "adapter request reused base KV from the disk cache");
    assert_eq!(again_lora, lora_text);
    let (again_base, cached) = chat_cached(h.local_addr(), prompt, BASE);
    assert!(cached > 0, "base request did not reuse the disk cache");
    assert_eq!(again_base, base_text);
    h.shutdown();
    jh.join().unwrap();
    let _ = std::fs::remove_dir_all(&disk);
    let _ = std::fs::remove_dir_all(&slots_dir);
}

/// A draft model runs without the target's per-request adapter: LoRA requests decoding alone
/// (the single-slot speculative path) succeed and match the same server without a draft.
#[test]
fn lora_requests_with_a_draft_model_use_the_adapter_on_the_target_only() {
    let (_root, d0, _) = adapter_dirs("draft");
    let lora = || vec![LoraSpec { path: d0.to_string_lossy().into_owned(), scale: 1.0 }];
    let (h, jh) = spawn_full(1, None, lora(), PersistConfig::default(), false, None);
    let want = run_all(h.local_addr(), Some(AD0));
    h.shutdown();
    jh.join().unwrap();
    let (h, jh) = spawn_full(1, None, lora(), PersistConfig::default(), true, None);
    let got = run_all(h.local_addr(), Some(AD0));
    let base = run_all(h.local_addr(), Some(BASE));
    h.shutdown();
    jh.join().unwrap();
    assert_eq!(got, want, "a draft model must not change greedy adapter output");
    assert_eq!(base, reference(None), "nor greedy base output");
}

/// Steering changes every cached K/V: KV spilled to `--cache-disk` under one control vector is
/// never reused after a restart with another control vector (or none), and is reused under the
/// same one.
#[test]
fn disk_cache_is_keyed_by_control_vectors() {
    let disk = temp_dir("steer-disk");
    let persist = PersistConfig {
        cache_disk: Some(disk.to_path_buf()),
        cache_disk_min_tokens: 16,
        model_id: "steer-persist".into(),
        ..PersistConfig::default()
    };
    let prompt = "india juliet kilo lima mike november oscar papa quebec romeo sierra tango";
    let run = |steer: Option<f32>| {
        let (h, jh) = spawn_full(1, None, vec![], persist.clone(), false, steer);
        let out = chat_cached(h.local_addr(), prompt, BASE);
        h.shutdown();
        jh.join().unwrap();
        out
    };
    let (steered, _) = run(Some(2.0));
    assert!(kv_files(&disk) > 0, "steered KV was not spilled");
    let (plain, cached) = run(None);
    assert_eq!(cached, 0, "a server without the control vector reused steered KV");
    assert_ne!(plain, steered, "the control vector must change the output");
    assert_eq!(run(Some(-1.0)).1, 0, "another control-vector scale reused steered KV");
    let (again, cached) = run(Some(2.0));
    assert!(cached > 0, "the same control vector did not reuse its own KV");
    assert_eq!(again, steered);
    let _ = std::fs::remove_dir_all(&disk);
}
