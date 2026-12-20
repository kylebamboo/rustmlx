#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Multi-model router configuration and loading: persisted KV keyed per model, in-memory models
//! never evicted, duplicate aliases refused, GGUF KV memory estimated from the header, and
//! percent-encoded `?model=` query values.

#[path = "support/tmp_path.rs"]
mod tmp_path;

#[allow(dead_code)]
#[path = "lora_serve/common.rs"]
mod common;

use common::{D, F, temp_dir, tiny_model_sized, tokenizer, tokenizer_with};
use rustmlx::gguf::Value;
use rustmlx::gguf_write::GgufWriter;
use rustmlx::json;
use rustmlx::serve::{
    ModelEntryConfig, PersistConfig, PreloadedModel, RouterConfig, RouterShutdownHandle, ServeConfig, serve_router_preloaded,
};
use rustmlx::Device;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::mpsc;
use std::time::Duration;

fn entry(alias: &str, persist: PersistConfig) -> ModelEntryConfig {
    let serve = ServeConfig {
        slots: 1,
        ctx_size: 256,
        prefill_chunk: 64,
        default_max_tokens: 8,
        alias: alias.into(),
        reasoning_split: false,
        persist,
        ..ServeConfig::default()
    };
    ModelEntryConfig::from_serve(alias, None, serve)
}

fn preloaded(alias: &str, seed: u64, persist: PersistConfig) -> PreloadedModel {
    PreloadedModel { cfg: entry(alias, persist), model: tiny_model_sized(Device::Gpu, D, F, seed), draft: None, tok: tokenizer() }
}

fn spawn(
    rcfg: RouterConfig, pre: Vec<PreloadedModel>, extra: Vec<ModelEntryConfig>,
) -> (RouterShutdownHandle, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let jh = std::thread::spawn(move || {
        let (_, res) = serve_router_preloaded(listener, rcfg, pre, extra, Some(tx)).unwrap();
        res.unwrap();
    });
    (rx.recv().unwrap(), jh)
}

fn stop(h: RouterShutdownHandle, jh: std::thread::JoinHandle<()>) {
    h.shutdown();
    jh.join().unwrap();
}

fn http(addr: SocketAddr, method: &str, path: &str, body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (head, payload) = resp.split_once("\r\n\r\n").unwrap();
    let code = head.split_whitespace().nth(1).unwrap().parse().unwrap();
    (code, payload.to_string())
}

/// `(text, cached prompt tokens)` of a greedy completion on `model`.
fn complete(addr: SocketAddr, model: &str, prompt: &str) -> (String, u64) {
    let body = format!(
        r#"{{"model":"{model}","prompt":"{prompt}","max_tokens":6,"temperature":0,"cache_prompt":true}}"#
    );
    let (code, payload) = http(addr, "POST", "/v1/completions", &body);
    assert_eq!(code, 200, "{payload}");
    let v = json::parse(&payload).unwrap();
    let text = v.get("choices").unwrap().as_array().unwrap()[0].get("text").unwrap().as_str().unwrap().to_string();
    let cached = v.get("usage").unwrap().get("prompt_tokens_details").unwrap().get("cached_tokens").unwrap().as_u64().unwrap();
    (text, cached)
}

/// Two models of identical shape sharing one `--cache-disk` directory never reuse each other's
/// KV across a restart; each still reuses its own.
#[test]
fn disk_cache_is_keyed_per_model() {
    let disk = temp_dir("router-disk");
    let persist = PersistConfig { cache_disk: Some(disk.to_path_buf()), cache_disk_min_tokens: 16, ..PersistConfig::default() };
    let prompt = "india juliet kilo lima mike november oscar papa quebec romeo sierra tango uniform victor";
    let models = || vec![preloaded("a", 0xA11CE, persist.clone()), preloaded("b", 0xB0B, persist.clone())];
    let (h, jh) = spawn(RouterConfig::default(), models(), vec![]);
    let (a_text, _) = complete(h.local_addr(), "a", prompt);
    stop(h, jh);
    let (h, jh) = spawn(RouterConfig::default(), models(), vec![]);
    let (_, b_cached) = complete(h.local_addr(), "b", prompt);
    let (a_again, a_cached) = complete(h.local_addr(), "a", prompt);
    stop(h, jh);
    let _ = std::fs::remove_dir_all(&disk);
    assert_eq!(b_cached, 0, "model b reused model a's KV from the shared disk cache");
    assert!(a_cached > 0, "model a did not reuse its own disk-cached KV");
    assert_eq!(a_again, a_text);
}

/// An in-memory model has no path to reload from: a load that would need its memory is refused
/// instead of evicting it.
#[test]
fn in_memory_models_are_never_evicted() {
    let dir = temp_dir("router-evict");
    let mut pre = preloaded("mem", 1, PersistConfig::default());
    pre.cfg.estimated_bytes_override = Some(8 << 20);
    let mut disk = entry("disk", PersistConfig::default());
    disk.path = Some(dir.join("unused"));
    disk.estimated_bytes_override = Some(8 << 20);
    let rcfg = RouterConfig { memory_budget_bytes: Some(10 << 20), ..RouterConfig::default() };
    let (h, jh) = spawn(rcfg, vec![pre], vec![disk]);
    let (code, body) = http(h.local_addr(), "POST", "/models/load", r#"{"model":"disk"}"#);
    assert_eq!(code, 507, "{body}");
    assert_eq!(h.router().get_handle("mem").unwrap().state().as_str(), "ready");
    complete(h.local_addr(), "mem", "alpha bravo");
    stop(h, jh);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn duplicate_aliases_are_refused() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let pre = vec![preloaded("model", 1, PersistConfig::default()), preloaded("model", 2, PersistConfig::default())];
    let err = serve_router_preloaded(listener, RouterConfig::default(), pre, vec![], None).err().map(|e| e.to_string());
    assert!(err.as_deref().is_some_and(|e| e.contains("duplicate model alias")), "{err:?}");
}

/// The `?model=` query value is form-decoded (`%3A` is `:`, `+` a space).
#[test]
fn query_model_names_are_percent_decoded() {
    let (h, jh) = spawn(RouterConfig::default(), vec![preloaded("llama3:8b", 1, PersistConfig::default()), preloaded("my model", 2, PersistConfig::default())], vec![]);
    for q in ["llama3%3A8b", "llama3:8b", "my+model", "my%20model"] {
        let (code, body) = http(h.local_addr(), "GET", &format!("/props?model={q}"), "");
        assert_eq!(code, 200, "{q}: {body}");
    }
    stop(h, jh);
}

/// The pre-load memory estimate of a GGUF uses the header's KV geometry: a 70B-shaped model
/// (80 layers x 8 KV heads x 128 dims, f16) at ctx 32768 x 2 slots needs ~20 GiB of KV, so it
/// does not fit an 8 GiB budget (a flat per-token guess estimated 4 GiB).
#[test]
fn gguf_kv_estimate_reads_the_header() {
    let dir = temp_dir("router-gguf");
    let path = dir.join("big.gguf");
    let md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String("llama".into())),
        ("llama.block_count".into(), Value::U32(80)),
        ("llama.embedding_length".into(), Value::U32(8192)),
        ("llama.attention.head_count".into(), Value::U32(64)),
        ("llama.attention.head_count_kv".into(), Value::U32(8)),
    ];
    GgufWriter::new(std::fs::File::create(&path).unwrap(), &md, vec![]).unwrap().finish().unwrap();
    let mut big = entry("big", PersistConfig::default());
    big.path = Some(path);
    big.serve.ctx_size = 32768;
    big.serve.slots = 2;
    let rcfg = RouterConfig { memory_budget_bytes: Some(8 << 30), ..RouterConfig::default() };
    let (h, jh) = spawn(rcfg, vec![], vec![big]);
    let (code, body) = http(h.local_addr(), "POST", "/models/load", r#"{"model":"big"}"#);
    assert_eq!(code, 507, "{body}");
    stop(h, jh);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Run `rustmlx serve ARGS` (killed after 60 s) and return `(success, stderr)`.
fn serve_cli(args: &[&str]) -> (bool, String) {
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_rustmlx"))
        .arg("serve")
        .args(args)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let t0 = std::time::Instant::now();
    while child.try_wait().unwrap().is_none() {
        if t0.elapsed() > std::time::Duration::from_secs(60) {
            child.kill().unwrap();
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let out = child.wait_with_output().unwrap();
    (out.status.success(), String::from_utf8_lossy(&out.stderr).into_owned())
}

/// Router modes refuse command-line flags they would not apply instead of ignoring them.
#[test]
fn serve_cli_refuses_flags_router_modes_would_ignore() {
    let missing_tmp = temp_dir("cli_flags");
    let missing = missing_tmp.join("missing.json");
    let cfg = missing.to_str().unwrap();
    // --models-config: only --host/--port/--api-key/--metrics/--memory-budget apply.
    let (ok, err) = serve_cli(&["--models-config", cfg, "--port", "0", "--ctx-size", "4096", "--low-mem", "-np=4"]);
    assert!(!ok);
    for want in ["--ctx-size (set", "ctx_size", "--low-mem (no --models-config equivalent)", "-np (set", "slots"] {
        assert!(err.contains(want), "missing {want:?} in: {err}");
    }
    assert!(!err.contains("--port ("), "{err}");
    let (ok, err) = serve_cli(&["--models-config", cfg, "--port", "0", "--host", "127.0.0.1", "--metrics", "--memory-budget", "1G"]);
    assert!(!ok && err.contains("read --models-config") && !err.contains("refusing"), "{err}");
    let (ok, err) = serve_cli(&["--models-config", cfg, "--port", "0", "model.gguf"]);
    assert!(!ok && err.contains("\\\"models\\\" array"), "{err}");
    // -m ALIAS=PATH / several -m: single-model sizing flags are refused.
    for (flag, extra) in [
        ("--low-mem", &[][..]),
        ("--slots auto", &["--slots", "auto"][..]),
        ("--control-vector*", &["--control-vector-layer-range", "0", "1"][..]),
        ("--alias", &["--alias", "x"][..]),
    ] {
        let mut args = vec!["-m", "a=/nonexistent/a.gguf", "-m", "b=/nonexistent/b.gguf", "--port", "0"];
        args.extend_from_slice(extra);
        if extra.is_empty() {
            args.push(flag);
        }
        let (ok, err) = serve_cli(&args);
        assert!(!ok && err.contains(&format!("{flag} is not supported with -m ALIAS=PATH")), "{flag}: {err}");
    }
}

/// A routed model with a vision projector accepts images; a sibling without one still refuses
/// them (HTTP 400 "image input is not supported").
#[test]
fn routed_models_take_images_per_model() {
    use rustmlx::vision::media::MediaStore;
    use rustmlx::vision::preprocess::{Filter, SizeRule};
    use rustmlx::vision::{ProjectorKind, VisionConfig};
    let cfg = VisionConfig {
        kind: ProjectorKind::Qwen3Vl,
        patch_size: 16,
        n_embd: 64,
        n_head: 4,
        n_ff: 64,
        n_layer: 1,
        eps: 1e-6,
        projection_dim: D,
        mean: [0.5; 3],
        std: [0.5; 3],
        n_merge: 2,
        rope_theta: 10_000.0,
        size: SizeRule { align: 32, min_pixels: 8 * 1024, max_pixels: 46 * 46 * 1024, round_half_even: true },
        filter: Filter::Bicubic,
    };
    let extra = ["<|vision_start|>", "<|image_pad|>", "<|vision_end|>"];
    let mut vl = preloaded("vl", 1, PersistConfig::default());
    vl.tok = tokenizer_with(&extra);
    vl.model.media = Some(std::sync::Arc::new(MediaStore::with_config(257, 1 << 20, cfg)));
    let mut plain = preloaded("plain", 2, PersistConfig::default());
    plain.tok = tokenizer_with(&extra);
    let (h, jh) = spawn(RouterConfig::default(), vec![vl, plain], vec![]);
    let png = std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/images/p_rgb.png")).unwrap();
    let webp = std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/images/webp/ly_p_rgb_67x45.webp")).unwrap();
    for (media_type, bytes) in [("image/png", &png), ("image/webp", &webp)] {
        let b64 = base64(bytes);
        let body = |model: &str| {
            format!(
                r#"{{"model":"{model}","messages":[{{"role":"user","content":[{{"type":"image","source":{{"type":"base64","media_type":"{media_type}","data":"{b64}"}}}},{{"type":"text","text":"hi"}}]}}]}}"#
            )
        };
        let (code, text) = http(h.local_addr(), "POST", "/v1/messages/count_tokens", &body("vl"));
        // The tiny fixture's template does not parse the marker text into the pad token, so the request
        // gets past the projector checks (image planned and prepared) and stops at the splice.
        assert_eq!(code, 400, "{media_type}: {text}");
        assert!(text.contains("image placeholder tokens"), "{media_type}: {text}");
        let (code, text) = http(h.local_addr(), "POST", "/v1/messages/count_tokens", &body("plain"));
        assert_eq!(code, 400, "{media_type}: {text}");
        assert!(text.contains("image input is not supported"), "{media_type}: {text}");
    }
    stop(h, jh);
}

fn base64(b: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    b.chunks(3)
        .flat_map(|c| {
            let n = c.iter().enumerate().fold(0u32, |a, (i, &x)| a | u32::from(x) << (16 - 8 * i));
            (0..4).map(move |i| if i <= c.len() { T[(n >> (18 - 6 * i) & 63) as usize] as char } else { '=' })
        })
        .collect()
}
