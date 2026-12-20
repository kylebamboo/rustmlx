//! Integration tests for the Option A single-GPU-loop multi-model router (`rustmlx::serve`):
//! 1. Multi-model routing across OpenAI, Anthropic, Ollama, and Embeddings endpoints + per-model
//!    telemetry in `/v1/models` and `/metrics`.
//! 2. Failure isolation: a panic in Model A marks only Model A `unhealthy` (503) while Model B
//!    keeps serving 200.
//! 3. Per-model backpressure: saturating Model A's `max_queue_depth` returns HTTP 429 (with
//!    `Retry-After: 1`) for Model A only while Model B keeps serving 200.
//! 4. Explicit lifecycle (`POST /models/load` & `POST /models/unload`), `auto_load: false` default,
//!    memory budget refusal (HTTP 507), pinned model protection, and LRU eviction.
//! 5. `scheduling`: context shift every cycle, phase-2 fairness (piggyback, embed/rerank vs
//!    prefill) and embed jobs counted against the queue limit until they run.
//! 6. `lifecycle`: drain refuses new jobs, and an attach that outlives its load wait is refused.

#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "../support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

mod fixture;
mod lifecycle;
mod scheduling;

use fixture::{
    build_chatml_tokenizer, build_tiny_model, join_router, raw_http, spawn_router, tiny_entry_cfg, wait_until,
    write_tiny_safetensors_dir,
};
use rustmlx::json;
use rustmlx::serve::{PreloadedModel, RouterConfig};
use rustmlx::Device;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[test]
fn multi_model_routing_and_telemetry() {
    let rcfg = RouterConfig {
        metrics: true,
        ..RouterConfig::default()
    };
    let pre = vec![
        PreloadedModel {
            cfg: tiny_entry_cfg("alpha", 16, 3),
            model: build_tiny_model(0x1111_2222_3333_4444, Device::Cpu),
            draft: None,
            tok: build_chatml_tokenizer(),
        },
        PreloadedModel {
            cfg: tiny_entry_cfg("beta", 16, 1),
            model: build_tiny_model(0x9999_AAAA_BBBB_CCCC, Device::Cpu),
            draft: None,
            tok: build_chatml_tokenizer(),
        },
    ];
    let (handle, jh) = spawn_router(rcfg, pre, vec![]);
    let addr = handle.local_addr();

    // 1. OpenAI chat routes by `model` and produces distinct outputs.
    let (c1, _, b1) = raw_http(
        addr,
        "POST",
        "/v1/chat/completions",
        r#"{"model":"alpha","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0.0}"#,
    );
    assert_eq!(c1, 200, "alpha chat failed: {b1}");
    let j1 = json::parse(&b1).unwrap();
    assert_eq!(j1.get("model").and_then(json::Json::as_str), Some("alpha"));
    let text1 = j1
        .get("choices")
        .and_then(json::Json::as_array)
        .unwrap()[0]
        .get("message")
        .and_then(|m| m.get("content"))
        .and_then(json::Json::as_str)
        .unwrap()
        .to_string();

    let (c2, _, b2) = raw_http(
        addr,
        "POST",
        "/v1/chat/completions",
        r#"{"model":"beta","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0.0}"#,
    );
    assert_eq!(c2, 200, "beta chat failed: {b2}");
    let j2 = json::parse(&b2).unwrap();
    assert_eq!(j2.get("model").and_then(json::Json::as_str), Some("beta"));
    let text2 = j2
        .get("choices")
        .and_then(json::Json::as_array)
        .unwrap()[0]
        .get("message")
        .and_then(|m| m.get("content"))
        .and_then(json::Json::as_str)
        .unwrap()
        .to_string();
    assert_ne!(text1, text2, "alpha and beta must route to distinct models");

    // 2. Anthropic, Ollama, and Embeddings routing + endpoint-native 404 envelopes.
    let (ca, _, ba) = raw_http(
        addr,
        "POST",
        "/v1/messages",
        r#"{"model":"missing","max_tokens":4,"messages":[{"role":"user","content":"hi"}]}"#,
    );
    assert_eq!(ca, 404);
    assert!(ba.contains("\"type\":\"error\""), "expected Anthropic error envelope: {ba}");

    let (co, _, bo) = raw_http(
        addr,
        "POST",
        "/api/chat",
        r#"{"model":"missing","stream":false,"messages":[{"role":"user","content":"hi"}]}"#,
    );
    assert_eq!(co, 404);
    assert!(bo.contains("\"error\""), "expected Ollama error envelope: {bo}");

    let (ce, _, be) = raw_http(
        addr,
        "POST",
        "/v1/embeddings",
        r#"{"model":"beta","input":"hello"}"#,
    );
    assert_eq!(ce, 200, "beta embed failed: {be}");
    assert!(be.contains("\"model\":\"beta\""), "embed response missing beta: {be}");

    // 3. `/v1/models` exposes per-model telemetry (state, healthy, queue_depth, memory, ttft, tok/s).
    let (cm, _, bm) = raw_http(addr, "GET", "/v1/models", "");
    assert_eq!(cm, 200);
    let jm = json::parse(&bm).unwrap();
    let data = jm.get("data").and_then(json::Json::as_array).unwrap();
    assert_eq!(data.len(), 2);
    assert_eq!(data[0].get("id").and_then(json::Json::as_str), Some("alpha"));
    let rx0 = data[0].get("rustmlx").unwrap();
    assert_eq!(rx0.get("state").and_then(json::Json::as_str), Some("ready"));
    assert_eq!(rx0.get("healthy").and_then(json::Json::as_bool), Some(true));
    assert!(rx0.get("memory_bytes").and_then(json::Json::as_u64).unwrap() > 0);
    assert!(rx0.get("ttft_last_ms").and_then(json::Json::as_f64).unwrap() >= 0.0);

    // 4. `/metrics` exposes per-model labeled Prometheus metrics.
    let (cp, _, bp) = raw_http(addr, "GET", "/metrics", "");
    assert_eq!(cp, 200);
    assert!(bp.contains("rustmlx:model_healthy{model=\"alpha\",state=\"ready\"} 1"), "{bp}");
    assert!(bp.contains("rustmlx:model_healthy{model=\"beta\",state=\"ready\"} 1"), "{bp}");
    assert!(bp.contains("rustmlx:model_queue_depth{model=\"alpha\"}"), "{bp}");
    assert!(bp.contains("rustmlx:model_ttft_seconds_count{model=\"alpha\"} 1"), "{bp}");
    assert!(bp.contains("rustmlx:model_memory_bytes{model=\"beta\"}"), "{bp}");

    handle.shutdown();
    join_router(jh);
}

#[test]
fn failure_isolation_keeps_sibling_model_alive() {
    let rcfg = RouterConfig {
        metrics: true,
        ..RouterConfig::default()
    };
    let pre = vec![
        PreloadedModel {
            cfg: tiny_entry_cfg("alpha", 16, 1),
            model: build_tiny_model(0x1111_2222_3333_4444, Device::Cpu),
            draft: None,
            tok: build_chatml_tokenizer(),
        },
        PreloadedModel {
            cfg: tiny_entry_cfg("beta", 16, 1),
            model: build_tiny_model(0x9999_AAAA_BBBB_CCCC, Device::Cpu),
            draft: None,
            tok: build_chatml_tokenizer(),
        },
    ];
    let (handle, jh) = spawn_router(rcfg, pre, vec![]);
    let addr = handle.local_addr();

    // Inject a deterministic panic only when stepping "alpha".
    let armed = Arc::new(AtomicBool::new(true));
    let armed_c = Arc::clone(&armed);
    handle.router().set_step_hook(Arc::new(move |alias| {
        if alias == "alpha" && armed_c.swap(false, Ordering::AcqRel) {
            panic!("injected GPU fault in alpha");
        }
    }));

    // Request to alpha fails with 503 and marks alpha unhealthy.
    let (c1, _, b1) = raw_http(
        addr,
        "POST",
        "/v1/chat/completions",
        r#"{"model":"alpha","messages":[{"role":"user","content":"boom"}],"max_tokens":3,"temperature":0.0}"#,
    );
    assert_eq!(c1, 503, "expected 503 on isolated panic, got {c1}: {b1}");
    assert!(b1.contains("unhealthy"), "expected unhealthy message: {b1}");

    // Beta continues serving normally with 200!
    let (c2, _, b2) = raw_http(
        addr,
        "POST",
        "/v1/chat/completions",
        r#"{"model":"beta","messages":[{"role":"user","content":"still alive"}],"max_tokens":3,"temperature":0.0}"#,
    );
    assert_eq!(c2, 200, "beta should stay healthy after alpha panicked: {b2}");

    // Health endpoint stays 200 (1 ready, 1 unhealthy), /v1/models and /metrics report alpha unhealthy.
    let (ch, _, bh) = raw_http(addr, "GET", "/health", "");
    assert_eq!(ch, 200);
    assert!(bh.contains("\"models_ready\":1") && bh.contains("\"models_unhealthy\":1"), "{bh}");

    let (_, _, bm) = raw_http(addr, "GET", "/v1/models", "");
    assert!(bm.contains("\"state\":\"unhealthy\""), "{bm}");
    let (_, _, bp) = raw_http(addr, "GET", "/metrics", "");
    assert!(bp.contains("rustmlx:model_healthy{model=\"alpha\",state=\"unhealthy\"} 0"), "{bp}");
    assert!(bp.contains("rustmlx:model_healthy{model=\"beta\",state=\"ready\"} 1"), "{bp}");

    // Unloading an unhealthy model cleanly resets it to unloaded.
    let (cu, _, bu) = raw_http(addr, "POST", "/models/unload", r#"{"model":"alpha"}"#);
    assert_eq!(cu, 200, "unload unhealthy alpha failed: {bu}");
    let (_, _, bm2) = raw_http(addr, "GET", "/v1/models", "");
    assert!(bm2.contains("\"state\":\"unloaded\""), "{bm2}");

    handle.shutdown();
    join_router(jh);
}

#[test]
fn backpressure_429_is_per_model() {
    let rcfg = RouterConfig {
        metrics: true,
        ..RouterConfig::default()
    };
    let mut a_cfg = tiny_entry_cfg("alpha", 1, 1);
    a_cfg.serve.slots = 1;
    let pre = vec![
        PreloadedModel {
            cfg: a_cfg,
            model: build_tiny_model(0x1111_2222_3333_4444, Device::Cpu),
            draft: None,
            tok: build_chatml_tokenizer(),
        },
        PreloadedModel {
            cfg: tiny_entry_cfg("beta", 8, 1),
            model: build_tiny_model(0x9999_AAAA_BBBB_CCCC, Device::Cpu),
            draft: None,
            tok: build_chatml_tokenizer(),
        },
    ];
    let (handle, jh) = spawn_router(rcfg, pre, vec![]);
    let addr = handle.local_addr();

    // Hold alpha on its 2nd hook call (after Request 1 is popped into slot 0 and is stepping)
    // so slot 0 is occupied, Request 2 fills the queue (limit = 1), and Request 3 gets 429.
    // Bounded waits on both sides: a missed step fails the test instead of hanging it.
    let (entered_tx, entered) = std::sync::mpsc::channel::<()>();
    let (release, release_rx) = std::sync::mpsc::channel::<()>();
    let (entered_tx, release_rx) = (Mutex::new(entered_tx), Mutex::new(release_rx));
    let hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    handle.router().set_step_hook(Arc::new(move |alias| {
        if alias == "alpha" && hits.fetch_add(1, Ordering::AcqRel) == 1 {
            let _ = entered_tx.lock().unwrap().send(());
            let _ = release_rx.lock().unwrap().recv_timeout(Duration::from_secs(60));
        }
    }));

    // Request 1 enters alpha's step and blocks at the barrier.
    let t1 = std::thread::spawn(move || {
        raw_http(
            addr,
            "POST",
            "/v1/chat/completions",
            r#"{"model":"alpha","messages":[{"role":"user","content":"one"}],"max_tokens":2,"temperature":0.0}"#,
        )
    });
    entered.recv_timeout(Duration::from_secs(60)).expect("alpha never reached its second step");

    // Request 2 sits in alpha's queue (queue_depth = 1 == max_queue_depth).
    let t2 = std::thread::spawn(move || {
        raw_http(
            addr,
            "POST",
            "/v1/chat/completions",
            r#"{"model":"alpha","messages":[{"role":"user","content":"two"}],"max_tokens":2,"temperature":0.0}"#,
        )
    });
    wait_until("request 2 in alpha's queue", || handle.router().get_handle("alpha").unwrap().metrics_snapshot().2.queue_depth >= 1);

    // Request 3 to alpha MUST be rejected immediately with HTTP 429 + Retry-After!
    let (c3, h3, b3) = raw_http(
        addr,
        "POST",
        "/v1/chat/completions",
        r#"{"model":"alpha","messages":[{"role":"user","content":"three"}],"max_tokens":2,"temperature":0.0}"#,
    );
    assert_eq!(c3, 429, "expected 429 on full alpha queue, got {c3}: {b3}");
    assert!(h3.contains("Retry-After: 1"), "expected Retry-After header: {h3}");
    // The Anthropic- and Ollama-format 429s carry the same header.
    for (path, body) in [
        ("/v1/messages", r#"{"model":"alpha","max_tokens":2,"messages":[{"role":"user","content":"three"}]}"#),
        ("/api/chat", r#"{"model":"alpha","stream":false,"messages":[{"role":"user","content":"three"}]}"#),
    ] {
        let (c, h, b) = raw_http(addr, "POST", path, body);
        assert_eq!(c, 429, "{path}: expected 429 on full alpha queue, got {c}: {b}");
        assert!(h.contains("Retry-After: 1"), "{path}: expected Retry-After header: {h}");
    }

    // Release alpha and verify requests 1 & 2 finish, and beta succeeds.
    release.send(()).unwrap();
    assert_eq!(t1.join().unwrap().0, 200);
    assert_eq!(t2.join().unwrap().0, 200);
    let (cb, _, bb) = raw_http(
        addr,
        "POST",
        "/v1/chat/completions",
        r#"{"model":"beta","messages":[{"role":"user","content":"ok"}],"max_tokens":2,"temperature":0.0}"#,
    );
    assert_eq!(cb, 200, "beta failed: {bb}");

    let (_, _, bp) = raw_http(addr, "GET", "/metrics", "");
    assert!(bp.contains("rustmlx:model_requests_rejected_429_total{model=\"alpha\"} 3"), "{bp}");
    assert!(bp.contains("rustmlx:model_requests_rejected_429_total{model=\"beta\"} 0"), "{bp}");

    handle.shutdown();
    join_router(jh);
}

#[test]
fn explicit_lifecycle_memory_budget_and_lru_eviction() {
    let base = TmpPath::new("rustmlx_router", "test");
    let dir_a = base.join("m1");
    let dir_b = base.join("m2");
    write_tiny_safetensors_dir(&dir_a, 0x1234_5678_9ABC_DEF0);
    write_tiny_safetensors_dir(&dir_b, 0xFEDC_BA98_7654_3210);

    // Budget fits exactly ONE model (10 MiB budget; each model claims 8 MiB via override,
    // and oversized model claims 20 MiB).
    let rcfg = RouterConfig {
        memory_budget_bytes: Some(10 << 20),
        auto_load: false,
        ..RouterConfig::default()
    };
    let mut cfg_m1 = tiny_entry_cfg("m1", 8, 1);
    cfg_m1.path = Some(dir_a.clone());
    cfg_m1.preload = false;
    cfg_m1.pinned = false;
    cfg_m1.estimated_bytes_override = Some(8 << 20);

    let mut cfg_m2 = tiny_entry_cfg("m2", 8, 1);
    cfg_m2.path = Some(dir_b.clone());
    cfg_m2.preload = false;
    cfg_m2.pinned = true;
    cfg_m2.estimated_bytes_override = Some(8 << 20);

    let mut cfg_huge = tiny_entry_cfg("huge", 8, 1);
    cfg_huge.path = Some(dir_a.clone());
    cfg_huge.preload = false;
    cfg_huge.estimated_bytes_override = Some(20 << 20);

    let (handle, jh) = spawn_router(rcfg, vec![], vec![cfg_m1, cfg_m2, cfg_huge]);
    let addr = handle.local_addr();

    // 1. Explicit load required by default: calling chat on unloaded m1 returns 503.
    let (c0, _, b0) = raw_http(
        addr,
        "POST",
        "/v1/chat/completions",
        r#"{"model":"m1","messages":[{"role":"user","content":"hi"}],"max_tokens":2}"#,
    );
    assert_eq!(c0, 503, "expected 503 for unloaded model: {b0}");
    assert!(b0.contains("POST /models/load"), "{b0}");

    // 2. Load exceeding memory budget is refused with HTTP 507 before mapping weights.
    let (ch, _, bh) = raw_http(addr, "POST", "/models/load", r#"{"model":"huge"}"#);
    assert_eq!(ch, 507, "expected 507 for oversized model: {bh}");

    // 3. Explicitly load m1 (8 MiB <= 10 MiB) -> 200, then serve a request.
    let (cl1, _, bl1) = raw_http(addr, "POST", "/models/load", r#"{"model":"m1"}"#);
    assert_eq!(cl1, 200, "load m1 failed: {bl1}");
    let (cr1, _, br1) = raw_http(
        addr,
        "POST",
        "/v1/chat/completions",
        r#"{"model":"m1","messages":[{"role":"user","content":"hi"}],"max_tokens":2,"temperature":0.0}"#,
    );
    assert_eq!(cr1, 200, "m1 chat failed: {br1}");

    // 4. Loading m2 (pinned, 8 MiB) evicts unpinned LRU m1 -> m1 becomes unloaded, m2 ready.
    let (cl2, _, bl2) = raw_http(addr, "POST", "/models/load", r#"{"model":"m2"}"#);
    assert_eq!(cl2, 200, "load m2 with LRU eviction of m1 failed: {bl2}");
    assert_eq!(handle.router().get_handle("m1").unwrap().state().as_str(), "unloaded");
    assert_eq!(handle.router().get_handle("m2").unwrap().state().as_str(), "ready");

    // 5. Loading m1 again MUST be refused (507) because resident m2 is pinned!
    let (cl3, _, bl3) = raw_http(addr, "POST", "/models/load", r#"{"model":"m1"}"#);
    assert_eq!(cl3, 507, "expected 507 when only resident model is pinned: {bl3}");
    assert_eq!(handle.router().get_handle("m2").unwrap().state().as_str(), "ready");

    // 6. Explicit unload of m2 frees memory to 0.
    let (cu, _, bu) = raw_http(addr, "POST", "/models/unload", r#"{"model":"m2"}"#);
    assert_eq!(cu, 200, "unload m2 failed: {bu}");
    assert_eq!(handle.router().memory_used_bytes(), 0);

    handle.shutdown();
    join_router(jh);
}
