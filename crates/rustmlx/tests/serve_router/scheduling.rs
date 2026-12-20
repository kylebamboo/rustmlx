//! Coordinator scheduling regressions: context shift with no new requests, phase-2 fairness
//! (piggybacked prefill vs sibling aux work, aux work vs a steady prefill) and embed jobs
//! counted against the queue limit until they run.

use crate::fixture::{embed_job, join_router, no_stop_chat, raw_http, slots, spawn_preloaded, tiny_entry_cfg, wait_until};
use rustmlx::json;
use rustmlx::serve::{PersistConfig, RouterConfig};
use std::sync::Arc;
use std::time::Duration;

/// A prompt of about `n` tokens (the fixture tokenizer has no merges: one token per byte).
fn long_prompt(n: usize) -> String {
    "abcdefgh ".repeat(n / 9 + 1)
}

/// Slow every step of `alias` so prefill and decode span many coordinator cycles.
fn slow_steps(h: &rustmlx::serve::RouterShutdownHandle, alias: &'static str, ms: u64) {
    h.router().set_step_hook(Arc::new(move |a| {
        if a == alias {
            std::thread::sleep(Duration::from_millis(ms));
        }
    }));
}

/// A prefilling slot that has not decoded yet (the long-prompt request is still in prefill).
fn still_prefilling(h: &rustmlx::serve::RouterShutdownHandle, alias: &str) -> bool {
    slots(h, alias).iter().any(|s| s.is_processing && s.n_decoded == 0)
}

/// With context shift on, a generation longer than ctx_size is shifted although no new request
/// arrives (the coordinator must shift every cycle, not only when it admits work).
#[test]
fn context_shift_runs_without_new_requests() {
    let mut cfg = tiny_entry_cfg("alpha", 8, 1);
    cfg.serve.slots = 1;
    cfg.serve.ctx_size = 64;
    cfg.serve.persist = PersistConfig { context_shift: true, n_keep: 4, ..PersistConfig::default() };
    let (h, jh) = spawn_preloaded(RouterConfig::default(), vec![cfg], vec![]);
    let (code, _, body) = raw_http(h.local_addr(), "POST", "/v1/chat/completions", &no_stop_chat("alpha", "hi", 150));
    assert_eq!(code, 200, "{body}");
    let usage = json::parse(&body).unwrap();
    let usage = usage.get("usage").unwrap();
    assert_eq!(usage.get("completion_tokens").and_then(json::Json::as_u64), Some(150), "{body}");
    let n_past = slots(&h, "alpha")[0].n_past;
    assert!(n_past <= 64, "the slot outgrew ctx_size 64 without a context shift: n_past = {n_past}");
    h.shutdown();
    join_router(jh);
}

/// While the only decoding model piggybacks a prefill chunk, a sibling's embed job still runs
/// in phase 2 (only the piggybacking model is ineligible there).
#[test]
fn piggybacked_prefill_does_not_starve_sibling_embeds() {
    let mut a = tiny_entry_cfg("alpha", 8, 1);
    a.serve.ctx_size = 1024;
    a.serve.prefill_chunk = 16;
    let b = tiny_entry_cfg("beta", 8, 1);
    let (h, jh) = spawn_preloaded(RouterConfig::default(), vec![a, b], vec![]);
    let addr = h.local_addr();
    slow_steps(&h, "alpha", 5);
    let r1 = std::thread::spawn(move || raw_http(addr, "POST", "/v1/chat/completions", &no_stop_chat("alpha", "hi", 300)));
    wait_until("alpha decoding", || slots(&h, "alpha").iter().any(|s| s.n_decoded >= 2));
    let r2 = std::thread::spawn(move || {
        raw_http(addr, "POST", "/v1/chat/completions", &no_stop_chat("alpha", &long_prompt(600), 4))
    });
    wait_until("alpha prefilling the long prompt", || still_prefilling(&h, "alpha"));
    let (ce, _, be) = raw_http(addr, "POST", "/v1/embeddings", r#"{"model":"beta","input":"hello"}"#);
    assert_eq!(ce, 200, "{be}");
    assert!(still_prefilling(&h, "alpha"), "beta's embed waited for alpha's whole piggybacked prefill");
    h.shutdown();
    let _ = (r1.join(), r2.join());
    join_router(jh);
}

/// A model's embed jobs make progress while the same model prefills a long prompt.
#[test]
fn embeds_interleave_with_a_long_prefill() {
    let mut a = tiny_entry_cfg("alpha", 8, 1);
    a.serve.ctx_size = 1024;
    a.serve.prefill_chunk = 16;
    let (h, jh) = spawn_preloaded(RouterConfig::default(), vec![a], vec![]);
    let addr = h.local_addr();
    slow_steps(&h, "alpha", 5);
    let r2 = std::thread::spawn(move || {
        raw_http(addr, "POST", "/v1/chat/completions", &no_stop_chat("alpha", &long_prompt(600), 4))
    });
    wait_until("alpha prefilling the long prompt", || still_prefilling(&h, "alpha"));
    let (ce, _, be) = raw_http(addr, "POST", "/v1/embeddings", r#"{"model":"alpha","input":"hello"}"#);
    assert_eq!(ce, 200, "{be}");
    assert!(still_prefilling(&h, "alpha"), "alpha's embed waited for its whole prefill");
    h.shutdown();
    let _ = r2.join();
    join_router(jh);
}

/// Embed jobs count against `max_queue_depth` until they run: while a heavier sibling wins most
/// phase-2 turns, a flood of embeds never has more than limit + 1 (the one running) outstanding.
#[test]
fn queued_embeds_count_against_the_queue_limit() {
    let a = tiny_entry_cfg("alpha", 2, 1);
    let mut b = tiny_entry_cfg("beta", 8, 8);
    b.serve.ctx_size = 1024;
    b.serve.prefill_chunk = 16;
    let (h, jh) = spawn_preloaded(RouterConfig::default(), vec![a, b], vec![]);
    let addr = h.local_addr();
    slow_steps(&h, "beta", 5);
    let rb = std::thread::spawn(move || {
        raw_http(addr, "POST", "/v1/chat/completions", &no_stop_chat("beta", &long_prompt(600), 2))
    });
    wait_until("beta prefilling", || still_prefilling(&h, "beta"));
    let sched = h.router().get_handle("alpha").unwrap().loaded().unwrap().sched;
    let (mut outstanding, mut max_out, mut accepted, mut rejected) = (Vec::new(), 0usize, 0usize, 0usize);
    let deadline = std::time::Instant::now() + Duration::from_millis(400);
    while std::time::Instant::now() < deadline && still_prefilling(&h, "beta") {
        let (job, rx) = embed_job();
        if sched.try_enqueue_embed(job).is_ok() {
            accepted += 1;
            outstanding.push(rx);
        } else {
            rejected += 1;
        }
        outstanding.retain(|rx| rx.try_recv().is_err());
        max_out = max_out.max(outstanding.len());
        std::thread::sleep(Duration::from_millis(1));
    }
    for rx in outstanding {
        assert!(rx.recv_timeout(Duration::from_secs(30)).unwrap().is_ok());
    }
    assert!(accepted > 0 && rejected > 0, "accepted {accepted}, rejected {rejected}");
    assert!(max_out <= 3, "{max_out} embed jobs outstanding with max_queue_depth 2");
    h.shutdown();
    let _ = rb.join();
    join_router(jh);
}
