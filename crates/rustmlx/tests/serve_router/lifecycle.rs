//! Lifecycle regressions: a draining model refuses new jobs (and answers any it holds), a load
//! whose attach wait gave up (timeout or shutdown) is never attached later, and the router
//! reports ready only with its preloaded models attached.

use crate::fixture::{
    build_chatml_tokenizer, build_tiny_model, embed_job, join_router, no_stop_chat, raw_http, slots, spawn_preloaded, spawn_router,
    tiny_entry_cfg, wait_until, write_tiny_safetensors_dir,
};
use rustmlx::Device;
use rustmlx::serve::{ModelEntryConfig, PreloadedModel, RouterConfig, RouterShutdownHandle};
use crate::tmp_path::TmpPath;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::Duration;

fn disk_entry(alias: &str, tag: &str) -> (ModelEntryConfig, TmpPath) {
    let dir = TmpPath::new("rustmlx_router", tag);
    write_tiny_safetensors_dir(&dir, 0x1234_5678_9ABC_DEF0);
    let mut cfg = tiny_entry_cfg(alias, 8, 1);
    cfg.path = Some(dir.to_path_buf());
    cfg.preload = false;
    cfg.serve.slots = 1;
    cfg.serve.ctx_size = 512;
    cfg.estimated_bytes_override = Some(8 << 20);
    (cfg, dir)
}

fn state(h: &RouterShutdownHandle, alias: &str) -> &'static str {
    h.router().get_handle(alias).unwrap().state().as_str()
}

/// A job that reaches a draining model's queue is answered (refused at enqueue, or failed when
/// the drain ends) instead of waiting forever, and a reload gets a working queue again.
#[test]
fn draining_model_answers_late_jobs_and_reloads() {
    let (m1, dir) = disk_entry("m1", "drain");
    let rcfg = RouterConfig { auto_load: false, ..RouterConfig::default() };
    let (h, jh) = spawn_preloaded(rcfg, vec![], vec![m1]);
    let addr = h.local_addr();
    assert_eq!(raw_http(addr, "POST", "/models/load", r#"{"model":"m1"}"#).0, 200);
    let sched = h.router().get_handle("m1").unwrap().loaded().unwrap().sched;
    h.router().set_step_hook(Arc::new(|a| {
        if a == "m1" {
            std::thread::sleep(Duration::from_millis(5));
        }
    }));
    let r1 = std::thread::spawn(move || raw_http(addr, "POST", "/v1/chat/completions", &no_stop_chat("m1", "hi", 150)));
    wait_until("m1 decoding", || slots(&h, "m1").iter().any(|s| s.n_decoded >= 2));
    let unload = std::thread::spawn(move || raw_http(addr, "POST", "/models/unload", r#"{"model":"m1"}"#));
    wait_until("m1 draining", || state(&h, "m1") == "draining");
    // the coordinator has processed StartDrain once the queue refuses new jobs
    wait_until("m1's queue closed by the drain", || sched.is_shutdown());
    let (job, rx) = embed_job();
    assert!(sched.try_enqueue_embed(job).is_err(), "a draining model accepted a new job");
    let reply = rx.recv_timeout(Duration::from_secs(20));
    assert!(reply.is_err(), "a refused job was answered: {reply:?}");
    assert_eq!(r1.join().unwrap().0, 200, "the in-flight request finishes during the drain");
    assert_eq!(unload.join().unwrap().0, 200);
    assert_eq!(state(&h, "m1"), "unloaded");
    assert_eq!(raw_http(addr, "POST", "/models/load", r#"{"model":"m1"}"#).0, 200);
    let (c, _, b) = raw_http(addr, "POST", "/v1/chat/completions", &no_stop_chat("m1", "again", 2));
    assert_eq!(c, 200, "reloaded m1 must serve: {b}");
    h.shutdown();
    join_router(jh);
    let _ = std::fs::remove_dir_all(dir);
}

/// Hold the coordinator inside `alpha`'s step (while `hold` is set) by giving alpha one request.
fn hold_coordinator(h: &RouterShutdownHandle) -> (Arc<AtomicBool>, std::thread::JoinHandle<(u16, String, String)>) {
    let hold = Arc::new(AtomicBool::new(true));
    let entered = Arc::new(AtomicBool::new(false));
    let (hold_c, entered_c) = (Arc::clone(&hold), Arc::clone(&entered));
    h.router().set_step_hook(Arc::new(move |a| {
        while a == "alpha" && hold_c.load(Ordering::Acquire) {
            entered_c.store(true, Ordering::Release);
            std::thread::sleep(Duration::from_millis(2));
        }
    }));
    let addr = h.local_addr();
    let r = std::thread::spawn(move || raw_http(addr, "POST", "/v1/chat/completions", &no_stop_chat("alpha", "hi", 2)));
    wait_until("the coordinator held in alpha", || entered.load(Ordering::Acquire));
    (hold, r)
}

/// An attach wait that times out leaves the model Unhealthy with no memory reserved, and the
/// still-queued attach is refused when the coordinator gets to it; a later load works.
#[test]
fn timed_out_attach_is_not_applied_later() {
    let (m1, dir) = disk_entry("m1", "attach_timeout");
    let rcfg = RouterConfig { auto_load: false, ..RouterConfig::default() };
    let (h, jh) = spawn_preloaded(rcfg, vec![tiny_entry_cfg("alpha", 8, 1)], vec![m1]);
    let addr = h.local_addr();
    h.router().set_attach_timeout(Duration::from_millis(300));
    let (hold, r) = hold_coordinator(&h);
    let (code, _, body) = raw_http(addr, "POST", "/models/load", r#"{"model":"m1"}"#);
    assert_eq!(code, 503, "{body}");
    assert_eq!(state(&h, "m1"), "unhealthy");
    hold.store(false, Ordering::Release);
    assert_eq!(r.join().unwrap().0, 200);
    std::thread::sleep(Duration::from_millis(300));
    let m1h = h.router().get_handle("m1").unwrap();
    assert_eq!(m1h.state().as_str(), "unhealthy", "a stale attach resurrected the timed-out load");
    assert_eq!(m1h.reserved_bytes(), 0, "a stale attach re-reserved memory");
    h.router().set_attach_timeout(Duration::from_secs(300));
    assert_eq!(raw_http(addr, "POST", "/models/load", r#"{"model":"m1"}"#).0, 200);
    assert_eq!(state(&h, "m1"), "ready");
    h.shutdown();
    join_router(jh);
    let _ = std::fs::remove_dir_all(dir);
}

/// A load waiting for its attach returns promptly on shutdown instead of waiting out the attach
/// timeout (the coordinator may exit without ever processing the attach).
#[test]
fn attach_wait_returns_on_shutdown() {
    let (m1, dir) = disk_entry("m1", "attach_shutdown");
    let rcfg = RouterConfig { auto_load: false, ..RouterConfig::default() };
    let (h, jh) = spawn_preloaded(rcfg, vec![tiny_entry_cfg("alpha", 8, 1)], vec![m1]);
    let addr = h.local_addr();
    let (hold, r) = hold_coordinator(&h);
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(raw_http(addr, "POST", "/models/load", r#"{"model":"m1"}"#).0);
    });
    wait_until("m1 loading", || state(&h, "m1") == "loading");
    std::thread::sleep(Duration::from_millis(1000)); // the loader has queued its attach
    h.shutdown();
    hold.store(false, Ordering::Release);
    let code = rx.recv_timeout(Duration::from_secs(20)).expect("the load did not return on shutdown");
    assert_ne!(code, 200);
    let _ = r.join();
    join_router(jh);
    let _ = std::fs::remove_dir_all(dir);
}

/// The router reports ready (`on_ready`) only once every preloaded model is attached: a request
/// sent at that moment is served, never refused as "not loaded" (a test whose step hook waits
/// for that request's step hung forever when it was refused).
#[test]
fn preloaded_models_are_ready_when_the_router_reports_ready() {
    for round in 0..3u64 {
        let n = 6;
        let pre = (0..n)
            .map(|i| PreloadedModel {
                cfg: tiny_entry_cfg(&format!("m{i}"), 8, 1),
                model: build_tiny_model(0x5EED ^ (round << 8) ^ i as u64, Device::Cpu),
                draft: None,
                tok: build_chatml_tokenizer(),
            })
            .collect();
        // `spawn_router`, not `spawn_preloaded`: no waiting for the attach after the ready signal
        let (h, jh) = spawn_router(RouterConfig::default(), pre, vec![]);
        let states: Vec<&str> = (0..n).map(|i| state(&h, &format!("m{i}"))).collect();
        assert!(states.iter().all(|s| *s == "ready"), "round {round}: reported ready with {states:?}");
        h.shutdown();
        join_router(jh);
    }
}
