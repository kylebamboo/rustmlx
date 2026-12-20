//! Prometheus-compatible `GET /metrics` (`--metrics`), mirroring llama.cpp's `llamacpp:*` server
//! metrics under the `rustmlx:` prefix (both prefixes are emitted for drop-in dashboards).

use super::engine::SharedScheduler;
use super::radix::ActiveJob;
use std::fmt::Write as _;
use std::io::Write as _;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Monotonic server counters updated by the engine thread on request completion.
#[derive(Debug, Default)]
pub struct ServeMetrics {
    enabled: AtomicBool,
    prompt_tokens: AtomicU64,
    prompt_us: AtomicU64,
    predicted_tokens: AtomicU64,
    predicted_us: AtomicU64,
    n_decode: AtomicU64,
    requests_completed: AtomicU64,
    mtp_drafted: AtomicU64,
    mtp_accepted: AtomicU64,
    ttft_us_sum: AtomicU64,
    ttft_count: AtomicU64,
    ttft_last_us: AtomicU64,
    requests_rejected_429: AtomicU64,
    model_failures: AtomicU64,
}

/// Point-in-time telemetry snapshot for one model (used by `GET /v1/models` and `GET /metrics`).
#[derive(Clone, Debug, Default)]
pub struct ModelMetricsSnapshot {
    pub queue_depth: usize,
    pub active_slots: usize,
    pub total_slots: usize,
    pub kv_tokens: usize,
    pub kv_cap: usize,
    pub prompt_tokens: u64,
    pub prompt_seconds: f64,
    pub predicted_tokens: u64,
    pub predicted_seconds: f64,
    pub prompt_tok_s: f64,
    pub decode_tok_s: f64,
    pub n_decode: u64,
    pub requests_completed: u64,
    pub requests_rejected_429: u64,
    pub model_failures: u64,
    pub ttft_count: u64,
    pub ttft_seconds_sum: f64,
    pub ttft_avg_ms: f64,
    pub ttft_last_ms: f64,
    pub drafted: u64,
    pub accepted: u64,
}

impl ServeMetrics {
    pub fn set_enabled(&self, on: bool) {
        self.enabled.store(on, Ordering::Relaxed);
    }

    pub fn enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }

    /// Count one model decode/verify forward pass (`llamacpp:n_decode_total`).
    pub(super) fn inc_decode(&self) {
        self.n_decode.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a 429 queue-full rejection for this model.
    pub(super) fn inc_rejected_429(&self) {
        self.requests_rejected_429.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a model-level failure (panic or fatal GPU error) isolated by the coordinator.
    pub(super) fn inc_model_failure(&self) {
        self.model_failures.fetch_add(1, Ordering::Relaxed);
    }

    /// Fold a finished request's prompt/generation token counts, timings, TTFT and MTP stats.
    pub(super) fn record_completion(&self, act: &ActiveJob) {
        let prompt = act.job.prompt_tokens.len().saturating_sub(act.reused_tokens) as u64;
        let (prompt_us, gen_us) = match act.prefill_done_at {
            Some(t) => (t.duration_since(act.started_at).as_micros(), t.elapsed().as_micros()),
            None => (act.started_at.elapsed().as_micros(), 0),
        };
        let clamp = |v: u128| u64::try_from(v).unwrap_or(u64::MAX);
        self.prompt_tokens.fetch_add(prompt, Ordering::Relaxed);
        self.prompt_us.fetch_add(clamp(prompt_us), Ordering::Relaxed);
        self.predicted_tokens.fetch_add(act.completion_tokens as u64, Ordering::Relaxed);
        self.predicted_us.fetch_add(clamp(gen_us), Ordering::Relaxed);
        self.requests_completed.fetch_add(1, Ordering::Relaxed);
        self.mtp_drafted.fetch_add(act.mtp_stats.proposed as u64, Ordering::Relaxed);
        self.mtp_accepted.fetch_add(act.mtp_stats.accepted as u64, Ordering::Relaxed);
        if let Some(t_first) = act.first_token_at.or(act.prefill_done_at) {
            let ttft_us = clamp(t_first.saturating_duration_since(act.enqueued_at).as_micros());
            self.ttft_us_sum.fetch_add(ttft_us, Ordering::Relaxed);
            self.ttft_count.fetch_add(1, Ordering::Relaxed);
            self.ttft_last_us.store(ttft_us, Ordering::Relaxed);
        }
    }

    pub(crate) fn snapshot(&self, sched: &SharedScheduler) -> ModelMetricsSnapshot {
        let ld = |a: &AtomicU64| a.load(Ordering::Relaxed);
        let secs = |a: &AtomicU64| ld(a) as f64 / 1e6;
        let snaps = sched.slot_snapshots();
        let active_slots = snaps.iter().filter(|s| s.is_processing).count();
        let kv_tokens: usize = snaps.iter().map(|s| s.n_past).sum();
        let kv_cap: usize = snaps.iter().map(|s| s.n_ctx).sum::<usize>().max(1);
        let rate = |tok: u64, s: f64| if s > 0.0 { tok as f64 / s } else { 0.0 };
        let (pt, ps) = (ld(&self.prompt_tokens), secs(&self.prompt_us));
        let (gt, gs) = (ld(&self.predicted_tokens), secs(&self.predicted_us));
        let spec = sched.spec_counters();
        let drafted = ld(&self.mtp_drafted) + spec.draft_model.drafted + spec.ngram.drafted;
        let accepted = ld(&self.mtp_accepted) + spec.draft_model.accepted + spec.ngram.accepted;
        let ttft_count = ld(&self.ttft_count);
        let ttft_us_sum = ld(&self.ttft_us_sum);
        let ttft_last_us = ld(&self.ttft_last_us);
        ModelMetricsSnapshot {
            queue_depth: sched.total_queue_depth(),
            active_slots,
            total_slots: snaps.len(),
            kv_tokens,
            kv_cap,
            prompt_tokens: pt,
            prompt_seconds: ps,
            predicted_tokens: gt,
            predicted_seconds: gs,
            prompt_tok_s: rate(pt, ps),
            decode_tok_s: rate(gt, gs),
            n_decode: ld(&self.n_decode),
            requests_completed: ld(&self.requests_completed),
            requests_rejected_429: ld(&self.requests_rejected_429),
            model_failures: ld(&self.model_failures),
            ttft_count,
            ttft_seconds_sum: ttft_us_sum as f64 / 1e6,
            ttft_avg_ms: if ttft_count > 0 { (ttft_us_sum as f64 / ttft_count as f64) / 1e3 } else { 0.0 },
            ttft_last_ms: ttft_last_us as f64 / 1e3,
            drafted,
            accepted,
        }
    }
}

fn render(sched: &SharedScheduler) -> String {
    let m = &sched.metrics;
    let ld = |a: &AtomicU64| a.load(Ordering::Relaxed);
    let secs = |a: &AtomicU64| ld(a) as f64 / 1e6;
    let snaps = sched.slot_snapshots();
    let busy = snaps.iter().filter(|s| s.is_processing).count();
    let kv_tokens: usize = snaps.iter().map(|s| s.n_past).sum();
    let kv_cap: usize = snaps.iter().map(|s| s.n_ctx).sum::<usize>().max(1);
    let rate = |tok: u64, s: f64| if s > 0.0 { tok as f64 / s } else { 0.0 };
    let (pt, ps) = (ld(&m.prompt_tokens), secs(&m.prompt_us));
    let (gt, gs) = (ld(&m.predicted_tokens), secs(&m.predicted_us));
    // All speculation sources: MTP (Qwen4, DeepSeek2, GLM), draft model, and n-gram prompt lookup.
    let spec = sched.spec_counters();
    let drafted = ld(&m.mtp_drafted) + spec.draft_model.drafted + spec.ngram.drafted;
    let accepted = ld(&m.mtp_accepted) + spec.draft_model.accepted + spec.ngram.accepted;
    let rows: [(&str, &str, &str, String); 14] = [
        ("prompt_tokens_total", "counter", "Number of prompt tokens processed.", pt.to_string()),
        ("prompt_seconds_total", "counter", "Prompt process time.", format!("{ps}")),
        ("tokens_predicted_total", "counter", "Number of generation tokens processed.", gt.to_string()),
        ("tokens_predicted_seconds_total", "counter", "Predict process time.", format!("{gs}")),
        ("n_decode_total", "counter", "Total number of model forward (decode) passes.", ld(&m.n_decode).to_string()),
        ("requests_completed_total", "counter", "Number of completed generation requests.", ld(&m.requests_completed).to_string()),
        ("prompt_tokens_seconds", "gauge", "Average prompt throughput in tokens/s.", format!("{}", rate(pt, ps))),
        ("predicted_tokens_seconds", "gauge", "Average generation throughput in tokens/s.", format!("{}", rate(gt, gs))),
        ("kv_cache_usage_ratio", "gauge", "KV-cache usage. 1 means 100 percent usage.", format!("{}", kv_tokens as f64 / kv_cap as f64)),
        ("kv_cache_tokens", "gauge", "KV-cache tokens.", kv_tokens.to_string()),
        ("requests_processing", "gauge", "Number of requests processing.", busy.to_string()),
        ("requests_deferred", "gauge", "Number of requests deferred (queued).", sched.pending_len().to_string()),
        ("n_draft_total", "counter", "Speculative draft tokens proposed (MTP, draft model, n-gram).", drafted.to_string()),
        ("n_draft_accepted_total", "counter", "Speculative draft tokens accepted (MTP, draft model, n-gram).", accepted.to_string()),
    ];
    let mut out = String::new();
    for prefix in "rustmlx llamacpp".split_whitespace() {
        for (name, kind, help, val) in &rows {
            let _ = writeln!(out, "# HELP {prefix}:{name} {help}\n# TYPE {prefix}:{name} {kind}\n{prefix}:{name} {val}");
        }
    }
    out
}

/// `GET /metrics`: Prometheus text exposition, or `501` unless the server runs with `--metrics`.
#[allow(dead_code)]
pub(super) fn handle_metrics(stream: &mut TcpStream, sched: &SharedScheduler) {
    if !sched.metrics.enabled() {
        let _ = super::http::write_error(stream, 501, "not_supported_error", "metrics are disabled (start the server with --metrics)");
        return;
    }
    let body = render(sched);
    write_prometheus(stream, &body);
}

fn prom_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            _ => out.push(c),
        }
    }
    out
}

/// Render per-model labeled Prometheus metrics (and single-model unlabeled compatibility series
/// when `models.len() == 1` and loaded).
pub(super) fn handle_router_metrics(
    stream: &mut TcpStream,
    enabled: bool,
    memory_used_bytes: u64,
    memory_budget_bytes: u64,
    models: &[(String, Option<&SharedScheduler>, &'static str, bool, u64)],
) {
    if !enabled {
        let _ = super::http::write_error(stream, 501, "not_supported_error", "metrics are disabled (start the server with --metrics)");
        return;
    }
    let mut out = String::new();
    // Single-model drop-in compatibility: emit the unlabeled rustmlx:/llamacpp: series first.
    if models.len() == 1
        && let Some(sched) = models[0].1
    {
        out.push_str(&render(sched));
    }
    let _ = writeln!(
        out,
        "# HELP rustmlx:router_memory_used_bytes Resident + loading model memory reserved by the router.\n\
         # TYPE rustmlx:router_memory_used_bytes gauge\n\
         rustmlx:router_memory_used_bytes {memory_used_bytes}\n\
         # HELP rustmlx:router_memory_budget_bytes Total unified memory budget configured for the router.\n\
         # TYPE rustmlx:router_memory_budget_bytes gauge\n\
         rustmlx:router_memory_budget_bytes {memory_budget_bytes}"
    );
    let defs: [(&str, &str, &str); 13] = [
        ("model_queue_depth", "gauge", "Pending requests queued for this model."),
        ("model_active_slots", "gauge", "Active processing slots for this model."),
        ("model_ttft_seconds_sum", "counter", "Cumulative time to first token in seconds."),
        ("model_ttft_seconds_count", "counter", "Number of requests with recorded TTFT."),
        ("model_ttft_last_ms", "gauge", "Most recent request time to first token in milliseconds."),
        ("model_prompt_tokens_seconds", "gauge", "Average prompt throughput in tokens/s."),
        ("model_predicted_tokens_seconds", "gauge", "Average decode throughput in tokens/s."),
        ("model_prompt_tokens_total", "counter", "Total prompt tokens processed."),
        ("model_tokens_predicted_total", "counter", "Total completion tokens generated."),
        ("model_memory_bytes", "gauge", "Estimated resident memory footprint (weights + KV) in bytes."),
        ("model_healthy", "gauge", "Model health (1 = ready/healthy, 0 = otherwise)."),
        ("model_requests_rejected_429_total", "counter", "Requests rejected with HTTP 429 due to full model queue."),
        ("model_failures_total", "counter", "Isolated model-level panics or fatal GPU errors."),
    ];
    let snaps: Vec<(String, ModelMetricsSnapshot, &'static str, bool, u64)> = models
        .iter()
        .map(|(alias, sched, state, healthy, mem)| {
            let snap = sched.map_or_else(ModelMetricsSnapshot::default, |s| s.metrics.snapshot(s));
            (prom_escape(alias), snap, *state, *healthy, *mem)
        })
        .collect();
    for (name, kind, help) in defs {
        let _ = writeln!(out, "# HELP rustmlx:{name} {help}\n# TYPE rustmlx:{name} {kind}");
        for (lbl, s, state, healthy, mem) in &snaps {
            let val = match name {
                "model_queue_depth" => s.queue_depth.to_string(),
                "model_active_slots" => s.active_slots.to_string(),
                "model_ttft_seconds_sum" => format!("{}", s.ttft_seconds_sum),
                "model_ttft_seconds_count" => s.ttft_count.to_string(),
                "model_ttft_last_ms" => format!("{}", s.ttft_last_ms),
                "model_prompt_tokens_seconds" => format!("{}", s.prompt_tok_s),
                "model_predicted_tokens_seconds" => format!("{}", s.decode_tok_s),
                "model_prompt_tokens_total" => s.prompt_tokens.to_string(),
                "model_tokens_predicted_total" => s.predicted_tokens.to_string(),
                "model_memory_bytes" => mem.to_string(),
                "model_healthy" => u8::from(*healthy).to_string(),
                "model_requests_rejected_429_total" => s.requests_rejected_429.to_string(),
                "model_failures_total" => s.model_failures.to_string(),
                _ => "0".into(),
            };
            if name == "model_healthy" {
                let _ = writeln!(out, "rustmlx:{name}{{model=\"{lbl}\",state=\"{state}\"}} {val}");
            } else {
                let _ = writeln!(out, "rustmlx:{name}{{model=\"{lbl}\"}} {val}");
            }
        }
    }
    write_prometheus(stream, &out);
}

fn write_prometheus(stream: &mut TcpStream, body: &str) {
    let _ = write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4; charset=utf-8\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.flush();
}
