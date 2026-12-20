//! HTTP-facing views of the router: `GET /v1/models`, `GET /health`, and the
//! `POST /models/load` / `POST /models/unload` handlers.

use super::{ModelState, Router};
use crate::serve::chat::json_quote;
use crate::serve::http::{HttpRequest, write_error, write_json};
use std::net::TcpStream;
use std::sync::Arc;

impl Router {
    /// Render `GET /v1/models` with per-model health, state, queue depth, TTFT, tok/s, and memory.
    pub fn render_v1_models_json(&self) -> String {
        let mut items = Vec::new();
        for h in self.handles() {
            let (state, mem, snap) = h.metrics_snapshot();
            let reason_field = state
                .unhealthy_reason()
                .map_or_else(String::new, |r| format!(",\"error\":{}", json_quote(r)));
            items.push(format!(
                "{{\"id\":{},\"object\":\"model\",\"created\":0,\"owned_by\":\"rustmlx\",\
                 \"rustmlx\":{{\"state\":{},\"healthy\":{},\"pinned\":{},\"weight\":{},\
                 \"queue_depth\":{},\"active_slots\":{},\"total_slots\":{},\"memory_bytes\":{},\
                 \"ttft_avg_ms\":{:.3},\"ttft_last_ms\":{:.3},\"prompt_tok_s\":{:.3},\"decode_tok_s\":{:.3}{reason_field}}}}}",
                json_quote(h.alias()),
                json_quote(state.as_str()),
                state.is_healthy(),
                h.cfg.pinned,
                h.cfg.weight,
                snap.queue_depth,
                snap.active_slots,
                snap.total_slots,
                mem,
                snap.ttft_avg_ms,
                snap.ttft_last_ms,
                snap.prompt_tok_s,
                snap.decode_tok_s,
            ));
        }
        format!("{{\"object\":\"list\",\"data\":[{}]}}", items.join(","))
    }

    /// Render `GET /health`: 200 if any model is ready (or none are unhealthy), 503 if all loaded are unhealthy.
    pub fn handle_health(&self, stream: &mut TcpStream) {
        let handles = self.handles();
        let ready = handles.iter().filter(|h| matches!(h.state(), ModelState::Ready)).count();
        let unhealthy = handles.iter().filter(|h| matches!(h.state(), ModelState::Unhealthy { .. })).count();
        let healthy = ready > 0 || unhealthy == 0;
        let code = if healthy { 200 } else { 503 };
        let status = if healthy { "ok" } else { "unhealthy" };
        let body = format!(
            "{{\"status\":{},\"models_ready\":{},\"models_unhealthy\":{},\"models_total\":{}}}",
            json_quote(status),
            ready,
            unhealthy,
            handles.len()
        );
        let _ = write_json(stream, code, &body);
    }

    /// Handle `POST /models/load` and `POST /models/unload`.
    pub fn handle_model_lifecycle(self: &Arc<Self>, stream: &mut TcpStream, req: &HttpRequest, load: bool) {
        let root = match super::super::parse_json_body(req) {
            Ok(v) => v,
            Err((code, kind, msg)) => {
                let _ = write_error(stream, code, kind, &msg);
                return;
            }
        };
        let Some(alias) = root.get("model").and_then(crate::json::Json::as_str).filter(|s| !s.is_empty()) else {
            let _ = write_error(stream, 400, "invalid_request_error", "missing string \"model\" field");
            return;
        };
        if load {
            match self.load_model(alias) {
                Ok(bytes) => {
                    let body = format!(
                        "{{\"status\":\"loaded\",\"model\":{},\"memory_bytes\":{bytes}}}",
                        json_quote(alias)
                    );
                    let _ = write_json(stream, 200, &body);
                }
                Err((code, kind, msg)) => {
                    let _ = write_error(stream, code, kind, &msg);
                }
            }
        } else {
            match self.unload_model(alias) {
                Ok(()) => {
                    let body = format!("{{\"status\":\"unloaded\",\"model\":{}}}", json_quote(alias));
                    let _ = write_json(stream, 200, &body);
                }
                Err((code, kind, msg)) => {
                    let _ = write_error(stream, code, kind, &msg);
                }
            }
        }
    }
}
