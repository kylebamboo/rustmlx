//! Multi-model router server entrypoints (one shared GPU coordinator loop): binding, preloading,
//! the accept loop and per-connection routing of requests to the model they name.

#[allow(clippy::wildcard_imports)]
use super::*;

/// Handle capable of cleanly stopping a running multi-model router server.
#[derive(Clone)]
pub struct RouterShutdownHandle {
    addr: SocketAddr,
    router: Arc<Router>,
}

impl RouterShutdownHandle {
    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn router(&self) -> &Arc<Router> {
        &self.router
    }

    pub fn shutdown(&self) {
        self.router.signal_shutdown();
        let _ = TcpStream::connect(self.addr);
    }
}

/// Bind `cfg.host:cfg.port` and run the multi-model router until shutdown.
pub fn serve_router_blocking(cfg: RouterConfig, models: Vec<ModelEntryConfig>) -> Result<()> {
    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&bind_addr)
        .map_err(|e| Error::Io(format!("bind {bind_addr}: {e}")))?;
    let local = listener.local_addr().map_err(|e| Error::Io(format!("local_addr: {e}")))?;
    eprintln!(
        "rustmlx serve (router) listening on http://{local} (models={}, memory_budget={:.2} GiB, auto_load={})",
        models.len(),
        cfg.resolved_memory_budget() as f64 / (1u64 << 30) as f64,
        cfg.auto_load,
    );
    let (_handle, res) = serve_router_with_listener(listener, cfg, models, None)?;
    res
}

/// Run the multi-model router on an already-bound [`TcpListener`], loading any `preload: true`
/// models from disk before accepting traffic.
pub fn serve_router_with_listener(
    listener: TcpListener,
    cfg: RouterConfig,
    models: Vec<ModelEntryConfig>,
    on_ready: Option<mpsc::Sender<RouterShutdownHandle>>,
) -> Result<(RouterShutdownHandle, Result<()>)> {
    router::check_unique_aliases(&models)?;
    let router = Router::new(cfg, models);
    let mut initial = Vec::new();
    let mut used = 0u64;
    for h in router.handles() {
        if !h.cfg.preload {
            continue;
        }
        let est = loader::estimate_model_bytes(&h.cfg)?;
        if used.saturating_add(est) > router.memory_budget_bytes {
            return Err(Error::InvalidArgument(format!(
                "preload model {:?} ({:.2} GiB) exceeds router memory budget ({:.2} GiB)",
                h.alias(),
                est as f64 / (1u64 << 30) as f64,
                router.memory_budget_bytes as f64 / (1u64 << 30) as f64,
            )));
        }
        let bundle = loader::load_model_bundle(&h.cfg, router.cfg.api_key.clone(), router.cfg.metrics, router.wake_hook())?;
        used = used.saturating_add(bundle.memory_bytes);
        initial.push((h.alias().to_string(), bundle));
    }
    serve_router_inner(listener, router, initial, on_ready)
}

/// Run the multi-model router with pre-loaded in-memory [`LlamaModel`]s (plus optional unloaded
/// [`ModelEntryConfig`]s for dynamic load/unload testing).
pub fn serve_router_preloaded(
    listener: TcpListener,
    cfg: RouterConfig,
    preloaded: Vec<PreloadedModel>,
    extra_unloaded: Vec<ModelEntryConfig>,
    on_ready: Option<mpsc::Sender<RouterShutdownHandle>>,
) -> Result<(RouterShutdownHandle, Result<()>)> {
    let mut all_cfgs: Vec<ModelEntryConfig> = preloaded.iter().map(|p| p.cfg.clone()).collect();
    all_cfgs.extend(extra_unloaded);
    router::check_unique_aliases(&all_cfgs)?;
    let router = Router::new(cfg, all_cfgs);
    let mut initial = Vec::with_capacity(preloaded.len());
    for p in preloaded {
        let alias = p.cfg.alias.clone();
        let mmproj_bytes = loader::mmproj_file_bytes(&p.cfg)?;
        let bundle = loader::build_loaded_bundle(
            &p.cfg,
            p.model,
            p.draft,
            (p.tok, mmproj_bytes),
            router.cfg.api_key.clone(),
            router.cfg.metrics,
            router.wake_hook(),
        )?;
        initial.push((alias, bundle));
    }
    serve_router_inner(listener, router, initial, on_ready)
}

fn serve_router_inner(
    listener: TcpListener,
    router: Arc<Router>,
    initial: Vec<(String, router::LoadedBundle)>,
    on_ready: Option<mpsc::Sender<RouterShutdownHandle>>,
) -> Result<(RouterShutdownHandle, Result<()>)> {
    let addr = listener.local_addr().map_err(|e| Error::Io(format!("local_addr: {e}")))?;
    let handle = RouterShutdownHandle { addr, router: Arc::clone(&router) };
    let total_slots: usize = router
        .handles()
        .iter()
        .map(|h| h.cfg.serve.slots)
        .sum::<usize>()
        .max(2);
    let max_conns = (total_slots.saturating_mul(64)).max(1024);
    let http_workers = total_slots.saturating_mul(4).clamp(8, 32);
    let conn_q = ConnQueue::new(max_conns);

    let engine_res = std::thread::scope(|scope| {
        if let Some(watcher) = router.watcher() {
            let r_watch = Arc::clone(&router);
            scope.spawn(move || watcher.run_loop(|| r_watch.is_shutdown()));
        }
        for _ in 0..http_workers {
            let q = Arc::clone(&conn_q);
            let r_worker = Arc::clone(&router);
            scope.spawn(move || {
                while let Some(mut stream) = q.pop() {
                    handle_router_connection(&mut stream, &r_worker);
                }
            });
        }
        let r_accept = Arc::clone(&router);
        let q_accept = Arc::clone(&conn_q);
        let _ = listener.set_nonblocking(true);
        scope.spawn(move || {
            while !r_accept.is_shutdown() {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_nodelay(true);
                        let _ = stream.set_write_timeout(Some(std::time::Duration::from_secs(30)));
                        if let Err(mut full_stream) = q_accept.try_push(stream)
                            && !r_accept.is_shutdown()
                        {
                            let _ = full_stream.set_write_timeout(Some(std::time::Duration::from_millis(250)));
                            let _ = write_error(&mut full_stream, 503, "server_busy", "too many concurrent HTTP connections");
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(5));
                    }
                    Err(_) => {
                        std::thread::sleep(std::time::Duration::from_millis(25));
                    }
                }
            }
            q_accept.close();
        });

        let res = coordinator::run_router_loop(&router, initial, || {
            if let Some(tx) = on_ready {
                let _ = tx.send(handle.clone());
            }
        });
        router.signal_shutdown();
        conn_q.close();
        let _ = TcpStream::connect(addr);
        res
    });
    Ok((handle, engine_res))
}

fn query_model_param(query: &str) -> Option<String> {
    query
        .split('&')
        .filter_map(|kv| kv.split_once('='))
        .find(|(k, _)| *k == "model")
        .map(|(_, v)| form_decode(v))
}

/// Decode a query-string value: `+` is a space and `%XX` a byte; malformed escapes stay as they
/// are, and invalid UTF-8 is replaced.
fn form_decode(v: &str) -> String {
    let b = v.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let hex = |c: u8| (c as char).to_digit(16);
        match b[i] {
            b'+' => out.push(b' '),
            b'%' if i + 2 < b.len() => match (hex(b[i + 1]), hex(b[i + 2])) {
                (Some(h), Some(l)) => {
                    out.push((h * 16 + l) as u8);
                    i += 2;
                }
                _ => out.push(b'%'),
            },
            c => out.push(c),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn body_model_field(req: &HttpRequest) -> std::result::Result<Option<String>, (u16, &'static str, String)> {
    let root = parse_json_body(req)?;
    Ok(root
        .get("model")
        .and_then(Json::as_str)
        .map(str::to_string))
}

fn resolve_ready_from_body(
    router: &Arc<Router>,
    req: &HttpRequest,
) -> std::result::Result<router::LoadedHandle, (u16, &'static str, String)> {
    let requested = body_model_field(req)?;
    let handle = router.resolve_model(requested.as_deref())?;
    router.acquire_ready(&handle)
}

fn resolve_ready_from_query(
    router: &Arc<Router>,
    req: &HttpRequest,
) -> std::result::Result<router::LoadedHandle, (u16, &'static str, String)> {
    let requested = query_model_param(&req.query);
    let handle = router.resolve_model(requested.as_deref())?;
    router.acquire_ready(&handle)
}

fn handle_router_connection(stream: &mut TcpStream, router: &Arc<Router>) {
    let req = match read_request(stream) {
        Ok(Some(r)) => r,
        Ok(None) => return,
        Err(Error::InvalidArgument(msg)) if msg.contains("32 MiB") => {
            let _ = write_error(stream, 413, "invalid_request_error", &msg);
            return;
        }
        Err(e) => {
            let _ = write_error(stream, 400, "invalid_request_error", &e.to_string());
            return;
        }
    };

    if req.method == "OPTIONS" {
        let _ = write_cors_preflight(stream);
        return;
    }
    if !check_auth(&req, router.cfg.api_key.as_deref()) {
        let _ = write_error(stream, 401, "authentication_error", "invalid or missing Bearer API key");
        return;
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health" | "/v1/health") => router.handle_health(stream),
        ("GET", "/v1/models" | "/models") => {
            let body = router.render_v1_models_json();
            let _ = write_json(stream, 200, &body);
        }
        ("POST", "/models/load" | "/v1/models/load") => router.handle_model_lifecycle(stream, &req, true),
        ("POST", "/models/unload" | "/v1/models/unload") => router.handle_model_lifecycle(stream, &req, false),
        ("GET", "/props") => match resolve_ready_from_query(router, &req) {
            Ok(lh) => {
                let mode = match lh.sched.exec_mode {
                    crate::ExecMode::Fast => "fast",
                    crate::ExecMode::Exact => "exact",
                };
                let body = format!(
                    "{{\"default_generation_settings\":{{\"n_ctx\":{}}},\"total_slots\":{},\"model_alias\":{},\"exec_mode\":{}}}",
                    lh.sched.ctx_size,
                    lh.sched.num_slots,
                    json_quote(&lh.sched.alias),
                    json_quote(mode)
                );
                let _ = write_json(stream, 200, &body);
            }
            Err((code, kind, msg)) => {
                let _ = write_error(stream, code, kind, &msg);
            }
        },
        ("GET", "/slots") => {
            let filter = query_model_param(&req.query);
            let mut items = Vec::new();
            for h in router.handles() {
                if let Some(f) = filter.as_deref()
                    && h.alias() != f
                {
                    continue;
                }
                let Some(lh) = h.loaded() else { continue };
                for s in lh.sched.slot_snapshots() {
                    let task = s.req_id.map_or_else(|| "null".into(), |id| id.to_string());
                    items.push(format!(
                        "{{\"model\":{},\"id\":{},\"is_processing\":{},\"id_task\":{task},\"n_ctx\":{},\"n_past\":{},\"n_decoded\":{}}}",
                        json_quote(h.alias()),
                        s.id, s.is_processing, s.n_ctx, s.n_past, s.n_decoded
                    ));
                }
            }
            let _ = write_json(stream, 200, &format!("[{}]", items.join(",")));
        }
        ("GET" | "POST", "/lora-adapters" | "/v1/lora-adapters") => match resolve_ready_from_query(router, &req) {
            Ok(lh) => lora_set::handle_lora_adapters(stream, &req, &lh.sched),
            Err((code, kind, msg)) => {
                let _ = write_error(stream, code, kind, &msg);
            }
        },
        ("POST", "/v1/embeddings" | "/embeddings") => {
            let res = resolve_ready_from_body(router, &req)
                .and_then(|lh| embed::handle_embeddings(stream, &req, &lh.sched, &lh.tok));
            if let Err((code, kind, msg)) = res {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/v1/rerank" | "/rerank") => {
            let res = resolve_ready_from_body(router, &req)
                .and_then(|lh| embed::handle_rerank(stream, &req, &lh.sched, &lh.tok));
            if let Err((code, kind, msg)) = res {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/v1/messages" | "/messages") => {
            let res = resolve_ready_from_body(router, &req)
                .and_then(|lh| anthropic::handle_messages(stream, &req, &lh.sched, &lh.tok));
            if let Err((code, kind, msg)) = res {
                anthropic::write_anthropic_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/v1/messages/count_tokens" | "/messages/count_tokens") => {
            let res = resolve_ready_from_body(router, &req)
                .and_then(|lh| anthropic::handle_count_tokens(stream, &req, &lh.sched, &lh.tok));
            if let Err((code, kind, msg)) = res {
                anthropic::write_anthropic_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/v1/chat/completions" | "/chat/completions") => {
            let res = resolve_ready_from_body(router, &req)
                .and_then(|lh| openai::handle_chat_completions(stream, &req, &lh.sched, &lh.tok));
            if let Err((code, kind, msg)) = res {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/v1/responses" | "/responses") => {
            let res = resolve_ready_from_body(router, &req)
                .and_then(|lh| responses::handle_responses(stream, &req, &lh.sched, &lh.tok));
            if let Err((code, kind, msg)) = res {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/v1/responses/input_tokens" | "/responses/input_tokens") => {
            let res = resolve_ready_from_body(router, &req)
                .and_then(|lh| responses::handle_input_tokens(stream, &req, &lh.sched, &lh.tok));
            if let Err((code, kind, msg)) = res {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/v1/completions" | "/completions" | "/completion") => {
            let res = resolve_ready_from_body(router, &req)
                .and_then(|lh| openai::handle_raw_completions(stream, &req, &lh.sched, &lh.tok));
            if let Err((code, kind, msg)) = res {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/tokenize") => {
            let res = resolve_ready_from_body(router, &req)
                .and_then(|lh| tokenize::handle_tokenize(stream, &req, &lh.tok));
            if let Err((code, kind, msg)) = res {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/detokenize") => {
            let res = resolve_ready_from_body(router, &req)
                .and_then(|lh| tokenize::handle_detokenize(stream, &req, &lh.tok));
            if let Err((code, kind, msg)) = res {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/apply-template") => {
            let res = resolve_ready_from_body(router, &req)
                .and_then(|lh| tokenize::handle_apply_template(stream, &req, &lh.sched, &lh.tok));
            if let Err((code, kind, msg)) = res {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("GET", "/metrics") => {
            let handles = router.handles();
            let loaded_pairs: Vec<(String, Option<router::LoadedHandle>, &'static str, bool, u64)> = handles
                .iter()
                .map(|h| {
                    let st = h.state();
                    (h.alias().to_string(), h.loaded(), st.as_str(), st.is_healthy(), h.memory_bytes())
                })
                .collect();
            let refs: Vec<(String, Option<&SharedScheduler>, &'static str, bool, u64)> = loaded_pairs
                .iter()
                .map(|(a, lh, st, ok, mem)| (a.clone(), lh.as_ref().map(|x| x.sched.as_ref()), *st, *ok, *mem))
                .collect();
            metrics::handle_router_metrics(
                stream,
                router.cfg.metrics,
                router.memory_used_bytes(),
                router.memory_budget_bytes,
                &refs,
            );
        }
        ("GET", "/api/version") => ollama::handle_version(stream),
        ("GET", "/api/tags") => ollama::handle_router_tags(stream, router),
        ("GET", "/api/ps") => ollama::handle_router_ps(stream, router),
        ("POST", "/api/chat") => match resolve_ready_from_body(router, &req) {
            Ok(lh) => {
                if let Err((code, msg)) = ollama::handle_chat(stream, &req, &lh.sched, &lh.tok) {
                    ollama::write_ollama_error(stream, code, &msg);
                }
            }
            Err((code, _, msg)) => ollama::write_ollama_error(stream, code, &msg),
        },
        ("POST", "/api/generate") => match resolve_ready_from_body(router, &req) {
            Ok(lh) => {
                if let Err((code, msg)) = ollama::handle_generate(stream, &req, &lh.sched, &lh.tok) {
                    ollama::write_ollama_error(stream, code, &msg);
                }
            }
            Err((code, _, msg)) => ollama::write_ollama_error(stream, code, &msg),
        },
        ("POST", "/api/embed") => match resolve_ready_from_body(router, &req) {
            Ok(lh) => {
                if let Err((code, msg)) = ollama::handle_embed(stream, &req, &lh.sched, &lh.tok, false) {
                    ollama::write_ollama_error(stream, code, &msg);
                }
            }
            Err((code, _, msg)) => ollama::write_ollama_error(stream, code, &msg),
        },
        ("POST", "/api/embeddings") => match resolve_ready_from_body(router, &req) {
            Ok(lh) => {
                if let Err((code, msg)) = ollama::handle_embed(stream, &req, &lh.sched, &lh.tok, true) {
                    ollama::write_ollama_error(stream, code, &msg);
                }
            }
            Err((code, _, msg)) => ollama::write_ollama_error(stream, code, &msg),
        },
        ("POST", p) if p.starts_with("/slots/") => {
            let res = resolve_ready_from_query(router, &req)
                .and_then(|lh| slot_store::handle_slot_action(stream, &req, &lh.sched, &p["/slots/".len()..]));
            if let Err((code, kind, msg)) = res {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("GET" | "POST", _) => {
            let _ = write_error(stream, 404, "not_found_error", &format!("unknown endpoint {}", req.path));
        }
        _ => {
            let _ = write_error(stream, 405, "invalid_request_error", &format!("unsupported method {}", req.method));
        }
    }
}
