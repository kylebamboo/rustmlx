//! Dual-lane blocking HTTP ingress, worker sizing, and blocking `accept()` wakeup shared by
//! the single-model, multi-model router, and bidirectional encoder servers.
//!
//! Architecture (std threads only; no async runtime):
//! 1. One blocking `listener.accept()` thread pushes raw TCP streams into a short bounded
//!    connection queue (`ConnQueue`), rejecting overflow immediately without polling.
//! 2. A small dedicated **control/ingress lane** reads HTTP requests under a whole-request read
//!    deadline (`408 Request Timeout` on slowloris/stalled clients), runs CORS preflight and
//!    auth, executes cheap/control/admin endpoints inline, and hands generation/embedding/rerank
//!    requests to the **generation lane**.
//! 3. The **generation lane** sizes workers to `total_slots + total_queue_limits` (no 32-worker
//!    cap) and tracks `in_flight = busy_workers + queued` so requests beyond capacity receive
//!    `429 Too Many Requests` + `Retry-After: 1` immediately instead of hiding behind long SSE
//!    streams or starving `/health` and `/metrics`.

use super::anthropic::write_anthropic_error;
use super::http::{HttpRequest, ReadRequestError, read_request_classified, write_cors_preflight, write_error, write_read_error};
use super::ollama::write_ollama_error;
use std::collections::VecDeque;
use std::io::ErrorKind;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

/// Dedicated workers for reading HTTP requests and serving cheap/control/admin endpoints.
pub const CONTROL_WORKERS: usize = 8;
/// Short bounded TCP connection queue between blocking `accept()` and control/ingress workers.
pub const DEFAULT_INGRESS_QUEUE: usize = 32;
/// Worker-sizing allowance when a model configures `max_queue_depth == 0` (unbounded scheduler).
pub const UNBOUNDED_QUEUE_WORKERS: usize = 64;
/// Safety ceiling on total OS threads spawned for the generation lane.
pub const MAX_GENERATION_WORKERS: usize = 512;

/// Execution lane assigned to an incoming HTTP request after header + body parsing.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Lane {
    /// Cheap status, telemetry, tokenizer, preflight, lifecycle, and error responses.
    Control,
    /// Long-running generation, embedding, or rerank requests that hold a worker until done.
    Generation,
}

/// Classify a single-model or multi-model router request into [`Lane::Control`] or [`Lane::Generation`].
pub fn classify_decoder_lane(method: &str, path: &str) -> Lane {
    match (method, path) {
        (
            "POST",
            "/v1/chat/completions"
            | "/chat/completions"
            | "/v1/completions"
            | "/completions"
            | "/completion"
            | "/v1/responses"
            | "/responses"
            | "/v1/messages"
            | "/messages"
            | "/v1/embeddings"
            | "/embeddings"
            | "/v1/rerank"
            | "/rerank"
            | "/api/chat"
            | "/api/generate"
            | "/api/embed"
            | "/api/embeddings",
        ) => Lane::Generation,
        _ => Lane::Control,
    }
}

/// Classify an encoder server request into [`Lane::Control`] or [`Lane::Generation`].
pub fn classify_encoder_lane(method: &str, path: &str) -> Lane {
    match (method, path) {
        ("POST", "/v1/embeddings" | "/embeddings" | "/api/embed") => Lane::Generation,
        _ => Lane::Control,
    }
}

/// Computed thread-pool and bounded-queue sizing for a server's dual-lane ingress.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IngressSizing {
    /// Threads reading HTTP requests and handling cheap/control/admin endpoints.
    pub control_workers: usize,
    /// Short bounded TCP connection queue feeding `control_workers`.
    pub ingress_queue_cap: usize,
    /// Worker threads executing generation / embedding / rerank requests.
    pub generation_workers: usize,
    /// Maximum in-flight (busy + queued) requests accepted by the generation lane before `429`.
    pub generation_max_in_flight: usize,
}

impl IngressSizing {
    /// Size a single-model server: `slots + max_queue_depth` generation workers (unbounded
    /// `max_queue_depth == 0` uses [`UNBOUNDED_QUEUE_WORKERS`]), no 32-worker cap.
    pub fn for_single_model(slots: usize, max_queue_depth: usize) -> Self {
        let q = if max_queue_depth == 0 {
            UNBOUNDED_QUEUE_WORKERS
        } else {
            max_queue_depth
        };
        let generation_workers = slots.max(1).saturating_add(q).clamp(1, MAX_GENERATION_WORKERS);
        IngressSizing {
            control_workers: CONTROL_WORKERS,
            ingress_queue_cap: DEFAULT_INGRESS_QUEUE,
            generation_workers,
            generation_max_in_flight: generation_workers,
        }
    }

    /// Size a multi-model router: sum `(slots + max_queue_depth)` across all configured models.
    pub fn for_router(models: impl IntoIterator<Item = (usize, usize)>) -> Self {
        let mut total = 0usize;
        for (slots, max_queue_depth) in models {
            let q = if max_queue_depth == 0 {
                UNBOUNDED_QUEUE_WORKERS
            } else {
                max_queue_depth
            };
            total = total.saturating_add(slots.max(1).saturating_add(q));
        }
        let generation_workers = total.clamp(1, MAX_GENERATION_WORKERS);
        IngressSizing {
            control_workers: CONTROL_WORKERS,
            ingress_queue_cap: DEFAULT_INGRESS_QUEUE,
            generation_workers,
            generation_max_in_flight: generation_workers,
        }
    }

    /// Size a bidirectional encoder server from its configured worker and connection bounds.
    pub fn for_encoder(http_workers: usize, max_queued_conns: usize) -> Self {
        let work_workers = http_workers.clamp(1, MAX_GENERATION_WORKERS);
        let control_workers = http_workers.clamp(1, CONTROL_WORKERS);
        IngressSizing {
            control_workers,
            ingress_queue_cap: max_queued_conns.max(1),
            generation_workers: work_workers,
            generation_max_in_flight: work_workers,
        }
    }
}

/// Convert a wildcard bind address (`0.0.0.0` / `::`) to loopback for self-connect wakeups.
pub fn wake_accept_addr(addr: SocketAddr) -> SocketAddr {
    if addr.ip().is_unspecified() {
        let lo = match addr.ip() {
            IpAddr::V4(_) => IpAddr::V4(Ipv4Addr::LOCALHOST),
            IpAddr::V6(_) => IpAddr::V6(Ipv6Addr::LOCALHOST),
        };
        SocketAddr::new(lo, addr.port())
    } else {
        addr
    }
}

/// Perform a short non-hanging self-connect to unblock a blocking `TcpListener::accept()`.
pub fn wake_listener(addr: SocketAddr) {
    let target = wake_accept_addr(addr);
    let _ = TcpStream::connect_timeout(&target, Duration::from_millis(250));
}

/// Write an endpoint-native `429 Too Many Requests` response (always carrying `Retry-After: 1`).
pub(crate) fn write_lane_full_429(stream: &mut TcpStream, path: &str, msg: &str) {
    let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
    match path {
        "/v1/messages" | "/messages" => write_anthropic_error(stream, 429, "rate_limit_error", msg),
        "/api/chat" | "/api/generate" | "/api/embed" | "/api/embeddings" => write_ollama_error(stream, 429, msg),
        _ => {
            let _ = write_error(stream, 429, "rate_limit_error", msg);
        }
    }
}

fn write_shutdown_503(stream: &mut TcpStream, path: &str) {
    let _ = stream.set_write_timeout(Some(Duration::from_millis(250)));
    let msg = "server is shutting down";
    match path {
        "/v1/messages" | "/messages" => write_anthropic_error(stream, 503, "server_error", msg),
        "/api/chat" | "/api/generate" | "/api/embed" | "/api/embeddings" => write_ollama_error(stream, 503, msg),
        _ => {
            let _ = write_error(stream, 503, "server_error", msg);
        }
    }
}

/// Bounded FIFO queue for raw accepted [`TcpStream`]s feeding the control/ingress worker pool.
pub(crate) struct ConnQueue {
    cap: usize,
    inner: Mutex<(VecDeque<TcpStream>, bool)>,
    cv: Condvar,
}

impl ConnQueue {
    pub(crate) fn new(cap: usize) -> Arc<Self> {
        Arc::new(ConnQueue {
            cap: cap.max(1),
            inner: Mutex::new((VecDeque::with_capacity(cap.min(64)), false)),
            cv: Condvar::new(),
        })
    }

    /// Enqueue `stream` if capacity permits; returns `Err(stream)` when full or closed.
    pub(crate) fn try_push(&self, stream: TcpStream) -> std::result::Result<(), TcpStream> {
        let Ok(mut g) = self.inner.lock() else {
            return Err(stream);
        };
        if g.1 || g.0.len() >= self.cap {
            return Err(stream);
        }
        g.0.push_back(stream);
        self.cv.notify_one();
        Ok(())
    }

    /// Block until a connection arrives or the queue is closed.
    pub(crate) fn pop(&self) -> Option<TcpStream> {
        let mut g = self.inner.lock().ok()?;
        loop {
            if g.1 {
                return None;
            }
            if let Some(s) = g.0.pop_front() {
                return Some(s);
            }
            g = self.cv.wait(g).ok()?;
        }
    }

    /// Discard queued sockets and wake all control workers so they exit promptly.
    pub(crate) fn close(&self) {
        if let Ok(mut g) = self.inner.lock() {
            g.1 = true;
            g.0.clear();
            self.cv.notify_all();
        }
    }
}

struct WorkQueueInner<T> {
    items: VecDeque<T>,
    busy: usize,
    closed: bool,
}

/// Bounded in-flight work queue for generation / embedding workers (`busy + queued <= max_in_flight`).
pub(crate) struct WorkQueue<T> {
    max_in_flight: usize,
    inner: Mutex<WorkQueueInner<T>>,
    cv: Condvar,
}

/// RAII permit held by a worker while serving one request; decrements `busy` on drop.
pub(crate) struct WorkPermit<'a, T> {
    q: &'a WorkQueue<T>,
}

impl<T> Drop for WorkPermit<'_, T> {
    fn drop(&mut self) {
        if let Ok(mut g) = self.q.inner.lock() {
            g.busy = g.busy.saturating_sub(1);
        }
    }
}

impl<T> WorkQueue<T> {
    pub(crate) fn new(max_in_flight: usize) -> Arc<Self> {
        let cap = max_in_flight.max(1);
        Arc::new(WorkQueue {
            max_in_flight: cap,
            inner: Mutex::new(WorkQueueInner {
                items: VecDeque::with_capacity(cap.min(64)),
                busy: 0,
                closed: false,
            }),
            cv: Condvar::new(),
        })
    }

    /// Enqueue `item` iff `busy + queued < max_in_flight` and not closed.
    pub(crate) fn try_push(&self, item: T) -> std::result::Result<(), T> {
        let Ok(mut g) = self.inner.lock() else {
            return Err(item);
        };
        if g.closed || g.busy.saturating_add(g.items.len()) >= self.max_in_flight {
            return Err(item);
        }
        g.items.push_back(item);
        self.cv.notify_one();
        Ok(())
    }

    /// Block until a job arrives or the queue closes; atomically transfers the count to `busy`.
    pub(crate) fn pop(&self) -> Option<(T, WorkPermit<'_, T>)> {
        let mut g = self.inner.lock().ok()?;
        loop {
            if g.closed {
                return None;
            }
            if let Some(item) = g.items.pop_front() {
                g.busy += 1;
                return Some((item, WorkPermit { q: self }));
            }
            g = self.cv.wait(g).ok()?;
        }
    }

    /// Discard unstarted jobs and wake all idle workers so they exit promptly.
    pub(crate) fn close(&self) {
        if let Ok(mut g) = self.inner.lock() {
            g.closed = true;
            g.items.clear();
            self.cv.notify_all();
        }
    }
}

/// Static parameters for [`spawn_dual_lane`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct IngressSpec {
    pub sizing: IngressSizing,
    pub write_timeout: Duration,
    /// `(status_code, error_type, message)` written when the raw TCP ingress queue overflows.
    pub ingress_full_error: (u16, &'static str, &'static str),
}

/// Server-specific hooks invoked by the shared dual-lane ingress workers.
pub(crate) trait IngressHandler: Send + Sync {
    fn is_shutdown(&self) -> bool;
    fn read_timeout(&self) -> Duration;
    fn check_auth(&self, req: &HttpRequest) -> bool;
    fn unauth_message(&self) -> &'static str {
        "invalid or missing Bearer API key"
    }
    fn classify(&self, method: &str, path: &str) -> Lane;
    fn handle_control(&self, stream: &mut TcpStream, req: HttpRequest);
    fn handle_generation(&self, stream: &mut TcpStream, req: HttpRequest);
    fn on_generation_full(&self, stream: &mut TcpStream, req: &HttpRequest) {
        write_lane_full_429(stream, &req.path, "server generation queue is full");
    }
}

/// Shutdown handle for closing both ingress and generation queues.
#[derive(Clone)]
pub(crate) struct IngressQueues {
    ingress_q: Arc<ConnQueue>,
    work_q: Arc<WorkQueue<(TcpStream, HttpRequest)>>,
}

impl IngressQueues {
    pub(crate) fn close(&self) {
        self.ingress_q.close();
        self.work_q.close();
    }
}

/// Spawn the blocking `accept()` thread, the control/ingress worker pool, and the generation
/// worker pool inside `scope`.
pub(crate) fn spawn_dual_lane<'scope, 'env, H: IngressHandler + 'env>(
    scope: &'scope std::thread::Scope<'scope, 'env>,
    listener: TcpListener,
    spec: IngressSpec,
    handler: &'env H,
) -> IngressQueues {
    let ingress_q = ConnQueue::new(spec.sizing.ingress_queue_cap);
    let work_q = WorkQueue::<(TcpStream, HttpRequest)>::new(spec.sizing.generation_max_in_flight);

    for _ in 0..spec.sizing.generation_workers {
        let wq = Arc::clone(&work_q);
        scope.spawn(move || {
            while let Some(((mut stream, req), _permit)) = wq.pop() {
                handler.handle_generation(&mut stream, req);
            }
        });
    }

    for _ in 0..spec.sizing.control_workers {
        let iq = Arc::clone(&ingress_q);
        let wq = Arc::clone(&work_q);
        scope.spawn(move || {
            while let Some(stream) = iq.pop() {
                dispatch_ingress_connection(stream, &wq, handler);
            }
        });
    }

    let iq_accept = Arc::clone(&ingress_q);
    let wq_accept = Arc::clone(&work_q);
    let _ = listener.set_nonblocking(false);
    scope.spawn(move || {
        while !handler.is_shutdown() {
            match listener.accept() {
                Ok((stream, _)) => {
                    if handler.is_shutdown() {
                        break;
                    }
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_nodelay(true);
                    let _ = stream.set_write_timeout(Some(spec.write_timeout));
                    if let Err(mut full_stream) = iq_accept.try_push(stream)
                        && !handler.is_shutdown()
                    {
                        let (code, kind, msg) = spec.ingress_full_error;
                        let _ = full_stream.set_write_timeout(Some(Duration::from_millis(250)));
                        let _ = write_error(&mut full_stream, code, kind, msg);
                    }
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(_) => {
                    if handler.is_shutdown() {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(25));
                }
            }
        }
        iq_accept.close();
        wq_accept.close();
    });

    IngressQueues { ingress_q, work_q }
}

fn dispatch_ingress_connection<H: IngressHandler>(
    mut stream: TcpStream,
    work_q: &Arc<WorkQueue<(TcpStream, HttpRequest)>>,
    handler: &H,
) {
    let req = match read_request_classified(&stream, handler.read_timeout(), || handler.is_shutdown()) {
        Ok(Some(r)) => r,
        Ok(None) | Err(ReadRequestError::Aborted) => return,
        Err(err) => {
            write_read_error(&mut stream, &err);
            return;
        }
    };

    if req.method == "OPTIONS" {
        let _ = write_cors_preflight(&mut stream);
        return;
    }
    if !handler.check_auth(&req) {
        let _ = write_error(&mut stream, 401, "authentication_error", handler.unauth_message());
        return;
    }

    match handler.classify(&req.method, &req.path) {
        Lane::Control => handler.handle_control(&mut stream, req),
        Lane::Generation => {
            if let Err((mut back, req)) = work_q.try_push((stream, req)) {
                if handler.is_shutdown() {
                    write_shutdown_503(&mut back, &req.path);
                } else {
                    handler.on_generation_full(&mut back, &req);
                }
            }
        }
    }
}
