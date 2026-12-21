//! Multi-model router state, explicit lifecycle management, memory-budget accounting, and
//! HTTP model resolution for Option A (single shared GPU coordinator loop).

use super::engine::SharedScheduler;
use super::slots::usable_memory;
use super::watcher::DisconnectWatcher;
use crate::nn::LlamaModel;
use crate::tokenizer::Tokenizer;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock, mpsc};
use std::time::{Duration, Instant};

const ACTIVATION_RESERVE: u64 = 4 << 30;
const LOAD_WAIT_TIMEOUT: Duration = Duration::from_secs(300);
/// How often a loader waiting for its attach re-checks shutdown and coordinator liveness.
const ATTACH_POLL: Duration = Duration::from_millis(100);

mod entry;
mod handle;
mod http_api;
pub use entry::ModelEntryConfig;
pub use handle::ModelHandle;

/// Why a model entered [`ModelState::Draining`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DrainReason {
    Evict,
    ExplicitUnload,
    Shutdown,
}

/// Explicit per-model lifecycle state machine.
#[derive(Clone, Debug)]
pub enum ModelState {
    Unloaded,
    Loading { started_at: Instant },
    Ready,
    Draining { reason: DrainReason },
    Unhealthy { reason: String, since: Instant },
}

impl ModelState {
    pub fn as_str(&self) -> &'static str {
        match self {
            ModelState::Unloaded => "unloaded",
            ModelState::Loading { .. } => "loading",
            ModelState::Ready => "ready",
            ModelState::Draining { .. } => "draining",
            ModelState::Unhealthy { .. } => "unhealthy",
        }
    }

    pub fn is_healthy(&self) -> bool {
        matches!(self, ModelState::Ready)
    }

    pub fn unhealthy_reason(&self) -> Option<&str> {
        match self {
            ModelState::Unhealthy { reason, .. } => Some(reason.as_str()),
            _ => None,
        }
    }
}

/// Server-wide router configuration.
#[derive(Clone, Debug)]
pub struct RouterConfig {
    pub host: String,
    pub port: u16,
    pub api_key: Option<String>,
    pub metrics: bool,
    /// Total unified memory budget for resident + loading models (`None` = auto from `usable_memory`).
    pub memory_budget_bytes: Option<u64>,
    pub default_model: Option<String>,
    /// Require explicit `POST /models/load` when `false` (default).
    pub auto_load: bool,
    /// Single-model compatibility mode: unknown/missing `"model"` falls back to the sole model.
    pub single_model_compat: bool,
}

impl Default for RouterConfig {
    fn default() -> Self {
        RouterConfig {
            host: "127.0.0.1".into(),
            port: 8080,
            api_key: None,
            metrics: false,
            memory_budget_bytes: None,
            default_model: None,
            auto_load: false,
            single_model_compat: false,
        }
    }
}

impl RouterConfig {
    pub fn resolved_memory_budget(&self) -> u64 {
        if let Some(b) = self.memory_budget_bytes {
            return b;
        }
        let info = crate::device_info().ok();
        let working_set = info.as_ref().map(|i| i.recommended_working_set);
        let physical = info
            .as_ref()
            .and_then(|i| i.physical_memory)
            .or_else(kernels::metal::sys::physical_memory);
        usable_memory(physical, working_set)
            .map_or(u64::MAX / 2, |u| u.saturating_sub(ACTIVATION_RESERVE))
    }
}

/// Live handles for a loaded (`Ready` or `Draining`) model.
#[derive(Clone)]
pub struct LoadedHandle {
    pub sched: Arc<SharedScheduler>,
    pub tok: Arc<Tokenizer>,
}

/// Pre-loaded in-memory model bundle passed to [`Router::serve_preloaded`] or attached by the loader.
pub struct PreloadedModel {
    pub cfg: ModelEntryConfig,
    pub model: LlamaModel,
    pub draft: Option<LlamaModel>,
    pub tok: Tokenizer,
}

/// Control commands delivered from HTTP/loader threads to the single GPU coordinator loop.
pub(super) enum ControlCmd {
    AttachLoaded {
        alias: String,
        bundle: Box<LoadedBundle>,
        /// The load's attach ticket ([`ModelHandle::try_set_ready`]).
        ticket: u64,
        reply: mpsc::Sender<std::result::Result<(), String>>,
    },
    StartDrain {
        alias: String,
        reason: DrainReason,
    },
}

/// Owned model + tokenizer + scheduler created by the loader, ready for coordinator attachment.
pub(super) struct LoadedBundle {
    pub(super) model: LlamaModel,
    pub(super) draft: Option<LlamaModel>,
    pub(super) tok: Arc<Tokenizer>,
    pub(super) sched: Arc<SharedScheduler>,
    pub(super) memory_bytes: u64,
    pub(super) norm_fixes: Vec<(usize, crate::Array)>,
}

/// Optional test-only fault hook invoked before stepping `alias` on the coordinator thread.
pub type StepHook = Arc<dyn Fn(&str) + Send + Sync>;

/// Server-wide multi-model router shared across HTTP workers, loader, and GPU coordinator.
pub struct Router {
    pub cfg: RouterConfig,
    pub memory_budget_bytes: u64,
    watcher: Option<Arc<DisconnectWatcher>>,
    next_req_id: AtomicU64,
    shutdown: AtomicBool,
    models: RwLock<Vec<Arc<ModelHandle>>>,
    /// Shared wakeup signaled whenever any model enqueues work or a control command arrives.
    wake_mu: Mutex<u64>,
    wake_cv: Condvar,
    ctrl: Mutex<VecDeque<ControlCmd>>,
    /// Serializes load/evict admission checks so concurrent `/models/load` calls cannot oversubscribe RAM.
    admission_lock: Mutex<()>,
    step_hook: RwLock<Option<StepHook>>,
    /// Set when the coordinator loop has returned; loaders stop waiting for an attach.
    coordinator_stopped: AtomicBool,
    /// How long a load waits for the coordinator to attach it (tests shorten it).
    attach_timeout_ms: AtomicU64,
    /// Whole-request HTTP read deadline in milliseconds (defaults to `DEFAULT_REQUEST_READ_TIMEOUT`).
    request_read_timeout_ms: AtomicU64,
}

/// Refuse two entries with one alias: requests select a model by alias, so the second would be
/// unreachable (and both would attach to the first entry's slot).
pub(crate) fn check_unique_aliases(entries: &[ModelEntryConfig]) -> crate::Result<()> {
    let mut seen = std::collections::HashSet::new();
    for e in entries {
        if !seen.insert(e.alias.as_str()) {
            return Err(crate::Error::InvalidArgument(format!(
                "duplicate model alias {:?}: give each model a distinct alias (-m ALIAS=PATH)",
                e.alias
            )));
        }
    }
    Ok(())
}

impl Router {
    pub fn new(cfg: RouterConfig, entries: Vec<ModelEntryConfig>) -> Arc<Self> {
        let memory_budget_bytes = cfg.resolved_memory_budget();
        let handles: Vec<Arc<ModelHandle>> = entries.into_iter().map(ModelHandle::new).collect();
        Arc::new(Router {
            cfg,
            memory_budget_bytes,
            watcher: DisconnectWatcher::new(),
            next_req_id: AtomicU64::new(1),
            shutdown: AtomicBool::new(false),
            models: RwLock::new(handles),
            wake_mu: Mutex::new(0),
            wake_cv: Condvar::new(),
            ctrl: Mutex::new(VecDeque::new()),
            admission_lock: Mutex::new(()),
            step_hook: RwLock::new(None),
            coordinator_stopped: AtomicBool::new(false),
            attach_timeout_ms: AtomicU64::new(u64::try_from(LOAD_WAIT_TIMEOUT.as_millis()).unwrap_or(u64::MAX)),
            request_read_timeout_ms: AtomicU64::new(
                u64::try_from(super::http::DEFAULT_REQUEST_READ_TIMEOUT.as_millis()).unwrap_or(30_000),
            ),
        })
    }

    /// Install a test/diagnostic hook called inside the coordinator's isolated step for each model.
    #[doc(hidden)]
    pub fn set_step_hook(&self, hook: StepHook) {
        if let Ok(mut g) = self.step_hook.write() {
            *g = Some(hook);
        }
    }

    /// Override how long a load waits for the coordinator to attach it (tests).
    #[doc(hidden)]
    pub fn set_attach_timeout(&self, timeout: Duration) {
        let ms = u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX);
        self.attach_timeout_ms.store(ms, Ordering::Relaxed);
    }

    /// Override the whole-request HTTP read deadline (headers + body).
    #[doc(hidden)]
    pub fn set_request_read_timeout(&self, timeout: Duration) {
        let ms = u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX);
        self.request_read_timeout_ms.store(ms, Ordering::Relaxed);
    }

    pub(super) fn request_read_timeout(&self) -> Duration {
        Duration::from_millis(self.request_read_timeout_ms.load(Ordering::Relaxed))
    }

    pub(super) fn mark_coordinator_stopped(&self) {
        self.coordinator_stopped.store(true, Ordering::Release);
    }

    pub(super) fn run_step_hook(&self, alias: &str) {
        let hook = self.step_hook.read().ok().and_then(|g| g.clone());
        if let Some(h) = hook {
            h(alias);
        }
    }

    pub(crate) fn watcher(&self) -> Option<Arc<DisconnectWatcher>> {
        self.watcher.clone()
    }

    pub fn alloc_req_id(&self) -> u64 {
        self.next_req_id.fetch_add(1, Ordering::Relaxed)
    }

    pub fn is_shutdown(&self) -> bool {
        self.shutdown.load(Ordering::Acquire)
    }

    pub fn wake_coordinator(&self) {
        if let Ok(mut seq) = self.wake_mu.lock() {
            *seq = seq.wrapping_add(1);
            self.wake_cv.notify_all();
        }
    }

    pub(super) fn wait_for_wake(&self, last_seq: &mut u64, timeout: Duration) {
        if let Ok(mut seq) = self.wake_mu.lock() {
            if *seq == *last_seq && !self.is_shutdown() {
                if let Ok((ng, _)) = self.wake_cv.wait_timeout(seq, timeout) {
                    seq = ng;
                } else {
                    return;
                }
            }
            *last_seq = *seq;
        }
    }

    pub(super) fn wake_hook(self: &Arc<Self>) -> Arc<dyn Fn() + Send + Sync> {
        let r = Arc::clone(self);
        Arc::new(move || r.wake_coordinator())
    }

    pub(super) fn push_ctrl(&self, cmd: ControlCmd) {
        if let Ok(mut g) = self.ctrl.lock() {
            g.push_back(cmd);
        }
        self.wake_coordinator();
    }

    pub(super) fn drain_ctrl(&self) -> Vec<ControlCmd> {
        self.ctrl
            .lock()
            .map_or_else(|_| Vec::new(), |mut g| g.drain(..).collect())
    }

    pub fn handles(&self) -> Vec<Arc<ModelHandle>> {
        self.models.read().map_or_else(|_| Vec::new(), |g| g.clone())
    }

    pub fn get_handle(&self, alias: &str) -> Option<Arc<ModelHandle>> {
        self.models
            .read()
            .ok()?
            .iter()
            .find(|h| h.cfg.alias == alias)
            .cloned()
    }

    pub fn memory_used_bytes(&self) -> u64 {
        self.handles().iter().map(|h| h.reserved_bytes()).sum()
    }

    /// Signal server shutdown: fail queued jobs on every loaded model and wake the coordinator.
    pub fn signal_shutdown(&self) {
        self.shutdown.store(true, Ordering::Release);
        for h in self.handles() {
            if let Some(lh) = h.loaded() {
                lh.sched.signal_shutdown();
            }
            h.cv.notify_all();
        }
        self.wake_coordinator();
    }

    /// Resolve a requested `"model"` name to a registered [`ModelHandle`].
    pub fn resolve_model(&self, requested: Option<&str>) -> std::result::Result<Arc<ModelHandle>, (u16, &'static str, String)> {
        let handles = self.handles();
        if handles.is_empty() {
            return Err((503, "server_error", "no models are configured on this router".into()));
        }
        let req_name = requested.map(str::trim).filter(|s| !s.is_empty());
        if let Some(name) = req_name {
            if let Some(h) = handles.iter().find(|h| h.cfg.alias == name) {
                return Ok(Arc::clone(h));
            }
            if self.cfg.single_model_compat && handles.len() == 1 {
                return Ok(Arc::clone(&handles[0]));
            }
            return Err((404, "model_not_found", format!("unknown model {name:?}")));
        }
        if let Some(def) = self.cfg.default_model.as_deref()
            && let Some(h) = handles.iter().find(|h| h.cfg.alias == def)
        {
            return Ok(Arc::clone(h));
        }
        if handles.len() == 1 {
            return Ok(Arc::clone(&handles[0]));
        }
        Err((400, "invalid_request_error", "missing \"model\" field".into()))
    }

    /// Acquire a `Ready` [`LoadedHandle`] for `handle`, honoring explicit-load vs `auto_load`.
    pub fn acquire_ready(
        self: &Arc<Self>,
        handle: &Arc<ModelHandle>,
    ) -> std::result::Result<LoadedHandle, (u16, &'static str, String)> {
        if self.is_shutdown() {
            return Err((503, "server_error", "server is shutting down".into()));
        }
        let auto_load = handle.cfg.auto_load.unwrap_or(self.cfg.auto_load);
        let state = handle.state();
        match state {
            ModelState::Ready => {
                handle.touch_active();
                handle.loaded().ok_or_else(|| {
                    (503, "server_error", format!("model {:?} is not ready", handle.alias()))
                })
            }
            ModelState::Unloaded => {
                if !auto_load {
                    return Err((
                        503,
                        "model_not_loaded",
                        format!("model {:?} is not loaded; call POST /models/load", handle.alias()),
                    ));
                }
                self.load_model(handle.alias())?;
                handle.touch_active();
                handle.loaded().ok_or_else(|| {
                    (503, "server_error", format!("model {:?} failed to become ready", handle.alias()))
                })
            }
            ModelState::Loading { .. } => {
                let deadline = Instant::now() + LOAD_WAIT_TIMEOUT;
                let Ok(mut g) = handle.lifecycle.lock() else {
                    return Err((500, "server_error", "model lifecycle lock poisoned".into()));
                };
                while matches!(g.state, ModelState::Loading { .. }) && !self.is_shutdown() {
                    let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                        return Err((503, "server_error", format!("timed out waiting for model {:?} to load", handle.alias())));
                    };
                    let Ok((ng, _)) = handle.cv.wait_timeout(g, rem) else {
                        return Err((500, "server_error", "model lifecycle condvar poisoned".into()));
                    };
                    g = ng;
                }
                if matches!(g.state, ModelState::Ready)
                    && let Some(lh) = g.loaded.clone()
                {
                    handle.touch_active();
                    return Ok(lh);
                }
                Err((503, "server_error", format!("model {:?} is {}", handle.alias(), g.state.as_str())))
            }
            ModelState::Draining { .. } => Err((
                503,
                "server_error",
                format!("model {:?} is draining/unloading", handle.alias()),
            )),
            ModelState::Unhealthy { reason, .. } => Err((
                503,
                "server_error",
                format!("model {:?} is unhealthy: {reason}", handle.alias()),
            )),
        }
    }

    /// Explicitly load `alias` into memory, enforcing `memory_budget_bytes` with LRU eviction of
    /// unpinned models and refusing any load that cannot fit before allocating weights.
    pub fn load_model(self: &Arc<Self>, alias: &str) -> std::result::Result<u64, (u16, &'static str, String)> {
        let Some(target) = self.get_handle(alias) else {
            return Err((404, "model_not_found", format!("unknown model {alias:?}")));
        };
        let _guard = self
            .admission_lock
            .lock()
            .map_err(|_| (500u16, "server_error", "router admission lock poisoned".into()))?;

        match target.state() {
            ModelState::Ready => return Ok(target.memory_bytes()),
            ModelState::Loading { .. } => {
                drop(_guard);
                let _ = self.acquire_ready(&target)?;
                return Ok(target.memory_bytes());
            }
            ModelState::Draining { .. } => {
                if !target.wait_until_unloaded(Duration::from_secs(30)) {
                    return Err((503, "server_error", format!("model {alias:?} did not finish draining")));
                }
            }
            ModelState::Unhealthy { .. } => {
                // Reset unhealthy -> unloaded before attempting a fresh load.
                target.set_unloaded();
            }
            ModelState::Unloaded => {}
        }

        // 1. Pre-load header-only memory estimation (never maps/allocates weights).
        let needed = super::loader::estimate_model_bytes(&target.cfg)
            .map_err(|e| (400u16, "invalid_request_error", format!("estimate model {alias:?}: {e}")))?;
        if needed > self.memory_budget_bytes {
            return Err((
                507,
                "insufficient_memory",
                format!(
                    "model {alias:?} requires {:.2} GiB, exceeding router memory budget {:.2} GiB",
                    needed as f64 / (1u64 << 30) as f64,
                    self.memory_budget_bytes as f64 / (1u64 << 30) as f64,
                ),
            ));
        }

        // 2. Check if eviction of unpinned LRU models is required and sufficient.
        let mut used = self.memory_used_bytes();
        if used.saturating_add(needed) > self.memory_budget_bytes {
            let mut candidates: Vec<Arc<ModelHandle>> = self
                .handles()
                .into_iter()
                .filter(|h| {
                    // An in-memory model (no path) could never be loaded again: never evict it.
                    h.alias() != alias
                        && !h.cfg.pinned
                        && h.cfg.path.is_some()
                        && matches!(h.state(), ModelState::Ready)
                })
                .collect();
            // Prefer idle models first, then least recently active.
            candidates.sort_by_key(|h| {
                let busy = h
                    .loaded()
                    .is_some_and(|lh| lh.sched.slot_snapshots().iter().any(|s| s.is_processing));
                (busy, h.last_active_ms())
            });
            let mut to_evict = Vec::new();
            let mut projected = used;
            for cand in candidates {
                if projected.saturating_add(needed) <= self.memory_budget_bytes {
                    break;
                }
                projected = projected.saturating_sub(cand.reserved_bytes());
                to_evict.push(cand);
            }
            if projected.saturating_add(needed) > self.memory_budget_bytes {
                return Err((
                    507,
                    "insufficient_memory",
                    format!(
                        "cannot fit model {alias:?} ({:.2} GiB) within budget {:.2} GiB even after evicting all unpinned models",
                        needed as f64 / (1u64 << 30) as f64,
                        self.memory_budget_bytes as f64 / (1u64 << 30) as f64,
                    ),
                ));
            }
            for victim in to_evict {
                self.unload_model_inner(&victim, DrainReason::Evict)?;
            }
            used = self.memory_used_bytes();
            if used.saturating_add(needed) > self.memory_budget_bytes {
                return Err((
                    507,
                    "insufficient_memory",
                    format!("insufficient memory after eviction for model {alias:?}"),
                ));
            }
        }

        // 3. Reserve budget and transition Unloaded -> Loading.
        let ticket = target.begin_loading(needed);
        drop(_guard);

        // 4. Load model off the GPU coordinator thread, then hand off for EngineState attachment.
        let wake = self.wake_hook();
        let bundle = match super::loader::load_model_bundle(&target.cfg, self.cfg.api_key.clone(), self.cfg.metrics, wake) {
            Ok(b) => b,
            Err(e) => {
                target.cancel_attach(ticket, format!("load failed: {e}"));
                return Err((500, "server_error", format!("failed to load model {alias:?}: {e}")));
            }
        };
        let actual_bytes = bundle.memory_bytes;
        let (tx, rx) = mpsc::channel();
        self.push_ctrl(ControlCmd::AttachLoaded {
            alias: alias.to_string(),
            bundle: Box::new(bundle),
            ticket,
            reply: tx,
        });
        self.await_attach(&target, ticket, &rx).map(|()| actual_bytes)
    }

    /// Wait for the coordinator to attach the load holding `ticket`, giving up on shutdown, when
    /// the coordinator has stopped, or after the attach timeout. Giving up cancels the ticket, so
    /// a late attach is refused (its weights dropped) instead of overriding `Unhealthy`.
    fn await_attach(
        &self,
        target: &ModelHandle,
        ticket: u64,
        rx: &mpsc::Receiver<std::result::Result<(), String>>,
    ) -> std::result::Result<(), (u16, &'static str, String)> {
        let alias = target.alias();
        let deadline = Instant::now() + Duration::from_millis(self.attach_timeout_ms.load(Ordering::Relaxed));
        loop {
            let give_up = match rx.recv_timeout(ATTACH_POLL) {
                Ok(Ok(())) => return Ok(()),
                Ok(Err(msg)) => {
                    target.cancel_attach(ticket, msg.clone());
                    return Err((500, "server_error", msg));
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => Some("the coordinator dropped the attach"),
                Err(mpsc::RecvTimeoutError::Timeout) if self.is_shutdown() => Some("server is shutting down"),
                Err(mpsc::RecvTimeoutError::Timeout) if self.coordinator_stopped.load(Ordering::Acquire) => {
                    Some("the coordinator has stopped")
                }
                Err(mpsc::RecvTimeoutError::Timeout) if Instant::now() >= deadline => Some("coordinator attach timed out"),
                Err(mpsc::RecvTimeoutError::Timeout) => None,
            };
            if let Some(why) = give_up {
                // `false`: the attach won the race and the model is Ready after all.
                if !target.cancel_attach(ticket, why.into()) && !self.is_shutdown() {
                    return Ok(());
                }
                return Err((503, "server_error", format!("model {alias:?} was not attached: {why}")));
            }
        }
    }

    /// Explicitly unload `alias`: drain active slots first, then drop weights/KV and clear buffer pool.
    pub fn unload_model(self: &Arc<Self>, alias: &str) -> std::result::Result<(), (u16, &'static str, String)> {
        let Some(target) = self.get_handle(alias) else {
            return Err((404, "model_not_found", format!("unknown model {alias:?}")));
        };
        self.unload_model_inner(&target, DrainReason::ExplicitUnload)
    }

    fn unload_model_inner(
        self: &Arc<Self>,
        target: &Arc<ModelHandle>,
        reason: DrainReason,
    ) -> std::result::Result<(), (u16, &'static str, String)> {
        match target.state() {
            ModelState::Unloaded => return Ok(()),
            ModelState::Unhealthy { .. } => {
                target.set_unloaded();
                return Ok(());
            }
            ModelState::Loading { .. } => {
                return Err((409, "conflict_error", format!("model {:?} is currently loading", target.alias())));
            }
            ModelState::Ready => {
                target.set_draining(reason);
                self.push_ctrl(ControlCmd::StartDrain {
                    alias: target.alias().to_string(),
                    reason,
                });
            }
            ModelState::Draining { .. } => {}
        }
        if target.wait_until_unloaded(LOAD_WAIT_TIMEOUT) {
            Ok(())
        } else {
            Err((503, "server_error", format!("timed out draining model {:?}", target.alias())))
        }
    }
}
