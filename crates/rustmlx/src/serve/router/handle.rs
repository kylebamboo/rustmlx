//! [`ModelHandle`]: one model's lifecycle state, memory reservation and activity clock, shared
//! by HTTP workers, the loader and the GPU coordinator.

use super::{DrainReason, LoadedHandle, ModelEntryConfig, ModelState};
use crate::serve::metrics::ModelMetricsSnapshot;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

pub(super) struct LifecycleInner {
    pub(super) state: ModelState,
    pub(super) loaded: Option<LoadedHandle>,
    pub(super) reserved_bytes: u64,
    /// Bumped when a load starts and when its attach wait gives up; the coordinator attaches a
    /// bundle only while its load's ticket is still current ([`ModelHandle::try_set_ready`]).
    pub(super) attach_ticket: u64,
}

/// Per-model registry entry shared by HTTP workers, loader, and coordinator.
pub struct ModelHandle {
    pub cfg: ModelEntryConfig,
    pub(super) lifecycle: Mutex<LifecycleInner>,
    pub(super) cv: Condvar,
    last_active_ms: AtomicU64,
    pub(super) memory_bytes: AtomicU64,
    failures: AtomicU64,
    origin: Instant,
}

impl ModelHandle {
    pub(super) fn new(cfg: ModelEntryConfig) -> Arc<Self> {
        Arc::new(ModelHandle {
            cfg,
            lifecycle: Mutex::new(LifecycleInner {
                state: ModelState::Unloaded,
                loaded: None,
                reserved_bytes: 0,
                attach_ticket: 0,
            }),
            cv: Condvar::new(),
            last_active_ms: AtomicU64::new(0),
            memory_bytes: AtomicU64::new(0),
            failures: AtomicU64::new(0),
            origin: Instant::now(),
        })
    }

    pub fn alias(&self) -> &str {
        &self.cfg.alias
    }

    pub fn state(&self) -> ModelState {
        self.lifecycle
            .lock()
            .map_or(ModelState::Unloaded, |g| g.state.clone())
    }

    pub fn loaded(&self) -> Option<LoadedHandle> {
        self.lifecycle.lock().ok().and_then(|g| g.loaded.clone())
    }

    pub fn memory_bytes(&self) -> u64 {
        self.memory_bytes.load(Ordering::Relaxed)
    }

    pub fn reserved_bytes(&self) -> u64 {
        self.lifecycle.lock().map_or(0, |g| g.reserved_bytes)
    }

    pub fn last_active_ms(&self) -> u64 {
        self.last_active_ms.load(Ordering::Relaxed)
    }

    pub fn touch_active(&self) {
        let ms = u64::try_from(self.origin.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.last_active_ms.store(ms, Ordering::Relaxed);
    }

    pub(in crate::serve) fn set_ready(&self, handle: LoadedHandle, memory_bytes: u64) {
        if let Ok(mut g) = self.lifecycle.lock() {
            g.state = ModelState::Ready;
            g.loaded = Some(handle);
            g.reserved_bytes = memory_bytes;
        }
        self.memory_bytes.store(memory_bytes, Ordering::Relaxed);
        self.touch_active();
        self.cv.notify_all();
    }

    pub(in crate::serve) fn set_draining(&self, reason: DrainReason) -> bool {
        let changed = if let Ok(mut g) = self.lifecycle.lock() {
            if matches!(g.state, ModelState::Ready) {
                g.state = ModelState::Draining { reason };
                true
            } else {
                false
            }
        } else {
            false
        };
        if changed {
            self.cv.notify_all();
        }
        changed
    }

    pub(in crate::serve) fn set_unloaded(&self) {
        if let Ok(mut g) = self.lifecycle.lock() {
            g.state = ModelState::Unloaded;
            g.loaded = None;
            g.reserved_bytes = 0;
        }
        self.memory_bytes.store(0, Ordering::Relaxed);
        self.cv.notify_all();
    }

    pub(in crate::serve) fn set_unhealthy(&self, reason: String) {
        self.failures.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut g) = self.lifecycle.lock() {
            if let Some(lh) = g.loaded.as_ref() {
                lh.sched.metrics.inc_model_failure();
            }
            g.state = ModelState::Unhealthy { reason, since: Instant::now() };
            g.loaded = None;
            g.reserved_bytes = 0;
        }
        self.memory_bytes.store(0, Ordering::Relaxed);
        self.cv.notify_all();
    }

    pub fn wait_until_unloaded(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let Ok(mut g) = self.lifecycle.lock() else {
            return false;
        };
        while !matches!(g.state, ModelState::Unloaded | ModelState::Unhealthy { .. }) {
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                return false;
            };
            let Ok((ng, _)) = self.cv.wait_timeout(g, rem) else {
                return false;
            };
            g = ng;
        }
        true
    }

    pub fn metrics_snapshot(&self) -> (ModelState, u64, ModelMetricsSnapshot) {
        let state = self.state();
        let mem = self.memory_bytes();
        let snap = self
            .loaded()
            .map_or_else(ModelMetricsSnapshot::default, |lh| lh.sched.metrics.snapshot(&lh.sched));
        (state, mem, snap)
    }
}

impl ModelHandle {
    /// Start a load: `Loading`, reserve `bytes`, and return the attach ticket the coordinator must
    /// present to [`ModelHandle::try_set_ready`].
    pub(super) fn begin_loading(&self, bytes: u64) -> u64 {
        let ticket = if let Ok(mut g) = self.lifecycle.lock() {
            g.state = ModelState::Loading { started_at: Instant::now() };
            g.reserved_bytes = bytes;
            g.attach_ticket = g.attach_ticket.wrapping_add(1);
            g.attach_ticket
        } else {
            0
        };
        self.memory_bytes.store(bytes, Ordering::Relaxed);
        ticket
    }

    /// `Loading` -> `Ready`, but only for the load that holds `ticket` and only while it is still
    /// `Loading`: an attach that arrives after its loader gave up (timeout, shutdown) is refused,
    /// so it can neither override `Unhealthy` nor re-reserve released memory.
    pub(in crate::serve) fn try_set_ready(&self, ticket: u64, handle: LoadedHandle, memory_bytes: u64) -> bool {
        {
            let Ok(mut g) = self.lifecycle.lock() else {
                return false;
            };
            if g.attach_ticket != ticket || !matches!(g.state, ModelState::Loading { .. }) {
                return false;
            }
            g.state = ModelState::Ready;
            g.loaded = Some(handle);
            g.reserved_bytes = memory_bytes;
        }
        self.memory_bytes.store(memory_bytes, Ordering::Relaxed);
        self.touch_active();
        self.cv.notify_all();
        true
    }

    /// Give up on the load holding `ticket`: invalidate the ticket (a later attach is refused)
    /// and, if that load is still `Loading`, mark the model `Unhealthy` and release its memory.
    /// Returns `false` when the attach already won the race (the model is `Ready`).
    pub(super) fn cancel_attach(&self, ticket: u64, reason: String) -> bool {
        let still_loading = {
            let Ok(mut g) = self.lifecycle.lock() else {
                return true;
            };
            if g.attach_ticket == ticket && matches!(g.state, ModelState::Ready) {
                return false;
            }
            let ours = g.attach_ticket == ticket;
            if ours {
                g.attach_ticket = g.attach_ticket.wrapping_add(1);
            }
            ours && matches!(g.state, ModelState::Loading { .. })
        };
        if still_loading {
            self.set_unhealthy(reason);
        }
        true
    }
}
