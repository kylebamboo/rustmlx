//! Single-thread Darwin `kqueue` peer-disconnect watcher (`metal::sys::Poller`).
//!
//! Monitors every in-flight HTTP connection's socket with `EVFILT_READ | EV_CLEAR` so client TCP
//! `FIN`/`RST` sets `job.cancelled = true` within `< 20 us` — aborting queued, prefilling, and
//! `stream: false` GPU jobs immediately instead of burning full `max_tokens`.

use kernels::metal::sys::{PollEvent, Poller};
use std::collections::{HashMap, VecDeque};
use std::net::TcpStream;
use std::os::fd::{AsRawFd, RawFd};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// Bounded FIFO connection queue feeding a fixed HTTP worker pool (replaces unbounded
/// thread-per-connection spawning while preserving `max_conns` backpressure).
pub(crate) struct ConnQueue {
    cap: usize,
    inner: Mutex<(VecDeque<TcpStream>, bool)>,
    cv: Condvar,
}

impl ConnQueue {
    pub(crate) fn new(cap: usize) -> Arc<Self> {
        Arc::new(ConnQueue {
            cap: cap.max(1),
            inner: Mutex::new((VecDeque::with_capacity(cap.min(256)), false)),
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

    /// Discard queued idle sockets and wake all worker threads so they exit promptly.
    pub(crate) fn close(&self) {
        if let Ok(mut g) = self.inner.lock() {
            g.1 = true;
            g.0.clear();
            self.cv.notify_all();
        }
    }
}

/// Shared handle to the `kqueue` disconnect watcher.
pub(crate) struct DisconnectWatcher {
    poller: Poller,
    next_token: AtomicUsize,
    entries: Mutex<HashMap<usize, Arc<AtomicBool>>>,
}

/// RAII guard that deregisters a connection's fd from `kqueue` when the request finishes.
pub(crate) struct DisconnectGuard {
    watcher: Arc<DisconnectWatcher>,
    fd: RawFd,
    token: usize,
}

impl Drop for DisconnectGuard {
    fn drop(&mut self) {
        if let Ok(mut map) = self.watcher.entries.lock() {
            map.remove(&self.token);
        }
        self.watcher.poller.deregister_read(self.fd);
    }
}

impl DisconnectWatcher {
    pub(crate) fn new() -> Option<Arc<Self>> {
        let poller = Poller::new().ok()?;
        Some(Arc::new(DisconnectWatcher {
            poller,
            next_token: AtomicUsize::new(1),
            entries: Mutex::new(HashMap::new()),
        }))
    }

    /// Register `stream` for immediate peer-EOF cancellation until the returned guard is dropped.
    pub(crate) fn watch(self: &Arc<Self>, stream: &TcpStream, cancelled: &Arc<AtomicBool>) -> Option<DisconnectGuard> {
        let fd = stream.as_raw_fd();
        let token = self.next_token.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut map) = self.entries.lock() {
            map.insert(token, Arc::clone(cancelled));
        } else {
            return None;
        }
        if self.poller.register_read(fd, token).is_err() {
            if let Ok(mut map) = self.entries.lock() {
                map.remove(&token);
            }
            return None;
        }
        Some(DisconnectGuard { watcher: Arc::clone(self), fd, token })
    }

    /// Run the `kqueue` event loop until `is_shutdown()` returns `true`.
    pub(crate) fn run_loop(&self, is_shutdown: impl Fn() -> bool) {
        let mut events: Vec<PollEvent> = Vec::with_capacity(64);
        while !is_shutdown() {
            let Ok(n) = self.poller.poll(&mut events, Some(25)) else {
                break;
            };
            if n == 0 {
                continue;
            }
            if let Ok(map) = self.entries.lock() {
                for ev in &events {
                    if (ev.eof || ev.error)
                        && let Some(flag) = map.get(&ev.token)
                    {
                        flag.store(true, Ordering::Release);
                    }
                }
            }
        }
    }
}
