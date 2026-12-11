//! Host/GPU timeline of evaluations (diagnostics; `alloc::set_timeline`). When on, eval records
//! host-clock marks at its phase boundaries and, for every command buffer, when the host
//! committed it, when the host began and finished waiting for it, and the driver's and the
//! GPU's timestamps, all on one clock (`metal::sys::host_time`). Recording never changes the
//! schedule: it only reads clocks.

use kernels::metal::sys::host_time;
use kernels::metal::{CommandBuffer, CommandBufferTimes};
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex, PoisonError};

pub(crate) static ON: AtomicBool = AtomicBool::new(false);
static MARKS: Mutex<Vec<(&'static str, f64)>> = Mutex::new(Vec::new());
static BUFFERS: Mutex<Vec<CbRecord>> = Mutex::new(Vec::new());

/// One command buffer of an eval, host times in seconds (`host_time`'s clock).
#[derive(Copy, Clone, Debug, Default)]
pub struct CbRecord {
    /// dispatches encoded into it
    pub dispatches: usize,
    /// host: `commit` returned
    pub committed: f64,
    /// host: began / finished waiting for it (the finish is after its completion)
    pub wait_start: f64,
    pub wait_end: f64,
    /// driver scheduling and GPU execution (`CommandBuffer::timestamps`)
    pub times: CommandBufferTimes,
}

pub(super) fn on() -> bool {
    ON.load(Relaxed)
}

/// Record a host mark (when on).
pub(crate) fn mark(tag: &'static str) {
    if on() {
        MARKS.lock().unwrap_or_else(PoisonError::into_inner).push((tag, host_time()));
    }
}

/// A just-committed command buffer's record (`committed` now), or `None` when off.
pub(super) fn committed(dispatches: usize) -> Option<CbRecord> {
    on().then(|| CbRecord { dispatches, committed: host_time(), ..CbRecord::default() })
}

/// Wait for `cb` with `wait`, completing and storing `rec` (if any) around it.
pub(super) fn waited<T>(rec: Option<CbRecord>, cb: &CommandBuffer, wait: impl FnOnce() -> T) -> T {
    let Some(mut rec) = rec else { return wait() };
    rec.wait_start = host_time();
    let r = wait();
    rec.wait_end = host_time();
    rec.times = cb.timestamps();
    BUFFERS.lock().unwrap_or_else(PoisonError::into_inner).push(rec);
    r
}

/// Take the marks and command-buffer records collected so far.
pub(crate) fn take() -> (Vec<(&'static str, f64)>, Vec<CbRecord>) {
    let marks = std::mem::take(&mut *MARKS.lock().unwrap_or_else(PoisonError::into_inner));
    let bufs = std::mem::take(&mut *BUFFERS.lock().unwrap_or_else(PoisonError::into_inner));
    (marks, bufs)
}
