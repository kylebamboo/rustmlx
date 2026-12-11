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

#[cfg(test)]
mod tests {
    use super::super::SUBMIT_DISPATCHES;
    use super::{ON, PoisonError, Relaxed, take};
    use crate::alloc::fault;
    use crate::{Array, Device, EvalOptions, eval_with};

    /// Review finding: a command buffer waited for in `InFlight`'s drop (an error unwinding
    /// with buffers in flight) got no record. An allocation fails after the first command
    /// buffer was committed: the eval fails, and that buffer is still recorded.
    #[test]
    fn buffers_waited_for_while_unwinding_are_recorded() {
        let _serial = fault::GPU_COUNTERS.lock().unwrap_or_else(PoisonError::into_inner);
        let n = 1 << 12;
        let one = Array::from_slice(&vec![1.0f32; n], &[n], Device::Gpu).unwrap();
        let mut x = Array::from_slice(&vec![0.0f32; n], &[n], Device::Gpu).unwrap();
        for _ in 0..SUBMIT_DISPATCHES + 20 {
            x = &x + &one;
        }
        fault::fail_after(SUBMIT_DISPATCHES + 8); // one output per add
        ON.store(true, Relaxed);
        let _ = take();
        let r = eval_with(&[&x], EvalOptions { fuse: false });
        ON.store(false, Relaxed);
        fault::clear();
        let (_, bufs) = take();
        assert!(r.is_err(), "the injected failure fails the eval");
        // other tests' evaluations may add records while it is on; this one's is the full buffer
        let b = bufs.iter().find(|b| b.dispatches == SUBMIT_DISPATCHES);
        let b = b.unwrap_or_else(|| panic!("no record of the committed buffer: {bufs:?}"));
        assert!(b.committed <= b.wait_start && b.wait_start <= b.wait_end && b.times.gpu_end <= b.wait_end, "{b:?}");
    }
}
