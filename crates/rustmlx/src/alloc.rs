//! Buffer pool: page-granular size buckets over shared-storage Metal buffers.
//! Phase-1 policy: buffers return to the pool only after the command buffer that used
//! them has completed (eval keeps inputs alive until then).

use crate::context;
use kernels::metal::{Buffer, HostMem, PAGE_SIZE, Pod, ResourceOptions, Result};
use reference::dtype::Dtype;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicIsize, Ordering};
use std::sync::{Mutex, MutexGuard};

/// Upper bound on bytes kept in the free lists.
pub const MAX_CACHED_BYTES: usize = 1 << 30;

/// Free lists and their byte total, updated together under one lock so the cap check and
/// the accounting can never interleave with another thread's push, pop or clear. Each idle
/// buffer carries the time it was returned (`clock`), for least-recently-returned eviction.
struct Pool {
    lists: Option<HashMap<usize, VecDeque<(u64, Buffer)>>>,
    bytes: usize,
    clock: u64,
}

impl Pool {
    const fn new() -> Pool {
        Pool { lists: None, bytes: 0, clock: 0 }
    }

    /// The most recently returned idle buffer of exactly `size` bytes, if any.
    fn take(&mut self, size: usize) -> Option<Buffer> {
        let m = self.lists.as_mut()?;
        let (_, b) = m.get_mut(&size)?.pop_back()?;
        if m.get(&size).is_some_and(VecDeque::is_empty) {
            m.remove(&size);
        }
        self.bytes -= size;
        Some(b)
    }

    /// Return `buf` to the pool, keeping at most `cap` idle bytes. When full, it evicts the
    /// least recently returned buffers among those at least as large as `buf`; if that
    /// cannot make room, `buf` itself is not kept. So stale large buffers (e.g. a KV cache's
    /// pre-growth capacities) give way to small ones that come back every step, a large
    /// buffer that recurs stays (it is recent), and one large buffer never flushes out many
    /// small hot ones. Returns the buffers to release; the caller drops them after
    /// unlocking, so releasing memory never blocks other threads' pool access.
    #[must_use]
    fn put(&mut self, buf: Buffer, cap: usize) -> Vec<Buffer> {
        let size = buf.len();
        if size > cap {
            return vec![buf];
        }
        let lists = self.lists.get_or_insert_with(HashMap::new);
        // enough evictable room (buffers >= size)?
        let evictable: usize = lists.iter().filter(|(k, _)| **k >= size).map(|(k, v)| *k * v.len()).sum();
        if self.bytes + size > cap && self.bytes - evictable + size > cap {
            return vec![buf];
        }
        let mut released = vec![];
        while self.bytes + size > cap {
            // oldest buffer of size >= `size`: the front of one of those lists (return order)
            let oldest = lists.iter().filter(|(k, _)| **k >= size).filter_map(|(k, v)| v.front().map(|(t, _)| (*t, *k))).min().map(|(_, k)| k);
            let Some(v) = oldest.and_then(|k| lists.get_mut(&k)) else { break };
            let Some((_, b)) = v.pop_front() else { break };
            if v.is_empty() {
                let k = b.len();
                lists.remove(&k);
            }
            self.bytes -= b.len();
            released.push(b);
        }
        self.clock += 1;
        self.bytes += size;
        lists.entry(size).or_default().push_back((self.clock, buf));
        released
    }
}

static POOL: Mutex<Pool> = Mutex::new(Pool::new());
static LIVE: AtomicIsize = AtomicIsize::new(0);
static PEAK: AtomicIsize = AtomicIsize::new(0);

/// Every pool operation leaves it consistent (single push/pop plus its byte update under
/// the same guard), so a poisoned lock is recovered rather than propagated.
fn pool() -> MutexGuard<'static, Pool> {
    POOL.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn bucket(bytes: usize) -> usize {
    bytes.max(1).div_ceil(PAGE_SIZE) * PAGE_SIZE
}

/// GPU-visible storage for one array. Pooled buffers go back to the pool on drop;
/// external (zero-copy) buffers are released to Metal.
#[derive(Debug)]
pub(crate) struct Storage {
    buf: Option<Buffer>,
    pooled: bool,
}

impl Storage {
    pub(crate) fn alloc(bytes: usize) -> Result<Storage> {
        let size = bucket(bytes);
        check_buffer_bytes(size)?; // the size Metal is actually asked for
        let reused = pool().take(size);
        let buf = match reused {
            Some(b) => b,
            None => context()?.device.new_buffer(size, ResourceOptions::SHARED)?,
        };
        let live = LIVE.fetch_add(1, Ordering::Relaxed) + 1;
        PEAK.fetch_max(live, Ordering::Relaxed);
        Ok(Storage { buf: Some(buf), pooled: true })
    }

    /// Zero-copy wrap of host memory (ownership moves to Metal).
    pub(crate) fn from_host_mem(mem: HostMem) -> Result<Storage> {
        // HostMem is page-aligned by construction (its only constructors guarantee it), so
        // the size is the one thing Metal could still refuse
        check_buffer_bytes(mem.len())?; // HostMem lengths are whole pages
        let buf = context()?.device.new_buffer_no_copy(mem)?;
        LIVE.fetch_add(1, Ordering::Relaxed);
        Ok(Storage { buf: Some(buf), pooled: false })
    }

    pub(crate) fn buffer(&self) -> &Buffer {
        // Invariant: `buf` is Some for the whole life of a Storage (taken only in Drop).
        match &self.buf {
            Some(b) => b,
            None => unreachable!("Storage buffer taken before drop"),
        }
    }

    /// Exclusive write access (only possible before the storage is shared via Arc).
    pub(crate) fn write<T: Pod>(&mut self, offset: usize, src: &[T]) -> Result<()> {
        match &mut self.buf {
            Some(b) => b.write(offset, src),
            None => unreachable!("Storage buffer taken before drop"),
        }
    }

    /// Stored bits of elements `[lo, hi)` for `dtype`, widened to u32 (16-bit dtypes
    /// zero-extended). Reads only that range: a storage may be a whole mapped weight file.
    pub(crate) fn read_bits_range(&self, dtype: Dtype, lo: usize, hi: usize) -> Result<Vec<u32>> {
        let n = hi.saturating_sub(lo);
        match dtype.size() {
            4 => self.buffer().to_vec::<u32>(lo, n),
            _ => Ok(self.buffer().to_vec::<u16>(lo, n)?.into_iter().map(u32::from).collect()),
        }
    }

    /// Elements `[lo, hi)` as f32 (the storage must hold f32).
    pub(crate) fn read_f32_range(&self, lo: usize, hi: usize) -> Result<Vec<f32>> {
        self.buffer().to_vec::<f32>(lo, hi.saturating_sub(lo))
    }

    /// Write `bits` (one u32 per element) as `dtype` elements starting at element 0.
    pub(crate) fn write_bits(&mut self, dtype: Dtype, bits: &[u32]) -> Result<()> {
        match dtype.size() {
            4 => self.write(0, bits),
            _ => self.write(0, &bits.iter().map(|&b| b as u16).collect::<Vec<u16>>()),
        }
    }
}

impl Drop for Storage {
    fn drop(&mut self) {
        LIVE.fetch_sub(1, Ordering::Relaxed);
        let Some(buf) = self.buf.take() else { return };
        if !self.pooled {
            return;
        }
        let released = pool().put(buf, MAX_CACHED_BYTES);
        drop(released); // released to Metal outside the lock
    }
}

/// GPU execution time of every command buffer `eval` has completed so far, in seconds.
/// Process-wide: the difference of two readings times a workload only while no other
/// thread is evaluating (concurrent evals add their own, possibly overlapping, time).
pub fn gpu_seconds() -> f64 {
    crate::eval::GPU_NANOS.load(Ordering::Relaxed) as f64 * 1e-9
}

/// `InvalidArgument` if `bytes` exceeds the device's largest buffer (checked before any
/// Metal call, which would otherwise return nil).
pub(crate) fn check_buffer_bytes(bytes: usize) -> Result<()> {
    let max = context()?.max_buffer_length;
    if bytes > max {
        return Err(kernels::metal::Error::InvalidArgument(format!("{bytes} bytes exceed this device's maxBufferLength ({max} bytes)")));
    }
    Ok(())
}

/// `write_slice` evaluations so far that reused their destination's buffer in place.
pub fn in_place_writes() -> usize {
    crate::eval::IN_PLACE_WRITES.load(Ordering::Relaxed)
}

/// Storages currently owned by arrays (not counting free-list entries).
pub fn live_buffers() -> isize {
    LIVE.load(Ordering::Relaxed)
}

/// Highest number of simultaneously live storages since the last [`reset_peak`].
pub fn peak_buffers() -> isize {
    PEAK.load(Ordering::Relaxed)
}

/// Reset [`peak_buffers`] to the current live count.
pub fn reset_peak() {
    PEAK.store(LIVE.load(Ordering::Relaxed), Ordering::Relaxed);
}

/// Bytes sitting in the free lists.
pub fn cached_bytes() -> usize {
    pool().bytes
}

/// Release every cached buffer back to Metal.
pub fn clear_cache() {
    let lists = {
        let mut p = pool();
        p.bytes = 0;
        p.lists.take()
    };
    drop(lists); // released outside the lock
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tests that reshape the process-wide pool (clear_cache) take this lock.
    static SERIAL: Mutex<()> = Mutex::new(());

    /// Review finding: the byte count lived outside the lock, so `clear_cache` racing with
    /// drops could wrap it. It must always equal the bytes actually in the free lists.
    #[test]
    fn pool_accounting_stays_exact_under_concurrency() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        std::thread::scope(|s| {
            for t in 0..8 {
                s.spawn(move || {
                    for i in 0..300 {
                        let a = Storage::alloc((1 + (t + i) % 5) * PAGE_SIZE).unwrap();
                        let b = Storage::alloc(PAGE_SIZE).unwrap();
                        drop(a);
                        if i % 37 == t {
                            clear_cache();
                        }
                        drop(b);
                    }
                });
            }
        });
        let p = pool();
        let listed: usize = p.lists.iter().flat_map(|m| m.values()).flatten().map(|(_, b)| b.len()).sum();
        assert_eq!(p.bytes, listed, "accounted bytes must equal pooled bytes");
        assert!(p.bytes <= MAX_CACHED_BYTES);
    }

    /// Measured at 8k-token decode: a pool full of stale large buffers (a KV cache's
    /// pre-growth capacities) refused every returning buffer, so each step allocated ~200
    /// fresh Metal buffers. Policy: evict the least recently returned among buffers at least
    /// as large as the incoming one. Runs on a local pool (the global one is shared with
    /// concurrently running tests).
    #[test]
    fn full_pool_eviction_policy() {
        let dev = &crate::context().unwrap().device;
        let buf = |pages: usize| dev.new_buffer(pages * PAGE_SIZE, ResourceOptions::SHARED).unwrap();
        let pages = |r: &[Buffer]| r.iter().map(|b| b.len() / PAGE_SIZE).collect::<Vec<_>>();
        let held = |p: &Pool| -> Vec<usize> {
            let mut v: Vec<usize> = p.lists.iter().flat_map(|m| m.values()).flatten().map(|(_, b)| b.len() / PAGE_SIZE).collect();
            v.sort_unstable();
            v
        };
        let cap = 6 * PAGE_SIZE;
        let mut p = Pool::new();
        // 1. stale large buffers give way to small returning ones (oldest first)
        assert!(p.put(buf(3), cap).is_empty()); // stale, oldest
        assert!(p.put(buf(2), cap).is_empty());
        assert!(p.put(buf(1), cap).is_empty()); // full: 6 pages
        assert_eq!(pages(&p.put(buf(1), cap)), [3]);
        assert_eq!(held(&p), [1, 1, 2]);
        // 2. a large incoming buffer never flushes out smaller hot ones: it is not kept
        assert!(p.put(buf(1), cap).is_empty()); // 5 pages
        assert_eq!(pages(&p.put(buf(4), cap)), [4], "only smaller buffers to evict: drop the incoming one");
        assert_eq!(held(&p), [1, 1, 1, 2]);
        // 3. it may evict an older buffer of at least its size
        assert_eq!(pages(&p.put(buf(2), cap)), [2], "oldest buffer >= 2 pages");
        // 4. a recurring large buffer stays: it is recent, so older ones go first
        let mut p = Pool::new();
        assert!(p.put(buf(2), cap).is_empty()); // stale
        assert!(p.put(buf(2), cap).is_empty()); // the recurring one (newer)
        let l = p.take(2 * PAGE_SIZE).unwrap(); // most recent first (LIFO reuse)
        assert!(p.put(buf(3), cap).is_empty()); // 5 pages idle
        assert_eq!(pages(&p.put(l, cap)), [2], "the stale 2-page buffer is evicted, not the recurring one");
        assert_eq!(held(&p), [2, 3]);
        let listed: usize = p.lists.iter().flat_map(|m| m.values()).flatten().map(|(_, b)| b.len()).sum();
        assert_eq!(p.bytes, listed);
        assert_eq!(pages(&p.put(buf(7), cap)), [7], "larger than the cap: not kept");
    }
}
