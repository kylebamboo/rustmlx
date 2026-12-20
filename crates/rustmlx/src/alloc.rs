//! Buffer pool: page-granular size buckets over shared-storage Metal buffers.
//! Phase-1 policy: buffers return to the pool only after the command buffer that used
//! them has completed (eval keeps inputs alive until then).

use crate::context;
use kernels::metal::{Buffer, HostMem, PAGE_SIZE, Pod, ResourceOptions, Result};
use reference::dtype::Dtype;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicIsize, Ordering};
use std::sync::{Mutex, MutexGuard};

#[doc(hidden)]
pub use crate::eval::timeline::CbRecord;
#[doc(hidden)]
pub use kernels::metal::sys::host_time;

mod diag;
pub use diag::*;

/// Upper limit of the default cap on idle bytes kept in the free lists (4 GiB). Large prompts
/// reuse per-layer buffers of hundreds of MB (an 8k prefill's gate/up output is 318 MB); at
/// 1 GiB they were freed and reallocated every layer (about 0.7 s of host time at 8k).
pub const DEFAULT_MAX_CACHED_BYTES: usize = 4 << 30;

/// Default cap when physical memory cannot be read.
const FALLBACK_MAX_CACHED_BYTES: usize = 1 << 30;

/// The default cap for a machine with `ram` bytes of physical memory:
/// `min(DEFAULT_MAX_CACHED_BYTES, ram / 16)` (e.g. 3 GiB on 48 GB, 4 GiB from 64 GB up).
pub fn default_max_cached_bytes(ram: Option<u64>) -> usize {
    match ram {
        Some(r) => DEFAULT_MAX_CACHED_BYTES.min(usize::try_from(r / 16).unwrap_or(usize::MAX)),
        None => FALLBACK_MAX_CACHED_BYTES,
    }
}

/// The cap given to [`set_max_cached_bytes`], valid once `MAX_CACHED_SET` is true; every
/// `usize` (including `usize::MAX`, no limit) is a real cap.
static MAX_CACHED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static MAX_CACHED_SET: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static AUTO_MAX_CACHED: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

/// The current cap on idle pooled bytes: the value given to [`set_max_cached_bytes`], else
/// [`default_max_cached_bytes`] for this machine's physical memory.
pub fn max_cached_bytes() -> usize {
    if MAX_CACHED_SET.load(Ordering::Acquire) {
        MAX_CACHED.load(Ordering::Relaxed)
    } else {
        *AUTO_MAX_CACHED.get_or_init(|| default_max_cached_bytes(kernels::metal::sys::physical_memory()))
    }
}

/// Set the cap on idle pooled bytes (0 disables pooling), overriding the machine default. Lowering it releases idle buffers
/// now, least recently requested size classes first, until the pool fits.
pub fn set_max_cached_bytes(bytes: usize) {
    MAX_CACHED.store(bytes, Ordering::Relaxed);
    MAX_CACHED_SET.store(true, Ordering::Release);
    let released = pool().shrink_to(bytes);
    drop(released); // released to Metal outside the lock
    if bytes == 0 {
        clear_prefill_scratch();
    }
}

/// Free lists and their byte total, updated together under one lock so the cap check and
/// the accounting can never interleave with another thread's push, pop or clear.
///
/// Eviction is by request recency of each size class: `requested[size]` is the clock of the
/// latest allocation that asked for that size (hit or miss). A full pool evicts from the
/// least recently requested class; if the incoming buffer's own class is the least recently
/// requested, the incoming buffer is not kept. Size and return order do not say whether a
/// buffer is still wanted; being asked for does. So:
/// - stale buffers (e.g. a KV cache's pre-growth capacities, never requested again) go first,
///   whatever their size;
/// - per-step buffers (requested every step, small or large) stay;
/// - a pool full of stale small buffers gives way to a hot larger one, and vice versa.
struct Pool {
    lists: Option<HashMap<usize, VecDeque<Buffer>>>,
    requested: Option<HashMap<usize, u64>>,
    bytes: usize,
    clock: u64,
}

impl Pool {
    const fn new() -> Pool {
        Pool { lists: None, requested: None, bytes: 0, clock: 0 }
    }

    /// An idle buffer of exactly `size` bytes (most recently returned first), if any.
    /// Records the request either way.
    fn take(&mut self, size: usize) -> Option<Buffer> {
        self.clock += 1;
        let clock = self.clock;
        let req = self.requested.get_or_insert_with(HashMap::new);
        req.insert(size, clock);
        if req.len() > 2 * REQUESTED_KEEP {
            // bounded memory, amortised (runs once per REQUESTED_KEEP new classes): keep the
            // REQUESTED_KEEP most recently requested classes and every class with idle buffers
            let mut times: Vec<u64> = req.values().copied().collect();
            times.sort_unstable_by(|a, b| b.cmp(a));
            let cutoff = times[REQUESTED_KEEP - 1];
            let lists = &self.lists;
            req.retain(|k, t| *t >= cutoff || lists.as_ref().is_some_and(|m| m.contains_key(k)));
        }
        let m = self.lists.as_mut()?;
        let b = m.get_mut(&size)?.pop_back()?;
        if m.get(&size).is_some_and(VecDeque::is_empty) {
            m.remove(&size);
        }
        self.bytes -= size;
        Some(b)
    }

    fn last_request(&self, size: usize) -> u64 {
        self.requested.as_ref().and_then(|r| r.get(&size)).copied().unwrap_or(0)
    }

    /// Return `buf` to the pool, keeping at most `cap` idle bytes (eviction policy: see the
    /// type). Returns the buffers to release; the caller drops them after unlocking, so
    /// releasing memory never blocks other threads' pool access.
    #[must_use]
    fn put(&mut self, buf: Buffer, cap: usize) -> Vec<Buffer> {
        let size = buf.len();
        if size > cap {
            return vec![buf];
        }
        let mine = self.last_request(size);
        if self.bytes + size > cap {
            // evict only if the classes requested less recently than this one free enough
            // room; otherwise keep everything idle and let this buffer go
            // the same lexicographic `(last_request(k), k)` order as `min_by_key` below:
            // classes requested before this one, or as recently and of a smaller size
            let older: usize = self
                .lists
                .as_ref()
                .map(|m| {
                    m.iter()
                        .filter(|(k, _)| {
                            let t = self.last_request(**k);
                            t < mine || (t == mine && **k < size)
                        })
                        .map(|(k, v)| *k * v.len())
                        .sum()
                })
                .unwrap_or(0);
            if self.bytes - older + size > cap {
                return vec![buf];
            }
        }
        let mut released = vec![];
        while self.bytes + size > cap {
            // the least recently requested size class that holds idle buffers
            let victim = self.lists.as_ref().and_then(|m| m.keys().copied().min_by_key(|&k| (self.last_request(k), k)));
            let Some(victim) = victim else { break };
            if self.last_request(victim) > mine || (self.last_request(victim) == mine && victim >= size) {
                // everything idle was asked for more recently than this buffer's size (or
                // ties in recency at `>= size`): it is the one to let go
                released.push(buf);
                return released;
            }
            let lists = self.lists.get_or_insert_with(HashMap::new);
            let Some(v) = lists.get_mut(&victim) else { break };
            let Some(b) = v.pop_front() else { break }; // its least recently returned
            if v.is_empty() {
                lists.remove(&victim);
            }
            self.bytes -= b.len();
            released.push(b);
        }
        if self.bytes + size > cap {
            released.push(buf);
            return released;
        }
        self.bytes += size;
        self.lists.get_or_insert_with(HashMap::new).entry(size).or_default().push_back(buf);
        released
    }
}

impl Pool {
    /// Evict idle buffers, least recently requested classes first, until at most `cap`
    /// bytes remain. Returns them for the caller to drop after unlocking.
    #[must_use]
    fn shrink_to(&mut self, cap: usize) -> Vec<Buffer> {
        let mut released = vec![];
        while self.bytes > cap {
            let victim = self.lists.as_ref().and_then(|m| m.keys().copied().min_by_key(|&k| (self.last_request(k), k)));
            let Some(victim) = victim else { break };
            let lists = self.lists.get_or_insert_with(HashMap::new);
            let Some(v) = lists.get_mut(&victim) else { break };
            let Some(b) = v.pop_front() else { break };
            if v.is_empty() {
                lists.remove(&victim);
            }
            self.bytes -= b.len();
            released.push(b);
        }
        released
    }
}

/// Bound on remembered size classes (request recency).
const REQUESTED_KEEP: usize = 4096;

static POOL: Mutex<Pool> = Mutex::new(Pool::new());
/// Resident score scratch for exact multi-row prefill attention (`eval/attention.rs`): kept in its
/// own single slot outside `POOL` so a 1–4 GiB prefill scratch is neither rejected by smaller pool
/// caps nor thrashed out of `POOL` by per-layer MLP buffers, and dropped before resizing or decode.
static PREFILL_SCRATCH: Mutex<Option<Buffer>> = Mutex::new(None);
static LIVE: AtomicIsize = AtomicIsize::new(0);
static PEAK: AtomicIsize = AtomicIsize::new(0);
static LIVE_BYTES: AtomicIsize = AtomicIsize::new(0);
static PEAK_BYTES: AtomicIsize = AtomicIsize::new(0);
/// The part of `LIVE_BYTES` that is weight-file mappings ([`Storage::from_mapped_file`]).
static MAPPED_BYTES: AtomicIsize = AtomicIsize::new(0);
static PEAK_OWNED_BYTES: AtomicIsize = AtomicIsize::new(0);

fn count_bytes(delta: isize) {
    let live = LIVE_BYTES.fetch_add(delta, Ordering::Relaxed) + delta;
    PEAK_BYTES.fetch_max(live, Ordering::Relaxed);
    PEAK_OWNED_BYTES.fetch_max(live - MAPPED_BYTES.load(Ordering::Relaxed), Ordering::Relaxed);
}

/// Count a mapping in or out: `MAPPED_BYTES` moves first on the way in and last on the way
/// out, so `live - mapped` never transiently includes it.
fn count_mapped(delta: isize) {
    if delta > 0 {
        MAPPED_BYTES.fetch_add(delta, Ordering::Relaxed);
        count_bytes(delta);
    } else {
        count_bytes(delta);
        MAPPED_BYTES.fetch_add(delta, Ordering::Relaxed);
    }
}

/// Every pool operation leaves it consistent (single push/pop plus its byte update under
/// the same guard), so a poisoned lock is recovered rather than propagated.
fn pool() -> MutexGuard<'static, Pool> {
    POOL.lock().unwrap_or_else(|e| e.into_inner())
}

fn prefill_scratch_slot() -> MutexGuard<'static, Option<Buffer>> {
    PREFILL_SCRATCH.lock().unwrap_or_else(|e| e.into_inner())
}

/// Release the idle exact-attention prefill scratch buffer (if any) back to Metal.
pub(crate) fn clear_prefill_scratch() {
    let old = prefill_scratch_slot().take();
    drop(old);
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum StorageKind {
    Pooled,
    Unpooled,
    /// A weight file's mapping (counted in [`mapped_bytes`]).
    Mapped,
    PrefillScratch,
}

pub(crate) fn bucket(bytes: usize) -> usize {
    bytes.max(1).div_ceil(PAGE_SIZE).saturating_mul(PAGE_SIZE)
}

/// GPU-visible storage for one array. Pooled buffers go back to the pool on drop;
/// external (zero-copy) buffers are released to Metal.
#[derive(Debug)]
pub(crate) struct Storage {
    buf: Option<Buffer>,
    kind: StorageKind,
}

impl Storage {
    pub(crate) fn alloc(bytes: usize) -> Result<Storage> {
        let size = bucket(bytes);
        check_buffer_bytes(size)?; // the size Metal is actually asked for
        fault::check()?;
        let reused = pool().take(size);
        let buf = match reused {
            Some(b) => b,
            None => context()?.device.new_buffer(size, ResourceOptions::SHARED)?,
        };
        let live = LIVE.fetch_add(1, Ordering::Relaxed) + 1;
        PEAK.fetch_max(live, Ordering::Relaxed);
        count_bytes(isize::try_from(buf.len()).unwrap_or(isize::MAX));
        Ok(Storage { buf: Some(buf), kind: StorageKind::Pooled })
    }

    /// Allocate (or reuse) the single resident exact-attention prefill score scratch buffer.
    /// When the requested page size changes (e.g. across growing chunks), any previous buffer is
    /// dropped before the new buffer is allocated so two multi-GiB scratches never overlap.
    pub(crate) fn alloc_prefill_scratch(bytes: usize) -> Result<Storage> {
        let size = bucket(bytes);
        check_buffer_bytes(size)?;
        fault::check()?;
        let prev = prefill_scratch_slot().take();
        let buf = match prev {
            Some(b) if b.len() >= size && b.len() <= size.saturating_mul(2) => b,
            other => {
                drop(other);
                context()?.device.new_buffer(size, ResourceOptions::SHARED)?
            }
        };
        let live = LIVE.fetch_add(1, Ordering::Relaxed) + 1;
        PEAK.fetch_max(live, Ordering::Relaxed);
        count_bytes(isize::try_from(buf.len()).unwrap_or(isize::MAX));
        Ok(Storage { buf: Some(buf), kind: StorageKind::PrefillScratch })
    }

    /// Zero-copy wrap of host memory (ownership moves to Metal).
    pub(crate) fn from_host_mem(mem: HostMem) -> Result<Storage> {
        // HostMem is page-aligned by construction (its only constructors guarantee it), so
        // the size is the one thing Metal could still refuse
        check_buffer_bytes(mem.len())?; // HostMem lengths are whole pages
        let buf = context()?.device.new_buffer_no_copy(mem)?;
        LIVE.fetch_add(1, Ordering::Relaxed);
        count_bytes(isize::try_from(buf.len()).unwrap_or(isize::MAX));
        Ok(Storage { buf: Some(buf), kind: StorageKind::Unpooled })
    }

    /// Zero-copy wrap of a weight file's private mapping: like [`Storage::from_host_mem`], but
    /// its bytes are counted in [`mapped_bytes`] (still part of [`live_bytes`]), not in
    /// [`owned_bytes`].
    pub(crate) fn from_mapped_file(mem: HostMem) -> Result<Storage> {
        check_buffer_bytes(mem.len())?;
        let buf = context()?.device.new_buffer_no_copy(mem)?;
        LIVE.fetch_add(1, Ordering::Relaxed);
        count_mapped(isize::try_from(buf.len()).unwrap_or(isize::MAX));
        Ok(Storage { buf: Some(buf), kind: StorageKind::Mapped })
    }

    /// Whether this is a weight file's mapping ([`Storage::from_mapped_file`]).
    pub(crate) fn is_mapped_file(&self) -> bool {
        self.kind == StorageKind::Mapped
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
        let len = isize::try_from(buf.len()).unwrap_or(isize::MAX);
        if self.kind == StorageKind::Mapped {
            count_mapped(-len);
        } else {
            LIVE_BYTES.fetch_sub(len, Ordering::Relaxed);
        }
        match self.kind {
            StorageKind::Unpooled | StorageKind::Mapped => {}
            StorageKind::Pooled => {
                let released = pool().put(buf, max_cached_bytes());
                drop(released); // released to Metal outside the lock
            }
            StorageKind::PrefillScratch => {
                if max_cached_bytes() == 0 {
                    drop(buf);
                    return;
                }
                let evicted = {
                    let mut slot = prefill_scratch_slot();
                    match slot.take() {
                        Some(cur) if cur.len() >= buf.len() => {
                            *slot = Some(cur);
                            Some(buf)
                        }
                        prev => {
                            *slot = Some(buf);
                            prev
                        }
                    }
                };
                drop(evicted);
            }
        }
    }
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

/// Storages currently owned by arrays (not counting free-list entries).
pub fn live_buffers() -> isize {
    LIVE.load(Ordering::Relaxed)
}

/// Highest number of simultaneously live storages since the last [`reset_peak`].
pub fn peak_buffers() -> isize {
    PEAK.load(Ordering::Relaxed)
}

/// Bytes of the buffers currently held by arrays (page-rounded; not counting free-list
/// entries): [`owned_bytes`] plus [`mapped_bytes`]. A mapped weight file counts whole while any
/// tensor of it is alive, although its clean file pages are not in the process's footprint.
pub fn live_bytes() -> isize {
    LIVE_BYTES.load(Ordering::Relaxed)
}

static MAPPED_VIEW_BYTES: AtomicIsize = AtomicIsize::new(0);

/// Registers the bytes of a weight viewed in place from a mapped weight file in [`mapped_view_bytes`] for as long as it
/// lives (the weight and its clones and split views share one guard).
#[derive(Debug)]
pub(crate) struct MappedViewGuard(isize);

impl MappedViewGuard {
    pub(crate) fn new(bytes: usize) -> MappedViewGuard {
        let b = isize::try_from(bytes).unwrap_or(isize::MAX);
        MAPPED_VIEW_BYTES.fetch_add(b, Ordering::Relaxed);
        MappedViewGuard(b)
    }
}

impl Drop for MappedViewGuard {
    fn drop(&mut self) {
        MAPPED_VIEW_BYTES.fetch_sub(self.0, Ordering::Relaxed);
    }
}

/// Bytes of every quantised weight in this process that is viewed in place from a mapped weight file (all loaded
/// models; not the whole files, and not the float tensors): what the page cache holds for them while they decode.
pub fn mapped_view_bytes() -> isize {
    MAPPED_VIEW_BYTES.load(Ordering::Relaxed)
}

/// Highest [`live_bytes`] since the last [`reset_peak`].
pub fn peak_bytes() -> isize {
    PEAK_BYTES.load(Ordering::Relaxed)
}

/// The part of [`live_bytes`] that is weight-file mappings (whole files viewed zero-copy by
/// the safetensors and GGUF readers; page-rounded).
pub fn mapped_bytes() -> isize {
    MAPPED_BYTES.load(Ordering::Relaxed)
}

/// Bytes of the buffers held by arrays that this process allocated: [`live_bytes`] minus
/// [`mapped_bytes`] (repacked or copied weights, KV caches, activations).
pub fn owned_bytes() -> isize {
    live_bytes() - mapped_bytes()
}

/// Highest [`owned_bytes`] since the last [`reset_peak`].
pub fn peak_owned_bytes() -> isize {
    PEAK_OWNED_BYTES.load(Ordering::Relaxed)
}

/// Reset [`peak_buffers`], [`peak_bytes`] and [`peak_owned_bytes`] to the current live values.
pub fn reset_peak() {
    PEAK.store(LIVE.load(Ordering::Relaxed), Ordering::Relaxed);
    PEAK_BYTES.store(LIVE_BYTES.load(Ordering::Relaxed), Ordering::Relaxed);
    PEAK_OWNED_BYTES.store(owned_bytes(), Ordering::Relaxed);
}

/// Bytes sitting in the free lists (including the resident prefill attention scratch slot).
pub fn cached_bytes() -> usize {
    pool().bytes + prefill_scratch_slot().as_ref().map_or(0, Buffer::len)
}

/// Release every cached buffer back to Metal.
pub fn clear_cache() {
    let lists = {
        let mut p = pool();
        p.bytes = 0;
        p.requested = None;
        p.lists.take()
    };
    drop(lists); // released outside the lock
    clear_prefill_scratch();
}

/// No fault injection outside unit tests.
#[cfg(not(test))]
mod fault {
    pub(super) fn check() -> super::Result<()> {
        Ok(())
    }
}

/// Unit tests only: deterministic allocation failure on the calling thread (eval allocates
/// on the thread that calls it), e.g. an out-of-memory in the middle of a forward.
#[cfg(test)]
pub(crate) mod fault {
    use std::cell::Cell;

    /// Unit tests that count process-wide command buffers, dispatches or barriers, or run
    /// many evaluations, take this lock so they never overlap.
    pub(crate) static GPU_COUNTERS: std::sync::Mutex<()> = std::sync::Mutex::new(());

    thread_local! {
        /// Allocations still allowed before every one fails; `None`: no limit.
        static LEFT: Cell<Option<usize>> = const { Cell::new(None) };
        static COUNT: Cell<usize> = const { Cell::new(0) };
    }

    /// Let `n` more allocations on this thread succeed, then fail every one (persistently,
    /// as a real out-of-memory would on a retry) until [`clear`].
    pub(crate) fn fail_after(n: usize) {
        LEFT.set(Some(n));
    }

    pub(crate) fn clear() {
        LEFT.set(None);
    }

    /// Allocations on this thread so far.
    pub(crate) fn count() -> usize {
        COUNT.get()
    }

    pub(super) fn check() -> super::Result<()> {
        COUNT.set(COUNT.get() + 1);
        match LEFT.get() {
            Some(0) => Err(kernels::metal::Error::Unsupported("injected allocation failure".into())),
            Some(n) => {
                LEFT.set(Some(n - 1));
                Ok(())
            }
            None => Ok(()),
        }
    }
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
        let listed: usize = p.lists.iter().flat_map(|m| m.values()).flatten().map(|b| b.len()).sum();
        assert_eq!(p.bytes, listed, "accounted bytes must equal pooled bytes");
        assert!(p.bytes <= max_cached_bytes());
    }

    /// Review fix: every value is a real cap once set, including `usize::MAX` (no limit),
    /// which used to mean "not set" and restored the machine default. Restores the default.
    #[test]
    fn any_set_cap_is_kept() {
        let default = max_cached_bytes();
        set_max_cached_bytes(usize::MAX);
        assert_eq!(max_cached_bytes(), usize::MAX);
        set_max_cached_bytes(default);
        assert_eq!(max_cached_bytes(), default);
    }

    #[test]
    fn default_cap_scales_with_ram() {
        let gib = 1u64 << 30;
        assert_eq!(default_max_cached_bytes(Some(48 * gib)), 3 << 30);
        assert_eq!(default_max_cached_bytes(Some(64 * gib)), 4 << 30);
        assert_eq!(default_max_cached_bytes(Some(512 * gib)), 4 << 30);
        assert_eq!(default_max_cached_bytes(Some(8 * gib)), 512 << 20);
        assert_eq!(default_max_cached_bytes(None), 1 << 30);
    }

    /// Lowering the cap (`set_max_cached_bytes`) trims the pool now, least recently
    /// requested size classes first, and stops as soon as it fits. Local pool.
    #[test]
    fn shrink_evicts_least_recently_requested_first() {
        let dev = &crate::context().unwrap().device;
        let big = 64 * PAGE_SIZE;
        let alloc = |p: &mut Pool, pg: usize| p.take(pg * PAGE_SIZE).unwrap_or_else(|| dev.new_buffer(pg * PAGE_SIZE, ResourceOptions::SHARED).unwrap());
        let mut p = Pool::new();
        let (s3, h1, h2) = (alloc(&mut p, 3), alloc(&mut p, 1), alloc(&mut p, 2)); // 3 pages requested first
        for b in [s3, h1, h2] {
            assert!(p.put(b, big).is_empty());
        }
        let released = p.shrink_to(3 * PAGE_SIZE);
        assert_eq!(released.iter().map(|b| b.len() / PAGE_SIZE).collect::<Vec<_>>(), [3], "the least recently requested class goes first");
        assert_eq!(p.bytes, 3 * PAGE_SIZE, "stops once it fits");
        assert!(p.shrink_to(usize::MAX - 1).is_empty());
        assert_eq!(p.shrink_to(0).len(), 2);
        assert_eq!(p.bytes, 0);
    }

    /// Eviction by request recency (see `Pool`). Measured motivation: at 8k-token decode
    /// a pool full of stale large buffers (a KV cache's pre-growth capacities) refused every
    /// returning buffer, so each step allocated ~200 fresh Metal buffers; two earlier
    /// policies (largest-first, then ">= incoming size") each had a mirror-image failure.
    /// Runs on a local pool (the global one is shared with concurrently running tests).
    #[test]
    fn full_pool_evicts_least_recently_requested_sizes() {
        let dev = &crate::context().unwrap().device;
        let cap = 6 * PAGE_SIZE;
        let pages = |r: &[Buffer]| r.iter().map(|b| b.len() / PAGE_SIZE).collect::<Vec<_>>();
        let held = |p: &Pool| -> Vec<usize> {
            let mut v: Vec<usize> = p.lists.iter().flat_map(|m| m.values()).flatten().map(|b| b.len() / PAGE_SIZE).collect();
            v.sort_unstable();
            v
        };
        // alloc = request (take) then a fresh buffer on a miss, as Storage::alloc does
        let alloc = |p: &mut Pool, pg: usize| p.take(pg * PAGE_SIZE).unwrap_or_else(|| dev.new_buffer(pg * PAGE_SIZE, ResourceOptions::SHARED).unwrap());
        // 1. a stale large buffer gives way to hot small ones
        let mut p = Pool::new();
        let stale = alloc(&mut p, 4);
        assert!(p.put(stale, cap).is_empty());
        let (a, b, c) = (alloc(&mut p, 1), alloc(&mut p, 1), alloc(&mut p, 1)); // hot small class
        assert!(p.put(a, cap).is_empty());
        assert!(p.put(b, cap).is_empty()); // full: 6 pages
        assert_eq!(pages(&p.put(c, cap)), [4], "the stale 4-page class is evicted");
        // 2. a pool full of stale small buffers gives way to a hot larger one (review case)
        let mut p = Pool::new();
        let smalls: Vec<Buffer> = (0..6).map(|_| alloc(&mut p, 1)).collect();
        for s in smalls {
            assert!(p.put(s, cap).is_empty());
        }
        let hot = alloc(&mut p, 2); // requested now
        assert_eq!(pages(&p.put(hot, cap)), [1, 1], "stale small ones are evicted, the hot 2-page buffer is kept");
        assert!(held(&p).contains(&2));
        // 3. a returning stale large buffer does not flush out hot small ones: it is dropped
        let mut p = Pool::new();
        let old = alloc(&mut p, 3); // requested long ago
        let small: Vec<Buffer> = (0..5).map(|_| alloc(&mut p, 1)).collect();
        for s in small {
            assert!(p.put(s, cap).is_empty());
        }
        drop(alloc(&mut p, 1)); // the small class stays hot
        assert_eq!(pages(&p.put(old, cap)), [3], "the stale incoming buffer is not kept");
        assert_eq!(held(&p), [1, 1, 1, 1]);
        // 5. eviction never happens unless it makes room (no loss of both)
        let mut p = Pool::new();
        let a = alloc(&mut p, 1); // class A, requested first (oldest)
        let mid = alloc(&mut p, 3); // the incoming class, requested in between
        let c = alloc(&mut p, 4); // class C, requested last
        assert!(p.put(a, cap).is_empty());
        assert!(p.put(c, cap).is_empty()); // 5 pages idle
        assert_eq!(pages(&p.put(mid, cap)), [3], "evicting A alone cannot make room: keep A, drop the incoming");
        assert_eq!(held(&p), [1, 4]);
        // 5b. timestamp ties (e.g. after clear_cache or REQUESTED_KEEP pruning, last_request == 0)
        // never evict a smaller idle buffer only to also drop the incoming one
        let mut p = Pool::new();
        let b1 = dev.new_buffer(PAGE_SIZE, ResourceOptions::SHARED).unwrap();
        let b2a = dev.new_buffer(2 * PAGE_SIZE, ResourceOptions::SHARED).unwrap();
        let b2b = dev.new_buffer(2 * PAGE_SIZE, ResourceOptions::SHARED).unwrap();
        let b3 = dev.new_buffer(3 * PAGE_SIZE, ResourceOptions::SHARED).unwrap();
        assert!(p.put(b1, cap).is_empty());
        assert!(p.put(b2a, cap).is_empty());
        assert!(p.put(b3, cap).is_empty());
        assert_eq!(p.bytes, cap);
        assert_eq!(pages(&p.put(b2b, cap)), [2], "tie at last_request==0 must not evict 1-page buffer and also drop incoming 2-page buffer");
        assert_eq!(held(&p), [1, 2, 3]);
        // 4. a recurring large buffer stays across steps
        let mut p = Pool::new();
        for _ in 0..3 {
            let l = alloc(&mut p, 3);
            let s: Vec<Buffer> = (0..3).map(|_| alloc(&mut p, 1)).collect();
            for x in s {
                drop(p.put(x, cap));
            }
            assert!(p.put(l, cap).is_empty(), "the recurring large buffer is kept");
        }
        let listed: usize = p.lists.iter().flat_map(|m| m.values()).flatten().map(|b| b.len()).sum();
        assert_eq!(p.bytes, listed);
        assert!(p.bytes <= cap);
        assert_eq!(pages(&p.put(dev.new_buffer(7 * PAGE_SIZE, ResourceOptions::SHARED).unwrap(), cap)), [7], "larger than the cap");
    }
}
