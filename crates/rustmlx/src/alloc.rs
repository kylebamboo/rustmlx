//! Buffer pool: page-granular size buckets over shared-storage Metal buffers.
//! Phase-1 policy: buffers return to the pool only after the command buffer that used
//! them has completed (eval keeps inputs alive until then).

use crate::context;
use kernels::metal::{Buffer, HostMem, PAGE_SIZE, Pod, ResourceOptions, Result};
use reference::dtype::Dtype;
use std::collections::HashMap;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

/// Upper bound on bytes kept in the free lists.
pub const MAX_CACHED_BYTES: usize = 1 << 30;

static FREE: Mutex<Option<HashMap<usize, Vec<Buffer>>>> = Mutex::new(None);
static CACHED_BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicIsize = AtomicIsize::new(0);

/// The free lists are always consistent (each operation is a single push/pop), so a
/// poisoned lock is recovered rather than propagated.
fn free_lists() -> MutexGuard<'static, Option<HashMap<usize, Vec<Buffer>>>> {
    FREE.lock().unwrap_or_else(|e| e.into_inner())
}

fn bucket(bytes: usize) -> usize {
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
        let reused = free_lists().as_mut().and_then(|m| m.get_mut(&size)).and_then(|v| v.pop());
        let buf = match reused {
            Some(b) => {
                CACHED_BYTES.fetch_sub(size, Ordering::Relaxed);
                b
            }
            None => context()?.device.new_buffer(size, ResourceOptions::SHARED)?,
        };
        LIVE.fetch_add(1, Ordering::Relaxed);
        Ok(Storage { buf: Some(buf), pooled: true })
    }

    /// Zero-copy wrap of host memory (ownership moves to Metal).
    pub(crate) fn from_host_mem(mem: HostMem) -> Result<Storage> {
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

    /// Copy out every whole `T` element of the underlying buffer.
    pub(crate) fn read_all<T: Pod + Default>(&self) -> Result<Vec<T>> {
        let b = self.buffer();
        b.to_vec(0, b.len() / size_of::<T>())
    }

    /// Every element's stored bits for `dtype`, widened to u32 (16-bit dtypes zero-extended).
    pub(crate) fn read_bits(&self, dtype: Dtype) -> Result<Vec<u32>> {
        match dtype.size() {
            4 => self.read_all::<u32>(),
            _ => Ok(self.read_all::<u16>()?.into_iter().map(u32::from).collect()),
        }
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
        let size = buf.len();
        if CACHED_BYTES.load(Ordering::Relaxed) + size > MAX_CACHED_BYTES {
            return; // dropped -> released to Metal
        }
        CACHED_BYTES.fetch_add(size, Ordering::Relaxed);
        free_lists().get_or_insert_with(HashMap::new).entry(size).or_default().push(buf);
    }
}

/// Storages currently owned by arrays (not counting free-list entries).
pub fn live_buffers() -> isize {
    LIVE.load(Ordering::Relaxed)
}

/// Bytes sitting in the free lists.
pub fn cached_bytes() -> usize {
    CACHED_BYTES.load(Ordering::Relaxed)
}

/// Release every cached buffer back to Metal.
pub fn clear_cache() {
    if let Some(m) = free_lists().as_mut() {
        m.clear();
    }
    CACHED_BYTES.store(0, Ordering::Relaxed);
}
