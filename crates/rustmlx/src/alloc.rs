//! Buffer pool: page-granular size buckets over shared-storage Metal buffers.
//! Phase-1 policy: buffers return to the pool only after the command buffer that used
//! them has completed (eval keeps inputs alive until then).

use crate::context;
use kernels::metal::{Buffer, HostMem, PAGE_SIZE, resource};
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering};

/// Upper bound on bytes kept in the free lists.
pub const MAX_CACHED_BYTES: usize = 1 << 30;

static FREE: Mutex<Option<HashMap<usize, Vec<Buffer>>>> = Mutex::new(None);
static CACHED_BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicIsize = AtomicIsize::new(0);

fn bucket(bytes: usize) -> usize {
    bytes.max(1).div_ceil(PAGE_SIZE) * PAGE_SIZE
}

/// GPU-visible storage for one array. Pooled buffers go back to the pool on drop;
/// external (zero-copy) buffers are released to Metal.
#[derive(Debug)]
pub struct Storage {
    buf: Option<Buffer>,
    pooled: bool,
}

impl Storage {
    pub fn alloc(bytes: usize) -> Storage {
        let size = bucket(bytes);
        let reused = FREE.lock().unwrap().as_mut().and_then(|m| m.get_mut(&size)).and_then(|v| v.pop());
        let buf = match reused {
            Some(b) => {
                CACHED_BYTES.fetch_sub(size, Ordering::Relaxed);
                b
            }
            None => context().device.new_buffer(size, resource::STORAGE_MODE_SHARED),
        };
        LIVE.fetch_add(1, Ordering::Relaxed);
        Storage { buf: Some(buf), pooled: true }
    }

    /// Zero-copy wrap of host memory (ownership moves to Metal).
    pub fn from_host_mem(mem: HostMem) -> Storage {
        LIVE.fetch_add(1, Ordering::Relaxed);
        Storage { buf: Some(context().device.new_buffer_no_copy(mem)), pooled: false }
    }

    pub fn buffer(&self) -> &Buffer {
        self.buf.as_ref().unwrap()
    }

    pub fn ptr(&self) -> *mut f32 {
        self.buffer().contents() as *mut f32
    }
}

impl Drop for Storage {
    fn drop(&mut self) {
        LIVE.fetch_sub(1, Ordering::Relaxed);
        let buf = self.buf.take().unwrap();
        if !self.pooled {
            return;
        }
        let size = buf.len();
        if CACHED_BYTES.load(Ordering::Relaxed) + size > MAX_CACHED_BYTES {
            return; // drop -> released to Metal
        }
        CACHED_BYTES.fetch_add(size, Ordering::Relaxed);
        FREE.lock().unwrap().get_or_insert_with(HashMap::new).entry(size).or_default().push(buf);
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
    if let Some(m) = FREE.lock().unwrap().as_mut() {
        m.clear();
    }
    CACHED_BYTES.store(0, Ordering::Relaxed);
}
