//! `impl Device` (buffers, queues, libraries, pipelines, device queries), `MTLSize` and
//! `ResourceOptions`.

use core::ffi::c_void;
use crate::{BinaryArchive, Buffer, CommandQueue, CompileOptions, ComputePipeline, Device, Error, Function, HostMem, Library, MTLCreateSystemDefaultDevice, Pod, Result, autorelease_pool, block, objc, owned};
use crate::buffer::MemKind;
use crate::objc::{Id, NSInteger, NSUInteger, NIL, id, msg, nserror_description};

/// `MTLGPUFamily` constants queried via `[MTLDevice supportsFamily:]`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(isize)]
pub enum GpuFamily {
    /// Apple7 (M1): 8x8 `half`/`float` `simdgroup_matrix`.
    Apple7 = 1007,
    /// Apple8 (M2): 8x8 `half`/`float` `simdgroup_matrix`.
    Apple8 = 1008,
    /// Apple9 (M3/M4): native 8x8 `bfloat` `simdgroup_matrix` + dynamic caching.
    Apple9 = 1009,
    /// Apple10 (M5+): next-generation matrix / tensor units.
    Apple10 = 1010,
    /// Metal 3 feature set.
    Metal3 = 5001,
    /// Metal 4 feature set (future tensor ops).
    Metal4 = 5002,
}

impl Device {
    pub fn system_default() -> Result<Device> {
        // SAFETY: MTLCreateSystemDefaultDevice has no preconditions and returns +1 or nil.
        unsafe { Id::from_owned(MTLCreateSystemDefaultDevice()) }.map(Device).ok_or(Error::NoDevice)
    }

    pub fn name(&self) -> String {
        autorelease_pool(|| {
            // SAFETY: self is a live MTLDevice; `name` returns an autoreleased NSString,
            // consumed inside this pool.
            unsafe { objc::string_from_nsstring(msg!(id; self.as_ptr(), "name")) }
        })
    }

    pub fn max_threads_per_threadgroup(&self) -> MTLSize {
        // SAFETY: live MTLDevice; property `maxThreadsPerThreadgroup` returns MTLSize by value.
        unsafe { msg!(MTLSize; self.as_ptr(), "maxThreadsPerThreadgroup") }
    }

    /// Largest MTLBuffer this device can allocate, in bytes.
    pub fn max_buffer_length(&self) -> usize {
        // SAFETY: live MTLDevice; property `maxBufferLength` returns NSUInteger.
        unsafe { msg!(NSUInteger; self.as_ptr(), "maxBufferLength") }
    }

    pub fn recommended_max_working_set_size(&self) -> u64 {
        // SAFETY: live MTLDevice; property returns uint64_t.
        unsafe { msg!(u64; self.as_ptr(), "recommendedMaxWorkingSetSize") }
    }

    /// Whether this GPU supports `family` (`[MTLDevice supportsFamily:]`).
    pub fn supports_family(&self, family: GpuFamily) -> bool {
        // SAFETY: live MTLDevice; `supportsFamily:` takes MTLGPUFamily (NSInteger) and returns BOOL.
        unsafe { msg!(bool; self.as_ptr(), "supportsFamily:", family as NSInteger => NSInteger) }
    }

    pub fn new_command_queue(&self) -> Result<CommandQueue> {
        // SAFETY: live MTLDevice; `newCommandQueue` returns +1 or nil.
        unsafe { owned(msg!(id; self.as_ptr(), "newCommandQueue"), "newCommandQueue") }.map(CommandQueue)
    }

    /// Device buffer of at least one byte. Contents are unspecified: treat as uninitialised.
    pub fn new_buffer(&self, len: usize, options: ResourceOptions) -> Result<Buffer> {
        let max = self.max_buffer_length();
        if len > max {
            return Err(Error::InvalidArgument(format!("buffer length {len} exceeds device max_buffer_length ({max})")));
        }
        // SAFETY: live MTLDevice; (NSUInteger, MTLResourceOptions) -> +1 or nil.
        unsafe {
            owned(msg!(id; self.as_ptr(), "newBufferWithLength:options:",
                len.max(1) => NSUInteger, options.0 => NSUInteger), "newBufferWithLength:options:")
        }
        .map(Buffer)
    }

    /// Buffer initialised with a copy of `data`.
    pub fn new_buffer_with_data<T: Pod>(&self, data: &[T], options: ResourceOptions) -> Result<Buffer> {
        let bytes = core::mem::size_of_val(data);
        if bytes == 0 {
            return self.new_buffer(1, options);
        }
        let max = self.max_buffer_length();
        if bytes > max {
            return Err(Error::InvalidArgument(format!("buffer length {bytes} exceeds device max_buffer_length ({max})")));
        }
        // SAFETY: live MTLDevice; `data` is valid for `bytes` bytes and Metal copies them
        // before returning; signature (const void*, NSUInteger, MTLResourceOptions) -> +1 or nil.
        unsafe {
            owned(msg!(id; self.as_ptr(), "newBufferWithBytes:length:options:",
                data.as_ptr() as *const c_void => *const c_void, bytes => NSUInteger, options.0 => NSUInteger),
                "newBufferWithBytes:length:options:")
        }
        .map(Buffer)
    }

    /// Zero-copy wrap of page-aligned host memory. Ownership of `mem` moves to Metal: it is
    /// freed by a deallocator block when the last reference to the buffer (including
    /// in-flight command buffers) is released.
    pub fn new_buffer_no_copy(&self, mem: HostMem) -> Result<Buffer> {
        let (ptr, len) = (mem.ptr, mem.len);
        let max = self.max_buffer_length();
        if len > max {
            return Err(Error::InvalidArgument(format!("buffer length {len} exceeds device max_buffer_length ({max})")));
        }
        let dealloc = match mem.kind {
            MemKind::Anon => &block::HOSTMEM_UNMAP_ANON,
            MemKind::Mapped => &block::HOSTMEM_UNMAP,
        };
        // SAFETY: live MTLDevice. `ptr` is PAGE_SIZE-aligned and `len` a multiple of PAGE_SIZE
        // (HostMem invariant). The deallocator is a valid global block with signature
        // void(^)(void*, NSUInteger) that releases memory of `mem.kind`. Returns +1 or nil.
        let buf = unsafe {
            owned(msg!(id; self.as_ptr(), "newBufferWithBytesNoCopy:length:options:deallocator:",
                ptr as *mut c_void => *mut c_void,
                len => NSUInteger,
                ResourceOptions::SHARED.0 => NSUInteger,
                (dealloc as *const block::GlobalBlock) as id => id),
                "newBufferWithBytesNoCopy")
        }?;
        // Success: the deallocator block now owns the allocation. (On failure we returned
        // above and `mem` is freed normally by its Drop.)
        core::mem::forget(mem);
        Ok(Buffer(buf))
    }

    /// Compile MSL source. Bounds concurrent `MTLCompilerService` XPC calls to prevent daemon
    /// memory resets under heavy multi-threaded test suites, retrying once on transient XPC drops.
    pub fn new_library_with_source(&self, source: &str, opts: &CompileOptions) -> Result<Library> {
        for attempt in 0..2 {
            let res = {
                let _permit = CompilePermit::acquire();
                autorelease_pool(|| {
                    let src = objc::nsstring(source).ok_or(Error::ObjectCreation("NSString"))?;
                    let mut err: id = NIL;
                    // SAFETY: live MTLDevice, NSString and MTLCompileOptions; `err` is a valid
                    // out-pointer for an autoreleased NSError, read inside this pool.
                    let p = unsafe {
                        msg!(id; self.as_ptr(), "newLibraryWithSource:options:error:",
                            src.as_ptr() => id, opts.as_ptr() => id, &mut err as *mut id => *mut id)
                    };
                    // SAFETY: +1 or nil per the method's naming convention.
                    match unsafe { Id::from_owned(p) } {
                        Some(l) => Ok(Library(l)),
                        // SAFETY: `err` is nil or the NSError Metal stored.
                        None => Err(Error::ShaderCompile { log: unsafe { nserror_description(err) } }),
                    }
                })
            };
            match res {
                Err(Error::ShaderCompile { ref log })
                    if attempt == 0 && log.contains("XPC_ERROR_CONNECTION_INTERRUPTED") =>
                {
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
                other => return other,
            }
        }
        Err(Error::ObjectCreation("MTLLibrary"))
    }

    pub fn new_compute_pipeline(&self, f: &Function) -> Result<ComputePipeline> {
        for attempt in 0..2 {
            let res = {
                let _permit = CompilePermit::acquire();
                autorelease_pool(|| {
                    let mut err: id = NIL;
                    // SAFETY: live MTLDevice and MTLFunction; `err` is a valid out-pointer.
                    let p = unsafe {
                        msg!(id; self.as_ptr(), "newComputePipelineStateWithFunction:error:",
                            f.as_ptr() => id, &mut err as *mut id => *mut id)
                    };
                    // SAFETY: +1 or nil.
                    match unsafe { Id::from_owned(p) } {
                        Some(ps) => Ok(ComputePipeline(ps)),
                        None => Err(Error::PipelineCreation {
                            function: f.name(),
                            // SAFETY: `err` is nil or the NSError Metal stored.
                            message: unsafe { nserror_description(err) },
                        }),
                    }
                })
            };
            match res {
                Err(Error::PipelineCreation { ref message, .. })
                    if attempt == 0 && message.contains("XPC_ERROR_CONNECTION_INTERRUPTED") =>
                {
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
                other => return other,
            }
        }
        Err(Error::ObjectCreation("MTLComputePipelineState"))
    }

    /// Create (or load from `existing_path` if present) a `MTLBinaryArchive`.
    pub fn new_binary_archive(&self, existing_path: Option<&str>) -> Option<BinaryArchive> {
        autorelease_pool(|| {
            let cls = objc::class(c"MTLBinaryArchiveDescriptor")?;
            // SAFETY: `cls` is MTLBinaryArchiveDescriptor; `alloc`/`init` returns +1 or nil.
            let desc = unsafe { Id::from_owned(msg!(id; msg!(id; cls, "alloc"), "init")) }?;
            if let Some(p) = existing_path {
                let url = objc::file_url(p)?;
                // SAFETY: `desc` is a live MTLBinaryArchiveDescriptor and `url` is a live NSURL.
                unsafe { msg!((); desc.as_ptr(), "setUrl:", url.as_ptr() => id) };
            }
            let mut err: id = NIL;
            // SAFETY: `self` is a live MTLDevice, `desc` is a valid descriptor, `err` is an out-pointer.
            let p = unsafe {
                msg!(id; self.as_ptr(), "newBinaryArchiveWithDescriptor:error:",
                    desc.as_ptr() => id, &mut err as *mut id => *mut id)
            };
            // SAFETY: +1 or nil per `new*` convention.
            unsafe { Id::from_owned(p) }.map(BinaryArchive)
        })
    }

    /// Look up an already-archived pipeline for `f` inside `arch` without JIT compilation
    /// (`MTLPipelineOptionFailOnBinaryArchiveMiss = 4`). Caller must hold `arch`'s shard lock.
    fn lookup_archived_pipeline(&self, f: &Function, arch: &BinaryArchive) -> Option<ComputePipeline> {
        autorelease_pool(|| {
            let cls = objc::class(c"MTLComputePipelineDescriptor")?;
            let arr = objc::nsarray_one(arch.as_ptr())?;
            // SAFETY: `cls` is MTLComputePipelineDescriptor; `alloc`/`init` returns +1 or nil.
            let desc = unsafe { Id::from_owned(msg!(id; msg!(id; cls, "alloc"), "init")) }?;
            // SAFETY: live descriptor, function, and NSArray of MTLBinaryArchive.
            unsafe {
                msg!((); desc.as_ptr(), "setComputeFunction:", f.as_ptr() => id);
                msg!((); desc.as_ptr(), "setBinaryArchives:", arr.as_ptr() => id);
            }
            let mut err_hit: id = NIL;
            // SAFETY: serialized by caller's shard mutex; option 4 (`FailOnBinaryArchiveMiss`)
            // performs an archive lookup without JIT compilation; reflection is nullable.
            let hit = unsafe {
                msg!(id; self.as_ptr(), "newComputePipelineStateWithDescriptor:options:reflection:error:",
                    desc.as_ptr() => id, 4usize => NSUInteger, core::ptr::null_mut::<id>() => *mut id, &mut err_hit as *mut id => *mut id)
            };
            // SAFETY: +1 or nil.
            unsafe { Id::from_owned(hit) }.map(ComputePipeline)
        })
    }

    /// Compile `f` directly into `arch` once (`addComputePipelineFunctionsWithDescriptor:error:`).
    /// Caller must hold `arch`'s shard lock and a `CompilePermit`.
    fn add_pipeline_to_archive(&self, f: &Function, arch: &BinaryArchive) -> bool {
        for attempt in 0..2 {
            let (ok, interrupted) = autorelease_pool(|| {
                let Some(cls) = objc::class(c"MTLComputePipelineDescriptor") else { return (false, false) };
                // SAFETY: `cls` is MTLComputePipelineDescriptor; `alloc`/`init` returns +1 or nil.
                let Some(desc) = (unsafe { Id::from_owned(msg!(id; msg!(id; cls, "alloc"), "init")) }) else {
                    return (false, false);
                };
                // SAFETY: live descriptor and function.
                unsafe { msg!((); desc.as_ptr(), "setComputeFunction:", f.as_ptr() => id) };
                let mut add_err: id = NIL;
                // SAFETY: serialized by caller's shard mutex; live MTLBinaryArchive and descriptor.
                let added = unsafe {
                    msg!(bool; arch.as_ptr(), "addComputePipelineFunctionsWithDescriptor:error:",
                        desc.as_ptr() => id, &mut add_err as *mut id => *mut id)
                };
                if added {
                    (true, false)
                } else {
                    // SAFETY: `add_err` is nil or the autoreleased NSError Metal stored.
                    let log = unsafe { nserror_description(add_err) };
                    (false, log.contains("XPC_ERROR_CONNECTION_INTERRUPTED"))
                }
            });
            if ok {
                return true;
            }
            if attempt == 0 && interrupted {
                std::thread::sleep(std::time::Duration::from_millis(50));
                continue;
            }
            return false;
        }
        false
    }

    /// Create a compute pipeline for `f`, consulting the sharded `archive` first when provided.
    /// On a cache miss, compiles `f` once into its target shard (`addComputePipelineFunctions`)
    /// and materializes the `ComputePipeline` via `FailOnBinaryArchiveMiss` (avoiding double JIT
    /// compilation while allowing up to `ARCHIVE_SHARDS` shards to compile concurrently).
    pub fn new_compute_pipeline_with_archive(&self, f: &Function, archive: Option<&PipelineArchive>) -> Result<ComputePipeline> {
        let Some(pa) = archive else {
            return self.new_compute_pipeline(f);
        };
        let fname = f.name();
        let shard = pa.shard_for(&fname);
        if let Ok(guard) = shard.inner.lock()
            && let Some(ps) = self.lookup_archived_pipeline(f, &guard.0)
        {
            drop(guard);
            pa.hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(ps);
        }
        let permit = CompilePermit::acquire();
        if let Ok(mut guard) = shard.inner.lock() {
            if let Some(ps) = self.lookup_archived_pipeline(f, &guard.0) {
                drop(guard);
                drop(permit);
                pa.hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Ok(ps);
            }
            if self.add_pipeline_to_archive(f, &guard.0)
                && let Some(ps) = self.lookup_archived_pipeline(f, &guard.0)
            {
                guard.1 += 1;
                pa.dirty.fetch_add(1, std::sync::atomic::Ordering::Release);
                drop(guard);
                drop(permit);
                pa.misses.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Ok(ps);
            }
        }
        drop(permit);
        pa.misses.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.new_compute_pipeline(f)
    }
}

const ARCHIVE_SHARDS: usize = 8;

struct ArchiveShard {
    inner: std::sync::Mutex<(BinaryArchive, usize)>,
    path: std::path::PathBuf,
}

impl ArchiveShard {
    fn sub_dirty(dirty: &std::sync::atomic::AtomicUsize, flushed: usize) {
        let mut cur = dirty.load(std::sync::atomic::Ordering::Acquire);
        while let Err(actual) = dirty.compare_exchange_weak(
            cur,
            cur.saturating_sub(flushed),
            std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Acquire,
        ) {
            cur = actual;
        }
    }

    fn flush_blocking(&self, device: &Device, dirty: &std::sync::atomic::AtomicUsize) {
        let Ok(mut guard) = self.inner.lock() else { return };
        let pending = guard.1;
        if pending > 0 && guard.0.serialize_to_path(&self.path) {
            // Reopen from the serialized `.metallib` URL so Metal drops in-memory AIR collection state.
            if let Some(reopened) = self.path.to_str().and_then(|p| device.new_binary_archive(Some(p))) {
                guard.0 = reopened;
            }
            guard.1 = 0;
            Self::sub_dirty(dirty, pending);
        }
    }

    fn flush_try(&self, dirty: &std::sync::atomic::AtomicUsize) {
        let Ok(mut guard) = self.inner.try_lock() else { return };
        let pending = guard.1;
        if pending > 0 && guard.0.serialize_to_path(&self.path) {
            guard.1 = 0;
            Self::sub_dirty(dirty, pending);
        }
    }
}

/// Sharded, synchronized persistent `MTLBinaryArchive` set backed by `ARCHIVE_SHARDS` on-disk
/// `.metallib` files so parallel threads compile and read disjoint shards without contention.
pub struct PipelineArchive {
    device: Device,
    shards: Vec<ArchiveShard>,
    hits: std::sync::atomic::AtomicUsize,
    misses: std::sync::atomic::AtomicUsize,
    dirty: std::sync::atomic::AtomicUsize,
}

impl PipelineArchive {
    pub fn open(device: &Device, base_path: std::path::PathBuf) -> Option<Self> {
        // SAFETY: `device` is a live `MTLDevice`; `Id::retain` acquires an independent +1 reference.
        let dev_owned = unsafe { Id::retain(device.as_ptr()) }.map(Device)?;
        let parent = base_path.parent()?;
        let stem = base_path.file_stem()?.to_str()?;
        let mut shards = Vec::with_capacity(ARCHIVE_SHARDS);
        for idx in 0..ARCHIVE_SHARDS {
            let path = parent.join(format!("{stem}-s{idx}.metallib"));
            let existing = path.is_file().then(|| path.to_str()).flatten();
            let arch = device.new_binary_archive(existing).or_else(|| device.new_binary_archive(None))?;
            shards.push(ArchiveShard { inner: std::sync::Mutex::new((arch, 0)), path });
        }
        Some(Self {
            device: dev_owned,
            shards,
            hits: std::sync::atomic::AtomicUsize::new(0),
            misses: std::sync::atomic::AtomicUsize::new(0),
            dirty: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    fn shard_for(&self, func_name: &str) -> &ArchiveShard {
        let h = func_name
            .bytes()
            .fold(0xcbf2_9ce4_8422_2325u64, |acc, b| (acc ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3));
        &self.shards[(h as usize) % self.shards.len()]
    }

    /// Return `(hits, misses)` served by this archive instance.
    pub fn stats(&self) -> (usize, usize) {
        (
            self.hits.load(std::sync::atomic::Ordering::Relaxed),
            self.misses.load(std::sync::atomic::Ordering::Relaxed),
        )
    }

    /// Number of newly compiled PSOs awaiting on-disk `.metallib` serialization.
    #[inline]
    pub fn dirty_count(&self) -> usize {
        self.dirty.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Persist all dirty shards to disk atomically (0 mutex locks when clean).
    pub fn flush(&self) {
        if self.dirty_count() == 0 {
            return;
        }
        for s in &self.shards {
            s.flush_blocking(&self.device, &self.dirty);
        }
    }

    /// Non-blocking best-effort flush safe for `atexit` process teardown (`try_lock` only).
    pub fn flush_nonblocking(&self) {
        if self.dirty_count() == 0 {
            return;
        }
        for s in &self.shards {
            s.flush_try(&self.dirty);
        }
    }
}

impl BinaryArchive {
    /// Atomically serialize this binary archive to `path` via a unique temporary sibling + rename.
    pub fn serialize_to_path(&self, path: &std::path::Path) -> bool {
        static TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let Some(parent) = path.parent() else { return false };
        let _ = std::fs::create_dir_all(parent);
        let seq = TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp = parent.join(format!(
            ".{}.{}.{}.tmp",
            path.file_name().and_then(|s| s.to_str()).unwrap_or("archive.metallib"),
            std::process::id(),
            seq
        ));
        let Some(tmp_str) = tmp.to_str() else { return false };
        let ok = autorelease_pool(|| {
            let Some(url) = objc::file_url(tmp_str) else { return false };
            let mut err: id = NIL;
            // SAFETY: `self` is a live MTLBinaryArchive, `url` is a live file NSURL, `err` is an out-pointer.
            unsafe {
                msg!(bool; self.as_ptr(), "serializeToURL:error:",
                    url.as_ptr() => id, &mut err as *mut id => *mut id)
            }
        });
        if ok && std::fs::rename(&tmp, path).is_ok() {
            true
        } else {
            let _ = std::fs::remove_file(&tmp);
            false
        }
    }
}

/// MTLSize.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct MTLSize {
    pub width: usize,
    pub height: usize,
    pub depth: usize,
}

impl MTLSize {
    pub const fn new(width: usize, height: usize, depth: usize) -> Self {
        Self { width, height, depth }
    }
    pub const fn x(width: usize) -> Self {
        Self { width, height: 1, depth: 1 }
    }
}

/// MTLResourceOptions.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ResourceOptions(usize);

impl ResourceOptions {
    /// Shared storage, default CPU cache mode, default (tracked) hazard tracking.
    pub const SHARED: ResourceOptions = ResourceOptions(0);
}

fn max_concurrent_compiles() -> usize {
    static MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        std::thread::available_parallelism()
            .map(|n| (n.get() / 2).clamp(4, 12))
            .unwrap_or(8)
    })
}

struct CompilePermit;

impl CompilePermit {
    fn acquire() -> Self {
        let cap = max_concurrent_compiles();
        let (lock, cvar) = compile_gate();
        let mut active = lock.lock().unwrap_or_else(|e| e.into_inner());
        while *active >= cap {
            active = cvar.wait(active).unwrap_or_else(|e| e.into_inner());
        }
        *active += 1;
        Self
    }
}

impl Drop for CompilePermit {
    fn drop(&mut self) {
        let (lock, cvar) = compile_gate();
        let mut active = lock.lock().unwrap_or_else(|e| e.into_inner());
        *active = active.saturating_sub(1);
        cvar.notify_one();
    }
}

fn compile_gate() -> &'static (std::sync::Mutex<usize>, std::sync::Condvar) {
    static GATE: std::sync::OnceLock<(std::sync::Mutex<usize>, std::sync::Condvar)> =
        std::sync::OnceLock::new();
    GATE.get_or_init(|| (std::sync::Mutex::new(0), std::sync::Condvar::new()))
}
