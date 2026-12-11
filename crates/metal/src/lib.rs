//! Dependency-free RAII wrappers over the subset of Metal rustmlx needs.
//!
//! This crate is the only one in the workspace allowed to contain `unsafe` code. All raw
//! Objective-C interaction lives in the private [`objc`] module. The public API is safe
//! wrapper types only, with no raw object pointers.
//!
//! Ownership (Cocoa naming conventions):
//! - `new*`, `alloc`, `MTLCreate*` return +1 references, taken with `Id::from_owned`.
//! - Everything else (`commandBuffer`, `computeCommandEncoder`, ...) is autoreleased and
//!   retained with `Id::retain`, so lifetimes never depend on an enclosing pool.
//!
//! # Thread-safety audit (`Send`/`Sync` impls below)
//! Apple's Metal documentation describes `MTLDevice`, `MTLCommandQueue`, `MTLLibrary`,
//! `MTLFunction`, `MTLComputePipelineState` and `MTLBuffer` objects as safe to use from
//! multiple threads: devices and queues are explicitly thread-safe, and libraries, functions
//! and pipeline states are immutable after creation. `MTLCommandBuffer` and
//! `MTLComputeCommandEncoder` are NOT thread-safe, so [`CommandBuffer`] and
//! [`ComputeEncoder`] are neither `Send` nor `Sync`. Buffer *contents* are plain memory:
//! [`Buffer::write`] takes `&mut self`, so two Rust threads cannot race on them.
//!
//! GPU timelines are invisible to the borrow checker. A buffer bound to a command buffer
//! that has been committed but has not completed can still be read or written by the GPU
//! while [`Buffer::read`] / [`Buffer::write`] run. That is not memory-unsafe: the accessors
//! copy bytes through raw pointers, never hold references into the buffer, and accept only
//! [`Pod`] types, for which every bit pattern is valid. But the values are unspecified (torn
//! reads, or the GPU seeing partly written input). Callers must `commit_and_wait` first;
//! the rustmlx runtime always does. Type-enforced fencing is a roadmap item (docs/ROADMAP.md,
//! "Zero-copy CPU views").

// The FFI boundary: the one crate permitted to use `unsafe` (workspace lint opt-out).
// Every unsafe block carries a SAFETY comment (enforced by clippy::undocumented_unsafe_blocks).
#![allow(unsafe_code)]

mod block;
mod objc;
pub mod sys;

use core::ffi::c_void;
use core::sync::atomic::{AtomicIsize, Ordering};
use objc::{Id, NIL, NSInteger, NSUInteger, id, msg, nserror_description};

pub use objc::autoreleasepool as autorelease_pool;

#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {
    fn MTLCreateSystemDefaultDevice() -> id;
}

/// Apple silicon GPU page size; no-copy buffers must be aligned to and sized in multiples of it.
pub const PAGE_SIZE: usize = 16 * 1024;

// ---------------------------------------------------------------------------------------
// Errors

/// MTLCommandBufferStatus.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CommandBufferStatus {
    NotEnqueued,
    Enqueued,
    Committed,
    Scheduled,
    Completed,
    Error,
    Unknown(usize),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// No Metal device available.
    NoDevice,
    /// A Metal/Foundation constructor returned nil.
    ObjectCreation(&'static str),
    /// MSL compilation failed. `log` is the Metal compiler's diagnostic output.
    ShaderCompile { log: String },
    /// The compiled library has no function with this name.
    FunctionNotFound(String),
    /// Compute pipeline creation failed.
    PipelineCreation { function: String, message: String },
    /// A command buffer finished in a non-completed state.
    CommandBuffer { status: CommandBufferStatus, message: String },
    /// A buffer access outside `[0, len)` bytes.
    OutOfBounds { offset: usize, len: usize, capacity: usize },
    /// Host allocation failure.
    Allocation { bytes: usize },
    /// Valid request that the hardware/pipeline cannot satisfy.
    Unsupported(String),
    /// Caller error (shape mismatch, bad length, ...).
    InvalidArgument(String),
    /// A broken internal invariant (a bug in this workspace, never a caller error).
    Internal(String),
    /// Operating-system I/O failure (open, stat, mmap, read, write).
    Io(String),
    /// Malformed file contents (JSON, safetensors, tokenizer, model config).
    Format(String),
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Error::NoDevice => write!(f, "no Metal device available"),
            Error::ObjectCreation(what) => write!(f, "Metal returned nil from {what}"),
            Error::ShaderCompile { log } => write!(f, "MSL compilation failed:\n{log}"),
            Error::FunctionNotFound(n) => write!(f, "kernel function `{n}` not found in library"),
            Error::PipelineCreation { function, message } => write!(f, "pipeline for `{function}` failed: {message}"),
            Error::CommandBuffer { status, message } => write!(f, "command buffer {status:?}: {message}"),
            Error::OutOfBounds { offset, len, capacity } => {
                write!(f, "buffer access [{offset}, {offset}+{len}) out of bounds (capacity {capacity} bytes)")
            }
            Error::Allocation { bytes } => write!(f, "host allocation of {bytes} bytes failed"),
            Error::Unsupported(m) => write!(f, "unsupported: {m}"),
            Error::InvalidArgument(m) => write!(f, "invalid argument: {m}"),
            Error::Internal(m) => write!(f, "internal error: {m}"),
            Error::Io(m) => write!(f, "I/O error: {m}"),
            Error::Format(m) => write!(f, "malformed input: {m}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = core::result::Result<T, Error>;

/// Take a +1 reference or report which constructor returned nil.
///
/// # Safety
/// `p` must be nil or a valid object whose +1 reference is transferred to us.
unsafe fn owned(p: id, what: &'static str) -> Result<Id> {
    // SAFETY: forwarded caller contract.
    unsafe { Id::from_owned(p) }.ok_or(Error::ObjectCreation(what))
}

// ---------------------------------------------------------------------------------------
// Plain-old-data marker for safe host <-> buffer copies

mod sealed {
    pub trait Sealed {}
}

/// Types for which every bit pattern is a valid value and that have no padding, so bytes
/// can be copied in and out of GPU memory without `unsafe` at the call site.
/// Sealed: implemented only for primitive numeric types.
pub trait Pod: Copy + sealed::Sealed + 'static {}

macro_rules! pod {
    ($($t:ty),*) => { $(impl sealed::Sealed for $t {} impl Pod for $t {})* };
}
pod!(u8, u16, u32, u64, i8, i16, i32, i64, f32, f64, usize, isize);

// ---------------------------------------------------------------------------------------
// Handles

macro_rules! handle {
    ($(#[$m:meta])* $name:ident) => {
        $(#[$m])*
        #[derive(Debug)]
        pub struct $name(Id);
        impl $name {
            pub(crate) fn as_ptr(&self) -> id {
                self.0.as_ptr()
            }
        }
    };
}

handle!(/// `id<MTLDevice>`
    Device);
handle!(/// `id<MTLCommandQueue>`
    CommandQueue);
handle!(/// `id<MTLBuffer>` (shared storage unless created otherwise).
    Buffer);
handle!(/// `id<MTLLibrary>`
    Library);
handle!(/// `id<MTLFunction>`
    Function);
handle!(/// `id<MTLComputePipelineState>`
    ComputePipeline);
handle!(/// `id<MTLCommandBuffer>`. Not `Send`/`Sync` (Metal: not thread-safe).
    CommandBuffer);
/// `id<MTLComputeCommandEncoder>`. Not `Send`/`Sync` (Metal: not thread-safe).
///
/// RAII: Metal aborts the process (`failed assertion 'Command encoder released without
/// endEncoding'`) if an encoder is released while still open, so `Drop` ends it if the
/// owner did not. `end_encoding` is idempotent.
#[derive(Debug)]
pub struct ComputeEncoder {
    id: Id,
    ended: core::cell::Cell<bool>,
}

impl ComputeEncoder {
    pub(crate) fn as_ptr(&self) -> id {
        self.id.as_ptr()
    }
}

impl Drop for ComputeEncoder {
    fn drop(&mut self) {
        self.end_encoding();
    }
}
handle!(/// `MTLCompileOptions`
    CompileOptions);

// SAFETY: see the crate-level thread-safety audit. Each of these Metal object types is
// documented as usable from multiple threads; the wrappers expose no interior raw state.
unsafe impl Send for Device {}
// SAFETY: see crate-level audit (MTLDevice is thread-safe).
unsafe impl Sync for Device {}
// SAFETY: see crate-level audit (MTLCommandQueue is thread-safe).
unsafe impl Send for CommandQueue {}
// SAFETY: see crate-level audit (MTLCommandQueue is thread-safe).
unsafe impl Sync for CommandQueue {}
// SAFETY: see crate-level audit (MTLLibrary is immutable after creation).
unsafe impl Send for Library {}
// SAFETY: see crate-level audit (MTLLibrary is immutable after creation).
unsafe impl Sync for Library {}
// SAFETY: see crate-level audit (MTLFunction is immutable after creation).
unsafe impl Send for Function {}
// SAFETY: see crate-level audit (MTLFunction is immutable after creation).
unsafe impl Sync for Function {}
// SAFETY: see crate-level audit (pipeline states are immutable after creation).
unsafe impl Send for ComputePipeline {}
// SAFETY: see crate-level audit (pipeline states are immutable after creation).
unsafe impl Sync for ComputePipeline {}
// SAFETY: see crate-level audit. The MTLBuffer object is thread-safe; its contents are only
// written through `&mut Buffer` (no Rust-vs-Rust races) and only ever copied through raw
// pointers as Pod bytes, so concurrent GPU access yields unspecified values, not UB.
unsafe impl Send for Buffer {}
// SAFETY: as above.
unsafe impl Sync for Buffer {}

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

    pub fn new_command_queue(&self) -> Result<CommandQueue> {
        // SAFETY: live MTLDevice; `newCommandQueue` returns +1 or nil.
        unsafe { owned(msg!(id; self.as_ptr(), "newCommandQueue"), "newCommandQueue") }.map(CommandQueue)
    }

    /// Device buffer of at least one byte. Contents are unspecified: treat as uninitialised.
    pub fn new_buffer(&self, len: usize, options: ResourceOptions) -> Result<Buffer> {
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
        let dealloc = match mem.kind {
            MemKind::Heap => &block::HOSTMEM_DEALLOC,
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

    /// Compile MSL source. On failure the error carries the compiler log.
    pub fn new_library_with_source(&self, source: &str, opts: &CompileOptions) -> Result<Library> {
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
    }

    pub fn new_compute_pipeline(&self, f: &Function) -> Result<ComputePipeline> {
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

/// MTLLanguageVersion.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct LanguageVersion(usize);

impl LanguageVersion {
    pub const V3_2: LanguageVersion = LanguageVersion((3 << 16) + 2);
}

/// MTLMathMode.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(isize)]
pub enum MathMode {
    Safe = 0,
    Relaxed = 1,
    Fast = 2,
}

impl CompileOptions {
    /// The project-wide FP contract (docs/FP_CONTRACT.md): safe math mode, precise
    /// library functions, pinned language version.
    pub fn bit_exact() -> Result<Self> {
        let o = Self::new()?;
        o.set_math_mode(MathMode::Safe);
        o.set_precise_fp_functions(true);
        o.set_language_version(LanguageVersion::V3_2);
        Ok(o)
    }

    /// Metal's default options (fast math on, contraction allowed). Probes only.
    pub fn new() -> Result<Self> {
        let cls = objc::class(c"MTLCompileOptions").ok_or(Error::ObjectCreation("MTLCompileOptions class"))?;
        // SAFETY: `cls` is the MTLCompileOptions class; alloc -> +1 uninitialised, init
        // consumes it and returns +1 or nil.
        unsafe {
            let a: id = msg!(id; cls, "alloc");
            owned(msg!(id; a, "init"), "MTLCompileOptions init")
        }
        .map(CompileOptions)
    }

    pub fn set_math_mode(&self, m: MathMode) {
        // SAFETY: live MTLCompileOptions; setter takes MTLMathMode (NSInteger).
        unsafe { msg!((); self.as_ptr(), "setMathMode:", m as NSInteger => NSInteger) };
    }

    pub fn set_precise_fp_functions(&self, precise: bool) {
        // SAFETY: live MTLCompileOptions; setter takes MTLMathFloatingPointFunctions (NSInteger).
        unsafe { msg!((); self.as_ptr(), "setMathFloatingPointFunctions:", precise as NSInteger => NSInteger) };
    }

    pub fn set_language_version(&self, v: LanguageVersion) {
        // SAFETY: live MTLCompileOptions; setter takes MTLLanguageVersion (NSUInteger).
        unsafe { msg!((); self.as_ptr(), "setLanguageVersion:", v.0 => NSUInteger) };
    }
}

impl Library {
    pub fn function(&self, name: &str) -> Result<Function> {
        autorelease_pool(|| {
            let n = objc::nsstring(name).ok_or(Error::ObjectCreation("NSString"))?;
            // SAFETY: live MTLLibrary and NSString; `newFunctionWithName:` returns +1 or nil.
            let p = unsafe { msg!(id; self.as_ptr(), "newFunctionWithName:", n.as_ptr() => id) };
            // SAFETY: +1 or nil.
            unsafe { Id::from_owned(p) }.map(Function).ok_or_else(|| Error::FunctionNotFound(name.to_string()))
        })
    }
}

impl Function {
    pub fn name(&self) -> String {
        autorelease_pool(|| {
            // SAFETY: live MTLFunction; `name` returns an autoreleased NSString used in-pool.
            unsafe { objc::string_from_nsstring(msg!(id; self.as_ptr(), "name")) }
        })
    }
}

impl ComputePipeline {
    pub fn max_total_threads_per_threadgroup(&self) -> usize {
        // SAFETY: live pipeline state; property returns NSUInteger.
        unsafe { msg!(NSUInteger; self.as_ptr(), "maxTotalThreadsPerThreadgroup") }
    }

    pub fn thread_execution_width(&self) -> usize {
        // SAFETY: live pipeline state; property returns NSUInteger.
        unsafe { msg!(NSUInteger; self.as_ptr(), "threadExecutionWidth") }
    }
}

impl Buffer {
    fn contents(&self) -> *mut u8 {
        // SAFETY: live MTLBuffer; `contents` returns the CPU address of shared storage
        // (valid for `len()` bytes while the buffer lives).
        unsafe { msg!(*mut c_void; self.as_ptr(), "contents") as *mut u8 }
    }

    /// Size in bytes.
    pub fn len(&self) -> usize {
        // SAFETY: live MTLBuffer; property returns NSUInteger.
        unsafe { msg!(NSUInteger; self.as_ptr(), "length") }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn check(&self, byte_offset: usize, bytes: usize) -> Result<()> {
        let cap = self.len();
        match byte_offset.checked_add(bytes) {
            Some(end) if end <= cap => Ok(()),
            _ => Err(Error::OutOfBounds { offset: byte_offset, len: bytes, capacity: cap }),
        }
    }

    /// Copy `dst.len()` elements starting at element `offset` out of the buffer.
    /// Values written by GPU work that has not completed are unspecified (never UB:
    /// see the crate-level thread-safety notes).
    pub fn read<T: Pod>(&self, offset: usize, dst: &mut [T]) -> Result<()> {
        let bytes = core::mem::size_of_val(dst);
        let off = offset.checked_mul(size_of::<T>()).ok_or(Error::OutOfBounds { offset, len: bytes, capacity: self.len() })?;
        self.check(off, bytes)?;
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: [off, off+bytes) is within the buffer (checked). `T: Pod` means any bytes
        // form a valid `T`. `dst` is an exclusive Rust slice that cannot overlap Metal's
        // allocation. A byte copy imposes no alignment requirement on the source.
        unsafe { core::ptr::copy_nonoverlapping(self.contents().add(off), dst.as_mut_ptr() as *mut u8, bytes) };
        Ok(())
    }

    /// Read `len` elements starting at element `offset` into a new Vec.
    pub fn to_vec<T: Pod + Default>(&self, offset: usize, len: usize) -> Result<Vec<T>> {
        let mut v = vec![T::default(); len];
        self.read(offset, &mut v)?;
        Ok(v)
    }

    /// Copy `src` into the buffer at element `offset`. `&mut self` excludes concurrent Rust
    /// access; GPU work still in flight on this buffer must be awaited by the caller first
    /// (see the crate-level thread-safety notes).
    pub fn write<T: Pod>(&mut self, offset: usize, src: &[T]) -> Result<()> {
        let bytes = core::mem::size_of_val(src);
        let off = offset.checked_mul(size_of::<T>()).ok_or(Error::OutOfBounds { offset, len: bytes, capacity: self.len() })?;
        self.check(off, bytes)?;
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: range checked as in `read`; `src` cannot overlap Metal's allocation.
        unsafe { core::ptr::copy_nonoverlapping(src.as_ptr() as *const u8, self.contents().add(off), bytes) };
        Ok(())
    }
}

impl CommandQueue {
    pub fn command_buffer(&self) -> Result<CommandBuffer> {
        // SAFETY: live MTLCommandQueue; `commandBuffer` returns an autoreleased object or nil,
        // which we retain.
        unsafe { Id::retain(msg!(id; self.as_ptr(), "commandBuffer")) }
            .map(CommandBuffer)
            .ok_or(Error::ObjectCreation("commandBuffer"))
    }
}

impl CommandBuffer {
    pub fn compute_encoder(&self) -> Result<ComputeEncoder> {
        // SAFETY: live MTLCommandBuffer; returns an autoreleased encoder or nil (retained).
        unsafe { Id::retain(msg!(id; self.as_ptr(), "computeCommandEncoder")) }
            .map(|id| ComputeEncoder { id, ended: core::cell::Cell::new(false) })
            .ok_or(Error::ObjectCreation("computeCommandEncoder"))
    }

    /// A compute encoder whose dispatches may overlap (`MTLDispatchTypeConcurrent`): the
    /// caller orders dependent dispatches with [`ComputeEncoder::memory_barrier_buffers`].
    pub fn compute_encoder_concurrent(&self) -> Result<ComputeEncoder> {
        const MTL_DISPATCH_TYPE_CONCURRENT: NSUInteger = 1;
        // SAFETY: live MTLCommandBuffer; (MTLDispatchType = NSUInteger); returns an
        // autoreleased encoder or nil (retained).
        unsafe { Id::retain(msg!(id; self.as_ptr(), "computeCommandEncoderWithDispatchType:", MTL_DISPATCH_TYPE_CONCURRENT => NSUInteger)) }
            .map(|id| ComputeEncoder { id, ended: core::cell::Cell::new(false) })
            .ok_or(Error::ObjectCreation("computeCommandEncoderWithDispatchType"))
    }

    pub fn commit(&self) {
        // SAFETY: live MTLCommandBuffer; `commit` takes no arguments.
        unsafe { msg!((); self.as_ptr(), "commit") };
    }

    pub fn wait_until_completed(&self) {
        // SAFETY: live MTLCommandBuffer; `waitUntilCompleted` blocks and takes no arguments.
        unsafe { msg!((); self.as_ptr(), "waitUntilCompleted") };
    }

    pub fn status(&self) -> CommandBufferStatus {
        // SAFETY: live MTLCommandBuffer; `status` returns MTLCommandBufferStatus (NSUInteger).
        match unsafe { msg!(NSUInteger; self.as_ptr(), "status") } {
            0 => CommandBufferStatus::NotEnqueued,
            1 => CommandBufferStatus::Enqueued,
            2 => CommandBufferStatus::Committed,
            3 => CommandBufferStatus::Scheduled,
            4 => CommandBufferStatus::Completed,
            5 => CommandBufferStatus::Error,
            n => CommandBufferStatus::Unknown(n),
        }
    }

    /// GPU execution time of a completed command buffer, in seconds
    /// (`GPUEndTime - GPUStartTime`); 0 before completion.
    pub fn gpu_time(&self) -> f64 {
        // SAFETY: live MTLCommandBuffer; both properties return CFTimeInterval (double).
        let (start, end) = unsafe { (msg!(f64; self.as_ptr(), "GPUStartTime"), msg!(f64; self.as_ptr(), "GPUEndTime")) };
        (end - start).max(0.0)
    }

    /// Commit, block until done, and surface GPU-side errors.
    pub fn commit_and_wait(&self) -> Result<()> {
        self.commit();
        self.wait()
    }

    /// Block until a committed command buffer is done, and surface GPU-side errors.
    pub fn wait(&self) -> Result<()> {
        self.wait_until_completed();
        match self.status() {
            CommandBufferStatus::Completed => Ok(()),
            status => {
                let message = autorelease_pool(|| {
                    // SAFETY: live MTLCommandBuffer; `error` returns an autoreleased NSError
                    // or nil, consumed inside this pool.
                    unsafe { nserror_description(msg!(id; self.as_ptr(), "error")) }
                });
                Err(Error::CommandBuffer { status, message })
            }
        }
    }
}

impl ComputeEncoder {
    pub fn set_pipeline(&self, p: &ComputePipeline) {
        // SAFETY: live encoder and pipeline (the encoder retains it).
        unsafe { msg!((); self.as_ptr(), "setComputePipelineState:", p.as_ptr() => id) };
    }

    /// Bind `buf` at `index`, starting `offset` bytes in.
    pub fn set_buffer(&self, index: usize, buf: &Buffer, offset: usize) {
        // SAFETY: live encoder and buffer (the encoder retains it); (id, NSUInteger, NSUInteger).
        unsafe {
            msg!((); self.as_ptr(), "setBuffer:offset:atIndex:",
                buf.as_ptr() => id, offset => NSUInteger, index => NSUInteger)
        };
    }

    /// Inline constant bytes (< 4 KiB), copied by Metal at call time.
    pub fn set_bytes(&self, index: usize, bytes: &[u8]) {
        // SAFETY: live encoder; `bytes` is valid for its length and copied immediately.
        unsafe {
            msg!((); self.as_ptr(), "setBytes:length:atIndex:",
                bytes.as_ptr() as *const c_void => *const c_void, bytes.len() => NSUInteger, index => NSUInteger)
        };
    }

    /// Inline a single plain value.
    pub fn set_value<T: Pod>(&self, index: usize, value: T) {
        let bytes = core::slice::from_ref(&value);
        // SAFETY: as in `set_bytes`; `T: Pod` has no padding, so all bytes are initialised.
        unsafe {
            msg!((); self.as_ptr(), "setBytes:length:atIndex:",
                bytes.as_ptr() as *const c_void => *const c_void, size_of::<T>() => NSUInteger, index => NSUInteger)
        };
    }

    pub fn set_threadgroup_memory_length(&self, index: usize, len: usize) {
        // SAFETY: live encoder; (NSUInteger, NSUInteger).
        unsafe { msg!((); self.as_ptr(), "setThreadgroupMemoryLength:atIndex:", len => NSUInteger, index => NSUInteger) };
    }

    pub fn dispatch_threadgroups(&self, groups: MTLSize, threads_per_group: MTLSize) {
        // SAFETY: live encoder; (MTLSize, MTLSize) by value.
        unsafe {
            msg!((); self.as_ptr(), "dispatchThreadgroups:threadsPerThreadgroup:",
                groups => MTLSize, threads_per_group => MTLSize)
        };
    }

    /// Every buffer write of the dispatches encoded before this call is visible to the
    /// dispatches encoded after it, which start only once those finish
    /// (`memoryBarrierWithScope:MTLBarrierScopeBuffers`; for concurrent encoders).
    pub fn memory_barrier_buffers(&self) {
        const MTL_BARRIER_SCOPE_BUFFERS: NSUInteger = 1;
        // SAFETY: live encoder; (MTLBarrierScope = NSUInteger).
        unsafe { msg!((); self.as_ptr(), "memoryBarrierWithScope:", MTL_BARRIER_SCOPE_BUFFERS => NSUInteger) };
    }

    /// Non-uniform grid dispatch (supported on all Apple silicon).
    pub fn dispatch_threads(&self, threads: MTLSize, threads_per_group: MTLSize) {
        // SAFETY: live encoder; (MTLSize, MTLSize) by value.
        unsafe {
            msg!((); self.as_ptr(), "dispatchThreads:threadsPerThreadgroup:",
                threads => MTLSize, threads_per_group => MTLSize)
        };
    }

    /// End encoding. Idempotent (a second `endEncoding` would itself be a Metal error).
    pub fn end_encoding(&self) {
        if self.ended.replace(true) {
            return;
        }
        // SAFETY: live encoder that has not been ended yet; no arguments.
        unsafe { msg!((); self.as_ptr(), "endEncoding") };
    }
}

// ---------------------------------------------------------------------------------------
// Host memory for zero-copy buffers

/// Number of live [`HostMem`] allocations (including ones owned by no-copy buffers).
pub static HOSTMEM_LIVE: AtomicIsize = AtomicIsize::new(0);

/// Page-aligned host memory that can be handed to [`Device::new_buffer_no_copy`]: either a
/// zero-initialised heap allocation or a private (copy-on-write) file mapping.
/// Invariant: `ptr` is PAGE_SIZE-aligned, `len` is a non-zero multiple of PAGE_SIZE, every
/// byte is initialised, and the memory is uniquely owned (released per `kind`).
pub struct HostMem {
    ptr: *mut u8,
    len: usize,
    kind: MemKind,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum MemKind {
    /// Global allocator, `Layout(len, PAGE_SIZE)`.
    Heap,
    /// `mmap(MAP_PRIVATE)`; released with `munmap(ptr, len)`.
    Mapped,
}

// SAFETY: (Send audit) HostMem uniquely owns its allocation (no aliases exist), so moving
// it to another thread transfers exclusive ownership.
unsafe impl Send for HostMem {}

impl HostMem {
    /// Allocate at least `bytes` (rounded up to [`PAGE_SIZE`]), zero-initialised.
    pub fn zeroed(bytes: usize) -> Result<Self> {
        let len = bytes.max(1).div_ceil(PAGE_SIZE).checked_mul(PAGE_SIZE).ok_or(Error::Allocation { bytes })?;
        let layout = std::alloc::Layout::from_size_align(len, PAGE_SIZE).map_err(|_| Error::Allocation { bytes: len })?;
        // SAFETY: `layout` has non-zero size.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(Error::Allocation { bytes: len });
        }
        HOSTMEM_LIVE.fetch_add(1, Ordering::Relaxed);
        Ok(HostMem { ptr, len, kind: MemKind::Heap })
    }

    /// Map a whole file privately (copy-on-write: writes never reach the file), padded to a
    /// multiple of [`PAGE_SIZE`]; the padding reads as zero.
    ///
    /// The file must not be modified or truncated while mapped: pages not yet copied are
    /// read from the file, so another writer could change them, and truncation makes
    /// access raise SIGBUS. (The same contract as every mmap-based loader; this
    /// workspace's own writers replace files by rename, which leaves mappings intact.) Returns the mapping and the
    /// file's length in bytes. Errors if the file is empty, or if the VM page size is not
    /// PAGE_SIZE (the padding would then reach past the file's last page).
    pub fn map_file(file: &std::fs::File) -> Result<(Self, usize)> {
        let file_len = file.metadata().map_err(|e| Error::Io(format!("stat: {e}")))?.len();
        let file_len = usize::try_from(file_len).map_err(|_| Error::Unsupported("file larger than the address space".into()))?;
        if file_len == 0 {
            return Err(Error::InvalidArgument("cannot map an empty file".into()));
        }
        if sys::vm_page_size() != Some(PAGE_SIZE) {
            return Err(Error::Unsupported(format!("VM page size {:?} != {PAGE_SIZE}", sys::vm_page_size())));
        }
        let len = file_len.div_ceil(PAGE_SIZE).checked_mul(PAGE_SIZE).ok_or(Error::Allocation { bytes: file_len })?;
        let ptr = sys::map_private(file, len)?;
        HOSTMEM_LIVE.fetch_add(1, Ordering::Relaxed);
        Ok((HostMem { ptr, len, kind: MemKind::Mapped }, file_len))
    }

    /// Read a whole file into a new heap allocation at byte `shift` (zero before and after).
    /// Returns the allocation and the file's length.
    pub fn read_file(file: &mut std::fs::File, shift: usize) -> Result<(Self, usize)> {
        use std::io::{Read, Seek};
        let file_len = file.metadata().map_err(|e| Error::Io(format!("stat: {e}")))?.len();
        let file_len = usize::try_from(file_len).map_err(|_| Error::Unsupported("file larger than the address space".into()))?;
        let mut mem = HostMem::zeroed(shift.checked_add(file_len).ok_or(Error::Allocation { bytes: file_len })?)?;
        file.seek(std::io::SeekFrom::Start(0)).map_err(|e| Error::Io(format!("seek: {e}")))?;
        file.read_exact(&mut mem.as_mut_slice::<u8>()[shift..shift + file_len]).map_err(|e| Error::Io(format!("read: {e}")))?;
        Ok((mem, file_len))
    }

    /// Size in bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice<T: Pod>(&self) -> &[T] {
        // SAFETY: `ptr` is valid for `len` initialised bytes (zeroed, or file contents and
        // zero padding within the file's last page), PAGE_SIZE-aligned
        // (>= align_of::<T>() for every Pod type), any bytes are a valid `T`, and `&self`
        // prevents concurrent mutation.
        unsafe { core::slice::from_raw_parts(self.ptr as *const T, self.len / size_of::<T>()) }
    }

    pub fn as_mut_slice<T: Pod>(&mut self) -> &mut [T] {
        // SAFETY: as in `as_slice`, and `&mut self` makes this the only reference.
        unsafe { core::slice::from_raw_parts_mut(self.ptr as *mut T, self.len / size_of::<T>()) }
    }
}

impl Drop for HostMem {
    fn drop(&mut self) {
        match self.kind {
            MemKind::Heap => {
                if let Ok(layout) = std::alloc::Layout::from_size_align(self.len, PAGE_SIZE) {
                    // SAFETY: allocated in `zeroed` with exactly this layout, freed once.
                    unsafe { std::alloc::dealloc(self.ptr, layout) };
                    HOSTMEM_LIVE.fetch_sub(1, Ordering::Relaxed);
                }
            }
            MemKind::Mapped => {
                sys::unmap(self.ptr, self.len);
                HOSTMEM_LIVE.fetch_sub(1, Ordering::Relaxed);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_mapping_and_reading() {
        let p = std::env::temp_dir().join(format!("rustmlx-metal-{}.bin", std::process::id()));
        let data: Vec<u8> = (0..PAGE_SIZE + 5).map(|i| (i % 251) as u8).collect();
        std::fs::write(&p, &data).unwrap();
        let mut f = std::fs::File::open(&p).unwrap();
        let live = HOSTMEM_LIVE.load(Ordering::SeqCst);
        let (m, len) = HostMem::map_file(&f).unwrap();
        assert_eq!((len, m.len()), (data.len(), 2 * PAGE_SIZE));
        assert_eq!(&m.as_slice::<u8>()[..len], &data[..]);
        assert!(m.as_slice::<u8>()[len..].iter().all(|&b| b == 0), "padding reads as zero");
        let (r, len2) = HostMem::read_file(&mut f, 3).unwrap();
        assert_eq!(len2, data.len());
        assert_eq!(&r.as_slice::<u8>()[3..3 + len2], &data[..]);
        assert_eq!(&r.as_slice::<u8>()[..3], &[0, 0, 0]);
        // a mapping handed to Metal is unmapped by the deallocator block
        let dev = Device::system_default().unwrap();
        let buf = dev.new_buffer_no_copy(m).unwrap();
        assert_eq!(buf.to_vec::<u8>(PAGE_SIZE, 5).unwrap(), &data[PAGE_SIZE..]);
        drop((buf, r));
        assert_eq!(HOSTMEM_LIVE.load(Ordering::SeqCst), live);
        assert!(HostMem::map_file(&std::fs::File::create(&p).unwrap()).is_err(), "empty file");
        std::fs::remove_file(&p).ok();
    }

    /// Permanent regression guard: dropping an open encoder must not abort the process
    /// (Metal asserts in -[_MTLCommandEncoder dealloc] without endEncoding).
    #[test]
    fn dropping_an_open_encoder_is_safe_and_end_is_idempotent() {
        let dev = Device::system_default().unwrap();
        let q = dev.new_command_queue().unwrap();
        {
            let cb = q.command_buffer().unwrap();
            let enc = cb.compute_encoder().unwrap();
            drop(enc); // never ended explicitly
        }
        let cb = q.command_buffer().unwrap();
        let enc = cb.compute_encoder().unwrap();
        enc.end_encoding();
        enc.end_encoding(); // no-op
        drop(enc);
        cb.commit_and_wait().unwrap();
    }
}
