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

use objc::{Id, id};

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

/// A completed command buffer's timestamps ([`CommandBuffer::timestamps`]), in seconds on the
/// host clock of [`sys::host_time`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct CommandBufferTimes {
    pub kernel_start: f64,
    pub kernel_end: f64,
    pub gpu_start: f64,
    pub gpu_end: f64,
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
handle!(/// `id<MTLBinaryArchive>`
    BinaryArchive);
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
// SAFETY: (Send audit) moving exclusive ownership of an MTLBinaryArchive across threads is safe;
// concurrent access is NOT `Sync` and is serialized by `PipelineArchive`'s `Mutex`.
unsafe impl Send for BinaryArchive {}
// SAFETY: see crate-level audit. The MTLBuffer object is thread-safe; its contents are only
// written through `&mut Buffer` (no Rust-vs-Rust races) and only ever copied through raw
// pointers as Pod bytes, so concurrent GPU access yields unspecified values, not UB.
unsafe impl Send for Buffer {}
// SAFETY: as above.
unsafe impl Sync for Buffer {}
// SAFETY: (Send audit) HostMem uniquely owns its allocation (no aliases exist), so moving
// it to another thread transfers exclusive ownership.
unsafe impl Send for HostMem {}
// SAFETY: (Send/Sync audit) ReadOnlyMap owns a hardware `PROT_READ` `MAP_PRIVATE` mapping that is
// never writable by CPU or bound to GPU, so moving or sharing read-only views across threads is race-free.
unsafe impl Send for ReadOnlyMap {}
// SAFETY: as above (`PROT_READ` immutable mapping).
unsafe impl Sync for ReadOnlyMap {}

mod buffer;
mod command;
mod compile;
mod device;

pub use buffer::{HOSTMEM_LIVE, HostMem, ReadOnlyMap};
pub use compile::{LanguageVersion, MathMode};
pub use device::{GpuFamily, MTLSize, PipelineArchive, ResourceOptions};

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::Ordering;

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
