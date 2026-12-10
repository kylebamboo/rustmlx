//! Safe(ish), dependency-free RAII wrappers over the subset of Metal we need.
//!
//! Ownership rules (Cocoa naming conventions):
//! - `new*`, `alloc`, `MTLCreate*` return +1 → [`Id::from_owned`].
//! - Everything else (`commandBuffer`, `computeCommandEncoder`, `name`, ...) is
//!   autoreleased → we retain it with [`Id::from_retained_autoreleased`] so that
//!   lifetimes never depend on an enclosing pool.

use core::ffi::c_void;
use objc_sys::{BOOL, Id, NIL, NSInteger, NSUInteger, autoreleasepool, id, msg, nserror_description};

pub use objc_sys::autoreleasepool as autorelease_pool;

#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {
    fn MTLCreateSystemDefaultDevice() -> id;
}

/// Apple silicon GPU page size; no-copy buffers must be aligned to and sized in multiples of it.
pub const PAGE_SIZE: usize = 16 * 1024;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct MTLSize {
    pub width: NSUInteger,
    pub height: NSUInteger,
    pub depth: NSUInteger,
}

impl MTLSize {
    pub const fn new(width: usize, height: usize, depth: usize) -> Self {
        Self { width, height, depth }
    }
    pub const fn x(width: usize) -> Self {
        Self { width, height: 1, depth: 1 }
    }
}

/// MTLResourceOptions. Shared storage + default CPU cache + default hazard tracking = 0.
pub mod resource {
    pub const STORAGE_MODE_SHARED: usize = 0 << 4;
    pub const STORAGE_MODE_PRIVATE: usize = 2 << 4;
    pub const HAZARD_TRACKING_UNTRACKED: usize = 1 << 8;
}

/// MTLLanguageVersion values.
pub mod lang {
    pub const V3_2: usize = (3 << 16) + 2;
    pub const V4_0: usize = (4 << 16) + 0;
}

#[derive(Debug)]
pub struct Error(pub String);
impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}
pub type Result<T> = core::result::Result<T, Error>;

macro_rules! handle {
    ($name:ident) => {
        #[derive(Debug)]
        pub struct $name(Id);
        impl $name {
            pub fn as_ptr(&self) -> id {
                self.0.as_ptr()
            }
        }
    };
}

handle!(Device);
handle!(CommandQueue);
handle!(Buffer);
handle!(Library);
handle!(Function);
handle!(ComputePipeline);
handle!(CommandBuffer);
handle!(ComputeEncoder);
handle!(CompileOptions);

// Metal documents device, queue, library, function and pipeline objects as thread-safe.
unsafe impl Send for Device {}
unsafe impl Sync for Device {}
unsafe impl Send for CommandQueue {}
unsafe impl Sync for CommandQueue {}
unsafe impl Send for Library {}
unsafe impl Sync for Library {}
unsafe impl Send for Function {}
unsafe impl Sync for Function {}
unsafe impl Send for ComputePipeline {}
unsafe impl Sync for ComputePipeline {}
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Device {
    pub fn system_default() -> Option<Device> {
        unsafe { Id::from_owned(MTLCreateSystemDefaultDevice()) }.map(Device)
    }

    pub fn name(&self) -> String {
        autoreleasepool(|| unsafe { objc_sys::string_from_nsstring(msg!(id; self.as_ptr(), "name")) })
    }

    pub fn max_threads_per_threadgroup(&self) -> MTLSize {
        unsafe { msg!(MTLSize; self.as_ptr(), "maxThreadsPerThreadgroup") }
    }

    pub fn recommended_max_working_set_size(&self) -> u64 {
        unsafe { msg!(u64; self.as_ptr(), "recommendedMaxWorkingSetSize") }
    }

    pub fn new_command_queue(&self) -> CommandQueue {
        let p = unsafe { msg!(id; self.as_ptr(), "newCommandQueue") };
        CommandQueue(unsafe { Id::from_owned(p) }.expect("newCommandQueue returned nil"))
    }

    /// Device-allocated buffer. Contents are unspecified: treat as uninitialised.
    pub fn new_buffer(&self, len: usize, options: usize) -> Buffer {
        let p = unsafe { msg!(id; self.as_ptr(), "newBufferWithLength:options:",
            len.max(1) => NSUInteger, options => NSUInteger) };
        Buffer(unsafe { Id::from_owned(p) }.expect("newBufferWithLength returned nil"))
    }

    /// Buffer initialised with a copy of `data`.
    pub fn new_buffer_with_data<T: Copy>(&self, data: &[T], options: usize) -> Buffer {
        let bytes = core::mem::size_of_val(data);
        if bytes == 0 {
            return self.new_buffer(1, options);
        }
        let p = unsafe { msg!(id; self.as_ptr(), "newBufferWithBytes:length:options:",
            data.as_ptr() as *const c_void => *const c_void, bytes => NSUInteger, options => NSUInteger) };
        Buffer(unsafe { Id::from_owned(p) }.expect("newBufferWithBytes returned nil"))
    }

    /// Zero-copy wrap of page-aligned host memory. Ownership of `mem` moves to Metal: it is
    /// freed by a deallocator block when the last reference to the buffer (including
    /// in-flight command buffers) is released.
    pub fn new_buffer_no_copy(&self, mem: HostMem) -> Buffer {
        let p = unsafe { msg!(id; self.as_ptr(), "newBufferWithBytesNoCopy:length:options:deallocator:",
            mem.ptr as *mut c_void => *mut c_void,
            mem.len => NSUInteger,
            resource::STORAGE_MODE_SHARED => NSUInteger,
            &HOSTMEM_DEALLOC_BLOCK as *const GlobalBlock as id => id) };
        let buf = Buffer(unsafe { Id::from_owned(p) }.expect("newBufferWithBytesNoCopy returned nil"));
        core::mem::forget(mem); // now owned by the deallocator block
        buf
    }

    pub fn new_library_with_source(&self, source: &str, opts: &CompileOptions) -> Result<Library> {
        autoreleasepool(|| {
            let src = objc_sys::nsstring(source);
            let mut err: id = NIL;
            let p = unsafe { msg!(id; self.as_ptr(), "newLibraryWithSource:options:error:",
                src.as_ptr() => id, opts.as_ptr() => id, &mut err as *mut id => *mut id) };
            match unsafe { Id::from_owned(p) } {
                Some(l) => Ok(Library(l)),
                None => Err(Error(format!("MSL compile failed: {}", unsafe { nserror_description(err) }))),
            }
        })
    }

    pub fn new_compute_pipeline(&self, f: &Function) -> Result<ComputePipeline> {
        autoreleasepool(|| {
            let mut err: id = NIL;
            let p = unsafe { msg!(id; self.as_ptr(), "newComputePipelineStateWithFunction:error:",
                f.as_ptr() => id, &mut err as *mut id => *mut id) };
            match unsafe { Id::from_owned(p) } {
                Some(ps) => Ok(ComputePipeline(ps)),
                None => Err(Error(format!("pipeline creation failed: {}", unsafe { nserror_description(err) }))),
            }
        })
    }
}

/// MTLMathMode
#[derive(Copy, Clone, Debug)]
#[repr(isize)]
pub enum MathMode {
    Safe = 0,
    Relaxed = 1,
    Fast = 2,
}

impl CompileOptions {
    /// The project-wide FP contract (see docs/FP_CONTRACT.md):
    /// safe math mode, precise library functions, pinned language version.
    pub fn bit_exact() -> Self {
        let o = Self::new();
        o.set_math_mode(MathMode::Safe);
        o.set_precise_fp_functions(true);
        o.set_language_version(lang::V3_2);
        o
    }

    pub fn new() -> Self {
        let cls = objc_sys::class(c"MTLCompileOptions");
        let a = unsafe { msg!(id; cls, "alloc") };
        let p = unsafe { msg!(id; a, "init") };
        CompileOptions(unsafe { Id::from_owned(p) }.expect("MTLCompileOptions init failed"))
    }
    pub fn set_math_mode(&self, m: MathMode) {
        unsafe { msg!((); self.as_ptr(), "setMathMode:", m as NSInteger => NSInteger) };
    }
    pub fn set_precise_fp_functions(&self, precise: bool) {
        unsafe { msg!((); self.as_ptr(), "setMathFloatingPointFunctions:", precise as NSInteger => NSInteger) };
    }
    pub fn set_language_version(&self, v: usize) {
        unsafe { msg!((); self.as_ptr(), "setLanguageVersion:", v => NSUInteger) };
    }
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self::bit_exact()
    }
}

impl Library {
    pub fn function(&self, name: &str) -> Result<Function> {
        autoreleasepool(|| {
            let n = objc_sys::nsstring(name);
            let p = unsafe { msg!(id; self.as_ptr(), "newFunctionWithName:", n.as_ptr() => id) };
            unsafe { Id::from_owned(p) }
                .map(Function)
                .ok_or_else(|| Error(format!("kernel function `{name}` not found in library")))
        })
    }
}

impl ComputePipeline {
    pub fn max_total_threads_per_threadgroup(&self) -> usize {
        unsafe { msg!(NSUInteger; self.as_ptr(), "maxTotalThreadsPerThreadgroup") }
    }
    pub fn thread_execution_width(&self) -> usize {
        unsafe { msg!(NSUInteger; self.as_ptr(), "threadExecutionWidth") }
    }
}

impl Buffer {
    pub fn contents(&self) -> *mut c_void {
        unsafe { msg!(*mut c_void; self.as_ptr(), "contents") }
    }
    pub fn len(&self) -> usize {
        unsafe { msg!(NSUInteger; self.as_ptr(), "length") }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// View shared-storage contents as a typed slice. Caller must ensure no GPU work is
    /// writing the buffer concurrently.
    pub unsafe fn as_slice<T: Copy>(&self) -> &[T] {
        unsafe { core::slice::from_raw_parts(self.contents() as *const T, self.len() / size_of::<T>()) }
    }
    pub unsafe fn as_mut_slice<T: Copy>(&mut self) -> &mut [T] {
        unsafe { core::slice::from_raw_parts_mut(self.contents() as *mut T, self.len() / size_of::<T>()) }
    }
}

impl CommandQueue {
    pub fn command_buffer(&self) -> CommandBuffer {
        let p = unsafe { msg!(id; self.as_ptr(), "commandBuffer") };
        CommandBuffer(unsafe { Id::from_retained_autoreleased(p) }.expect("commandBuffer returned nil"))
    }
}

/// MTLCommandBufferStatus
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

impl CommandBuffer {
    pub fn compute_encoder(&self) -> ComputeEncoder {
        let p = unsafe { msg!(id; self.as_ptr(), "computeCommandEncoder") };
        ComputeEncoder(unsafe { Id::from_retained_autoreleased(p) }.expect("computeCommandEncoder returned nil"))
    }
    pub fn commit(&self) {
        unsafe { msg!((); self.as_ptr(), "commit") };
    }
    pub fn wait_until_completed(&self) {
        unsafe { msg!((); self.as_ptr(), "waitUntilCompleted") };
    }
    pub fn status(&self) -> CommandBufferStatus {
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
    /// Commit, block until done, and surface GPU-side errors.
    pub fn commit_and_wait(&self) -> Result<()> {
        self.commit();
        self.wait_until_completed();
        match self.status() {
            CommandBufferStatus::Completed => Ok(()),
            s => {
                let e = unsafe { msg!(id; self.as_ptr(), "error") };
                Err(Error(format!("command buffer {s:?}: {}", unsafe { nserror_description(e) })))
            }
        }
    }
}

impl ComputeEncoder {
    pub fn set_pipeline(&self, p: &ComputePipeline) {
        unsafe { msg!((); self.as_ptr(), "setComputePipelineState:", p.as_ptr() => id) };
    }
    pub fn set_buffer(&self, index: usize, buf: &Buffer, offset: usize) {
        unsafe { msg!((); self.as_ptr(), "setBuffer:offset:atIndex:",
            buf.as_ptr() => id, offset => NSUInteger, index => NSUInteger) };
    }
    /// Small inline constants (< 4 KiB).
    pub fn set_bytes<T: Copy>(&self, index: usize, value: &T) {
        unsafe { msg!((); self.as_ptr(), "setBytes:length:atIndex:",
            value as *const T as *const c_void => *const c_void,
            size_of::<T>() => NSUInteger, index => NSUInteger) };
    }
    pub fn set_threadgroup_memory_length(&self, index: usize, len: usize) {
        unsafe { msg!((); self.as_ptr(), "setThreadgroupMemoryLength:atIndex:", len => NSUInteger, index => NSUInteger) };
    }
    pub fn dispatch_threadgroups(&self, groups: MTLSize, threads_per_group: MTLSize) {
        unsafe { msg!((); self.as_ptr(), "dispatchThreadgroups:threadsPerThreadgroup:",
            groups => MTLSize, threads_per_group => MTLSize) };
    }
    /// Non-uniform grid dispatch (supported on all Apple silicon).
    pub fn dispatch_threads(&self, threads: MTLSize, threads_per_group: MTLSize) {
        unsafe { msg!((); self.as_ptr(), "dispatchThreads:threadsPerThreadgroup:",
            threads => MTLSize, threads_per_group => MTLSize) };
    }
    pub fn end_encoding(&self) {
        unsafe { msg!((); self.as_ptr(), "endEncoding") };
    }
}

/// Page-aligned host allocation that can be wrapped zero-copy by [`Device::new_buffer_no_copy`].
pub struct HostMem {
    ptr: *mut u8,
    len: usize,
}
unsafe impl Send for HostMem {}

impl HostMem {
    /// Allocate at least `bytes`, rounded up to [`PAGE_SIZE`], zero-initialised.
    pub fn zeroed(bytes: usize) -> Self {
        let len = bytes.max(1).div_ceil(PAGE_SIZE) * PAGE_SIZE;
        let layout = std::alloc::Layout::from_size_align(len, PAGE_SIZE).unwrap();
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "allocation of {len} bytes failed");
        HOSTMEM_LIVE.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        HostMem { ptr, len }
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn as_slice<T: Copy>(&self) -> &[T] {
        unsafe { core::slice::from_raw_parts(self.ptr as *const T, self.len / size_of::<T>()) }
    }
    pub fn as_mut_slice<T: Copy>(&mut self) -> &mut [T] {
        unsafe { core::slice::from_raw_parts_mut(self.ptr as *mut T, self.len / size_of::<T>()) }
    }
}

impl Drop for HostMem {
    fn drop(&mut self) {
        let layout = std::alloc::Layout::from_size_align(self.len, PAGE_SIZE).unwrap();
        unsafe { std::alloc::dealloc(self.ptr, layout) }
        HOSTMEM_LIVE.fetch_sub(1, core::sync::atomic::Ordering::Relaxed);
    }
}

// ---- Hand-rolled Objective-C block ABI (global, capture-free) ----------------------------
// Layout per clang's Block ABI spec. A global block is never copied or freed by the runtime,
// so it can live in a static. The memory pointer/length arrive as block arguments.

unsafe extern "C" {
    static _NSConcreteGlobalBlock: [*const c_void; 32];
}

#[repr(C)]
struct BlockDescriptor {
    reserved: usize,
    size: usize,
}

#[repr(C)]
struct GlobalBlock {
    isa: *const c_void,
    flags: i32,
    reserved: i32,
    invoke: unsafe extern "C" fn(*const GlobalBlock, *mut c_void, NSUInteger),
    descriptor: *const BlockDescriptor,
}
unsafe impl Sync for GlobalBlock {}

const BLOCK_IS_GLOBAL: i32 = 1 << 28;

static HOSTMEM_DEALLOC_DESC: BlockDescriptor = BlockDescriptor { reserved: 0, size: size_of::<GlobalBlock>() };

static HOSTMEM_DEALLOC_BLOCK: GlobalBlock = GlobalBlock {
    isa: (&raw const _NSConcreteGlobalBlock) as *const c_void,
    flags: BLOCK_IS_GLOBAL,
    reserved: 0,
    invoke: hostmem_dealloc,
    descriptor: &HOSTMEM_DEALLOC_DESC,
};

unsafe extern "C" fn hostmem_dealloc(_blk: *const GlobalBlock, ptr: *mut c_void, len: NSUInteger) {
    let layout = std::alloc::Layout::from_size_align(len, PAGE_SIZE).unwrap();
    unsafe { std::alloc::dealloc(ptr as *mut u8, layout) };
    HOSTMEM_LIVE.fetch_sub(1, core::sync::atomic::Ordering::Relaxed);
}

/// Number of live [`HostMem`] allocations (including ones owned by no-copy buffers).
/// Used by leak tests.
pub static HOSTMEM_LIVE: core::sync::atomic::AtomicIsize = core::sync::atomic::AtomicIsize::new(0);

/// Does the object respond to `selector`?
///
/// # Safety
/// `obj` must be nil or a valid Objective-C object.
pub unsafe fn responds_to(obj: id, selector: &core::ffi::CStr) -> bool {
    let s = objc_sys::sel(selector);
    unsafe { msg!(BOOL; obj, "respondsToSelector:", s => objc_sys::SEL) }
}
