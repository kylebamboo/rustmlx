//! `impl Device` (buffers, queues, libraries, pipelines, device queries), `MTLSize` and
//! `ResourceOptions`.

use core::ffi::c_void;
use crate::{Buffer, CommandQueue, CompileOptions, ComputePipeline, Device, Error, Function, HostMem, Library, MTLCreateSystemDefaultDevice, Pod, Result, autorelease_pool, block, objc, owned};
use crate::buffer::MemKind;
use crate::objc::{Id, NSUInteger, NIL, id, msg, nserror_description};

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
