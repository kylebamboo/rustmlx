//! Command submission: the `CommandQueue`, `CommandBuffer` and `ComputeEncoder` methods.

use core::ffi::c_void;
use crate::{Buffer, CommandBuffer, CommandBufferStatus, CommandBufferTimes, CommandQueue, ComputeEncoder, ComputePipeline, Error, MTLSize, Pod, Result, autorelease_pool};
use crate::objc::{Id, NSUInteger, id, msg, nserror_description};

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

    /// The four timestamps of a completed command buffer, in seconds on the host clock that
    /// [`crate::sys::host_time`] reads (all 0 before completion): when the driver began and
    /// finished scheduling it (`kernelStartTime`, `kernelEndTime`) and when the GPU began and
    /// finished executing it (`GPUStartTime`, `GPUEndTime`). Diagnostics.
    pub fn timestamps(&self) -> CommandBufferTimes {
        // SAFETY: live MTLCommandBuffer; the four properties return CFTimeInterval (double).
        unsafe {
            CommandBufferTimes {
                kernel_start: msg!(f64; self.as_ptr(), "kernelStartTime"),
                kernel_end: msg!(f64; self.as_ptr(), "kernelEndTime"),
                gpu_start: msg!(f64; self.as_ptr(), "GPUStartTime"),
                gpu_end: msg!(f64; self.as_ptr(), "GPUEndTime"),
            }
        }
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

    /// Declare an indirectly-addressed buffer (accessed via [`Buffer::gpu_address`]) resident for
    /// this compute encoder (`useResource:usage:`, `MTLResourceUsageRead = 1`, `Read|Write = 3`).
    pub fn use_resource(&self, buf: &Buffer, write: bool) {
        let usage: NSUInteger = if write { 3 } else { 1 };
        // SAFETY: live encoder and buffer (the encoder retains it); (id, NSUInteger).
        unsafe {
            msg!((); self.as_ptr(), "useResource:usage:", buf.as_ptr() => id, usage => NSUInteger)
        };
    }

    /// Inline constant bytes (<= 4 KiB), copied by Metal at call time.
    pub fn set_bytes(&self, index: usize, bytes: &[u8]) {
        assert!(bytes.len() <= 4096, "set_bytes length {} exceeds Metal 4096-byte inline limit", bytes.len());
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

    /// Indirect grid dispatch: reads `{grid.x, grid.y, grid.z}` (`3 x u32`) from `indirect` at
    /// `indirect_offset` bytes (`dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:`).
    pub fn dispatch_threadgroups_indirect(
        &self,
        indirect: &Buffer,
        indirect_offset: usize,
        threads_per_group: MTLSize,
    ) {
        assert!(
            indirect_offset.is_multiple_of(4) && indirect_offset.checked_add(12).is_some_and(|end| end <= indirect.len()),
            "indirect dispatch offset {indirect_offset} out of bounds or unaligned for buffer len {}",
            indirect.len()
        );
        // SAFETY: live encoder, live Metal buffer, 4-byte-aligned in-bounds offset, MTLSize by value.
        unsafe {
            msg!((); self.as_ptr(),
                "dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:",
                indirect.as_ptr() => id, indirect_offset => NSUInteger, threads_per_group => MTLSize)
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
