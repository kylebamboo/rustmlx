//! Hand-rolled Objective-C block ABI: one global, capture-free block used as the
//! deallocator of zero-copy buffers. Layout per clang's Block ABI specification.

use crate::objc::NSUInteger;
use crate::{HOSTMEM_LIVE, PAGE_SIZE};
use core::ffi::c_void;
use core::sync::atomic::Ordering;

unsafe extern "C" {
    // Provided by libSystem (libclosure). Only its address is used, as the block's isa.
    static _NSConcreteGlobalBlock: [*const c_void; 32];
}

#[repr(C)]
struct BlockDescriptor {
    reserved: usize,
    size: usize,
}

#[repr(C)]
pub(crate) struct GlobalBlock {
    isa: *const c_void,
    flags: i32,
    reserved: i32,
    invoke: unsafe extern "C" fn(*const GlobalBlock, *mut c_void, NSUInteger),
    descriptor: *const BlockDescriptor,
}

// SAFETY: (Sync audit) the block is an immutable static whose pointers refer to other
// statics. The runtime never mutates or frees a block flagged BLOCK_IS_GLOBAL (copy and
// release are no-ops on it), so concurrent use from any thread only reads it.
unsafe impl Sync for GlobalBlock {}

const BLOCK_IS_GLOBAL: i32 = 1 << 28;

static DESCRIPTOR: BlockDescriptor = BlockDescriptor { reserved: 0, size: size_of::<GlobalBlock>() };

/// `void (^)(void *pointer, NSUInteger length)` that frees a [`crate::HostMem`] allocation.
pub(crate) static HOSTMEM_DEALLOC: GlobalBlock = GlobalBlock {
    isa: (&raw const _NSConcreteGlobalBlock) as *const c_void,
    flags: BLOCK_IS_GLOBAL,
    reserved: 0,
    invoke: hostmem_dealloc,
    descriptor: &DESCRIPTOR,
};

/// `void (^)(void *pointer, NSUInteger length)` that unmaps a file-backed [`crate::HostMem`].
pub(crate) static HOSTMEM_UNMAP: GlobalBlock = GlobalBlock {
    isa: (&raw const _NSConcreteGlobalBlock) as *const c_void,
    flags: BLOCK_IS_GLOBAL,
    reserved: 0,
    invoke: hostmem_unmap,
    descriptor: &DESCRIPTOR,
};

unsafe extern "C" fn hostmem_unmap(_blk: *const GlobalBlock, ptr: *mut c_void, len: NSUInteger) {
    // Metal passes back exactly the (pointer, length) of a HostMem::map_file mapping, whose
    // ownership was transferred to this block when the buffer was created.
    crate::sys::unmap(ptr.cast(), len);
    HOSTMEM_LIVE.fetch_sub(1, Ordering::Relaxed);
}

unsafe extern "C" fn hostmem_dealloc(_blk: *const GlobalBlock, ptr: *mut c_void, len: NSUInteger) {
    // Metal passes back exactly the (pointer, length) given to newBufferWithBytesNoCopy,
    // which came from HostMem::zeroed with this same layout. Never panic across FFI: if the
    // layout were somehow invalid we leak rather than abort.
    if let Ok(layout) = std::alloc::Layout::from_size_align(len, PAGE_SIZE) {
        // SAFETY: `ptr` was allocated by the global allocator with `layout` (HostMem::zeroed)
        // and ownership was transferred to this block when the buffer was created.
        unsafe { std::alloc::dealloc(ptr as *mut u8, layout) };
        HOSTMEM_LIVE.fetch_sub(1, Ordering::Relaxed);
    }
}
