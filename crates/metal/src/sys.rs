//! Small, safe wrappers over macOS system calls: sysctl queries (FP baseline records, page
//! size) and private file mappings (zero-copy safetensors).

use crate::{Error, Result};
use core::ffi::{CStr, c_char, c_int, c_void};
use std::os::fd::AsRawFd;

#[link(name = "System")]
unsafe extern "C" {
    fn atexit(cb: extern "C" fn()) -> c_int;
    fn sysctlbyname(name: *const c_char, oldp: *mut c_void, oldlenp: *mut usize, newp: *mut c_void, newlen: usize) -> i32;
    fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
    fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    fn mach_absolute_time() -> u64;
    fn mach_timebase_info(info: *mut MachTimebaseInfo) -> c_int;
}

/// Register a process-exit callback via `libSystem` `atexit` (used to flush dirty
/// `MTLBinaryArchive` shards from static contexts that never run `Drop`).
pub fn register_atexit(cb: extern "C" fn()) {
    // SAFETY: `cb` is a valid C-ABI function pointer with static lifetime and no arguments.
    let _ = unsafe { atexit(cb) };
}

#[repr(C)]
struct MachTimebaseInfo {
    numer: u32,
    denom: u32,
}

/// The host clock Metal stamps command buffers with (`mach_absolute_time`, as seconds; the
/// clock of `CACurrentMediaTime`), so host events line up with
/// [`crate::CommandBuffer::timestamps`]. Diagnostics.
pub fn host_time() -> f64 {
    let mut tb = MachTimebaseInfo { numer: 0, denom: 0 };
    // SAFETY: `tb` is a valid, writable mach_timebase_info_data_t.
    let ok = unsafe { mach_timebase_info(&raw mut tb) } == 0 && tb.denom != 0;
    // SAFETY: no arguments; reads a monotonic counter.
    let ticks = unsafe { mach_absolute_time() } as f64;
    if ok { ticks * f64::from(tb.numer) / f64::from(tb.denom) * 1e-9 } else { ticks * 1e-9 }
}

// <sys/mman.h> on Darwin
const PROT_READ: c_int = 0x01;
const PROT_WRITE: c_int = 0x02;
const MAP_PRIVATE: c_int = 0x0002;
const MADV_WILLNEED: c_int = 3;
const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

/// The kernel's VM page size (`hw.pagesize`).
pub fn vm_page_size() -> Option<usize> {
    let mut v: i64 = 0;
    let mut len = size_of::<i64>();
    // SAFETY: `v` is valid for `len` writable bytes; no new value is set.
    let r = unsafe { sysctlbyname(c"hw.pagesize".as_ptr(), (&raw mut v).cast(), &mut len, core::ptr::null_mut(), 0) };
    // hw.pagesize is reported as a 64-bit integer; accept a 32-bit answer too
    match (r, len) {
        (0, 8) => usize::try_from(v).ok(),
        (0, 4) => usize::try_from(v as i32).ok(),
        _ => None,
    }
}

/// Physical memory in bytes (`hw.memsize`). `None` if unavailable.
pub fn physical_memory() -> Option<u64> {
    let mut v: u64 = 0;
    let mut len = size_of::<u64>();
    // SAFETY: `v` is valid for `len` writable bytes; no new value is set.
    let r = unsafe { sysctlbyname(c"hw.memsize".as_ptr(), (&raw mut v).cast(), &mut len, core::ptr::null_mut(), 0) };
    (r == 0 && len == size_of::<u64>() && v > 0).then_some(v)
}

/// `mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0)`. The caller owns the
/// returned mapping and must release it with [`unmap`] using the same `len`.
pub(crate) fn map_private(file: &std::fs::File, len: usize) -> Result<*mut u8> {
    // SAFETY: a fresh mapping at a kernel-chosen address (aliases nothing we own); `fd` is
    // open for the duration of the call (the mapping holds its own file reference).
    let p = unsafe { mmap(core::ptr::null_mut(), len, PROT_READ | PROT_WRITE, MAP_PRIVATE, file.as_raw_fd(), 0) };
    if p == MAP_FAILED || p.is_null() {
        return Err(Error::Io(format!("mmap of {len} bytes: {}", std::io::Error::last_os_error())));
    }
    Ok(p.cast())
}

/// `mmap(NULL, len, PROT_READ, MAP_PRIVATE, fd, 0)`: hardware write-protected read-only file
/// mapping (never passed to Metal as a writable buffer). Released with [`unmap`].
pub(crate) fn map_readonly(file: &std::fs::File, len: usize) -> Result<*const u8> {
    // SAFETY: fresh PROT_READ mapping at a kernel-chosen address; `fd` is open during the call.
    let p = unsafe { mmap(core::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
    if p == MAP_FAILED || p.is_null() {
        return Err(Error::Io(format!("readonly mmap of {len} bytes: {}", std::io::Error::last_os_error())));
    }
    Ok(p.cast())
}

/// Advisory asynchronous kernel page-in hint (`madvise(..., MADV_WILLNEED)`) for `[off, off + len)`
/// inside a live `[ptr, ptr + map_len)` mapping. Out-of-range spans are clamped safely.
pub(crate) fn advise_willneed(ptr: *const u8, map_len: usize, off: usize, len: usize) {
    if len == 0 || off >= map_len {
        return;
    }
    let page = crate::PAGE_SIZE;
    let aligned_off = off & !(page - 1);
    let end = off.saturating_add(len).min(map_len);
    let aligned_end = end.div_ceil(page).saturating_mul(page).min(map_len);
    if aligned_end <= aligned_off {
        return;
    }
    // SAFETY: `[aligned_off, aligned_end)` is page-aligned and strictly within `[0, map_len)` of
    // the caller's live `mmap` allocation; `MADV_WILLNEED` is a non-mutating advisory VM hint.
    let _ = unsafe { madvise(ptr.add(aligned_off) as *mut c_void, aligned_end - aligned_off, MADV_WILLNEED) };
}

/// Release a mapping created by [`map_private`]. Never panics (also used from the
/// deallocator block, across FFI); a failure leaks the mapping.
pub(crate) fn unmap(ptr: *mut u8, len: usize) {
    // SAFETY: (ptr, len) is exactly a live mapping from `map_private`, released once; no
    // references into it outlive this call (HostMem / the buffer that owned it is gone).
    let _ = unsafe { munmap(ptr.cast(), len) };
}

/// String-valued sysctl (e.g. `kern.osproductversion`). `None` if unavailable.
pub fn sysctl_string(name: &CStr) -> Option<String> {
    let mut len = 0usize;
    // SAFETY: size query: `oldp` null, `oldlenp` valid; no new value is set.
    if unsafe { sysctlbyname(name.as_ptr(), core::ptr::null_mut(), &mut len, core::ptr::null_mut(), 0) } != 0 || len == 0 {
        return None;
    }
    let mut buf = vec![0u8; len];
    // SAFETY: `buf` is valid for `len` writable bytes and `len` reports its size.
    if unsafe { sysctlbyname(name.as_ptr(), buf.as_mut_ptr().cast(), &mut len, core::ptr::null_mut(), 0) } != 0 {
        return None;
    }
    buf.truncate(len);
    while buf.last() == Some(&0) {
        buf.pop();
    }
    Some(String::from_utf8_lossy(&buf).into_owned())
}
