//! `impl Buffer` (bounds-checked Pod copies) and `HostMem`, the page-aligned host memory
//! behind zero-copy buffers.

use core::ffi::c_void;
use core::sync::atomic::{AtomicIsize, AtomicUsize, Ordering};
use crate::{Buffer, Error, Pod, Result, PAGE_SIZE, sys};
use crate::objc::{NSUInteger, msg};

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

    /// 64-bit GPU virtual address of this buffer (`-[MTLBuffer gpuAddress]`, Apple Silicon Metal 3).
    /// Shaders dereferencing this address must also register the buffer via
    /// [`crate::ComputeEncoder::use_resource`] so Metal guarantees residency and hazard tracking.
    pub fn gpu_address(&self) -> u64 {
        // SAFETY: live MTLBuffer; property returns uint64_t.
        unsafe { msg!(u64; self.as_ptr(), "gpuAddress") }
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

// ---------------------------------------------------------------------------------------
// Host memory for zero-copy buffers

/// Number of live [`HostMem`] allocations (including ones owned by no-copy buffers).
pub static HOSTMEM_LIVE: AtomicIsize = AtomicIsize::new(0);

/// Number of live file mappings ([`HostMem::map_file`]), a subset of [`HOSTMEM_LIVE`]. A mapping
/// owned by a no-copy buffer is released by Metal's deallocator, which may run on another thread
/// after the last GPU use, so a test checking release must wait for this to drop.
pub static HOSTMEM_MAPPED_LIVE: AtomicIsize = AtomicIsize::new(0);

/// Page-aligned host memory that can be handed to [`crate::Device::new_buffer_no_copy`]: either
/// zero-initialised anonymous memory or a private (copy-on-write) file mapping.
/// Invariant: `ptr` is PAGE_SIZE-aligned, `len` is a non-zero multiple of PAGE_SIZE, every
/// byte is initialised, and the memory is uniquely owned (released per `kind`).
pub struct HostMem {
    pub(super) ptr: *mut u8,
    pub(super) len: usize,
    pub(super) kind: MemKind,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum MemKind {
    /// Anonymous `mmap(MAP_PRIVATE | MAP_ANON)`; released with `munmap(ptr, len)`. Not the
    /// global allocator: the system malloc keeps freed large blocks in a cache (dirty pages
    /// of the process's footprint), which held about 0.8 GB of a GGUF load's freed weights.
    Anon,
    /// `mmap(MAP_PRIVATE)`; released with `munmap(ptr, len)`.
    Mapped,
}

impl HostMem {
    /// Allocate at least `bytes` (rounded up to [`PAGE_SIZE`]), zero-initialised.
    /// The memory is anonymous and zero-filled by the kernel, PAGE_SIZE-aligned on any VM page
    /// size (over-mapped and trimmed when the page is smaller, e.g. 4 KiB).
    pub fn zeroed(bytes: usize) -> Result<Self> {
        Self::zeroed_with(bytes, |len| sys::map_anon_aligned(len, PAGE_SIZE))
    }

    /// [`HostMem::zeroed`] through the over-map-and-trim path that small VM pages take, at
    /// alignment `align` (tests: on 16 KiB pages a 64 KiB `align` exercises the trimming).
    #[cfg(test)]
    pub(crate) fn zeroed_over_mapped(bytes: usize, align: usize) -> Result<Self> {
        Self::zeroed_with(bytes, |len| sys::map_anon_over(len, align))
    }

    fn zeroed_with(bytes: usize, map: impl FnOnce(usize) -> Option<*mut u8>) -> Result<Self> {
        let len = bytes.max(1).div_ceil(PAGE_SIZE).checked_mul(PAGE_SIZE).ok_or(Error::Allocation { bytes })?;
        if len > isize::MAX as usize / 2 {
            return Err(Error::Allocation { bytes: len });
        }
        let ptr = map(len).ok_or(Error::Allocation { bytes: len })?;
        if !(ptr as usize).is_multiple_of(PAGE_SIZE) {
            sys::unmap(ptr, len);
            return Err(Error::Internal(format!("anonymous mapping at {ptr:p} is not {PAGE_SIZE}-aligned")));
        }
        HOSTMEM_LIVE.fetch_add(1, Ordering::Relaxed);
        Ok(HostMem { ptr, len, kind: MemKind::Anon })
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
        HOSTMEM_MAPPED_LIVE.fetch_add(1, Ordering::Relaxed);
        Ok((HostMem { ptr, len, kind: MemKind::Mapped }, file_len))
    }

    /// Read the first `min(bytes, file length)` bytes of a file into a new allocation; returns it with the number of
    /// bytes read and the file's length (a header-only read).
    pub fn read_prefix(file: &mut std::fs::File, bytes: usize) -> Result<(Self, usize, usize)> {
        use std::io::{Read, Seek};
        let file_len = file.metadata().map_err(|e| Error::Io(format!("stat: {e}")))?.len();
        let file_len = usize::try_from(file_len).map_err(|_| Error::Unsupported("file larger than the address space".into()))?;
        let n = bytes.min(file_len);
        let mut mem = HostMem::zeroed(n)?;
        file.seek(std::io::SeekFrom::Start(0)).map_err(|e| Error::Io(format!("seek: {e}")))?;
        file.read_exact(&mut mem.as_mut_slice::<u8>()[..n]).map_err(|e| Error::Io(format!("read: {e}")))?;
        Ok((mem, n, file_len))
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
            MemKind::Anon => {
                sys::unmap(self.ptr, self.len);
                HOSTMEM_LIVE.fetch_sub(1, Ordering::Relaxed);
            }
            MemKind::Mapped => {
                sys::unmap(self.ptr, self.len);
                HOSTMEM_LIVE.fetch_sub(1, Ordering::Relaxed);
                HOSTMEM_MAPPED_LIVE.fetch_sub(1, Ordering::Relaxed);
            }
        }
    }
}

/// Hardware write-protected (`PROT_READ, MAP_PRIVATE`) file mapping for zero-copy CPU parsing and
/// weight repacking. Unlike [`Buffer`], a `ReadOnlyMap` is never handed to Metal or writable by
/// any CPU or GPU path, so borrowing `&[u8]` slices from `&self` is unconditionally data-race free.
pub struct ReadOnlyMap {
    ptr: *const u8,
    map_len: usize,
    file_len: usize,
    /// The mapped file, kept open to map ranges again in [`ReadOnlyMap::release`].
    file: std::fs::File,
    /// Bytes requested by [`ReadOnlyMap::release`] calls that remapped their range.
    released: AtomicUsize,
}

impl ReadOnlyMap {
    /// Map `file` read-only (`PROT_READ, MAP_PRIVATE`). Shares clean unified OS page-cache pages
    /// with [`HostMem::map_file`] at zero physical RAM overhead.
    pub fn map_file(file: &std::fs::File) -> Result<Self> {
        let file_len = file.metadata().map_err(|e| Error::Io(format!("stat: {e}")))?.len();
        let file_len = usize::try_from(file_len).map_err(|_| Error::Unsupported("file larger than the address space".into()))?;
        if file_len == 0 {
            return Err(Error::InvalidArgument("cannot map an empty file".into()));
        }
        if sys::vm_page_size() != Some(PAGE_SIZE) {
            return Err(Error::Unsupported(format!("VM page size {:?} != {PAGE_SIZE}", sys::vm_page_size())));
        }
        let map_len = file_len.div_ceil(PAGE_SIZE).checked_mul(PAGE_SIZE).ok_or(Error::Allocation { bytes: file_len })?;
        let file = file.try_clone().map_err(|e| Error::Io(format!("dup: {e}")))?;
        let ptr = sys::map_readonly(&file, map_len)?;
        Ok(Self { ptr, map_len, file_len, file, released: AtomicUsize::new(0) })
    }

    /// Exact `[0..file_len]` byte view of the mapped file.
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: `ptr` is a live `PROT_READ` mapping of at least `file_len` initialised bytes for
        // the lifetime of `self`, never mutated by CPU or GPU.
        unsafe { core::slice::from_raw_parts(self.ptr, self.file_len) }
    }

    /// Issue an asynchronous `MADV_WILLNEED` kernel page-in hint on `[byte_offset, +byte_len)`.
    pub fn advise_willneed(&self, byte_offset: usize, byte_len: usize) {
        sys::advise_willneed(self.ptr, self.map_len, byte_offset, byte_len);
    }

    /// Drop this process's resident pages of `[byte_offset, +byte_len)` (whole pages, rounded
    /// outward) once their bytes have been copied elsewhere, e.g. a quantised tensor after its
    /// repack. The view is unchanged: the bytes stay readable (from the page cache or the file).
    /// Only the resident set shrinks; the page cache itself is the kernel's to trim. Advisory:
    /// a failure leaves the pages resident.
    pub fn release(&self, byte_offset: usize, byte_len: usize) {
        if sys::release_readonly(self.ptr, self.map_len, &self.file, byte_offset, byte_len) > 0 {
            self.released.fetch_add(byte_len, Ordering::Relaxed);
        }
    }

    /// Total `byte_len` of the [`ReadOnlyMap::release`] calls that took effect (diagnostics).
    pub fn released_bytes(&self) -> usize {
        self.released.load(Ordering::Relaxed)
    }
}

impl Drop for ReadOnlyMap {
    fn drop(&mut self) {
        sys::unmap(self.ptr as *mut u8, self.map_len);
    }
}
