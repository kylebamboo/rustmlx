//! Small, safe wrappers over macOS system calls: sysctl queries (FP baseline records, page
//! size) and private file mappings (zero-copy safetensors).

use crate::{Error, Result};
use core::ffi::{CStr, c_char, c_int, c_void};
use std::os::fd::{AsRawFd, RawFd};

#[link(name = "System")]
unsafe extern "C" {
    fn atexit(cb: extern "C" fn()) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn signal(sig: c_int, handler: usize) -> usize;
    fn sigaction(sig: c_int, act: *const SigAction, old: *mut SigAction) -> c_int;
    fn raise(sig: c_int) -> c_int;
    fn kqueue() -> c_int;
    fn kevent(
        kq: c_int,
        changelist: *const Kevent,
        nchanges: c_int,
        eventlist: *mut Kevent,
        nevents: c_int,
        timeout: *const Timespec,
    ) -> c_int;
    fn sysctlbyname(name: *const c_char, oldp: *mut c_void, oldlenp: *mut usize, newp: *mut c_void, newlen: usize) -> i32;
    fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
    fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    fn mach_absolute_time() -> u64;
    fn mach_timebase_info(info: *mut MachTimebaseInfo) -> c_int;
    static mach_task_self_: u32;
    fn task_info(task: u32, flavor: c_int, info: *mut MachTaskBasicInfo, count: *mut u32) -> c_int;
}

/// `struct mach_task_basic_info` (`<mach/task_info.h>`, 4-byte packed).
#[repr(C, packed(4))]
#[derive(Default)]
struct MachTaskBasicInfo {
    virtual_size: u64,
    resident_size: u64,
    resident_size_max: u64,
    user_time: [i32; 2],
    system_time: [i32; 2],
    policy: i32,
    suspend_count: i32,
}

const MACH_TASK_BASIC_INFO: c_int = 20;

/// This process's current resident set size in bytes (`task_info(MACH_TASK_BASIC_INFO)`), the
/// figure whose maximum `/usr/bin/time -l` reports. `None` if unavailable. Diagnostics.
pub fn resident_size() -> Option<u64> {
    let mut info = MachTaskBasicInfo::default();
    let mut count = (size_of::<MachTaskBasicInfo>() / size_of::<u32>()) as u32;
    // SAFETY: `mach_task_self_` is libSystem's initialised task port for this process; `info`
    // is a valid, writable `mach_task_basic_info` and `count` its size in `natural_t` words.
    let r = unsafe { task_info(mach_task_self_, MACH_TASK_BASIC_INFO, &raw mut info, &mut count) };
    (r == 0).then_some(info.resident_size)
}

/// The interrupt state in one word, so a signal and a programmatic clear cannot race: `0` none,
/// `-1` a programmatic request, `> 0` the signal that requested it.
static INTERRUPT: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
const PROGRAMMATIC: i32 = -1;
const SIGINT: c_int = 2;
const SIGTERM: c_int = 15;
const SIG_DFL: usize = 0;
const SIG_IGN: usize = 1;
/// Whether [`install_interrupt_handler`] hooked SIGINT / SIGTERM (not inherited as ignored).
static HOOKED_INT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static HOOKED_TERM: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn hooked(sig: c_int) -> &'static std::sync::atomic::AtomicBool {
    if sig == SIGINT { &HOOKED_INT } else { &HOOKED_TERM }
}

/// `struct sigaction` of `<sys/signal.h>` (user side): handler, mask, flags.
#[repr(C)]
#[derive(Default)]
struct SigAction {
    handler: usize,
    mask: u32,
    flags: c_int,
}

/// The current disposition of `sig` (`SIG_DFL` 0, `SIG_IGN` 1, or a handler address); `None` if
/// it cannot be read.
fn disposition(sig: c_int) -> Option<usize> {
    let mut old = SigAction::default();
    // SAFETY: a null `act` only reads the current action into `old`, a valid `struct sigaction`.
    let r = unsafe { sigaction(sig, core::ptr::null(), &raw mut old) };
    (r == 0).then_some(old.handler)
}

extern "C" fn on_interrupt(sig: c_int) {
    INTERRUPT.store(sig, std::sync::atomic::Ordering::SeqCst);
    for s in [SIGINT, SIGTERM] {
        // only the signals the installer hooked: one inherited as ignored stays ignored
        if hooked(s).swap(false, std::sync::atomic::Ordering::SeqCst) {
            // SAFETY: `signal` is async-signal-safe; restoring the default action makes a second
            // signal end the process as usual.
            unsafe { signal(s, SIG_DFL) };
        }
    }
}

/// Make the first SIGINT / SIGTERM only set the flag [`interrupt_requested`] reads (an
/// async-signal-safe store) and record which one it was ([`interrupt_signal`]), so a long job can
/// stop between steps and clean up; a second one takes the default action (ends the process). A
/// signal the process inherited as ignored (`SIG_IGN`, e.g. under `nohup`) stays ignored. For
/// command-line tools, not libraries.
pub fn install_interrupt_handler() {
    for s in [SIGINT, SIGTERM] {
        if disposition(s) == Some(SIG_IGN) {
            continue;
        }
        hooked(s).store(true, std::sync::atomic::Ordering::SeqCst);
        // SAFETY: `on_interrupt` is an `extern "C" fn(c_int)` with static lifetime that only does
        // async-signal-safe work (atomic stores and `signal`).
        unsafe { signal(s, on_interrupt as extern "C" fn(c_int) as usize) };
    }
}

/// Whether an interrupt was requested ([`install_interrupt_handler`] or [`request_interrupt`]).
pub fn interrupt_requested() -> bool {
    INTERRUPT.load(std::sync::atomic::Ordering::SeqCst) != 0
}

/// Request an interrupt as the first SIGINT would (tests, programmatic cancellation; no signal
/// is recorded). A recorded signal is kept.
pub fn request_interrupt() {
    let _ = INTERRUPT.compare_exchange(0, PROGRAMMATIC, std::sync::atomic::Ordering::SeqCst, std::sync::atomic::Ordering::SeqCst);
}

/// Forget a requested interrupt (and its signal), e.g. before the next job of a long-lived process.
pub fn clear_interrupt() {
    INTERRUPT.store(0, std::sync::atomic::Ordering::SeqCst);
}

/// Forget a programmatic request only: a signal recorded before, or landing during, the call is
/// kept (a single compare-exchange, so the two cannot interleave). Returns whether one was cleared.
pub fn clear_programmatic_interrupt() -> bool {
    INTERRUPT.compare_exchange(PROGRAMMATIC, 0, std::sync::atomic::Ordering::SeqCst, std::sync::atomic::Ordering::SeqCst).is_ok()
}

/// The signal that requested the interrupt, if one did.
pub fn interrupt_signal() -> Option<i32> {
    Some(INTERRUPT.load(std::sync::atomic::Ordering::SeqCst)).filter(|&s| s > 0)
}

/// After cleaning up, end the process by the signal that interrupted it (default action, then
/// re-raised), so a shell or `make` sees it was killed by that signal. Returns only if no signal
/// was recorded (or raising it did not end the process).
pub fn reraise_interrupt_signal() {
    if let Some(s) = interrupt_signal() {
        // SAFETY: plain calls with a valid signal number; the default action of SIGINT/SIGTERM
        // ends the process.
        unsafe {
            signal(s, SIG_DFL);
            raise(s);
        }
    }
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
const MAP_FIXED: c_int = 0x0010;
const MAP_ANON: c_int = 0x1000;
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

/// `mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0)`: zero-filled
/// anonymous memory, returned to the system by [`unmap`] (never kept in a malloc free cache).
/// `None` if the kernel refuses (e.g. an impossible size).
pub(crate) fn map_anon(len: usize) -> Option<*mut u8> {
    // SAFETY: a fresh anonymous mapping at a kernel-chosen address; aliases nothing we own.
    let p = unsafe { mmap(core::ptr::null_mut(), len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0) };
    (p != MAP_FAILED && !p.is_null()).then_some(p.cast())
}

/// [`map_anon`] whose start is a multiple of `align` (a power of two and a multiple of the VM
/// page): the kernel's address when it is aligned (always when `align` is the VM page, e.g.
/// 16 KiB on Apple silicon), else [`map_anon_over`]. Released with [`unmap`]`(ptr, len)`.
pub(crate) fn map_anon_aligned(len: usize, align: usize) -> Option<*mut u8> {
    let p = map_anon(len)?;
    if (p as usize).is_multiple_of(align) {
        return Some(p);
    }
    unmap(p, len);
    map_anon_over(len, align)
}

/// Map `len + align` anonymous bytes and unmap the unaligned head and the tail, leaving `len`
/// bytes that start at a multiple of `align` (for a VM page smaller than `align`, e.g. 4 KiB
/// pages: an Intel Mac or Rosetta). Head and tail are whole VM pages (`align` and the mapping's
/// start are multiples of the page). Released with [`unmap`]`(ptr, len)`.
pub(crate) fn map_anon_over(len: usize, align: usize) -> Option<*mut u8> {
    let span = len.checked_add(align)?;
    let base = map_anon(span)?;
    let head = (base as usize).next_multiple_of(align) - base as usize;
    let tail = span - head - len;
    if head > 0 {
        unmap(base, head);
    }
    if tail > 0 {
        unmap(base.wrapping_add(head + len), tail);
    }
    Some(base.wrapping_add(head))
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

/// Drop this process's resident pages of `[off, off + len)` (rounded outward to whole pages,
/// clamped to `[0, map_len)`) of a live read-only file mapping created by [`map_readonly`], by
/// mapping the same file range over it again (`mmap(MAP_FIXED)`, `PROT_READ`, `MAP_PRIVATE`).
/// The bytes are unchanged (the file's own pages, read again on the next access); only the
/// resident set shrinks. Darwin's `madvise(MADV_DONTNEED | MADV_FREE)`, `posix_madvise` and
/// `msync(MS_INVALIDATE)` leave a file mapping's pages resident, so a remap is the only call that
/// does this. Returns the number of bytes remapped (0 on failure, where the kernel keeps the old
/// mapping in place).
pub(crate) fn release_readonly(ptr: *const u8, map_len: usize, file: &std::fs::File, off: usize, len: usize) -> usize {
    if len == 0 || off >= map_len {
        return 0;
    }
    let page = crate::PAGE_SIZE;
    let aligned_off = off & !(page - 1);
    let aligned_end = off.saturating_add(len).div_ceil(page).saturating_mul(page).min(map_len);
    if aligned_end <= aligned_off {
        return 0;
    }
    let Ok(file_off) = i64::try_from(aligned_off) else { return 0 };
    let span = aligned_end - aligned_off;
    // SAFETY: `[aligned_off, aligned_end)` is page-aligned and within the caller's live
    // `PROT_READ, MAP_PRIVATE` mapping of `file` from offset 0, which no CPU or GPU path ever
    // writes, so it holds exactly the file's bytes. `MAP_FIXED` replaces that range atomically
    // (under the VM map lock) with a fresh read-only mapping of the same file bytes at the same
    // file offset, so any `&[u8]` borrowed into it keeps reading identical bytes; on failure
    // Darwin restores the previous mapping.
    let p = unsafe {
        mmap(ptr.add(aligned_off) as *mut c_void, span, PROT_READ, MAP_PRIVATE | MAP_FIXED, file.as_raw_fd(), file_off)
    };
    if p == MAP_FAILED || p as *const u8 != ptr.wrapping_add(aligned_off) { 0 } else { span }
}

/// Release a mapping created by [`map_private`] or [`map_anon`] (or part of one). Never panics (also used from the
/// deallocator block, across FFI); a failure leaks the mapping.
pub(crate) fn unmap(ptr: *mut u8, len: usize) {
    // SAFETY: (ptr, len) is exactly a live mapping from `map_private` / `map_anon`, released once; no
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

// ---------------------------------------------------------------------------------------
// Safe Darwin `kqueue` event poller (zero external crates; FFI confined to `crates/metal`)

#[repr(C)]
#[derive(Copy, Clone)]
struct Kevent {
    ident: usize,
    filter: i16,
    flags: u16,
    fflags: u32,
    data: isize,
    udata: *mut c_void,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct Timespec {
    tv_sec: i64,
    tv_nsec: i64,
}

const EVFILT_READ: i16 = -1;
const EV_ADD: u16 = 0x0001;
const EV_DELETE: u16 = 0x0002;
const EV_CLEAR: u16 = 0x0020;
const EV_ERROR: u16 = 0x4000;
const EV_EOF: u16 = 0x8000;

/// Event returned by [`Poller::poll`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PollEvent {
    pub token: usize,
    pub readable: bool,
    pub eof: bool,
    pub error: bool,
}

/// Safe RAII wrapper over a macOS `kqueue` file descriptor.
pub struct Poller {
    kq: RawFd,
}

// SAFETY: `kqueue` descriptors are kernel-synchronized for concurrent `kevent` registration and
// polling from separate threads on Darwin.
unsafe impl Send for Poller {}
// SAFETY: same kernel-synchronized `kqueue` descriptor guarantee as `Send`.
unsafe impl Sync for Poller {}

impl Poller {
    /// Create a new Darwin `kqueue` poller.
    pub fn new() -> Result<Self> {
        // SAFETY: `kqueue()` takes no arguments and returns a fresh fd or -1.
        let kq = unsafe { kqueue() };
        if kq < 0 {
            return Err(Error::Io(format!("kqueue: {}", std::io::Error::last_os_error())));
        }
        Ok(Poller { kq })
    }

    /// Register `fd` for edge-triggered read / peer-disconnect (`EVFILT_READ | EV_CLEAR`) events.
    pub fn register_read(&self, fd: RawFd, token: usize) -> Result<()> {
        let ev = Kevent {
            ident: usize::try_from(fd).map_err(|_| Error::InvalidArgument("negative fd".into()))?,
            filter: EVFILT_READ,
            flags: EV_ADD | EV_CLEAR,
            fflags: 0,
            data: 0,
            udata: token as *mut c_void,
        };
        loop {
            // SAFETY: `ev` is a valid single-element changelist; eventlist is null with 0 len.
            let r = unsafe { kevent(self.kq, &ev, 1, core::ptr::null_mut(), 0, core::ptr::null()) };
            if r >= 0 {
                return Ok(());
            }
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(Error::Io(format!("kevent register_read: {err}")));
        }
    }

    /// Remove `fd` from the poller (ignores `ENOENT` if the fd was already closed/removed).
    pub fn deregister_read(&self, fd: RawFd) {
        let Ok(ident) = usize::try_from(fd) else {
            return;
        };
        let ev = Kevent {
            ident,
            filter: EVFILT_READ,
            flags: EV_DELETE,
            fflags: 0,
            data: 0,
            udata: core::ptr::null_mut(),
        };
        loop {
            // SAFETY: `ev` is a valid single-element changelist; eventlist is null with 0 len.
            let r = unsafe { kevent(self.kq, &ev, 1, core::ptr::null_mut(), 0, core::ptr::null()) };
            if r >= 0 || std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
                return;
            }
        }
    }

    /// Wait up to `timeout_ms` (`None` = block indefinitely) for ready events, replacing `out`.
    pub fn poll(&self, out: &mut Vec<PollEvent>, timeout_ms: Option<u32>) -> Result<usize> {
        out.clear();
        let mut raw = [Kevent {
            ident: 0,
            filter: 0,
            flags: 0,
            fflags: 0,
            data: 0,
            udata: core::ptr::null_mut(),
        }; 64];
        let ts = timeout_ms.map(|ms| Timespec {
            tv_sec: i64::from(ms / 1000),
            tv_nsec: i64::from(ms % 1000) * 1_000_000,
        });
        let ts_ptr = ts.as_ref().map_or(core::ptr::null(), |t| &raw const *t);
        // SAFETY: `raw` is a valid 64-element output buffer; `ts_ptr` is either null or valid.
        let n = unsafe { kevent(self.kq, core::ptr::null(), 0, raw.as_mut_ptr(), 64, ts_ptr) };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                return Ok(0);
            }
            return Err(Error::Io(format!("kevent poll: {err}")));
        }
        let count = n as usize;
        for ev in &raw[..count] {
            out.push(PollEvent {
                token: ev.udata as usize,
                readable: ev.filter == EVFILT_READ,
                eof: (ev.flags & EV_EOF) != 0,
                error: (ev.flags & EV_ERROR) != 0,
            });
        }
        Ok(count)
    }
}

impl Drop for Poller {
    fn drop(&mut self) {
        // SAFETY: `self.kq` is an owned descriptor created by `kqueue()`, closed once in `Drop`.
        let _ = unsafe { close(self.kq) };
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod poller_tests {
    use super::Poller;
    use std::net::{TcpListener, TcpStream};
    use std::os::fd::AsRawFd;

    #[test]
    fn kqueue_poller_detects_peer_disconnect_eof() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let client = TcpStream::connect(addr).expect("connect");
        let (server, _) = listener.accept().expect("accept");

        let poller = Poller::new().expect("kqueue");
        poller.register_read(server.as_raw_fd(), 42).expect("register");

        let mut events = Vec::new();
        assert_eq!(poller.poll(&mut events, Some(5)).expect("poll idle"), 0);

        drop(client);
        let n = poller.poll(&mut events, Some(200)).expect("poll eof");
        assert_eq!(n, 1);
        assert_eq!(events[0].token, 42);
        assert!(events[0].eof, "expected EV_EOF on peer disconnect");
        poller.deregister_read(server.as_raw_fd());
    }
}

#[cfg(test)]
mod interrupt_tests {
    use super::*;

    #[test]
    fn interrupt_handler_records_the_signal_and_keeps_inherited_ignores() {
        // an ignored SIGTERM (as under nohup) stays ignored; SIGINT gets the handler
        // SAFETY: plain disposition changes of this test process.
        unsafe {
            signal(SIGTERM, SIG_IGN);
            signal(SIGINT, SIG_DFL);
        }
        install_interrupt_handler();
        assert_eq!(disposition(SIGTERM), Some(SIG_IGN));
        assert_eq!(disposition(SIGINT), Some(on_interrupt as extern "C" fn(c_int) as usize));
        // the handler (called directly: no signal is sent) records which signal arrived and
        // restores the default actions
        clear_interrupt();
        on_interrupt(SIGINT);
        assert!(interrupt_requested());
        assert_eq!(interrupt_signal(), Some(SIGINT));
        assert_eq!(disposition(SIGINT), Some(SIG_DFL));
        assert_eq!(disposition(SIGTERM), Some(SIG_IGN), "an inherited ignore was reset by the other signal");
        clear_interrupt();
        assert!(!interrupt_requested() && interrupt_signal().is_none());
        request_interrupt();
        assert!(interrupt_requested() && interrupt_signal().is_none());
        // a programmatic clear removes a programmatic request only, never a recorded signal; and a
        // programmatic request never replaces one
        assert!(clear_programmatic_interrupt() && !interrupt_requested());
        assert!(!clear_programmatic_interrupt(), "nothing left to clear");
        on_interrupt(SIGTERM);
        request_interrupt();
        assert!(!clear_programmatic_interrupt());
        assert_eq!(interrupt_signal(), Some(SIGTERM));
        clear_interrupt();
        // SAFETY: restore the default action.
        unsafe { signal(SIGTERM, SIG_DFL) };
    }
}
