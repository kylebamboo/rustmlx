//! Small, safe wrappers over macOS system queries (used to stamp FP baseline records).

use core::ffi::{CStr, c_char, c_void};

#[link(name = "System")]
unsafe extern "C" {
    fn sysctlbyname(name: *const c_char, oldp: *mut c_void, oldlenp: *mut usize, newp: *mut c_void, newlen: usize) -> i32;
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
