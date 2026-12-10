//! Minimal, dependency-free bindings to the Objective-C runtime (arm64 macOS only).
//!
//! Everything Metal needs goes through `objc_msgSend`, which we transmute to the exact
//! C signature of each selector at the call site (see [`msg!`]). On arm64 there is no
//! `objc_msgSend_stret`/`_fpret` split: struct and float returns use the normal AAPCS64 ABI.

#![allow(non_camel_case_types)]

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
compile_error!("objc-sys only supports aarch64-apple-darwin");

use core::ffi::{CStr, c_char, c_void};

#[repr(C)]
pub struct objc_object {
    _private: [u8; 0],
}

/// An Objective-C object pointer (`id`).
pub type id = *mut objc_object;
pub type Class = id;
pub type BOOL = bool; // arm64: BOOL is C `bool`
pub type NSUInteger = usize;
pub type NSInteger = isize;

pub const NIL: id = core::ptr::null_mut();

#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SEL(pub *const c_void);
unsafe impl Send for SEL {}
unsafe impl Sync for SEL {}

#[link(name = "objc")]
unsafe extern "C" {
    pub fn objc_getClass(name: *const c_char) -> Class;
    pub fn sel_registerName(name: *const c_char) -> SEL;
    /// Never call directly: transmute to the concrete signature (see [`msg!`]).
    pub fn objc_msgSend();
    pub fn objc_retain(obj: id) -> id;
    pub fn objc_release(obj: id);
    pub fn objc_autoreleasePoolPush() -> *mut c_void;
    pub fn objc_autoreleasePoolPop(pool: *mut c_void);
}

// Foundation must be linked for NSString/NSError classes to be registered.
#[link(name = "Foundation", kind = "framework")]
unsafe extern "C" {}

/// Look up a class by NUL-terminated name. Panics if the class does not exist.
pub fn class(name: &CStr) -> Class {
    let c = unsafe { objc_getClass(name.as_ptr()) };
    assert!(!c.is_null(), "Objective-C class {name:?} not found");
    c
}

/// Register/lookup a selector by NUL-terminated name.
pub fn sel(name: &CStr) -> SEL {
    unsafe { sel_registerName(name.as_ptr()) }
}

/// Send a message with an explicit C signature.
///
/// ```ignore
/// let len: usize = msg!(usize; buf, "length");
/// msg!((); enc, "setBuffer:offset:atIndex:", b => id, 0usize => usize, 1usize => usize);
/// ```
///
/// The selector is resolved once per call site and cached.
///
/// # Safety
/// Expands to a raw `objc_msgSend`, so it must be used inside an `unsafe` block. The caller
/// guarantees the receiver is a valid object (or nil), the selector exists on it, and the
/// declared argument/return types match the method's real C signature.
#[macro_export]
macro_rules! msg {
    ($ret:ty; $obj:expr, $sel:literal $(, $arg:expr => $t:ty)* $(,)?) => {{
        static SEL_CACHE: ::std::sync::OnceLock<$crate::SEL> = ::std::sync::OnceLock::new();
        let s = *SEL_CACHE.get_or_init(|| {
            $crate::sel(::core::ffi::CStr::from_bytes_with_nul(concat!($sel, "\0").as_bytes()).unwrap())
        });
        let f: unsafe extern "C" fn($crate::id, $crate::SEL $(, $t)*) -> $ret =
            $crate::__msg_send_fn();
        f($obj as $crate::id, s $(, $arg)*)
    }};
}

#[doc(hidden)]
/// Reinterpret `objc_msgSend` as a concrete signature. Only for use by [`msg!`].
pub unsafe fn __msg_send_fn<F: Copy>() -> F {
    assert_eq!(size_of::<F>(), size_of::<unsafe extern "C" fn()>());
    let f = objc_msgSend as unsafe extern "C" fn();
    unsafe { core::mem::transmute_copy(&f) }
}

/// Owned (+1 retained) Objective-C object. Releases on drop.
#[repr(transparent)]
#[derive(Debug)]
pub struct Id(core::ptr::NonNull<objc_object>);

impl Id {
    /// Take ownership of an object we already hold a +1 reference to
    /// (results of `alloc/new/copy/mutableCopy/Create*`). Returns `None` for nil.
    pub unsafe fn from_owned(p: id) -> Option<Self> {
        core::ptr::NonNull::new(p).map(Id)
    }
    /// Retain an autoreleased/borrowed object so we own it.
    pub unsafe fn from_retained_autoreleased(p: id) -> Option<Self> {
        if p.is_null() {
            return None;
        }
        unsafe { Some(Id(core::ptr::NonNull::new_unchecked(objc_retain(p)))) }
    }
    pub fn as_ptr(&self) -> id {
        self.0.as_ptr()
    }
}

impl Clone for Id {
    fn clone(&self) -> Self {
        unsafe { Id(core::ptr::NonNull::new_unchecked(objc_retain(self.as_ptr()))) }
    }
}

impl Drop for Id {
    fn drop(&mut self) {
        unsafe { objc_release(self.as_ptr()) }
    }
}

/// Run `f` inside an autorelease pool.
pub fn autoreleasepool<R>(f: impl FnOnce() -> R) -> R {
    struct Pool(*mut c_void);
    impl Drop for Pool {
        fn drop(&mut self) {
            unsafe { objc_autoreleasePoolPop(self.0) }
        }
    }
    let _p = Pool(unsafe { objc_autoreleasePoolPush() });
    f()
}

const NS_UTF8_STRING_ENCODING: NSUInteger = 4;

/// Create an owned NSString from a Rust str (+1, no autorelease involved).
pub fn nsstring(s: &str) -> Id {
    let cls = class(c"NSString");
    // SAFETY: NSString class + standard alloc/init with matching signatures.
    let p: id = unsafe {
        let alloc: id = msg!(id; cls, "alloc");
        msg!(id; alloc, "initWithBytes:length:encoding:",
            s.as_ptr() as *const c_void => *const c_void,
            s.len() => NSUInteger,
            NS_UTF8_STRING_ENCODING => NSUInteger)
    };
    unsafe { Id::from_owned(p) }.expect("NSString init failed")
}

/// Copy an NSString (borrowed) into a Rust String. Call inside an autorelease pool.
/// # Safety
/// `s` must be nil or a valid NSString.
pub unsafe fn string_from_nsstring(s: id) -> String {
    if s.is_null() {
        return String::new();
    }
    let p: *const c_char = unsafe { msg!(*const c_char; s, "UTF8String") };
    if p.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

/// `[error localizedDescription]` as a Rust String (borrowed NSError).
/// # Safety
/// `err` must be nil or a valid NSError.
pub unsafe fn nserror_description(err: id) -> String {
    if err.is_null() {
        return "unknown error (nil NSError)".into();
    }
    autoreleasepool(|| {
        unsafe {
            let d: id = msg!(id; err, "localizedDescription");
            string_from_nsstring(d)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nsstring_roundtrip() {
        autoreleasepool(|| {
            let s = nsstring("hello, métal");
            assert_eq!(unsafe { string_from_nsstring(s.as_ptr()) }, "hello, métal");
            let len: NSUInteger = unsafe { msg!(NSUInteger; s.as_ptr(), "lengthOfBytesUsingEncoding:", 4usize => NSUInteger) };
            assert_eq!(len, "hello, métal".len());
        });
    }
}
