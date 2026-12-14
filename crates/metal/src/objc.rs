//! Private Objective-C runtime FFI: the ONLY place `objc_msgSend` is reinterpreted.
//!
//! Nothing here is public. The rest of the crate talks to Objective-C only through
//! [`Id`] (RAII, +1 retained) and the crate-local [`msg!`] macro.
//!
//! arm64 note: there is no `objc_msgSend_stret`/`_fpret` split; struct and float returns
//! use the normal AAPCS64 ABI, so one entry point serves every signature.

#![allow(non_camel_case_types)]

use core::ffi::{CStr, c_char, c_void};

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
compile_error!("the metal crate only supports aarch64-apple-darwin");

#[repr(C)]
pub(crate) struct objc_object {
    _private: [u8; 0],
}

/// A raw Objective-C object pointer. Crate-private by design.
pub(crate) type id = *mut objc_object;
pub(crate) type NSUInteger = usize;
pub(crate) type NSInteger = isize;
pub(crate) const NIL: id = core::ptr::null_mut();

/// A registered selector. Selectors are interned, immutable runtime constants.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct Sel(*const c_void);

// SAFETY: (Send/Sync audit) a Sel is a pointer to an interned, never-freed, immutable
// selector name owned by the Objective-C runtime; sharing it across threads is how the
// runtime itself uses it.
unsafe impl Send for Sel {}
// SAFETY: see the Send impl above.
unsafe impl Sync for Sel {}

#[link(name = "objc")]
unsafe extern "C" {
    fn objc_getClass(name: *const c_char) -> id;
    fn sel_registerName(name: *const c_char) -> Sel;
    /// Never called with this signature: reinterpreted per call site by [`msg_send_fn`].
    fn objc_msgSend();
    fn objc_retain(obj: id) -> id;
    fn objc_release(obj: id);
    fn objc_autoreleasePoolPush() -> *mut c_void;
    fn objc_autoreleasePoolPop(pool: *mut c_void);
}

// Foundation must be linked for NSString/NSError to be registered with the runtime.
#[link(name = "Foundation", kind = "framework")]
unsafe extern "C" {}

/// Look up a class by name. `None` if the class is not registered.
pub(crate) fn class(name: &CStr) -> Option<id> {
    // SAFETY: `name` is a valid NUL-terminated string; objc_getClass only reads it.
    let c = unsafe { objc_getClass(name.as_ptr()) };
    (!c.is_null()).then_some(c)
}

/// Register/look up a selector.
pub(crate) fn sel(name: &CStr) -> Sel {
    // SAFETY: `name` is a valid NUL-terminated string; the runtime copies/interns it.
    unsafe { sel_registerName(name.as_ptr()) }
}

/// Reinterpret `objc_msgSend` as the concrete function-pointer type `F`.
///
/// # Safety
/// `F` must be an `unsafe extern "C" fn(id, Sel, ...) -> R` whose argument and return
/// types exactly match the Objective-C method that will be invoked through it.
pub(crate) unsafe fn msg_send_fn<F: Copy>() -> F {
    const { assert!(size_of::<F>() == size_of::<unsafe extern "C" fn()>()) };
    let f = objc_msgSend as unsafe extern "C" fn();
    // SAFETY: sizes are equal (checked at compile time); the caller guarantees `F` is a
    // function-pointer type with the method's real C signature.
    unsafe { core::mem::transmute_copy(&f) }
}

/// Send `$sel` to `$obj` with an explicit C signature. Crate-local; must be used inside
/// an `unsafe` block whose SAFETY comment establishes:
/// 1. `$obj` is a live object (or nil) that implements `$sel`, and
/// 2. the declared argument/return types match the method's C signature in the SDK headers.
///
/// The selector is resolved once per call site and cached.
macro_rules! msg {
    ($ret:ty; $obj:expr, $sel:literal $(, $arg:expr => $t:ty)* $(,)?) => {{
        static SEL_CACHE: ::std::sync::OnceLock<$crate::objc::Sel> = ::std::sync::OnceLock::new();
        let s = *SEL_CACHE.get_or_init(|| $crate::objc::sel(
            match ::core::ffi::CStr::from_bytes_with_nul(concat!($sel, "\0").as_bytes()) {
                Ok(c) => c,
                Err(_) => unreachable!(), // literal + appended NUL, no interior NULs
            }));
        let f: unsafe extern "C" fn($crate::objc::id, $crate::objc::Sel $(, $t)*) -> $ret =
            $crate::objc::msg_send_fn();
        f($obj, s $(, $arg)*)
    }};
}
pub(crate) use msg;

/// Owned (+1 retained) Objective-C object. Releases on drop.
#[repr(transparent)]
#[derive(Debug)]
pub(crate) struct Id(core::ptr::NonNull<objc_object>);

impl Id {
    /// Take ownership of a +1 reference (results of `alloc/new/copy/Create*`).
    /// `None` for nil.
    ///
    /// # Safety
    /// `p` must be nil or a valid object whose +1 reference the caller transfers to us.
    pub(crate) unsafe fn from_owned(p: id) -> Option<Self> {
        core::ptr::NonNull::new(p).map(Id)
    }

    /// Retain a borrowed/autoreleased object so we own an independent +1 reference.
    ///
    /// # Safety
    /// `p` must be nil or a valid object.
    pub(crate) unsafe fn retain(p: id) -> Option<Self> {
        let p = core::ptr::NonNull::new(p)?;
        // SAFETY: `p` is a valid object (caller contract); objc_retain returns its argument.
        unsafe { objc_retain(p.as_ptr()) };
        Some(Id(p))
    }

    pub(crate) fn as_ptr(&self) -> id {
        self.0.as_ptr()
    }
}

impl Drop for Id {
    fn drop(&mut self) {
        // SAFETY: we own exactly one +1 reference, released exactly once here.
        unsafe { objc_release(self.as_ptr()) }
    }
}

/// Run `f` inside an autorelease pool (pops even if `f` panics).
pub fn autoreleasepool<R>(f: impl FnOnce() -> R) -> R {
    struct Pool(*mut c_void);
    impl Drop for Pool {
        fn drop(&mut self) {
            // SAFETY: pops the token returned by the matching push, on the same thread,
            // in LIFO order (Pool is a stack-local guard).
            unsafe { objc_autoreleasePoolPop(self.0) }
        }
    }
    // SAFETY: push has no preconditions; the token is popped by the guard above.
    let _p = Pool(unsafe { objc_autoreleasePoolPush() });
    f()
}

const NS_UTF8_STRING_ENCODING: NSUInteger = 4;

/// Owned NSString from a Rust str. `None` only if Foundation is unavailable.
pub(crate) fn nsstring(s: &str) -> Option<Id> {
    let cls = class(c"NSString")?;
    // SAFETY: `cls` is the NSString class. `alloc` -> +1 uninitialised instance;
    // `initWithBytes:length:encoding:` (NSString.h: (const void*, NSUInteger, NSStringEncoding))
    // consumes it and returns a +1 initialised string or nil. The bytes are valid for `len`.
    unsafe {
        let alloc: id = msg!(id; cls, "alloc");
        let p: id = msg!(id; alloc, "initWithBytes:length:encoding:",
            s.as_ptr() as *const c_void => *const c_void,
            s.len() => NSUInteger,
            NS_UTF8_STRING_ENCODING => NSUInteger);
        Id::from_owned(p)
    }
}

/// Owned `NSURL` (`fileURLWithPath:isDirectory: false`) from a UTF-8 filesystem path.
pub(crate) fn file_url(path: &str) -> Option<Id> {
    let cls = class(c"NSURL")?;
    let s = nsstring(path)?;
    // SAFETY: `cls` is NSURL, `s` is a valid NSString; `fileURLWithPath:isDirectory:` returns an
    // autoreleased NSURL or nil, retained immediately via `Id::retain`.
    unsafe {
        let p: id = msg!(id; cls, "fileURLWithPath:isDirectory:", s.as_ptr() => id, false => bool);
        Id::retain(p)
    }
}

/// Single-element `NSArray` containing `obj`.
pub(crate) fn nsarray_one(obj: id) -> Option<Id> {
    if obj.is_null() {
        return None;
    }
    let cls = class(c"NSArray")?;
    // SAFETY: `cls` is NSArray, `obj` is a live non-null Objective-C object; `arrayWithObject:`
    // returns an autoreleased NSArray or nil, retained immediately via `Id::retain`.
    unsafe {
        let p: id = msg!(id; cls, "arrayWithObject:", obj => id);
        Id::retain(p)
    }
}

/// Copy an NSString into a Rust String.
///
/// # Safety
/// `s` must be nil or a valid NSString. Call inside an autorelease pool.
pub(crate) unsafe fn string_from_nsstring(s: id) -> String {
    if s.is_null() {
        return String::new();
    }
    // SAFETY: `s` is a valid NSString (caller contract); `UTF8String` returns a
    // NUL-terminated buffer valid until the enclosing autorelease pool drains, and we
    // copy it out before returning.
    unsafe {
        let p: *const c_char = msg!(*const c_char; s, "UTF8String");
        if p.is_null() { String::new() } else { CStr::from_ptr(p).to_string_lossy().into_owned() }
    }
}

/// `[err localizedDescription]` as a Rust String.
///
/// # Safety
/// `err` must be nil or a valid NSError.
pub(crate) unsafe fn nserror_description(err: id) -> String {
    if err.is_null() {
        return "unknown error (nil NSError)".into();
    }
    autoreleasepool(|| {
        // SAFETY: `err` is a valid NSError (caller contract); `localizedDescription`
        // returns an autoreleased NSString, consumed inside this pool.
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
            let s = nsstring("hello, métal").unwrap();
            // SAFETY: `s` is a live NSString we own.
            assert_eq!(unsafe { string_from_nsstring(s.as_ptr()) }, "hello, métal");
            // SAFETY: as above; lengthOfBytesUsingEncoding: is (NSStringEncoding) -> NSUInteger.
            let len: NSUInteger = unsafe { msg!(NSUInteger; s.as_ptr(), "lengthOfBytesUsingEncoding:", 4usize => NSUInteger) };
            assert_eq!(len, "hello, métal".len());
        });
    }
}
