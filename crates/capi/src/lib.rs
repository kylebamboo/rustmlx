#![allow(unsafe_code, clippy::missing_safety_doc)]
//! Zero-dependency C ABI (`librustmlx_capi`) for `rustmlx`.
//!
//! # Safety
//! - Every `pub unsafe extern "C"` entry point requires that any non-null input pointer (`data`,
//!   `shape`, `json_utf8`, `text_utf8`, `path`, `tokens`, `ids`, `stop_tokens`) references valid,
//!   initialized memory for the accompanying element/byte count (or is NUL-terminated for C-string
//!   path arguments), and that any non-null output pointer (`out_*`) is valid and aligned for writes
//!   up to the accompanying `capacity` (or `1` scalar). Passing null pointers is checked and
//!   rejected cleanly with `RX_ERR_INVALID_ARGUMENT` (except explicit size-query calls documented
//!   in `include/rustmlx.h` where `out_buf == NULL && capacity == 0`).
//!
//! Safety architecture:
//! - Opaque objects (`Array`, `Tokenizer`, `LlamaModel`, `KvCache`, `BertModel`) never cross the
//!   FFI boundary as raw heap pointers. Instead, they live inside a process-wide `Mutex<HashMap<u64, _>>`
//!   handle table keyed by monotonically increasing non-zero `u64` ids. Passing `0`, a forged id,
//!   or an already-freed id returns `RX_ERR_INVALID_HANDLE` instead of causing use-after-free UB.
//! - Every exported `extern "C"` entry point catches unwinding panics (`catch_unwind`) and checks
//!   every pointer argument for null before constructing slices.
//! - Thread-local `LAST_ERROR` holds a NUL-terminated UTF-8 message readable via `rx_last_error()`.

mod generate;
mod models;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_model;

use rustmlx::{Array, BinaryOp, Device, Dtype, Error};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

pub const RX_OK: i32 = 0;
pub const RX_ERR_INVALID_ARGUMENT: i32 = 1;
pub const RX_ERR_FORMAT: i32 = 2;
pub const RX_ERR_IO: i32 = 3;
pub const RX_ERR_UNSUPPORTED: i32 = 4;
pub const RX_ERR_INTERNAL: i32 = 5;
pub const RX_ERR_INVALID_HANDLE: i32 = 6;

const VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();
const EMPTY_CSTR: &[u8] = b"\0";

thread_local! {
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

pub(crate) struct Registry<T> {
    map: Mutex<HashMap<u64, T>>,
}

impl<T> Registry<T> {
    fn new() -> Self {
        Self { map: Mutex::new(HashMap::new()) }
    }

    pub(crate) fn insert(&self, val: T) -> u64 {
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let mut guard = self.map.lock().unwrap_or_else(|e| e.into_inner());
        guard.insert(id, val);
        id
    }

    pub(crate) fn get_cloned(&self, id: u64) -> std::result::Result<T, FfiError>
    where
        T: Clone,
    {
        if id == 0 {
            return Err(FfiError::InvalidHandle("null handle (0)".into()));
        }
        let guard = self.map.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .get(&id)
            .cloned()
            .ok_or_else(|| FfiError::InvalidHandle(format!("unknown or freed handle {id}")))
    }

    pub(crate) fn remove(&self, id: u64) -> std::result::Result<T, FfiError> {
        if id == 0 {
            return Err(FfiError::InvalidHandle("null handle (0)".into()));
        }
        let mut guard = self.map.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .remove(&id)
            .ok_or_else(|| FfiError::InvalidHandle(format!("unknown or already-freed handle {id}")))
    }
}

pub(crate) fn arrays() -> &'static Registry<Array> {
    static REG: OnceLock<Registry<Array>> = OnceLock::new();
    REG.get_or_init(Registry::new)
}

pub(crate) fn tokenizers() -> &'static Registry<Arc<rustmlx::tokenizer::Tokenizer>> {
    static REG: OnceLock<Registry<Arc<rustmlx::tokenizer::Tokenizer>>> = OnceLock::new();
    REG.get_or_init(Registry::new)
}

/// Causal decoders sit behind an `RwLock`: forwards and generations share a read lock, while
/// `rx_model_lora_load` / `_lora_detach` / `_set_exec_mode` take the write lock.
pub(crate) fn llama_models() -> &'static Registry<Arc<ModelSlot>> {
    static REG: OnceLock<Registry<Arc<ModelSlot>>> = OnceLock::new();
    REG.get_or_init(Registry::new)
}

/// A registered causal decoder: the model under its lock plus an `epoch` that every successful
/// weight or execution-mode change (LoRA attach / detach, `rx_model_set_exec_mode`) increments.
pub(crate) struct ModelSlot {
    pub(crate) lock: RwLock<rustmlx::nn::LlamaModel>,
    pub(crate) epoch: AtomicU64,
}

/// A registered KV cache with the model handle and `ModelSlot::epoch` it was created under;
/// `rx_model_forward` refuses it once either no longer matches.
pub(crate) struct CacheSlot {
    pub(crate) cache: Mutex<rustmlx::kvcache::KvCache>,
    pub(crate) model: u64,
    pub(crate) epoch: u64,
}

pub(crate) fn kv_caches() -> &'static Registry<Arc<CacheSlot>> {
    static REG: OnceLock<Registry<Arc<CacheSlot>>> = OnceLock::new();
    REG.get_or_init(Registry::new)
}

pub(crate) fn bert_models() -> &'static Registry<Arc<rustmlx::bert::BertModel>> {
    static REG: OnceLock<Registry<Arc<rustmlx::bert::BertModel>>> = OnceLock::new();
    REG.get_or_init(Registry::new)
}

pub(crate) enum FfiError {
    Rustmlx(Error),
    InvalidHandle(String),
    InvalidArg(String),
    Internal(String),
}

impl From<Error> for FfiError {
    fn from(e: Error) -> Self {
        FfiError::Rustmlx(e)
    }
}

impl FfiError {
    fn into_status(self) -> (i32, String) {
        match self {
            FfiError::InvalidHandle(m) => (RX_ERR_INVALID_HANDLE, m),
            FfiError::InvalidArg(m) => (RX_ERR_INVALID_ARGUMENT, m),
            FfiError::Internal(m) => (RX_ERR_INTERNAL, m),
            FfiError::Rustmlx(e) => {
                let msg = e.to_string();
                let code = match e {
                    Error::InvalidArgument(_) => RX_ERR_INVALID_ARGUMENT,
                    Error::Format(_) => RX_ERR_FORMAT,
                    Error::Io(_) => RX_ERR_IO,
                    Error::Unsupported(_) => RX_ERR_UNSUPPORTED,
                    _ => RX_ERR_INTERNAL,
                };
                (code, msg)
            }
        }
    }
}

fn set_last_error(msg: String) {
    let clean = msg.replace('\0', " ");
    let cstr = CString::new(clean).ok();
    let _ = LAST_ERROR.try_with(|slot| {
        *slot.borrow_mut() = cstr;
    });
}

pub(crate) fn ffi_guard(f: impl FnOnce() -> std::result::Result<(), FfiError>) -> i32 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => RX_OK,
        Ok(Err(err)) => {
            let (code, msg) = err.into_status();
            set_last_error(msg);
            code
        }
        Err(_) => {
            set_last_error("rustmlx C ABI caught an internal Rust panic".into());
            RX_ERR_INTERNAL
        }
    }
}

pub(crate) fn parse_device(code: i32) -> std::result::Result<Device, FfiError> {
    match code {
        0 => Ok(Device::Gpu),
        1 => Ok(Device::Cpu),
        other => Err(FfiError::InvalidArg(format!("invalid rx_device_t {other} (expected 0=GPU or 1=CPU)"))),
    }
}

pub(crate) fn device_code(d: Device) -> i32 {
    match d {
        Device::Gpu => 0,
        Device::Cpu => 1,
    }
}

pub(crate) fn parse_dtype(code: i32) -> std::result::Result<Dtype, FfiError> {
    match code {
        0 => Ok(Dtype::F32),
        1 => Ok(Dtype::F16),
        2 => Ok(Dtype::BF16),
        3 => Ok(Dtype::U32),
        other => Err(FfiError::InvalidArg(format!("invalid rx_dtype_t {other}"))),
    }
}

pub(crate) fn dtype_code(dt: Dtype) -> i32 {
    match dt {
        Dtype::F32 => 0,
        Dtype::F16 => 1,
        Dtype::BF16 => 2,
        Dtype::U32 => 3,
    }
}

pub(crate) unsafe fn read_cstr<'a>(ptr: *const c_char, name: &str) -> std::result::Result<&'a str, FfiError> {
    if ptr.is_null() {
        return Err(FfiError::InvalidArg(format!("{name} pointer is null")));
    }
    // SAFETY: Caller guarantees `ptr` points to a valid NUL-terminated C string for the duration of the FFI call.
    let cstr = unsafe { CStr::from_ptr(ptr) };
    cstr.to_str()
        .map_err(|e| FfiError::InvalidArg(format!("{name} is not valid UTF-8: {e}")))
}

pub(crate) unsafe fn read_slice<'a, T>(ptr: *const T, len: usize, name: &str) -> std::result::Result<&'a [T], FfiError> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(FfiError::InvalidArg(format!("{name} pointer is null with len {len}")));
    }
    if !ptr.is_aligned() {
        return Err(FfiError::InvalidArg(format!("{name} pointer is unaligned")));
    }
    if len
        .checked_mul(std::mem::size_of::<T>())
        .is_none_or(|b| b > isize::MAX as usize)
    {
        return Err(FfiError::InvalidArg(format!("{name} byte length overflows isize::MAX")));
    }
    // SAFETY: Non-null, aligned `ptr` with `len * size_of::<T>() <= isize::MAX` promised valid by C caller.
    Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
}

pub(crate) unsafe fn write_slice<T: Copy>(ptr: *mut T, src: &[T], name: &str) -> std::result::Result<(), FfiError> {
    if src.is_empty() {
        return Ok(());
    }
    if ptr.is_null() {
        return Err(FfiError::InvalidArg(format!("{name} pointer is null")));
    }
    if !ptr.is_aligned() {
        return Err(FfiError::InvalidArg(format!("{name} pointer is unaligned")));
    }
    if src
        .len()
        .checked_mul(std::mem::size_of::<T>())
        .is_none_or(|b| b > isize::MAX as usize)
    {
        return Err(FfiError::InvalidArg(format!("{name} byte length overflows isize::MAX")));
    }
    // SAFETY: Non-null, aligned `ptr` with `src.len() * size_of::<T>() <= isize::MAX` and caller-checked capacity.
    let dst = unsafe { std::slice::from_raw_parts_mut(ptr, src.len()) };
    dst.copy_from_slice(src);
    Ok(())
}

pub(crate) unsafe fn write_out<T>(ptr: *mut T, val: T, name: &str) -> std::result::Result<(), FfiError> {
    if ptr.is_null() {
        return Err(FfiError::InvalidArg(format!("{name} output pointer is null")));
    }
    if !ptr.is_aligned() {
        return Err(FfiError::InvalidArg(format!("{name} output pointer is unaligned")));
    }
    // SAFETY: Non-null, aligned output pointer provided by C caller for writing a single `T`.
    unsafe { ptr.write(val) };
    Ok(())
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_version() -> *const c_char {
    VERSION_CSTR.as_ptr().cast::<c_char>()
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_last_error() -> *const c_char {
    LAST_ERROR
        .try_with(|slot| match slot.borrow().as_ref() {
            Some(s) => s.as_ptr(),
            None => EMPTY_CSTR.as_ptr().cast::<c_char>(),
        })
        .unwrap_or_else(|_| EMPTY_CSTR.as_ptr().cast::<c_char>())
}

/// Copy the last error into `buf` (see `rustmlx.h`). Writes no error of its own on success, so
/// the stored message survives; a null `out_len` (or `buf` with `capacity > 0`) is refused with
/// `RX_ERR_INVALID_ARGUMENT` and leaves the stored message unchanged too.
///
/// # Safety
/// `buf` must be valid for `capacity` bytes of writes when non-null; `out_len` valid for one write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_last_error_copy(buf: *mut c_char, capacity: usize, out_len: *mut usize) -> i32 {
    if out_len.is_null() || (buf.is_null() && capacity > 0) || !out_len.is_aligned() {
        return RX_ERR_INVALID_ARGUMENT;
    }
    let msg: Vec<u8> = LAST_ERROR.try_with(|slot| slot.borrow().as_ref().map(|s| s.as_bytes().to_vec())).ok().flatten().unwrap_or_default();
    // SAFETY: `out_len` is non-null and aligned (checked above), writable per the contract.
    unsafe { out_len.write(msg.len()) };
    if capacity > 0 {
        let n = msg.len().min(capacity - 1);
        // SAFETY: `buf` is non-null (checked above) and valid for `capacity > n` bytes per the contract.
        unsafe {
            std::ptr::copy_nonoverlapping(msg.as_ptr(), buf.cast::<u8>(), n);
            buf.add(n).write(0);
        }
    }
    RX_OK
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_clear_error() {
    let _ = LAST_ERROR.try_with(|slot| {
        *slot.borrow_mut() = None;
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_array_from_f32(
    data: *const f32,
    data_len: usize,
    shape: *const usize,
    ndim: usize,
    device: i32,
    out_handle: *mut u64,
) -> i32 {
    ffi_guard(|| {
        if out_handle.is_null() {
            return Err(FfiError::InvalidArg("out_handle is null".into()));
        }
        let dev = parse_device(device)?;
        // SAFETY: Forwarded FFI slice arguments checked for null when non-empty.
        let dims = unsafe { read_slice(shape, ndim, "shape")? };
        // SAFETY: Forwarded FFI data slice checked for null when `data_len > 0`.
        let vals = unsafe { read_slice(data, data_len, "data")? };
        let arr = Array::from_slice(vals, dims, dev)?;
        // SAFETY: `out_handle` verified non-null above.
        unsafe { write_out(out_handle, arrays().insert(arr), "out_handle") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_array_from_u32(
    data: *const u32,
    data_len: usize,
    shape: *const usize,
    ndim: usize,
    device: i32,
    out_handle: *mut u64,
) -> i32 {
    ffi_guard(|| {
        if out_handle.is_null() {
            return Err(FfiError::InvalidArg("out_handle is null".into()));
        }
        let dev = parse_device(device)?;
        // SAFETY: Forwarded FFI slice arguments checked for null when non-empty.
        let dims = unsafe { read_slice(shape, ndim, "shape")? };
        // SAFETY: Forwarded FFI data slice checked for null when `data_len > 0`.
        let vals = unsafe { read_slice(data, data_len, "data")? };
        let arr = Array::from_indices(vals, dims, dev)?;
        // SAFETY: `out_handle` verified non-null above.
        unsafe { write_out(out_handle, arrays().insert(arr), "out_handle") }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_array_eval(handle: u64) -> i32 {
    ffi_guard(|| {
        let arr = arrays().get_cloned(handle)?;
        arr.eval()?;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_array_ndim(handle: u64, out_ndim: *mut usize) -> i32 {
    ffi_guard(|| {
        let arr = arrays().get_cloned(handle)?;
        // SAFETY: `write_out` checks `out_ndim` for null.
        unsafe { write_out(out_ndim, arr.ndim(), "out_ndim") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_array_size(handle: u64, out_size: *mut usize) -> i32 {
    ffi_guard(|| {
        let arr = arrays().get_cloned(handle)?;
        // SAFETY: `write_out` checks `out_size` for null.
        unsafe { write_out(out_size, arr.size(), "out_size") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_array_dtype(handle: u64, out_dtype: *mut i32) -> i32 {
    ffi_guard(|| {
        let arr = arrays().get_cloned(handle)?;
        // SAFETY: `write_out` checks `out_dtype` for null.
        unsafe { write_out(out_dtype, dtype_code(arr.dtype()), "out_dtype") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_array_device(handle: u64, out_device: *mut i32) -> i32 {
    ffi_guard(|| {
        let arr = arrays().get_cloned(handle)?;
        // SAFETY: `write_out` checks `out_device` for null.
        unsafe { write_out(out_device, device_code(arr.device()), "out_device") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_array_shape(handle: u64, out_dims: *mut usize, capacity: usize) -> i32 {
    ffi_guard(|| {
        let arr = arrays().get_cloned(handle)?;
        let sh = arr.shape();
        if capacity < sh.len() {
            return Err(FfiError::InvalidArg(format!("shape buffer capacity {capacity} < ndim {}", sh.len())));
        }
        // SAFETY: `write_slice` validates `out_dims` for non-null, alignment, and byte bounds (`capacity >= sh.len()`).
        unsafe { write_slice(out_dims, sh, "out_dims") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_array_astype(handle: u64, dtype: i32, out_handle: *mut u64) -> i32 {
    ffi_guard(|| {
        if out_handle.is_null() {
            return Err(FfiError::InvalidArg("out_handle is null".into()));
        }
        let arr = arrays().get_cloned(handle)?;
        let y = arr.try_astype(parse_dtype(dtype)?)?;
        // SAFETY: `out_handle` verified non-null above.
        unsafe { write_out(out_handle, arrays().insert(y), "out_handle") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_array_to_device(handle: u64, device: i32, out_handle: *mut u64) -> i32 {
    ffi_guard(|| {
        if out_handle.is_null() {
            return Err(FfiError::InvalidArg("out_handle is null".into()));
        }
        let arr = arrays().get_cloned(handle)?;
        let y = arr.on(parse_device(device)?);
        // SAFETY: `out_handle` verified non-null above.
        unsafe { write_out(out_handle, arrays().insert(y), "out_handle") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_array_to_f32(handle: u64, out_data: *mut f32, capacity: usize) -> i32 {
    ffi_guard(|| {
        let arr = arrays().get_cloned(handle)?;
        let vec = arr.try_astype(Dtype::F32)?.to_vec()?;
        if capacity < vec.len() {
            return Err(FfiError::InvalidArg(format!("out_data capacity {capacity} < array size {}", vec.len())));
        }
        // SAFETY: `write_slice` validates `out_data` for non-null, alignment, and byte bounds (`capacity >= vec.len()`).
        unsafe { write_slice(out_data, &vec, "out_data") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_array_to_bits(handle: u64, out_bits: *mut u32, capacity: usize) -> i32 {
    ffi_guard(|| {
        let arr = arrays().get_cloned(handle)?;
        let vec = arr.to_bits()?;
        if capacity < vec.len() {
            return Err(FfiError::InvalidArg(format!("out_bits capacity {capacity} < array size {}", vec.len())));
        }
        // SAFETY: `write_slice` validates `out_bits` for non-null, alignment, and byte bounds (`capacity >= vec.len()`).
        unsafe { write_slice(out_bits, &vec, "out_bits") }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_array_free(handle: u64) -> i32 {
    ffi_guard(|| {
        let _ = arrays().remove(handle)?;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_array_add(a: u64, b: u64, out_handle: *mut u64) -> i32 {
    ffi_guard(|| {
        if out_handle.is_null() {
            return Err(FfiError::InvalidArg("out_handle is null".into()));
        }
        let (xa, xb) = (arrays().get_cloned(a)?, arrays().get_cloned(b)?);
        let y = xa.try_binary(&xb, BinaryOp::Add)?;
        // SAFETY: `out_handle` verified non-null above.
        unsafe { write_out(out_handle, arrays().insert(y), "out_handle") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_array_mul(a: u64, b: u64, out_handle: *mut u64) -> i32 {
    ffi_guard(|| {
        if out_handle.is_null() {
            return Err(FfiError::InvalidArg("out_handle is null".into()));
        }
        let (xa, xb) = (arrays().get_cloned(a)?, arrays().get_cloned(b)?);
        let y = xa.try_binary(&xb, BinaryOp::Mul)?;
        // SAFETY: `out_handle` verified non-null above.
        unsafe { write_out(out_handle, arrays().insert(y), "out_handle") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_array_matmul(a: u64, b: u64, out_handle: *mut u64) -> i32 {
    ffi_guard(|| {
        if out_handle.is_null() {
            return Err(FfiError::InvalidArg("out_handle is null".into()));
        }
        let (xa, xb) = (arrays().get_cloned(a)?, arrays().get_cloned(b)?);
        let y = xa.try_matmul(&xb)?;
        // SAFETY: `out_handle` verified non-null above.
        unsafe { write_out(out_handle, arrays().insert(y), "out_handle") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_array_softmax(x: u64, axis: isize, out_handle: *mut u64) -> i32 {
    ffi_guard(|| {
        if out_handle.is_null() {
            return Err(FfiError::InvalidArg("out_handle is null".into()));
        }
        let arr = arrays().get_cloned(x)?;
        let y = arr.try_softmax(axis)?;
        // SAFETY: `out_handle` verified non-null above.
        unsafe { write_out(out_handle, arrays().insert(y), "out_handle") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_array_rms_norm(x: u64, weight: u64, eps: f32, out_handle: *mut u64) -> i32 {
    ffi_guard(|| {
        if out_handle.is_null() {
            return Err(FfiError::InvalidArg("out_handle is null".into()));
        }
        let (xa, wa) = (arrays().get_cloned(x)?, arrays().get_cloned(weight)?);
        let y = xa.try_rms_norm(&wa, eps)?;
        // SAFETY: `out_handle` verified non-null above.
        unsafe { write_out(out_handle, arrays().insert(y), "out_handle") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_array_layer_norm(
    x: u64,
    weight: u64,
    bias: u64,
    eps: f32,
    out_handle: *mut u64,
) -> i32 {
    ffi_guard(|| {
        if out_handle.is_null() {
            return Err(FfiError::InvalidArg("out_handle is null".into()));
        }
        let (xa, wa, ba) = (arrays().get_cloned(x)?, arrays().get_cloned(weight)?, arrays().get_cloned(bias)?);
        let y = xa.try_layer_norm(&wa, &ba, eps)?;
        // SAFETY: `out_handle` verified non-null above.
        unsafe { write_out(out_handle, arrays().insert(y), "out_handle") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_array_swiglu(gate: u64, up: u64, out_handle: *mut u64) -> i32 {
    ffi_guard(|| {
        if out_handle.is_null() {
            return Err(FfiError::InvalidArg("out_handle is null".into()));
        }
        let (ga, ua) = (arrays().get_cloned(gate)?, arrays().get_cloned(up)?);
        let y = Array::try_swiglu(&ga, &ua)?;
        // SAFETY: `out_handle` verified non-null above.
        unsafe { write_out(out_handle, arrays().insert(y), "out_handle") }
    })
}
