#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Model-handle lifecycle through the C ABI on a synthetic one-layer model: size queries, stale KV
//! caches after a LoRA / exec-mode change, a poisoned model lock, and adapter path kinds.

#[path = "../tests/common/mod.rs"]
mod common;
#[path = "../../rustmlx/tests/support/tmp_path.rs"]
mod tmp_path;

use super::generate::*;
use super::models::*;
use super::*;
use std::ffi::{CStr, CString};

fn last_err_str() -> String {
    // SAFETY: `rx_last_error()` always returns a valid NUL-terminated string.
    unsafe { CStr::from_ptr(rx_last_error()).to_str().unwrap().to_string() }
}

fn load(dir: &std::path::Path) -> (u64, std::path::PathBuf) {
    let model = dir.join("m.gguf");
    let lora = dir.join("l.gguf");
    common::write_phi4_and_lora(&model, &lora, 7);
    let c = CString::new(model.to_str().unwrap()).unwrap();
    let mut h = 0u64;
    // SAFETY: valid C string and output pointer.
    assert_eq!(unsafe { rx_model_load_gguf(c.as_ptr(), 1, &mut h) }, RX_OK);
    (h, lora)
}

fn lora_load(h: u64, p: &std::path::Path) -> i32 {
    let c = CString::new(p.to_str().unwrap()).unwrap();
    // SAFETY: valid C string.
    unsafe { rx_model_lora_load(h, c.as_ptr()) }
}

fn forward(h: u64, cache: u64) -> i32 {
    let mut out = 0u64;
    // SAFETY: valid token array and output pointer.
    let rc = unsafe { rx_model_forward(h, cache, [1u32, 2].as_ptr(), 2, true, &mut out) };
    if rc == RX_OK {
        assert_eq!(rx_array_free(out), RX_OK);
    }
    rc
}

#[test]
fn generate_size_query_resolves_the_model_handle() {
    let tmp = tmp_path::TmpPath::dir("capi-size-query", "d");
    let (h, _) = load(&tmp);
    let mut buf = [0u64; 18];
    let p = buf.as_mut_ptr().cast::<RxSamplerParams>();
    let mut n = 0usize;
    // SAFETY: `buf` is 144 aligned bytes.
    unsafe {
        assert_eq!(rx_sampler_params_default(p, 144), RX_OK);
        (*p).max_new_tokens = 5;
        assert_eq!(rx_model_generate(h, [1u32].as_ptr(), 1, p, std::ptr::null_mut(), 0, &mut n), RX_OK);
        assert_eq!(n, 5);
        assert_eq!(rx_model_generate(0, [1u32].as_ptr(), 1, p, std::ptr::null_mut(), 0, &mut n), RX_ERR_INVALID_HANDLE);
        assert_eq!(rx_model_generate(h + 9999, [1u32].as_ptr(), 1, p, std::ptr::null_mut(), 0, &mut n), RX_ERR_INVALID_HANDLE);
        // an implausible struct_size is refused, never scanned or allocated
        (*p).struct_size = u32::MAX;
        assert_eq!(rx_model_generate(h, [1u32].as_ptr(), 1, p, std::ptr::null_mut(), 0, &mut n), RX_ERR_INVALID_ARGUMENT);
        assert!(last_err_str().contains("struct_size"), "{}", last_err_str());
        assert_eq!(rx_sampler_params_default(p, usize::MAX), RX_ERR_INVALID_ARGUMENT);
        assert_eq!(rx_sampler_params_default(p, RX_SAMPLER_PARAMS_MAX_SIZE + 1), RX_ERR_INVALID_ARGUMENT);
    }
    assert_eq!(rx_model_free(h), RX_OK);
}

#[test]
fn kv_cache_goes_stale_after_lora_or_exec_mode_change() {
    let tmp = tmp_path::TmpPath::dir("capi-stale-cache", "d");
    let (h, lora) = load(&tmp);
    let mut c = 0u64;
    // SAFETY: valid output pointer.
    assert_eq!(unsafe { rx_cache_new(h, &mut c) }, RX_OK);
    assert_eq!(forward(h, c), RX_OK);
    assert_eq!(rx_model_set_exec_mode(h, RX_EXEC_MODE_EXACT), RX_OK, "no-op mode change");
    assert_eq!(forward(h, c), RX_OK, "an unchanged exec mode keeps the cache valid");
    assert_eq!(lora_load(h, &lora), RX_OK);
    assert_eq!(forward(h, c), RX_ERR_INVALID_ARGUMENT);
    assert!(last_err_str().contains("stale KV cache") && last_err_str().contains("rx_cache_new"), "{}", last_err_str());
    let mut c2 = 0u64;
    // SAFETY: valid output pointer.
    assert_eq!(unsafe { rx_cache_new(h, &mut c2) }, RX_OK);
    assert_eq!(forward(h, c2), RX_OK);
    assert_eq!(rx_model_set_exec_mode(h, RX_EXEC_MODE_FAST), RX_OK);
    assert_eq!(forward(h, c2), RX_ERR_INVALID_ARGUMENT);
    let mut c3 = 0u64;
    // SAFETY: valid output pointer.
    assert_eq!(unsafe { rx_cache_new(h, &mut c3) }, RX_OK);
    let mut was = false;
    // SAFETY: valid output pointer.
    assert_eq!(unsafe { rx_model_lora_detach(h, &mut was) }, RX_OK);
    assert!(was);
    assert_eq!(forward(h, c3), RX_ERR_INVALID_ARGUMENT, "detach changes the weights too");
    // a cache belongs to its model
    let (h2, _) = load(&tmp);
    let mut c4 = 0u64;
    // SAFETY: valid output pointer.
    assert_eq!(unsafe { rx_cache_new(h2, &mut c4) }, RX_OK);
    assert_eq!(forward(h, c4), RX_ERR_INVALID_ARGUMENT);
    assert!(last_err_str().contains("not"), "{}", last_err_str());
    for c in [c, c2, c3, c4] {
        assert_eq!(rx_cache_free(c), RX_OK);
    }
    assert_eq!(rx_model_free(h), RX_OK);
    assert_eq!(rx_model_free(h2), RX_OK);
}

fn logits_bits(h: u64) -> Vec<u32> {
    let mut c = 0u64;
    let mut out = 0u64;
    let mut n = 0usize;
    // SAFETY: valid output pointers and token array.
    unsafe {
        assert_eq!(rx_cache_new(h, &mut c), RX_OK);
        assert_eq!(rx_model_forward(h, c, [1u32, 2, 3].as_ptr(), 3, true, &mut out), RX_OK);
        assert_eq!(rx_array_size(out, &mut n), RX_OK);
        let mut bits = vec![0u32; n];
        assert_eq!(rx_array_to_bits(out, bits.as_mut_ptr(), n), RX_OK);
        assert_eq!(rx_array_free(out), RX_OK);
        assert_eq!(rx_cache_free(c), RX_OK);
        bits
    }
}

/// Panic inside a model update; `mid_install` mimics a panic after `install_into` took the old
/// adapter out and began swapping weights (the flag `commit_install` raises).
fn poison(h: u64, mid_install: bool) {
    let r = std::panic::catch_unwind(|| {
        with_model_mut(h, |m| -> std::result::Result<((), bool), FfiError> {
            if mid_install {
                drop(m.adapter.take());
                m.install_in_progress = true;
            }
            panic!("boom")
        })
    });
    assert!(r.is_err());
}

#[test]
fn poisoned_model_with_an_adapter_is_recovered_by_detach() {
    let tmp = tmp_path::TmpPath::dir("capi-poison", "d");
    let (h, lora) = load(&tmp);
    let base = logits_bits(h);
    assert_eq!(lora_load(h, &lora), RX_OK);
    poison(h, false);
    let mut v = 0usize;
    // SAFETY: valid output pointer.
    assert_eq!(unsafe { rx_model_vocab_size(h, &mut v) }, RX_ERR_INTERNAL);
    assert!(last_err_str().contains("model unusable") && last_err_str().contains("rx_model_lora_detach"), "{}", last_err_str());
    assert_eq!(rx_model_set_exec_mode(h, RX_EXEC_MODE_FAST), RX_ERR_INTERNAL);
    // SAFETY: null `out_detached` is allowed.
    assert_eq!(unsafe { rx_model_lora_detach(h, std::ptr::null_mut()) }, RX_OK);
    // SAFETY: valid output pointer.
    assert_eq!(unsafe { rx_model_vocab_size(h, &mut v) }, RX_OK);
    assert_eq!(v, 16);
    assert_eq!(logits_bits(h), base, "detach restored the base weights bit for bit");
    assert_eq!(rx_model_free(h), RX_OK);
}

#[test]
fn poisoned_model_mid_install_stays_refused_but_an_early_panic_recovers() {
    let tmp = tmp_path::TmpPath::dir("capi-poison-none", "d");
    let (h, lora) = load(&tmp);
    assert_eq!(lora_load(h, &lora), RX_OK);
    // a panic before any weight changed (validation, exec-mode update) with no adapter: recoverable
    assert_eq!(lora_load(h, &lora), RX_OK);
    assert!(with_model(h, |m| Ok(!m.install_in_progress)).ok() == Some(true), "a finished install clears the flag");
    // SAFETY: null `out_detached` is allowed.
    assert_eq!(unsafe { rx_model_lora_detach(h, std::ptr::null_mut()) }, RX_OK);
    poison(h, false);
    // SAFETY: null `out_detached` is allowed.
    assert_eq!(unsafe { rx_model_lora_detach(h, std::ptr::null_mut()) }, RX_OK);
    let mut v0 = 0usize;
    // SAFETY: valid output pointer.
    assert_eq!(unsafe { rx_model_vocab_size(h, &mut v0) }, RX_OK, "the early panic left a usable model");
    assert_eq!(lora_load(h, &lora), RX_OK);
    poison(h, true); // the adapter was taken out mid-install: nothing records what was swapped
    // SAFETY: null `out_detached` is allowed.
    assert_eq!(unsafe { rx_model_lora_detach(h, std::ptr::null_mut()) }, RX_ERR_INTERNAL);
    assert!(last_err_str().contains("unrecoverable") && last_err_str().contains("rx_model_free"), "{}", last_err_str());
    let mut v = 0usize;
    // SAFETY: valid output pointer.
    assert_eq!(unsafe { rx_model_vocab_size(h, &mut v) }, RX_ERR_INTERNAL, "still poisoned");
    assert_eq!(rx_model_free(h), RX_OK);
}

#[test]
fn lora_load_names_the_expected_path_kinds() {
    let tmp = tmp_path::TmpPath::dir("capi-lora-path", "d");
    let (h, lora) = load(&tmp);
    for name in ["adapter_model.safetensors", "adapter_config.json"] {
        let f = tmp.join(name);
        std::fs::write(&f, b"{}").unwrap();
        assert_eq!(lora_load(h, &f), RX_ERR_INVALID_ARGUMENT, "{name}");
        let e = last_err_str();
        assert!(e.contains("PEFT adapter directory") && e.contains("GGUF LoRA file"), "{e}");
    }
    assert_eq!(lora_load(h + 9999, &tmp.join("adapter_model.safetensors")), RX_ERR_INVALID_HANDLE, "the handle is resolved before the path");
    assert_eq!(lora_load(h, &lora), RX_OK, "a GGUF LoRA file still loads");
    assert_eq!(rx_model_free(h), RX_OK);
}
