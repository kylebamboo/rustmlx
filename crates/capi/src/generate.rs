//! C ABI entry points for sampled generation (`rx_sampler_params_t` ->
//! `SamplerChainParams`), LoRA adapters (`LoraAdapter::load_into` / `detach_from`), and the
//! `ExecMode` switch of a `LlamaModel` handle.

use super::models::{with_model, with_model_mut, with_model_mut_recover};
use super::{FfiError, ffi_guard, llama_models, read_cstr, read_slice, tokenizers, write_out, write_slice};
use rustmlx::ExecMode;
use rustmlx::lora::LoraAdapter;
use rustmlx::random::{DryBreakers, Key, SamplerChainParams, SamplerState, default_dry_breakers, dry_breakers_from_tokenizer};
use std::ffi::c_char;

/// `rx_sampler_params_t` (see `include/rustmlx.h`). Every field is an integer, float or raw
/// pointer, so any byte pattern is a valid value; the layout has no implicit padding.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RxSamplerParams {
    pub struct_size: u32,
    pub mirostat: u32,
    pub seed: u64,
    pub max_new_tokens: u64,
    pub stop_tokens: *const u32,
    pub stop_len: u64,
    pub dry_tokenizer: u64,
    pub dry_sequence_breakers: *const *const c_char,
    pub dry_sequence_breakers_len: u64,
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub min_keep: u32,
    pub repeat_last_n: i32,
    pub repeat_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub dry_multiplier: f32,
    pub dry_base: f32,
    pub dry_allowed_length: u32,
    pub dry_penalty_last_n: i32,
    pub top_n_sigma: f32,
    pub typical_p: f32,
    pub min_p: f32,
    pub xtc_probability: f32,
    pub xtc_threshold: f32,
    pub mirostat_tau: f32,
    pub mirostat_eta: f32,
    pub reserved: u32,
}

/// Largest `struct_size` accepted from a caller (`rx_sampler_params_t` is 144 bytes today): a bogus
/// size is refused instead of scanning or zero-filling up to 4 GiB.
pub const RX_SAMPLER_PARAMS_MAX_SIZE: usize = 64 * 1024;

/// Size of the first (and current) `rx_sampler_params_t` layout; smaller `struct_size` values are refused.
pub const RX_SAMPLER_PARAMS_V1_SIZE: usize = 144;
const _: () = assert!(std::mem::size_of::<RxSamplerParams>() == RX_SAMPLER_PARAMS_V1_SIZE);

pub const RX_EXEC_MODE_EXACT: i32 = 0;
pub const RX_EXEC_MODE_FAST: i32 = 1;

fn usize_of(v: u64, name: &str) -> std::result::Result<usize, FfiError> {
    usize::try_from(v).map_err(|_| FfiError::InvalidArg(format!("{name} {v} does not fit size_t")))
}

impl RxSamplerParams {
    fn defaults(struct_size: u32) -> Self {
        let d = SamplerChainParams::default();
        // `as` is exact here: every default fits in u32 / i32.
        Self {
            struct_size,
            mirostat: u32::from(d.mirostat),
            seed: 0,
            max_new_tokens: 0,
            stop_tokens: std::ptr::null(),
            stop_len: 0,
            dry_tokenizer: 0,
            dry_sequence_breakers: std::ptr::null(),
            dry_sequence_breakers_len: 0,
            temperature: d.temperature,
            top_k: d.top_k as u32,
            top_p: d.top_p,
            min_keep: d.min_keep as u32,
            repeat_last_n: d.repeat_last_n,
            repeat_penalty: d.repeat_penalty,
            frequency_penalty: d.frequency_penalty,
            presence_penalty: d.presence_penalty,
            dry_multiplier: d.dry_multiplier,
            dry_base: d.dry_base,
            dry_allowed_length: d.dry_allowed_length as u32,
            dry_penalty_last_n: d.dry_penalty_last_n,
            top_n_sigma: d.top_n_sigma,
            typical_p: d.typical_p,
            min_p: d.min_p,
            xtc_probability: d.xtc_probability,
            xtc_threshold: d.xtc_threshold,
            mirostat_tau: d.mirostat_tau,
            mirostat_eta: d.mirostat_eta,
            reserved: 0,
        }
    }

    /// The `SamplerChainParams` these fields describe (breakers read from the caller's strings).
    unsafe fn chain_params(&self) -> std::result::Result<SamplerChainParams, FfiError> {
        if self.reserved != 0 {
            return Err(FfiError::InvalidArg("rx_sampler_params_t.reserved must be 0".into()));
        }
        let n = usize_of(self.dry_sequence_breakers_len, "dry_sequence_breakers_len")?;
        let dry_sequence_breakers = if self.dry_sequence_breakers.is_null() && n == 0 {
            default_dry_breakers()
        } else {
            // SAFETY: `read_slice` checks the pointer array for null, alignment and byte bounds.
            let ptrs = unsafe { read_slice(self.dry_sequence_breakers, n, "dry_sequence_breakers")? };
            let mut out = Vec::with_capacity(n);
            for &p in ptrs {
                // SAFETY: `read_cstr` checks each entry for null and UTF-8.
                out.push(unsafe { read_cstr(p, "dry_sequence_breakers entry")? }.to_string());
            }
            out
        };
        let mirostat = u8::try_from(self.mirostat)
            .map_err(|_| FfiError::InvalidArg(format!("mirostat must be 0 (off) or 2 (Mirostat v2), got {}", self.mirostat)))?;
        let p = SamplerChainParams {
            temperature: self.temperature,
            top_k: self.top_k as usize,
            top_p: self.top_p,
            min_keep: self.min_keep as usize,
            repeat_last_n: self.repeat_last_n,
            repeat_penalty: self.repeat_penalty,
            frequency_penalty: self.frequency_penalty,
            presence_penalty: self.presence_penalty,
            dry_multiplier: self.dry_multiplier,
            dry_base: self.dry_base,
            dry_allowed_length: self.dry_allowed_length as usize,
            dry_penalty_last_n: self.dry_penalty_last_n,
            dry_sequence_breakers,
            top_n_sigma: self.top_n_sigma,
            typical_p: self.typical_p,
            min_p: self.min_p,
            xtc_probability: self.xtc_probability,
            xtc_threshold: self.xtc_threshold,
            mirostat,
            mirostat_tau: self.mirostat_tau,
            mirostat_eta: self.mirostat_eta,
        };
        p.validate().map_err(FfiError::InvalidArg)?;
        Ok(p)
    }
}

/// Read a caller's `rx_sampler_params_t` of `struct_size` bytes: at least the v1 size; bytes past
/// the fields this library knows (a newer header) must be zero.
unsafe fn read_params(ptr: *const RxSamplerParams) -> std::result::Result<RxSamplerParams, FfiError> {
    if ptr.is_null() {
        return Err(FfiError::InvalidArg("params pointer is null".into()));
    }
    if !ptr.is_aligned() {
        return Err(FfiError::InvalidArg("params pointer is unaligned".into()));
    }
    // SAFETY: Non-null and aligned; the caller promises at least the leading `struct_size` field.
    let size = unsafe { ptr.cast::<u32>().read() } as usize;
    let ours = std::mem::size_of::<RxSamplerParams>();
    if size < RX_SAMPLER_PARAMS_V1_SIZE {
        return Err(FfiError::InvalidArg(format!(
            "rx_sampler_params_t.struct_size {size} < {RX_SAMPLER_PARAMS_V1_SIZE} (initialise it with rx_sampler_params_default)"
        )));
    }
    if size > RX_SAMPLER_PARAMS_MAX_SIZE {
        return Err(FfiError::InvalidArg(format!(
            "rx_sampler_params_t.struct_size {size} > {RX_SAMPLER_PARAMS_MAX_SIZE} (not a plausible params struct)"
        )));
    }
    if size > ours {
        // SAFETY: The caller promises `struct_size` readable bytes; `read_slice` checks bounds.
        let all = unsafe { read_slice(ptr.cast::<u8>(), size, "params")? };
        if all[ours..].iter().any(|&b| b != 0) {
            return Err(FfiError::Rustmlx(rustmlx::Error::Unsupported(format!(
                "rx_sampler_params_t has non-zero fields past byte {ours} that this library version does not know"
            ))));
        }
    }
    // SAFETY: Aligned, non-null, and at least `ours` readable bytes (checked above); every field is
    // plain data, so any byte pattern is valid.
    Ok(unsafe { ptr.read() })
}

/// Fill `out` (`struct_size` bytes, at least the v1 size) with the library defaults
/// (`SamplerChainParams::default()`, seed 0, no stop tokens, default DRY breakers, no tokenizer);
/// bytes past the fields this library knows are zeroed. `out->struct_size` is set to `struct_size`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_sampler_params_default(out: *mut RxSamplerParams, struct_size: usize) -> i32 {
    ffi_guard(|| {
        let ours = std::mem::size_of::<RxSamplerParams>();
        if struct_size < RX_SAMPLER_PARAMS_V1_SIZE {
            return Err(FfiError::InvalidArg(format!("struct_size {struct_size} < {RX_SAMPLER_PARAMS_V1_SIZE}")));
        }
        if struct_size > RX_SAMPLER_PARAMS_MAX_SIZE {
            return Err(FfiError::InvalidArg(format!("struct_size {struct_size} > {RX_SAMPLER_PARAMS_MAX_SIZE}")));
        }
        let size32 = u32::try_from(struct_size).map_err(|_| FfiError::InvalidArg(format!("struct_size {struct_size} too large")))?;
        if struct_size > ours {
            // SAFETY: `write_slice` checks `out` for null and byte bounds; the caller owns `struct_size` bytes.
            unsafe { write_slice(out.cast::<u8>(), &vec![0u8; struct_size], "out")? };
        }
        // SAFETY: `write_out` checks `out` for null and alignment.
        unsafe { write_out(out, RxSamplerParams::defaults(size32), "out") }
    })
}

/// Sampled generation (see `rustmlx.h`): equals `LlamaModel::generate_with_sampler(prompt,
/// max_new, stop, &params, &mut SamplerState::new(&params, breakers, prompt), Key::new(seed), ..)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_model_generate(
    model: u64,
    prompt: *const u32,
    prompt_len: usize,
    params: *const RxSamplerParams,
    out_tokens: *mut u32,
    capacity: usize,
    out_len: *mut usize,
) -> i32 {
    ffi_guard(|| {
        if out_len.is_null() {
            return Err(FfiError::InvalidArg("out_len is null".into()));
        }
        // SAFETY: `read_params` checks `params` for null, alignment and `struct_size`.
        let raw = unsafe { read_params(params)? };
        // SAFETY: Breaker strings are validated inside `chain_params`.
        let chain = unsafe { raw.chain_params()? };
        let max_new = usize_of(raw.max_new_tokens, "max_new_tokens")?;
        // SAFETY: `read_slice` checks `stop_tokens` for null when `stop_len > 0`.
        let stop = unsafe { read_slice(raw.stop_tokens, usize_of(raw.stop_len, "stop_len")?, "stop_tokens")? };
        // SAFETY: `read_slice` checks `prompt` for null when `prompt_len > 0`.
        let pr = unsafe { read_slice(prompt, prompt_len, "prompt")? };
        let tok = if raw.dry_tokenizer == 0 { None } else { Some(tokenizers().get_cloned(raw.dry_tokenizer)?) };
        if out_tokens.is_null() && capacity == 0 {
            with_model(model, |_| Ok(()))?; // the size query still needs a live model handle
            // SAFETY: `out_len` verified non-null above.
            return unsafe { write_out(out_len, max_new, "out_len") }; // size-query call
        }
        if capacity < max_new {
            return Err(FfiError::InvalidArg(format!("out_tokens capacity {capacity} < max_new_tokens {max_new}")));
        }
        let breakers = match tok {
            Some(t) if chain.dry_multiplier > 0.0 && chain.dry_penalty_last_n != 0 => {
                dry_breakers_from_tokenizer(&t, &chain.dry_sequence_breakers)?
            }
            _ => DryBreakers::default(),
        };
        let mut state = SamplerState::new(&chain, breakers, pr);
        let out = with_model(model, |m| {
            Ok(m.generate_with_sampler(pr, max_new, stop, &chain, &mut state, Key::new(raw.seed), |_| {})?)
        })?;
        // SAFETY: `out_len` verified non-null above.
        unsafe { write_out(out_len, out.len(), "out_len")? };
        // SAFETY: `write_slice` checks `out_tokens` for non-null, alignment, and byte bounds (`capacity >= out.len()`).
        unsafe { write_slice(out_tokens, &out, "out_tokens") }
    })
}

/// Attach a LoRA adapter: a directory is a PEFT adapter (`LoraAdapter::load_into`), a file a GGUF
/// LoRA (`LoraAdapter::load_gguf` + `install_into`). Replaces any attached adapter; on error the
/// model is unchanged.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_model_lora_load(model: u64, path: *const c_char) -> i32 {
    ffi_guard(|| {
        // SAFETY: `read_cstr` validates `path` for non-null and UTF-8.
        let p = std::path::Path::new(unsafe { read_cstr(path, "path")? });
        llama_models().get_cloned(model)?; // a bad handle is INVALID_HANDLE, whatever the path is
        let ext = p.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase);
        if p.is_file() && matches!(ext.as_deref(), Some("safetensors" | "json")) {
            return Err(FfiError::InvalidArg(format!(
                "{}: expected a PEFT adapter directory (holding adapter_config.json and adapter_model.safetensors) or a GGUF LoRA file, not a single PEFT file",
                p.display()
            )));
        }
        with_model_mut(model, |m| {
            if p.is_file() {
                LoraAdapter::load_gguf(p, m)?.install_into(m)?;
            } else {
                LoraAdapter::load_into(p, m)?;
            }
            Ok(((), true))
        })
    })
}

/// Detach the attached adapter (`LoraAdapter::detach_from`), restoring base weights.
/// `*out_detached` (may be NULL) tells whether one was attached.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_model_lora_detach(model: u64, out_detached: *mut bool) -> i32 {
    ffi_guard(|| {
        let was = with_model_mut_recover(model, |m| {
            let was = LoraAdapter::detach_from(m)?.is_some();
            Ok((was, was))
        })?;
        if out_detached.is_null() {
            return Ok(());
        }
        // SAFETY: `write_out` checks `out_detached` for alignment (null handled above).
        unsafe { write_out(out_detached, was, "out_detached") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_model_has_lora(model: u64, out_attached: *mut bool) -> i32 {
    ffi_guard(|| {
        let has = with_model(model, |m| Ok(m.adapter.is_some()))?;
        // SAFETY: `write_out` checks `out_attached` for null.
        unsafe { write_out(out_attached, has, "out_attached") }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_model_set_exec_mode(model: u64, mode: i32) -> i32 {
    ffi_guard(|| {
        let mode = match mode {
            RX_EXEC_MODE_EXACT => ExecMode::Exact,
            RX_EXEC_MODE_FAST => ExecMode::Fast,
            other => return Err(FfiError::InvalidArg(format!("invalid rx_exec_mode_t {other} (expected 0=exact or 1=fast)"))),
        };
        with_model_mut(model, |m| {
            let changed = m.exec_mode != mode;
            m.exec_mode = mode;
            Ok(((), changed))
        })
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rx_model_exec_mode(model: u64, out_mode: *mut i32) -> i32 {
    ffi_guard(|| {
        let mode = with_model(model, |m| Ok(m.exec_mode))?;
        let code = if mode == ExecMode::Fast { RX_EXEC_MODE_FAST } else { RX_EXEC_MODE_EXACT };
        // SAFETY: `write_out` checks `out_mode` for null.
        unsafe { write_out(out_mode, code, "out_mode") }
    })
}
