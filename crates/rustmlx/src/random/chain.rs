//! Unified-memory host `llama.cpp`-order Philox sampler chain (`docs/FP_CONTRACT_SAMPLING_EXT.md`).

use super::{Key, SamplingParams};
use crate::tokenizer::Tokenizer;
use crate::{Array, Error, Result};
pub use reference::sampler::{
    DRY_MAX_BREAKER_CHARS, DRY_MAX_TAIL_TOKENS, DryBreakers, MIROSTAT_V2_FOLD_TAG,
    SamplerChainParams, SamplerState, XTC_FOLD_TAG, default_dry_breakers,
};

impl From<SamplingParams> for SamplerChainParams {
    fn from(p: SamplingParams) -> Self {
        SamplerChainParams {
            temperature: p.temperature,
            top_k: p.top_k,
            top_p: p.top_p,
            ..SamplerChainParams::default()
        }
    }
}

/// Precompute [`DryBreakers`] once from `tok` and `breakers` (`docs/FP_CONTRACT_SAMPLING_EXT.md` §3 Stage 2).
pub fn dry_breakers_from_tokenizer(tok: &Tokenizer, breakers: &[String]) -> Result<DryBreakers> {
    let active: Vec<&str> = breakers
        .iter()
        .map(String::as_str)
        .filter(|s| !s.is_empty())
        .collect();
    for &b in &active {
        if b.chars().count() > DRY_MAX_BREAKER_CHARS {
            return Err(Error::InvalidArgument(format!(
                "DRY sequence breaker {:?} exceeds {} characters",
                b, DRY_MAX_BREAKER_CHARS
            )));
        }
    }
    let v = tok.vocab_size();
    let mut out = DryBreakers::with_vocab_size(v);
    if active.is_empty() {
        return Ok(out);
    }
    for id in 0..v as u32 {
        let Ok(bytes) = tok.token_piece_bytes(id, true) else {
            continue;
        };
        if bytes.is_empty() {
            continue;
        }
        let Ok(word) = std::str::from_utf8(&bytes) else {
            continue;
        };
        for &b in &active {
            if word.contains(b) {
                out.add_single(id);
                continue;
            }
            if b.len() <= 1 {
                continue;
            }
            let min_pos = word.len().saturating_sub(b.len() - 1);
            for (pos, _) in word.char_indices() {
                if pos < min_pos {
                    continue;
                }
                let suffix = &word[pos..];
                if suffix.len() < b.len() && b.starts_with(suffix) {
                    let tail_str = &b[suffix.len()..];
                    let tail_ids = tok
                        .encode_with(tail_str, false, false)
                        .or_else(|_| tok.encode(tail_str, false))?;
                    if !tail_ids.is_empty() && tail_ids.len() <= DRY_MAX_TAIL_TOKENS {
                        out.add_tail(id, tail_ids);
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Sample one token ID directly from an already-widened `f32` logit slice `[V]` (`V >= 1`)
/// using the stateful `llama.cpp`-order Philox chain (`docs/FP_CONTRACT_SAMPLING_EXT.md`).
pub fn sample_chain_f32(
    row: &[f32],
    params: &SamplerChainParams,
    state: &mut SamplerState,
    k_step: Key,
) -> Result<u32> {
    if row.is_empty() {
        return Err(Error::InvalidArgument(
            "sample_chain_f32 expects V >= 1 logits, got 0".into(),
        ));
    }
    reference::sampler::sample_token(row, params, state, k_step.0).map_err(Error::InvalidArgument)
}

/// Zero-allocation in-place variant of [`sample_chain_f32`].
pub fn sample_chain_f32_in_place(
    row: &mut [f32],
    params: &SamplerChainParams,
    state: &mut SamplerState,
    k_step: Key,
) -> Result<u32> {
    if row.is_empty() {
        return Err(Error::InvalidArgument(
            "sample_chain_f32_in_place expects V >= 1 logits, got 0".into(),
        ));
    }
    reference::sampler::sample_token_in_place(row, params, state, k_step.0)
        .map_err(Error::InvalidArgument)
}

fn is_materialized(a: &Array) -> bool {
    if a.is_evaluated() {
        return true;
    }
    match a.pending() {
        Some((crate::array::Prim::View, ins)) if ins.len() == 1 => is_materialized(&ins[0]),
        _ => false,
    }
}

/// Sample one token ID from a 1-row `[V]` or `[1, V]` `logits` array using the stateful
/// `llama.cpp`-order Philox chain (`docs/FP_CONTRACT_SAMPLING_EXT.md`).
///
/// If `logits` has already been evaluated (e.g. alongside KV cache arrays, or a `Prim::View` slice
/// thereof), reads directly from unified memory with zero additional GPU dispatches; otherwise
/// evaluates `logits` once first. Updates `state.mirostat_mu` when `params.mirostat == 2`; caller
/// invokes `state.accept(tok)` once the token is accepted into sequence history.
pub fn sample_chain(
    logits: &Array,
    params: &SamplerChainParams,
    state: &mut SamplerState,
    k_step: Key,
) -> Result<u32> {
    let shape = logits.shape();
    let v = match shape {
        [v] if *v > 0 => *v,
        [1, v] if *v > 0 => *v,
        _ => {
            return Err(Error::InvalidArgument(format!(
                "sample_chain expects [V] or [1, V] logits with V >= 1, got {shape:?}"
            )));
        }
    };
    if !logits.dtype().is_float() {
        return Err(Error::InvalidArgument(format!(
            "sample_chain expects float logits, got {:?}",
            logits.dtype()
        )));
    }
    params.validate().map_err(Error::InvalidArgument)?;
    if !is_materialized(logits)
        && params.is_basic()
        && logits.device() == crate::Device::Gpu
        && v <= kernels::MAX_ROW
    {
        let sp = SamplingParams {
            temperature: params.temperature,
            top_k: params.top_k,
            top_p: params.top_p,
        };
        let sampled = super::sample(logits, &sp, k_step)?;
        let bits = sampled.to_bits()?;
        return bits
            .first()
            .copied()
            .ok_or_else(|| Error::Internal("GPU sample returned empty output".into()));
    }
    let mut row = logits.to_vec()?;
    if row.len() != v {
        return Err(Error::Internal(format!(
            "sample_chain read {} values for V={v}",
            row.len()
        )));
    }
    sample_chain_f32_in_place(&mut row, params, state, k_step)
}
