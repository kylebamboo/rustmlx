//! Zero-allocation sparse sampler for grammar-masked logit rows (`0-ULP` identical to
//! [`crate::sampler::sample_token_in_place`] on a full `-inf`-masked `vocab`-element row).

use crate::fp::flush;
use crate::ops::{add, div};
use crate::random::{DOMAIN_BITS, gumbel_from_uniform, philox4x32, uniform_from_bits};
use crate::sampler::{SamplerChainParams, SamplerState};

const GUMBEL_MAX_UPPER: f32 = 16.7;

/// Zero-allocation sparse variant of [`crate::sampler::sample_token_in_place`] for grammar-masked
/// rows with a sorted list of allowed `(token_id, logit)` pairs (`0 <= id_0 < id_1 < ... < vocab`).
///
/// Returns `Ok(Some(tok))` (`0-ULP` bit-identical to full-row `sample_token_in_place`) for greedy
/// and temperature-only sampling (no penalties, DRY, Mirostat, `top_n_sigma`, or truncation
/// filters). Returns `Ok(None)` when any filter requiring full-row / history state is active so
/// the caller can fall back to the dense row.
pub fn sample_token_sparse(
    pairs: &mut [(u32, f32)],
    vocab: usize,
    params: &SamplerChainParams,
    state: &SamplerState,
    k_step: [u32; 2],
) -> Result<Option<u32>, String> {
    params.validate()?;
    if vocab == 0 {
        return Err("sample_token_sparse requires a non-empty vocabulary".into());
    }
    let has_penalties = (flush(params.repeat_penalty) != 1.0
        || flush(params.frequency_penalty) != 0.0
        || flush(params.presence_penalty) != 0.0)
        && params.repeat_last_n != 0
        && !state.history.is_empty();
    let has_dry = flush(params.dry_multiplier) > 0.0
        && params.dry_penalty_last_n != 0
        && !state.history.is_empty();
    if has_penalties || has_dry {
        return Ok(None);
    }
    if params.temperature == 0.0 {
        let mut best_id = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for &(id, raw) in pairs.iter() {
            let v = flush(raw);
            if v.is_nan() {
                return Ok(Some(id));
            }
            if v > best_val {
                best_val = v;
                best_id = id;
            }
        }
        return Ok(Some(best_id));
    }
    let typical_p = flush(params.typical_p);
    let min_p = flush(params.min_p);
    let xtc_prob = flush(params.xtc_probability);
    let xtc_thresh = flush(params.xtc_threshold);
    let k_on = params.top_k >= 1 && params.top_k < vocab;
    if params.mirostat == 2
        || params.top_n_sigma > 0.0
        || k_on
        || typical_p < 1.0
        || params.top_p < 1.0
        || min_p > 0.0
        || (xtc_prob > 0.0 && xtc_thresh <= 0.5)
    {
        return Ok(None);
    }
    let mut max_pos: Option<usize> = None;
    let mut max_val = f32::NEG_INFINITY;
    for (idx, &mut (id, ref mut slot)) in pairs.iter_mut().enumerate() {
        let raw = *slot;
        if raw == f32::NEG_INFINITY {
            continue;
        }
        let scaled = div(flush(raw), params.temperature);
        *slot = scaled;
        if scaled.is_nan() {
            return Ok(Some(id));
        }
        if scaled > max_val {
            max_val = scaled;
            max_pos = Some(idx);
        }
    }
    let Some(mi) = max_pos else {
        return Ok(Some(0));
    };
    let (m_id, m_logit) = pairs[mi];
    let m_words = philox4x32([m_id / 4, 0, 0, DOMAIN_BITS], k_step);
    let mut best_floor = add(
        m_logit,
        gumbel_from_uniform(uniform_from_bits(m_words[(m_id % 4) as usize])),
    );
    let mut best_id = 0u32;
    let mut best_score = f32::NEG_INFINITY;
    let mut any = false;
    let mut cached_blk = u32::MAX;
    let mut cached_words = [0u32; 4];
    for &(id, logit) in pairs.iter() {
        if logit == f32::NEG_INFINITY || add(logit, GUMBEL_MAX_UPPER) < best_floor {
            continue;
        }
        let blk = id / 4;
        if blk != cached_blk {
            cached_words = philox4x32([blk, 0, 0, DOMAIN_BITS], k_step);
            cached_blk = blk;
        }
        let g = gumbel_from_uniform(uniform_from_bits(cached_words[(id % 4) as usize]));
        let score = add(logit, g);
        if !any || score > best_score {
            any = true;
            best_score = score;
            best_id = id;
            if score > best_floor {
                best_floor = score;
            }
        }
    }
    Ok(Some(if any { best_id } else { 0 }))
}
