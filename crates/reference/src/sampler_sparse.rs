//! Zero-allocation sparse sampler for grammar-masked logit rows (`0-ULP` identical to
//! [`crate::sampler::sample_token_in_place`] on a full `-inf`-masked `vocab`-element row).

use crate::fp::flush;
use crate::math::log_f32;
use crate::norm::softmax_row;
use crate::ops::{add, div, mul, sub};
use crate::random::{DOMAIN_BITS, fold_in, gumbel_from_uniform, philox4x32, uniform_from_bits};
use crate::sampler::{
    SamplerChainParams, SamplerState, XTC_FOLD_TAG, neg_f32, sparse_categorical_sorted_ids,
    uniform_one,
};
use crate::sort::sort_key;

const GUMBEL_MAX_UPPER: f32 = 16.7;

#[inline]
fn cand_key(id: u32, val: f32) -> u64 {
    ((sort_key(neg_f32(val)) as u64) << 32) | id as u64
}

#[inline]
fn heap_sift_up<T: Copy>(h: &mut [(u64, T)], mut idx: usize) {
    while idx > 0 {
        let parent = (idx - 1) >> 1;
        if h[idx].0 > h[parent].0 {
            h.swap(idx, parent);
            idx = parent;
        } else {
            break;
        }
    }
}

#[inline]
fn heap_sift_down<T: Copy>(h: &mut [(u64, T)], mut idx: usize) {
    let n = h.len();
    loop {
        let left = (idx << 1) + 1;
        if left >= n {
            break;
        }
        let right = left + 1;
        let largest = if right < n && h[right].0 > h[left].0 { right } else { left };
        if h[largest].0 > h[idx].0 {
            h.swap(idx, largest);
            idx = largest;
        } else {
            break;
        }
    }
}

/// Single-pass `O(V + keep log keep)` top-`keep` selection over raw (unflushed, unscaled) logits
/// `x` with `temp > 0`. `0-ULP` bit-identical to flushing, dividing by `temp`, filtering `-inf`,
/// sorting by `((sort_key(neg_f32(val)) as u64) << 32) | id as u64`, padding to `min_keep`, and
/// truncating to `keep`.
pub(crate) fn select_top_k_fused(
    x: &[f32],
    temp: f32,
    keep: usize,
    min_keep: usize,
) -> Vec<(u32, f32)> {
    let mut heap: Vec<(u64, (u32, f32, f32))> = Vec::with_capacity(keep);
    let mut worst_key = u64::MAX;
    let mut worst_raw = f32::NEG_INFINITY;

    for (i, &raw) in x.iter().enumerate() {
        if heap.len() == keep && raw < worst_raw {
            continue;
        }
        if raw == f32::NEG_INFINITY {
            continue;
        }
        let scaled = div(flush(raw), temp);
        if scaled == f32::NEG_INFINITY {
            continue;
        }
        let id = i as u32;
        let key = cand_key(id, scaled);
        if heap.len() < keep {
            heap.push((key, (id, scaled, raw)));
            let last = heap.len() - 1;
            heap_sift_up(&mut heap, last);
            if heap.len() == keep {
                worst_key = heap[0].0;
                worst_raw = heap[0].1.2;
            }
        } else if key < worst_key {
            heap[0] = (key, (id, scaled, raw));
            heap_sift_down(&mut heap, 0);
            worst_key = heap[0].0;
            worst_raw = heap[0].1.2;
        }
    }

    heap.sort_unstable_by_key(|e| e.0);
    let mut cands: Vec<(u32, f32)> =
        heap.into_iter().map(|(_, (id, scaled, _))| (id, scaled)).collect();
    if cands.len() < min_keep {
        for (i, &raw) in x.iter().enumerate() {
            let scaled = if raw == f32::NEG_INFINITY {
                f32::NEG_INFINITY
            } else {
                div(flush(raw), temp)
            };
            if scaled == f32::NEG_INFINITY {
                cands.push((i as u32, f32::NEG_INFINITY));
                if cands.len() >= min_keep {
                    break;
                }
            }
        }
    }
    cands
}

/// Single-pass `O(V + keep log keep)` top-`keep` selection over already-flushed/scaled logits `x`.
pub(crate) fn select_top_k_prescaled(
    x: &[f32],
    keep: usize,
    min_keep: usize,
) -> Vec<(u32, f32)> {
    let mut heap: Vec<(u64, (u32, f32))> = Vec::with_capacity(keep);
    let mut worst_key = u64::MAX;
    let mut worst_val = f32::NEG_INFINITY;

    for (i, &val) in x.iter().enumerate() {
        if heap.len() == keep && val < worst_val {
            continue;
        }
        if val == f32::NEG_INFINITY {
            continue;
        }
        let id = i as u32;
        let key = cand_key(id, val);
        if heap.len() < keep {
            heap.push((key, (id, val)));
            let last = heap.len() - 1;
            heap_sift_up(&mut heap, last);
            if heap.len() == keep {
                worst_key = heap[0].0;
                worst_val = heap[0].1.1;
            }
        } else if key < worst_key {
            heap[0] = (key, (id, val));
            heap_sift_down(&mut heap, 0);
            worst_key = heap[0].0;
            worst_val = heap[0].1.1;
        }
    }

    heap.sort_unstable_by_key(|e| e.0);
    let mut cands: Vec<(u32, f32)> = heap.into_iter().map(|(_, p)| p).collect();
    if cands.len() < min_keep {
        for (i, &val) in x.iter().enumerate() {
            if val == f32::NEG_INFINITY {
                cands.push((i as u32, val));
                if cands.len() >= min_keep {
                    break;
                }
            }
        }
    }
    cands
}

/// Shared post-`top_k` filter tail (`typical_p -> top_p -> min_p -> XTC -> Gumbel-max`) operating
/// on `cands` already sorted in ascending `cand_key` (descending logit, ascending ID) order.
pub(crate) fn finish_filtered_cands(
    mut cands: Vec<(u32, f32)>,
    params: &SamplerChainParams,
    min_keep: usize,
    k_step: [u32; 2],
) -> u32 {
    let typical_p = flush(params.typical_p);
    let top_p_flushed = flush(params.top_p);
    let min_p = flush(params.min_p);
    let xtc_prob = flush(params.xtc_probability);
    let xtc_thresh = flush(params.xtc_threshold);
    let typical_on = typical_p < 1.0;
    let p_on = params.top_p < 1.0;
    let min_p_on = min_p > 0.0;
    let xtc_on = xtc_prob > 0.0 && xtc_thresh <= 0.5;

    // 2. typical_p
    if typical_on && cands.len() > min_keep {
        let xs: Vec<f32> = cands.iter().map(|&(_, l)| l).collect();
        let p = softmax_row(&xs);
        if p[0].is_nan() {
            cands.truncate(min_keep);
        } else {
            let mut h = 0.0f32;
            for &pj in &p {
                if pj > 0.0 {
                    h = add(h, mul(neg_f32(pj), log_f32(pj)));
                }
            }
            let mut ord: Vec<(usize, f32)> = p
                .iter()
                .enumerate()
                .map(|(j, &pj)| {
                    let d = if pj > 0.0 {
                        sub(neg_f32(log_f32(pj)), h).abs()
                    } else {
                        f32::INFINITY
                    };
                    (j, d)
                })
                .collect();
            ord.sort_by_key(|&(j, d)| ((sort_key(d) as u64) << 32) | j as u64);
            let mut cum = 0.0f32;
            let mut keep_n = ord.len();
            for (pos, &(j, _)) in ord.iter().enumerate() {
                cum = add(cum, p[j]);
                if cum > typical_p && pos + 1 >= min_keep {
                    keep_n = pos + 1;
                    break;
                }
            }
            let mut keep_mask = vec![false; cands.len()];
            for &(j, _) in &ord[..keep_n] {
                keep_mask[j] = true;
            }
            let mut idx = 0usize;
            cands.retain(|_| {
                let k = keep_mask[idx];
                idx += 1;
                k
            });
        }
    }

    // 3. top_p (exact nucleus prefix rule of fp-contract/sampling.md)
    if p_on && cands.len() > min_keep {
        let xs: Vec<f32> = cands.iter().map(|&(_, l)| l).collect();
        let p = softmax_row(&xs);
        let mut acc = 0.0f32;
        let mut keep_n = 1usize;
        for (j, &pj) in p.iter().enumerate() {
            if j == 0 {
                acc = add(acc, pj);
                keep_n = 1;
                continue;
            }
            let keep = j < min_keep || acc < top_p_flushed;
            acc = add(acc, pj);
            if keep {
                keep_n = j + 1;
            } else {
                break;
            }
        }
        cands.truncate(keep_n.max(min_keep));
    }

    // 4. min_p
    if min_p_on && cands.len() > min_keep {
        let max_logit = cands[0].1;
        let keep_n = if min_p >= 1.0 || !max_logit.is_finite() {
            cands
                .iter()
                .enumerate()
                .take_while(|&(j, &(_, l))| j < min_keep || l >= max_logit)
                .count()
        } else {
            let min_logit = add(max_logit, log_f32(min_p));
            cands
                .iter()
                .enumerate()
                .take_while(|&(j, &(_, l))| j < min_keep || l >= min_logit)
                .count()
        };
        cands.truncate(keep_n.max(min_keep));
    }

    // 5. XTC ("Exclude Top Choices") with isolated `k_step.fold_in(0x5854_4300)` coin draw
    if xtc_on && cands.len() >= 2 {
        let u_xtc = uniform_one(fold_in(k_step, XTC_FOLD_TAG));
        if u_xtc <= xtc_prob {
            let xs: Vec<f32> = cands.iter().map(|&(_, l)| l).collect();
            let p = softmax_row(&xs);
            let above = p.iter().take_while(|&&pj| pj >= xtc_thresh).count();
            if above >= 2 {
                let remove = (above - 1).min(cands.len().saturating_sub(min_keep));
                if remove > 0 {
                    cands.drain(0..remove);
                }
            }
        }
    }

    // Final draw in ascending vocabulary-ID order
    cands.sort_unstable_by_key(|&(id, _)| id);
    sparse_categorical_sorted_ids(&cands, k_step)
}

/// Zero-allocation sparse variant of [`crate::sampler::sample_token_in_place`] for grammar-masked
/// rows with a sorted list of allowed `(token_id, logit)` pairs (`0 <= id_0 < id_1 < ... < vocab`).
///
/// Returns `Ok(Some(tok))` (`0-ULP` bit-identical to full-row `sample_token_in_place`) for greedy,
/// temperature-only, and standard truncation filters (`top_k`, `typical_p`, `top_p`, `min_p`,
/// `xtc`) without materializing a `vocab`-length dense buffer. Returns `Ok(None)` when penalties,
/// DRY, Mirostat, `top_n_sigma`, or `cands.len() < min_keep` require the full dense row.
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
    if params.mirostat == 2 || params.top_n_sigma > 0.0 {
        return Ok(None);
    }
    let typical_p = flush(params.typical_p);
    let min_p = flush(params.min_p);
    let xtc_prob = flush(params.xtc_probability);
    let xtc_thresh = flush(params.xtc_threshold);
    let k_on = params.top_k >= 1 && params.top_k < vocab;
    let filters_on = k_on
        || typical_p < 1.0
        || params.top_p < 1.0
        || min_p > 0.0
        || (xtc_prob > 0.0 && xtc_thresh <= 0.5);
    if filters_on {
        let min_keep = params.min_keep.max(1).min(vocab);
        let mut cands: Vec<(u32, f32)> = Vec::with_capacity(pairs.len());
        for &(id, raw) in pairs.iter() {
            if raw == f32::NEG_INFINITY {
                continue;
            }
            let scaled = div(flush(raw), params.temperature);
            if scaled != f32::NEG_INFINITY {
                cands.push((id, scaled));
            }
        }
        if cands.len() < min_keep {
            return Ok(None);
        }
        cands.sort_by_key(|&(id, val)| cand_key(id, val));
        if k_on {
            let keep = params.top_k.max(min_keep);
            if cands.len() > keep {
                cands.truncate(keep);
            }
        }
        return Ok(Some(finish_filtered_cands(cands, params, min_keep, k_step)));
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
