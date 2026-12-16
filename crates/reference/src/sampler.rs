//! Stateful `llama.cpp`-order Philox token-sampling pipeline (`docs/FP_CONTRACT_SAMPLING_EXT.md`).
//!
//! Runs identically on `Device::Gpu` (reading the 1-row `[V]` `MTLResourceStorageModeShared`
//! logits after `eval`) and `Device::Cpu` using exclusively `reference::ops` and `reference::math`.
//! When all extended stages are at their defaults, produces 0-ULP bit-for-bit identical token IDs
//! to `fp-contract/sampling.md` (`rustmlx::random::sample`).

pub mod dry;
#[cfg(test)]
mod tests;

pub use dry::{DRY_MAX_BREAKER_CHARS, DRY_MAX_TAIL_TOKENS, DryBreakers, apply_dry};

use crate::fp::flush;
use crate::math::{LOG2E, log_f32};
use crate::norm::softmax_row;
use crate::ops::{add, div, fma, mul, sqrt, sub};
use crate::random::{DOMAIN_BITS, fold_in, gumbel_from_uniform, philox4x32, uniform_from_bits};
use crate::reduce::argmax_row_f32;
use crate::sort::sort_key;

/// Philox `fold_in` domain tag for XTC's coin-flip uniform draw (`"XTC\0"`).
pub const XTC_FOLD_TAG: u32 = 0x5854_4300;
/// Philox `fold_in` domain tag for Mirostat v2's inverse-CDF uniform draw (`"MIR2"`).
pub const MIROSTAT_V2_FOLD_TAG: u32 = 0x4D49_5232;
/// Strict upper bound on `gumbel_from_uniform(uniform_from_bits(b))` across all `2^23` grid
/// points (`max = 16.635532 < 16.7`; verified exhaustively in `random::tests::uniform_and_gumbel_ranges`).
/// Monotonicity of `reference::ops::add` guarantees `add(logit, g) <= add(logit, GUMBEL_MAX_UPPER)`,
/// so any candidate with `add(logit, GUMBEL_MAX_UPPER) < best_floor` cannot tie or beat `best_floor`.
const GUMBEL_MAX_UPPER: f32 = 16.7;

/// Default DRY sequence breakers matching `llama.cpp`.
pub fn default_dry_breakers() -> Vec<String> {
    vec!["\n".into(), ":".into(), "\"".into(), "*".into()]
}

/// Full `llama.cpp`-order sampling parameters (`docs/FP_CONTRACT_SAMPLING_EXT.md` §1).
#[derive(Clone, Debug, PartialEq)]
pub struct SamplerChainParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_keep: usize,

    pub repeat_last_n: i32,
    pub repeat_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,

    pub dry_multiplier: f32,
    pub dry_base: f32,
    pub dry_allowed_length: usize,
    pub dry_penalty_last_n: i32,
    pub dry_sequence_breakers: Vec<String>,

    pub top_n_sigma: f32,
    pub typical_p: f32,
    pub min_p: f32,
    pub xtc_probability: f32,
    pub xtc_threshold: f32,

    /// `0` = disabled, `2` = Mirostat v2 (`1` / Mirostat v1 is unsupported and rejected).
    pub mirostat: u8,
    pub mirostat_tau: f32,
    pub mirostat_eta: f32,
}

impl Default for SamplerChainParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_keep: 1,
            repeat_last_n: 64,
            repeat_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            dry_multiplier: 0.0,
            dry_base: 1.75,
            dry_allowed_length: 2,
            dry_penalty_last_n: -1,
            dry_sequence_breakers: default_dry_breakers(),
            top_n_sigma: -1.0,
            typical_p: 1.0,
            min_p: 0.0,
            xtc_probability: 0.0,
            xtc_threshold: 0.1,
            mirostat: 0,
            mirostat_tau: 5.0,
            mirostat_eta: 0.1,
        }
    }
}

impl SamplerChainParams {
    /// Fail-closed validation of all sampling parameters (`Err(String)` on invalid or unsupported settings).
    pub fn validate(&self) -> Result<(), String> {
        if !(self.temperature.is_finite() && self.temperature >= 0.0) {
            return Err(format!("temperature must be finite and >= 0, got {}", self.temperature));
        }
        if !(0.0..=1.0).contains(&self.top_p) {
            return Err(format!("top_p must be in [0, 1], got {}", self.top_p));
        }
        let rp = flush(self.repeat_penalty);
        if !(rp.is_finite() && rp > 0.0) {
            return Err(format!("repeat_penalty must be finite and > 0 (above subnormal FTZ), got {}", self.repeat_penalty));
        }
        if !self.frequency_penalty.is_finite() {
            return Err(format!("frequency_penalty must be finite, got {}", self.frequency_penalty));
        }
        if !self.presence_penalty.is_finite() {
            return Err(format!("presence_penalty must be finite, got {}", self.presence_penalty));
        }
        let dm = flush(self.dry_multiplier);
        if !(dm.is_finite() && dm >= 0.0) {
            return Err(format!("dry_multiplier must be finite and >= 0, got {}", self.dry_multiplier));
        }
        let db = flush(self.dry_base);
        if dm > 0.0 && !(db.is_finite() && db >= 1.0) {
            return Err(format!("dry_base must be finite and >= 1.0 when dry_multiplier > 0, got {}", self.dry_base));
        }
        for b in &self.dry_sequence_breakers {
            if b.chars().count() > DRY_MAX_BREAKER_CHARS {
                return Err(format!(
                    "dry_sequence_breakers entry {:?} exceeds {} characters",
                    b, DRY_MAX_BREAKER_CHARS
                ));
            }
        }
        if self.top_n_sigma.is_nan() || self.top_n_sigma == f32::INFINITY {
            return Err(format!("top_n_sigma must be finite or <= 0, got {}", self.top_n_sigma));
        }
        let tp = flush(self.typical_p);
        if !(tp.is_finite() && tp > 0.0 && tp <= 1.0) {
            return Err(format!("typical_p must be in (0, 1] (above subnormal FTZ), got {}", self.typical_p));
        }
        if !(0.0..=1.0).contains(&self.min_p) {
            return Err(format!("min_p must be in [0, 1], got {}", self.min_p));
        }
        if !(0.0..=1.0).contains(&self.xtc_probability) {
            return Err(format!("xtc_probability must be in [0, 1], got {}", self.xtc_probability));
        }
        if !(0.0..=1.0).contains(&self.xtc_threshold) {
            return Err(format!("xtc_threshold must be in [0, 1], got {}", self.xtc_threshold));
        }
        match self.mirostat {
            0 => {}
            1 => {
                return Err(
                    "mirostat v1 (mirostat=1) is unsupported; use mirostat=2 (Mirostat v2) or mirostat=0".into(),
                );
            }
            2 => {
                let tau = flush(self.mirostat_tau);
                if !(tau.is_finite() && tau > 0.0) {
                    return Err(format!("mirostat_tau must be finite and > 0 (above subnormal FTZ), got {}", self.mirostat_tau));
                }
                if !(self.mirostat_eta.is_finite() && self.mirostat_eta >= 0.0) {
                    return Err(format!("mirostat_eta must be finite and >= 0, got {}", self.mirostat_eta));
                }
            }
            other => {
                return Err(format!("mirostat must be 0 (off) or 2 (Mirostat v2), got {other}"));
            }
        }
        Ok(())
    }

    /// `true` when any history-dependent penalty or DRY stage is enabled.
    pub fn uses_history(&self) -> bool {
        (self.repeat_last_n != 0
            && (self.repeat_penalty != 1.0
                || self.frequency_penalty != 0.0
                || self.presence_penalty != 0.0))
            || (self.dry_multiplier > 0.0 && self.dry_penalty_last_n != 0)
    }

    /// `true` when only the base `{temperature, top_k, top_p}` contract (`fp-contract/sampling.md`)
    /// is active (all extended penalties, DRY, Mirostat v2, and distribution filters are at defaults).
    pub fn is_basic(&self) -> bool {
        !self.uses_history()
            && self.min_keep <= 1
            && self.mirostat == 0
            && self.top_n_sigma <= 0.0
            && self.typical_p >= 1.0
            && self.min_p <= 0.0
            && (self.xtc_probability <= 0.0 || self.xtc_threshold > 0.5)
    }
}

/// Mutable per-sequence state (`history` + Mirostat v2 `mu` + precomputed `DryBreakers`).
#[derive(Clone, Debug)]
pub struct SamplerState {
    pub history: Vec<u32>,
    pub mirostat_mu: f32,
    pub breakers: DryBreakers,
}

impl SamplerState {
    pub fn new(params: &SamplerChainParams, breakers: DryBreakers, initial_history: &[u32]) -> Self {
        Self {
            history: initial_history.to_vec(),
            mirostat_mu: mul(2.0, flush(params.mirostat_tau)),
            breakers,
        }
    }

    /// Append an accepted token ID to `history`.
    #[inline]
    pub fn accept(&mut self, token: u32) {
        self.history.push(token);
    }
}

#[inline]
fn uniform_one(subkey: [u32; 2]) -> f32 {
    uniform_from_bits(philox4x32([0, 0, 0, DOMAIN_BITS], subkey)[0])
}

/// Negation of `x` preserving sign bit (so `sort_key(neg(x))` gives descending order).
#[inline]
fn neg_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() ^ 0x8000_0000)
}

fn apply_penalties(x: &mut [f32], history: &[u32], params: &SamplerChainParams) {
    let rep_pen = flush(params.repeat_penalty);
    let freq_pen = flush(params.frequency_penalty);
    let pres_pen = flush(params.presence_penalty);
    if params.repeat_last_n == 0
        || (rep_pen == 1.0 && freq_pen == 0.0 && pres_pen == 0.0)
        || history.is_empty()
    {
        return;
    }
    let eff_n = if params.repeat_last_n < 0 {
        history.len()
    } else {
        (params.repeat_last_n as usize).min(history.len())
    };
    if eff_n == 0 {
        return;
    }
    let win = &history[history.len() - eff_n..];
    let v = x.len();
    let mut counts: std::collections::BTreeMap<usize, u32> = std::collections::BTreeMap::new();
    for &tok in win {
        let ti = tok as usize;
        if ti < v {
            *counts.entry(ti).or_insert(0) += 1;
        }
    }
    for (ti, c) in counts {
        let cur = x[ti];
        let l = if cur <= 0.0 {
            mul(cur, params.repeat_penalty)
        } else {
            div(cur, params.repeat_penalty)
        };
        let flat = add(mul(c as f32, params.frequency_penalty), params.presence_penalty);
        x[ti] = sub(l, flat);
    }
}

fn apply_top_n_sigma(x: &mut [f32], n_sigma: f32) {
    let n_sigma = flush(n_sigma);
    if n_sigma <= 0.0 {
        return;
    }
    let mut max_l = f32::NEG_INFINITY;
    let mut sum_f = 0.0f32;
    let mut count = 0usize;
    for &v in x.iter() {
        if v.is_finite() {
            if v > max_l {
                max_l = v;
            }
            sum_f = add(sum_f, v);
            count += 1;
        }
    }
    if count <= 1 {
        return;
    }
    let mean = div(sum_f, count as f32);
    let mut sum_sq = 0.0f32;
    for &v in x.iter() {
        if v.is_finite() {
            let d = sub(v, mean);
            sum_sq = fma(d, d, sum_sq);
        }
    }
    let std = sqrt(div(sum_sq, count as f32));
    let thresh = sub(max_l, mul(n_sigma, std));
    for v in x.iter_mut() {
        if *v < thresh {
            *v = f32::NEG_INFINITY;
        }
    }
}

fn sample_mirostat_v2(
    x: &mut [f32],
    params: &SamplerChainParams,
    state: &mut SamplerState,
    k_step: [u32; 2],
) -> u32 {
    let v = x.len();
    if params.temperature != 1.0 {
        for val in x.iter_mut() {
            *val = div(*val, params.temperature);
        }
    }
    let mut order: Vec<u32> = (0..v as u32).collect();
    order.sort_by_key(|&i| ((sort_key(neg_f32(x[i as usize])) as u64) << 32) | i as u64);
    let xs: Vec<f32> = order.iter().map(|&i| x[i as usize]).collect();
    let p = softmax_row(&xs);

    let mut cut = v;
    for (j, &pj) in p.iter().enumerate() {
        if pj.is_nan() || pj <= 0.0 || mul(neg_f32(log_f32(pj)), LOG2E) > state.mirostat_mu {
            cut = j;
            break;
        }
    }
    let k = cut.clamp(1, v);
    let p_k = softmax_row(&xs[..k]);
    let u = uniform_one(fold_in(k_step, MIROSTAT_V2_FOLD_TAG));
    let mut acc = 0.0f32;
    let mut chosen = k - 1;
    for (j, &pj) in p_k.iter().enumerate() {
        acc = add(acc, pj);
        if acc > u {
            chosen = j;
            break;
        }
    }
    let pc = p_k[chosen];
    if pc > 0.0 && pc.is_finite() {
        let surprise = mul(neg_f32(log_f32(pc)), LOG2E);
        state.mirostat_mu = sub(
            state.mirostat_mu,
            mul(params.mirostat_eta, sub(surprise, params.mirostat_tau)),
        );
    }
    order[chosen]
}

/// Sparse Philox Gumbel-max categorical draw over `(vocab_id, logit)` pairs in ascending `vocab_id`
/// order. Identical bit-for-bit to full-vocabulary `argmax(x + gumbel(k_step))` where omitted
/// entries are `-inf`.
fn sparse_categorical_sorted_ids(surviving: &[(u32, f32)], k_step: [u32; 2]) -> u32 {
    let mut max_entry: Option<(u32, f32)> = None;
    for &(id, logit) in surviving {
        if logit.is_nan() {
            return id;
        }
        if logit > max_entry.map_or(f32::NEG_INFINITY, |(_, v)| v) {
            max_entry = Some((id, logit));
        }
    }
    let Some((m_id, m_val)) = max_entry else {
        return 0;
    };
    let m_words = philox4x32([m_id / 4, 0, 0, DOMAIN_BITS], k_step);
    let mut best_floor = add(
        m_val,
        gumbel_from_uniform(uniform_from_bits(m_words[(m_id % 4) as usize])),
    );

    let mut best_id = 0u32;
    let mut best_score = f32::NEG_INFINITY;
    let mut has_finite_or_pos_inf = false;
    let mut cached_blk = u32::MAX;
    let mut cached_words = [0u32; 4];

    for &(id, logit) in surviving {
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
        if !has_finite_or_pos_inf || score > best_score {
            has_finite_or_pos_inf = true;
            best_score = score;
            best_id = id;
            if score > best_floor {
                best_floor = score;
            }
        }
    }
    if has_finite_or_pos_inf { best_id } else { 0 }
}

fn gumbel_max_from_max(x: &[f32], mi: usize, k_step: [u32; 2]) -> u32 {
    let m_id = mi as u32;
    let m_words = philox4x32([m_id / 4, 0, 0, DOMAIN_BITS], k_step);
    let mut best_floor = add(
        x[mi],
        gumbel_from_uniform(uniform_from_bits(m_words[(m_id % 4) as usize])),
    );
    let mut best_id = 0u32;
    let mut best_score = f32::NEG_INFINITY;
    let mut any = false;
    let mut cached_blk = u32::MAX;
    let mut cached_words = [0u32; 4];
    for (i, &logit) in x.iter().enumerate() {
        if logit == f32::NEG_INFINITY || add(logit, GUMBEL_MAX_UPPER) < best_floor {
            continue;
        }
        let id = i as u32;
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
    if any { best_id } else { 0 }
}

pub use crate::sampler_sparse::sample_token_sparse;

/// Sample one token ID (`0..logits.len()`) at step key `k_step`, updating `state.mirostat_mu` if
/// Mirostat v2 is active (caller commits `state.accept(tok)` when the token is accepted).
pub fn sample_token(
    logits: &[f32],
    params: &SamplerChainParams,
    state: &mut SamplerState,
    k_step: [u32; 2],
) -> Result<u32, String> {
    let mut x: Vec<f32> = logits.to_vec();
    sample_token_in_place(&mut x, params, state, k_step)
}

/// Zero-allocation in-place variant of [`sample_token`] that reuses caller-owned `x` (e.g.
/// `GrammarSession::masked_buf`), skipping `-inf` elements in the temperature-only fast path.
pub fn sample_token_in_place(
    x: &mut [f32],
    params: &SamplerChainParams,
    state: &mut SamplerState,
    k_step: [u32; 2],
) -> Result<u32, String> {
    params.validate()?;
    let v = x.len();
    if v == 0 {
        return Err("sample_token requires a non-empty vocabulary row".into());
    }

    let has_penalties = (flush(params.repeat_penalty) != 1.0
        || flush(params.frequency_penalty) != 0.0
        || flush(params.presence_penalty) != 0.0)
        && params.repeat_last_n != 0
        && !state.history.is_empty();
    let has_dry = flush(params.dry_multiplier) > 0.0
        && params.dry_penalty_last_n != 0
        && !state.history.is_empty();

    // Fast greedy short-circuit when no penalties/DRY are active (argmax_row_f32 flushes in-place).
    if params.temperature == 0.0 && !has_penalties && !has_dry {
        return Ok(argmax_row_f32(x));
    }

    // Fast temperature-only path (no penalties/DRY/Mirostat/top_n_sigma/truncation filters):
    // fuses flush + div(val, temp) + max_val into one pass and skips `-inf` masked entries.
    let typical_p = flush(params.typical_p);
    let top_p_flushed = flush(params.top_p);
    let min_p = flush(params.min_p);
    let xtc_prob = flush(params.xtc_probability);
    let xtc_thresh = flush(params.xtc_threshold);
    let k_on = params.top_k >= 1 && params.top_k < v;
    let typical_on = typical_p < 1.0;
    let p_on = params.top_p < 1.0;
    let min_p_on = min_p > 0.0;
    let xtc_on = xtc_prob > 0.0 && xtc_thresh <= 0.5;

    if params.temperature > 0.0
        && params.mirostat != 2
        && !has_penalties
        && !has_dry
        && params.top_n_sigma <= 0.0
        && !(k_on || typical_on || p_on || min_p_on || xtc_on)
    {
        let mut max_idx: Option<usize> = None;
        let mut max_val = f32::NEG_INFINITY;
        for (i, slot) in x.iter_mut().enumerate() {
            let raw = *slot;
            if raw == f32::NEG_INFINITY {
                continue;
            }
            let scaled = div(flush(raw), params.temperature);
            *slot = scaled;
            if scaled.is_nan() {
                return Ok(i as u32);
            }
            if scaled > max_val {
                max_val = scaled;
                max_idx = Some(i);
            }
        }
        let Some(mi) = max_idx else {
            return Ok(0);
        };
        return Ok(gumbel_max_from_max(x, mi, k_step));
    }

    for val in x.iter_mut() {
        *val = flush(*val);
    }

    // Stage 1: Repetition, frequency, and presence penalties.
    apply_penalties(x, &state.history, params);

    // Stage 2: DRY sequence-level repetition penalty.
    apply_dry(
        x,
        &state.history,
        flush(params.dry_multiplier),
        flush(params.dry_base),
        params.dry_allowed_length,
        params.dry_penalty_last_n,
        &state.breakers,
    );

    // Stage 3: Greedy short-circuit (temperature == 0.0).
    if params.temperature == 0.0 {
        return Ok(argmax_row_f32(x));
    }

    // Stage 4: Mirostat v2 branch.
    if params.mirostat == 2 {
        if let Some(nan_idx) = x.iter().position(|val| val.is_nan()) {
            return Ok(nan_idx as u32);
        }
        return Ok(sample_mirostat_v2(x, params, state, k_step));
    }

    // Stage 5: Standard filter chain (top_n_sigma -> temp -> top_k -> typical_p -> top_p -> min_p -> XTC -> Gumbel-max).
    apply_top_n_sigma(x, params.top_n_sigma);
    for val in x.iter_mut() {
        if *val != f32::NEG_INFINITY {
            *val = div(*val, params.temperature);
        }
    }

    if !(k_on || typical_on || p_on || min_p_on || xtc_on) {
        let mut max_idx: Option<usize> = None;
        let mut max_val = f32::NEG_INFINITY;
        for (i, &logit) in x.iter().enumerate() {
            if logit.is_nan() {
                return Ok(i as u32);
            }
            if logit > max_val {
                max_val = logit;
                max_idx = Some(i);
            }
        }
        let Some(mi) = max_idx else {
            return Ok(0);
        };
        return Ok(gumbel_max_from_max(x, mi, k_step));
    }

    let min_keep = params.min_keep.max(1).min(v);
    let mut cands: Vec<(u32, f32)> = x
        .iter()
        .enumerate()
        .filter(|&(_, &val)| val != f32::NEG_INFINITY)
        .map(|(i, &val)| (i as u32, val))
        .collect();
    cands.sort_by_key(|&(i, val)| ((sort_key(neg_f32(val)) as u64) << 32) | i as u64);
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

    // 1. top_k
    if k_on {
        let keep = params.top_k.max(min_keep);
        if cands.len() > keep {
            cands.truncate(keep);
        }
    }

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
    Ok(sparse_categorical_sorted_ids(&cands, k_step))
}
