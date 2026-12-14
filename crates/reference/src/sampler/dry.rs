//! DRY ("Don't Repeat Yourself") repetition penalty (`docs/FP_CONTRACT_SAMPLING_EXT.md` §3 Stage 2),
//! mirroring `llama.cpp` `llama_sampler_dry_apply` via exclusively `reference::ops` and
//! `reference::math`.

use crate::math::{exp_f32, log_f32};
use crate::ops::{div, mul, sub};
use std::collections::HashMap;

/// Maximum Unicode scalar values allowed in a DRY sequence-breaker string.
pub const DRY_MAX_BREAKER_CHARS: usize = 40;
/// Maximum token length of an overlapping multi-token sequence-breaker tail.
pub const DRY_MAX_TAIL_TOKENS: usize = 20;
/// `ln(f32::MAX)` bound (`llama-sampler.cpp` `FLOAT_MAX_LOG`) clamping DRY exponentiation before `+inf`.
const FLOAT_MAX_LOG: f32 = 88.722_83;

/// Precomputed vocabulary tables for DRY sequence breakers.
///
/// Built once per tokenizer + breaker list (`rustmlx::random::dry_breakers_from_tokenizer`), so
/// per-token sampling performs zero string decoding or tokenization.
#[derive(Clone, Debug, Default)]
pub struct DryBreakers {
    /// Bitset (`1` bit per token ID): `true` iff the single decoded token contains at least one
    /// breaker substring (`tail == []`).
    single_bits: Vec<u64>,
    /// Multi-token breaker tails keyed by the leading token ID whose suffix matched a strict
    /// prefix of a breaker string.
    tails: HashMap<u32, Vec<Vec<u32>>>,
}

impl DryBreakers {
    /// Create an empty breaker table for `vocab_size` tokens.
    pub fn with_vocab_size(vocab_size: usize) -> Self {
        Self {
            single_bits: vec![0u64; vocab_size.div_ceil(64)],
            tails: HashMap::new(),
        }
    }

    /// Mark `id` as a single-token sequence breaker.
    pub fn add_single(&mut self, id: u32) {
        let idx = (id as usize) / 64;
        if idx >= self.single_bits.len() {
            self.single_bits.resize(idx + 1, 0);
        }
        self.single_bits[idx] |= 1u64 << (id % 64);
    }

    /// Record a multi-token breaker continuation `tail` (`1..=DRY_MAX_TAIL_TOKENS`) following `head_id`.
    pub fn add_tail(&mut self, head_id: u32, tail: Vec<u32>) {
        if tail.is_empty() || tail.len() > DRY_MAX_TAIL_TOKENS {
            return;
        }
        let list = self.tails.entry(head_id).or_default();
        if !list.contains(&tail) {
            list.push(tail);
        }
    }

    /// `true` iff `id` is a single-token sequence breaker.
    #[inline]
    pub fn is_single(&self, id: u32) -> bool {
        let idx = (id as usize) / 64;
        self.single_bits.get(idx).is_some_and(|&w| (w & (1u64 << (id % 64))) != 0)
    }

    /// Multi-token tails starting after `head_id`, if any.
    #[inline]
    pub fn tails_of(&self, head_id: u32) -> Option<&[Vec<u32>]> {
        self.tails.get(&head_id).map(Vec::as_slice)
    }
}

/// Standard `O(L)` Z-algorithm on `s[0..L]`: `z[k]` (`1 <= k < L`) is `lcp(s[0..], s[k..])`.
fn z_function(s: &[u32]) -> Vec<usize> {
    let n = s.len();
    let mut z = vec![0usize; n];
    let (mut l, mut r) = (0usize, 0usize);
    for i in 1..n {
        if i < r {
            z[i] = z[i - l].min(r - i);
        }
        while i + z[i] < n && s[z[i]] == s[i + z[i]] {
            z[i] += 1;
        }
        if i + z[i] > r {
            l = i;
            r = i + z[i];
        }
    }
    z
}

/// Apply Stage 2 DRY penalty in-place on `logits[0..V]`.
pub fn apply_dry(
    logits: &mut [f32],
    history: &[u32],
    dry_multiplier: f32,
    dry_base: f32,
    dry_allowed_length: usize,
    dry_penalty_last_n: i32,
    breakers: &DryBreakers,
) {
    if dry_multiplier <= 0.0 || dry_base < 1.0 || dry_penalty_last_n == 0 || logits.is_empty() {
        return;
    }
    let eff_n = if dry_penalty_last_n < 0 {
        history.len()
    } else {
        (dry_penalty_last_n as usize).min(history.len())
    };
    if eff_n <= dry_allowed_length {
        return;
    }
    let win = &history[history.len() - eff_n..];
    // Reversed window: `rev[0]` is the most recent token `win[eff_n - 1]`.
    let rev: Vec<u32> = win.iter().rev().copied().collect();

    // Step 1: Locate the most recent sequence breaker to cap `rep_limit`.
    let mut rep_limit = eff_n;
    for (i, &tok) in rev.iter().enumerate() {
        let mut best_tail: Option<usize> = breakers.is_single(tok).then_some(0);
        if let Some(tails) = breakers.tails_of(tok) {
            for tail in tails {
                let tlen = tail.len();
                if tlen <= i
                    && best_tail.is_none_or(|b| tlen > b)
                    && tail.iter().enumerate().all(|(off, & expected)| rev[i - 1 - off] == expected)
                {
                    best_tail = Some(tlen);
                }
            }
        }
        if let Some(seq_len) = best_tail {
            rep_limit = i - seq_len;
            break;
        }
    }
    if rep_limit < dry_allowed_length {
        return;
    }

    // Step 2: Reverse Z-algorithm to find longest matched suffix lengths for each candidate next token.
    let z = z_function(&rev);
    let mut max_rep: HashMap<u32, usize> = HashMap::new();
    for k in 1..eff_n {
        let rep = z[k].min(rep_limit);
        if rep >= dry_allowed_length {
            let cand = rev[k - 1];
            let entry = max_rep.entry(cand).or_insert(0);
            if rep > *entry {
                *entry = rep;
            }
        }
    }
    if max_rep.is_empty() {
        return;
    }

    // Step 3: Subtract exponential DRY penalty from non-single-breaker candidates.
    let max_exp = if dry_base > 1.000_001 {
        let denom = log_f32(dry_base);
        if denom > 0.0 { div(FLOAT_MAX_LOG, denom) as usize } else { 0 }
    } else {
        0
    };
    let v = logits.len();
    for (tok, rep) in max_rep {
        let ti = tok as usize;
        if ti >= v || breakers.is_single(tok) {
            continue;
        }
        let mut exp_n = rep - dry_allowed_length;
        if max_exp > 0 && exp_n > max_exp {
            exp_n = max_exp;
        }
        let pow = if dry_base == 1.0 || exp_n == 0 {
            1.0
        } else {
            exp_f32(mul(exp_n as f32, log_f32(dry_base)))
        };
        logits[ti] = sub(logits[ti], mul(dry_multiplier, pow));
    }
}
