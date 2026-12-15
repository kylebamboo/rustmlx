//! Unified speculative decoding driver (`DraftProposer`, `DraftModelProposer`, `AdaptiveK`, and
//! lossless greedy / Leviathan-Chen rejection sampling verification).
//!
//! Works with any stateless-KV target model (`Llama`, `Qwen2/3`, `Gemma 4`, `Mixtral/Phi4`) paired
//! with a smaller draft model sharing the same vocabulary (`--draft-model`), reusing `KvCache`
//! truncation and `M = 2..8` batched T1 verification.

use crate::kvcache::KvCacheConfig;
use crate::nn::{KvCache, LlamaModel};
use crate::{Dtype, Error, Result};
use reference::rng::Rng;

/// Maximum draft tokens per verification cycle (`M = K + 1 <= 8` fits `t1_gguf_qmv` & `t1_gguf_mm32`).
pub const MAX_SPEC_DRAFT_K: usize = 7;

/// Draft tokens proposed for one speculative verification step.
#[derive(Clone, Debug)]
pub struct DraftProposal {
    pub tokens: Vec<u32>,
    /// Per-token draft probability distributions (empty for greedy `temperature <= 0.0`).
    pub draft_probs: Vec<Vec<f32>>,
}

/// Pluggable draft proposer interface (external draft model, MTP head, or prompt lookup).
pub trait DraftProposer {
    /// Prefill the proposer's state with the initial prompt tokens.
    fn prefill(&mut self, prompt: &[u32]) -> Result<()>;

    /// Propose up to `k` draft tokens starting from the un-fed tip token `last_token`.
    fn propose(
        &mut self,
        last_token: u32,
        k: usize,
        temperature: f32,
        rng: &mut Rng,
    ) -> Result<DraftProposal>;

    /// Synchronize the proposer's KV state after target verification accepted `accepted` of the
    /// proposed draft tokens (`0..=drafted`), leaving `next_tip` as the single un-fed tip token.
    fn accept_and_sync(&mut self, accepted: usize, last_accepted_token: Option<u32>) -> Result<()>;
}

/// External small-model draft proposer (`--draft-model`) with its own `KvCache`.
pub struct DraftModelProposer<'a> {
    model: &'a LlamaModel,
    cache: KvCache,
    base_len: usize,
    last_drafted: usize,
}

impl<'a> DraftModelProposer<'a> {
    pub fn new(model: &'a LlamaModel, kv_cfg: KvCacheConfig) -> Result<Self> {
        let cache = model.new_cache_with(kv_cfg)?;
        Ok(DraftModelProposer { model, cache, base_len: 0, last_drafted: 0 })
    }
}

impl DraftProposer for DraftModelProposer<'_> {
    fn prefill(&mut self, prompt: &[u32]) -> Result<()> {
        if prompt.is_empty() {
            return Ok(());
        }
        let logits = self.model.forward(prompt, &mut self.cache, true)?;
        logits.eval()?;
        self.base_len = self.cache.len();
        self.last_drafted = 0;
        Ok(())
    }

    fn propose(
        &mut self,
        last_token: u32,
        k: usize,
        temperature: f32,
        rng: &mut Rng,
    ) -> Result<DraftProposal> {
        let k = k.clamp(1, MAX_SPEC_DRAFT_K);
        self.base_len = self.cache.len();
        self.last_drafted = k;
        let mut tokens = Vec::with_capacity(k);
        let mut draft_probs = if temperature > 0.0 { Vec::with_capacity(k) } else { Vec::new() };
        let mut cur = last_token;
        for _ in 0..k {
            let logits = self.model.forward(&[cur], &mut self.cache, true)?;
            if temperature <= 0.0 {
                let next = logits.try_argmax(-1)?.to_bits()?[0];
                tokens.push(next);
                cur = next;
            } else {
                let lv = logits.try_astype(Dtype::F32)?.to_vec()?;
                let probs = softmax_temp(&lv, temperature);
                let next = sample_categorical(&probs, rng);
                tokens.push(next);
                draft_probs.push(probs);
                cur = next;
            }
        }
        Ok(DraftProposal { tokens, draft_probs })
    }

    fn accept_and_sync(&mut self, accepted: usize, last_accepted_token: Option<u32>) -> Result<()> {
        if accepted == self.last_drafted {
            // All `k` draft tokens accepted: draft cache currently holds `base_len + k`
            // (covering `[last_token, d0..d_{k-2}]`). Feed `d_{k-1}` so it matches target's
            // `base_len + k + 1` before the next cycle's `t_bonus`.
            if let Some(last_d) = last_accepted_token {
                let logits = self.model.forward(&[last_d], &mut self.cache, true)?;
                logits.eval()?;
            }
        } else {
            // Rejected at index `accepted < k`: truncate to `base_len + accepted + 1`
            // (covering `[last_token, d0..d_{accepted-1}]`).
            let keep = self.base_len + accepted + 1;
            if self.cache.len() > keep {
                self.cache.truncate_stateless(keep)?;
            }
        }
        Ok(())
    }
}

/// Adaptive draft-length (`K`) controller driven by an EMA of acceptance rate.
#[derive(Clone, Debug)]
pub struct AdaptiveK {
    cur_k: usize,
    min_k: usize,
    max_k: usize,
    ema_alpha: f32,
}

impl AdaptiveK {
    pub fn new(initial_k: usize, max_k: usize) -> Self {
        let max_k = max_k.clamp(1, MAX_SPEC_DRAFT_K);
        let cur_k = initial_k.clamp(1, max_k);
        AdaptiveK { cur_k, min_k: 1, max_k, ema_alpha: 0.6 }
    }

    pub fn current(&self) -> usize {
        self.cur_k
    }

    pub fn ema_alpha(&self) -> f32 {
        self.ema_alpha
    }

    /// Update EMA acceptance rate with `accepted / drafted` and adjust `cur_k`.
    pub fn update(&mut self, accepted: usize, drafted: usize) {
        if drafted == 0 {
            return;
        }
        let rate = accepted as f32 / drafted as f32;
        self.ema_alpha = 0.3 * rate + 0.7 * self.ema_alpha;
        if self.ema_alpha >= 0.75 && self.cur_k < self.max_k {
            self.cur_k += 1;
        } else if self.ema_alpha < 0.40 && self.cur_k > self.min_k {
            self.cur_k -= 1;
        }
    }
}

/// Cumulative statistics returned by [`SpeculativeDecoder::generate`].
#[derive(Clone, Debug, Default)]
pub struct SpecStats {
    pub total_drafted: usize,
    pub total_accepted: usize,
    pub verify_steps: usize,
    pub emitted_tokens: usize,
    pub final_k: usize,
}

impl SpecStats {
    pub fn acceptance_rate(&self) -> f64 {
        if self.total_drafted == 0 {
            0.0
        } else {
            self.total_accepted as f64 / self.total_drafted as f64
        }
    }
}

/// Result of verifying one draft proposal against target logits.
#[derive(Clone, Debug)]
pub struct VerifyOutcome {
    pub accepted: usize,
    pub emitted: Vec<u32>,
}

/// Lossless speculative verification (greedy exact-match when `temperature <= 0.0`, or exact
/// Leviathan/Chen rejection sampling with `norm(max(0, p_target - p_draft))` when `temperature > 0.0`).
pub fn verify_draft_logits(
    target_logits_rows: &[&[f32]],
    proposal: &DraftProposal,
    temperature: f32,
    rng: &mut Rng,
) -> Result<VerifyOutcome> {
    let k = proposal.tokens.len();
    if target_logits_rows.len() != k + 1 {
        return Err(Error::InvalidArgument(format!(
            "verify_draft_logits expects {} target rows, got {}",
            k + 1,
            target_logits_rows.len()
        )));
    }
    let mut emitted = Vec::with_capacity(k + 1);
    if temperature <= 0.0 {
        for (j, &d_tok) in proposal.tokens.iter().enumerate() {
            let t_tok = argmax_f32(target_logits_rows[j]);
            if t_tok == d_tok {
                emitted.push(d_tok);
            } else {
                emitted.push(t_tok);
                return Ok(VerifyOutcome { accepted: j, emitted });
            }
        }
        emitted.push(argmax_f32(target_logits_rows[k]));
        return Ok(VerifyOutcome { accepted: k, emitted });
    }

    if proposal.draft_probs.len() != k {
        return Err(Error::InvalidArgument("non-greedy verification requires draft_probs".into()));
    }
    for (j, &d_tok) in proposal.tokens.iter().enumerate() {
        let p_t = softmax_temp(target_logits_rows[j], temperature);
        let p_d = &proposal.draft_probs[j];
        let pt_d = p_t.get(d_tok as usize).copied().unwrap_or(0.0);
        let pd_d = p_d.get(d_tok as usize).copied().unwrap_or(0.0);
        let ratio = if pt_d <= 0.0 {
            0.0
        } else if pd_d <= 0.0 {
            1.0
        } else {
            (pt_d / pd_d).min(1.0)
        };
        let u = rng.uniform(0.0, 1.0);
        if u < ratio {
            emitted.push(d_tok);
        } else {
            let corr = sample_residual(&p_t, p_d, rng);
            emitted.push(corr);
            return Ok(VerifyOutcome { accepted: j, emitted });
        }
    }
    let p_bonus = softmax_temp(target_logits_rows[k], temperature);
    emitted.push(sample_categorical(&p_bonus, rng));
    Ok(VerifyOutcome { accepted: k, emitted })
}

/// Run end-to-end speculative decoding on `target` with any [`DraftProposer`], calling
/// `on_token(tok)` for each emitted token until `max_new` tokens or `is_stop(tok)` returns `true`.
#[allow(clippy::too_many_arguments)]
pub fn generate_speculative(
    target: &LlamaModel,
    target_cache: &mut KvCache,
    proposer: &mut dyn DraftProposer,
    prompt: &[u32],
    max_new: usize,
    temperature: f32,
    initial_k: usize,
    max_k: usize,
    seed: u64,
    mut is_stop: impl FnMut(u32) -> bool,
    mut on_token: impl FnMut(u32) -> Result<()>,
) -> Result<(Vec<u32>, SpecStats)> {
    if prompt.is_empty() || max_new == 0 {
        return Ok((Vec::new(), SpecStats::default()));
    }
    let mut rng = Rng::new(seed);
    let mut adaptive = AdaptiveK::new(initial_k, max_k);
    let mut stats = SpecStats::default();
    let mut generated = Vec::with_capacity(max_new);

    // 1. Prefill both target and draft models on `prompt`.
    let first_logits = target.forward(prompt, target_cache, true)?;
    let first_tok = if temperature <= 0.0 {
        first_logits.try_argmax(-1)?.to_bits()?[0]
    } else {
        let lv = first_logits.try_astype(Dtype::F32)?.to_vec()?;
        sample_categorical(&softmax_temp(&lv, temperature), &mut rng)
    };
    generated.push(first_tok);
    stats.emitted_tokens += 1;
    on_token(first_tok)?;
    if is_stop(first_tok) || generated.len() >= max_new {
        stats.final_k = adaptive.current();
        return Ok((generated, stats));
    }
    proposer.prefill(prompt)?;

    let mut tip = first_tok;
    while generated.len() < max_new {
        let rem = max_new - generated.len();
        let k = adaptive.current().min(rem).min(MAX_SPEC_DRAFT_K);
        if k == 0 {
            break;
        }
        let proposal = proposer.propose(tip, k, temperature, &mut rng)?;
        let drafted = proposal.tokens.len();
        if drafted == 0 {
            break;
        }

        // Verify `[tip, d0, ..., d_{drafted-1}]` in ONE batched target forward (`last_only = false`)
        let target_base = target_cache.len();
        let mut verify_in = Vec::with_capacity(drafted + 1);
        verify_in.push(tip);
        verify_in.extend_from_slice(&proposal.tokens);
        let logits = target.forward(&verify_in, target_cache, false)?;
        let outcome = if temperature <= 0.0 {
            let t_toks = logits.try_argmax(-1)?.to_bits()?;
            let mut emitted = Vec::with_capacity(drafted + 1);
            let mut accepted = drafted;
            for (j, &d_tok) in proposal.tokens.iter().enumerate() {
                let t_tok = t_toks[j];
                if t_tok == d_tok {
                    emitted.push(d_tok);
                } else {
                    emitted.push(t_tok);
                    accepted = j;
                    break;
                }
            }
            if accepted == drafted {
                emitted.push(t_toks[drafted]);
            }
            VerifyOutcome { accepted, emitted }
        } else {
            let vocab = logits.shape()[logits.ndim() - 1];
            let flat = logits.try_astype(Dtype::F32)?.to_vec()?;
            let rows: Vec<&[f32]> =
                (0..drafted + 1).map(|i| &flat[i * vocab..(i + 1) * vocab]).collect();
            verify_draft_logits(&rows, &proposal, temperature, &mut rng)?
        };
        stats.verify_steps += 1;
        stats.total_drafted += drafted;
        stats.total_accepted += outcome.accepted;
        adaptive.update(outcome.accepted, drafted);

        // Truncate target KV cache on rejection (`keep = target_base + accepted + 1`)
        let keep_target = target_base + outcome.accepted + 1;
        if target_cache.len() > keep_target {
            target_cache.truncate_stateless(keep_target)?;
        }
        let last_acc = if outcome.accepted == drafted {
            proposal.tokens.last().copied()
        } else {
            None
        };
        proposer.accept_and_sync(outcome.accepted, last_acc)?;

        let mut stopped = false;
        for &tok in &outcome.emitted {
            if generated.len() >= max_new {
                stopped = true;
                break;
            }
            generated.push(tok);
            stats.emitted_tokens += 1;
            on_token(tok)?;
            tip = tok;
            if is_stop(tok) {
                stopped = true;
                break;
            }
        }
        if stopped {
            break;
        }
    }
    stats.final_k = adaptive.current();
    Ok((generated, stats))
}

fn argmax_f32(xs: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

fn softmax_temp(logits: &[f32], temperature: f32) -> Vec<f32> {
    let inv_t = 1.0 / temperature.max(1e-6);
    let mut max_v = f32::NEG_INFINITY;
    for &x in logits {
        let s = x * inv_t;
        if s > max_v {
            max_v = s;
        }
    }
    let mut probs = Vec::with_capacity(logits.len());
    let mut sum = 0.0f32;
    for &x in logits {
        let e = (x * inv_t - max_v).exp();
        probs.push(e);
        sum += e;
    }
    let inv_s = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    for p in &mut probs {
        *p *= inv_s;
    }
    probs
}

fn sample_categorical(probs: &[f32], rng: &mut Rng) -> u32 {
    let u = rng.uniform(0.0, 1.0);
    let mut cdf = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        cdf += p;
        if u < cdf {
            return i as u32;
        }
    }
    probs.len().saturating_sub(1) as u32
}

fn sample_residual(p_t: &[f32], p_d: &[f32], rng: &mut Rng) -> u32 {
    let mut diff = Vec::with_capacity(p_t.len());
    let mut sum = 0.0f32;
    for (&pt, &pd) in p_t.iter().zip(p_d.iter()) {
        let d = (pt - pd).max(0.0);
        diff.push(d);
        sum += d;
    }
    if sum <= 0.0 {
        return sample_categorical(p_t, rng);
    }
    let inv = 1.0 / sum;
    for d in &mut diff {
        *d *= inv;
    }
    sample_categorical(&diff, rng)
}
