//! Generic `0-ULP` lossless MTP speculative generation loop for non-Qwen4 MTP heads
//! (`DeepSeek2`, `Glm5Next`).

use super::{MtpHeadRef, MtpRequestStats, MtpState};
use crate::kvcache::KvCache;
use crate::nn::LlamaModel;
use crate::random::{Key, SamplerChainParams, SamplerState};
use crate::{Array, Error, Result};

impl MtpHeadRef<'_> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn generate_generic_with_sampler_in(
        self,
        model: &LlamaModel,
        cache: &mut KvCache,
        mtp_state: &mut MtpState,
        prompt: &[u32],
        max_new: usize,
        stop_ids: &[u32],
        params: &SamplerChainParams,
        sampler_state: &mut SamplerState,
        seed_key: Key,
        draft_k: usize,
        on_token: &mut impl FnMut(u32),
    ) -> Result<(Vec<u32>, usize, usize)> {
        params.validate().map_err(Error::InvalidArgument)?;
        if prompt.is_empty() {
            return Err(Error::InvalidArgument("MTP generation requires non-empty prompt".into()));
        }
        if max_new == 0 {
            return Ok((Vec::new(), 0, 0));
        }
        let effective_k = draft_k.min(self.max_k());
        // Plain decoding where the MTP state cannot track the main cache: a cache that already
        // holds context (the MTP state would miss its hidden states), a sliding window, or
        // dynamic-NTK RoPE (whose tables depend on the running length).
        if effective_k == 0
            || !cache.is_empty()
            || cache.config().window.is_some()
            || matches!(model.config.rope_scaling, crate::rope::Scaling::Dynamic { .. })
        {
            let toks = model.generate_with_sampler_in(
                cache,
                prompt,
                max_new,
                stop_ids,
                params,
                sampler_state,
                seed_key,
                on_token,
            )?;
            return Ok((toks, 0, 0));
        }

        let sample_step = |logits: &Array, state: &mut SamplerState, step: usize| -> Result<u32> {
            let s32 = u32::try_from(step)
                .map_err(|_| Error::Unsupported("more than 2^32 sampled tokens".into()))?;
            let key = seed_key.fold_in(s32);
            let tok = crate::random::sample_chain(logits, params, state, key)?;
            state.accept(tok);
            Ok(tok)
        };

        mtp_state.clear();
        let prev_capture = cache.mtp_capture_enabled();
        cache.set_mtp_capture(true);
        let _ = cache.take_mtp_hidden();

        let res = (|| -> Result<(Vec<u32>, usize, usize)> {
            let chunk = cache.config().chunk().unwrap_or(prompt.len()).max(1);
            let mut prev_last_h: Option<Array> = None;
            let mut last_logits = None;
            let mut bounds = vec![0usize];
            while let Some(&s) = bounds.last().filter(|&&s| s < prompt.len()) {
                let e = (s + chunk).min(prompt.len());
                bounds.push(if model.whole_images_per_forward() { crate::vision::media::whole_image_end(prompt, s, e) } else { e });
            }
            for (s, e) in bounds.iter().zip(&bounds[1..]).map(|(&s, &e)| (s, e)) {
                let ch = &prompt[s..e];
                let is_last = e >= prompt.len();
                let logits = model.forward(ch, cache, is_last)?;
                let ch_h = cache
                    .take_mtp_hidden()
                    .ok_or_else(|| Error::Internal("MTP prefill missing captured hidden state".into()))?;
                let next_last_h =
                    self.advance_prefill_chunk(model, prev_last_h.as_ref(), &ch_h, ch, mtp_state)?;
                {
                    let mut roots = cache.arrays();
                    roots.extend(mtp_state.arrays());
                    roots.push(&next_last_h);
                    if is_last {
                        roots.push(&logits);
                    }
                    crate::eval(&roots)?;
                }
                prev_last_h = Some(next_last_h);
                if is_last {
                    last_logits = Some(logits);
                }
            }

            let mut out = Vec::with_capacity(max_new);
            let first_logits =
                last_logits.ok_or_else(|| Error::Internal("MTP missing prefill logits".into()))?;
            let mut tok = sample_step(&first_logits, sampler_state, 0)?;
            out.push(tok);
            on_token(tok);
            let mut last_h =
                prev_last_h.ok_or_else(|| Error::Internal("MTP missing last hidden state".into()))?;
            let mut accepted_total = 0usize;
            let mut proposed_total = 0usize;
            let mut stats = MtpRequestStats::default();

            while out.len() < max_new && !stop_ids.contains(&tok) {
                let rem = max_new - out.len();
                let chunk_cap = cache
                    .config()
                    .chunk()
                    .map_or(effective_k, |c| c.saturating_sub(1));
                let kd = stats.adaptive_k(effective_k).min(rem.saturating_sub(1)).min(chunk_cap);

                if kd == 0 {
                    stats.note_undrafted_token();
                    let next_logits = model.forward(&[tok], cache, true)?;
                    let next_h = cache.take_mtp_hidden().ok_or_else(|| {
                        Error::Internal("MTP decode missing captured hidden state".into())
                    })?;
                    let updated_h = self.advance_prefill_chunk(
                        model,
                        Some(&last_h),
                        &next_h,
                        &[tok],
                        mtp_state,
                    )?;
                    {
                        let mut roots = cache.arrays();
                        roots.extend(mtp_state.arrays());
                        roots.push(&updated_h);
                        roots.push(&next_logits);
                        crate::eval(&roots)?;
                    }
                    last_h = updated_h;
                    tok = sample_step(&next_logits, sampler_state, out.len())?;
                    out.push(tok);
                    on_token(tok);
                    continue;
                }

                let draft = self.propose_draft_with_grammar(
                    model,
                    &last_h,
                    tok,
                    mtp_state,
                    stop_ids,
                    kd,
                    None,
                )?;
                if draft.is_empty() {
                    stats.note_undrafted_token();
                    let next_logits = model.forward(&[tok], cache, true)?;
                    let next_h = cache.take_mtp_hidden().ok_or_else(|| {
                        Error::Internal("MTP empty-draft decode missing hidden state".into())
                    })?;
                    {
                        let mut roots = cache.arrays();
                        roots.push(&next_h);
                        roots.push(&next_logits);
                        crate::eval(&roots)?;
                    }
                    last_h = next_h;
                    tok = sample_step(&next_logits, sampler_state, out.len())?;
                    out.push(tok);
                    on_token(tok);
                    continue;
                }

                let base_len = cache.len();
                let mut verify_in = Vec::with_capacity(1 + draft.len());
                verify_in.push(tok);
                verify_in.extend_from_slice(&draft);
                let all_logits = cache.forward_speculative(model, &verify_in)?;
                let batch_h = cache
                    .take_mtp_hidden()
                    .ok_or_else(|| Error::Internal("MTP verify missing hidden state".into()))?;
                {
                    let mut roots = cache.arrays();
                    roots.push(&all_logits);
                    roots.push(&batch_h);
                    crate::eval(&roots)?;
                }

                proposed_total += draft.len();
                let mut step_accepted = 0usize;
                let mut rejected_or_done = false;
                for (i, &d_tok) in draft.iter().enumerate() {
                    let row = all_logits.try_slice(0, i, i + 1)?;
                    let v_tok = sample_step(&row, sampler_state, out.len())?;
                    out.push(v_tok);
                    on_token(v_tok);
                    if v_tok == d_tok {
                        step_accepted += 1;
                    }
                    let hit_stop = stop_ids.contains(&v_tok) || out.len() >= max_new;
                    if hit_stop || v_tok != d_tok {
                        accepted_total += step_accepted;
                        stats.record_step(draft.len(), step_accepted);
                        let keep = base_len + 1 + i;
                        cache.truncate_speculative(keep)?;
                        if i > 0 {
                            let mtp_in = batch_h.try_slice(1, 0, i)?;
                            self.populate_state_only(model, &mtp_in, &draft[..i], mtp_state)?;
                            let roots = mtp_state.arrays();
                            crate::eval(&roots)?;
                        }
                        last_h = batch_h.try_slice(1, i, i + 1)?.try_contiguous()?;
                        crate::eval(&[&last_h])?;
                        tok = v_tok;
                        rejected_or_done = true;
                        break;
                    }
                }
                if !rejected_or_done {
                    accepted_total += step_accepted;
                    stats.record_step(draft.len(), step_accepted);
                    cache.clear_speculative();
                    let n_d = draft.len();
                    let mtp_in = batch_h.try_slice(1, 0, n_d)?;
                    self.populate_state_only(model, &mtp_in, &draft, mtp_state)?;
                    last_h = batch_h.try_slice(1, n_d, n_d + 1)?.try_contiguous()?;
                    {
                        let mut roots = mtp_state.arrays();
                        roots.push(&last_h);
                        crate::eval(&roots)?;
                    }
                    let bonus_row = all_logits.try_slice(0, n_d, n_d + 1)?;
                    tok = sample_step(&bonus_row, sampler_state, out.len())?;
                    out.push(tok);
                    on_token(tok);
                }
            }
            Ok((out, accepted_total, proposed_total))
        })();

        cache.clear_speculative();
        cache.set_mtp_capture(prev_capture);
        let _ = cache.take_mtp_hidden();
        res
    }
}
