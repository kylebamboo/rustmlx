//! Unified Multi-Token Prediction (MTP) drafting abstraction shared across architectures
//! (Qwen4, DeepSeek2 / GLM-4.7 / GLM-5 MLA, and Glm5Next hybrid KDA+DSA).
//!
//! Verification always runs through the main decoder's sampler chain + committed
//! [`crate::grammar::GrammarSession`], so speculative drafting is strictly `0-ULP` lossless
//! regardless of draft depth `K` or model architecture.

pub(crate) mod cascade;
mod generate;
mod policy;
mod weights;

pub(crate) use weights::{ffn as ffn_arrays, glm5_trunk_arrays, head_arrays, lin as lin_arrays, norm as norm_arrays, proj as proj_arrays, query as query_arrays};

pub use cascade::CascadeMeta;
pub use policy::{DraftPolicy, MTP_REPROBE_INTERVAL, MtpRequestStats, adaptive_single_mtp_k};

use crate::deepseek2::{DEEPSEEK2_MTP_DEFAULT_K, DeepSeek2MtpHead, DeepSeek2MtpState};
use crate::glm5::{GLM5_MTP_DEFAULT_K, Glm5MtpHead, Glm5MtpState};
use crate::grammar::{DraftMaskPlan, GrammarDraftProbe, VocabByteTrie};
use crate::kvcache::{KvCache, KvCacheConfig};
use crate::nn::LlamaModel;
use crate::qwen4::{QWEN4_MTP_DEFAULT_K, Qwen4MtpHead, Qwen4MtpState};
use crate::random::{Key, SamplerChainParams, SamplerState, sample_chain_f32_in_place};
use crate::{Array, Error, Result};

/// Maximum chained MTP draft depth across architectures (`M = K + 1 <= 4` fits `t1_gguf_qmv_m4`).
pub const MTP_MAX_DEFAULT_K: usize = 3;

/// Coupled stochastic sampling context for MTP drafting: when `params.temperature > 0.0`, MTP
/// samples each draft token with the **exact same Philox key** (`Key::new(seed).fold_in(step)`)
/// that the target verifier uses, matching target draws under common random numbers while keeping
/// exact-match verification strictly `0-ULP` lossless.
pub struct DraftSampling<'a> {
    pub params: &'a SamplerChainParams,
    pub state: &'a SamplerState,
    pub seed: u64,
    pub base_step: usize,
}

pub(crate) enum PickedDraft {
    Token(u32),
    DeadEnd,
}

fn sample_draft_row(
    row: &mut [f32],
    ds: &DraftSampling<'_>,
    local_state: &mut SamplerState,
    draft_offset: usize,
) -> Result<u32> {
    let step = ds.base_step.saturating_add(draft_offset);
    let s32 = u32::try_from(step)
        .map_err(|_| Error::Unsupported("more than 2^32 sampled tokens".into()))?;
    let key = Key::new(ds.seed).fold_in(s32);
    sample_chain_f32_in_place(row, ds.params, local_state, key)
}

pub(crate) fn note_forced_token(
    ds: Option<&DraftSampling<'_>>,
    local_state: &mut Option<SamplerState>,
    tok: u32,
) {
    if let (Some(ds), Some(st)) = (ds, local_state.as_mut()) {
        if ds.params.mirostat == 2 {
            st.mirostat_mu = reference::ops::add(
                st.mirostat_mu,
                reference::ops::mul(ds.params.mirostat_eta, ds.params.mirostat_tau),
            );
        }
        st.accept(tok);
    }
}

/// Pick one draft token from `logits` (greedy argmax, grammar-masked argmax/sample, or coupled
/// Philox stochastic sample) while evaluating `state_arrays` and `cur_h` in the same `crate::eval`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pick_draft_token_with_arrays(
    state_arrays: Vec<&Array>,
    cur_h: &Array,
    logits: &Array,
    grammar: &mut Option<(&mut GrammarDraftProbe<'_>, &VocabByteTrie)>,
    sampling: Option<&DraftSampling<'_>>,
    local_state: &mut Option<SamplerState>,
    draft_offset: usize,
) -> Result<PickedDraft> {
    let stochastic = sampling.filter(|s| s.params.temperature > 0.0);
    if let Some((probe, trie)) = grammar.as_mut() {
        let vocab = *logits
            .shape()
            .last()
            .ok_or_else(|| Error::InvalidArgument("MTP draft logits expects >= 1-D".into()))?;
        match probe.prepare_draft_mask(vocab, trie) {
            Ok(DraftMaskPlan::Forced(only_tok)) => {
                let mut roots = state_arrays;
                roots.push(cur_h);
                crate::eval(&roots)?;
                note_forced_token(stochastic, local_state, only_tok);
                return Ok(PickedDraft::Token(only_tok));
            }
            Ok(DraftMaskPlan::Multiple) => {
                let mut roots = state_arrays;
                roots.push(cur_h);
                roots.push(logits);
                crate::eval(&roots)?;
                let tok = if let (Some(ds), Some(st)) = (stochastic, local_state.as_mut()) {
                    let row = probe.masked_row_evaluated(logits)?;
                    let t = sample_draft_row(row, ds, st, draft_offset)?;
                    st.accept(t);
                    t
                } else {
                    probe.masked_argmax_evaluated(logits)?
                };
                return Ok(PickedDraft::Token(tok));
            }
            Ok(DraftMaskPlan::Dormant) => {}
            Err(_) => {
                let mut roots = state_arrays;
                roots.push(cur_h);
                crate::eval(&roots)?;
                return Ok(PickedDraft::DeadEnd);
            }
        }
    }
    if let (Some(ds), Some(st)) = (stochastic, local_state.as_mut()) {
        let step = ds.base_step.saturating_add(draft_offset);
        let s32 = u32::try_from(step)
            .map_err(|_| Error::Unsupported("more than 2^32 sampled tokens".into()))?;
        let key = Key::new(ds.seed).fold_in(s32);
        let v = *logits.shape().last().unwrap_or(&0);
        if ds.params.is_basic()
            && logits.device() == crate::Device::Gpu
            && v > 0
            && v <= kernels::MAX_ROW
        {
            let sp = crate::random::SamplingParams {
                temperature: ds.params.temperature,
                top_k: ds.params.top_k,
                top_p: ds.params.top_p,
            };
            let sampled = crate::random::sample(logits, &sp, key)?;
            let mut roots = state_arrays;
            roots.push(cur_h);
            roots.push(&sampled);
            crate::eval(&roots)?;
            let t = sampled.to_bits()?[0];
            st.accept(t);
            return Ok(PickedDraft::Token(t));
        }
        let mut roots = state_arrays;
        roots.push(cur_h);
        roots.push(logits);
        crate::eval(&roots)?;
        let mut row = logits.to_vec()?;
        let t = sample_draft_row(&mut row, ds, st, draft_offset)?;
        st.accept(t);
        return Ok(PickedDraft::Token(t));
    }
    let arg = logits.try_argmax(-1)?;
    let mut roots = state_arrays;
    roots.push(cur_h);
    roots.push(&arg);
    crate::eval(&roots)?;
    Ok(PickedDraft::Token(arg.to_bits()?[0]))
}

/// Architecture-tagged MTP cache state stored per serving slot, in `RadixPrefixCache`, and on disk.
#[derive(Clone)]
pub enum MtpState {
    Qwen4(Qwen4MtpState),
    DeepSeek2(DeepSeek2MtpState),
    Glm5(Glm5MtpState),
}

impl MtpState {
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Qwen4(s) => s.len(),
            Self::DeepSeek2(s) => s.len(),
            Self::Glm5(s) => s.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn clear(&mut self) {
        match self {
            Self::Qwen4(s) => s.clear(),
            Self::DeepSeek2(s) => s.clear(),
            Self::Glm5(s) => s.clear(),
        }
    }

    pub fn truncate(&mut self, keep: usize) {
        match self {
            Self::Qwen4(s) => s.truncate(keep),
            Self::DeepSeek2(s) => s.truncate(keep),
            Self::Glm5(s) => s.truncate(keep),
        }
    }

    /// Number of sequential MTP blocks (`nextn_predict_layers`).
    pub fn num_blocks(&self) -> usize {
        match self {
            Self::Qwen4(_) => 1,
            Self::DeepSeek2(s) => s.num_blocks(),
            Self::Glm5(s) => s.num_blocks(),
        }
    }

    /// Rows held by each MTP block.
    pub fn block_lens(&self) -> Vec<usize> {
        match self {
            Self::Qwen4(s) => vec![s.len()],
            Self::DeepSeek2(s) => s.block_lens().to_vec(),
            Self::Glm5(s) => s.block_lens().to_vec(),
        }
    }

    /// Whether a rewind dropped the deep blocks' carried hidden rows (only block 0 drafts until
    /// [`Self::rewind_for_rebuild`] and a re-run of the verified tail restore them).
    pub fn needs_rebuild(&self) -> bool {
        match self {
            Self::Qwen4(_) => false,
            Self::DeepSeek2(s) => s.needs_rebuild(),
            Self::Glm5(s) => s.needs_rebuild(),
        }
    }

    /// Cut every block back to `start` rows so the verified tail from position `start` can be
    /// re-populated from fresh main-model hidden states. `false` (state unchanged) when block 0
    /// holds fewer than `start` rows.
    pub fn rewind_for_rebuild(&mut self, start: usize) -> bool {
        match self {
            Self::Qwen4(s) => {
                let ok = s.len() >= start;
                if ok {
                    s.truncate(start);
                }
                ok
            }
            Self::DeepSeek2(s) => s.rewind_for_rebuild(start),
            Self::Glm5(s) => s.rewind_for_rebuild(start),
        }
    }

    pub fn arrays(&self) -> Vec<&Array> {
        match self {
            Self::Qwen4(s) => s.arrays(),
            Self::DeepSeek2(s) => s.arrays(),
            Self::Glm5(s) => s.arrays(),
        }
    }

    /// Bytes of the distinct buffers held by the state and `last_h` not yet in `seen`.
    pub(crate) fn add_unique_bytes(&self, last_h: Option<&Array>, seen: &mut std::collections::HashSet<usize>) -> usize {
        let mut total = 0usize;
        for a in self.arrays().into_iter().chain(last_h) {
            if let Some(s) = a.storage()
                && seen.insert(std::sync::Arc::as_ptr(&s) as usize)
            {
                total = total.saturating_add(s.buffer().len());
            }
        }
        total
    }


    pub(crate) fn section_name(&self) -> &'static str {
        match self {
            Self::Qwen4(_) => "mtp",
            Self::DeepSeek2(_) => "mtp_ds2",
            Self::Glm5(_) => "mtp_glm5",
        }
    }

    pub(crate) fn write_state<W: std::io::Write>(
        &self,
        w: &mut crate::kvcache::persist::StateWriter<W>,
    ) -> Result<()> {
        match self {
            Self::Qwen4(s) => s.write_state(w),
            Self::DeepSeek2(s) => s.write_state(w),
            Self::Glm5(s) => s.write_state(w),
        }
    }

    pub(crate) fn read_state<R: std::io::Read>(
        section: &str,
        config: KvCacheConfig,
        r: &mut crate::kvcache::persist::StateReader<R>,
        device: crate::Device,
    ) -> Result<Self> {
        match section {
            "mtp" => Ok(Self::Qwen4(Qwen4MtpState::read_state(config, r, device)?)),
            "mtp_ds2" => Ok(Self::DeepSeek2(DeepSeek2MtpState::read_state(config, r, device)?)),
            "mtp_glm5" => Ok(Self::Glm5(Glm5MtpState::read_state(config, r, device)?)),
            other => Err(Error::Format(format!("unsupported MTP state section {other:?}"))),
        }
    }

    pub(crate) fn as_qwen4_mut(&mut self) -> Option<&mut Qwen4MtpState> {
        match self {
            Self::Qwen4(s) => Some(s),
            _ => None,
        }
    }
}

/// Borrowed handle to whichever model-specific MTP head is loaded on a [`LlamaModel`].
#[derive(Clone, Copy)]
pub enum MtpHeadRef<'a> {
    Qwen4(&'a Qwen4MtpHead),
    DeepSeek2(&'a DeepSeek2MtpHead),
    Glm5(&'a Glm5MtpHead),
}

impl<'a> MtpHeadRef<'a> {
    pub fn label(self) -> &'static str {
        match self {
            Self::Qwen4(_) => "Qwen4 MTP",
            Self::DeepSeek2(_) => "DeepSeek2 MTP",
            Self::Glm5(_) => "GLM-5 MTP",
        }
    }

    pub fn default_k(self) -> usize {
        match self {
            Self::Qwen4(_) => QWEN4_MTP_DEFAULT_K,
            Self::DeepSeek2(_) => DEEPSEEK2_MTP_DEFAULT_K,
            Self::Glm5(_) => GLM5_MTP_DEFAULT_K,
        }
    }

    pub fn max_k(self) -> usize {
        match self {
            Self::Qwen4(_) => QWEN4_MTP_DEFAULT_K,
            Self::DeepSeek2(h) => h.blocks.len().max(DEEPSEEK2_MTP_DEFAULT_K),
            Self::Glm5(h) => h.blocks.len().max(GLM5_MTP_DEFAULT_K),
        }
    }

    pub fn new_state(self, config: KvCacheConfig) -> MtpState {
        match self {
            Self::Qwen4(_) => MtpState::Qwen4(Qwen4MtpState::new(config)),
            Self::DeepSeek2(h) => MtpState::DeepSeek2(h.new_state(config)),
            Self::Glm5(h) => MtpState::Glm5(h.new_state(config)),
        }
    }

    pub fn as_qwen4(self) -> Option<&'a Qwen4MtpHead> {
        match self {
            Self::Qwen4(h) => Some(h),
            _ => None,
        }
    }

    pub fn advance_prefill_chunk(
        self,
        model: &LlamaModel,
        prev_last_h: Option<&Array>,
        chunk_h: &Array,
        chunk_tokens: &[u32],
        state: &mut MtpState,
    ) -> Result<Array> {
        match (self, state) {
            (Self::Qwen4(h), MtpState::Qwen4(s)) => {
                h.advance_prefill_chunk(model, prev_last_h, chunk_h, chunk_tokens, s)
            }
            (Self::DeepSeek2(h), MtpState::DeepSeek2(s)) => {
                h.advance_prefill_chunk(model, prev_last_h, chunk_h, chunk_tokens, s)
            }
            (Self::Glm5(h), MtpState::Glm5(s)) => {
                h.advance_prefill_chunk(model, prev_last_h, chunk_h, chunk_tokens, s)
            }
            _ => Err(Error::Internal("MtpHeadRef / MtpState architecture mismatch".into())),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn propose_draft_with_grammar(
        self,
        model: &LlamaModel,
        prev_h: &Array,
        verified_tok: u32,
        state: &mut MtpState,
        stop_ids: &[u32],
        max_draft: usize,
        grammar: Option<(&mut GrammarDraftProbe<'_>, &VocabByteTrie)>,
    ) -> Result<Vec<u32>> {
        self.propose_draft_with_sampling(
            model,
            prev_h,
            verified_tok,
            state,
            stop_ids,
            max_draft,
            grammar,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn propose_draft_with_sampling(
        self,
        model: &LlamaModel,
        prev_h: &Array,
        verified_tok: u32,
        state: &mut MtpState,
        stop_ids: &[u32],
        max_draft: usize,
        grammar: Option<(&mut GrammarDraftProbe<'_>, &VocabByteTrie)>,
        sampling: Option<&DraftSampling<'_>>,
    ) -> Result<Vec<u32>> {
        match (self, state) {
            (Self::Qwen4(h), MtpState::Qwen4(s)) => h.propose_draft_with_sampling(
                model,
                prev_h,
                verified_tok,
                s,
                stop_ids,
                max_draft,
                grammar,
                sampling,
            ),
            (Self::DeepSeek2(h), MtpState::DeepSeek2(s)) => h.propose_draft_with_sampling(
                model,
                prev_h,
                verified_tok,
                s,
                stop_ids,
                max_draft,
                grammar,
                sampling,
            ),
            (Self::Glm5(h), MtpState::Glm5(s)) => h.propose_draft_with_sampling(
                model,
                prev_h,
                verified_tok,
                s,
                stop_ids,
                max_draft,
                grammar,
                sampling,
            ),
            _ => Err(Error::Internal("MtpHeadRef / MtpState architecture mismatch".into())),
        }
    }

    pub fn populate_state_only(
        self,
        model: &LlamaModel,
        h_seq: &Array,
        next_tokens: &[u32],
        state: &mut MtpState,
    ) -> Result<()> {
        match (self, state) {
            (Self::Qwen4(h), MtpState::Qwen4(s)) => {
                h.populate_state_only(model, h_seq, next_tokens, s)
            }
            (Self::DeepSeek2(h), MtpState::DeepSeek2(s)) => {
                h.populate_state_only(model, h_seq, next_tokens, s)
            }
            (Self::Glm5(h), MtpState::Glm5(s)) => {
                h.populate_state_only(model, h_seq, next_tokens, s)
            }
            _ => Err(Error::Internal("MtpHeadRef / MtpState architecture mismatch".into())),
        }
    }

    /// Unified `0-ULP` lossless MTP speculative generation loop for any supported MTP head.
    ///
    /// Returns `(generated_tokens, accepted_draft_tokens, proposed_draft_tokens)`.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_sampler_in(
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
        match (self, mtp_state) {
            (Self::Qwen4(h), MtpState::Qwen4(s)) => h.generate_with_sampler_in(
                model,
                cache,
                s,
                prompt,
                max_new,
                stop_ids,
                params,
                sampler_state,
                seed_key,
                draft_k,
                on_token,
            ),
            (head, state) => head.generate_generic_with_sampler_in(
                model,
                cache,
                state,
                prompt,
                max_new,
                stop_ids,
                params,
                sampler_state,
                seed_key,
                draft_k,
                on_token,
            ),
        }
    }
}

/// Shared prefill-chunk advance: with `prev_last_h` (the hidden at the position before the chunk)
/// every chunk position is populated; without it (first chunk) the first position has no
/// predecessor and the chunk's own first `T - 1` hidden rows are used. Returns the last hidden row.
pub(crate) fn advance_prefill_with(
    prev_last_h: Option<&Array>,
    chunk_h: &Array,
    chunk_tokens: &[u32],
    mut populate: impl FnMut(&Array, &[u32]) -> Result<()>,
) -> Result<Array> {
    let (b, t) = match chunk_h.shape() {
        &[b, t, _] | &[b, t, _, _] => (b, t),
        other => {
            return Err(Error::InvalidArgument(format!("MTP prefill chunk: unexpected hidden shape {other:?}")));
        }
    };
    if b != 1 || t == 0 || chunk_tokens.len() != t {
        return Err(Error::InvalidArgument(format!(
            "MTP prefill chunk mismatch: b={b}, t={t}, tokens={}",
            chunk_tokens.len()
        )));
    }
    match prev_last_h {
        None if t > 1 => populate(&chunk_h.try_slice(1, 0, t - 1)?, &chunk_tokens[1..])?,
        None => {}
        Some(prev) if t == 1 => populate(prev, chunk_tokens)?,
        Some(prev) => populate(&Array::try_concatenate(&[prev, &chunk_h.try_slice(1, 0, t - 1)?], 1)?, chunk_tokens)?,
    }
    chunk_h.try_slice(1, t - 1, t)?.try_contiguous()
}

impl LlamaModel {
    /// Borrowed handle to this model's Multi-Token Prediction (MTP) head, if loaded.
    pub fn mtp_head(&self) -> Option<MtpHeadRef<'_>> {
        if let Some(h) = self.qwen4.as_deref().and_then(|q| q.mtp.as_deref()) {
            return Some(MtpHeadRef::Qwen4(h));
        }
        if let Some(h) = self.deepseek2.as_deref().and_then(|d| d.mtp.as_deref()) {
            return Some(MtpHeadRef::DeepSeek2(h));
        }
        if let Some(h) = self.glm5.as_deref().and_then(|g| g.mtp.as_deref()) {
            return Some(MtpHeadRef::Glm5(h));
        }
        None
    }
}
