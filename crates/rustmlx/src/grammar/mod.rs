//! Generic lazy-activated Grammar PDA engine (GBNF + fail-closed JSON Schema), sign-preserving
//! `Array::try_where` logit masking, and Rank 8 forced-token batched fast-forward
//! (`docs/FP_CONTRACT_GRAMMAR_MASK.md`).

mod bounds;
pub mod cache;
pub mod compose;
mod dfa;
mod dfa_arena;
mod draft_probe;
pub mod gbnf;
pub mod json_schema;
mod keep_mask;
pub mod pda;
mod restart;
mod run;
pub mod vocab_trie;
mod walk;

pub use cache::{
    cached_compile_gbnf, cached_compile_json_object_grammar, cached_compile_json_schema,
    cached_wrap_schema_in_tags,
};
pub use draft_probe::{DraftMaskPlan, GrammarDraftProbe};
pub use gbnf::compile_gbnf;
use keep_mask::*;
pub use json_schema::{compile_json_object_grammar, compile_json_schema};
pub use pda::{AllowedOutcome, ByteSet, ForcedProbe, Grammar, GrammarPdaState, SPARSE_ALLOWED_MAX};
pub use vocab_trie::VocabByteTrie;

use crate::{Array, Dtype, Error, Result};

/// Maximum forced deterministic tokens appended in one Rank 8 batched `model.forward` pass
/// (`docs/FP_CONTRACT_GRAMMAR_MASK.md` §5).
pub const MAX_FORCED_FAST_FORWARD: usize = 32;

/// Lazy-activation mode controlling when a [`GrammarSession`] begins masking logits
/// (`docs/FP_CONTRACT_GRAMMAR_MASK.md` §3).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum GrammarActivation {
    /// Activate as soon as the stream decoder enters the answer channel (i.e. immediately on
    /// non-thinking models, or right after `</think>` / `<channel|>` / `<|end_message|>` closes).
    #[default]
    OnAnswerStart,
    /// Remain dormant in the answer channel until the emitted answer UTF-8 text ends with `trigger`
    /// (e.g. `"<tool_call>\n"` or `"<tool_call>"`), then activate on the immediately following token.
    AfterAnswerTrigger(String),
    /// Like `AfterAnswerTrigger`, for `tool_choice: auto` tool calls (the server arms it on the
    /// format's trigger, `serve::tools::opener`).
    AfterTriggerToken(String),
}

/// Per-request stateful grammar session tracking lazy activation, current PDA state, and
/// reusable `keep_u32` + unified-memory `masked_buf` scratch buffers.
pub struct GrammarSession {
    pda: GrammarPdaState,
    /// The grammar's start state, for [`GrammarSession::restart_after_message`].
    start: Option<GrammarPdaState>,
    /// A forced grammar that has done its job ([`GrammarSession::restart_after_message`]): it
    /// never constrains or arms again.
    released: bool,
    activation: GrammarActivation,
    active: bool,
    gate_open: bool,
    allow_strip_newlines: bool,
    preamble_ids: Vec<u32>,
    keep_buf: Vec<u32>,
    masked_buf: Vec<f32>,
    raw_u16_buf: Vec<u16>,
    sparse_ids: Vec<u32>,
    sparse_pairs: Vec<(u32, f32)>,
    /// Lazy activation is decided outside the session ([`GrammarSession::arm_lazy_from`]), not by
    /// matching the trigger text.
    external_trigger: bool,
}

impl GrammarSession {
    pub fn new(
        grammar: &Grammar,
        activation: GrammarActivation,
        starts_in_answer: bool,
        vocab_size: usize,
    ) -> Result<Self> {
        let pda = grammar.start_state()?;
        let active = starts_in_answer && matches!(activation, GrammarActivation::OnAnswerStart);
        Ok(Self {
            start: grammar.restarts().then(|| pda.clone()),
            released: false,
            pda,
            activation,
            active,
            gate_open: active,
            allow_strip_newlines: false,
            preamble_ids: Vec::new(),
            keep_buf: vec![0u32; vocab_size],
            masked_buf: vec![0.0f32; vocab_size],
            raw_u16_buf: Vec::new(),
            sparse_ids: Vec::with_capacity(256),
            sparse_pairs: Vec::with_capacity(256),
            external_trigger: false,
        })
    }

    /// Leave lazy activation to the caller's call-open detector: the trigger text is no longer
    /// matched, only [`GrammarSession::arm_lazy_from`] arms the grammar.
    pub fn use_external_trigger(&mut self) {
        self.external_trigger = true;
    }

    /// Arm a lazy grammar now, matching `rest` first (the text after a trigger that ended inside
    /// a token). `false`, unchanged, for a forced or already armed grammar, or when `rest` fails.
    pub fn arm_lazy_from(&mut self, rest: &[u8]) -> bool {
        !self.released
            && !self.active
            && !matches!(self.activation, GrammarActivation::OnAnswerStart)
            && self.start_from(rest)
    }

    /// A forced grammar whose answer opened on a token it never saw (a call marker that ended a
    /// thought) continues after `consumed`. `false`, unchanged, when lazy, still gated or failing.
    pub fn start_after_unseen(&mut self, consumed: &[u8]) -> bool {
        !self.released
            && matches!(self.activation, GrammarActivation::OnAnswerStart)
            && self.gate_open
            && self.start_from(consumed)
    }

    fn start_from(&mut self, bytes: &[u8]) -> bool {
        let Ok(Some(pda)) = self.pda.step_bytes(bytes) else { return false };
        self.pda = pda;
        (self.active, self.gate_open, self.allow_strip_newlines) = (true, true, false);
        self.preamble_ids.clear();
        true
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.gate_open
    }

    #[inline]
    pub fn is_accepting(&self) -> bool {
        self.pda.is_accepting()
    }

    /// Notify the session of the stream decoder's current `(in_answer_channel, emitted_answer_text)`
    /// state before sampling the next token (`docs/FP_CONTRACT_GRAMMAR_MASK.md` §3).
    pub fn update_activation(&mut self, in_answer_channel: bool, emitted_answer: &str) {
        self.update_channel_gate(in_answer_channel.then_some((false, Vec::new())), emitted_answer);
    }

    /// Update lazy activation from [`crate::serve::chat::TokenStreamDecoder::answer_preamble_allowlist`].
    pub fn update_channel_gate(&mut self, preamble: Option<(bool, Vec<u32>)>, emitted_answer: &str) {
        if self.released {
            return;
        }
        if self.active {
            self.gate_open = true;
            self.allow_strip_newlines = false;
            self.preamble_ids.clear();
            return;
        }
        match &self.activation {
            GrammarActivation::OnAnswerStart => {
                if let Some((strip_nl, ids)) = preamble {
                    if !strip_nl && ids.is_empty() {
                        self.active = true;
                        self.gate_open = true;
                        self.allow_strip_newlines = false;
                        self.preamble_ids.clear();
                    } else {
                        self.gate_open = true;
                        self.allow_strip_newlines = strip_nl;
                        self.preamble_ids = ids;
                    }
                } else {
                    self.gate_open = false;
                    self.allow_strip_newlines = false;
                    self.preamble_ids.clear();
                }
            }
            GrammarActivation::AfterAnswerTrigger(trig) | GrammarActivation::AfterTriggerToken(trig) => {
                if preamble.is_some() && !self.external_trigger {
                    let trimmed = emitted_answer.trim_end_matches([' ', '\n', '\r', '\t']);
                    if emitted_answer.ends_with(trig.as_str())
                        || trimmed.ends_with(trig.trim_end_matches([' ', '\n', '\r', '\t']))
                    {
                        self.active = true;
                        self.gate_open = true;
                        self.allow_strip_newlines = false;
                        self.preamble_ids.clear();
                    }
                }
            }
        }
    }

    /// Compute the currently allowed token mask when `self.gate_open`:
    /// - Returns `Ok(None)` when dormant (`!self.gate_open`).
    /// - Fails closed (`Err(Error::InvalidArgument)`) if `allowed_count == 0`.
    /// - If `allowed_count == 1`, returns `Ok(Some(MaskStep::Forced(unique_tok)))` without
    ///   zeroing `keep_buf` or allocating a GPU mask tensor!
    /// - Otherwise applies `Array::try_where(&keep_u32, &logits_f32, &neg_inf)` (`0-ULP` sign- and
    ///   NaN-preserving per `docs/FP_CONTRACT_GRAMMAR_MASK.md` §1.2) and returns
    ///   `Ok(Some(MaskStep::Masked(masked_logits)))`.
    pub fn mask_logits(&mut self, logits: &Array, trie: &VocabByteTrie) -> Result<Option<MaskStep>> {
        mask_logits_inner(
            &self.pda,
            self.active,
            self.gate_open,
            self.allow_strip_newlines,
            &self.preamble_ids,
            &mut self.sparse_ids,
            &mut self.keep_buf,
            logits,
            trie,
        )
    }

    /// Zero-GPU unified-memory equivalent of [`GrammarSession::mask_logits`] for `[V]` or `[1, V]`
    /// float `logits` already materialized in unified memory (`0 ULP` bit-identical to
    /// `Array::try_where(&keep_u32, &logits.try_astype(Dtype::F32), &neg_inf)`, preserving `-0.0`,
    /// `+inf`, and exact `f32` / cast-canonicalized `NaN` bit patterns while eliminating the extra
    /// `993 KiB` mask upload and synchronous GPU command-buffer drain on every token).
    pub fn mask_evaluated_row(
        &mut self,
        logits: &Array,
        trie: &VocabByteTrie,
    ) -> Result<HostMaskStep<'_>> {
        let shape = logits.shape();
        let vocab = match shape {
            [v] if *v > 0 => *v,
            [1, v] if *v > 0 => *v,
            _ => {
                return Err(Error::InvalidArgument(format!(
                    "mask_evaluated_row expects [V] or [1, V] logits with V >= 1, got {shape:?}"
                )));
            }
        };
        if !logits.dtype().is_float() {
            return Err(Error::InvalidArgument(format!(
                "mask_evaluated_row expects float logits, got {:?}",
                logits.dtype()
            )));
        }
        match prepare_keep_mask_sparse_or_dense(
            &self.pda,
            self.active,
            self.gate_open,
            self.allow_strip_newlines,
            &self.preamble_ids,
            &mut self.sparse_ids,
            &mut self.keep_buf,
            vocab,
            trie,
        )? {
            KeepMaskOutcome::Dormant => Ok(HostMaskStep::Dormant),
            KeepMaskOutcome::Forced(only_tok) => Ok(HostMaskStep::Forced(only_tok)),
            KeepMaskOutcome::Sparse => {
                logits.read_f32_sparse_into(&self.sparse_ids, &mut self.sparse_pairs)?;
                Ok(HostMaskStep::Sparse(&mut self.sparse_pairs))
            }
            KeepMaskOutcome::Dense => {
                apply_keep_mask_into(
                    logits,
                    &self.keep_buf[..vocab],
                    &mut self.masked_buf,
                    &mut self.raw_u16_buf,
                    vocab,
                )?;
                Ok(HostMaskStep::Masked(&mut self.masked_buf[..vocab]))
            }
        }
    }

    /// Materialize the last `HostMaskStep::Sparse` pairs into `self.masked_buf` (`-inf` everywhere
    /// else) when a sampler filter requires a full `vocab`-length slice, avoiding a full-vocab read.
    pub fn materialize_sparse_into_dense(&mut self, vocab: usize) -> &mut [f32] {
        if self.masked_buf.len() < vocab {
            self.masked_buf.resize(vocab, f32::NEG_INFINITY);
        }
        self.masked_buf[..vocab].fill(f32::NEG_INFINITY);
        for &(id, val) in &self.sparse_pairs {
            if (id as usize) < vocab {
                self.masked_buf[id as usize] = val;
            }
        }
        &mut self.masked_buf[..vocab]
    }

    /// Advance the active PDA state after `sampled` is accepted. No-op while dormant or when
    /// `sampled` was a channel preamble / stripped post-`</think>` newline token.
    pub fn accept_token(&mut self, trie: &VocabByteTrie, sampled: u32) -> Result<()> {
        accept_token_inner(
            &mut self.pda,
            &mut self.active,
            self.gate_open,
            &mut self.allow_strip_newlines,
            &mut self.preamble_ids,
            trie,
            sampled,
        )
    }

    /// Rank 8 Forced-Token Lookahead (`docs/FP_CONTRACT_GRAMMAR_MASK.md` §5):
    /// After `prev_sampled` has already been accepted into `self`, speculatively probe whether the
    /// PDA forces a unique next token `t_0` (and subsequent unique tokens `t_1, ...`), returning up
    /// to `max_tokens` (`<= MAX_FORCED_FAST_FORWARD`) forced tokens WITHOUT mutating `self.pda`
    /// or allocating any mask buffer.
    pub fn peek_forced_run(&self, trie: &VocabByteTrie, max_tokens: usize) -> Result<Vec<u32>> {
        peek_forced_run_inner(&self.pda, self.active, trie, max_tokens)
    }

    /// Create an ephemeral zero-allocation probe for speculative draft generation (clones only the
    /// lightweight PDA state while borrowing `self.keep_buf` in place so drafting never mutates
    /// `self` or allocates a `vocab_size` mask buffer).
    pub fn draft_probe(&mut self) -> GrammarDraftProbe<'_> {
        GrammarDraftProbe {
            pda: self.pda.clone(),
            active: self.active,
            gate_open: self.gate_open,
            allow_strip_newlines: self.allow_strip_newlines,
            preamble_ids: self.preamble_ids.clone(),
            keep_buf: &mut self.keep_buf,
            masked_buf: &mut self.masked_buf,
            raw_u16_buf: &mut self.raw_u16_buf,
            sparse_ids: &mut self.sparse_ids,
            sparse_pairs: &mut self.sparse_pairs,
            last_sparse: false,
        }
    }
}

/// Result of [`GrammarSession::mask_logits`].
pub enum MaskStep {
    /// Only one token ID is grammar-legal (`p(tok) == 1.0` without evaluating `sample_chain`).
    Forced(u32),
    /// Multiple tokens are legal; `Array` holds `where(keep, f32(logits), -inf)`.
    Masked(Array),
}

/// Zero-GPU unified-memory result of [`GrammarSession::mask_evaluated_row`].
pub enum HostMaskStep<'a> {
    /// Grammar session is dormant (`!gate_open`); sample `logits` directly without masking.
    Dormant,
    /// Only one token ID is grammar-legal (`p(tok) == 1.0` without evaluating `sample_chain`).
    Forced(u32),
    /// `2..=SPARSE_ALLOWED_MAX` tokens are legal; sorted `(token_id, f32_logit)` pairs read
    /// directly in O(`K`) without copying or zeroing the full vocabulary.
    Sparse(&'a mut [(u32, f32)]),
    /// More than `SPARSE_ALLOWED_MAX` tokens are legal; full slice holds `where(keep, f32(logits), -inf)`.
    Masked(&'a mut [f32]),
}
