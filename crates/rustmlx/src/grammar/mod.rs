//! Generic lazy-activated Grammar PDA engine (GBNF + fail-closed JSON Schema), sign-preserving
//! `Array::try_where` logit masking, and Rank 8 forced-token batched fast-forward
//! (`docs/FP_CONTRACT_GRAMMAR_MASK.md`).

mod bounds;
pub mod cache;
mod dfa;
mod dfa_arena;
pub mod gbnf;
pub mod json_schema;
pub mod pda;
pub mod vocab_trie;

pub use cache::{
    cached_compile_gbnf, cached_compile_json_object_grammar, cached_compile_json_schema,
    cached_wrap_schema_in_tags,
};
pub use gbnf::compile_gbnf;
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
}

/// Per-request stateful grammar session tracking lazy activation, current PDA state, and
/// reusable `keep_u32` + unified-memory `masked_buf` scratch buffers.
pub struct GrammarSession {
    pda: GrammarPdaState,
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
        })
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
            GrammarActivation::AfterAnswerTrigger(trig) => {
                if preamble.is_some() {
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

/// Ephemeral zero-allocation fork of a [`GrammarSession`] used during speculative MTP drafting.
pub struct GrammarDraftProbe<'a> {
    pda: GrammarPdaState,
    active: bool,
    gate_open: bool,
    allow_strip_newlines: bool,
    preamble_ids: Vec<u32>,
    keep_buf: &'a mut Vec<u32>,
    masked_buf: &'a mut Vec<f32>,
    raw_u16_buf: &'a mut Vec<u16>,
    sparse_ids: &'a mut Vec<u32>,
    sparse_pairs: &'a mut Vec<(u32, f32)>,
    last_sparse: bool,
}

/// Pre-evaluation outcome of [`GrammarDraftProbe::prepare_draft_mask`].
pub enum DraftMaskPlan {
    /// Grammar is dormant; evaluate `logits.try_argmax(-1)` directly in the draft CB.
    Dormant,
    /// Exactly one token is legal; skip evaluating `lm_head` `logits` entirely.
    Forced(u32),
    /// Multiple tokens are legal (`keep_buf` populated); evaluate `logits` in the draft CB and
    /// call [`GrammarDraftProbe::masked_argmax_evaluated`] in unified memory.
    Multiple,
}

impl GrammarDraftProbe<'_> {
    #[inline]
    pub fn is_active(&self) -> bool {
        self.gate_open
    }

    pub fn mask_logits(&mut self, logits: &Array, trie: &VocabByteTrie) -> Result<Option<MaskStep>> {
        mask_logits_inner(
            &self.pda,
            self.active,
            self.gate_open,
            self.allow_strip_newlines,
            &self.preamble_ids,
            self.sparse_ids,
            self.keep_buf,
            logits,
            trie,
        )
    }

    pub fn prepare_draft_mask(&mut self, vocab: usize, trie: &VocabByteTrie) -> Result<DraftMaskPlan> {
        self.last_sparse = false;
        match prepare_keep_mask_sparse_or_dense(
            &self.pda,
            self.active,
            self.gate_open,
            self.allow_strip_newlines,
            &self.preamble_ids,
            self.sparse_ids,
            self.keep_buf,
            vocab,
            trie,
        )? {
            KeepMaskOutcome::Dormant => Ok(DraftMaskPlan::Dormant),
            KeepMaskOutcome::Forced(tok) => Ok(DraftMaskPlan::Forced(tok)),
            KeepMaskOutcome::Sparse => {
                self.last_sparse = true;
                Ok(DraftMaskPlan::Multiple)
            }
            KeepMaskOutcome::Dense => Ok(DraftMaskPlan::Multiple),
        }
    }

    /// Materialize `where(keep_buf, f32(logits), -inf)` into `self.masked_buf` and return a
    /// mutable slice for zero-allocation in-place sampling.
    pub fn masked_row_evaluated(&mut self, logits: &Array) -> Result<&mut [f32]> {
        let shape = logits.shape();
        let vocab = match shape {
            [v] | [1, v] if *v > 0 => *v,
            _ => {
                return Err(Error::InvalidArgument(format!(
                    "masked_row_evaluated expects [V] or [1, V] logits with V >= 1, got {shape:?}"
                )));
            }
        };
        if !logits.dtype().is_float() {
            return Err(Error::InvalidArgument(format!(
                "masked_row_evaluated expects float logits, got {:?}",
                logits.dtype()
            )));
        }
        if self.last_sparse {
            logits.read_f32_sparse_into(self.sparse_ids, self.sparse_pairs)?;
            if self.masked_buf.len() < vocab {
                self.masked_buf.resize(vocab, f32::NEG_INFINITY);
            }
            self.masked_buf[..vocab].fill(f32::NEG_INFINITY);
            for &(id, val) in self.sparse_pairs.iter() {
                if (id as usize) < vocab {
                    self.masked_buf[id as usize] = val;
                }
            }
            return Ok(&mut self.masked_buf[..vocab]);
        }
        if self.keep_buf.len() < vocab {
            return Err(Error::InvalidArgument(format!(
                "masked_row_evaluated keep_buf len {} < vocab {vocab}",
                self.keep_buf.len()
            )));
        }
        apply_keep_mask_into(
            logits,
            &self.keep_buf[..vocab],
            self.masked_buf,
            self.raw_u16_buf,
            vocab,
        )?;
        Ok(&mut self.masked_buf[..vocab])
    }

    /// True if `tok` is permitted by the last `DraftMaskPlan::Multiple` prepared by
    /// `prepare_draft_mask` (`O(1)` for dense masks; tiny linear scan for sparse masks).
    pub(crate) fn is_token_allowed(&self, tok: u32) -> bool {
        if self.last_sparse {
            self.sparse_ids.contains(&tok)
        } else {
            self.keep_buf.get(tok as usize).is_some_and(|&k| k != 0)
        }
    }

    /// Compute `argmax(where(keep_buf, f32(logits), -inf))` (`0 ULP` identical to GPU `try_where`
    /// and `try_argmax(-1)`) directly on already-evaluated `logits` in unified memory, using the
    /// O(`K`) sparse reader when `prepare_draft_mask` produced a sparse allowed set.
    pub fn masked_argmax_evaluated(&mut self, logits: &Array) -> Result<u32> {
        if self.last_sparse {
            logits.read_f32_sparse_into(self.sparse_ids, self.sparse_pairs)?;
            let mut best_id = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for &(id, raw) in self.sparse_pairs.iter() {
                let v = reference::fp::flush(raw);
                if v.is_nan() {
                    return Ok(id);
                }
                if v > best_val {
                    best_val = v;
                    best_id = id;
                }
            }
            return Ok(best_id);
        }
        let row = self.masked_row_evaluated(logits)?;
        Ok(reference::reduce::argmax_row_f32(row))
    }

    pub fn accept_token(&mut self, trie: &VocabByteTrie, sampled: u32) -> Result<()> {
        let was_strip = self.allow_strip_newlines;
        accept_token_inner(
            &mut self.pda,
            &mut self.active,
            self.gate_open,
            &mut self.allow_strip_newlines,
            &mut self.preamble_ids,
            trie,
            sampled,
        )?;
        // A single stripped post-`</think>` newline transition consumes the leading newline strip.
        if was_strip && !self.active {
            self.allow_strip_newlines = false;
        }
        Ok(())
    }

    pub fn peek_forced_run(&self, trie: &VocabByteTrie, max_tokens: usize) -> Result<Vec<u32>> {
        peek_forced_run_inner(&self.pda, self.active, trie, max_tokens)
    }
}

enum KeepMaskOutcome {
    Dormant,
    Forced(u32),
    Sparse,
    Dense,
}

#[allow(clippy::too_many_arguments)]
fn prepare_keep_mask_sparse_or_dense(
    pda: &GrammarPdaState,
    active: bool,
    gate_open: bool,
    allow_strip_newlines: bool,
    preamble_ids: &[u32],
    sparse_ids: &mut Vec<u32>,
    keep_buf: &mut Vec<u32>,
    vocab: usize,
    trie: &VocabByteTrie,
) -> Result<KeepMaskOutcome> {
    if !gate_open {
        return Ok(KeepMaskOutcome::Dormant);
    }
    let outcome = pda.fill_allowed_sparse_or_mask(trie, vocab, sparse_ids, keep_buf)?;
    if matches!(outcome, AllowedOutcome::DeadEnd) {
        return Err(Error::InvalidArgument(
            "grammar PDA reached dead-end state with 0 allowed vocabulary tokens".into(),
        ));
    }
    if !active {
        let mut extras = Vec::new();
        for &pid in preamble_ids {
            if (pid as usize) < vocab {
                extras.push(pid);
            }
        }
        if allow_strip_newlines {
            let mut cur = 0u32;
            for _ in 0..2 {
                let edges = trie.edges_of(cur);
                let Ok(pos) = edges.binary_search_by_key(&b'\n', |e| e.byte) else {
                    break;
                };
                cur = edges[pos].child;
                for &tid in trie.tokens_at(cur) {
                    if (tid as usize) < vocab {
                        extras.push(tid);
                    }
                }
            }
        }
        if !extras.is_empty() {
            match outcome {
                AllowedOutcome::Forced(tok) => {
                    sparse_ids.clear();
                    sparse_ids.push(tok);
                    sparse_ids.extend_from_slice(&extras);
                    sparse_ids.sort_unstable();
                    sparse_ids.dedup();
                    return Ok(if sparse_ids.len() == 1 {
                        KeepMaskOutcome::Forced(sparse_ids[0])
                    } else {
                        KeepMaskOutcome::Sparse
                    });
                }
                AllowedOutcome::Sparse => {
                    sparse_ids.extend_from_slice(&extras);
                    sparse_ids.sort_unstable();
                    sparse_ids.dedup();
                    return Ok(if sparse_ids.len() == 1 {
                        KeepMaskOutcome::Forced(sparse_ids[0])
                    } else {
                        KeepMaskOutcome::Sparse
                    });
                }
                AllowedOutcome::Dense => {
                    for id in extras {
                        keep_buf[id as usize] = 1;
                    }
                    return Ok(KeepMaskOutcome::Dense);
                }
                AllowedOutcome::DeadEnd => {}
            }
        }
    }
    Ok(match outcome {
        AllowedOutcome::DeadEnd => unreachable!(),
        AllowedOutcome::Forced(tok) => KeepMaskOutcome::Forced(tok),
        AllowedOutcome::Sparse => KeepMaskOutcome::Sparse,
        AllowedOutcome::Dense => KeepMaskOutcome::Dense,
    })
}

fn apply_keep_mask_into(
    logits: &Array,
    keep: &[u32],
    out: &mut Vec<f32>,
    raw_u16: &mut Vec<u16>,
    vocab: usize,
) -> Result<()> {
    logits.read_f32_with_scratch(out, raw_u16)?;
    if out.len() != vocab {
        return Err(Error::Internal(format!(
            "grammar mask read {} elements for vocab={vocab}",
            out.len()
        )));
    }
    let canon_nan = logits.dtype() != Dtype::F32;
    for (val, &k) in out[..vocab].iter_mut().zip(keep.iter()) {
        if k == 0 {
            *val = f32::NEG_INFINITY;
        } else if canon_nan && val.is_nan() {
            *val = f32::from_bits(Dtype::F32.store(*val));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn mask_logits_inner(
    pda: &GrammarPdaState,
    active: bool,
    gate_open: bool,
    allow_strip_newlines: bool,
    preamble_ids: &[u32],
    sparse_ids: &mut Vec<u32>,
    keep_buf: &mut Vec<u32>,
    logits: &Array,
    trie: &VocabByteTrie,
) -> Result<Option<MaskStep>> {
    let vocab = *logits
        .shape()
        .last()
        .ok_or_else(|| Error::InvalidArgument("grammar mask_logits expects >= 1-D logits".into()))?;
    match prepare_keep_mask_sparse_or_dense(
        pda,
        active,
        gate_open,
        allow_strip_newlines,
        preamble_ids,
        sparse_ids,
        keep_buf,
        vocab,
        trie,
    )? {
        KeepMaskOutcome::Dormant => Ok(None),
        KeepMaskOutcome::Forced(only_tok) => Ok(Some(MaskStep::Forced(only_tok))),
        outcome @ (KeepMaskOutcome::Sparse | KeepMaskOutcome::Dense) => {
            if matches!(outcome, KeepMaskOutcome::Sparse) {
                if keep_buf.len() != vocab {
                    keep_buf.resize(vocab, 0);
                }
                keep_buf[..vocab].fill(0);
                for &id in sparse_ids.iter() {
                    if (id as usize) < vocab {
                        keep_buf[id as usize] = 1;
                    }
                }
            }
            let dev = logits.device();
            let l32 = logits.try_astype(Dtype::F32)?;
            let keep_arr = Array::from_indices(&keep_buf[..vocab], &[vocab], dev)?
                .try_reshape(l32.shape())?;
            let neg_inf = Array::scalar(f32::NEG_INFINITY, dev)?.try_broadcast_to(l32.shape())?;
            let masked = Array::try_where(&keep_arr, &l32, &neg_inf)?;
            Ok(Some(MaskStep::Masked(masked)))
        }
    }
}

fn accept_token_inner(
    pda: &mut GrammarPdaState,
    active: &mut bool,
    gate_open: bool,
    allow_strip_newlines: &mut bool,
    preamble_ids: &mut Vec<u32>,
    trie: &VocabByteTrie,
    sampled: u32,
) -> Result<()> {
    if !gate_open {
        return Ok(());
    }
    if !*active {
        let is_stripped_nl = *allow_strip_newlines && {
            let b = trie.bytes_of_token(sampled);
            !b.is_empty() && b.iter().all(|&c| c == b'\n')
        };
        if preamble_ids.contains(&sampled) || is_stripped_nl {
            return Ok(());
        }
        *active = true;
        *allow_strip_newlines = false;
        preamble_ids.clear();
    }
    let Some(next) = pda.step_token(trie, sampled)? else {
        return Err(Error::InvalidArgument(format!(
            "accepted token {sampled} violated active grammar PDA"
        )));
    };
    *pda = next;
    Ok(())
}

fn peek_forced_run_inner(
    pda: &GrammarPdaState,
    active: bool,
    trie: &VocabByteTrie,
    max_tokens: usize,
) -> Result<Vec<u32>> {
    if !active || max_tokens == 0 {
        return Ok(Vec::new());
    }
    let limit = max_tokens.min(MAX_FORCED_FAST_FORWARD);
    let mut probe = pda.clone();
    let mut run = Vec::new();
    for _ in 0..limit {
        let ForcedProbe::Forced(tok_id) = probe.probe_forced_token(trie, trie.vocab_size)? else {
            break;
        };
        if trie.stop_ids.contains(&tok_id) {
            break;
        }
        let Some(next_probe) = probe.step_token(trie, tok_id)? else {
            break;
        };
        run.push(tok_id);
        probe = next_probe;
    }
    Ok(run)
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
