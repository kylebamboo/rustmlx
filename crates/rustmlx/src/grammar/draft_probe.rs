//! Grammar-masked draft probe for speculative MTP drafting.

use super::*;

/// Ephemeral zero-allocation fork of a [`GrammarSession`] used during speculative MTP drafting.
pub struct GrammarDraftProbe<'a> {
    pub(super) pda: GrammarPdaState,
    pub(super) active: bool,
    pub(super) gate_open: bool,
    pub(super) allow_strip_newlines: bool,
    pub(super) preamble_ids: Vec<u32>,
    pub(super) keep_buf: &'a mut Vec<u32>,
    pub(super) masked_buf: &'a mut Vec<f32>,
    pub(super) raw_u16_buf: &'a mut Vec<u16>,
    pub(super) sparse_ids: &'a mut Vec<u32>,
    pub(super) sparse_pairs: &'a mut Vec<(u32, f32)>,
    pub(super) last_sparse: bool,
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
            // Start from the first allowed id (not 0): with every allowed logit `-inf` the strict
            // `>` below never fires, and the result must still be a token the grammar accepts.
            let Some(&(mut best_id, _)) = self.sparse_pairs.first() else {
                return Err(Error::Internal("grammar draft mask allows no token".into()));
            };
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
        let vocab = row.len();
        let best = reference::reduce::argmax_row_f32(row);
        if self.is_token_allowed(best) {
            return Ok(best);
        }
        // Every allowed logit is `-inf` (argmax of an all-`-inf` row is id 0): take the first
        // allowed id instead, so the draft never proposes a token the grammar rejects.
        self.keep_buf[..vocab]
            .iter()
            .position(|&k| k != 0)
            .map(|i| i as u32)
            .ok_or_else(|| Error::Internal("grammar draft mask allows no token".into()))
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
