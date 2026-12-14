//! Generic lazy-activated Grammar PDA engine (GBNF + fail-closed JSON Schema), sign-preserving
//! `Array::try_where` logit masking, and Rank 8 forced-token batched fast-forward
//! (`docs/FP_CONTRACT_GRAMMAR_MASK.md`).

mod dfa;
mod dfa_arena;
pub mod gbnf;
pub mod json_schema;
pub mod pda;
pub mod vocab_trie;

pub use gbnf::compile_gbnf;
pub use json_schema::{compile_json_object_grammar, compile_json_schema};
pub use pda::{ByteSet, ForcedProbe, Grammar, GrammarPdaState};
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
/// reusable `keep_u32` mask buffer.
pub struct GrammarSession {
    pda: GrammarPdaState,
    activation: GrammarActivation,
    active: bool,
    gate_open: bool,
    allow_strip_newlines: bool,
    preamble_ids: Vec<u32>,
    keep_buf: Vec<u32>,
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
        if !self.gate_open {
            return Ok(None);
        }
        let vocab = *logits
            .shape()
            .last()
            .ok_or_else(|| Error::InvalidArgument("grammar mask_logits expects >= 1-D logits".into()))?;
        if self.active {
            match self.pda.probe_forced_token(trie, vocab)? {
                ForcedProbe::DeadEnd => {
                    return Err(Error::InvalidArgument(
                        "grammar PDA reached dead-end state with 0 allowed vocabulary tokens".into(),
                    ));
                }
                ForcedProbe::Forced(only_tok) => {
                    return Ok(Some(MaskStep::Forced(only_tok)));
                }
                ForcedProbe::Multiple => {}
            }
        }
        if self.keep_buf.len() != vocab {
            self.keep_buf.resize(vocab, 0);
        }
        let (mut count, mut single) = self.pda.fill_allowed_mask(trie, &mut self.keep_buf[..vocab])?;
        if count == 0 {
            return Err(Error::InvalidArgument(
                "grammar PDA reached dead-end state with 0 allowed vocabulary tokens".into(),
            ));
        }
        if !self.active {
            for &pid in &self.preamble_ids {
                let idx = pid as usize;
                if idx < vocab && self.keep_buf[idx] == 0 {
                    self.keep_buf[idx] = 1;
                    count += 1;
                    single = None;
                }
            }
            if self.allow_strip_newlines {
                let mut cur = 0u32;
                for _ in 0..2 {
                    let edges = trie.edges_of(cur);
                    let Ok(pos) = edges.binary_search_by_key(&b'\n', |e| e.byte) else {
                        break;
                    };
                    cur = edges[pos].child;
                    for &tid in trie.tokens_at(cur) {
                        let idx = tid as usize;
                        if idx < vocab && self.keep_buf[idx] == 0 {
                            self.keep_buf[idx] = 1;
                            count += 1;
                            single = None;
                        }
                    }
                }
            }
            let _ = count;
        }
        if let Some(only_tok) = single {
            return Ok(Some(MaskStep::Forced(only_tok)));
        }
        let dev = logits.device();
        let l32 = logits.try_astype(Dtype::F32)?;
        let keep_arr = Array::from_indices(&self.keep_buf[..vocab], &[vocab], dev)?
            .try_reshape(l32.shape())?;
        let neg_inf = Array::scalar(f32::NEG_INFINITY, dev)?.try_broadcast_to(l32.shape())?;
        let masked = Array::try_where(&keep_arr, &l32, &neg_inf)?;
        Ok(Some(MaskStep::Masked(masked)))
    }

    /// Advance the active PDA state after `sampled` is accepted. No-op while dormant or when
    /// `sampled` was a channel preamble / stripped post-`</think>` newline token.
    pub fn accept_token(&mut self, trie: &VocabByteTrie, sampled: u32) -> Result<()> {
        if !self.gate_open {
            return Ok(());
        }
        if !self.active {
            let is_stripped_nl = self.allow_strip_newlines && {
                let b = trie.bytes_of_token(sampled);
                !b.is_empty() && b.iter().all(|&c| c == b'\n')
            };
            if self.preamble_ids.contains(&sampled) || is_stripped_nl {
                return Ok(());
            }
            self.active = true;
            self.allow_strip_newlines = false;
            self.preamble_ids.clear();
        }
        let Some(next) = self.pda.step_token(trie, sampled)? else {
            return Err(Error::InvalidArgument(format!(
                "accepted token {sampled} violated active grammar PDA"
            )));
        };
        self.pda = next;
        Ok(())
    }

    /// Rank 8 Forced-Token Lookahead (`docs/FP_CONTRACT_GRAMMAR_MASK.md` §5):
    /// After `prev_sampled` has already been accepted into `self`, speculatively probe whether the
    /// PDA forces a unique next token `t_0` (and subsequent unique tokens `t_1, ...`), returning up
    /// to `max_tokens` (`<= MAX_FORCED_FAST_FORWARD`) forced tokens WITHOUT mutating `self.pda`
    /// or allocating any mask buffer.
    pub fn peek_forced_run(&self, trie: &VocabByteTrie, max_tokens: usize) -> Result<Vec<u32>> {
        if !self.active || max_tokens == 0 {
            return Ok(Vec::new());
        }
        let limit = max_tokens.min(MAX_FORCED_FAST_FORWARD);
        let mut probe = self.pda.clone();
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
}

/// Result of [`GrammarSession::mask_logits`].
pub enum MaskStep {
    /// Only one token ID is grammar-legal (`p(tok) == 1.0` without evaluating `sample_chain`).
    Forced(u32),
    /// Multiple tokens are legal; `Array` holds `where(keep, f32(logits), -inf)`.
    Masked(Array),
}
