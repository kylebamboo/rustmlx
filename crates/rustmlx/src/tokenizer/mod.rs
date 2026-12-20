//! Byte-level BPE tokenizer reading Hugging Face `tokenizer.json`.
//!
//! Supported (anything else is refused at load time, never approximated):
//! - model `BPE` (no dropout, no byte fallback, no subword prefix/suffix), optional
//!   `ignore_merges`; merges as `"a b"` strings or `["a", "b"]` pairs;
//! - normalizer: none or `NFC` (UAX #15 canonical decomposition, canonical combining-class
//!   ordering, and starter composition in `nfc.rs`, with a zero-allocation fast path when no
//!   `unicode_tables::NFC_UNSTABLE` code points are present);
//! - pre-tokenizer: optionally `Split` with exactly the Qwen2/3 or Llama-3 pattern
//!   (Isolated, not inverted), then `ByteLevel` (per piece: optional prefix space, then the
//!   GPT-2 pattern if `use_regex`, which defaults to true as in HF). The patterns are
//!   implemented by hand-written scanners with leftmost-first alternation, matching
//!   Oniguruma's semantics. The prefix space follows `tokenizers`: a space is prepended to
//!   every non-empty piece that does not start with U+0020 (so a leading newline or tab gets
//!   one), using the tokenizer.json flag as written. transformers' `AutoTokenizer` may
//!   override a top-level ByteLevel's flag from `tokenizer_config.json`; this type does not
//!   (`hf_to_gguf` applies that override only where it mimics the converter);
//! - added tokens (matched in the raw text, leftmost-longest) without lstrip/rstrip/
//!   single_word; post-processor none, `ByteLevel`, one `TemplateProcessing` (single
//!   sequence), or a `Sequence` of those; decoder `ByteLevel` (HF's per-token rule).
//! - duplicate merges and token ids >= 2^24 are refused.
//!
//! Character classes: `\p{L}`, `\p{N}` and `\s` exactly as HF's bundled Oniguruma matches
//! them (its Unicode version lags), measured from HF itself by
//! `scripts/gen_unicode_tables.py` ([`HF_TOKENIZERS_VERSION`]).
//!
//! GGUF files ([`Tokenizer::from_gguf`]) are tokenized as the GGUF reference does, which differs
//! from HF in its character tables, contraction case folding, special-token splitting
//! and normalisation (none); see the `gguf` submodule.

mod gguf;
pub mod jinja;
mod gguf_ref_case_tables;
mod gguf_ref_tables;
mod load;
mod nfc;
mod nfc_tables;
mod pretokenize;
mod spm_bpe;
mod unicode_tables;
mod unigram;
pub(crate) use unigram::decode_base64;
mod unigram_gguf;
mod wordpiece;
mod wordpiece_load;
mod wordpiece_tables;

use crate::{Error, Result};
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

pub(super) fn next_tokenizer_id() -> u64 {
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

pub use gguf_ref_tables::GGUF_REF_VERSION;
pub use nfc::normalize_nfc;
pub use unicode_tables::HF_TOKENIZERS_VERSION;

use pretokenize::{Classes, Pattern, byte_chars, split};

/// Largest token id accepted (bounds the id table; real vocabularies are < 2^18).
const MAX_VOCAB: usize = 1 << 24;

#[derive(Clone, Debug)]
struct AddedToken {
    content: String,
    /// Content matched after normalization (`normalized: true` in `tokenizer.json`).
    match_content: String,
    id: u32,
    normalized: bool,
    /// Strip trailing whitespace immediately before this token when matched (`lstrip` in HF).
    lstrip: bool,
    /// Strip leading whitespace immediately after this token when matched (`rstrip` in HF).
    rstrip: bool,
    /// Split out even without `parse_special` (the GGUF reference's user-defined tokens; unused for
    /// tokenizer.json, where `parse_special = false` is not supported).
    user_defined: bool,
}

/// Chat-template and special-token strings extracted from GGUF metadata or HF checkpoint files.
#[derive(Clone, Debug, Default)]
pub struct ChatTemplateMeta {
    pub chat_template: Option<String>,
    pub named_templates: Vec<(String, String)>,
    pub bos_token: Option<String>,
    pub eos_token: Option<String>,
    pub unk_token: Option<String>,
    pub sep_token: Option<String>,
    pub pad_token: Option<String>,
}

/// A loaded tokenizer. Immutable; `encode`/`decode` take `&self`.
pub struct Tokenizer {
    instance_id: u64,
    vocab: HashMap<String, u32>,
    /// id -> token string (model tokens in byte-level form; added tokens verbatim).
    id_to_token: Vec<Option<String>>,
    /// (left id, right id) -> (rank, merged id)
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// byte -> id of its single-character byte-level token
    byte_ids: [Option<u32>; 256],
    ignore_merges: bool,
    nfc: bool,
    /// `Split` pattern (Qwen / Llama 3), if any, applied first.
    split: Option<Pattern>,
    classes: Classes,
    /// GGUF reference special-token splitting: indices into `added`, each token's every
    /// occurrence split out in this order (longest first). `None`: HF's leftmost-longest.
    special_order: Option<Vec<usize>>,
    /// Ids decoded as their raw text, never through the byte map (the GGUF reference's control and
    /// user-defined tokens).
    verbatim_ids: std::collections::HashSet<u32>,
    /// ByteLevel `add_prefix_space`: a space before every piece not starting with one.
    add_prefix_space: bool,
    /// ByteLevel `use_regex`: the GPT-2 pattern applied to every piece.
    byte_level_regex: bool,
    added: Vec<AddedToken>,
    /// first byte of raw `content` -> indices into `added`, longest content first (`token_to_id`)
    added_by_first: HashMap<u8, Vec<usize>>,
    /// first byte -> `normalized: false` indices into `added` (matched on raw text before NFC)
    raw_added_by_first: HashMap<u8, Vec<usize>>,
    /// first byte -> `normalized: true` indices into `added` (matched on normalized text after NFC)
    norm_added_by_first: HashMap<u8, Vec<usize>>,
    special_ids: std::collections::HashSet<u32>,
    /// Ids that decode to nothing (the GGUF reference's UNUSED and BYTE token types in BPE vocabs).
    empty_ids: std::collections::HashSet<u32>,
    byte_chars: [char; 256],
    char_bytes: HashMap<char, u8>,
    prefix: Vec<u32>,
    suffix: Vec<u32>,
    /// GGUF: the BOS id `encode(.., true)` prepends (the GGUF reference's `add_bos` rule).
    bos: Option<u32>,
    /// Gemma 4 SPM-style `▁` space-escaped raw-UTF-8 BPE with `<0xXX>` byte fallback (`None`: byte-level BPE).
    spm_bpe: Option<spm_bpe::SpmBpe>,
    /// BERT / `nomic-bert` WordPiece (`tokenizer.json` `"WordPiece"` or GGUF `"bert"` / `"wpm"`).
    wordpiece: Option<wordpiece::WordPiece>,
    /// SentencePiece Unigram (`tokenizer.json` `"Unigram"`, e.g. XLM-RoBERTa, BGE-M3, T5).
    unigram: Option<unigram::Unigram>,
    /// Embedded `tokenizer.chat_template` + special-token strings for Jinja2 rendering.
    pub(crate) chat_meta: ChatTemplateMeta,
}

fn fmt_err(m: impl std::fmt::Display) -> Error {
    Error::Format(format!("tokenizer.json: {m}"))
}

fn unsupported(m: impl std::fmt::Display) -> Error {
    Error::Unsupported(format!("tokenizer.json: {m}"))
}

impl Tokenizer {
    /// Process-unique monotonic id for cache keying (avoids pointer-reuse ABA).
    pub(crate) fn instance_id(&self) -> u64 {
        self.instance_id
    }

    /// The BOS id that `encode(text, true)` prepends, for a GGUF tokenizer: the GGUF reference's
    /// add-BOS rule (the `tokenizer.ggml.add_bos_token` key, else the
    /// pre-tokenizer's default: true for Llama 3, false for Qwen2) and its BOS id. `None` when
    /// no BOS is added, and for tokenizer.json (whose post-processor template decides).
    pub fn adds_bos(&self) -> Option<u32> {
        self.bos
    }

    /// Primary embedded Jinja2 chat template (`tokenizer.chat_template` or HF `chat_template`), if present.
    pub fn chat_template(&self) -> Option<&str> {
        self.chat_meta.chat_template.as_deref()
    }

    /// Look up a named chat template variant (e.g. `"tool_use"` or `"default"`).
    pub fn chat_template_variant(&self, variant: &str) -> Option<&str> {
        if variant == "default" && self.chat_meta.chat_template.is_some() {
            return self.chat_meta.chat_template.as_deref();
        }
        self.chat_meta
            .named_templates
            .iter()
            .find(|(k, _)| k == variant)
            .map(|(_, v)| v.as_str())
    }

    /// Special-token & chat-template metadata attached to this tokenizer.
    pub fn chat_meta(&self) -> &ChatTemplateMeta {
        &self.chat_meta
    }

    /// Tokenize an already-rendered Jinja2 chat prompt following the reference server's invariants:
    /// parses special tokens (`parse_special = true`), suppresses automatic post-processor
    /// BOS/EOS wrapping (`add_special_tokens = false`), and prepends a single BOS token iff
    /// the tokenizer is configured to add BOS and `rendered` did not already emit it at token 0.
    pub fn encode_rendered_chat(&self, rendered: &str) -> Result<Vec<u32>> {
        let mut ids = self.encode_with(rendered, false, true)?;
        let auto_bos = self.bos.or_else(|| {
            if self.wordpiece.is_none() && self.prefix.len() == 1 {
                Some(self.prefix[0])
            } else {
                None
            }
        });
        if let Some(bos_id) = auto_bos
            && ids.first() != Some(&bos_id)
        {
            ids.insert(0, bos_id);
        }
        Ok(ids)
    }

    /// Largest id + 1.
    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    /// The id of `token` when it is an added / special token (never a plain vocabulary entry,
    /// which [`Tokenizer::token_to_id`] falls back to).
    pub fn added_token_id(&self, token: &str) -> Option<u32> {
        self.added_by_first
            .get(token.as_bytes().first()?)
            .and_then(|c| c.iter().map(|&k| &self.added[k]).find(|t| t.content == token))
            .map(|t| t.id)
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.added_by_first
            .get(token.as_bytes().first()?)
            .and_then(|c| c.iter().map(|&k| &self.added[k]).find(|t| t.content == token))
            .map(|t| t.id)
            .or_else(|| self.vocab.get(token).copied())
    }

    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        self.id_to_token.get(id as usize).and_then(|t| t.as_deref())
    }

    /// Token ids of `text`. With `add_special_tokens`, the post-processor's template
    /// (e.g. a BOS token) is applied. Applies UAX #15 NFC normalisation when the tokenizer
    /// specifies an NFC normalizer. Special tokens written in the text are recognised
    /// (`encode_with(text, add_special_tokens, true)`).
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        self.encode_with(text, add_special_tokens, true)
    }

    /// [`Tokenizer::encode`] with the GGUF reference's `parse_special` switch.
    /// With `parse_special` (what `encode` does), every special token written in the text is
    /// split out as its id. Without it, only user-defined tokens are (the GGUF reference's
    /// `tokenizer_st_partition` skips control and unknown tokens), so text such as
    /// `<|endoftext|>` is tokenised as plain text, as the reference perplexity tool and
    /// the reference tokenizer's `--no-parse-special` do. `parse_special = false` is defined for GGUF
    /// tokenizers only; a tokenizer.json gives `Error::Unsupported`.
    pub fn encode_with(&self, text: &str, add_special_tokens: bool, parse_special: bool) -> Result<Vec<u32>> {
        let mut ids = if add_special_tokens { self.prefix.clone() } else { vec![] };
        if let Some(order) = &self.special_order {
            let order: Vec<usize> = order.iter().copied().filter(|&k| parse_special || self.added[k].user_defined).collect();
            for (n, frag) in self.split_specials(text, &order).into_iter().enumerate() {
                match frag {
                    Ok(id) => ids.push(id),
                    Err(t) => {
                        if let Some(wp) = &self.wordpiece {
                            wp.encode_plain(&wp.normalize(t), &self.vocab, &mut ids)?;
                        } else if let Some(spm) = &self.spm_bpe {
                            spm.encode_plain_at(t, &self.vocab, &mut ids, n == 0)?;
                        } else {
                            self.encode_plain(t, &mut ids)?;
                        }
                    }
                }
            }
            if add_special_tokens {
                ids.extend_from_slice(&self.suffix);
            }
            return Ok(ids);
        }
        if !parse_special {
            return Err(unsupported("parse_special = false (GGUF reference semantics) needs a GGUF tokenizer"));
        }
        let bytes = text.as_bytes();
        let (mut start, mut i) = (0, 0);
        while i < bytes.len() {
            let hit = self
                .raw_added_by_first
                .get(&bytes[i])
                .and_then(|c| c.iter().map(|&k| &self.added[k]).find(|t| bytes[i..].starts_with(t.content.as_bytes())));
            match hit {
                Some(t) => {
                    let seg = if t.lstrip { text[start..i].trim_end() } else { &text[start..i] };
                    self.encode_segment(seg, &mut ids)?;
                    ids.push(t.id);
                    i += t.content.len();
                    if t.rstrip {
                        while let Some(c) = text[i..].chars().next().filter(|c| c.is_whitespace()) {
                            i += c.len_utf8();
                        }
                    }
                    start = i;
                }
                None => i += 1,
            }
        }
        self.encode_segment(&text[start..], &mut ids)?;
        if add_special_tokens {
            ids.extend_from_slice(&self.suffix);
        }
        Ok(ids)
    }

    /// The GGUF reference's special-token splitting: for each token in `order`, every (leftmost,
    /// non-overlapping) occurrence in the remaining text fragments is split out. Fragments
    /// in order: `Ok(id)` for a token, `Err(text)` for non-empty plain text.
    fn split_specials<'t>(&self, text: &'t str, order: &[usize]) -> Vec<std::result::Result<u32, &'t str>> {
        if text.is_empty() {
            return vec![];
        }
        // 256-bit byte-presence pre-filter: skips special tokens whose first/last byte cannot
        // appear in `text` without scanning the full prompt per token.
        let mut present = [0u64; 4];
        for &b in text.as_bytes() {
            present[(b >> 6) as usize] |= 1u64 << (b & 63);
        }
        let has_byte = |b: u8| (present[(b >> 6) as usize] & (1u64 << (b & 63))) != 0;
        let mut frags = vec![Err(text)];
        for &k in order {
            let t = &self.added[k];
            let tb = t.content.as_bytes();
            if tb.is_empty() || !has_byte(tb[0]) || !has_byte(tb[tb.len() - 1]) {
                continue;
            }
            if !frags.iter().any(|f| matches!(f, Err(s) if s.contains(t.content.as_str()))) {
                continue;
            }
            let mut next = Vec::with_capacity(frags.len() + 2);
            for f in frags {
                let Err(s) = f else {
                    next.push(f);
                    continue;
                };
                let mut start = 0;
                for (i, m) in s.match_indices(t.content.as_str()) {
                    if i > start {
                        next.push(Err(&s[start..i]));
                    }
                    next.push(Ok(t.id));
                    start = i + m.len();
                }
                if start < s.len() {
                    next.push(Err(&s[start..]));
                }
            }
            frags = next;
        }
        frags
    }

    /// Normalise a raw non-special segment, split `normalized: true` added tokens, and BPE-encode.
    fn encode_segment(&self, text: &str, ids: &mut Vec<u32>) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        let norm = if let Some(wp) = &self.wordpiece {
            Cow::Owned(wp.normalize(text))
        } else if let Some(ug) = &self.unigram {
            Cow::Owned(ug.normalize(text))
        } else if self.nfc {
            nfc::normalize_nfc(text)
        } else {
            Cow::Borrowed(text)
        };
        if self.norm_added_by_first.is_empty() {
            return self.encode_plain(&norm, ids);
        }
        let bytes = norm.as_bytes();
        let (mut start, mut i) = (0, 0);
        while i < bytes.len() {
            let hit = self
                .norm_added_by_first
                .get(&bytes[i])
                .and_then(|c| c.iter().map(|&k| &self.added[k]).find(|t| bytes[i..].starts_with(t.match_content.as_bytes())));
            match hit {
                Some(t) => {
                    let seg = if t.lstrip { norm[start..i].trim_end() } else { &norm[start..i] };
                    self.encode_plain(seg, ids)?;
                    ids.push(t.id);
                    i += t.match_content.len();
                    if t.rstrip {
                        while let Some(c) = norm[i..].chars().next().filter(|c| c.is_whitespace()) {
                            i += c.len_utf8();
                        }
                    }
                    start = i;
                }
                None => i += 1,
            }
        }
        self.encode_plain(&norm[start..], ids)
    }

    /// Already-normalised text without added tokens: pre-tokenize, byte-level BPE.
    fn encode_plain(&self, text: &str, ids: &mut Vec<u32>) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        if let Some(spm) = &self.spm_bpe {
            return spm.encode_plain(text, &self.vocab, ids);
        }
        if let Some(wp) = &self.wordpiece {
            return wp.encode_plain(text, &self.vocab, ids);
        }
        if let Some(ug) = &self.unigram {
            return ug.encode_plain(text, ids);
        }
        let mut err = None;
        self.for_each_piece(text, |piece| {
            if err.is_none()
                && let Err(e) = self.bpe(piece.as_bytes(), ids)
            {
                err = Some(e);
            }
        });
        err.map_or(Ok(()), Err)?;
        Ok(())
    }

    /// The pre-tokenizer: split pattern, then ByteLevel per piece (optional prefix space,
    /// optional GPT-2 pattern). Calls `f` with each final piece.
    fn for_each_piece(&self, text: &str, mut f: impl FnMut(&str)) {
        let pieces = match self.split {
            Some(p) => split(text, p, self.classes),
            None => vec![text],
        };
        for piece in pieces {
            if piece.is_empty() {
                continue; // HF drops empty pieces (no prefix space is added to nothing)
            }
            let owned;
            let piece = if self.add_prefix_space && !piece.starts_with(' ') {
                owned = format!(" {piece}");
                &owned
            } else {
                piece
            };
            if self.byte_level_regex {
                split(piece, Pattern::Gpt2, self.classes).into_iter().for_each(&mut f);
            } else {
                f(piece);
            }
        }
    }

    /// Pre-tokenizer output for `text` in byte-level form (as HF's
    /// `pre_tokenizer.pre_tokenize_str`: no normalisation, no added-token matching).
    pub fn pre_tokenize(&self, text: &str) -> Vec<String> {
        if let Some(wp) = &self.wordpiece {
            return wp.pre_tokenize_words(text).into_iter().map(str::to_string).collect();
        }
        let mut out = vec![];
        self.for_each_piece(text, |p| out.push(p.bytes().map(|b| self.byte_chars[b as usize]).collect()));
        out
    }

    fn bpe(&self, piece: &[u8], ids: &mut Vec<u32>) -> Result<()> {
        let mut sym: Vec<u32> = piece
            .iter()
            .map(|&b| self.byte_ids[b as usize].ok_or_else(|| Error::Unsupported(format!("byte 0x{b:02x} has no token"))))
            .collect::<Result<_>>()?;
        if self.ignore_merges && sym.len() > 1 {
            let word: String = piece.iter().map(|&b| self.byte_chars[b as usize]).collect();
            if let Some(&id) = self.vocab.get(&word) {
                ids.push(id);
                return Ok(());
            }
        }
        // HF's BPE order: repeatedly apply the lowest-ranked merge, leftmost first. A heap
        // of candidate (rank, position) pairs over a linked list of symbols: O(n log n).
        let n = sym.len();
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect(); // usize::MAX = none
        let mut next: Vec<usize> = (1..=n).collect(); // n = none
        let mut alive = vec![true; n];
        let mut heap = std::collections::BinaryHeap::new();
        let push = |heap: &mut std::collections::BinaryHeap<_>, sym: &[u32], l: usize, r: usize| {
            if let Some(&(rank, id)) = self.merges.get(&(sym[l], sym[r])) {
                // (rank, position, expected right symbol, result)
                heap.push(std::cmp::Reverse((rank, l, sym[l], sym[r], r, id)));
            }
        };
        for i in 0..n.saturating_sub(1) {
            push(&mut heap, &sym, i, i + 1);
        }
        while let Some(std::cmp::Reverse((_, l, sl, sr, r, id))) = heap.pop() {
            // stale entry: either side was merged away or changed since it was pushed
            if !alive[l] || !alive[r] || next[l] != r || sym[l] != sl || sym[r] != sr {
                continue;
            }
            sym[l] = id;
            alive[r] = false;
            next[l] = next[r];
            if next[r] < n {
                prev[next[r]] = l;
            }
            if prev[l] != usize::MAX {
                push(&mut heap, &sym, prev[l], l);
            }
            if next[l] < n {
                push(&mut heap, &sym, l, next[l]);
            }
        }
        ids.extend((0..n).filter(|&i| alive[i]).map(|i| sym[i]));
        Ok(())
    }

    /// Raw piece bytes of a single token `id` without whole-sequence detokenization post-processing
    /// (such as SentencePiece's dummy leading-space strip on `ids[0]`), used when building per-token
    /// vocabulary byte tries and DRY sequence-breaker tables (`llama_token_to_piece(..., lstrip=0)`).
    pub fn token_piece_bytes(&self, id: u32, skip_special_tokens: bool) -> Result<Vec<u8>> {
        if (skip_special_tokens && self.special_ids.contains(&id)) || self.empty_ids.contains(&id) {
            return Ok(Vec::new());
        }
        let tok = self.id_to_token(id).ok_or_else(|| Error::InvalidArgument(format!("unknown token id {id}")))?;
        if let Some(wp) = &self.wordpiece {
            return Ok(wp.decode_tokens(&[(tok, self.verbatim_ids.contains(&id))]));
        }
        if self.verbatim_ids.contains(&id) {
            return Ok(tok.as_bytes().to_vec());
        }
        if let Some(spm) = &self.spm_bpe {
            let mut out = Vec::new();
            spm.decode_token(id, tok, &mut out);
            return Ok(out);
        }
        let mapped: Option<Vec<u8>> = tok.chars().map(|c| self.char_bytes.get(&c).copied()).collect();
        Ok(mapped.unwrap_or_else(|| tok.as_bytes().to_vec()))
    }

    /// Whether this tokenizer uses BERT-style WordPiece subword assembly (`##` continuation join +
    /// punctuation spacing cleanup).
    #[inline]
    pub fn is_wordpiece(&self) -> bool {
        self.wordpiece.is_some()
    }

    /// Whether SentencePiece BPE detokenization strips one dummy leading `' '` on the first
    /// non-empty emitted token of a sequence (`add_space_prefix = true`).
    #[inline]
    pub fn lstrip_leading_space(&self) -> bool {
        self.spm_bpe.as_ref().is_some_and(|s| s.lstrip_leading_space())
            || self.unigram.as_ref().is_some_and(|u| u.add_prefix_space())
    }

    /// Append the decoded bytes of a single non-WordPiece token `id` into `out` in `O(1)`,
    /// updating `lstrip` identically to whole-sequence [`Tokenizer::decode_bytes`].
    pub fn append_token_bytes(
        &self,
        id: u32,
        skip_special_tokens: bool,
        lstrip: &mut bool,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        if (skip_special_tokens && self.special_ids.contains(&id)) || self.empty_ids.contains(&id) {
            return Ok(());
        }
        let tok = self
            .id_to_token(id)
            .ok_or_else(|| Error::InvalidArgument(format!("unknown token id {id}")))?;
        if self.verbatim_ids.contains(&id) {
            let b = tok.as_bytes();
            if *lstrip && b.first() == Some(&b' ') {
                out.extend_from_slice(&b[1..]);
            } else {
                out.extend_from_slice(b);
            }
            *lstrip = false;
            return Ok(());
        }
        if let Some(spm) = &self.spm_bpe {
            let base = out.len();
            spm.decode_token(id, tok, out);
            if *lstrip {
                if out.get(base) == Some(&b' ') {
                    out.remove(base);
                }
                *lstrip = false;
            }
            return Ok(());
        }
        if let Some(ug) = &self.unigram {
            let base = out.len();
            ug.decode_token(tok, out);
            if *lstrip {
                if out.get(base) == Some(&b' ') {
                    out.remove(base);
                }
                *lstrip = false;
            }
            return Ok(());
        }
        let mapped: Option<Vec<u8>> = tok.chars().map(|c| self.char_bytes.get(&c).copied()).collect();
        match mapped {
            Some(b) => out.extend(b),
            None => out.extend_from_slice(tok.as_bytes()),
        }
        Ok(())
    }

    /// Bytes of `ids`. As HF's ByteLevel decoder, per token (added tokens included): its
    /// characters mapped back to bytes if all are in the byte map, else its raw UTF-8. For
    /// GGUF `"llama"` SentencePiece (`add_space_prefix = true`), strips one leading `' '` on the
    /// first emitted token (GGUF reference `detokenize` / SentencePiece dummy-prefix unescape).
    pub fn decode_bytes(&self, ids: &[u32], skip_special_tokens: bool) -> Result<Vec<u8>> {
        if let Some(wp) = &self.wordpiece {
            let mut pieces = Vec::with_capacity(ids.len());
            for &id in ids {
                if (skip_special_tokens && self.special_ids.contains(&id)) || self.empty_ids.contains(&id) {
                    continue;
                }
                let tok = self.id_to_token(id).ok_or_else(|| Error::InvalidArgument(format!("unknown token id {id}")))?;
                pieces.push((tok, self.verbatim_ids.contains(&id)));
            }
            return Ok(wp.decode_tokens(&pieces));
        }
        let mut out = vec![];
        let mut lstrip = self.lstrip_leading_space();
        for &id in ids {
            self.append_token_bytes(id, skip_special_tokens, &mut lstrip, &mut out)?;
        }
        Ok(out)
    }

    /// Whether `id` is a special/control token (`skip_special_tokens` omits it in `decode`).
    pub fn is_special_token(&self, id: u32) -> bool {
        self.special_ids.contains(&id)
    }

    /// Text of `ids`; invalid UTF-8 (e.g. a split multi-byte character) becomes U+FFFD.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        Ok(String::from_utf8_lossy(&self.decode_bytes(ids, skip_special_tokens)?).into_owned())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    #[test]
    fn byte_map_is_a_bijection() {
        let m = byte_chars();
        let set: std::collections::HashSet<char> = m.iter().copied().collect();
        assert_eq!(set.len(), 256);
        assert_eq!((m[b'A' as usize], m[b' ' as usize], m[b'\n' as usize]), ('A', 'Ġ', 'Ċ'));
    }

    #[test]
    fn splits() {
        fn s(t: &str, p: Pattern) -> Vec<&str> {
            split(t, p, Classes::Hf)
        }
        assert_eq!(s("Hello world", Pattern::Qwen), ["Hello", " world"]);
        assert_eq!(s("I'm  here's", Pattern::Qwen), ["I", "'m", " ", " here", "'s"]);
        assert_eq!(s("x 12345", Pattern::Qwen), ["x", " ", "1", "2", "3", "4", "5"]);
        assert_eq!(s("x 12345", Pattern::Llama3), ["x", " ", "123", "45"]);
        // Kimi K2: Han runs stand alone, letters split camelCase, digits in threes, no `/` in punctuation tails
        assert_eq!(s("Hello\u{4e16}\u{754c}foo bar\u{4e2d}\u{6587}", Pattern::KimiK2), ["Hello", "\u{4e16}\u{754c}", "foo", " bar", "\u{4e2d}\u{6587}"]);
        assert_eq!(s("x 12345", Pattern::KimiK2), ["x", " ", "123", "45"]);
        assert_eq!(s("a //\nb", Pattern::KimiK2), ["a", " //\n", "b"]);
        assert_eq!(s("it's IT'S", Pattern::KimiK2), ["it's", " IT'S"]);
        // MiniCPM5: digit runs are cut out first, so the blanks before them stay one piece (Llama 3: two)
        assert_eq!(s("  123 ab", Pattern::MiniCpm5), ["  ", "123", " ab"]);
        assert_eq!(s("  123 ab", Pattern::Llama3), [" ", " ", "123", " ab"]);
        assert_eq!(s("a1234567b", Pattern::MiniCpm5), ["a", "123", "456", "7", "b"]);
        assert_eq!(s("", Pattern::MiniCpm5), Vec::<&str>::new());
        assert_eq!(s("a\n\n  b", Pattern::Qwen), ["a", "\n\n", " ", " b"]);
        assert_eq!(s("hi!!\n", Pattern::Qwen), ["hi", "!!\n"]);
        assert_eq!(s("x   ", Pattern::Qwen), ["x", "   "]);
        assert_eq!(s("I'M", Pattern::Qwen), ["I", "'M"]);
        assert_eq!(s("I'M", Pattern::Gpt2), ["I", "'", "M"]);
        // The GGUF reference: no LONG S folding; Unicode 16 letters are not letters yet
        assert_eq!(s("x'\u{17f}x", Pattern::Qwen), ["x", "'\u{17f}", "x"]);
        assert_eq!(split("x'\u{17f}x", Pattern::Qwen, Classes::GgufRef), ["x", "'\u{17f}x"]);
        assert_eq!(s("a\u{1c89}", Pattern::Qwen), ["a\u{1c89}"]);
        assert_eq!(split("a\u{1c89}", Pattern::Qwen, Classes::GgufRef), ["a", "\u{1c89}"]);
        assert_eq!(s(" hello  world", Pattern::Gpt2), [" hello", " ", " world"]);
    }
}
