//! SentencePiece raw-UTF-8 BPE with `▁` (`U+2581`) space escaping and `<0xXX>` byte-fallback tokens:
//! - `tokenizer.ggml.model = "gemma4"` (`LLAMA_VOCAB_PRE_TYPE_GEMMA4`, rank-based merges + `\n+`
//!   splitting, `docs/FP_CONTRACT_GEMMA4.md` §4), and
//! - `tokenizer.ggml.model = "llama"` (`LLAMA_VOCAB_TYPE_SPM`, score-based priority-queue BPE with
//!   optional `add_space_prefix`, matching `llama.cpp` `llm_tokenizer_spm_session`).

use crate::{Error, Result};
use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};

const TYPE_BYTE: i32 = 6;

enum SpmRules {
    Gemma4 {
        /// `"left right"` -> merge rank `0..n_merges`.
        merges: HashMap<String, u32>,
    },
    Llama {
        /// Per-token merge scores (`tokenizer.ggml.scores`, normalized so `-0.0 -> +0.0`, no `NaN`).
        scores: Vec<f32>,
        add_space_prefix: bool,
    },
}

#[derive(Copy, Clone, Debug)]
struct LlamaBigram {
    score: f32,
    left: usize,
    right: usize,
    ll: usize,
    rl: usize,
}

impl PartialEq for LlamaBigram {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits()
            && self.left == other.left
            && self.right == other.right
            && self.ll == other.ll
            && self.rl == other.rl
    }
}

impl Eq for LlamaBigram {}

impl PartialOrd for LlamaBigram {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for LlamaBigram {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap (`BinaryHeap::pop` pops greatest): highest `score` first, then leftmost (`left` ASC).
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.left.cmp(&self.left))
            .then_with(|| other.right.cmp(&self.right))
    }
}

pub(super) struct SpmBpe {
    rules: SpmRules,
    /// Raw byte `b` -> fallback token id (`"<0xXX>"`, or 1-byte ASCII token for `"llama"`).
    hex_byte_ids: [Option<u32>; 256],
    /// Token id of a `<0xXX>` byte token -> raw byte `0xXX`.
    id_to_raw_byte: HashMap<u32, u8>,
}

fn parse_hex_byte_token(s: &str) -> Option<u8> {
    if s.len() != 6 || !s.starts_with("<0x") || !s.ends_with('>') {
        return None;
    }
    u8::from_str_radix(&s[3..5], 16).ok()
}

type ByteTables = ([Option<u32>; 256], HashMap<u32, u8>);

fn byte_tables(
    tokens: &[String],
    types: &[i32],
    vocab: &HashMap<String, u32>,
    ascii_fallback: bool,
) -> Result<ByteTables> {
    let mut hex_byte_ids = [None; 256];
    for (b, slot) in hex_byte_ids.iter_mut().enumerate() {
        *slot = vocab.get(&format!("<0x{b:02X}>")).copied().or_else(|| {
            if ascii_fallback && b < 0x80 {
                let ch = [b as u8];
                std::str::from_utf8(&ch).ok().and_then(|s| vocab.get(s).copied())
            } else {
                None
            }
        });
    }
    let mut id_to_raw_byte = HashMap::new();
    for (i, (tok, &ty)) in tokens.iter().zip(types).enumerate() {
        if ty == TYPE_BYTE {
            let b = parse_hex_byte_token(tok).ok_or_else(|| {
                Error::Format(format!("GGUF tokenizer: invalid byte token {tok:?} at id {i}"))
            })?;
            id_to_raw_byte.insert(i as u32, b);
        } else if !ascii_fallback
            && let Some(b) = parse_hex_byte_token(tok)
            && hex_byte_ids[b as usize] == Some(i as u32)
        {
            id_to_raw_byte.insert(i as u32, b);
        }
    }
    Ok((hex_byte_ids, id_to_raw_byte))
}

impl SpmBpe {
    pub(super) fn from_gguf(
        tokens: &[String],
        types: &[i32],
        vocab: &HashMap<String, u32>,
        merge_list: &[String],
    ) -> Result<SpmBpe> {
        let mut merges = HashMap::with_capacity(merge_list.len());
        for (rank, m) in merge_list.iter().enumerate() {
            let has_sep = m.as_bytes().iter().skip(1).any(|&b| b == b' ');
            if !has_sep {
                return Err(Error::Format(format!("GGUF tokenizer: merge {m:?} has no space")));
            }
            if merges.insert(m.clone(), rank as u32).is_some() {
                return Err(Error::Format(format!("GGUF tokenizer: duplicate merge {m:?}")));
            }
        }
        let (hex_byte_ids, id_to_raw_byte) = byte_tables(tokens, types, vocab, false)?;
        Ok(SpmBpe {
            rules: SpmRules::Gemma4 { merges },
            hex_byte_ids,
            id_to_raw_byte,
        })
    }

    pub(super) fn from_gguf_llama(
        tokens: &[String],
        types: &[i32],
        vocab: &HashMap<String, u32>,
        mut scores: Vec<f32>,
        add_space_prefix: bool,
    ) -> Result<SpmBpe> {
        if scores.len() != tokens.len() {
            return Err(Error::Format(format!(
                "GGUF tokenizer: {} scores for {} tokens",
                scores.len(),
                tokens.len()
            )));
        }
        for s in &mut scores {
            if s.is_nan() {
                return Err(Error::Format("GGUF tokenizer: tokenizer.ggml.scores contains NaN".into()));
            }
            if *s == 0.0 {
                *s = 0.0; // canonicalize -0.0 -> +0.0 so total_cmp matches C++ `==`
            }
        }
        let (hex_byte_ids, id_to_raw_byte) = byte_tables(tokens, types, vocab, true)?;
        Ok(SpmBpe {
            rules: SpmRules::Llama {
                scores,
                add_space_prefix,
            },
            hex_byte_ids,
            id_to_raw_byte,
        })
    }

    pub(super) fn lstrip_leading_space(&self) -> bool {
        matches!(
            self.rules,
            SpmRules::Llama {
                add_space_prefix: true,
                ..
            }
        )
    }

    pub(super) fn encode_plain(&self, text: &str, vocab: &HashMap<String, u32>, ids: &mut Vec<u32>) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        match &self.rules {
            SpmRules::Gemma4 { merges } => self.encode_gemma4(text, merges, vocab, ids),
            SpmRules::Llama {
                scores,
                add_space_prefix,
            } => self.encode_llama(text, scores, *add_space_prefix, vocab, ids),
        }
    }

    fn encode_llama(
        &self,
        text: &str,
        scores: &[f32],
        add_space_prefix: bool,
        vocab: &HashMap<String, u32>,
        ids: &mut Vec<u32>,
    ) -> Result<()> {
        let mut escaped = String::with_capacity(text.len() + 6);
        if add_space_prefix {
            escaped.push('\u{2581}');
        }
        for ch in text.chars() {
            escaped.push(if ch == ' ' { '\u{2581}' } else { ch });
        }
        let mut spans: Vec<(usize, usize)> = escaped.char_indices().map(|(i, ch)| (i, ch.len_utf8())).collect();
        let n = spans.len();
        if n == 0 {
            return Ok(());
        }
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut next: Vec<usize> = (1..=n).collect();
        let mut alive = vec![true; n];
        let mut heap = BinaryHeap::new();

        let try_push = |heap: &mut BinaryHeap<LlamaBigram>, spans: &[(usize, usize)], l: usize, r: usize| {
            let (lo, ll) = spans[l];
            let (ro, rl) = spans[r];
            debug_assert_eq!(lo + ll, ro);
            let joined = &escaped[lo..ro + rl];
            if let Some(&tok_id) = vocab.get(joined)
                && let Some(&score) = scores.get(tok_id as usize)
            {
                heap.push(LlamaBigram {
                    score,
                    left: l,
                    right: r,
                    ll,
                    rl,
                });
            }
        };

        for i in 0..n.saturating_sub(1) {
            try_push(&mut heap, &spans, i, i + 1);
        }
        while let Some(b) = heap.pop() {
            if !alive[b.left]
                || !alive[b.right]
                || next[b.left] != b.right
                || spans[b.left].1 != b.ll
                || spans[b.right].1 != b.rl
            {
                continue;
            }
            spans[b.left].1 += b.rl;
            alive[b.right] = false;
            let nr = next[b.right];
            next[b.left] = nr;
            if nr < n {
                prev[nr] = b.left;
            }
            if prev[b.left] != usize::MAX {
                try_push(&mut heap, &spans, prev[b.left], b.left);
            }
            if next[b.left] < n {
                try_push(&mut heap, &spans, b.left, next[b.left]);
            }
        }
        for (so, sl) in (0..n).filter(|&i| alive[i]).map(|i| spans[i]) {
            let piece = &escaped[so..so + sl];
            if let Some(&id) = vocab.get(piece) {
                ids.push(id);
            } else {
                for &byte in piece.as_bytes() {
                    let bid = self.hex_byte_ids[byte as usize].ok_or_else(|| {
                        Error::Unsupported(format!(
                            "SentencePiece byte 0x{byte:02X} has no <0x{byte:02X}> fallback token"
                        ))
                    })?;
                    ids.push(bid);
                }
            }
        }
        Ok(())
    }

    fn encode_gemma4(
        &self,
        text: &str,
        merges: &HashMap<String, u32>,
        vocab: &HashMap<String, u32>,
        ids: &mut Vec<u32>,
    ) -> Result<()> {
        let escaped = text.replace(' ', "\u{2581}");
        let mut key_buf = String::new();
        let bytes = escaped.as_bytes();
        let mut pos = 0usize;
        while pos < bytes.len() {
            let is_nl = bytes[pos] == b'\n';
            let start = pos;
            while pos < bytes.len() && (bytes[pos] == b'\n') == is_nl {
                pos += 1;
            }
            let word = &escaped[start..pos];
            // llama.cpp Gemma 4 newline shortcut: pure `\n+` runs matching a single vocab token
            // bypass char splitting and BPE merges.
            if is_nl
                && let Some(&id) = vocab.get(word)
            {
                ids.push(id);
                continue;
            }
            let mut spans: Vec<(usize, usize)> = word.char_indices().map(|(i, ch)| (i, ch.len_utf8())).collect();
            let n = spans.len();
            if n == 0 {
                continue;
            }
            let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
            let mut next: Vec<usize> = (1..=n).collect();
            let mut alive = vec![true; n];
            let mut heap = BinaryHeap::new();

            let push = |heap: &mut BinaryHeap<_>, key: &mut String, spans: &[(usize, usize)], l: usize, r: usize| {
                let (lo, ll) = spans[l];
                let (ro, rl) = spans[r];
                key.clear();
                key.push_str(&word[lo..lo + ll]);
                key.push(' ');
                key.push_str(&word[ro..ro + rl]);
                if let Some(&rank) = merges.get(key.as_str()) {
                    heap.push(Reverse((rank, l, r, ll, rl)));
                }
            };
            for i in 0..n.saturating_sub(1) {
                push(&mut heap, &mut key_buf, &spans, i, i + 1);
            }
            while let Some(Reverse((_, l, r, ll, rl))) = heap.pop() {
                if !alive[l] || !alive[r] || next[l] != r || spans[l].1 != ll || spans[r].1 != rl {
                    continue;
                }
                spans[l].1 += rl;
                alive[r] = false;
                next[l] = next[r];
                if next[r] < n {
                    prev[next[r]] = l;
                }
                if prev[l] != usize::MAX {
                    push(&mut heap, &mut key_buf, &spans, prev[l], l);
                }
                if next[l] < n {
                    push(&mut heap, &mut key_buf, &spans, l, next[l]);
                }
            }
            for (so, sl) in (0..n).filter(|&i| alive[i]).map(|i| spans[i]) {
                let piece = &word[so..so + sl];
                if let Some(&id) = vocab.get(piece) {
                    ids.push(id);
                } else {
                    for &b in piece.as_bytes() {
                        let bid = self.hex_byte_ids[b as usize].ok_or_else(|| {
                            Error::Unsupported(format!("Gemma 4 byte 0x{b:02X} has no <0x{b:02X}> fallback token"))
                        })?;
                        ids.push(bid);
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn decode_token(&self, id: u32, tok: &str, out: &mut Vec<u8>) {
        if let Some(&b) = self.id_to_raw_byte.get(&id) {
            out.push(b);
        } else {
            out.extend_from_slice(tok.replace('\u{2581}', " ").as_bytes());
        }
    }
}
