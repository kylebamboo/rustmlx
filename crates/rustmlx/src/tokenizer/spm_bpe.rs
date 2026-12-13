//! SentencePiece-style raw-UTF-8 BPE with `▁` (`U+2581`) space escaping, newline splitting, and
//! `<0xXX>` byte-fallback tokens (`tokenizer.ggml.model = "gemma4"`, `LLAMA_VOCAB_PRE_TYPE_GEMMA4`,
//! `docs/FP_CONTRACT_GEMMA4.md` §4).

use crate::{Error, Result};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

const TYPE_BYTE: i32 = 6;

pub(super) struct SpmBpe {
    /// `"left right"` -> merge rank `0..n_merges`.
    merges: HashMap<String, u32>,
    /// Raw byte `b` -> token id of `"<0xXX>"`.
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
        let mut hex_byte_ids = [None; 256];
        for (b, slot) in hex_byte_ids.iter_mut().enumerate() {
            *slot = vocab.get(&format!("<0x{b:02X}>")).copied();
        }
        let mut id_to_raw_byte = HashMap::new();
        for (i, (tok, &ty)) in tokens.iter().zip(types).enumerate() {
            if let Some(b) = parse_hex_byte_token(tok)
                && (ty == TYPE_BYTE || hex_byte_ids[b as usize] == Some(i as u32))
            {
                id_to_raw_byte.insert(i as u32, b);
            }
        }
        Ok(SpmBpe { merges, hex_byte_ids, id_to_raw_byte })
    }

    pub(super) fn encode_plain(&self, text: &str, vocab: &HashMap<String, u32>, ids: &mut Vec<u32>) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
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
                if let Some(&rank) = self.merges.get(key.as_str()) {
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
