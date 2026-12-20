//! SentencePiece raw-UTF-8 BPE with `▁` (`U+2581`) space escaping and `<0xXX>` byte-fallback tokens:
//! - `tokenizer.ggml.model = "gemma4"` (`PRE_TYPE_GEMMA4`, rank-based merges + `\n+`
//!   splitting, `docs/FP_CONTRACT_GEMMA4.md` §4), and
//! - `tokenizer.ggml.model = "llama"` (`VOCAB_TYPE_SPM`, score-based priority-queue BPE with
//!   optional `add_space_prefix`, matching the GGUF reference's SPM tokenizer).

use crate::{Error, Result};
use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};

const TYPE_BYTE: i32 = 6;
const NO_ID: u32 = u32::MAX;

#[derive(Default)]
struct FastU64Hasher(u64);

impl Hasher for FastU64Hasher {
    #[inline]
    fn write(&mut self, _bytes: &[u8]) {}
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = i.wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    #[inline]
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 32)
    }
}

type FastU64Map<V> = HashMap<u64, V, BuildHasherDefault<FastU64Hasher>>;

#[inline]
fn pair_key(l: u32, r: u32) -> u64 {
    (u64::from(l) << 32) | u64::from(r)
}

enum SpmRules {
    Gemma4 {
        /// Packed `(left_id, right_id) -> (rank, merged_id)` fast table when all merges are in vocab.
        id_merges: Option<FastU64Map<(u32, u32)>>,
        /// Fallback `"left right"` -> merge rank `0..n_merges` when a synthetic merge lacks a vocab id.
        str_merges: HashMap<String, u32>,
    },
    Llama {
        /// Per-token merge scores (`tokenizer.ggml.scores`, normalized so `-0.0 -> +0.0`, no `NaN`).
        scores: Vec<f32>,
        add_space_prefix: bool,
        /// `tokenizer.ggml.metaspace.prepend_scheme = "first"`: the dummy space goes only before a
        /// leading raw-text fragment (never after a special token) and not before a text that already
        /// starts with a space.
        prepend_first: bool,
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
        let mut seen = HashMap::with_capacity(merge_list.len());
        let mut id_map: FastU64Map<(u32, u32)> = FastU64Map::with_capacity_and_hasher(
            merge_list.len(),
            BuildHasherDefault::default(),
        );
        let mut all_in_vocab = true;
        let mut joined = String::new();
        for (rank, m) in merge_list.iter().enumerate() {
            let Some((l, r)) = m.split_once(' ') else {
                return Err(Error::Format(format!("GGUF tokenizer: merge {m:?} has no space")));
            };
            if l.is_empty() {
                return Err(Error::Format(format!("GGUF tokenizer: merge {m:?} has no space")));
            }
            if seen.insert(m.as_str(), rank as u32).is_some() {
                return Err(Error::Format(format!("GGUF tokenizer: duplicate merge {m:?}")));
            }
            if all_in_vocab {
                joined.clear();
                joined.push_str(l);
                joined.push_str(r);
                if let (Some(&lid), Some(&rid), Some(&mid)) = (vocab.get(l), vocab.get(r), vocab.get(joined.as_str())) {
                    id_map.insert(pair_key(lid, rid), (rank as u32, mid));
                } else {
                    all_in_vocab = false;
                }
            }
        }
        let (id_merges, str_merges) = if all_in_vocab {
            (Some(id_map), HashMap::new())
        } else {
            let mut sm = HashMap::with_capacity(merge_list.len());
            for (rank, m) in merge_list.iter().enumerate() {
                sm.insert(m.clone(), rank as u32);
            }
            (None, sm)
        };
        let (hex_byte_ids, id_to_raw_byte) = byte_tables(tokens, types, vocab, false)?;
        Ok(SpmBpe {
            rules: SpmRules::Gemma4 { id_merges, str_merges },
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
        prepend_first: bool,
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
                prepend_first,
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
        self.encode_plain_at(text, vocab, ids, false)
    }

    /// [`SpmBpe::encode_plain`] of a raw-text fragment that is the first fragment of the input
    /// (`first`) or follows a special token: only the `prepend_scheme = "first"` rule tells them apart.
    pub(super) fn encode_plain_at(&self, text: &str, vocab: &HashMap<String, u32>, ids: &mut Vec<u32>, first: bool) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        match &self.rules {
            SpmRules::Gemma4 { id_merges: Some(id_map), .. } => self.encode_gemma4_ids(text, id_map, vocab, ids),
            SpmRules::Gemma4 { str_merges, .. } => self.encode_gemma4(text, str_merges, vocab, ids),
            SpmRules::Llama {
                scores,
                add_space_prefix,
                prepend_first,
            } => {
                let prefix = *add_space_prefix && (!*prepend_first || (first && !text.starts_with([' ', '\u{2581}'])));
                self.encode_llama(text, scores, prefix, vocab, ids)
            }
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

    fn encode_gemma4_ids(
        &self,
        text: &str,
        merges: &FastU64Map<(u32, u32)>,
        vocab: &HashMap<String, u32>,
        ids: &mut Vec<u32>,
    ) -> Result<()> {
        let escaped = text.replace(' ', "\u{2581}");
        let bytes = escaped.as_bytes();
        let mut pos = 0usize;
        while pos < bytes.len() {
            let is_nl = bytes[pos] == b'\n';
            let start = pos;
            while pos < bytes.len() && (bytes[pos] == b'\n') == is_nl {
                pos += 1;
            }
            let word = &escaped[start..pos];
            if is_nl
                && let Some(&id) = vocab.get(word)
            {
                ids.push(id);
                continue;
            }
            let spans: Vec<(usize, usize)> = word.char_indices().map(|(i, ch)| (i, ch.len_utf8())).collect();
            let n = spans.len();
            if n == 0 {
                continue;
            }
            let mut tok_ids: Vec<u32> = spans
                .iter()
                .map(|&(o, l)| vocab.get(&word[o..o + l]).copied().unwrap_or(NO_ID))
                .collect();
            let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
            let mut next: Vec<usize> = (1..=n).collect();
            let mut alive = vec![true; n];
            type Gemma4MergeItem = Reverse<(u32, usize, usize, u32, u32)>;
            let mut heap: BinaryHeap<Gemma4MergeItem> = BinaryHeap::new();

            let push = |heap: &mut BinaryHeap<Gemma4MergeItem>,
                        tids: &[u32],
                        l: usize,
                        r: usize| {
                let (lid, rid) = (tids[l], tids[r]);
                if lid != NO_ID && rid != NO_ID && let Some(&(rank, _)) = merges.get(&pair_key(lid, rid)) {
                    heap.push(Reverse((rank, l, r, lid, rid)));
                }
            };
            for i in 0..n.saturating_sub(1) {
                push(&mut heap, &tok_ids, i, i + 1);
            }
            while let Some(Reverse((_, l, r, lid, rid))) = heap.pop() {
                if !alive[l] || !alive[r] || next[l] != r || tok_ids[l] != lid || tok_ids[r] != rid {
                    continue;
                }
                if let Some(&(_, mid)) = merges.get(&pair_key(lid, rid)) {
                    tok_ids[l] = mid;
                    alive[r] = false;
                    next[l] = next[r];
                    if next[r] < n {
                        prev[next[r]] = l;
                    }
                    if prev[l] != usize::MAX {
                        push(&mut heap, &tok_ids, prev[l], l);
                    }
                    if next[l] < n {
                        push(&mut heap, &tok_ids, l, next[l]);
                    }
                }
            }
            for i in 0..n {
                if !alive[i] {
                    continue;
                }
                let tid = tok_ids[i];
                if tid != NO_ID {
                    ids.push(tid);
                } else {
                    let (so, sl) = spans[i];
                    for &b in &word.as_bytes()[so..so + sl] {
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
            // GGUF reference Gemma 4 newline shortcut: pure `\n+` runs matching a single vocab token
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
