//! SentencePiece Unigram tokenizer supporting Hugging Face `tokenizer.json`
//! (`"model": {"type": "Unigram"}`, e.g. XLM-RoBERTa, BGE-M3, T5 / Flan-T5 / GTR-T5, Jina-v3).
//!
//! Zero external crates: includes a self-contained RFC 4648 base64 decoder and SentencePiece
//! `Precompiled` double-array trie normalizer so `gtr-t5-base`, `xlm-roberta-base`, and `bge-m3`
//! normalize identically to Hugging Face `tokenizers`.

use super::{AddedToken, Classes, MAX_VOCAB, Tokenizer, byte_chars, fmt_err, nfc, unsupported};
use crate::json::Json;
use crate::Result;
use std::collections::{HashMap, HashSet};

/// Penalty subtracted from the minimum vocabulary score for an unknown character
/// (matches SentencePiece / Hugging Face `tokenizers` `kUnkPenalty = 10.0`).
const UNK_PENALTY: f64 = 10.0;

#[derive(Clone, Debug)]
pub(super) struct PrecompiledMap {
    trie: Vec<u32>,
    normalized: Vec<u8>,
}

impl PrecompiledMap {
    fn from_base64(b64: &str) -> Result<Self> {
        let raw = decode_base64(b64).map_err(|m| fmt_err(format!("precompiled_charsmap base64: {m}")))?;
        Self::from_bytes(&raw)
    }

    /// The SentencePiece blob: `u32` trie byte size, the double-array trie, then the
    /// NUL-terminated replacement strings (`tokenizer.ggml.precompiled_charsmap` in GGUF).
    pub(super) fn from_bytes(raw: &[u8]) -> Result<Self> {
        if raw.len() < 4 {
            return Err(fmt_err("precompiled_charsmap too short"));
        }
        let trie_bytes = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
        if !trie_bytes.is_multiple_of(4) || 4 + trie_bytes > raw.len() {
            return Err(fmt_err(format!(
                "precompiled_charsmap invalid trie_size {trie_bytes} for {} bytes",
                raw.len()
            )));
        }
        let mut trie = Vec::with_capacity(trie_bytes / 4);
        for &chunk in raw[4..4 + trie_bytes].as_chunks::<4>().0 {
            trie.push(u32::from_le_bytes(chunk));
        }
        let normalized = raw[4 + trie_bytes..].to_vec();
        Ok(Self { trie, normalized })
    }

    /// SentencePiece Darts double-array trie `commonPrefixSearch` returning the longest
    /// replacement `(input_byte_len, replacement_str)` at `input.as_bytes()`, if any.
    pub(super) fn longest_match(&self, input: &[u8]) -> Option<(usize, &str)> {
        if self.trie.is_empty() || input.is_empty() {
            return None;
        }
        let mut unit = self.trie[0];
        let mut node_pos: usize = 0;
        let mut best: Option<(usize, usize)> = None;
        for (i, &b) in input.iter().enumerate() {
            let offset = Self::offset(unit);
            node_pos ^= offset ^ (b as usize);
            if node_pos >= self.trie.len() {
                break;
            }
            unit = self.trie[node_pos];
            if Self::label(unit) != (b as u32) {
                break;
            }
            if Self::has_leaf(unit) {
                let leaf_pos = node_pos ^ Self::offset(unit);
                if leaf_pos < self.trie.len() {
                    let val = Self::value(self.trie[leaf_pos]) as usize;
                    best = Some((i + 1, val));
                }
            }
        }
        let (matched_len, off) = best?;
        if off >= self.normalized.len() {
            return None;
        }
        let tail = &self.normalized[off..];
        let end = tail.iter().position(|&c| c == 0).unwrap_or(tail.len());
        let s = std::str::from_utf8(&tail[..end]).ok()?;
        Some((matched_len, s))
    }

    #[inline]
    fn offset(unit: u32) -> usize {
        ((unit >> 10) << ((unit & (1 << 9)) >> 6)) as usize
    }

    #[inline]
    fn label(unit: u32) -> u32 {
        unit & ((1u32 << 31) | 0xff)
    }

    #[inline]
    fn has_leaf(unit: u32) -> bool {
        ((unit >> 8) & 1) != 0
    }

    #[inline]
    fn value(unit: u32) -> u32 {
        unit & ((1u32 << 31) - 1)
    }

    fn normalize(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let bytes = text.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if let Some((len, repl)) = self.longest_match(&bytes[i..]) {
                out.push_str(repl);
                i += len;
            } else if let Some(c) = text[i..].chars().next() {
                out.push(c);
                i += c.len_utf8();
            } else {
                break;
            }
        }
        out
    }
}

#[derive(Clone, Debug)]
enum NormStep {
    Precompiled(PrecompiledMap),
    Nfc,
    ReplaceWhitespace,
    Replace { pattern: String, content: String },
    Strip { left: bool, right: bool },
}

#[derive(Clone, Debug)]
pub(super) struct Unigram {
    /// piece string -> (id, score)
    pieces: HashMap<String, (u32, f64)>,
    max_piece_bytes: usize,
    unk_id: u32,
    unk_score: f64,
    byte_fallback: bool,
    byte_ids: [Option<u32>; 256],
    norm_steps: Vec<NormStep>,
    whitespace_split: bool,
    replacement: char,
    add_prefix_space: bool,
    /// GGUF `"t5"` (the GGUF reference's UGM): its own normalisation of each plain fragment.
    gguf: Option<super::unigram_gguf::GgufNorm>,
}

impl Unigram {
    /// Parse a Hugging Face `tokenizer.json` if `model.type == "Unigram"`, returning `Ok(None)`
    /// otherwise so the caller falls through to BPE / WordPiece.
    pub(super) fn from_hf_json(j: &Json) -> Result<Option<Tokenizer>> {
        let Some(m) = j.get("model") else {
            return Ok(None);
        };
        if m.get("type").and_then(Json::as_str) != Some("Unigram") {
            return Ok(None);
        }
        let vocab_arr = m
            .get("vocab")
            .and_then(Json::as_array)
            .ok_or_else(|| fmt_err("Unigram model.vocab missing"))?;
        if vocab_arr.len() >= MAX_VOCAB {
            return Err(fmt_err(format!("Unigram vocab size {} exceeds {MAX_VOCAB}", vocab_arr.len())));
        }
        let unk_id = m
            .get("unk_id")
            .and_then(Json::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(0);
        let byte_fallback = m.get("byte_fallback").and_then(Json::as_bool).unwrap_or(false);

        let mut vocab = HashMap::with_capacity(vocab_arr.len());
        let mut id_to_token: Vec<Option<String>> = vec![None; vocab_arr.len()];
        let mut pieces: HashMap<String, (u32, f64)> = HashMap::with_capacity(vocab_arr.len());
        let mut max_piece_bytes = 0usize;
        let mut min_score = 0.0_f64;
        let mut byte_ids = [None; 256];

        for (idx, entry) in vocab_arr.iter().enumerate() {
            let Some([Json::String(tok), score_j]) = entry.as_array() else {
                return Err(fmt_err(format!("Unigram vocab[{idx}] must be [string, score]")));
            };
            let score = score_j
                .as_f64()
                .ok_or_else(|| fmt_err(format!("Unigram vocab[{idx}] score must be numeric")))?;
            let id = idx as u32;
            id_to_token[idx] = Some(tok.clone());
            vocab.entry(tok.clone()).or_insert(id);
            if !tok.is_empty() {
                if tok.len() > max_piece_bytes {
                    max_piece_bytes = tok.len();
                }
                if score < min_score {
                    min_score = score;
                }
                // Keep highest-scoring entry if duplicate pieces appear.
                pieces
                    .entry(tok.clone())
                    .and_modify(|e| {
                        if score > e.1 {
                            *e = (id, score);
                        }
                    })
                    .or_insert((id, score));
            }
            if let Some(b) = parse_byte_token(tok) {
                byte_ids[b as usize] = Some(id);
            }
        }

        let norm_steps = parse_normalizer(j.get("normalizer"))?;
        let (whitespace_split, replacement, add_prefix_space) = parse_pretokenizer(j.get("pre_tokenizer"))?;

        // Added tokens
        let mut added = Vec::new();
        let mut special_ids = HashSet::new();
        let mut verbatim_ids = HashSet::new();
        for t in j.get("added_tokens").and_then(Json::as_array).unwrap_or(&[]) {
            let content = t
                .get("content")
                .and_then(Json::as_str)
                .ok_or_else(|| fmt_err("added token without content"))?
                .to_string();
            let id = t
                .get("id")
                .and_then(Json::as_u64)
                .and_then(|x| u32::try_from(x).ok())
                .ok_or_else(|| fmt_err("added token id"))?;
            if content.is_empty() {
                return Err(fmt_err("empty added token"));
            }
            let special = t.get("special").and_then(Json::as_bool).unwrap_or(false);
            let normalized = t.get("normalized").and_then(Json::as_bool).unwrap_or(!special);
            let idx = id as usize;
            if idx >= MAX_VOCAB {
                return Err(fmt_err(format!("added token id {id} exceeds {MAX_VOCAB}")));
            }
            if id_to_token.len() <= idx {
                id_to_token.resize(idx + 1, None);
            }
            id_to_token[idx] = Some(content.clone());
            vocab.entry(content.clone()).or_insert(id);
            if special {
                special_ids.insert(id);
                verbatim_ids.insert(id);
            }
            added.push(AddedToken {
                match_content: content.clone(),
                content,
                id,
                normalized,
                lstrip: t.get("lstrip").and_then(Json::as_bool).unwrap_or(false),
                rstrip: t.get("rstrip").and_then(Json::as_bool).unwrap_or(false),
                user_defined: false,
            });
        }

        let mut added_by_first: HashMap<u8, Vec<usize>> = HashMap::new();
        let mut raw_added_by_first: HashMap<u8, Vec<usize>> = HashMap::new();
        let mut norm_added_by_first: HashMap<u8, Vec<usize>> = HashMap::new();
        for (i, t) in added.iter().enumerate() {
            added_by_first.entry(t.content.as_bytes()[0]).or_default().push(i);
            if t.normalized {
                norm_added_by_first.entry(t.match_content.as_bytes()[0]).or_default().push(i);
            } else {
                raw_added_by_first.entry(t.content.as_bytes()[0]).or_default().push(i);
            }
        }
        for v in added_by_first
            .values_mut()
            .chain(raw_added_by_first.values_mut())
            .chain(norm_added_by_first.values_mut())
        {
            v.sort_by(|&a, &b| added[b].content.len().cmp(&added[a].content.len()));
        }

        let mut templates = 0usize;
        let (prefix, suffix) = match j.get("post_processor") {
            None | Some(Json::Null) => (vec![], vec![]),
            Some(p) => super::load::post_processor(p, &mut templates)?,
        };

        let unigram = Unigram {
            pieces,
            max_piece_bytes,
            unk_id,
            unk_score: min_score - UNK_PENALTY,
            byte_fallback,
            byte_ids,
            norm_steps,
            whitespace_split,
            replacement,
            add_prefix_space,
            gguf: None,
        };

        let bc = byte_chars();
        let char_bytes = bc.iter().enumerate().map(|(i, &c)| (c, i as u8)).collect();

        Ok(Some(Tokenizer {
            instance_id: super::next_tokenizer_id(),
            vocab,
            id_to_token,
            merges: HashMap::new(),
            byte_ids: [None; 256],
            ignore_merges: false,
            nfc: false,
            split: None,
            classes: Classes::Hf,
            special_order: None,
            verbatim_ids,
            add_prefix_space: false,
            byte_level_regex: false,
            added,
            added_by_first,
            raw_added_by_first,
            norm_added_by_first,
            special_ids,
            empty_ids: HashSet::new(),
            byte_chars: bc,
            char_bytes,
            prefix,
            suffix,
            bos: None,
            spm_bpe: None,
            wordpiece: None,
            unigram: Some(unigram),
            chat_meta: Default::default(),
        }))
    }

    pub(super) fn normalize(&self, text: &str) -> String {
        let mut cur = text.to_string();
        for step in &self.norm_steps {
            cur = match step {
                NormStep::Precompiled(map) => map.normalize(&cur),
                NormStep::Nfc => nfc::normalize_nfc(&cur).into_owned(),
                NormStep::ReplaceWhitespace => collapse_whitespace(&cur),
                NormStep::Replace { pattern, content } => cur.replace(pattern.as_str(), content.as_str()),
                NormStep::Strip { left, right } => match (*left, *right) {
                    (true, true) => cur.trim().to_string(),
                    (true, false) => cur.trim_start().to_string(),
                    (false, true) => cur.trim_end().to_string(),
                    (false, false) => cur,
                },
            };
        }
        cur
    }

    pub(super) fn encode_plain(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        if let Some(g) = &self.gguf {
            self.viterbi(&g.normalize(text), out);
            return Ok(());
        }
        // HF Metaspace: replace ' ' with the replacement first, then prepend one only when the
        // piece does not already start with it (prepend_scheme "always")
        let prepend = |piece: &mut String, body: &str| {
            if self.add_prefix_space && !body.starts_with(self.replacement) {
                piece.push(self.replacement);
            }
        };
        if self.whitespace_split {
            for word in text.split_whitespace() {
                let mut piece = String::with_capacity(word.len() + 4);
                prepend(&mut piece, word);
                piece.push_str(word);
                self.viterbi(&piece, out);
            }
        } else {
            let replaced: String = text.chars().map(|c| if c == ' ' { self.replacement } else { c }).collect();
            let mut piece = String::with_capacity(replaced.len() + 4);
            prepend(&mut piece, &replaced);
            piece.push_str(&replaced);
            self.viterbi(&piece, out);
        }
        Ok(())
    }

    /// Exact Unigram Viterbi segmentation over UTF-8 byte boundaries of `s`.
    fn viterbi(&self, s: &str, out: &mut Vec<u32>) {
        let n = s.len();
        if n == 0 {
            return;
        }
        let mut best_score = vec![f64::NEG_INFINITY; n + 1];
        let mut prev_pos = vec![0usize; n + 1];
        let mut prev_id = vec![self.unk_id; n + 1];
        let mut is_unk = vec![false; n + 1];
        best_score[0] = 0.0;

        for (pos, ch) in s.char_indices() {
            let base = best_score[pos];
            if !base.is_finite() {
                continue;
            }
            let max_end = (pos + self.max_piece_bytes).min(n);
            // SentencePiece / HF: the unknown candidate covers this character whenever no
            // single-character piece does (even if longer pieces start here)
            let mut single_char_piece = false;
            let mut end = pos;
            // pieces are at most max_piece_bytes long; stop on a char boundary (never slice inside one)
            for c in s[pos..].chars() {
                end += c.len_utf8();
                if end > max_end {
                    break;
                }
                if let Some(&(id, score)) = self.pieces.get(&s[pos..end]) {
                    let cand = base + score;
                    if cand > best_score[end] {
                        best_score[end] = cand;
                        prev_pos[end] = pos;
                        prev_id[end] = id;
                        is_unk[end] = false;
                    }
                    single_char_piece |= end == pos + ch.len_utf8();
                }
            }
            if !single_char_piece {
                let next = pos + ch.len_utf8();
                let cand = base + self.unk_score;
                if cand > best_score[next] {
                    best_score[next] = cand;
                    prev_pos[next] = pos;
                    prev_id[next] = self.unk_id;
                    is_unk[next] = true;
                }
            }
        }

        // Backtrack
        let mut rev: Vec<(usize, usize, u32, bool)> = Vec::new();
        let mut cur = n;
        while cur > 0 {
            let p = prev_pos[cur];
            rev.push((p, cur, prev_id[cur], is_unk[cur]));
            cur = p;
        }
        rev.reverse();

        // Emit, fusing consecutive unknown spans (or expanding via byte_fallback).
        let mut prev_was_unk = false;
        for (start, end, id, unk) in rev {
            if unk {
                if self.byte_fallback {
                    for &b in &s.as_bytes()[start..end] {
                        if let Some(bid) = self.byte_ids[b as usize] {
                            out.push(bid);
                        } else if !prev_was_unk {
                            out.push(self.unk_id);
                            prev_was_unk = true;
                        }
                    }
                    prev_was_unk = false;
                } else if !prev_was_unk {
                    out.push(self.unk_id);
                    prev_was_unk = true;
                }
            } else {
                out.push(id);
                prev_was_unk = false;
            }
        }
    }

    pub(super) fn decode_token(&self, tok: &str, out: &mut Vec<u8>) {
        if self.byte_fallback
            && let Some(b) = parse_byte_token(tok)
        {
            out.push(b);
            return;
        }
        for c in tok.chars() {
            if c == self.replacement {
                out.push(b' ');
            } else {
                let mut buf = [0u8; 4];
                out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
            }
        }
    }

    pub(super) fn add_prefix_space(&self) -> bool {
        self.add_prefix_space
    }

    /// A GGUF `"t5"` Unigram: `pieces` (text -> (id, score)), the unknown id and score.
    pub(super) fn from_gguf_parts(
        pieces: HashMap<String, (u32, f64)>,
        unk_id: u32,
        unk_score: f64,
        norm: super::unigram_gguf::GgufNorm,
    ) -> Unigram {
        let max_piece_bytes = pieces.keys().map(String::len).max().unwrap_or(0);
        Unigram {
            pieces,
            max_piece_bytes,
            unk_id,
            unk_score,
            byte_fallback: false,
            byte_ids: [None; 256],
            norm_steps: vec![],
            whitespace_split: false,
            replacement: '▁',
            add_prefix_space: norm.add_space_prefix(),
            gguf: Some(norm),
        }
    }
}

fn parse_byte_token(tok: &str) -> Option<u8> {
    let b = tok.as_bytes();
    if b.len() == 6 && b[0] == b'<' && b[1] == b'0' && b[2] == b'x' && b[5] == b'>' {
        let hex = std::str::from_utf8(&b[3..5]).ok()?;
        u8::from_str_radix(hex, 16).ok()
    } else {
        None
    }
}

fn collapse_whitespace(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_ws = false;
    for c in s.chars() {
        if c.is_whitespace() {
            if !prev_ws {
                out.push(' ');
                prev_ws = true;
            }
        } else {
            out.push(c);
            prev_ws = false;
        }
    }
    out
}

fn parse_normalizer(n: Option<&Json>) -> Result<Vec<NormStep>> {
    let Some(n) = n.filter(|v| !v.is_null()) else {
        return Ok(vec![]);
    };
    let mut steps = Vec::new();
    match n.get("type").and_then(Json::as_str) {
        Some("Precompiled") => {
            if let Some(b64) = n.get("precompiled_charsmap").and_then(Json::as_str)
                && !b64.is_empty()
            {
                steps.push(NormStep::Precompiled(PrecompiledMap::from_base64(b64)?));
            }
        }
        Some("NFC") => steps.push(NormStep::Nfc),
        Some("Replace") => {
            let content = n.get("content").and_then(Json::as_str).unwrap_or("").to_string();
            if let Some(pat) = n.get("pattern") {
                if let Some(s) = pat.get("String").and_then(Json::as_str) {
                    steps.push(NormStep::Replace { pattern: s.to_string(), content });
                } else if let Some(r) = pat.get("Regex").and_then(Json::as_str)
                    && (r == " {2,}" || r == "\\s+")
                    && content == " "
                {
                    steps.push(NormStep::ReplaceWhitespace);
                }
            }
        }
        Some("Strip") => {
            let left = n.get("strip_left").and_then(Json::as_bool).unwrap_or(true);
            let right = n.get("strip_right").and_then(Json::as_bool).unwrap_or(true);
            steps.push(NormStep::Strip { left, right });
        }
        Some("Sequence") => {
            for item in n.get("normalizers").and_then(Json::as_array).unwrap_or(&[]) {
                steps.extend(parse_normalizer(Some(item))?);
            }
        }
        other => return Err(unsupported(format!("Unigram normalizer {other:?}"))),
    }
    Ok(steps)
}

fn parse_pretokenizer(pt: Option<&Json>) -> Result<(bool, char, bool)> {
    let Some(pt) = pt.filter(|v| !v.is_null()) else {
        return Ok((false, '▁', true));
    };
    let mut ws_split = false;
    let mut replacement = '▁';
    let mut add_prefix_space = true;

    let mut visit = |node: &Json| -> Result<()> {
        match node.get("type").and_then(Json::as_str) {
            Some("WhitespaceSplit") => ws_split = true,
            Some("Metaspace") => {
                if let Some(r) = node.get("replacement").and_then(Json::as_str)
                    && let Some(c) = r.chars().next()
                {
                    replacement = c;
                }
                if let Some(b) = node.get("add_prefix_space").and_then(Json::as_bool) {
                    add_prefix_space = b;
                } else if let Some(s) = node.get("prepend_scheme").and_then(Json::as_str) {
                    add_prefix_space = s != "never";
                }
            }
            other => return Err(unsupported(format!("Unigram pre_tokenizer {other:?}"))),
        }
        Ok(())
    };

    if pt.get("type").and_then(Json::as_str) == Some("Sequence") {
        for item in pt.get("pretokenizers").and_then(Json::as_array).unwrap_or(&[]) {
            visit(item)?;
        }
    } else {
        visit(pt)?;
    }
    Ok((ws_split, replacement, add_prefix_space))
}

pub(crate) fn decode_base64(input: &str) -> std::result::Result<Vec<u8>, &'static str> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in input.bytes() {
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' | b'\n' | b'\r' | b' ' | b'\t' => continue,
            _ => return Err("invalid base64 character"),
        };
        buf = (buf << 6) | (val as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
        }
    }
    Ok(out)
}
