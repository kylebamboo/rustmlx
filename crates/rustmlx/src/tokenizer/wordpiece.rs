//! BERT / `nomic-bert` WordPiece tokenizer: normalise, pre-tokenise, encode and decode.
//! Construction from Hugging Face `tokenizer.json` (`"model": {"type": "WordPiece"}`) and GGUF
//! `VOCAB_TYPE_WPM` (`"tokenizer.ggml.model" = "bert"` / `"wpm"`) lives in `wordpiece_load.rs`.

use super::wordpiece_tables::{UNICODE_CTRL, UNICODE_MN, UNICODE_PUNC};
use super::nfc;
use crate::Result;
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub(super) enum WordPieceMode {
    /// Hugging Face `WordPiece`: word-initial tokens bare, continuations prefixed with `prefix`
    /// (default `"##"`), words over `max_input_chars_per_word` emit `unk_id`.
    Hf { prefix: String, max_input_chars_per_word: usize },
    /// GGUF reference `VOCAB_TYPE_WPM`: word-initial tokens prefixed with `▁` (`U+2581`),
    /// continuation tokens bare (`##` stripped), bounded by `max_token_len` bytes.
    GgufPhantom { max_token_len: usize },
}

#[derive(Clone, Debug)]
pub(super) struct BertNormConfig {
    pub clean_text: bool,
    pub handle_chinese_chars: bool,
    pub lowercase: bool,
    pub strip_accents: bool,
    pub nfc: bool,
    /// HF `BertNormalizer` strips `Mn`; GGUF reference WPM strips all `\p{M}` (`unicode_tables::MARK`).
    pub strip_all_marks: bool,
}

#[derive(Clone, Debug)]
pub(super) struct WordPiece {
    pub unk_id: u32,
    pub norm: BertNormConfig,
    pub split_punctuation: bool,
    pub mode: WordPieceMode,
    pub decoder_prefix: String,
    pub cleanup: bool,
}

fn in_ranges(t: &[(u32, u32)], c: char) -> bool {
    let cp = c as u32;
    t.binary_search_by(|&(lo, hi)| {
        if hi < cp {
            std::cmp::Ordering::Less
        } else if lo > cp {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    })
    .is_ok()
}

#[inline]
fn is_bert_whitespace(c: char) -> bool {
    matches!(
        c as u32,
        0x09 | 0x0A | 0x0D | 0x20 | 0xA0 | 0x1680 | 0x2000..=0x200A | 0x202F | 0x205F | 0x3000
    )
}

#[inline]
fn is_bert_control(c: char) -> bool {
    !matches!(c, '\t' | '\n' | '\r') && (c.is_control() || in_ranges(UNICODE_CTRL, c))
}

#[inline]
fn is_chinese_char(c: char) -> bool {
    matches!(
        c as u32,
        0x4E00..=0x9FFF
            | 0x3400..=0x4DBF
            | 0x20000..=0x2A6DF
            | 0x2A700..=0x2B73F
            | 0x2B740..=0x2B81F
            | 0x2B920..=0x2CEAF
            | 0xF900..=0xFAFF
            | 0x2F800..=0x2FA1F
    )
}

#[inline]
fn is_bert_punc(c: char) -> bool {
    c.is_ascii_punctuation() || in_ranges(UNICODE_PUNC, c)
}

impl WordPiece {
    pub(super) fn normalize(&self, text: &str) -> String {
        let mut s = if self.norm.nfc { nfc::normalize_nfc(text).into_owned() } else { text.to_string() };
        if self.norm.clean_text || self.norm.handle_chinese_chars {
            let mut cleaned = String::with_capacity(s.len() + 8);
            for c in s.chars() {
                if self.norm.clean_text {
                    if c == '\0' || c == '\u{FFFD}' || is_bert_control(c) {
                        continue;
                    }
                    if is_bert_whitespace(c) {
                        cleaned.push(' ');
                        continue;
                    }
                }
                if self.norm.handle_chinese_chars && is_chinese_char(c) {
                    cleaned.push(' ');
                    cleaned.push(c);
                    cleaned.push(' ');
                } else {
                    cleaned.push(c);
                }
            }
            s = cleaned;
        }
        if self.norm.lowercase {
            s = s.chars().flat_map(char::to_lowercase).collect();
        }
        if self.norm.strip_accents {
            let nfd = nfc::decompose_nfd(&s);
            s = nfd
                .chars()
                .filter(|&c| {
                    if self.norm.strip_all_marks {
                        !in_ranges(super::unicode_tables::MARK, c)
                    } else {
                        !in_ranges(UNICODE_MN, c)
                    }
                })
                .collect();
        }
        s
    }

    pub(super) fn pre_tokenize_words<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let mut words = Vec::new();
        let mut ws_start: Option<usize> = None;
        for (idx, c) in text.char_indices() {
            if is_bert_whitespace(c) || c.is_whitespace() {
                if let Some(st) = ws_start.take() {
                    words.push(&text[st..idx]);
                }
            } else if self.split_punctuation && is_bert_punc(c) {
                if let Some(st) = ws_start.take() {
                    words.push(&text[st..idx]);
                }
                words.push(&text[idx..idx + c.len_utf8()]);
            } else if ws_start.is_none() {
                ws_start = Some(idx);
            }
        }
        if let Some(st) = ws_start {
            words.push(&text[st..]);
        }
        words
    }

    pub(super) fn encode_plain(&self, text: &str, vocab: &HashMap<String, u32>, ids: &mut Vec<u32>) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        let mut buf = String::new();
        let mut sub_ids = Vec::new();
        for word in self.pre_tokenize_words(text) {
            if word.is_empty() {
                continue;
            }
            sub_ids.clear();
            match &self.mode {
                WordPieceMode::Hf { prefix, max_input_chars_per_word } => {
                    if word.chars().count() > *max_input_chars_per_word {
                        ids.push(self.unk_id);
                        continue;
                    }
                    let mut start = 0usize;
                    let mut failed = false;
                    while start < word.len() {
                        let mut matched = None;
                        for (off, ch) in word[start..].char_indices().rev() {
                            let end = start + off + ch.len_utf8();
                            let key = if start == 0 {
                                &word[start..end]
                            } else {
                                buf.clear();
                                buf.push_str(prefix);
                                buf.push_str(&word[start..end]);
                                buf.as_str()
                            };
                            if let Some(&id) = vocab.get(key) {
                                matched = Some((id, end));
                                break;
                            }
                        }
                        match matched {
                            Some((id, end)) => {
                                sub_ids.push(id);
                                start = end;
                            }
                            None => {
                                failed = true;
                                break;
                            }
                        }
                    }
                    if failed {
                        ids.push(self.unk_id);
                    } else {
                        ids.extend_from_slice(&sub_ids);
                    }
                }
                WordPieceMode::GgufPhantom { max_token_len } => {
                    buf.clear();
                    buf.push('\u{2581}');
                    buf.push_str(word);
                    let n = buf.len();
                    let mut i = 0usize;
                    let mut failed = false;
                    while i < n {
                        let cap = n.min(i.saturating_add(*max_token_len + 1));
                        let mut j = cap;
                        while j > i && !buf.is_char_boundary(j) {
                            j -= 1;
                        }
                        let mut matched = None;
                        for (off, ch) in buf[i..j].char_indices().rev() {
                            let end = i + off + ch.len_utf8();
                            if let Some(&id) = vocab.get(&buf[i..end]) {
                                matched = Some((id, end));
                                break;
                            }
                        }
                        match matched {
                            Some((id, end)) => {
                                sub_ids.push(id);
                                i = end;
                            }
                            None => {
                                failed = true;
                                break;
                            }
                        }
                    }
                    if failed {
                        ids.push(self.unk_id);
                    } else {
                        ids.extend_from_slice(&sub_ids);
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn decode_tokens(&self, pieces: &[(&str, bool)]) -> Vec<u8> {
        let mut s = String::new();
        match &self.mode {
            WordPieceMode::Hf { .. } => {
                for (idx, &(tok, is_verbatim)) in pieces.iter().enumerate() {
                    if idx == 0 {
                        s.push_str(tok);
                    } else if !is_verbatim && let Some(rest) = tok.strip_prefix(&self.decoder_prefix) {
                        s.push_str(rest);
                    } else {
                        s.push(' ');
                        s.push_str(tok);
                    }
                }
            }
            WordPieceMode::GgufPhantom { .. } => {
                for &(tok, is_verbatim) in pieces {
                    if is_verbatim {
                        s.push_str(tok);
                    } else {
                        for c in tok.chars() {
                            s.push(if c == '\u{2581}' { ' ' } else { c });
                        }
                    }
                }
                if s.starts_with(' ') {
                    s.remove(0);
                }
            }
        }
        if self.cleanup {
            for (pat, rep) in [
                (" .", "."),
                (" ?", "?"),
                (" !", "!"),
                (" ,", ","),
                (" ' ", "'"),
                (" n't", "n't"),
                (" 'm", "'m"),
                (" 's", "'s"),
                (" 've", "'ve"),
                (" 're", "'re"),
            ] {
                if s.contains(pat) {
                    s = s.replace(pat, rep);
                }
            }
        }
        s.into_bytes()
    }
}
