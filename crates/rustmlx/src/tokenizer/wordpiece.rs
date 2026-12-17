//! BERT / `nomic-bert` WordPiece tokenizer supporting Hugging Face `tokenizer.json`
//! (`"model": {"type": "WordPiece"}`) and GGUF `LLAMA_VOCAB_TYPE_WPM`
//! (`"tokenizer.ggml.model" = "bert"` / `"wpm"`).

use super::wordpiece_tables::{UNICODE_CTRL, UNICODE_MN, UNICODE_PUNC};
use super::{AddedToken, Classes, MAX_VOCAB, Tokenizer, byte_chars, fmt_err, nfc, unsupported};
use crate::gguf::{Header, Value};
use crate::json::Json;
use crate::{Error, Result};
use std::collections::{HashMap, HashSet};

const TYPE_UNKNOWN: i32 = 2;
const TYPE_CONTROL: i32 = 3;
const TYPE_USER_DEFINED: i32 = 4;
const TYPE_UNUSED: i32 = 5;

fn gguf_ferr(m: impl std::fmt::Display) -> Error {
    Error::Format(format!("GGUF tokenizer: {m}"))
}

#[derive(Clone, Debug)]
pub(super) enum WordPieceMode {
    /// Hugging Face `WordPiece`: word-initial tokens bare, continuations prefixed with `prefix`
    /// (default `"##"`), words over `max_input_chars_per_word` emit `unk_id`.
    Hf { prefix: String, max_input_chars_per_word: usize },
    /// llama.cpp GGUF `LLAMA_VOCAB_TYPE_WPM`: word-initial tokens prefixed with `▁` (`U+2581`),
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
    /// HF `BertNormalizer` strips `Mn`; llama.cpp WPM strips all `\p{M}` (`unicode_tables::MARK`).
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

    /// Build a `Tokenizer` when `tokenizer.json` has `"model": {"type": "WordPiece"}`.
    pub(super) fn from_hf_json(j: &Json) -> Result<Option<Tokenizer>> {
        let get = |k: &str| j.get(k).unwrap_or(&Json::Null);
        let m = get("model");
        if m.get("type").and_then(Json::as_str) != Some("WordPiece") {
            return Ok(None);
        }
        let norm = parse_hf_normalizer(get("normalizer"))?;
        let split_punctuation = parse_hf_pretokenizer(get("pre_tokenizer"))?;
        let (decoder_prefix, cleanup) = parse_hf_decoder(get("decoder"), m)?;

        let prefix_str = match m.get("continuing_subword_prefix").filter(|v| !v.is_null()) {
            None => "##".to_string(),
            Some(v) => v.as_str().ok_or_else(|| fmt_err("continuing_subword_prefix must be a string"))?.to_string(),
        };
        let max_chars = match m.get("max_input_chars_per_word").filter(|v| !v.is_null()) {
            None => 100usize,
            Some(v) => v
                .as_u64()
                .and_then(|x| usize::try_from(x).ok())
                .filter(|&x| x > 0)
                .ok_or_else(|| fmt_err("max_input_chars_per_word must be a positive integer"))?,
        };
        let unk_tok = match m.get("unk_token").filter(|v| !v.is_null()) {
            None => "[UNK]",
            Some(v) => v.as_str().ok_or_else(|| fmt_err("WordPiece unk_token must be a string"))?,
        };

        let mut vocab = HashMap::new();
        let mut id_to_token: Vec<Option<String>> = Vec::new();
        let put = |id_to_token: &mut Vec<Option<String>>, id: u32, s: &str| -> Result<()> {
            let i = id as usize;
            if i >= MAX_VOCAB {
                return Err(fmt_err(format!("token id {id} exceeds {MAX_VOCAB}")));
            }
            if id_to_token.len() <= i {
                id_to_token.resize(i + 1, None);
            }
            if id_to_token[i].as_deref().is_some_and(|old| old != s) {
                return Err(fmt_err(format!("id {id} assigned to two tokens")));
            }
            id_to_token[i] = Some(s.to_string());
            Ok(())
        };
        for (tok, id) in m.get("vocab").and_then(Json::as_object).ok_or_else(|| fmt_err("model.vocab missing"))? {
            let id = id.as_u64().and_then(|x| u32::try_from(x).ok()).ok_or_else(|| fmt_err(format!("vocab id of {tok:?}")))?;
            put(&mut id_to_token, id, tok)?;
            vocab.insert(tok.clone(), id);
        }

        let flag = |x: &Json, k: &str| x.get(k).and_then(Json::as_bool).unwrap_or(false);
        let mut added = Vec::new();
        let mut special_ids = HashSet::new();
        let mut verbatim_ids = HashSet::new();
        let wp_tmp = WordPiece {
            unk_id: 0,
            norm: norm.clone(),
            split_punctuation,
            mode: WordPieceMode::Hf { prefix: prefix_str.clone(), max_input_chars_per_word: max_chars },
            decoder_prefix: decoder_prefix.clone(),
            cleanup,
        };
        for t in get("added_tokens").as_array().unwrap_or(&[]) {
            let content = t.get("content").and_then(Json::as_str).ok_or_else(|| fmt_err("added token without content"))?.to_string();
            let id = t.get("id").and_then(Json::as_u64).and_then(|x| u32::try_from(x).ok()).ok_or_else(|| fmt_err("added token id"))?;
            if ["single_word", "lstrip", "rstrip"].iter().any(|k| flag(t, k)) {
                return Err(unsupported(format!("added token {content:?} uses single_word/lstrip/rstrip")));
            }
            if content.is_empty() {
                return Err(fmt_err("empty added token"));
            }
            let special = flag(t, "special");
            let normalized = t.get("normalized").and_then(Json::as_bool).unwrap_or(!special);
            put(&mut id_to_token, id, &content)?;
            if special {
                special_ids.insert(id);
            }
            verbatim_ids.insert(id);
            let match_content = if normalized { wp_tmp.normalize(&content) } else { content.clone() };
            if match_content.is_empty() {
                return Err(fmt_err("empty normalized added token"));
            }
            added.push(AddedToken { content, match_content, id, normalized, user_defined: false });
        }
        let unk_id = vocab
            .get(unk_tok)
            .copied()
            .or_else(|| added.iter().find(|t| t.content == unk_tok).map(|t| t.id))
            .ok_or_else(|| fmt_err(format!("WordPiece unk_token {unk_tok:?} not in vocab")))?;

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
        for v in added_by_first.values_mut() {
            v.sort_by_key(|&i| std::cmp::Reverse(added[i].content.len()));
        }
        for v in raw_added_by_first.values_mut() {
            v.sort_by_key(|&i| std::cmp::Reverse(added[i].content.len()));
        }
        for v in norm_added_by_first.values_mut() {
            v.sort_by_key(|&i| std::cmp::Reverse(added[i].match_content.len()));
        }

        let mut templates = 0usize;
        let (prefix, suffix) = parse_hf_post_processor(get("post_processor"), &mut templates)?;
        let bc = byte_chars();
        let char_bytes = bc.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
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
            wordpiece: Some(WordPiece {
                unk_id,
                norm,
                split_punctuation,
                mode: WordPieceMode::Hf { prefix: prefix_str, max_input_chars_per_word: max_chars },
                decoder_prefix,
                cleanup,
            }),
            chat_meta: super::ChatTemplateMeta::default(),
        }))
    }

    /// BOS decision for GGUF `"bert"` / `"wpm"` tokenizers (`[CLS]` default id `101`, `add_bos` default `true`).
    pub(super) fn gguf_bos(h: &Header) -> Result<Option<Option<u32>>> {
        let get = |k: &str| h.metadata.iter().find(|(key, _)| key == k).map(|(_, v)| v);
        let Some(model) = get("tokenizer.ggml.model").and_then(Value::as_str) else {
            return Ok(None);
        };
        if model != "bert" && model != "wpm" {
            return Ok(None);
        }
        let add_bos = match get("tokenizer.ggml.add_bos_token") {
            None => true,
            Some(v) => v.as_bool().ok_or_else(|| Error::Format("GGUF tokenizer: tokenizer.ggml.add_bos_token must be a bool".into()))?,
        };
        if !add_bos {
            return Ok(Some(None));
        }
        let n = get("tokenizer.ggml.tokens")
            .and_then(Value::as_array)
            .map(|a| a.len())
            .ok_or_else(|| Error::Format("GGUF tokenizer: tokenizer.ggml.tokens must be an array".into()))?;
        let id_of = |k: &str| -> Result<Option<u32>> {
            match get(k) {
                None => Ok(None),
                Some(v) => v
                    .as_u64()
                    .and_then(|x| u32::try_from(x).ok())
                    .map(Some)
                    .ok_or_else(|| Error::Format(format!("GGUF tokenizer: {k} must be a token id"))),
            }
        };
        let cls = id_of("tokenizer.ggml.bos_token_id")?
            .filter(|&i| (i as usize) < n)
            .or_else(|| id_of("tokenizer.ggml.cls_token_id").ok().flatten().filter(|&i| (i as usize) < n))
            .unwrap_or(101);
        if cls as usize >= n {
            return Err(Error::Format("GGUF tokenizer: CLS/BOS token id outside the vocabulary".into()));
        }
        Ok(Some(Some(cls)))
    }

    /// Build a GGUF `LLAMA_VOCAB_TYPE_WPM` (`"bert"` / `"wpm"`) tokenizer.
    pub(super) fn from_gguf_header(h: &Header) -> Result<Option<Tokenizer>> {
        let get = |k: &str| h.metadata.iter().find(|(key, _)| key == k).map(|(_, v)| v);
        let Some(model) = get("tokenizer.ggml.model").and_then(Value::as_str) else {
            return Ok(None);
        };
        if model != "bert" && model != "wpm" {
            return Ok(None);
        }
        let tokens = get("tokenizer.ggml.tokens")
            .and_then(Value::as_array)
            .and_then(|a| a.as_strings())
            .ok_or_else(|| gguf_ferr("tokenizer.ggml.tokens must be an array of strings"))?;
        let n = tokens.len();
        if n == 0 || n > MAX_VOCAB {
            return Err(gguf_ferr(format!("{n} tokens (1 to {MAX_VOCAB} supported)")));
        }
        let types: Vec<i32> = match get("tokenizer.ggml.token_type") {
            None => vec![1; n],
            Some(v) => {
                let t = v.as_array().and_then(|a| a.as_i32s()).ok_or_else(|| gguf_ferr("tokenizer.ggml.token_type must be an array of i32"))?;
                if t.len() != n {
                    return Err(gguf_ferr(format!("{} token types for {n} tokens", t.len())));
                }
                t.to_vec()
            }
        };
        let vocab: HashMap<String, u32> = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let id_key = |k: &str| -> Result<Option<u32>> {
            match get(k) {
                None => Ok(None),
                Some(v) => v.as_u64().and_then(|x| u32::try_from(x).ok()).map(Some).ok_or_else(|| gguf_ferr(format!("{k} must be a token id"))),
            }
        };
        let flag = |k: &str, default: bool| -> Result<bool> {
            match get(k) {
                None => Ok(default),
                Some(v) => v.as_bool().ok_or_else(|| gguf_ferr(format!("{k} must be a bool"))),
            }
        };
        let in_vocab = |id: Option<u32>| id.filter(|&i| (i as usize) < n);
        let bos = Self::gguf_bos(h)?.flatten();
        // llama.cpp spells the key `tokenizer.ggml.seperator_token_id` (with 'e'); accept both.
        let sep = in_vocab(id_key("tokenizer.ggml.seperator_token_id")?)
            .or_else(|| in_vocab(id_key("tokenizer.ggml.separator_token_id").ok().flatten()))
            .or_else(|| in_vocab(id_key("tokenizer.ggml.eos_token_id").ok().flatten()))
            .unwrap_or(102);
        let add_sep = flag("tokenizer.ggml.add_sep_token", true)?;
        if add_sep && sep as usize >= n {
            return Err(gguf_ferr("SEP token id outside the vocabulary"));
        }
        let unk_id = in_vocab(id_key("tokenizer.ggml.unknown_token_id")?)
            .or_else(|| vocab.get("[UNK]").copied())
            .unwrap_or(100);
        if unk_id as usize >= n {
            return Err(gguf_ferr("UNK token id outside the vocabulary"));
        }
        let lowercase = flag("tokenizer.ggml.normalizer.lowercase", true)?;
        let strip_accents = flag("tokenizer.ggml.normalizer.strip_accents", lowercase)?;
        let clean_spaces = flag("tokenizer.ggml.clean_spaces", true)?;

        let mut added = Vec::new();
        for (i, t) in tokens.iter().enumerate() {
            if matches!(types[i], TYPE_CONTROL | TYPE_USER_DEFINED | TYPE_UNKNOWN) && !t.is_empty() {
                added.push(AddedToken {
                    content: t.clone(),
                    match_content: t.clone(),
                    id: i as u32,
                    normalized: false,
                    user_defined: types[i] == TYPE_USER_DEFINED,
                });
            }
        }
        added.sort_by(|a, b| b.content.len().cmp(&a.content.len()).then(a.id.cmp(&b.id)));
        let order: Vec<usize> = (0..added.len()).collect();
        let mut added_by_first: HashMap<u8, Vec<usize>> = HashMap::new();
        for (i, t) in added.iter().enumerate() {
            added_by_first.entry(t.content.as_bytes()[0]).or_default().push(i);
        }
        let special_ids: HashSet<u32> = (0..n as u32).filter(|&i| matches!(types[i as usize], TYPE_CONTROL | TYPE_UNKNOWN)).collect();
        let empty_ids: HashSet<u32> = (0..n as u32).filter(|&i| types[i as usize] == TYPE_UNUSED).collect();
        let verbatim_ids: HashSet<u32> = added.iter().map(|t| t.id).collect();

        // Detect llama.cpp `▁`-prefixed WPM tokens vs raw HF `##`-prefixed tokens.
        let has_phantom = tokens
            .iter()
            .zip(&types)
            .any(|(t, &ty)| !matches!(ty, TYPE_CONTROL | TYPE_UNKNOWN) && t.starts_with('\u{2581}'));
        let max_token_len = tokens.iter().map(String::len).max().unwrap_or(0);
        let mode = if has_phantom {
            WordPieceMode::GgufPhantom { max_token_len }
        } else {
            WordPieceMode::Hf { prefix: "##".into(), max_input_chars_per_word: usize::MAX }
        };
        let bc = byte_chars();
        let char_bytes = bc.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        Ok(Some(Tokenizer {
            instance_id: super::next_tokenizer_id(),
            vocab,
            id_to_token: tokens.iter().map(|t| Some(t.clone())).collect(),
            merges: HashMap::new(),
            byte_ids: [None; 256],
            ignore_merges: false,
            nfc: false,
            split: None,
            classes: Classes::LlamaCpp,
            special_order: Some(order),
            verbatim_ids,
            add_prefix_space: false,
            byte_level_regex: false,
            added,
            added_by_first,
            raw_added_by_first: HashMap::new(),
            norm_added_by_first: HashMap::new(),
            special_ids,
            empty_ids,
            byte_chars: bc,
            char_bytes,
            prefix: bos.into_iter().collect(),
            suffix: if add_sep { vec![sep] } else { vec![] },
            bos,
            spm_bpe: None,
            wordpiece: Some(WordPiece {
                unk_id,
                norm: BertNormConfig {
                    clean_text: true,
                    handle_chinese_chars: true,
                    lowercase,
                    strip_accents,
                    nfc: false,
                    strip_all_marks: true,
                },
                split_punctuation: true,
                mode,
                decoder_prefix: "##".into(),
                cleanup: clean_spaces,
            }),
            chat_meta: super::gguf::extract_gguf_chat_meta(h, tokens),
        }))
    }
}

fn parse_hf_normalizer(n: &Json) -> Result<BertNormConfig> {
    let mut cfg = BertNormConfig {
        clean_text: false,
        handle_chinese_chars: false,
        lowercase: false,
        strip_accents: false,
        nfc: false,
        strip_all_marks: false,
    };
    fn apply(n: &Json, cfg: &mut BertNormConfig) -> Result<()> {
        if n.is_null() {
            return Ok(());
        }
        let opt_bool = |k: &str, default: bool| -> Result<bool> {
            match n.get(k).filter(|v| !v.is_null()) {
                None => Ok(default),
                Some(v) => v.as_bool().ok_or_else(|| fmt_err(format!("normalizer {k} must be a bool"))),
            }
        };
        match n.get("type").and_then(Json::as_str) {
            Some("BertNormalizer") => {
                cfg.clean_text = opt_bool("clean_text", true)?;
                cfg.handle_chinese_chars = opt_bool("handle_chinese_chars", true)?;
                cfg.lowercase = opt_bool("lowercase", true)?;
                cfg.strip_accents = opt_bool("strip_accents", cfg.lowercase)?;
            }
            Some("Lowercase") => cfg.lowercase = true,
            Some("StripAccents") => cfg.strip_accents = true,
            Some("NFD") => {}
            Some("NFC") => cfg.nfc = true,
            Some("Sequence") => {
                for item in n.get("normalizers").and_then(Json::as_array).ok_or_else(|| fmt_err("Sequence normalizers missing"))? {
                    apply(item, cfg)?;
                }
            }
            _ => return Err(unsupported(format!("WordPiece normalizer {}", n.to_json()))),
        }
        Ok(())
    }
    apply(n, &mut cfg)?;
    Ok(cfg)
}

fn parse_hf_pretokenizer(pt: &Json) -> Result<bool> {
    if pt.is_null() {
        return Ok(true);
    }
    match pt.get("type").and_then(Json::as_str) {
        Some("BertPreTokenizer" | "Whitespace") => Ok(true),
        Some("WhitespaceSplit") => Ok(false),
        Some("Sequence") => {
            let mut punc = false;
            for item in pt.get("pretokenizers").and_then(Json::as_array).ok_or_else(|| fmt_err("Sequence pretokenizers missing"))? {
                punc |= parse_hf_pretokenizer(item)?;
            }
            Ok(punc)
        }
        _ => Err(unsupported(format!("WordPiece pre_tokenizer {}", pt.to_json()))),
    }
}

fn parse_hf_decoder(d: &Json, m: &Json) -> Result<(String, bool)> {
    let default_prefix = m
        .get("continuing_subword_prefix")
        .and_then(Json::as_str)
        .unwrap_or("##")
        .to_string();
    if d.is_null() {
        return Ok((default_prefix, true));
    }
    match d.get("type").and_then(Json::as_str) {
        Some("WordPiece") => {
            let prefix = match d.get("prefix").filter(|v| !v.is_null()) {
                None => default_prefix,
                Some(v) => v.as_str().ok_or_else(|| fmt_err("WordPiece decoder prefix must be a string"))?.to_string(),
            };
            let cleanup = match d.get("cleanup").filter(|v| !v.is_null()) {
                None => true,
                Some(v) => v.as_bool().ok_or_else(|| fmt_err("WordPiece decoder cleanup must be a bool"))?,
            };
            Ok((prefix, cleanup))
        }
        _ => Err(unsupported(format!("WordPiece decoder {}", d.to_json()))),
    }
}

fn parse_hf_post_processor(p: &Json, templates: &mut usize) -> Result<(Vec<u32>, Vec<u32>)> {
    if p.get("type").and_then(Json::as_str) == Some("BertProcessing") {
        let pair_id = |k: &str| -> Result<u32> {
            let arr = p.get(k).and_then(Json::as_array).ok_or_else(|| fmt_err(format!("BertProcessing {k} missing")))?;
            arr.get(1)
                .and_then(Json::as_u64)
                .and_then(|x| u32::try_from(x).ok())
                .ok_or_else(|| fmt_err(format!("BertProcessing {k} id")))
        };
        return Ok((vec![pair_id("cls")?], vec![pair_id("sep")?]));
    }
    super::load::post_processor(p, templates)
}
