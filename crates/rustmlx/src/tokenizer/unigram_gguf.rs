//! GGUF `tokenizer.ggml.model = "t5"` (the GGUF reference's UGM vocabulary: T5 / Flan-T5 /
//! GTR-T5 encoders, XLM-RoBERTa / BGE-M3 GGUFs): token texts, scores and types, the
//! SentencePiece `precompiled_charsmap`, and the reference's normalisation flags
//! (`add_space_prefix`, `remove_extra_whitespaces`; whitespace escaped as `▁`).
//!
//! Semantics follow the GGUF reference's UGM tokenizer: special tokens (control, unknown,
//! user-defined) are split out first; each plain fragment is normalised prefix by prefix
//! (user-defined token text verbatim, else the charsmap's longest replacement, else one
//! UTF-8 character) with the space rules below, then segmented by the shared Unigram Viterbi
//! (`f64` sums of the `f32` scores; user-defined pieces score `0`; the unknown candidate,
//! `min(normal scores) - 10`, covers a character no single-character piece covers;
//! consecutive unknowns fused). BOS is not added by default, EOS is (`</s>`, id 1).

use super::gguf::{TYPE_CONTROL, TYPE_NORMAL, TYPE_UNKNOWN, TYPE_UNUSED, TYPE_USER_DEFINED, can_overlap, ferr};
use super::unigram::{PrecompiledMap, Unigram};
use super::{AddedToken, Classes, MAX_VOCAB, Tokenizer, byte_chars, unsupported};
use crate::Result;
use crate::gguf::{ArrayValue, Header, Value};
use std::collections::{HashMap, HashSet};

const UNK_PENALTY: f32 = 10.0;

/// The GGUF reference's UGM normalisation of one plain-text fragment.
#[derive(Clone, Debug)]
pub(super) struct GgufNorm {
    charsmap: Option<PrecompiledMap>,
    /// User-defined token texts, longest first (matched verbatim before the charsmap).
    user_defined: Vec<String>,
    add_space_prefix: bool,
    merge_spaces: bool,
}

impl GgufNorm {
    pub(super) fn add_space_prefix(&self) -> bool {
        self.add_space_prefix
    }

    /// One normalised prefix of `s`: (replacement text, input bytes consumed).
    fn prefix<'a>(&'a self, s: &'a str) -> (&'a str, usize) {
        if let Some(u) = self.user_defined.iter().find(|u| s.starts_with(u.as_str())) {
            return (&s[..u.len()], u.len());
        }
        if let Some((len, rep)) = self.charsmap.as_ref().and_then(|m| m.longest_match(s.as_bytes())) {
            return (rep, len);
        }
        let n = s.chars().next().map_or(1, char::len_utf8);
        (&s[..n], n)
    }

    /// Spaces become `▁`; one `▁` before the first non-space run when `add_space_prefix`;
    /// with `remove_extra_whitespaces`, every run of spaces collapses into the `▁` that
    /// starts the next word (leading and trailing spaces dropped).
    pub(super) fn normalize(&self, text: &str) -> String {
        const SPACE: char = '▁';
        let mut out = String::with_capacity(text.len() * 3);
        let (mut prepended, mut in_word) = (false, false);
        let mut i = 0;
        while i < text.len() {
            let (rep, used) = self.prefix(&text[i..]);
            for c in rep.chars() {
                if c != ' ' {
                    if !in_word {
                        in_word = true;
                        if (self.add_space_prefix && !prepended) || self.merge_spaces {
                            out.push(SPACE);
                            prepended = true;
                        }
                    }
                    out.push(c);
                } else {
                    in_word = false;
                    if !self.merge_spaces {
                        out.push(SPACE);
                    }
                }
            }
            i += used.max(1);
        }
        out
    }
}

/// `tokenizer.ggml.add_bos_token` for a `"t5"` vocabulary (default false): `Ok(None)` when
/// the file is not a `"t5"` vocabulary, else `Ok(Some(bos))`.
pub(super) fn gguf_bos(h: &Header) -> Result<Option<Option<u32>>> {
    let get = |k: &str| h.metadata.iter().find(|(key, _)| key == k).map(|(_, v)| v);
    if get("tokenizer.ggml.model").and_then(Value::as_str) != Some("t5") {
        return Ok(None);
    }
    let add_bos = match get("tokenizer.ggml.add_bos_token") {
        None => false,
        Some(v) => v.as_bool().ok_or_else(|| ferr("tokenizer.ggml.add_bos_token must be a bool"))?,
    };
    if !add_bos {
        return Ok(Some(None));
    }
    let n = get("tokenizer.ggml.tokens").and_then(Value::as_array).map_or(0, ArrayValue::len);
    match get("tokenizer.ggml.bos_token_id").and_then(Value::as_u64).and_then(|x| u32::try_from(x).ok()) {
        Some(id) if (id as usize) < n => Ok(Some(Some(id))),
        _ => Err(ferr("tokenizer.ggml.add_bos_token = true without a BOS id inside the vocabulary")),
    }
}

/// Build the tokenizer of a GGUF `"t5"` vocabulary; `Ok(None)` for any other model.
pub(super) fn from_gguf_header(h: &Header) -> Result<Option<Tokenizer>> {
    let get = |k: &str| h.metadata.iter().find(|(key, _)| key == k).map(|(_, v)| v);
    if get("tokenizer.ggml.model").and_then(Value::as_str) != Some("t5") {
        return Ok(None);
    }
    let flag = |k: &str, default: bool| -> Result<bool> {
        get(k).map_or(Ok(default), |v| v.as_bool().ok_or_else(|| ferr(format!("{k} must be a bool"))))
    };
    let id_key = |k: &str, default: u32| -> Result<u32> {
        get(k).map_or(Ok(default), |v| v.as_u64().and_then(|x| u32::try_from(x).ok()).ok_or_else(|| ferr(format!("{k} must be a token id"))))
    };
    let tokens = get("tokenizer.ggml.tokens").and_then(Value::as_array).and_then(ArrayValue::as_strings).ok_or_else(|| ferr("tokenizer.ggml.tokens must be an array of strings"))?;
    let n = tokens.len();
    if n == 0 || n > MAX_VOCAB {
        return Err(ferr(format!("{n} tokens (1 to {MAX_VOCAB} supported)")));
    }
    let types: Vec<i32> = match get("tokenizer.ggml.token_type") {
        None => vec![TYPE_NORMAL; n],
        Some(v) => v.as_array().and_then(ArrayValue::as_i32s).filter(|t| t.len() == n).ok_or_else(|| ferr("tokenizer.ggml.token_type must be an i32 per token"))?.to_vec(),
    };
    let scores: Vec<f32> = match get("tokenizer.ggml.scores") {
        None => vec![0.0; n],
        Some(v) => v.as_array().and_then(ArrayValue::as_f32s).filter(|s| s.len() == n).ok_or_else(|| ferr("tokenizer.ggml.scores must be an f32 per token"))?.to_vec(),
    };
    let charsmap = match get("tokenizer.ggml.precompiled_charsmap") {
        None => None,
        Some(v) => {
            let bytes: Vec<u8> = match v.as_array() {
                Some(ArrayValue::U8(b)) => b.clone(),
                Some(ArrayValue::I8(b)) => b.iter().map(|&x| x.to_ne_bytes()[0]).collect(),
                _ => return Err(ferr("tokenizer.ggml.precompiled_charsmap must be an array of bytes")),
            };
            if bytes.is_empty() { None } else { Some(PrecompiledMap::from_bytes(&bytes)?) }
        }
    };
    if flag("tokenizer.ggml.treat_whitespace_as_suffix", false)? || !flag("tokenizer.ggml.escape_whitespaces", true)? {
        return Err(unsupported("GGUF \"t5\" tokenizer: treat_whitespace_as_suffix / escape_whitespaces = false are not modelled"));
    }

    // pieces the Viterbi may use: normal, user-defined (score 0) and unused tokens; the unknown
    // score from the normal tokens' minimum (f32, as the reference)
    let mut pieces: HashMap<String, (u32, f64)> = HashMap::with_capacity(n);
    let mut min_score = f32::MAX;
    for (i, t) in tokens.iter().enumerate() {
        let ty = types[i];
        if ty == TYPE_NORMAL {
            min_score = min_score.min(scores[i]);
        }
        if matches!(ty, TYPE_NORMAL | TYPE_USER_DEFINED | TYPE_UNUSED) && !t.is_empty() {
            let score = if ty == TYPE_USER_DEFINED { 0.0 } else { f64::from(scores[i]) };
            pieces.insert(t.clone(), (i as u32, score)); // a repeated text keeps its last id
        }
    }
    let unk_id = id_key("tokenizer.ggml.unknown_token_id", 2)?;
    if unk_id as usize >= n {
        return Err(ferr("tokenizer.ggml.unknown_token_id outside the vocabulary"));
    }
    let mut user_defined: Vec<String> = (0..n).filter(|&i| types[i] == TYPE_USER_DEFINED).map(|i| tokens[i].clone()).filter(|t| !t.is_empty()).collect();
    user_defined.sort_by_key(|t| std::cmp::Reverse(t.len()));
    let norm = GgufNorm {
        charsmap,
        user_defined,
        add_space_prefix: flag("tokenizer.ggml.add_space_prefix", false)?,
        merge_spaces: flag("tokenizer.ggml.remove_extra_whitespaces", false)?,
    };
    let unigram = Unigram::from_gguf_parts(pieces, unk_id, f64::from(min_score - UNK_PENALTY), norm);

    // special tokens split out before normalisation, longest first (ties by id)
    let mut added = vec![];
    for (i, t) in tokens.iter().enumerate() {
        if matches!(types[i], TYPE_CONTROL | TYPE_USER_DEFINED | TYPE_UNKNOWN) && !t.is_empty() {
            let (lstrip, rstrip) = (false, false);
            added.push(AddedToken { content: t.clone(), match_content: t.clone(), id: i as u32, normalized: false, lstrip, rstrip, user_defined: types[i] == TYPE_USER_DEFINED });
        }
    }
    added.sort_by(|a, b| b.content.len().cmp(&a.content.len()).then(a.id.cmp(&b.id)));
    for group in added.chunk_by(|a, b| a.content.len() == b.content.len()) {
        for (x, a) in group.iter().enumerate() {
            if let Some(b) = group[x + 1..].iter().find(|b| a.content == b.content || can_overlap(a.content.as_bytes(), b.content.as_bytes())) {
                return Err(unsupported(format!("special tokens {:?} ({}) and {:?} ({}) can overlap; the GGUF reference's order between them is unspecified", a.content, a.id, b.content, b.id)));
            }
        }
    }
    let mut added_by_first: HashMap<u8, Vec<usize>> = HashMap::new();
    for (i, t) in added.iter().enumerate() {
        added_by_first.entry(t.content.as_bytes()[0]).or_default().push(i);
    }
    let bos = gguf_bos(h)?.flatten();
    let eos = id_key("tokenizer.ggml.eos_token_id", 1)?;
    let add_eos = flag("tokenizer.ggml.add_eos_token", true)?;
    if add_eos && eos as usize >= n {
        return Err(ferr("EOS token id outside the vocabulary"));
    }
    let bc = byte_chars();
    let char_bytes = bc.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
    Ok(Some(Tokenizer {
        instance_id: super::next_tokenizer_id(),
        vocab: tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect(),
        id_to_token: tokens.iter().map(|t| Some(t.clone())).collect(),
        merges: HashMap::new(),
        byte_ids: [None; 256],
        ignore_merges: false,
        nfc: false,
        split: None,
        classes: Classes::GgufRef,
        special_order: Some((0..added.len()).collect()),
        verbatim_ids: added.iter().map(|t| t.id).collect(),
        add_prefix_space: false,
        byte_level_regex: false,
        added,
        added_by_first,
        raw_added_by_first: HashMap::new(),
        norm_added_by_first: HashMap::new(),
        special_ids: (0..n as u32).filter(|&i| matches!(types[i as usize], TYPE_CONTROL | TYPE_UNKNOWN)).collect(),
        empty_ids: (0..n as u32).filter(|&i| types[i as usize] == TYPE_UNUSED).collect::<HashSet<u32>>(),
        byte_chars: bc,
        char_bytes,
        prefix: bos.into_iter().collect(),
        suffix: if add_eos { vec![eos] } else { vec![] },
        bos,
        spm_bpe: None,
        wordpiece: None,
        unigram: Some(unigram),
        chat_meta: super::gguf::extract_gguf_chat_meta(h, tokens),
    }))
}
