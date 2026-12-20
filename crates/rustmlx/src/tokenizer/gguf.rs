//! Tokenizers from GGUF metadata, tokenized as the GGUF reference does.
//!
//! Supported: `tokenizer.ggml.model = "gpt2"` (byte-level BPE) with the pre-tokenizer
//! `tokenizer.ggml.pre` of the Qwen2/3/3.5 family (`qwen2`, `qwen35`, `deepseek-r1-qwen`),
//! Qwen4 (`qwen4`; `\p{M}` joined to letters, `ignore_merges` as in tiktoken), Llama 3
//! (`llama3`, `llama-v3`, `llama-bpe`; merges ignored for whole words in the vocabulary),
//! Llama 4 / gpt-oss (`llama4`, `gpt-4o`; the GGUF reference's `PRE_TYPE_GPT4O` splitter), or Inkling 2
//! (`inkling2`; `PRE_TYPE_GPT4O` with `ignore_merges = true` and no default BOS);
//! `tokenizer.ggml.model = "llama"` (score-based SentencePiece BPE, `VOCAB_TYPE_SPM`);
//! `tokenizer.ggml.model = "gemma4"` (`PRE_TYPE_GEMMA4` SPM-BPE); and
//! `tokenizer.ggml.model = "bert"` / `"wpm"` (WordPiece); and `"t5"` (Unigram, `unigram_gguf`).
//! Everything else is refused. The semantics follow the GGUF reference, the format's reference,
//! where it differs from Hugging Face `tokenizers`:
//! - no normalisation (HF's Qwen tokenizers apply NFC; the GGUF reference does not);
//! - character classes from the GGUF reference's Unicode tables (`gguf_ref_tables`, measured from
//!   the binary by `scripts/gen_gguf_tokenizer_fixtures.py`) and contractions that fold
//!   ASCII case only;
//! - special tokens are control, user-defined and unknown tokens (`token_type` 3, 4, 2),
//!   plus the tokens the GGUF reference promotes to control tokens by their text (`<|im_end|>`,
//!   `</s>`, FIM tokens, ...). They are split out of the text longest first, each one at
//!   all its occurrences, before pre-tokenization (the GGUF reference's partition, which can differ
//!   from HF's leftmost-longest matching when special tokens overlap). Same-length special
//!   tokens that could overlap, where the GGUF reference's order is unspecified, are refused;
//! - [`Tokenizer::encode_with`] with `parse_special = false` splits out only user-defined
//!   tokens (attribute USER_DEFINED without CONTROL or UNKNOWN), as the GGUF reference does;
//! - with `add_special_tokens`, BOS is prepended if `tokenizer.ggml.add_bos_token` (default
//!   true for Llama 3, false for Qwen2) and EOS appended if `add_eos_token`;
//! - decoding: control and user-defined tokens decode to their raw text.

use super::{AddedToken, ChatTemplateMeta, Classes, MAX_VOCAB, Pattern, Tokenizer, byte_chars};
use crate::gguf::{Gguf, Header, Value};
use crate::{Error, Result};
use std::collections::{HashMap, HashSet};

pub(super) const TYPE_NORMAL: i32 = 1;
pub(super) const TYPE_UNKNOWN: i32 = 2;
pub(super) const TYPE_CONTROL: i32 = 3;
pub(super) const TYPE_USER_DEFINED: i32 = 4;
pub(super) const TYPE_UNUSED: i32 = 5;
const TYPE_BYTE: i32 = 6;

pub(super) fn ferr(m: impl std::fmt::Display) -> Error {
    Error::Format(format!("GGUF tokenizer: {m}"))
}

fn unsupported(m: impl std::fmt::Display) -> Error {
    Error::Unsupported(format!("GGUF tokenizer: {m}"))
}

/// Tokens the GGUF reference marks as control tokens by their text when the metadata does not name
/// the token of that role (`(id key, texts)`; at most one per role is promoted).
const PROMOTED_BY_ROLE: [(&str, &[&str]); 8] = [
    (
        "tokenizer.ggml.eot_token_id",
        &["<|eot_id|>", "<|eot|>", "<|im_end|>", "<|end|>", "<end_of_turn>", "<|endoftext|>", "<|end_of_text|>", "<EOT>", "_<EOT>", "[EOT]", "<｜end▁of▁sentence｜>", "<end_of_utterance>"],
    ),
    ("tokenizer.ggml.eom_token_id", &["<|eom_id|>"]),
    ("tokenizer.ggml.fim_pre_token_id", &["<|fim_prefix|>", "<fim-prefix>", "<fim_prefix>", "<｜fim▁begin｜>", "<PRE>", "▁<PRE>", "<|code_prefix|>", "<|prefix|>"]),
    ("tokenizer.ggml.fim_suf_token_id", &["<|fim_suffix|>", "<fim-suffix>", "<fim_suffix>", "<｜fim▁hole｜>", "<SUF>", "▁<SUF>", "<|code_suffix|>", "<|suffix|>"]),
    ("tokenizer.ggml.fim_mid_token_id", &["<|fim_middle|>", "<fim-middle>", "<fim_middle>", "<｜fim▁end｜>", "<MID>", "▁<MID>", "<|code_middle|>", "<|middle|>"]),
    ("tokenizer.ggml.fim_pad_token_id", &["<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]"]),
    ("tokenizer.ggml.fim_rep_token_id", &["<|fim_repo|>", "<|repo_name|>", "<fim-repo>", "<REPO>", "<reponame>"]),
    ("tokenizer.ggml.fim_sep_token_id", &["<|file_sep|>"]),
];

/// Deprecated keys the GGUF reference also reads for a role.
const ROLE_ALIASES: [(&str, &str); 3] =
    [("tokenizer.ggml.fim_pre_token_id", "tokenizer.ggml.prefix_token_id"), ("tokenizer.ggml.fim_suf_token_id", "tokenizer.ggml.suffix_token_id"), ("tokenizer.ggml.fim_mid_token_id", "tokenizer.ggml.middle_token_id")];

/// End-of-generation texts the GGUF reference always marks as control tokens.
const PROMOTED_EOG: &[&str] = &[
    "<|eot_id|>",
    "<|eot|>",
    "<|im_end|>",
    "<|end|>",
    "<|return|>",
    "<|call|>",
    "<|flush|>",
    "<|calls|>",
    "<end_of_turn>",
    "<|endoftext|>",
    "</s>",
    "<|eom_id|>",
    "<EOT>",
    "_<EOT>",
    "[EOT]",
    "[EOS]",
    "<|end_of_text|>",
    "<｜end▁of▁sentence｜>",
    "<end_of_utterance>",
    "<eos>",
    "<turn|>",
    "<|tool_response>",
];

/// Texts the GGUF reference always makes user-defined (special, but not control) tokens.
const FORCED_USER_DEFINED: &[&str] = &["<|channel|>", "<|message|>", "<|start|>", "<|constrain|>"];

/// Whether some suffix of `a` is a prefix of `b` (or vice versa), so that occurrences of
/// two different same-length tokens could overlap in a text.
pub(super) fn can_overlap(a: &[u8], b: &[u8]) -> bool {
    let n = a.len().min(b.len());
    (1..n).any(|k| a[a.len() - k..] == b[..k] || b[b.len() - k..] == a[..k])
}

/// Pre-tokenizer names of the Qwen2 family, Qwen3.5/Qwen4 (`\p{M}` joined to letters; no BOS
/// by default), and Llama 3 (BOS by default).
const QWEN2_PRES: [&str; 2] = ["qwen2", "deepseek-r1-qwen"];
const QWEN35_PRES: [&str; 2] = ["qwen35", "qwen4"];
const LLAMA3_PRES: [&str; 3] = ["llama3", "llama-v3", "llama-bpe"];
/// Tekken's two names (`pixtral` is Mistral Small 3.1 / 4's, read by the reference as Tekken).
const TEKKEN_PRES: [&str; 2] = ["tekken", "pixtral"];
/// `llama4` and `gpt-4o` (gpt-oss, o200k): the reference's `PRE_TYPE_GPT4O` splitter, no BOS by default.
const LLAMA4_PRES: [&str; 2] = ["llama4", "gpt-4o"];
const INKLING2_PRES: [&str; 1] = ["inkling2"];
const GEMMA4_PRES: [&str; 1] = ["gemma4"];
/// Kimi K2 / Kimi-Linear (`PRE_TYPE_KIMI_K2`), no BOS by default.
const KIMI_K2_PRES: [&str; 1] = ["kimi-k2"];

impl Tokenizer {
    /// The GGUF reference's BOS decision for the vocabulary in GGUF metadata:
    /// the BOS id that tokenizing with `add_special` prepends, or
    /// `None`. `tokenizer.ggml.add_bos_token` if present, else the pre-tokenizer's default
    /// (true for Llama 3, false for Qwen2); the id from `tokenizer.ggml.bos_token_id` when it
    /// is inside the vocabulary, else the GGUF reference's BPE default 11. This is what
    /// [`Tokenizer::adds_bos`] reports for the file's tokenizer, readable without building
    /// it (e.g. for a vocabulary this type refuses). Without the key, the default is known
    /// for "gpt2" vocabularies with the pre-tokenizers above only: others are
    /// `Error::Unsupported`, as is a missing BOS id outside "gpt2".
    pub fn gguf_bos(h: &Header) -> Result<Option<u32>> {
        if let Some(bos) = super::wordpiece::WordPiece::gguf_bos(h)? {
            return Ok(bos);
        }
        if let Some(bos) = super::unigram_gguf::gguf_bos(h)? {
            return Ok(bos);
        }
        let get = |k: &str| h.metadata.iter().find(|(key, _)| key == k).map(|(_, v)| v);
        let string = |k: &str| -> Result<Option<&str>> {
            get(k).map(|v| v.as_str().ok_or_else(|| ferr(format!("{k} must be a string, got {}", v.type_name())))).transpose()
        };
        let model = string("tokenizer.ggml.model")?.ok_or_else(|| ferr("missing tokenizer.ggml.model"))?;
        let pre = string("tokenizer.ggml.pre")?.or(if model == "gemma4" { Some("gemma4") } else { None });
        let add_bos = match get("tokenizer.ggml.add_bos_token") {
            Some(v) => v.as_bool().ok_or_else(|| ferr("tokenizer.ggml.add_bos_token must be a bool"))?,
            None => match pre {
                _ if model == "llama" => true,
                Some(p) if model == "gpt2" && (QWEN2_PRES.contains(&p) || QWEN35_PRES.contains(&p) || LLAMA4_PRES.contains(&p) || INKLING2_PRES.contains(&p) || KIMI_K2_PRES.contains(&p) || p == "glm4") => false,
                Some(p) if model == "gemma4" && GEMMA4_PRES.contains(&p) => false,
                Some(p) if model == "gpt2" && (LLAMA3_PRES.contains(&p) || TEKKEN_PRES.contains(&p) || p == "lfm2") => true,
                _ => return Err(unsupported(format!("no tokenizer.ggml.add_bos_token, and the GGUF reference's default for model {model:?} with pre-tokenizer {pre:?} is not modelled"))),
            },
        };
        let id = match get("tokenizer.ggml.bos_token_id") {
            None => None,
            Some(v) => Some(v.as_u64().and_then(|x| u32::try_from(x).ok()).ok_or_else(|| ferr("tokenizer.ggml.bos_token_id must be a token id"))?),
        };
        if !add_bos {
            return Ok(None);
        }
        let n = get("tokenizer.ggml.tokens").and_then(Value::as_array).map(|a| a.len()).ok_or_else(|| ferr("tokenizer.ggml.tokens must be an array"))?;
        // an id outside the vocabulary is ignored by the GGUF reference (it keeps its default;
        // inkling2 sets special_bos_id = LLAMA_TOKEN_NULL when no valid id is given)
        let bos = match id.filter(|&i| (i as usize) < n) {
            Some(i) => i,
            None if model == "llama" => 1,
            None if pre.is_some_and(|p| INKLING2_PRES.contains(&p) || GEMMA4_PRES.contains(&p)) => return Ok(None),
            None if model == "gpt2" => 11,
            None => return Err(unsupported(format!("no usable tokenizer.ggml.bos_token_id, and the GGUF reference's default for model {model:?} is not modelled"))),
        };
        if bos as usize >= n {
            return Err(ferr("BOS token id outside the vocabulary"));
        }
        Ok(Some(bos))
    }

    /// The tokenizer of an opened GGUF file (see [`Tokenizer::from_gguf_header`]).
    pub fn from_gguf(g: &Gguf) -> Result<Tokenizer> {
        Tokenizer::from_gguf_header(g.header())
    }

    /// The tokenizer described by GGUF metadata, with the GGUF reference's semantics (module docs of
    /// `tokenizer::gguf`). Unsupported models and pre-tokenizers are `Error::Unsupported`.
    pub fn from_gguf_header(h: &Header) -> Result<Tokenizer> {
        if let Some(wp) = super::wordpiece::WordPiece::from_gguf_header(h)? {
            return Ok(wp);
        }
        if let Some(ug) = super::unigram_gguf::from_gguf_header(h)? {
            return Ok(ug);
        }
        let get = |k: &str| h.metadata.iter().find(|(key, _)| key == k).map(|(_, v)| v);
        let string = |k: &str| -> Result<Option<&str>> {
            get(k).map(|v| v.as_str().ok_or_else(|| ferr(format!("{k} must be a string, got {}", v.type_name())))).transpose()
        };
        let model = string("tokenizer.ggml.model")?.ok_or_else(|| ferr("missing tokenizer.ggml.model"))?;
        let is_gemma4 = model == "gemma4";
        let is_llama_spm = model == "llama";
        if model != "gpt2" && !is_gemma4 && !is_llama_spm {
            return Err(unsupported(format!(
                "model {model:?} (supported: \"gpt2\" byte-level BPE, \"llama\" SentencePiece BPE, \"gemma4\" SPM-BPE, \"bert\"/\"wpm\" WordPiece, and \"t5\" Unigram)"
            )));
        }
        let (pattern, ignore_merges, use_spm_bpe) = if is_llama_spm {
            let _ = string("tokenizer.ggml.pre")?; // validate string type if present; ignored by VOCAB_TYPE_SPM
            (None, false, true)
        } else {
            let pre = match string("tokenizer.ggml.pre")? {
                Some(p) => p,
                None if is_gemma4 => "gemma4",
                None => return Err(unsupported("no tokenizer.ggml.pre (the GGUF reference's \"default\" pre-tokenizer is not supported)")),
            };
            match pre {
                _ if !is_gemma4 && QWEN2_PRES.contains(&pre) => (Some(Pattern::Qwen), false, false),
                "qwen35" if !is_gemma4 => (Some(Pattern::Qwen35), false, false),
                "qwen4" if !is_gemma4 => (Some(Pattern::Qwen35), true, false),
                _ if !is_gemma4 && LLAMA3_PRES.contains(&pre) => (Some(Pattern::Llama3), true, false),
                "glm4" if !is_gemma4 => (Some(Pattern::Llama3), false, false),
                "lfm2" if !is_gemma4 => (Some(Pattern::Llama3), true, false),
                _ if !is_gemma4 && LLAMA4_PRES.contains(&pre) => (Some(Pattern::Gpt4o), false, false),
                _ if !is_gemma4 && INKLING2_PRES.contains(&pre) => (Some(Pattern::Gpt4o), true, false),
                "minicpm5" if !is_gemma4 => (Some(Pattern::MiniCpm5), true, false),
                _ if !is_gemma4 && KIMI_K2_PRES.contains(&pre) => (Some(Pattern::KimiK2), false, false),
                _ if !is_gemma4 && TEKKEN_PRES.contains(&pre) => (Some(Pattern::Tekken), true, false),
                _ if GEMMA4_PRES.contains(&pre) => (None, false, true),
                _ => return Err(unsupported(format!("pre-tokenizer {pre:?} for model {model:?} (supported: qwen2, qwen35, qwen4, deepseek-r1-qwen, llama3, llama-v3, llama-bpe, glm4, llama4, gpt-4o, inkling2, kimi-k2, minicpm5, lfm2, tekken, pixtral, gemma4)"))),
            }
        };
        // The GGUF reference sets lstrip/rstrip on some tokens by model name or architecture
        let name = string("general.name")?.unwrap_or("").to_lowercase();
        let arch = string("general.architecture")?.unwrap_or("");
        if ["phi-3", "phi3", "modern-bert"].iter().any(|m| name.contains(m)) || ["nomic-bert-moe", "jina-bert-v3"].contains(&arch) {
            return Err(unsupported(format!("model {name:?} / {arch:?}: the GGUF reference strips spaces around some of its special tokens (not modelled)")));
        }
        let tokens = get("tokenizer.ggml.tokens").and_then(Value::as_array).and_then(|a| a.as_strings()).ok_or_else(|| ferr("tokenizer.ggml.tokens must be an array of strings"))?;
        let n = tokens.len();
        if n == 0 || n > MAX_VOCAB {
            return Err(ferr(format!("{n} tokens (1 to {MAX_VOCAB} supported)")));
        }
        let types: Vec<i32> = match get("tokenizer.ggml.token_type") {
            None => vec![1; n],
            Some(v) => {
                let t = v.as_array().and_then(|a| a.as_i32s()).ok_or_else(|| ferr("tokenizer.ggml.token_type must be an array of i32"))?;
                if t.len() != n {
                    return Err(ferr(format!("{} token types for {n} tokens", t.len())));
                }
                t.to_vec()
            }
        };
        // text -> id; a repeated text maps to its last id, as in the GGUF reference
        let vocab: HashMap<String, u32> = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let id_key = |k: &str| -> Result<Option<u32>> {
            match get(k) {
                None => Ok(None),
                Some(v) => v.as_u64().and_then(|x| u32::try_from(x).ok()).map(Some).ok_or_else(|| ferr(format!("{k} must be a token id"))),
            }
        };
        // an id outside the vocabulary is ignored by the GGUF reference (it keeps its default)
        let in_vocab = |id: Option<u32>| id.filter(|&i| (i as usize) < n);
        let flag = |k: &str, default: bool| -> Result<bool> {
            match get(k) {
                None => Ok(default),
                Some(v) => v.as_bool().ok_or_else(|| ferr(format!("{k} must be a bool"))),
            }
        };
        let bos = Tokenizer::gguf_bos(h)?;
        let eos = in_vocab(id_key("tokenizer.ggml.eos_token_id")?).unwrap_or(if is_llama_spm { 2 } else { 11 });
        let add_eos = flag("tokenizer.ggml.add_eos_token", false)?;
        if add_eos && eos as usize >= n {
            return Err(ferr("EOS token id outside the vocabulary"));
        }
        if is_llama_spm {
            if flag("tokenizer.ggml.remove_extra_whitespaces", false)? {
                return Err(unsupported("tokenizer.ggml.remove_extra_whitespaces = true is not modelled"));
            }
            if flag("tokenizer.ggml.clean_spaces", false)? {
                return Err(unsupported("tokenizer.ggml.clean_spaces = true on SentencePiece is not modelled"));
            }
        }

        // special (partitioned) and control (skipped on decode) tokens
        let mut special: Vec<bool> = types.iter().map(|&t| matches!(t, TYPE_CONTROL | TYPE_USER_DEFINED | TYPE_UNKNOWN)).collect();
        let mut control: Vec<bool> = types.iter().map(|&t| t == TYPE_CONTROL).collect();
        // The GGUF reference's UNKNOWN attribute (kept unless a token is forced to USER_DEFINED)
        let mut unknown: Vec<bool> = types.iter().map(|&t| t == TYPE_UNKNOWN).collect();
        let mut promote = |id: u32| {
            special[id as usize] = true;
            control[id as usize] = true;
        };
        for (key, texts) in PROMOTED_BY_ROLE {
            let alias = ROLE_ALIASES.iter().find(|(k, _)| *k == key).map(|(_, a)| *a);
            let named = in_vocab(id_key(key)?).is_some() || alias.map(|a| id_key(a).map(in_vocab)).transpose()?.flatten().is_some();
            if named {
                continue;
            }
            let found: Vec<u32> = texts.iter().filter_map(|t| vocab.get(*t).copied()).collect();
            if found.len() > 1 && found.iter().any(|&i| types[i as usize] != TYPE_CONTROL) {
                return Err(unsupported(format!("several candidate tokens {found:?} for {key}: which one the GGUF reference promotes is unspecified")));
            }
            found.into_iter().for_each(&mut promote);
        }
        PROMOTED_EOG.iter().filter_map(|t| vocab.get(*t).copied()).for_each(&mut promote);
        // gemma4 has a normal `</s>` token (the GGUF reference: demoted when `<|tool_response>` is an EOG token)
        if vocab.get("<|tool_response>").is_some_and(|&id| control[id as usize])
            && let Some(&s_id) = vocab.get("</s>")
            && types[s_id as usize] != TYPE_CONTROL
        {
            special[s_id as usize] = false;
            control[s_id as usize] = false;
            unknown[s_id as usize] = false;
        }
        // o200k_harmony and solar-open: `<|end|>` closes a message, it does not end generation, so
        // next to `<|return|>` + `<|call|>` (or `<|call|>` + `<|flush|>`) the reference turns it
        // from an end-of-generation control token into a plain user-defined one.
        let has = |t: &str| vocab.contains_key(t);
        let mut forced: Vec<&str> = FORCED_USER_DEFINED.to_vec();
        if has("<|end|>") && ((has("<|return|>") && (has("<|call|>") || has("<|calls|>"))) || (has("<|call|>") && has("<|flush|>"))) {
            forced.push("<|end|>");
        }
        for t in forced {
            if let Some(&i) = vocab.get(t) {
                special[i as usize] = true;
                control[i as usize] = false;
                unknown[i as usize] = false;
            }
        }

        // merges ("gpt2"/"gemma4") or scores ("llama" VOCAB_TYPE_SPM)
        let (merges, spm_bpe) = if is_llama_spm {
            let add_space_prefix = flag("tokenizer.ggml.add_space_prefix", true)?;
            let prepend_first = match string("tokenizer.ggml.metaspace.prepend_scheme")? {
                None | Some("never" | "always") => false,
                Some("first") => true,
                Some(other) => return Err(ferr(format!("unknown metaspace prepend_scheme {other:?}"))),
            };
            let scores: Vec<f32> = match get("tokenizer.ggml.scores") {
                None => vec![0.0f32; n],
                Some(v) => {
                    let arr = v.as_array().ok_or_else(|| ferr("tokenizer.ggml.scores must be an array"))?;
                    if let Some(s) = arr.as_f32s() {
                        s.to_vec()
                    } else if let Some(s) = arr.as_i32s() {
                        s.iter().map(|&x| x as f32).collect()
                    } else {
                        return Err(ferr("tokenizer.ggml.scores must be an array of f32"));
                    }
                }
            };
            (
                HashMap::new(),
                Some(super::spm_bpe::SpmBpe::from_gguf_llama(tokens, &types, &vocab, scores, add_space_prefix, prepend_first)?),
            )
        } else if use_spm_bpe {
            let merge_list = get("tokenizer.ggml.merges").and_then(Value::as_array).and_then(|a| a.as_strings()).ok_or_else(|| ferr("tokenizer.ggml.merges must be an array of strings"))?;
            (HashMap::new(), Some(super::spm_bpe::SpmBpe::from_gguf(tokens, &types, &vocab, merge_list)?))
        } else {
            let merge_list: &[String] = match get("tokenizer.ggml.merges") {
                // only Tekken files ship without a merge table
                None if string("tokenizer.ggml.pre")?.is_some_and(|p| TEKKEN_PRES.contains(&p)) => &[],
                Some(v) => v.as_array().and_then(|a| a.as_strings()).ok_or_else(|| ferr("tokenizer.ggml.merges must be an array of strings"))?,
                None => return Err(ferr("tokenizer.ggml.merges must be an array of strings")),
            };
            let mut merges = HashMap::with_capacity(merge_list.len());
            for (rank, m) in merge_list.iter().enumerate() {
                let pos = m.as_bytes().iter().skip(1).position(|&b| b == b' ').map(|p| p + 1).ok_or_else(|| ferr(format!("merge {m:?} has no space")))?;
                let (a, b) = (&m[..pos], &m[pos + 1..]);
                let id = |s: &str| vocab.get(s).copied().ok_or_else(|| ferr(format!("merge token {s:?} not in the vocabulary")));
                let (ia, ib, im) = (id(a)?, id(b)?, id(&format!("{a}{b}"))?);
                if merges.insert((ia, ib), (rank as u32, im)).is_some() {
                    return Err(ferr(format!("duplicate merge {m:?}")));
                }
            }
            (merges, None)
        };

        let bc = byte_chars();
        let mut byte_ids = [None; 256];
        for (b, c) in bc.iter().enumerate() {
            byte_ids[b] = vocab.get(&c.to_string()).copied();
        }
        // special tokens, longest first (ties by id); refuse ties the GGUF reference could order
        // either way with a different result
        let mut added = vec![];
        for (i, t) in tokens.iter().enumerate() {
            if special[i] {
                if t.is_empty() {
                    return Err(ferr(format!("special token {i} is empty")));
                }
                // split even without parse_special: attribute USER_DEFINED without CONTROL
                // or UNKNOWN (tokenizer_st_partition)
                added.push(AddedToken {
                    content: t.clone(),
                    match_content: t.clone(),
                    id: i as u32,
                    normalized: false,
                    lstrip: false,
                    rstrip: false,
                    user_defined: !control[i] && !unknown[i],
                });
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
        let order: Vec<usize> = (0..added.len()).collect();
        let mut added_by_first: HashMap<u8, Vec<usize>> = HashMap::new();
        for (i, t) in added.iter().enumerate() {
            added_by_first.entry(t.content.as_bytes()[0]).or_default().push(i);
        }
        // decode as the GGUF reference's BPE `token_to_piece`: CONTROL and UNKNOWN are skipped unless
        // special tokens are wanted; UNUSED and BYTE decode to nothing
        let special_ids: HashSet<u32> = (0..n as u32).filter(|&i| control[i as usize] || types[i as usize] == TYPE_UNKNOWN).collect();
        let empty_ids: HashSet<u32> = (0..n as u32)
            .filter(|&i| {
                let is_empty_ty = if use_spm_bpe { types[i as usize] == TYPE_UNUSED } else { matches!(types[i as usize], TYPE_UNUSED | TYPE_BYTE) };
                is_empty_ty && !special[i as usize]
            })
            .collect();
        let verbatim_ids: HashSet<u32> = added.iter().map(|t| t.id).collect();
        let char_bytes = bc.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        Ok(Tokenizer {
            instance_id: super::next_tokenizer_id(),
            vocab,
            id_to_token: tokens.iter().map(|t| Some(t.clone())).collect(),
            merges,
            byte_ids,
            ignore_merges,
            nfc: false,
            split: pattern,
            classes: Classes::GgufRef,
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
            suffix: if add_eos { vec![eos] } else { vec![] },
            bos,
            spm_bpe,
            wordpiece: None,
            unigram: None,
            chat_meta: extract_gguf_chat_meta(h, tokens),
        })
    }
}

pub(super) fn extract_gguf_chat_meta(h: &Header, tokens: &[String]) -> ChatTemplateMeta {
    let mut meta = ChatTemplateMeta::default();
    let tok_str = |key: &str| -> Option<String> {
        let id = h
            .metadata
            .iter()
            .find(|(k, _)| k == key)
            .and_then(|(_, v)| v.as_u64())
            .and_then(|x| usize::try_from(x).ok())?;
        tokens.get(id).cloned()
    };
    for (k, v) in &h.metadata {
        if k == "tokenizer.chat_template" {
            if let Some(s) = v.as_str().filter(|s| !s.is_empty()) {
                meta.chat_template = Some(s.to_string());
            }
        } else if let Some(variant) = k.strip_prefix("tokenizer.chat_template.")
            && let Some(s) = v.as_str().filter(|s| !s.is_empty())
        {
            if variant == "default" && meta.chat_template.is_none() {
                meta.chat_template = Some(s.to_string());
            }
            meta.named_templates.push((variant.to_string(), s.to_string()));
        }
    }
    meta.bos_token = tok_str("tokenizer.ggml.bos_token_id");
    meta.eos_token = tok_str("tokenizer.ggml.eos_token_id");
    meta.unk_token = tok_str("tokenizer.ggml.unknown_token_id");
    meta.sep_token = tok_str("tokenizer.ggml.seperator_token_id")
        .or_else(|| tok_str("tokenizer.ggml.separator_token_id"));
    meta.pad_token = tok_str("tokenizer.ggml.padding_token_id");
    meta
}

#[cfg(test)]
mod tests {
    use super::can_overlap;

    #[test]
    fn overlap() {
        assert!(can_overlap(b"<a|", b"|b>"));
        assert!(can_overlap(b"|b>", b"<a|"));
        assert!(!can_overlap(b"<|a|>", b"<|b|>"));
        assert!(!can_overlap(b"ab", b"ab"[..0].as_ref()));
    }
}
