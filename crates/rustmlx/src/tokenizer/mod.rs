//! Byte-level BPE tokenizer reading Hugging Face `tokenizer.json`.
//!
//! Supported (anything else is refused at load time, never approximated):
//! - model `BPE` (no dropout, no byte fallback, no subword prefix/suffix), optional
//!   `ignore_merges`; merges as `"a b"` strings or `["a", "b"]` pairs;
//! - normalizer: none or `NFC`. NFC is not implemented; instead [`Tokenizer::encode`]
//!   refuses text containing any code point NFC could change or combine (see
//!   `unicode_tables::NFC_UNSTABLE`), so accepted text is already NFC and the result is
//!   exact. Rejecting valid input is acceptable; mis-tokenizing it is not;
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
//! GGUF files ([`Tokenizer::from_gguf`]) are tokenized as llama.cpp does, which differs
//! from HF in its character tables, contraction case folding, special-token splitting
//! and normalisation (none); see the `gguf` submodule.

mod gguf;
mod llama_cpp_tables;
mod unicode_tables;

use crate::json::{self, Json};
use crate::{Error, Result};
use std::collections::HashMap;
use std::path::Path;

pub use llama_cpp_tables::LLAMA_CPP_VERSION;
pub use unicode_tables::HF_TOKENIZERS_VERSION;

/// Whose regex semantics the pre-tokenizer scanners reproduce.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Classes {
    /// HF `tokenizers` (Oniguruma): its Unicode tables; `(?i:'s|...)` folds case with
    /// Unicode simple folding (U+017F LONG S matches `s`).
    Hf,
    /// llama.cpp: its own (older) Unicode tables; contractions fold ASCII case only.
    LlamaCpp,
}

/// Largest token id accepted (bounds the id table; real vocabularies are < 2^18).
const MAX_VOCAB: usize = 1 << 24;

const QWEN_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// Qwen3.5: letters joined with combining marks (`[\p{L}\p{M}]+`), single digits.
const QWEN35_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const LLAMA3_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Pattern {
    /// Qwen2/3: single digits.
    Qwen,
    /// Llama 3: digit runs of 1..=3.
    Llama3,
    /// Qwen3.5: as Qwen, with `\p{M}` joined to the letter runs.
    Qwen35,
    /// GPT-2 (ByteLevel `use_regex`).
    Gpt2,
}

#[derive(Clone, Debug)]
struct AddedToken {
    content: String,
    id: u32,
    /// Split out even without `parse_special` (llama.cpp's user-defined tokens; unused for
    /// tokenizer.json, where `parse_special = false` is not supported).
    user_defined: bool,
}

/// A loaded tokenizer. Immutable; `encode`/`decode` take `&self`.
pub struct Tokenizer {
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
    /// llama.cpp special-token splitting: indices into `added`, each token's every
    /// occurrence split out in this order (longest first). `None`: HF's leftmost-longest.
    special_order: Option<Vec<usize>>,
    /// Ids decoded as their raw text, never through the byte map (llama.cpp's control and
    /// user-defined tokens).
    verbatim_ids: std::collections::HashSet<u32>,
    /// ByteLevel `add_prefix_space`: a space before every piece not starting with one.
    add_prefix_space: bool,
    /// ByteLevel `use_regex`: the GPT-2 pattern applied to every piece.
    byte_level_regex: bool,
    added: Vec<AddedToken>,
    /// first byte -> indices into `added`, longest content first
    added_by_first: HashMap<u8, Vec<usize>>,
    special_ids: std::collections::HashSet<u32>,
    /// Ids that decode to nothing (llama.cpp's UNUSED and BYTE token types in BPE vocabs).
    empty_ids: std::collections::HashSet<u32>,
    byte_chars: [char; 256],
    char_bytes: HashMap<char, u8>,
    prefix: Vec<u32>,
    suffix: Vec<u32>,
    /// GGUF: the BOS id `encode(.., true)` prepends (llama.cpp's `add_bos` rule).
    bos: Option<u32>,
}

fn fmt_err(m: impl std::fmt::Display) -> Error {
    Error::Format(format!("tokenizer.json: {m}"))
}

fn unsupported(m: impl std::fmt::Display) -> Error {
    Error::Unsupported(format!("tokenizer.json: {m}"))
}

/// GPT-2 byte <-> printable character map.
fn byte_chars() -> [char; 256] {
    let mut map = ['\0'; 256];
    let mut extra = 0u32;
    for b in 0..256u32 {
        let printable = (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || (0xae..=0xff).contains(&b);
        let cp = if printable {
            b
        } else {
            extra += 1;
            255 + extra
        };
        map[b as usize] = char::from_u32(cp).unwrap_or('\0');
    }
    map
}

fn in_table(t: &[(u32, u32)], c: char) -> bool {
    let c = c as u32;
    t.binary_search_by(|&(lo, hi)| {
        if hi < c {
            std::cmp::Ordering::Less
        } else if lo > c {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    })
    .is_ok()
}

impl Classes {
    fn l(self, c: char) -> bool {
        match (c.is_ascii(), self) {
            (true, _) => c.is_ascii_alphabetic(),
            (false, Classes::Hf) => in_table(unicode_tables::LETTER, c),
            (false, Classes::LlamaCpp) => in_table(llama_cpp_tables::LETTER, c),
        }
    }
    fn n(self, c: char) -> bool {
        match (c.is_ascii(), self) {
            (true, _) => c.is_ascii_digit(),
            (false, Classes::Hf) => in_table(unicode_tables::NUMBER, c),
            (false, Classes::LlamaCpp) => in_table(llama_cpp_tables::NUMBER, c),
        }
    }
    fn s(self, c: char) -> bool {
        match (c.is_ascii(), self) {
            (true, _) => matches!(c, ' ' | '\t'..='\r'),
            (false, Classes::Hf) => in_table(unicode_tables::SPACE, c),
            (false, Classes::LlamaCpp) => in_table(llama_cpp_tables::SPACE, c),
        }
    }
    /// `[^\s\p{L}\p{N}]`
    fn other(self, c: char) -> bool {
        !self.s(c) && !self.l(c) && !self.n(c)
    }
    /// `\p{M}` (HF's table; only the Qwen3.5 pattern, read from tokenizer.json, uses it).
    fn m(self, c: char) -> bool {
        !c.is_ascii() && in_table(unicode_tables::MARK, c)
    }
    /// Whether `c` matches the contraction letter `want` (ASCII lowercase) case-insensitively.
    fn fold_eq(self, c: char, want: char) -> bool {
        c == want || c.to_ascii_lowercase() == want || (self == Classes::Hf && want == 's' && c == '\u{17f}')
    }
}

fn is_crlf(c: char) -> bool {
    c == '\r' || c == '\n'
}

/// Whether NFC could change text containing `c`.
fn nfc_unstable(c: char) -> bool {
    !c.is_ascii() && in_table(unicode_tables::NFC_UNSTABLE, c)
}

/// Pre-tokenize `text` into pieces (byte ranges) with leftmost-first alternation.
fn split(text: &str, pattern: Pattern, cl: Classes) -> Vec<&str> {
    let is_l = |c: char| cl.l(c);
    let is_n = |c: char| cl.n(c);
    let is_s = |c: char| cl.s(c);
    // Qwen3.5 joins marks to letters: `[\p{L}\p{M}]` runs and `[^\s\p{L}\p{M}\p{N}]`
    let marks = pattern == Pattern::Qwen35;
    let is_lm = |c: char| cl.l(c) || (marks && cl.m(c));
    let is_other = |c: char| cl.other(c) && !(marks && cl.m(c));
    let cs: Vec<(usize, char)> = text.char_indices().collect();
    let n = cs.len();
    let at = |i: usize| cs[i].1;
    let run = |from: usize, f: &dyn Fn(char) -> bool| {
        let mut j = from;
        while j < n && f(at(j)) {
            j += 1;
        }
        j
    };
    // contraction after an apostrophe at i; `fold` = case-insensitive (HF: Unicode
    // folding, where only U+017F LONG S folds onto one of these ASCII letters; llama.cpp:
    // ASCII case only)
    let contraction = |i: usize, fold: bool| -> Option<usize> {
        if at(i) != '\'' {
            return None;
        }
        let eq = |j: usize, want: char| {
            j < n && {
                let c = at(j);
                c == want || (fold && cl.fold_eq(c, want))
            }
        };
        for alt in ["s", "t", "re", "ve", "m", "ll", "d"] {
            if alt.chars().enumerate().all(|(k, w)| eq(i + 1 + k, w)) {
                return Some(i + 1 + alt.len());
            }
        }
        None
    };
    let byte = |i: usize| if i < n { cs[i].0 } else { text.len() };
    let mut out = vec![];
    let mut i = 0;
    while i < n {
        let c = at(i);
        let end = match pattern {
            Pattern::Qwen | Pattern::Qwen35 | Pattern::Llama3 => (|| {
                if let Some(e) = contraction(i, true) {
                    return e;
                }
                // [^\r\n\p{L}\p{N}]?\p{L}+ (Qwen3.5: [\p{L}\p{M}]+; a mark may also be the
                // optional first character, which then starts the run itself)
                if !is_crlf(c) && !is_l(c) && !is_n(c) && i + 1 < n && is_lm(at(i + 1)) {
                    return run(i + 1, &is_lm);
                }
                if is_lm(c) {
                    return run(i, &is_lm);
                }
                // \p{N} or \p{N}{1,3}
                if is_n(c) {
                    let max = if pattern == Pattern::Llama3 { 3 } else { 1 };
                    let mut j = i + 1;
                    while j < n && j - i < max && is_n(at(j)) {
                        j += 1;
                    }
                    return j;
                }
                // ' '?[^\s\p{L}\p{N}]+[\r\n]*
                if c == ' ' && i + 1 < n && is_other(at(i + 1)) {
                    return run(run(i + 1, &is_other), &is_crlf);
                }
                if is_other(c) {
                    return run(run(i, &is_other), &is_crlf);
                }
                // whitespace: \s*[\r\n]+ | \s+(?!\S) | \s+
                let r = run(i, &is_s);
                if let Some(p) = (i..r).rev().find(|&p| is_crlf(at(p))) {
                    return p + 1;
                }
                if r == n || r - i < 2 { r } else { r - 1 }
            })(),
            Pattern::Gpt2 => (|| {
                if let Some(e) = contraction(i, false) {
                    return e;
                }
                for f in [&is_l as &dyn Fn(char) -> bool, &is_n, &is_other] {
                    if c == ' ' && i + 1 < n && f(at(i + 1)) {
                        return run(i + 1, f);
                    }
                    if f(c) {
                        return run(i, f);
                    }
                }
                let r = run(i, &is_s);
                if r == n || r - i < 2 { r } else { r - 1 }
            })(),
        };
        out.push(&text[byte(i)..byte(end)]);
        i = end;
    }
    out
}

impl Tokenizer {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Tokenizer> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        Tokenizer::from_json(&json::parse_bytes(&bytes)?)
    }

    pub fn from_json(j: &Json) -> Result<Tokenizer> {
        let get = |k: &str| j.get(k).unwrap_or(&Json::Null);
        // normalizer
        let nfc = match get("normalizer") {
            Json::Null => false,
            n if n.get("type").and_then(Json::as_str) == Some("NFC") => true,
            n if n.get("type").and_then(Json::as_str) == Some("Sequence") && n.get("normalizers").and_then(Json::as_array).is_some_and(|a| a.is_empty()) => false,
            n => return Err(unsupported(format!("normalizer {}", n.to_json()))),
        };
        // pre-tokenizer
        let pt = get("pre_tokenizer");
        let ty = |x: &Json| x.get("type").and_then(Json::as_str).unwrap_or("").to_string();
        let flag = |x: &Json, k: &str| x.get(k).and_then(Json::as_bool).unwrap_or(false);
        // ByteLevel's use_regex defaults to true when absent (as in HF)
        let use_regex = |x: &Json| x.get("use_regex").and_then(Json::as_bool).unwrap_or(true);
        let (split, add_prefix_space, byte_level_regex) = match ty(pt).as_str() {
            "ByteLevel" => (None, flag(pt, "add_prefix_space"), use_regex(pt)),
            "Sequence" => {
                let items = pt.get("pretokenizers").and_then(Json::as_array).unwrap_or(&[]);
                let [split_cfg, bl] = items else { return Err(unsupported(format!("pre_tokenizer {}", pt.to_json()))) };
                let pat = split_cfg.get("pattern").and_then(|p| p.get("Regex")).and_then(Json::as_str);
                let pattern = match pat {
                    Some(QWEN_PATTERN) => Pattern::Qwen,
                    Some(QWEN35_PATTERN) => Pattern::Qwen35,
                    Some(LLAMA3_PATTERN) => Pattern::Llama3,
                    _ => return Err(unsupported(format!("split pattern {pat:?}"))),
                };
                let ok = ty(split_cfg) == "Split"
                    && split_cfg.get("behavior").and_then(Json::as_str) == Some("Isolated")
                    && !flag(split_cfg, "invert")
                    && ty(bl) == "ByteLevel";
                if !ok {
                    return Err(unsupported(format!("pre_tokenizer {}", pt.to_json())));
                }
                (Some(pattern), flag(bl, "add_prefix_space"), use_regex(bl))
            }
            _ => return Err(unsupported(format!("pre_tokenizer {}", pt.to_json()))),
        };
        if ty(get("decoder")) != "ByteLevel" {
            return Err(unsupported(format!("decoder {}", get("decoder").to_json())));
        }
        // model
        let m = get("model");
        let empty_or_null = |k: &str| m.get(k).is_none_or(|v| v.is_null() || v.as_str() == Some(""));
        let model_ok = ty(m) == "BPE"
            && m.get("dropout").is_none_or(Json::is_null)
            && !flag(m, "byte_fallback")
            && empty_or_null("continuing_subword_prefix")
            && empty_or_null("end_of_word_suffix");
        if !model_ok {
            return Err(unsupported("model must be byte-level BPE without dropout, byte fallback or affixes"));
        }
        let mut vocab = HashMap::new();
        let mut id_to_token: Vec<Option<String>> = vec![];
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
        let mut merges = HashMap::new();
        for (rank, mj) in m.get("merges").and_then(Json::as_array).ok_or_else(|| fmt_err("model.merges missing"))?.iter().enumerate() {
            let (a, b) = match mj {
                Json::String(s) => {
                    let mut it = s.split(' ');
                    match (it.next(), it.next(), it.next()) {
                        (Some(a), Some(b), None) => (a.to_string(), b.to_string()),
                        _ => return Err(fmt_err(format!("merge {s:?}"))),
                    }
                }
                Json::Array(p) => match p.as_slice() {
                    [Json::String(a), Json::String(b)] => (a.clone(), b.clone()),
                    _ => return Err(fmt_err(format!("merge {}", mj.to_json()))),
                },
                _ => return Err(fmt_err(format!("merge {}", mj.to_json()))),
            };
            let id = |s: &str| vocab.get(s).copied().ok_or_else(|| fmt_err(format!("merge token {s:?} not in vocab")));
            let (ia, ib, im) = (id(&a)?, id(&b)?, id(&format!("{a}{b}"))?);
            if merges.insert((ia, ib), (rank as u32, im)).is_some() {
                return Err(fmt_err(format!("duplicate merge {a:?} {b:?}")));
            }
        }
        let bc = byte_chars();
        let mut byte_ids = [None; 256];
        for (b, c) in bc.iter().enumerate() {
            byte_ids[b] = vocab.get(&c.to_string()).copied();
        }
        // added tokens
        let mut added = vec![];
        let mut special_ids = std::collections::HashSet::new();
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
            put(&mut id_to_token, id, &content)?;
            if special {
                special_ids.insert(id);
            }
            added.push(AddedToken { content, id, user_defined: false });
        }
        let mut added_by_first: HashMap<u8, Vec<usize>> = HashMap::new();
        for (i, t) in added.iter().enumerate() {
            added_by_first.entry(t.content.as_bytes()[0]).or_default().push(i);
        }
        for v in added_by_first.values_mut() {
            v.sort_by_key(|&i| std::cmp::Reverse(added[i].content.len()));
        }
        let mut templates = 0;
        let (prefix, suffix) = post_processor(get("post_processor"), &mut templates)?;
        let char_bytes = bc.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        Ok(Tokenizer {
            vocab,
            id_to_token,
            merges,
            byte_ids,
            ignore_merges: flag(m, "ignore_merges"),
            nfc,
            split,
            classes: Classes::Hf,
            special_order: None,
            verbatim_ids: std::collections::HashSet::new(),
            add_prefix_space,
            byte_level_regex,
            added,
            added_by_first,
            special_ids,
            empty_ids: std::collections::HashSet::new(),
            byte_chars: bc,
            char_bytes,
            prefix,
            suffix,
            bos: None,
        })
    }

    /// The BOS id that `encode(text, true)` prepends, for a GGUF tokenizer: llama.cpp's
    /// `llama_vocab_get_add_bos` (the `tokenizer.ggml.add_bos_token` key, else the
    /// pre-tokenizer's default: true for Llama 3, false for Qwen2) and its BOS id. `None` when
    /// no BOS is added, and for tokenizer.json (whose post-processor template decides).
    pub fn adds_bos(&self) -> Option<u32> {
        self.bos
    }

    /// Largest id + 1.
    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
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
    /// (e.g. a BOS token) is applied. Errors (`Unsupported`) on text that NFC could change
    /// when the tokenizer normalises with NFC. Special tokens written in the text are
    /// recognised (`encode_with(text, add_special_tokens, true)`).
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        self.encode_with(text, add_special_tokens, true)
    }

    /// [`Tokenizer::encode`] with llama.cpp's `parse_special` switch (`llama_tokenize`).
    /// With `parse_special` (what `encode` does), every special token written in the text is
    /// split out as its id. Without it, only user-defined tokens are (llama.cpp's
    /// `tokenizer_st_partition` skips control and unknown tokens), so text such as
    /// `<|endoftext|>` is tokenised as plain text, as `llama-perplexity` and
    /// `llama-tokenize --no-parse-special` do. `parse_special = false` is defined for GGUF
    /// tokenizers only; a tokenizer.json gives `Error::Unsupported`.
    pub fn encode_with(&self, text: &str, add_special_tokens: bool, parse_special: bool) -> Result<Vec<u32>> {
        let mut ids = if add_special_tokens { self.prefix.clone() } else { vec![] };
        if let Some(order) = &self.special_order {
            let order: Vec<usize> = order.iter().copied().filter(|&k| parse_special || self.added[k].user_defined).collect();
            for frag in self.split_specials(text, &order) {
                match frag {
                    Ok(id) => ids.push(id),
                    Err(t) => self.encode_plain(t, &mut ids)?,
                }
            }
            if add_special_tokens {
                ids.extend_from_slice(&self.suffix);
            }
            return Ok(ids);
        }
        if !parse_special {
            return Err(unsupported("parse_special = false (llama.cpp semantics) needs a GGUF tokenizer"));
        }
        let bytes = text.as_bytes();
        let (mut start, mut i) = (0, 0);
        while i < bytes.len() {
            let hit = self.added_by_first.get(&bytes[i]).and_then(|c| c.iter().map(|&k| &self.added[k]).find(|t| bytes[i..].starts_with(t.content.as_bytes())));
            match hit {
                Some(t) => {
                    self.encode_plain(&text[start..i], &mut ids)?;
                    ids.push(t.id);
                    i += t.content.len();
                    start = i;
                }
                None => i += 1,
            }
        }
        self.encode_plain(&text[start..], &mut ids)?;
        if add_special_tokens {
            ids.extend_from_slice(&self.suffix);
        }
        Ok(ids)
    }

    /// llama.cpp's special-token splitting: for each token in `order`, every (leftmost,
    /// non-overlapping) occurrence in the remaining text fragments is split out. Fragments
    /// in order: `Ok(id)` for a token, `Err(text)` for non-empty plain text.
    fn split_specials<'t>(&self, text: &'t str, order: &[usize]) -> Vec<std::result::Result<u32, &'t str>> {
        let mut frags = if text.is_empty() { vec![] } else { vec![Err(text)] };
        for &k in order {
            let t = &self.added[k];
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

    /// Text without added tokens: normalise (check), pre-tokenize, byte-level BPE.
    fn encode_plain(&self, text: &str, ids: &mut Vec<u32>) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        if self.nfc
            && let Some(c) = text.chars().find(|&c| nfc_unstable(c))
        {
            return Err(Error::Unsupported(format!("text contains U+{:04X}, which NFC normalisation could change (not implemented)", c as u32)));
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

    /// Bytes of `ids`. As HF's ByteLevel decoder, per token (added tokens included): its
    /// characters mapped back to bytes if all are in the byte map, else its raw UTF-8.
    pub fn decode_bytes(&self, ids: &[u32], skip_special_tokens: bool) -> Result<Vec<u8>> {
        let mut out = vec![];
        for &id in ids {
            if (skip_special_tokens && self.special_ids.contains(&id)) || self.empty_ids.contains(&id) {
                continue;
            }
            let tok = self.id_to_token(id).ok_or_else(|| Error::InvalidArgument(format!("unknown token id {id}")))?;
            if self.verbatim_ids.contains(&id) {
                out.extend_from_slice(tok.as_bytes());
                continue;
            }
            let mapped: Option<Vec<u8>> = tok.chars().map(|c| self.char_bytes.get(&c).copied()).collect();
            match mapped {
                Some(b) => out.extend(b),
                None => out.extend_from_slice(tok.as_bytes()),
            }
        }
        Ok(out)
    }

    /// Text of `ids`; invalid UTF-8 (e.g. a split multi-byte character) becomes U+FFFD.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        Ok(String::from_utf8_lossy(&self.decode_bytes(ids, skip_special_tokens)?).into_owned())
    }
}

/// (prefix ids, suffix ids) of the single-sequence template.
fn post_processor(p: &Json, templates: &mut usize) -> Result<(Vec<u32>, Vec<u32>)> {
    match p.get("type").and_then(Json::as_str) {
        None if p.is_null() => Ok((vec![], vec![])),
        Some("ByteLevel") => Ok((vec![], vec![])),
        Some("Sequence") => {
            let (mut pre, mut suf) = (vec![], vec![]);
            for q in p.get("processors").and_then(Json::as_array).unwrap_or(&[]) {
                let (a, b) = post_processor(q, templates)?;
                pre.extend(a);
                suf.extend(b);
            }
            Ok((pre, suf))
        }
        Some("TemplateProcessing") => {
            // HF applies a Sequence's processors in turn (later prefixes go first); one
            // template is all real tokenizers use, so refuse more rather than model that
            *templates += 1;
            if *templates > 1 {
                return Err(unsupported("more than one TemplateProcessing"));
            }
            let specials = p.get("special_tokens");
            let ids_of = |name: &str| -> Result<Vec<u32>> {
                let ids = specials.and_then(|s| s.get(name)).and_then(|s| s.get("ids")).and_then(Json::as_array).ok_or_else(|| fmt_err(format!("template token {name:?}")))?;
                ids.iter().map(|i| i.as_u64().and_then(|x| u32::try_from(x).ok()).ok_or_else(|| fmt_err("template id"))).collect()
            };
            let (mut pre, mut suf, mut seen_a) = (vec![], vec![], false);
            for item in p.get("single").and_then(Json::as_array).ok_or_else(|| fmt_err("template without `single`"))? {
                if let Some(s) = item.get("SpecialToken") {
                    let ids = ids_of(s.get("id").and_then(Json::as_str).unwrap_or(""))?;
                    if seen_a { suf.extend(ids) } else { pre.extend(ids) }
                } else if item.get("Sequence").and_then(|s| s.get("id")).and_then(Json::as_str) == Some("A") && !seen_a {
                    seen_a = true;
                } else {
                    return Err(unsupported(format!("template item {}", item.to_json())));
                }
            }
            Ok((pre, suf))
        }
        _ => Err(unsupported(format!("post_processor {}", p.to_json()))),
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
        assert_eq!(s("a\n\n  b", Pattern::Qwen), ["a", "\n\n", " ", " b"]);
        assert_eq!(s("hi!!\n", Pattern::Qwen), ["hi", "!!\n"]);
        assert_eq!(s("x   ", Pattern::Qwen), ["x", "   "]);
        assert_eq!(s("I'M", Pattern::Qwen), ["I", "'M"]);
        assert_eq!(s("I'M", Pattern::Gpt2), ["I", "'", "M"]);
        // llama.cpp: no LONG S folding; Unicode 16 letters are not letters yet
        assert_eq!(s("x'\u{17f}x", Pattern::Qwen), ["x", "'\u{17f}", "x"]);
        assert_eq!(split("x'\u{17f}x", Pattern::Qwen, Classes::LlamaCpp), ["x", "'\u{17f}x"]);
        assert_eq!(s("a\u{1c89}", Pattern::Qwen), ["a\u{1c89}"]);
        assert_eq!(split("a\u{1c89}", Pattern::Qwen, Classes::LlamaCpp), ["a", "\u{1c89}"]);
        assert_eq!(s(" hello  world", Pattern::Gpt2), [" hello", " ", " world"]);
    }
}
