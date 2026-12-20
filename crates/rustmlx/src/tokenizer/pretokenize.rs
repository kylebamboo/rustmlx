//! The pre-tokenizer scanners: the Qwen2/3, Llama 3 and GPT-2 patterns as hand-written
//! scanners with leftmost-first alternation, their character classes (HF's or the GGUF reference's
//! tables), and the GPT-2 byte <-> character map.

use super::{gguf_ref_case_tables, gguf_ref_tables, unicode_tables};

/// Whose regex semantics the pre-tokenizer scanners reproduce.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Classes {
    /// HF `tokenizers` (Oniguruma): its Unicode tables; `(?i:'s|...)` folds case with
    /// Unicode simple folding (U+017F LONG S matches `s`).
    Hf,
    /// The GGUF reference: its own (older) Unicode tables; contractions fold ASCII case only.
    GgufRef,
}

pub(super) const QWEN_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// Qwen3.5: letters joined with combining marks (`[\p{L}\p{M}]+`), single digits.
pub(super) const QWEN35_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
pub(super) const LLAMA3_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Pattern {
    /// Qwen2/3: single digits.
    Qwen,
    /// Llama 3: digit runs of 1..=3.
    Llama3,
    /// Qwen3.5: as Qwen, with `\p{M}` joined to the letter runs.
    Qwen35,
    /// GPT-4o / Llama 4 (`PRE_TYPE_GPT4O`): camelCase-aware `[\p{L}\p{M}]` runs,
    /// attached contractions, 1..=3 digits, and `[\r\n/]*` punctuation tails.
    Gpt4o,
    /// Mistral Tekken (`PRE_TYPE_TEKKEN`): camelCase-aware `\p{L}` runs (no English
    /// contractions), single digits `\p{N}`, and `[\r\n/]*` punctuation tails.
    Tekken,
    /// Kimi K2 / Kimi-Linear (`kimi-k2`): Han runs on their own, camelCase-aware letter runs without
    /// Han, attached contractions, 1..=3 digits, `[\r\n]*` punctuation tails.
    KimiK2,
    /// MiniCPM5 (`minicpm5`): digit runs of 1..=3 are cut out first, the text between them is split with
    /// the Llama 3 pattern (the reference applies the two regexes one after the other).
    MiniCpm5,
    /// GPT-2 (ByteLevel `use_regex`).
    Gpt2,
}

/// `\p{Han}` as the GGUF reference tests it (CJK ideograph blocks and compatibility ideographs).
fn is_han(c: char) -> bool {
    matches!(c as u32, 0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x20000..=0x2A6DF | 0x2A700..=0x2B73F | 0x2B740..=0x2B81F | 0x2B820..=0x2CEAF | 0x2CEB0..=0x2EBEF | 0xF900..=0xFAFF | 0x2F800..=0x2FA1F)
}

/// GPT-2 byte <-> printable character map.
pub(super) fn byte_chars() -> [char; 256] {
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
            (false, Classes::GgufRef) => in_table(gguf_ref_tables::LETTER, c),
        }
    }
    fn n(self, c: char) -> bool {
        match (c.is_ascii(), self) {
            (true, _) => c.is_ascii_digit(),
            (false, Classes::Hf) => in_table(unicode_tables::NUMBER, c),
            (false, Classes::GgufRef) => in_table(gguf_ref_tables::NUMBER, c),
        }
    }
    fn s(self, c: char) -> bool {
        match (c.is_ascii(), self) {
            (true, _) => matches!(c, ' ' | '\t'..='\r'),
            (false, Classes::Hf) => in_table(unicode_tables::SPACE, c),
            (false, Classes::GgufRef) => in_table(gguf_ref_tables::SPACE, c),
        }
    }
    /// `[^\s\p{L}\p{N}]`
    fn other(self, c: char) -> bool {
        !self.s(c) && !self.l(c) && !self.n(c)
    }
    /// `\p{M}` (Qwen3.5 / Qwen4 pattern).
    fn m(self, c: char) -> bool {
        match (c.is_ascii(), self) {
            (true, _) => false,
            (false, Classes::Hf) => in_table(unicode_tables::MARK, c),
            (false, Classes::GgufRef) => in_table(gguf_ref_tables::MARK, c),
        }
    }
    /// A letter the `kimi-k2` pre-tokenizer counts as lowercase (the reference's lowercase flag): the
    /// complement, within letters, of the upper class `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]`.
    fn kimi_lower_only(self, c: char) -> bool {
        match (c.is_ascii(), self) {
            (true, _) => c.is_ascii_lowercase(),
            (false, Classes::Hf) => c.is_lowercase(),
            (false, Classes::GgufRef) => in_table(gguf_ref_case_tables::LOWER_ONLY, c),
        }
    }
    /// A letter in `\p{Lu}` (the `kimi-k2` lower class `[\p{Ll}\p{Lm}\p{Lo}\p{M}]` leaves it out).
    fn kimi_upper_only(self, c: char) -> bool {
        match (c.is_ascii(), self) {
            (true, _) => c.is_ascii_uppercase(),
            (false, Classes::Hf) => c.is_uppercase(),
            (false, Classes::GgufRef) => in_table(gguf_ref_case_tables::UPPER_ONLY, c),
        }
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
pub(super) fn nfc_unstable(c: char) -> bool {
    !c.is_ascii() && in_table(unicode_tables::NFC_UNSTABLE, c)
}

/// Pre-tokenize `text` into pieces (byte ranges) with leftmost-first alternation.
pub(super) fn split(text: &str, pattern: Pattern, cl: Classes) -> Vec<&str> {
    if pattern == Pattern::MiniCpm5 {
        // `\p{N}{1,3}` first; each piece between digit runs then through the Llama 3 branches without digits
        let (mut out, mut start) = (vec![], 0);
        let mut it = text.char_indices().peekable();
        while let Some((i, c)) = it.next() {
            if !cl.n(c) {
                continue;
            }
            out.extend(split(&text[start..i], Pattern::Llama3, cl));
            let mut end = i + c.len_utf8();
            for _ in 1..3 {
                match it.next_if(|&(_, d)| cl.n(d)) {
                    Some((j, d)) => end = j + d.len_utf8(),
                    None => break,
                }
            }
            out.push(&text[i..end]);
            start = end;
        }
        out.extend(split(&text[start..], Pattern::Llama3, cl));
        return out;
    }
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
    // folding, where only U+017F LONG S folds onto one of these ASCII letters; the GGUF reference:
    // ASCII case only)
    let contraction = |i: usize, fold: bool| -> Option<usize> {
        if i >= n || at(i) != '\'' {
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
            Pattern::Gpt4o | Pattern::Tekken => (|| {
                // Matches the GGUF reference's `PRE_TYPE_GPT4O` (`llama4`) and
                // `PRE_TYPE_TEKKEN` (`tekken` / `pixtral`, Mistral 3 / 4): Tekken drops contractions
                // and matches single `\p{N}` digits; both join `\p{M}` marks to letters.
                let is_tekken = matches!(pattern, Pattern::Tekken);
                let is_lm4 = |ch: char| cl.l(ch) || cl.m(ch);
                let is_up = |ch: char| is_lm4(ch) && !ch.is_ascii_lowercase();
                let is_lo = |ch: char| is_lm4(ch) && !ch.is_ascii_uppercase();
                let has_pref = !is_crlf(c) && !is_l(c) && !is_n(c);
                // Branch 1: [^\r\n\p{L}\p{N}]? U* L+ (contraction? for Gpt4o)
                for p in if has_pref { &[1usize, 0][..] } else { &[0][..] } {
                    let s = i + p;
                    if s >= n {
                        continue;
                    }
                    let u_max = run(s, &is_up);
                    for u_end in (s..=u_max).rev() {
                        let l_end = run(u_end, &is_lo);
                        if l_end > u_end {
                            return if is_tekken { l_end } else { contraction(l_end, true).unwrap_or(l_end) };
                        }
                    }
                }
                // Branch 2: [^\r\n\p{L}\p{N}]? U+ L* (contraction? for Gpt4o)
                for p in if has_pref { &[1usize, 0][..] } else { &[0][..] } {
                    let s = i + p;
                    if s >= n {
                        continue;
                    }
                    let u_max = run(s, &is_up);
                    if u_max > s {
                        let l_end = run(u_max, &is_lo);
                        return if is_tekken { l_end } else { contraction(l_end, true).unwrap_or(l_end) };
                    }
                }
                // Branch 3: \p{N} (Tekken) or \p{N}{1,3} (Gpt4o)
                if is_n(c) {
                    if is_tekken {
                        return i + 1;
                    }
                    let mut j = i + 1;
                    while j < n && j - i < 3 && is_n(at(j)) {
                        j += 1;
                    }
                    return j;
                }
                // Branch 4: ' '?[^\s\p{L}\p{N}]+[\r\n/]*
                let is_crlf_slash = |ch: char| is_crlf(ch) || ch == '/';
                if c == ' ' && i + 1 < n && cl.other(at(i + 1)) {
                    return run(run(i + 1, &|ch| cl.other(ch)), &is_crlf_slash);
                }
                if cl.other(c) {
                    return run(run(i, &|ch| cl.other(ch)), &is_crlf_slash);
                }
                // Branches 5-7: \s*[\r\n]+ | \s+(?!\S) | \s+
                let r = run(i, &is_s);
                if let Some(p) = (i..r).rev().find(|&p| is_crlf(at(p))) {
                    return p + 1;
                }
                if r == n || r - i < 2 { r } else { r - 1 }
            })(),
            Pattern::KimiK2 => (|| {
                // The GGUF reference's `unicode_split_kimi_k2`. `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]` is a
                // letter or mark that is not `\p{Ll}`, `[\p{Ll}\p{Lm}\p{Lo}\p{M}]` one that is not
                // `\p{Lu}`, both without Han: titlecase, modifier and other letters and marks belong to
                // both (the case sets are measured from the reference, `gguf_ref_case_tables`).
                if is_han(c) {
                    return run(i, &is_han);
                }
                let up = |ch: char| (cl.m(ch) || (cl.l(ch) && !cl.kimi_lower_only(ch))) && !is_han(ch);
                let lo = |ch: char| (cl.m(ch) || (cl.l(ch) && !cl.kimi_upper_only(ch))) && !is_han(ch);
                let has_pref = !is_crlf(c) && !is_l(c) && !is_n(c);
                for p in if has_pref { &[1usize, 0][..] } else { &[0][..] } {
                    let s = i + p;
                    let u_max = run(s, &up);
                    for u_end in (s..=u_max).rev() {
                        let l_end = run(u_end, &lo);
                        if l_end > u_end {
                            return contraction(l_end, true).unwrap_or(l_end);
                        }
                    }
                }
                for p in if has_pref { &[1usize, 0][..] } else { &[0][..] } {
                    let s = i + p;
                    let u_max = run(s, &up);
                    if u_max > s {
                        return contraction(run(u_max, &lo), true).unwrap_or_else(|| run(u_max, &lo));
                    }
                }
                if is_n(c) {
                    let mut j = i + 1;
                    while j < n && j - i < 3 && is_n(at(j)) {
                        j += 1;
                    }
                    return j;
                }
                if c == ' ' && i + 1 < n && cl.other(at(i + 1)) {
                    return run(run(i + 1, &|ch| cl.other(ch)), &is_crlf);
                }
                if cl.other(c) {
                    return run(run(i, &|ch| cl.other(ch)), &is_crlf);
                }
                let r = run(i, &is_s);
                if let Some(p) = (i..r).rev().find(|&p| is_crlf(at(p))) {
                    return p + 1;
                }
                if r == n || r - i < 2 { r } else { r - 1 }
            })(),
            Pattern::MiniCpm5 => unreachable!("handled before the scan"),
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
