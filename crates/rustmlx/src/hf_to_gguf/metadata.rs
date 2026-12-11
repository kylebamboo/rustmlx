//! The model-name metadata `convert_hf_to_gguf.py` writes (`general.name`, `.basename`,
//! `.finetune`, `.version`, `.size_label`, `.organization`, the model-card keys), ported from
//! gguf-py `metadata.py` (`Metadata.load`, `get_model_id_components`, `id_to_title`,
//! `apply_metadata_heuristic`, `set_gguf_meta_model`) and `conversion/base.py`
//! `prepare_metadata` at llama.cpp 1579b02.
//!
//! Sources, first set wins: the `README.md` model card's YAML front matter, then
//! `_name_or_path` in `config.json` (when it has at most one `/`), then the directory name;
//! `--name` overrides `general.name` only; `general.size_label` falls back to the parameter
//! count.
//!
//! The model card is read with a small YAML subset (docs/QUANTIZE.md, "general.name and
//! friends"): top-level `key: value` lines with plain, quoted or `[flow]` scalar values (a
//! plain scalar may continue on indented lines, folded as PyYAML folds it) and block
//! sequences of scalars, typed as PyYAML's `safe_load` types them. A key the converter
//! reads whose value is outside the subset (block scalars, nested mappings, multi-line
//! quoted or flow scalars, a non-string where the converter needs a string) or that PyYAML
//! rejects is refused rather than guessed; other keys are skipped unparsed. Character classes are ASCII where Python's are Unicode
//! (`\d`, `isdecimal`), which only matters for non-ASCII digits in a name.

use crate::gguf::{ArrayValue, Value};
use crate::json::Json;
use crate::{Error, Result};
use std::path::{Component, Path};

fn unsup(m: impl std::fmt::Display) -> Error {
    Error::Unsupported(format!("HF conversion: README.md model card: {m}"))
}

// ---- names -------------------------------------------------------------------------------

fn is_cased(c: char) -> bool {
    c.is_lowercase() || c.is_uppercase()
}

/// Python `str.title()`.
fn py_title(w: &str) -> String {
    let mut out = String::new();
    let mut prev_cased = false;
    for c in w.chars() {
        if prev_cased { out.extend(c.to_lowercase()) } else { out.extend(c.to_uppercase()) }
        prev_cased = is_cased(c);
    }
    out
}

/// Python `str.islower()`.
fn py_islower(w: &str) -> bool {
    w.chars().any(char::is_lowercase) && !w.chars().any(char::is_uppercase)
}

fn all_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

/// `\d+([.]\d+)*`
fn dotted_digits(s: &str) -> bool {
    s.split('.').all(all_digits)
}

/// `Metadata.id_to_title`: `-` becomes a space; all-lower-case words are title-cased unless
/// they match `^(v\d+(?:\.\d+)*|\d.*)$`.
pub(crate) fn id_to_title(s: &str) -> String {
    let keep = |w: &str| w.strip_prefix('v').is_some_and(dotted_digits) || w.starts_with(|c: char| c.is_ascii_digit());
    s.trim().replace('-', " ").split_whitespace().map(|w| if py_islower(w) && !keep(w) { py_title(w) } else { w.to_string() }).collect::<Vec<_>>().join(" ")
}

/// `gguf.utility.model_weight_count_rounded_notation(n, min_digits=2)`.
pub(crate) fn size_label(n: u64) -> String {
    let nf = n as f64;
    let (x, suffix) = if nf > 1e12 {
        (nf * 1e-12, "T")
    } else if nf > 1e9 {
        (nf * 1e-9, "B")
    } else if nf > 1e6 {
        (nf * 1e-6, "M")
    } else {
        (nf * 1e-3, "K")
    };
    // Python round() is round-half-even; str(int).lstrip('0')
    let r = x.round_ties_even() as u64;
    let digits = if r == 0 { 0 } else { r.to_string().len() };
    let fix = 2usize.saturating_sub(digits);
    format!("{x:.fix$}{suffix}")
}

fn strip_prefix_ci<'a>(s: &'a str, p: &str) -> Option<&'a str> {
    (s.len() >= p.len() && s.is_char_boundary(p.len()) && s[..p.len()].eq_ignore_ascii_case(p)).then(|| &s[p.len()..])
}

/// `(v|iter)?\d+([.]\d+)*`, ignoring case.
fn re_version(p: &str) -> bool {
    let r = strip_prefix_ci(p, "iter").or_else(|| strip_prefix_ci(p, "v")).unwrap_or(p);
    dotted_digits(r)
}

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// `i?q\d(_\w)*|b?fp?(16|32)`, ignoring case.
fn re_quant_type(p: &str) -> bool {
    let l = p.to_ascii_lowercase();
    let q = l.strip_prefix('i').unwrap_or(&l);
    if let Some(r) = q.strip_prefix('q') {
        let mut cs = r.chars();
        if cs.next().is_some_and(|c| c.is_ascii_digit()) {
            let rest: Vec<char> = cs.collect();
            if rest.len().is_multiple_of(2) && rest.chunks(2).all(|c| c[0] == '_' && is_word(c[1])) {
                return true;
            }
        }
    }
    let r = l.strip_prefix('b').unwrap_or(&l);
    let Some(r) = r.strip_prefix('f') else { return false };
    let r = r.strip_prefix('p').unwrap_or(r);
    r == "16" || r == "32"
}

/// `\d+([._]\d+)?[KMBT][\d]?`, ignoring case.
fn re_size_core(s: &str) -> bool {
    let b = s.as_bytes();
    let digits = |i: usize| b[i..].iter().take_while(|c| c.is_ascii_digit()).count();
    let mut i = digits(0);
    if i == 0 {
        return false;
    }
    if i < b.len() && (b[i] == b'.' || b[i] == b'_') {
        let n = digits(i + 1);
        if n == 0 {
            return false;
        }
        i += 1 + n;
    }
    if i >= b.len() || !matches!(b[i].to_ascii_uppercase(), b'K' | b'M' | b'B' | b'T') {
        return false;
    }
    i += 1;
    if i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    i == b.len()
}

/// `(([A]|\d+[x])?\d+([._]\d+)?[KMBT][\d]?|small|mini|medium|large|x?xl)`, ignoring case.
fn re_size(p: &str) -> bool {
    let l = p.to_ascii_lowercase();
    if ["small", "mini", "medium", "large", "xl", "xxl"].contains(&l.as_str()) {
        return true;
    }
    if re_size_core(&l) || l.strip_prefix('a').is_some_and(re_size_core) {
        return true;
    }
    let n = l.bytes().take_while(u8::is_ascii_digit).count();
    n > 0 && l[n..].strip_prefix('x').is_some_and(re_size_core)
}

/// The result of `Metadata.get_model_id_components`.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct IdComponents {
    pub full: String,
    pub org: Option<String>,
    pub basename: Option<String>,
    pub finetune: Option<String>,
    pub version: Option<String>,
    pub size_label: Option<String>,
}

const T_BASENAME: u8 = 1;
const T_SIZE: u8 = 2;
const T_FINETUNE: u8 = 4;
const T_VERSION: u8 = 8;
const T_TYPE: u8 = 16;

/// `Metadata.get_model_id_components(model_id, total_params)` for a model (`total_params >= 0`).
pub(crate) fn model_id_components(model_id: &str, total_params: u64) -> IdComponents {
    if model_id.contains(' ') {
        return IdComponents { full: model_id.to_string(), ..Default::default() };
    }
    let (mut org, full) = match model_id.split_once('/') {
        Some((o, f)) => (Some(o.to_string()), f.to_string()),
        None => (None, model_id.to_string()),
    };
    if org.as_deref().is_some_and(|o| o.starts_with('.')) {
        org = None;
    }
    let mut parts: Vec<String> = full.split('-').filter(|p| !p.is_empty()).map(str::to_string).collect();
    let mut types = vec![0u8; parts.len()];
    for i in 0..parts.len() {
        let part = parts[i].clone();
        if re_version(&part) {
            types[i] |= T_VERSION;
        } else if re_quant_type(&part) {
            types[i] |= T_TYPE;
            parts[i] = part.to_uppercase();
        } else if i > 0 && re_size(&part) {
            let mut p: Vec<char> = part.replace('_', ".").chars().collect();
            // bloom-7b1 notation: 7b1 -> 7.1b
            if p.last().is_some_and(char::is_ascii_digit) && p.len() >= 2 {
                let (a, b) = (p[p.len() - 1], p[p.len() - 2]);
                p.truncate(p.len() - 2);
                p.extend(['.', a, b]);
            }
            let n = p.len();
            if n > 1 && p[n - 2].is_ascii_digit() && "kmbt".contains(p[n - 1]) {
                p[n - 1] = p[n - 1].to_ascii_uppercase();
            }
            if total_params != 0 {
                let head: String = p[..n - 1].iter().collect();
                if let Ok(v) = head.parse::<f64>() {
                    let k = " KMBT".find(p[n - 1]).map_or(-1, |k| k as i32);
                    let label = if k < 0 { v * 0.001 } else { v * 1000f64.powi(k) };
                    let thr = (7 * u128::from(total_params) / 8) as f64;
                    if (label - total_params as f64).abs() > thr {
                        // likely a context length
                        types[i] |= T_FINETUNE;
                        p[n - 1] = p[n - 1].to_ascii_lowercase();
                    }
                }
            }
            if types[i] == 0 {
                types[i] |= T_SIZE;
            }
            parts[i] = p.into_iter().collect();
        } else if i > 0 && ["chat", "instruct", "vision", "lora"].contains(&part.to_ascii_lowercase().as_str()) {
            types[i] |= T_FINETUNE;
        }
    }
    // word-based size labels are dropped when a number-based one is present
    if parts.iter().zip(&types).any(|(n, t)| t & T_SIZE != 0 && n.bytes().any(|c| c.is_ascii_digit())) {
        for (n, t) in parts.iter().zip(types.iter_mut()) {
            if *t & T_SIZE != 0 && n.chars().all(char::is_alphabetic) {
                *t &= !T_SIZE;
            }
        }
    }
    let mut at_start = true;
    for (part, t) in parts.iter().zip(types.iter_mut()) {
        if at_start && ((*t == 0 && part.starts_with(char::is_alphabetic)) || *t & T_VERSION != 0) {
            *t |= T_BASENAME;
        } else {
            at_start = false;
            if *t == 0 {
                *t |= T_FINETUNE;
            }
        }
    }
    for t in types.iter_mut().rev() {
        if *t & T_BASENAME != 0 && *t != T_BASENAME {
            *t &= !T_BASENAME;
        } else {
            break;
        }
    }
    let join = |f: &dyn Fn(u8) -> bool| {
        let mut v: Vec<&str> = vec![];
        for (n, t) in parts.iter().zip(&types) {
            if f(*t) {
                v.push(n);
            }
        }
        v
    };
    let some = |v: Vec<&str>| Some(v.join("-")).filter(|s| !s.is_empty());
    let mut basename = some(join(&|t| t & T_BASENAME != 0));
    let mut sizes = join(&|t| t & T_SIZE != 0);
    let mut seen = vec![];
    sizes.retain(|s| if seen.contains(s) { false } else { seen.push(*s); true });
    let size_label = some(sizes);
    let finetune = some(join(&|t| t & T_FINETUNE != 0));
    let version = some(join(&|t| t & T_VERSION != 0 && t & T_BASENAME == 0));
    if size_label.is_none() && finetune.is_none() && version.is_none() {
        basename = None;
    }
    IdComponents { full, org, basename, finetune, version, size_label }
}

/// `pathlib.Path(dir).name`: the last component, `.` components dropped (so `.` gives "").
pub(crate) fn py_path_name(p: &Path) -> String {
    match p.components().rfind(|c| !matches!(c, Component::CurDir)) {
        Some(Component::Normal(s)) => s.to_string_lossy().into_owned(),
        Some(Component::ParentDir) => "..".into(),
        _ => String::new(),
    }
}

// ---- YAML front matter (subset) ------------------------------------------------------------

/// A YAML value as `yaml.safe_load` would type it, as far as the converter cares.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Yaml {
    Null,
    Str(String),
    /// A scalar of another type (bool, int, float, timestamp).
    NonStr,
    List(Vec<Yaml>),
    /// A nested mapping (a Python dict).
    Map,
    /// Outside the subset we read; the reason.
    Unsupported(String),
}

fn sign(s: &str) -> &str {
    s.strip_prefix(['-', '+']).unwrap_or(s)
}

fn digits_us(s: &str) -> bool {
    s.bytes().all(|b| b.is_ascii_digit() || b == b'_')
}

/// `(?::[0-5]?[0-9])+` with a non-empty first segment checked by the caller.
fn sexagesimal_tail(segs: &[&str]) -> bool {
    !segs.is_empty() && segs.iter().all(|s| matches!(s.as_bytes(), [d] if d.is_ascii_digit()) || matches!(s.as_bytes(), [a, b] if (b'0'..=b'5').contains(a) && b.is_ascii_digit()))
}

/// `[eE][-+][0-9]+` or nothing.
fn exp_opt(s: &str) -> bool {
    s.is_empty() || s.strip_prefix(['e', 'E']).and_then(|r| r.strip_prefix(['-', '+'])).is_some_and(all_digits)
}

/// PyYAML 6 `Resolver` implicit int.
fn yaml_int(s: &str) -> bool {
    let t = sign(s);
    if let Some(r) = t.strip_prefix("0b")
        && !r.is_empty() && r.bytes().all(|b| b == b'0' || b == b'1' || b == b'_')
    {
        return true;
    }
    if let Some(r) = t.strip_prefix("0x")
        && !r.is_empty() && r.bytes().all(|b| b.is_ascii_hexdigit() || b == b'_')
    {
        return true;
    }
    if let Some(r) = t.strip_prefix('0')
        && (r.is_empty() || r.bytes().all(|b| (b'0'..=b'7').contains(&b) || b == b'_'))
    {
        return true;
    }
    if t.starts_with(|c: char| ('1'..='9').contains(&c)) {
        let segs: Vec<&str> = t.split(':').collect();
        if digits_us(segs[0]) && (segs.len() == 1 || sexagesimal_tail(&segs[1..])) {
            return true;
        }
    }
    false
}

/// PyYAML 6 `Resolver` implicit float.
fn yaml_float(s: &str) -> bool {
    let t = sign(s);
    let signed = t.len() != s.len();
    if matches!(t, ".inf" | ".Inf" | ".INF") || (!signed && matches!(t, ".nan" | ".NaN" | ".NAN")) {
        return true;
    }
    // \.[0-9][0-9_]*([eE][-+][0-9]+)?  (no sign)
    if !signed && let Some(r) = t.strip_prefix('.') {
        let n = r.bytes().take_while(|b| b.is_ascii_digit() || *b == b'_').count();
        if r.starts_with(|c: char| c.is_ascii_digit()) && exp_opt(&r[n..]) {
            return true;
        }
    }
    if !t.starts_with(|c: char| c.is_ascii_digit()) {
        return false;
    }
    // [0-9][0-9_]*\.[0-9_]*([eE][-+][0-9]+)?
    if let Some((a, b)) = t.split_once('.') {
        let n = b.bytes().take_while(|c| c.is_ascii_digit() || *c == b'_').count();
        if digits_us(a) && exp_opt(&b[n..]) {
            return true;
        }
        // [0-9][0-9_]*(:[0-5]?[0-9])+\.[0-9_]*
        let segs: Vec<&str> = a.split(':').collect();
        if segs.len() > 1 && digits_us(segs[0]) && sexagesimal_tail(&segs[1..]) && digits_us(b) {
            return true;
        }
    }
    false
}

/// A plain scalar's type under PyYAML's `safe_load` (`Unsupported` for timestamps' look-alikes:
/// we do not decide those).
fn plain(s: &str) -> Yaml {
    match s {
        "" | "~" | "null" | "Null" | "NULL" => return Yaml::Null,
        "yes" | "Yes" | "YES" | "no" | "No" | "NO" | "true" | "True" | "TRUE" | "false" | "False" | "FALSE" | "on" | "On" | "ON" | "off" | "Off" | "OFF" => return Yaml::NonStr,
        "=" | "<<" => return Yaml::Unsupported(format!("value {s:?}")),
        _ => {}
    }
    if yaml_int(s) || yaml_float(s) {
        return Yaml::NonStr;
    }
    let b = s.as_bytes();
    if b.len() >= 6 && b[..4].iter().all(u8::is_ascii_digit) && b[4] == b'-' && b[5].is_ascii_digit() {
        return Yaml::Unsupported(format!("{s:?} may be a YAML timestamp"));
    }
    Yaml::Str(s.to_string())
}

/// Parse a quoted scalar at the start of `s`; returns the value and the rest.
fn quoted(s: &str) -> std::result::Result<(String, &str), String> {
    let cs: Vec<(usize, char)> = s.char_indices().collect();
    let q = cs.first().map_or('"', |c| c.1);
    let mut out = String::new();
    let mut i = 1;
    while i < cs.len() {
        let c = cs[i].1;
        i += 1;
        if c == q {
            if q == '\'' && cs.get(i).is_some_and(|n| n.1 == '\'') {
                i += 1;
                out.push('\'');
                continue;
            }
            return Ok((out, &s[cs[i - 1].0 + 1..]));
        }
        if q == '"' && c == '\\' {
            let Some(&(_, e)) = cs.get(i) else { break };
            i += 1;
            let n = match e {
                'x' => 2,
                'u' => 4,
                'U' => 8,
                _ => 0,
            };
            if n > 0 {
                let h: String = cs.iter().skip(i).take(n).map(|c| c.1).collect();
                i += n;
                let ch = u32::from_str_radix(&h, 16).ok().filter(|_| h.len() == n).and_then(char::from_u32);
                out.push(ch.ok_or_else(|| format!("escape {h:?}"))?);
                continue;
            }
            out.push(match e {
                '\\' => '\\',
                '"' => '"',
                '/' => '/',
                ' ' => ' ',
                'n' => '\n',
                't' | '\t' => '\t',
                'r' => '\r',
                '0' => '\0',
                _ => return Err(format!("escape \\{e}")),
            });
            continue;
        }
        out.push(c);
    }
    Err("unterminated quoted scalar".into())
}

/// What may follow a value on its line: nothing, or a comment.
fn trailing_ok(r: &str) -> bool {
    let t = r.trim_start_matches(' ');
    t.is_empty() || (t.starts_with('#') && t.len() < r.len())
}

/// Whether `s` (non-empty, no leading space) starts a plain scalar in block context
/// (PyYAML's `check_plain`): not an indicator, except `-`, `?` and `:` followed by a
/// non-space.
fn starts_plain(s: &str) -> bool {
    let mut cs = s.chars();
    match cs.next() {
        None => false,
        Some('-' | '?' | ':') => cs.next().is_some_and(|n| n != ' '),
        Some(c) => !"#,[]{}&*!|>'\"%@`".contains(c),
    }
}

/// Whether a plain line `t` would be read as a mapping key (`key: ...` or `key:`), comments
/// aside.
fn plain_key_like(t: &str) -> bool {
    let t = match t.find(" #") {
        Some(i) => &t[..i],
        None => t,
    }
    .trim_end_matches(' ');
    t.contains(": ") || t.ends_with(':')
}

/// A one-line value (after `key:` or `- `).
fn inline(s: &str) -> Yaml {
    let s = s.trim_start_matches(' ');
    let Some(c) = s.chars().next() else { return Yaml::Null };
    match c {
        '"' | '\'' => match quoted(s) {
            Ok((v, r)) if trailing_ok(r) => Yaml::Str(v),
            Ok(_) => Yaml::Unsupported("text after a quoted scalar".into()),
            Err(e) => Yaml::Unsupported(e),
        },
        '[' => flow_seq(&s[1..]),
        '#' => Yaml::Null,
        _ if !starts_plain(s) => Yaml::Unsupported(format!("value starting with {c:?}")),
        _ => {
            let v = match s.find(" #") {
                Some(i) => &s[..i],
                None => s,
            }
            .trim_end_matches(' ');
            if v.contains(": ") || v.ends_with(':') {
                return Yaml::Unsupported(format!("plain scalar {v:?} with ': '"));
            }
            plain(v)
        }
    }
}

/// A one-line flow sequence of scalars (after the `[`).
fn flow_seq(mut s: &str) -> Yaml {
    let mut items = vec![];
    loop {
        s = s.trim_start_matches(' ');
        if let Some(r) = s.strip_prefix(']') {
            return if trailing_ok(r) { Yaml::List(items) } else { Yaml::Unsupported("text after a flow sequence".into()) };
        }
        let (item, rest) = match s.chars().next() {
            None => return Yaml::Unsupported("multi-line flow sequence".into()),
            Some('"' | '\'') => match quoted(s) {
                Ok((v, r)) => (Yaml::Str(v), r),
                Err(e) => return Yaml::Unsupported(e),
            },
            // PyYAML's flow context: `-` starts a plain scalar only before a non-space; `?`
            // and `:` never do; plain scalars stop at `,?[]{}` (`?` starts a pair)
            Some(c) if !starts_plain(s) || matches!(c, '?' | ':') => {
                return Yaml::Unsupported("flow sequence item".into());
            }
            Some(_) => {
                let n = s.find([',', ']']).unwrap_or(s.len());
                let v = s[..n].trim_end_matches(' ');
                if v.contains(": ") || v.contains(" #") || v.ends_with(':') || v.contains(['?', '[', '{', '}']) {
                    return Yaml::Unsupported(format!("flow item {v:?}"));
                }
                (plain(v), &s[n..])
            }
        };
        items.push(item);
        let r = rest.trim_start_matches(' ');
        s = match r.strip_prefix(',') {
            Some(r) => r,
            None if r.starts_with(']') => r,
            None => return Yaml::Unsupported("flow sequence".into()),
        };
    }
}

fn is_blank_or_comment(l: &str) -> bool {
    let t = l.trim_start_matches(' ');
    t.is_empty() || t.starts_with('#')
}

fn is_seq_line(t: &str) -> bool {
    t == "-" || t.starts_with("- ")
}

fn indent(l: &str) -> usize {
    l.len() - l.trim_start_matches(' ').len()
}

/// Whether the text `t` (no leading space) starts a mapping entry: a plain `key: ...` /
/// `key:`, or a quoted key followed by `:`. A quoted key followed by `:` and no space is an
/// error in PyYAML (block context needs the space).
fn key_like(t: &str) -> std::result::Result<bool, String> {
    if t.starts_with(['"', '\'']) {
        return match quoted(t) {
            Ok((_, after)) if after.starts_with(':') => {
                if after.len() == 1 || after[1..].starts_with(' ') {
                    Ok(true)
                } else {
                    Err("a quoted key followed by ':' without a space".into())
                }
            }
            _ => Ok(false),
        };
    }
    Ok(!t.starts_with('[') && plain_key_like(t))
}

/// A plain scalar that starts with `first` (its text, no leading space) and may continue on
/// the `rest` lines, read as PyYAML's `scan_plain` does in block context: each line is
/// trimmed; a single line break between two lines becomes a space, `n > 1` breaks (blank
/// lines between) become `n - 1` newlines; trailing blank lines are dropped. A comment ends
/// the scalar. Continuation lines must be indented (a column-0 line ends the scalar, and
/// what follows is then an error or a new key, both refused here); text after a comment and
/// `: ` / a trailing `:` (a key spanning lines, an error in PyYAML) are refused.
fn folded_plain(first: &str, rest: &[&str]) -> Yaml {
    let mut out = String::new();
    let mut breaks = 0;
    let mut ended = false;
    for (n, l) in std::iter::once(first).chain(rest.iter().copied()).enumerate() {
        let t = if n == 0 { l } else { &l[indent(l)..] };
        if n > 0 {
            if t.is_empty() {
                breaks += 1;
                continue;
            }
            if t.starts_with('#') {
                ended = true;
                continue;
            }
            if ended {
                return Yaml::Unsupported("text after a comment in a multi-line plain scalar".into());
            }
            if indent(l) == 0 {
                return Yaml::Unsupported(format!("line {l:?} after a multi-line plain scalar"));
            }
            match breaks {
                1 => out.push(' '),
                b => out.extend(std::iter::repeat_n('\n', b - 1)),
            }
        }
        let (body, comment) = match t.find(" #") {
            Some(j) => (&t[..j], true),
            None => (t, false),
        };
        let body = body.trim_end_matches(' ');
        if body.contains(": ") || body.ends_with(':') {
            return Yaml::Unsupported(format!("plain scalar line {body:?} with ': '"));
        }
        out.push_str(body);
        ended = comment;
        breaks = 1;
    }
    plain(&out)
}

/// A top-level value spanning `inline_part` and the indented `block` lines after it.
fn block_value(inline_part: &str, block: &[&str]) -> Yaml {
    let head = inline_part.trim_start_matches(' ');
    let Some(k) = block.iter().position(|l| !is_blank_or_comment(l)) else { return inline(head) };
    if !head.is_empty() && !head.starts_with('#') {
        // a value on the key's line continued on the next lines: only a plain scalar can be
        return if starts_plain(head) { folded_plain(head, block) } else { Yaml::Unsupported("a value continued on the next line (multi-line quoted or flow scalar)".into()) };
    }
    let i0 = indent(block[k]);
    let t0 = &block[k][i0..];
    if is_seq_line(t0) {
        let mut items = vec![];
        for l in block.iter().filter(|l| !is_blank_or_comment(l)) {
            let t = &l[indent(l)..];
            if indent(l) != i0 || !is_seq_line(t) {
                return Yaml::Unsupported("a block sequence item spanning lines or nested".into());
            }
            let rest = &t[1..];
            items.push(match key_like(rest.trim_start_matches(' ')) {
                Ok(true) => Yaml::Map,
                Ok(false) => inline(rest),
                Err(e) => Yaml::Unsupported(e),
            });
        }
        return Yaml::List(items);
    }
    match key_like(t0) {
        Err(e) => Yaml::Unsupported(e),
        Ok(true) => {
            // a nested mapping: each line at its indentation is a key (or a sequence item of
            // the key before), deeper lines belong to the values
            for l in block.iter().filter(|l| !is_blank_or_comment(l)) {
                let (i, t) = (indent(l), &l[indent(l)..]);
                if i < i0 || (i == i0 && !is_seq_line(t) && key_like(t) != Ok(true)) {
                    return Yaml::Unsupported(format!("nested mapping line {l:?}"));
                }
            }
            Yaml::Map
        }
        // a scalar on the next line(s)
        Ok(false) if starts_plain(t0) => folded_plain(t0, &block[k + 1..]),
        Ok(false) if block[k + 1..].iter().all(|l| is_blank_or_comment(l)) => inline(t0),
        Ok(false) => Yaml::Unsupported("a multi-line non-plain value (block, quoted or flow scalar)".into()),
    }
}

/// The model card's front matter as `Metadata.load_model_card` reads it, in our subset:
/// top-level keys in order (PyYAML keeps the last of duplicates).
pub(crate) fn parse_front_matter(readme: &str) -> Result<Vec<(String, Yaml)>> {
    // open(..., "r") translates \r\n and \r; str.splitlines() also splits on these
    let text = readme.replace("\r\n", "\n").replace('\r', "\n");
    let lines: Vec<&str> = text.split(['\n', '\u{b}', '\u{c}', '\u{1c}', '\u{1d}', '\u{1e}', '\u{85}', '\u{2028}', '\u{2029}']).collect();
    let lines = if text.ends_with(['\n', '\u{b}', '\u{c}', '\u{1c}', '\u{1d}', '\u{1e}', '\u{85}', '\u{2028}', '\u{2029}']) { &lines[..lines.len() - 1] } else { &lines[..] };
    if lines.first() != Some(&"---") {
        return Ok(vec![]);
    }
    let body: Vec<&str> = lines[1..].iter().copied().take_while(|l| *l != "---").collect();
    let yaml = (body.join("\n") + "\n").replace("- no\n", "- \"no\"\n").replace('\t', "  ");
    let lines: Vec<&str> = yaml.lines().collect();
    let mut out: Vec<(String, Yaml)> = vec![];
    let mut i = 0;
    while i < lines.len() {
        let l = lines[i];
        i += 1;
        if is_blank_or_comment(l) {
            continue;
        }
        if l.starts_with(' ') || is_seq_line(l) || l.starts_with(['%', '&', '!', '?', '{', '[', '|', '>', '*']) || l == "..." {
            if out.is_empty() && is_seq_line(l) {
                // a top-level sequence: not a mapping, so the converter ignores the card
                return Ok(vec![]);
            }
            return Err(unsup(format!("front matter line {l:?} (a top-level `key: value` mapping is supported)")));
        }
        let (key, rest) = if l.starts_with(['"', '\'']) {
            match quoted(l) {
                // block context: the `:` must be followed by a space (or end the line)
                Ok((k, r)) if r.starts_with(':') && (r.len() == 1 || r[1..].starts_with(' ')) => (k, &r[1..]),
                _ => return Err(unsup(format!("front matter key in {l:?}"))),
            }
        } else {
            let Some(c) = l.match_indices(':').map(|(c, _)| c).find(|&c| c + 1 == l.len() || l[c + 1..].starts_with(' ')) else {
                return Err(unsup(format!("front matter line {l:?}")));
            };
            (l[..c].trim_end_matches(' ').to_string(), &l[c + 1..])
        };
        if key == "<<" {
            return Err(unsup("merge key `<<`"));
        }
        let start = i;
        while i < lines.len() && (lines[i].starts_with(' ') || lines[i].is_empty() || is_seq_line(lines[i]) || lines[i].starts_with('#')) {
            i += 1;
        }
        let v = block_value(rest, &lines[start..i]);
        out.retain(|(k, _)| *k != key);
        out.push((key, v));
    }
    Ok(out)
}

// ---- Metadata.load -----------------------------------------------------------------------

#[derive(Default)]
struct Entry {
    name: Option<String>,
    version: Option<String>,
    organization: Option<String>,
    repo_url: Option<String>,
}

#[derive(Default)]
struct Meta {
    name: Option<String>,
    author: Option<String>,
    version: Option<String>,
    organization: Option<String>,
    finetune: Option<String>,
    basename: Option<String>,
    description: Option<String>,
    size_label: Option<String>,
    license: Option<String>,
    license_name: Option<String>,
    license_link: Option<String>,
    source_url: Option<String>,
    source_doi: Option<String>,
    source_uuid: Option<String>,
    source_repo_url: Option<String>,
    base_models: Option<Vec<Entry>>,
    datasets: Option<Vec<Entry>>,
    tags: Option<Vec<String>>,
    languages: Option<Vec<String>>,
}

fn card_get<'a>(card: &'a [(String, Yaml)], key: &str) -> Option<&'a Yaml> {
    card.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

/// `use_model_card_metadata` over `keys` in order: the first non-null string.
fn card_str(card: &[(String, Yaml)], keys: &[&str]) -> Result<Option<String>> {
    for k in keys {
        match card_get(card, k) {
            None | Some(Yaml::Null) => {}
            Some(Yaml::Str(s)) => return Ok(Some(s.clone())),
            Some(Yaml::Unsupported(why)) => return Err(unsup(format!("`{k}`: {why}"))),
            Some(_) => return Err(unsup(format!("`{k}` is not a string"))),
        }
    }
    Ok(None)
}

/// `use_array_model_card_metadata`: appends a string or a list of strings.
fn card_append(card: &[(String, Yaml)], key: &str, to: &mut Option<Vec<String>>) -> Result<()> {
    let items: Vec<Yaml> = match card_get(card, key) {
        None | Some(Yaml::Null) => return Ok(()),
        Some(Yaml::Str(s)) => vec![Yaml::Str(s.clone())],
        Some(Yaml::List(l)) => l.clone(),
        Some(Yaml::NonStr | Yaml::Map) => vec![],
        Some(Yaml::Unsupported(why)) => return Err(unsup(format!("`{key}`: {why}"))),
    };
    let v = to.get_or_insert_with(Vec::new);
    for it in items {
        match it {
            Yaml::Str(s) => v.push(s),
            _ => return Err(unsup(format!("`{key}` has a non-string item"))),
        }
    }
    Ok(())
}

/// The `base_model` / `datasets` entries.
fn card_entries(card: &[(String, Yaml)], keys: &[&str], total: u64) -> Result<Option<Vec<Entry>>> {
    let Some((key, v)) = keys.iter().find_map(|k| card_get(card, k).map(|v| (*k, v))) else { return Ok(None) };
    let items: Vec<Yaml> = match v {
        Yaml::Str(s) => vec![Yaml::Str(s.clone())],
        Yaml::List(l) => l.clone(),
        Yaml::Null | Yaml::NonStr | Yaml::Map => vec![],
        Yaml::Unsupported(why) => return Err(unsup(format!("`{key}`: {why}"))),
    };
    let mut out = vec![];
    for it in items {
        let mut e = Entry::default();
        match it {
            Yaml::Str(id) => {
                if id.starts_with("http://") || id.starts_with("https://") || id.starts_with("ssh://") {
                    e.repo_url = Some(id.clone());
                    // re.match(r"https?://huggingface.co/([^/]+/[^/]+)$", id)
                    let m = id.contains("huggingface.co").then(|| id.strip_prefix("http://").or_else(|| id.strip_prefix("https://"))).flatten().and_then(|r| {
                        let host: Vec<char> = r.chars().take(15).collect();
                        let ok = host.len() == 15 && host[..11].iter().collect::<String>() == "huggingface" && host[12..].iter().collect::<String>() == "co/";
                        let rest: String = r.chars().skip(15).collect();
                        let p: Vec<&str> = rest.split('/').collect();
                        (ok && p.len() == 2 && !p[0].is_empty() && !p[1].is_empty()).then_some(rest)
                    });
                    if let Some(mid) = m {
                        let c = model_id_components(&mid, total);
                        e.name = Some(id_to_title(&c.full));
                        e.organization = c.org.as_deref().map(id_to_title);
                        e.version = c.version;
                    }
                } else {
                    let c = model_id_components(&id, total);
                    e.name = Some(id_to_title(&c.full));
                    e.organization = c.org.as_deref().map(id_to_title);
                    e.version = c.version;
                    if let Some(o) = &c.org {
                        e.repo_url = Some(format!("https://huggingface.co/{o}/{}", c.full));
                    }
                }
            }
            Yaml::Null | Yaml::NonStr => {} // logged by the converter and kept as an empty entry
            Yaml::Map => return Err(unsup(format!("`{key}` entries given as mappings"))),
            Yaml::List(_) | Yaml::Unsupported(_) => return Err(unsup(format!("`{key}` item"))),
        }
        out.push(e);
    }
    Ok(Some(out))
}

fn fill_from_id(m: &mut Meta, id: &str, total: u64) {
    let c = model_id_components(id, total);
    m.name.get_or_insert_with(|| id_to_title(&c.full));
    if m.organization.is_none() {
        m.organization = c.org.as_deref().map(id_to_title);
    }
    m.basename = m.basename.take().or(c.basename);
    m.finetune = m.finetune.take().or(c.finetune);
    m.version = m.version.take().or(c.version);
    m.size_label = m.size_label.take().or(c.size_label);
}

/// The `general.*` name and model-card keys `convert_hf_to_gguf.py` writes for the model
/// directory `dir` (as given on the command line), in its order. `name`: `--model-name`.
/// `total_params`: the converted tensors' element count.
pub(crate) fn name_metadata(dir: &Path, cfg: &Json, name: Option<&str>, total_params: u64) -> Result<Vec<(String, Value)>> {
    let readme = dir.join("README.md");
    let card = if readme.is_file() {
        let bytes = std::fs::read(&readme).map_err(|e| Error::Io(format!("{}: {e}", readme.display())))?;
        let text = String::from_utf8(bytes).map_err(|_| unsup("not UTF-8"))?;
        parse_front_matter(&text)?
    } else {
        vec![]
    };
    let mut m = Meta {
        name: card_str(&card, &["name", "model_name"])?,
        author: card_str(&card, &["author", "model_author", "model_creator"])?,
        version: card_str(&card, &["version", "model_version"])?,
        organization: card_str(&card, &["organization", "model_organization"])?,
        description: card_str(&card, &["description", "model_description"])?,
        finetune: card_str(&card, &["finetune", "model_finetune"])?,
        basename: card_str(&card, &["basename", "model_basename", "model_type"])?,
        size_label: card_str(&card, &["size_label", "model_size_label"])?,
        source_url: card_str(&card, &["url", "model_url"])?,
        source_doi: card_str(&card, &["doi", "model_doi"])?,
        source_uuid: card_str(&card, &["uuid", "model_uuid"])?,
        source_repo_url: card_str(&card, &["repo_url", "model_repo_url"])?,
        base_models: card_entries(&card, &["base_model", "base_models", "base_model_sources"], total_params)?,
        datasets: card_entries(&card, &["datasets", "dataset", "dataset_sources"], total_params)?,
        license_name: card_str(&card, &["license_name"])?,
        license_link: card_str(&card, &["license_link"])?,
        ..Default::default()
    };
    m.license = match card_get(&card, "license") {
        None | Some(Yaml::Null) => None,
        Some(Yaml::Str(s)) => Some(s.clone()),
        Some(Yaml::List(l)) => Some(l.iter().map(|x| if let Yaml::Str(s) = x { Ok(s.as_str()) } else { Err(unsup("`license` has a non-string item")) }).collect::<Result<Vec<_>>>()?.join(",")),
        Some(Yaml::Unsupported(why)) => return Err(unsup(format!("`license`: {why}"))),
        Some(_) => return Err(unsup("`license` is not a string")),
    };
    card_append(&card, "tags", &mut m.tags)?;
    card_append(&card, "pipeline_tag", &mut m.tags)?;
    card_append(&card, "languages", &mut m.languages)?;
    card_append(&card, "language", &mut m.languages)?;
    if let Some(id) = cfg.get("_name_or_path").and_then(Json::as_str).filter(|s| s.matches('/').count() <= 1) {
        fill_from_id(&mut m, id, total_params);
    }
    let dir_name = py_path_name(dir);
    fill_from_id(&mut m, &dir_name, total_params);
    if let Some(n) = name {
        m.name = Some(n.to_string());
    }
    if m.size_label.is_none() && total_params > 0 {
        m.size_label = Some(size_label(total_params));
    }

    let mut md: Vec<(String, Value)> = vec![];
    let mut s = |k: &str, v: &Option<String>| {
        if let Some(v) = v.as_ref().filter(|v| !v.is_empty()) {
            md.push((k.to_string(), Value::String(v.clone())));
        }
    };
    s("general.name", &m.name);
    s("general.author", &m.author);
    s("general.version", &m.version);
    s("general.organization", &m.organization);
    s("general.finetune", &m.finetune);
    s("general.basename", &m.basename);
    s("general.description", &m.description);
    s("general.size_label", &m.size_label);
    s("general.license", &m.license);
    s("general.license.name", &m.license_name);
    s("general.license.link", &m.license_link);
    s("general.source.url", &m.source_url);
    s("general.source.doi", &m.source_doi);
    s("general.source.uuid", &m.source_uuid);
    s("general.source.repo_url", &m.source_repo_url);
    for (what, list) in [("base_model", &m.base_models), ("dataset", &m.datasets)] {
        let Some(list) = list else { continue };
        md.push((format!("general.{what}.count"), Value::U32(list.len() as u32)));
        for (i, e) in list.iter().enumerate() {
            for (f, v) in [("name", &e.name), ("version", &e.version), ("organization", &e.organization), ("repo_url", &e.repo_url)] {
                if let Some(v) = v.as_ref().filter(|v| !v.is_empty()) {
                    md.push((format!("general.{what}.{i}.{f}"), Value::String(v.clone())));
                }
            }
        }
    }
    for (k, v) in [("general.tags", &m.tags), ("general.languages", &m.languages)] {
        if let Some(v) = v.as_ref().filter(|v| !v.is_empty()) {
            md.push((k.to_string(), Value::Array(ArrayValue::String(v.clone()))));
        }
    }
    Ok(md)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn titles_and_size_labels() {
        assert_eq!(id_to_title("tiny-qwen3"), "Tiny Qwen3");
        assert_eq!(id_to_title("Qwen3-0.6B"), "Qwen3 0.6B");
        assert_eq!(id_to_title("my-model-v1.2"), "My Model v1.2");
        assert_eq!(id_to_title("synthetic"), "Synthetic");
        assert_eq!(id_to_title("qwen3b-x"), "Qwen3B X");
        assert_eq!(size_label(596_049_920), "596M");
        assert_eq!(size_label(1_234_000), "1.2M");
        assert_eq!(size_label(8_030_261_248), "8.0B");
        assert_eq!(size_label(70_553_706_496), "71B");
        assert_eq!(size_label(450_000), "450K");
    }

    #[test]
    fn components() {
        let c = model_id_components("Qwen/Qwen3-0.6B-Instruct-v2", 600_000_000);
        assert_eq!(c.org.as_deref(), Some("Qwen"));
        assert_eq!(c.basename.as_deref(), Some("Qwen3"));
        assert_eq!(c.size_label.as_deref(), Some("0.6B"));
        assert_eq!(c.finetune.as_deref(), Some("Instruct"));
        assert_eq!(c.version.as_deref(), Some("v2"));
        // a size far from the parameter count is a context length: a finetune, lower-cased
        let c = model_id_components("llama-7b-32k", 7_000_000_000);
        assert_eq!((c.size_label.as_deref(), c.finetune.as_deref()), (Some("7B"), Some("32k")));
        assert_eq!(model_id_components("bloom-7b1", 0).size_label.as_deref(), Some("7.1B"));
        assert_eq!(model_id_components("synthetic", 10).basename, None);
        assert!(re_quant_type("Q4_K_M") && re_quant_type("bf16") && !re_quant_type("iq4_xs"));
        assert_eq!(py_path_name(Path::new(".")), "");
        assert_eq!(py_path_name(Path::new("a/b/.")), "b");
        assert_eq!(py_path_name(Path::new("a/..")), "..");
    }

    #[test]
    fn yaml_scalars() {
        for s in ["1", "-1", "0x1f", "0b10", "017", "1_000", "1:30", "1.5", "1.", ".5", "1e3x", "1.0e+3", ".inf", "-.Inf", ".nan", "yes", "Off"] {
            let want = s != "1e3x";
            assert_eq!(plain(s) == Yaml::NonStr, want, "{s}");
        }
        for s in ["0.6B", "apache-2.0", "llama3.1", "v1", "1e3", "-.nan", "+.5", "08", "1:60", "text-generation"] {
            assert_eq!(plain(s), Yaml::Str(s.into()), "{s}");
        }
        assert_eq!(plain("~"), Yaml::Null);
        assert!(matches!(plain("2024-01-02"), Yaml::Unsupported(_)));
    }

    #[test]
    fn front_matter() {
        let card = "---\nlicense: apache-2.0\nlanguage:\n- en\n- no\ntags: [a, 'b c', \"d\"]\nbase_model:\n  - Qwen/Qwen3-0.6B-Base\nwidget:\n  - text: hi\n    x: y\nextra: >-\n  long\n  text\nname: # comment\n---\n# Title\n";
        let f = parse_front_matter(card).unwrap();
        let get = |k: &str| card_get(&f, k).cloned();
        assert_eq!(get("license"), Some(Yaml::Str("apache-2.0".into())));
        assert_eq!(get("language"), Some(Yaml::List(vec![Yaml::Str("en".into()), Yaml::Str("no".into())])));
        assert_eq!(get("tags"), Some(Yaml::List(vec![Yaml::Str("a".into()), Yaml::Str("b c".into()), Yaml::Str("d".into())])));
        assert_eq!(get("base_model"), Some(Yaml::List(vec![Yaml::Str("Qwen/Qwen3-0.6B-Base".into())])));
        assert!(matches!(get("widget"), Some(Yaml::Unsupported(_))));
        assert!(matches!(get("extra"), Some(Yaml::Unsupported(_))));
        assert_eq!(get("name"), Some(Yaml::Null));
        assert!(parse_front_matter("no front matter\n---\n").unwrap().is_empty());
        assert!(parse_front_matter("---\n- a\n---\n").unwrap().is_empty());
        assert!(parse_front_matter("---\n  indented: x\n---\n").is_err());
        // a plain scalar on the next line(s) is a string (folded), not a mapping
        let f = parse_front_matter("---\nbase_model:\n  Qwen/Qwen3-0.6B\ntags:\n  a\n  b\n\n  c\nx:\n  k: v\n---\n").unwrap();
        assert_eq!(card_get(&f, "base_model"), Some(&Yaml::Str("Qwen/Qwen3-0.6B".into())));
        assert_eq!(card_get(&f, "tags"), Some(&Yaml::Str("a b\nc".into())));
        assert_eq!(card_get(&f, "x"), Some(&Yaml::Map));
    }

    /// Every case of `tests/fixtures/hf_metadata_cases.json` (gguf-py's `Metadata.load` and
    /// `set_gguf_meta_model`, scripts/gen_hf_metadata_fixtures.py): the same keys, values and
    /// order, or a refusal where the converter fails or the card is outside our YAML subset.
    #[test]
    fn agrees_with_gguf_py() {
        let fx = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hf_metadata_cases.json");
        let fx = crate::json::parse_bytes(&std::fs::read(fx).unwrap()).unwrap();
        let root = std::env::temp_dir().join(format!("rustmlx-hfmeta-{}", std::process::id()));
        let (mut same, mut refused) = (0, 0);
        for (n, c) in fx.get("cases").unwrap().as_array().unwrap().iter().enumerate() {
            let s = |k: &str| c.get(k).and_then(Json::as_str);
            let dir = root.join(n.to_string()).join(s("dir").unwrap());
            std::fs::create_dir_all(&dir).unwrap();
            let cfg = match s("name_or_path") {
                Some(p) => format!("{{\"_name_or_path\": {}}}", Json::String(p.into()).to_json()),
                None => "{}".into(),
            };
            std::fs::write(dir.join("config.json"), &cfg).unwrap();
            if let Some(r) = s("readme") {
                std::fs::write(dir.join("README.md"), r).unwrap();
            }
            let cfg = crate::json::parse(&cfg).unwrap();
            let ours = name_metadata(&dir, &cfg, s("model_name"), c.get("total").unwrap().as_u64().unwrap());
            let what = format!("case {n}: {:?} {:?} {:?}", s("dir"), s("name_or_path"), s("readme_key"));
            let Some(keys) = c.get("keys") else {
                assert!(ours.is_err(), "{what}: the converter fails ({:?}), we wrote {ours:?}", s("error"));
                refused += 1;
                continue;
            };
            if c.get("refuse").and_then(Json::as_bool) == Some(true) {
                assert!(ours.is_err(), "{what}: expected a refusal, got {ours:?}");
                refused += 1;
                continue;
            }
            let ours = ours.unwrap_or_else(|e| panic!("{what}: {e}"));
            let want: Vec<(String, Value)> = keys
                .as_array()
                .unwrap()
                .iter()
                .map(|k| {
                    let k = k.as_array().unwrap();
                    let v = match k[1].as_str().unwrap() {
                        "str" => Value::String(k[2].as_str().unwrap().into()),
                        "u32" => Value::U32(k[2].as_u64().unwrap() as u32),
                        "strs" => Value::Array(ArrayValue::String(k[2].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect())),
                        t => panic!("{what}: type {t}"),
                    };
                    (k[0].as_str().unwrap().to_string(), v)
                })
                .collect();
            assert_eq!(ours, want, "{what}");
            same += 1;
        }
        let _ = std::fs::remove_dir_all(&root);
        for sc in fx.get("scalars").unwrap().as_array().unwrap() {
            let sc = sc.as_array().unwrap();
            let (text, ty) = (sc[0].as_str().unwrap(), sc[1].as_str().unwrap());
            let ours = inline(text);
            match ty {
                "str" => assert_eq!(ours, Yaml::Str(sc[2].as_str().unwrap().into()), "{text:?}"),
                "NoneType" => assert_eq!(ours, Yaml::Null, "{text:?}"),
                "error" => assert!(matches!(ours, Yaml::Unsupported(_)), "{text:?}"),
                _ => assert_eq!(ours, Yaml::NonStr, "{text:?} ({ty})"),
            }
        }
        println!("{same} cases identical to gguf-py, {refused} refused");
        assert!(same > 200 && refused >= 10, "{same} identical, {refused} refused");
    }
}
