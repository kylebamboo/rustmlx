//! The model card's YAML front matter: the subset described in the parent module, typed as
//! PyYAML's `safe_load` types it.

use super::names::all_digits;
use super::unsup;
use crate::Result;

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
pub(super) fn plain(s: &str) -> Yaml {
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
pub(super) fn inline(s: &str) -> Yaml {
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
