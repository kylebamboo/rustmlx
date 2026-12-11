//! Model names: Python `str.title` emulation (`id_to_title`), `size_label`, and
//! `get_model_id_components` (`model_id_components`).

use std::path::{Component, Path};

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

pub(super) fn all_digits(s: &str) -> bool {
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
pub(super) fn re_quant_type(p: &str) -> bool {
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
