//! Built-in Jinja2 filters and `is` tests used by GGUF `tokenizer.chat_template` programs.

use super::value::Value;
use crate::{Error, Result};
use std::cmp::Ordering;

/// Evaluated positional and keyword arguments passed to a filter, test, method, or callable.
#[derive(Clone, Debug, Default)]
pub struct EvalArgs {
    pub pos: Vec<Value>,
    pub kwargs: Vec<(String, Value)>,
}

impl EvalArgs {
    pub fn get(&self, pos_idx: usize, kw_name: &str) -> Option<&Value> {
        self.pos.get(pos_idx).or_else(|| {
            self.kwargs
                .iter()
                .find(|(k, _)| k == kw_name)
                .map(|(_, v)| v)
        })
    }

    pub fn get_kw(&self, kw_name: &str) -> Option<&Value> {
        self.kwargs
            .iter()
            .find(|(k, _)| k == kw_name)
            .map(|(_, v)| v)
    }

    pub fn bool_opt(&self, pos_idx: usize, kw_name: &str, default: bool) -> bool {
        self.get(pos_idx, kw_name).map_or(default, Value::is_truthy)
    }
}

fn ferr(msg: impl Into<String>) -> Error {
    Error::InvalidArgument(format!("chat_template: {}", msg.into()))
}

/// Extract a (possibly dotted) attribute/key/index path from `val` (used by `sort(attribute=...)`,
/// `map(attribute=...)`, `join(attribute=...)`, `selectattr`, `rejectattr`).
pub fn extract_attr_path(val: &Value, path: &str) -> Value {
    let mut cur = val.clone();
    for seg in path.split('.') {
        if cur.is_undefined() {
            return Value::Undefined;
        }
        if let Ok(idx) = seg.parse::<i64>() {
            let by_idx = cur.get_item(&Value::Int(idx));
            if !by_idx.is_undefined() {
                cur = by_idx;
                continue;
            }
        }
        let next = cur.get_attr(seg);
        cur = if next.is_undefined() {
            cur.get_item(&Value::Str(seg.to_string()))
        } else {
            next
        };
    }
    cur
}

/// Apply a named Jinja2 `is [not] <test>` predicate.
pub fn apply_test(name: &str, val: &Value, args: &EvalArgs) -> Result<bool> {
    match name {
        "defined" => Ok(!val.is_undefined()),
        "undefined" => Ok(val.is_undefined()),
        "none" => Ok(matches!(val, Value::None)),
        "boolean" => Ok(matches!(val, Value::Bool(_))),
        "true" => Ok(matches!(val, Value::Bool(true))),
        "false" => Ok(matches!(val, Value::Bool(false))),
        "number" => Ok(matches!(val, Value::Int(_) | Value::Float(_))),
        "integer" => Ok(matches!(val, Value::Int(_))),
        "float" => Ok(matches!(val, Value::Float(_))),
        "string" => Ok(matches!(val, Value::Str(_))),
        "mapping" => Ok(matches!(val, Value::Map(_) | Value::Namespace(_))),
        "sequence" => Ok(matches!(val, Value::List(_) | Value::Tuple(_) | Value::Str(_))),
        "iterable" => Ok(matches!(
            val,
            Value::List(_) | Value::Tuple(_) | Value::Str(_) | Value::Map(_)
        )),
        "callable" => Ok(matches!(val, Value::Builtin(_))),
        "odd" => val
            .as_i64()
            .map(|n| n % 2 != 0)
            .ok_or_else(|| ferr("'odd' test requires an integer")),
        "even" => val
            .as_i64()
            .map(|n| n % 2 == 0)
            .ok_or_else(|| ferr("'even' test requires an integer")),
        "divisibleby" => {
            let d = args
                .get(0, "num")
                .and_then(Value::as_i64)
                .ok_or_else(|| ferr("'divisibleby' requires a non-zero integer divisor"))?;
            if d == 0 {
                return Err(ferr("division by zero in 'divisibleby'"));
            }
            let n = val
                .as_i64()
                .ok_or_else(|| ferr("'divisibleby' target must be an integer"))?;
            Ok(n % d == 0)
        }
        "lower" => Ok(val.as_str().is_some_and(|s| {
            s.chars().any(char::is_alphabetic)
                && s.chars().all(|c| !c.is_alphabetic() || c.is_lowercase())
        })),
        "upper" => Ok(val.as_str().is_some_and(|s| {
            s.chars().any(char::is_alphabetic)
                && s.chars().all(|c| !c.is_alphabetic() || c.is_uppercase())
        })),
        "equalto" | "sameas" | "eq" => {
            let rhs = args
                .get(0, "other")
                .ok_or_else(|| ferr(format!("'{name}' test requires a comparison argument")))?;
            Ok(val.equals(rhs))
        }
        "ne" => {
            let rhs = args
                .get(0, "other")
                .ok_or_else(|| ferr("'ne' test requires a comparison argument"))?;
            Ok(!val.equals(rhs))
        }
        "lt" | "lessthan" => {
            let rhs = args.get(0, "other").ok_or_else(|| ferr("'lt' requires an argument"))?;
            Ok(val.compare(rhs)? == Ordering::Less)
        }
        "le" => {
            let rhs = args.get(0, "other").ok_or_else(|| ferr("'le' requires an argument"))?;
            Ok(val.compare(rhs)? != Ordering::Greater)
        }
        "gt" | "greaterthan" => {
            let rhs = args.get(0, "other").ok_or_else(|| ferr("'gt' requires an argument"))?;
            Ok(val.compare(rhs)? == Ordering::Greater)
        }
        "ge" => {
            let rhs = args.get(0, "other").ok_or_else(|| ferr("'ge' requires an argument"))?;
            Ok(val.compare(rhs)? != Ordering::Less)
        }
        "in" => {
            let seq = args.get(0, "seq").ok_or_else(|| ferr("'in' test requires a container"))?;
            seq.contains(val)
        }
        other => Err(ferr(format!("unknown Jinja test {other:?}"))),
    }
}

/// Apply a named Jinja2 filter `val | name(args)`.
pub fn apply_filter(name: &str, val: Value, args: &EvalArgs) -> Result<Value> {
    match name {
        "default" | "d" => {
            let fallback = args
                .get(0, "default_value")
                .cloned()
                .unwrap_or_else(|| Value::Str(String::new()));
            let check_bool = args.bool_opt(1, "boolean", false);
            if val.is_undefined() || (check_bool && !val.is_truthy()) {
                Ok(fallback)
            } else {
                Ok(val)
            }
        }
        "safe" => Ok(val),
        "string" => Ok(Value::Str(val.render())),
        "escape" | "e" => {
            let s = val.render();
            let mut out = String::with_capacity(s.len());
            for c in s.chars() {
                match c {
                    '&' => out.push_str("&amp;"),
                    '<' => out.push_str("&lt;"),
                    '>' => out.push_str("&gt;"),
                    '"' => out.push_str("&#34;"),
                    '\'' => out.push_str("&#39;"),
                    _ => out.push(c),
                }
            }
            Ok(Value::Str(out))
        }
        "trim" | "strip" => {
            let s = val.render();
            let trimmed = match args.get(0, "chars").and_then(Value::as_str) {
                Some(cs) => s.trim_matches(|c: char| cs.contains(c)),
                None => s.trim(),
            };
            Ok(Value::Str(trimmed.to_string()))
        }
        "lstrip" => {
            let s = val.render();
            let trimmed = match args.get(0, "chars").and_then(Value::as_str) {
                Some(cs) => s.trim_start_matches(|c: char| cs.contains(c)),
                None => s.trim_start(),
            };
            Ok(Value::Str(trimmed.to_string()))
        }
        "rstrip" => {
            let s = val.render();
            let trimmed = match args.get(0, "chars").and_then(Value::as_str) {
                Some(cs) => s.trim_end_matches(|c: char| cs.contains(c)),
                None => s.trim_end(),
            };
            Ok(Value::Str(trimmed.to_string()))
        }
        "lower" => Ok(Value::Str(val.render().to_lowercase())),
        "upper" => Ok(Value::Str(val.render().to_uppercase())),
        "capitalize" => Ok(Value::Str(capitalize_str(&val.render()))),
        "title" => Ok(Value::Str(title_str(&val.render()))),
        "replace" => {
            let s = val.render();
            let old = args
                .get(0, "old")
                .map(Value::render)
                .ok_or_else(|| ferr("replace filter requires 'old' argument"))?;
            let new = args
                .get(1, "new")
                .map(Value::render)
                .ok_or_else(|| ferr("replace filter requires 'new' argument"))?;
            let out = match args.get(2, "count").and_then(Value::as_i64) {
                Some(c) if c >= 0 => s.replacen(&old, &new, c as usize),
                _ => s.replace(&old, &new),
            };
            Ok(Value::Str(out))
        }
        "indent" => {
            let s = val.render();
            let pad = match args.get(0, "width") {
                Some(Value::Str(prefix)) => prefix.clone(),
                Some(v) => " ".repeat(v.as_i64().unwrap_or(4).max(0) as usize),
                None => "    ".into(),
            };
            let first = args.bool_opt(1, "first", false);
            let blank = args.bool_opt(2, "blank", false);
            let mut out = String::with_capacity(s.len() + 16);
            for (idx, line) in s.split('\n').enumerate() {
                if idx > 0 {
                    out.push('\n');
                }
                let do_indent = (idx > 0 || first) && (!line.is_empty() || blank);
                if do_indent {
                    out.push_str(&pad);
                }
                out.push_str(line);
            }
            Ok(Value::Str(out))
        }
        "format" => {
            let fmt = val.render();
            Ok(Value::Str(printf_format(&fmt, &args.pos)?))
        }
        "tojson" => {
            let indent = match args.get(0, "indent") {
                None | Some(Value::None | Value::Undefined) => None,
                Some(v) => v.as_i64().map(|n| n.max(0) as usize),
            };
            let seps_owned: Option<(String, String)> = match args.get_kw("separators") {
                None | Some(Value::None | Value::Undefined) => None,
                Some(Value::List(v) | Value::Tuple(v)) if v.len() == 2 => {
                    Some((v[0].render(), v[1].render()))
                }
                Some(_) => {
                    return Err(ferr("tojson separators must be a 2-tuple (item_sep, key_sep)"));
                }
            };
            let sort_keys = args
                .get_kw("sort_keys")
                .is_some_and(Value::is_truthy);
            let sep_refs = seps_owned
                .as_ref()
                .map(|(a, b)| (a.as_str(), b.as_str()));
            Ok(Value::Str(val.to_json_with(indent, sep_refs, sort_keys)?))
        }
        "length" | "count" => {
            let n = val
                .item_len()
                .ok_or_else(|| ferr(format!("object of type '{}' has no len()", val.type_name())))?;
            Ok(Value::Int(n as i64))
        }
        "first" => {
            let items = val.iter_items()?;
            Ok(items.into_iter().next().unwrap_or(Value::Undefined))
        }
        "last" => {
            let items = val.iter_items()?;
            Ok(items.into_iter().next_back().unwrap_or(Value::Undefined))
        }
        "join" => {
            let sep = args.get(0, "d").map_or_else(String::new, Value::render);
            let attr = args.get(1, "attribute").and_then(Value::as_str);
            let items = val.iter_items()?;
            let mut out = String::new();
            for (i, item) in items.into_iter().enumerate() {
                if i > 0 {
                    out.push_str(&sep);
                }
                let piece = match attr {
                    Some(a) => extract_attr_path(&item, a),
                    None => item,
                };
                out.push_str(&piece.render());
            }
            Ok(Value::Str(out))
        }
        "list" => Ok(Value::List(val.iter_items()?)),
        "items" => match val {
            Value::Map(entries) => Ok(Value::List(
                entries
                    .into_iter()
                    .map(|(k, v)| Value::Tuple(vec![Value::Str(k), v]))
                    .collect(),
            )),
            Value::Undefined => Ok(Value::List(Vec::new())),
            other => Err(ferr(format!("'items' filter requires a mapping, got {}", other.type_name()))),
        },
        "keys" => match val {
            Value::Map(entries) => Ok(Value::List(
                entries.into_iter().map(|(k, _)| Value::Str(k)).collect(),
            )),
            Value::Undefined => Ok(Value::List(Vec::new())),
            other => Err(ferr(format!("'keys' filter requires a mapping, got {}", other.type_name()))),
        },
        "values" => match val {
            Value::Map(entries) => Ok(Value::List(entries.into_iter().map(|(_, v)| v).collect())),
            Value::Undefined => Ok(Value::List(Vec::new())),
            other => Err(ferr(format!("'values' filter requires a mapping, got {}", other.type_name()))),
        },
        "dictsort" => {
            let case_sensitive = args.bool_opt(0, "case_sensitive", false);
            let by_val = args
                .get(1, "by")
                .and_then(Value::as_str)
                .is_some_and(|s| s == "value");
            let reverse = args.bool_opt(2, "reverse", false);
            let mut entries = match val {
                Value::Map(m) => m,
                Value::Namespace(ns) => ns.borrow().clone(),
                Value::Undefined => Vec::new(),
                other => {
                    return Err(ferr(format!(
                        "'dictsort' requires a mapping, got {}",
                        other.type_name()
                    )));
                }
            };
            entries.sort_by(|(ka, va), (kb, vb)| {
                let ord = if by_val {
                    cmp_for_sort(va, vb, case_sensitive)
                } else if case_sensitive {
                    ka.cmp(kb)
                } else {
                    ka.to_lowercase().cmp(&kb.to_lowercase())
                };
                if reverse { ord.reverse() } else { ord }
            });
            Ok(Value::List(
                entries
                    .into_iter()
                    .map(|(k, v)| Value::Tuple(vec![Value::Str(k), v]))
                    .collect(),
            ))
        }
        "sort" => {
            let reverse = args.bool_opt(0, "reverse", false);
            let case_sensitive = args.bool_opt(1, "case_sensitive", false);
            let attr = args.get(2, "attribute").and_then(Value::as_str);
            let mut items = val.iter_items()?;
            items.sort_by(|a, b| {
                let ka = attr.map_or_else(|| a.clone(), |p| extract_attr_path(a, p));
                let kb = attr.map_or_else(|| b.clone(), |p| extract_attr_path(b, p));
                let ord = cmp_for_sort(&ka, &kb, case_sensitive);
                if reverse { ord.reverse() } else { ord }
            });
            Ok(Value::List(items))
        }
        "reverse" => match val {
            Value::Str(s) => Ok(Value::Str(s.chars().rev().collect())),
            other => {
                let mut items = other.iter_items()?;
                items.reverse();
                Ok(Value::List(items))
            }
        },
        "map" => filter_map(val, args),
        "select" => filter_select(val, args, false, false),
        "reject" => filter_select(val, args, true, false),
        "selectattr" => filter_select(val, args, false, true),
        "rejectattr" => filter_select(val, args, true, true),
        "unique" => {
            let case_sensitive = args.bool_opt(0, "case_sensitive", false);
            let attr = args.get(1, "attribute").and_then(Value::as_str);
            let items = val.iter_items()?;
            let mut seen: Vec<Value> = Vec::new();
            let mut out = Vec::new();
            for item in items {
                let key = attr.map_or_else(|| item.clone(), |p| extract_attr_path(&item, p));
                let norm_key = match (&key, case_sensitive) {
                    (Value::Str(s), false) => Value::Str(s.to_lowercase()),
                    _ => key,
                };
                if !seen.iter().any(|x| x.equals(&norm_key)) {
                    seen.push(norm_key);
                    out.push(item);
                }
            }
            Ok(Value::List(out))
        }
        "int" => {
            let default = args.get(0, "default").cloned().unwrap_or(Value::Int(0));
            let base = args.get(1, "base").and_then(Value::as_i64).unwrap_or(10);
            Ok(conv_int(&val, base).map_or(default, Value::Int))
        }
        "float" => {
            let default = args.get(0, "default").cloned().unwrap_or(Value::Float(0.0));
            Ok(conv_float(&val).map_or(default, Value::Float))
        }
        "abs" => match val {
            Value::Int(n) => Ok(Value::Int(n.saturating_abs())),
            Value::Float(f) => Ok(Value::Float(f.abs())),
            other => Err(ferr(format!("'abs' requires a number, got {}", other.type_name()))),
        },
        "min" | "max" => {
            let want_max = name == "max";
            let case_sensitive = args.bool_opt(0, "case_sensitive", false);
            let attr = args.get(1, "attribute").and_then(Value::as_str);
            let items = val.iter_items()?;
            let mut best: Option<Value> = None;
            for item in items {
                best = Some(match best {
                    None => item,
                    Some(cur) => {
                        let ka = attr.map_or_else(|| item.clone(), |p| extract_attr_path(&item, p));
                        let kb = attr.map_or_else(|| cur.clone(), |p| extract_attr_path(&cur, p));
                        let ord = cmp_for_sort(&ka, &kb, case_sensitive);
                        if (want_max && ord == Ordering::Greater)
                            || (!want_max && ord == Ordering::Less)
                        {
                            item
                        } else {
                            cur
                        }
                    }
                });
            }
            Ok(best.unwrap_or(Value::Undefined))
        }
        "sum" => {
            let attr = args.get(0, "attribute").and_then(Value::as_str);
            let mut acc = args.get(1, "start").cloned().unwrap_or(Value::Int(0));
            for item in val.iter_items()? {
                let v = match attr {
                    Some(p) => extract_attr_path(&item, p),
                    None => item,
                };
                acc = match (acc, v) {
                    (Value::Int(a), Value::Int(b)) => Value::Int(a.saturating_add(b)),
                    (a, b) => {
                        let fa = a.as_f64().ok_or_else(|| ferr("'sum' requires numeric items"))?;
                        let fb = b.as_f64().ok_or_else(|| ferr("'sum' requires numeric items"))?;
                        Value::Float(fa + fb)
                    }
                };
            }
            Ok(acc)
        }
        other => Err(ferr(format!("unknown Jinja filter {other:?}"))),
    }
}

fn filter_map(val: Value, args: &EvalArgs) -> Result<Value> {
    let items = val.iter_items()?;
    if let Some(attr) = args.get_kw("attribute").and_then(Value::as_str) {
        let default = args.get_kw("default").cloned();
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            let v = extract_attr_path(&item, attr);
            if v.is_undefined()
                && let Some(ref d) = default
            {
                out.push(d.clone());
            } else {
                out.push(v);
            }
        }
        return Ok(Value::List(out));
    }
    let Some(fname) = args.pos.first().and_then(Value::as_str) else {
        return Err(ferr("'map' filter requires a filter name or attribute=..."));
    };
    let sub_args = EvalArgs {
        pos: args.pos[1..].to_vec(),
        kwargs: args.kwargs.clone(),
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        out.push(apply_filter(fname, item, &sub_args)?);
    }
    Ok(Value::List(out))
}

fn filter_select(val: Value, args: &EvalArgs, invert: bool, by_attr: bool) -> Result<Value> {
    let items = val.iter_items()?;
    let (attr_opt, test_idx) = if by_attr {
        let a = args
            .pos
            .first()
            .and_then(Value::as_str)
            .ok_or_else(|| ferr("selectattr/rejectattr requires an attribute name"))?;
        (Some(a), 1usize)
    } else {
        (None, 0usize)
    };
    let test_name = args.pos.get(test_idx).and_then(Value::as_str);
    let sub_args = EvalArgs {
        pos: if args.pos.len() > test_idx + 1 {
            args.pos[test_idx + 1..].to_vec()
        } else {
            Vec::new()
        },
        kwargs: args.kwargs.clone(),
    };
    let mut out = Vec::new();
    for item in items {
        let target = match attr_opt {
            Some(p) => extract_attr_path(&item, p),
            None => item.clone(),
        };
        let mut ok = match test_name {
            Some(tn) => apply_test(tn, &target, &sub_args)?,
            None => target.is_truthy(),
        };
        if invert {
            ok = !ok;
        }
        if ok {
            out.push(item);
        }
    }
    Ok(Value::List(out))
}

fn cmp_for_sort(a: &Value, b: &Value, case_sensitive: bool) -> Ordering {
    if !case_sensitive
        && let (Value::Str(sa), Value::Str(sb)) = (a, b)
    {
        return sa.to_lowercase().cmp(&sb.to_lowercase());
    }
    a.compare(b).unwrap_or_else(|_| a.render().cmp(&b.render()))
}

pub fn capitalize_str(s: &str) -> String {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return String::new();
    };
    let mut out: String = first.to_uppercase().collect();
    for c in chars {
        for lc in c.to_lowercase() {
            out.push(lc);
        }
    }
    out
}

pub fn title_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_alpha = false;
    for c in s.chars() {
        if c.is_alphabetic() {
            if prev_alpha {
                for lc in c.to_lowercase() {
                    out.push(lc);
                }
            } else {
                for uc in c.to_uppercase() {
                    out.push(uc);
                }
            }
            prev_alpha = true;
        } else {
            out.push(c);
            prev_alpha = false;
        }
    }
    out
}

fn conv_int(val: &Value, base: i64) -> Option<i64> {
    match val {
        Value::Int(i) => Some(*i),
        Value::Float(f) if f.is_finite() => Some(*f as i64),
        Value::Bool(b) => Some(i64::from(*b)),
        Value::Str(s) => {
            let t = s.trim();
            if !(2..=36).contains(&base) && base != 0 {
                return None;
            }
            let (neg, rest) = if let Some(r) = t.strip_prefix('-') {
                (true, r)
            } else if let Some(r) = t.strip_prefix('+') {
                (false, r)
            } else {
                (false, t)
            };
            let (radix, digits) = if base == 0 {
                if let Some(d) = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")) {
                    (16, d)
                } else if let Some(d) = rest.strip_prefix("0o").or_else(|| rest.strip_prefix("0O")) {
                    (8, d)
                } else if let Some(d) = rest.strip_prefix("0b").or_else(|| rest.strip_prefix("0B")) {
                    (2, d)
                } else {
                    (10, rest)
                }
            } else {
                (base as u32, rest)
            };
            let v = i64::from_str_radix(digits, radix)
                .ok()
                .or_else(|| if radix == 10 { t.parse::<f64>().ok().map(|f| f as i64) } else { None })?;
            Some(if neg { -v } else { v })
        }
        _ => None,
    }
}

fn conv_float(val: &Value) -> Option<f64> {
    match val {
        Value::Float(f) => Some(*f),
        Value::Int(i) => Some(*i as f64),
        Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        Value::Str(s) => s.trim().parse::<f64>().ok(),
        _ => None,
    }
}

fn printf_format(fmt: &str, args: &[Value]) -> Result<String> {
    let bytes = fmt.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut arg_idx = 0usize;
    let mut out = String::with_capacity(fmt.len() + 16);
    while i < n {
        if bytes[i] != b'%' {
            let Some(ch) = fmt[i..].chars().next() else { break };
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        i += 1;
        if i < n && bytes[i] == b'%' {
            out.push('%');
            i += 1;
            continue;
        }
        let mut prec: Option<usize> = None;
        if i < n && bytes[i] == b'.' {
            i += 1;
            let s0 = i;
            while i < n && bytes[i].is_ascii_digit() {
                i += 1;
            }
            prec = fmt[s0..i].parse().ok();
        }
        let Some(&spec) = bytes.get(i) else {
            return Err(ferr("incomplete '%' format specifier"));
        };
        i += 1;
        let Some(v) = args.get(arg_idx) else {
            return Err(ferr("not enough arguments for format string"));
        };
        arg_idx += 1;
        match spec {
            b's' => out.push_str(&v.render()),
            b'r' => out.push_str(&v.repr()),
            b'd' | b'i' => {
                let iv = conv_int(v, 10).ok_or_else(|| ferr("%d format requires a number"))?;
                out.push_str(&iv.to_string());
            }
            b'f' => {
                let fv = conv_float(v).ok_or_else(|| ferr("%f format requires a number"))?;
                let p = prec.unwrap_or(6);
                out.push_str(&format!("{fv:.p$}"));
            }
            other => {
                return Err(ferr(format!("unsupported format specifier '%{}'", other as char)));
            }
        }
    }
    Ok(out)
}
