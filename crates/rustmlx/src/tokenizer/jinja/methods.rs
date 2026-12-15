//! Dot-methods (`str.*`, `dict.*`) and global builtin functions (`range`, `namespace`,
//! `raise_exception`, `strftime_now`, `dict`) for Jinja2 chat templates.

use super::builtins::{EvalArgs, capitalize_str, title_str};
use super::value::{BuiltinFn, Value};
use crate::{Error, Result};
use std::cell::RefCell;
use std::fmt::Write as _;
use std::rc::Rc;
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_RANGE_LEN: usize = 262_144;

fn merr(msg: impl Into<String>) -> Error {
    Error::InvalidArgument(format!("chat_template: {}", msg.into()))
}

/// Evaluate a dot-method call `target.method(args)` on strings, mappings, and sequences.
pub fn call_method(target: &Value, method: &str, args: &EvalArgs) -> Result<Value> {
    match target {
        Value::Str(s) => call_str_method(s, method, args),
        Value::Map(entries) => call_map_method(entries, method, args),
        Value::Namespace(ns) => {
            let cloned = ns.borrow().clone();
            call_map_method(&cloned, method, args)
        }
        Value::List(items) | Value::Tuple(items) => call_seq_method(items, method, args),
        Value::Undefined => Err(merr(format!("cannot call method '{method}' on undefined"))),
        other => Err(merr(format!(
            "'{}' object has no method '{method}'",
            other.type_name()
        ))),
    }
}

fn call_map_method(entries: &[(String, Value)], method: &str, args: &EvalArgs) -> Result<Value> {
    match method {
        "get" => {
            let Some(key_val) = args.pos.first() else {
                return Err(merr("dict.get() requires at least 1 argument"));
            };
            let default = args.pos.get(1).cloned().unwrap_or(Value::None);
            let found = key_val.as_str().and_then(|k| {
                entries
                    .iter()
                    .find(|(ek, _)| ek == k)
                    .map(|(_, v)| v.clone())
            });
            Ok(match found {
                Some(v) if !v.is_undefined() => v,
                _ => default,
            })
        }
        "items" => Ok(Value::List(
            entries
                .iter()
                .map(|(k, v)| Value::Tuple(vec![Value::Str(k.clone()), v.clone()]))
                .collect(),
        )),
        "keys" => Ok(Value::List(
            entries.iter().map(|(k, _)| Value::Str(k.clone())).collect(),
        )),
        "values" => Ok(Value::List(entries.iter().map(|(_, v)| v.clone()).collect())),
        other => Err(merr(format!("'dict' object has no method '{other}'"))),
    }
}

fn call_seq_method(items: &[Value], method: &str, args: &EvalArgs) -> Result<Value> {
    match method {
        "count" => {
            let needle = args.pos.first().ok_or_else(|| merr("list.count() requires 1 argument"))?;
            let n = items.iter().filter(|x| x.equals(needle)).count();
            Ok(Value::Int(n as i64))
        }
        "index" => {
            let needle = args.pos.first().ok_or_else(|| merr("list.index() requires 1 argument"))?;
            let idx = items
                .iter()
                .position(|x| x.equals(needle))
                .ok_or_else(|| merr("value is not in list"))?;
            Ok(Value::Int(idx as i64))
        }
        other => Err(merr(format!("sequence has no supported method '{other}'"))),
    }
}

fn call_str_method(s: &str, method: &str, args: &EvalArgs) -> Result<Value> {
    match method {
        "strip" => {
            let out = match args.pos.first().and_then(Value::as_str) {
                Some(cs) => s.trim_matches(|c: char| cs.contains(c)),
                None => s.trim(),
            };
            Ok(Value::Str(out.to_string()))
        }
        "lstrip" => {
            let out = match args.pos.first().and_then(Value::as_str) {
                Some(cs) => s.trim_start_matches(|c: char| cs.contains(c)),
                None => s.trim_start(),
            };
            Ok(Value::Str(out.to_string()))
        }
        "rstrip" => {
            let out = match args.pos.first().and_then(Value::as_str) {
                Some(cs) => s.trim_end_matches(|c: char| cs.contains(c)),
                None => s.trim_end(),
            };
            Ok(Value::Str(out.to_string()))
        }
        "lower" => Ok(Value::Str(s.to_lowercase())),
        "upper" => Ok(Value::Str(s.to_uppercase())),
        "capitalize" => Ok(Value::Str(capitalize_str(s))),
        "title" => Ok(Value::Str(title_str(s))),
        "startswith" => {
            let pat = args.pos.first().ok_or_else(|| merr("str.startswith() requires 1 argument"))?;
            Ok(Value::Bool(match_affix(s, pat, true)?))
        }
        "endswith" => {
            let pat = args.pos.first().ok_or_else(|| merr("str.endswith() requires 1 argument"))?;
            Ok(Value::Bool(match_affix(s, pat, false)?))
        }
        "replace" => {
            let old = args
                .pos
                .first()
                .and_then(Value::as_str)
                .ok_or_else(|| merr("str.replace() requires string 'old'"))?;
            let new = args
                .pos
                .get(1)
                .and_then(Value::as_str)
                .ok_or_else(|| merr("str.replace() requires string 'new'"))?;
            let out = match args.pos.get(2).and_then(Value::as_i64) {
                Some(c) if c >= 0 => s.replacen(old, new, c as usize),
                _ => s.replace(old, new),
            };
            Ok(Value::Str(out))
        }
        "split" => str_split(s, args, false),
        "rsplit" => str_split(s, args, true),
        "splitlines" => {
            let keepends = args.bool_opt(0, "keepends", false);
            let mut lines = Vec::new();
            let mut start = 0usize;
            let bytes = s.as_bytes();
            let mut i = 0usize;
            while i < bytes.len() {
                if bytes[i] == b'\r' && i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                    let end = if keepends { i + 2 } else { i };
                    lines.push(Value::Str(s[start..end].to_string()));
                    i += 2;
                    start = i;
                } else if bytes[i] == b'\n' || bytes[i] == b'\r' {
                    let end = if keepends { i + 1 } else { i };
                    lines.push(Value::Str(s[start..end].to_string()));
                    i += 1;
                    start = i;
                } else {
                    i += 1;
                }
            }
            if start < bytes.len() {
                lines.push(Value::Str(s[start..].to_string()));
            }
            Ok(Value::List(lines))
        }
        "find" => {
            let sub = args
                .pos
                .first()
                .and_then(Value::as_str)
                .ok_or_else(|| merr("str.find() requires a string argument"))?;
            let idx = match s.find(sub) {
                Some(byte_off) => s[..byte_off].chars().count() as i64,
                None => -1,
            };
            Ok(Value::Int(idx))
        }
        "rfind" => {
            let sub = args
                .pos
                .first()
                .and_then(Value::as_str)
                .ok_or_else(|| merr("str.rfind() requires a string argument"))?;
            let idx = match s.rfind(sub) {
                Some(byte_off) => s[..byte_off].chars().count() as i64,
                None => -1,
            };
            Ok(Value::Int(idx))
        }
        "count" => {
            let sub = args
                .pos
                .first()
                .and_then(Value::as_str)
                .ok_or_else(|| merr("str.count() requires a string argument"))?;
            let cnt = if sub.is_empty() {
                s.chars().count() + 1
            } else {
                s.matches(sub).count()
            };
            Ok(Value::Int(cnt as i64))
        }
        "join" => {
            let seq = args.pos.first().ok_or_else(|| merr("str.join() requires an iterable"))?;
            let items = seq.iter_items()?;
            let mut out = String::new();
            for (i, item) in items.into_iter().enumerate() {
                if i > 0 {
                    out.push_str(s);
                }
                out.push_str(&item.render());
            }
            Ok(Value::Str(out))
        }
        "isdigit" => Ok(Value::Bool(!s.is_empty() && s.chars().all(|c| c.is_ascii_digit()))),
        "isalpha" => Ok(Value::Bool(!s.is_empty() && s.chars().all(char::is_alphabetic))),
        "isalnum" => Ok(Value::Bool(!s.is_empty() && s.chars().all(char::is_alphanumeric))),
        "isspace" => Ok(Value::Bool(!s.is_empty() && s.chars().all(char::is_whitespace))),
        "islower" => Ok(Value::Bool(
            s.chars().any(char::is_alphabetic)
                && s.chars().all(|c| !c.is_alphabetic() || c.is_lowercase()),
        )),
        "isupper" => Ok(Value::Bool(
            s.chars().any(char::is_alphabetic)
                && s.chars().all(|c| !c.is_alphabetic() || c.is_uppercase()),
        )),
        "format" => str_brace_format(s, args),
        other => Err(merr(format!("'str' object has no method '{other}'"))),
    }
}

fn match_affix(s: &str, pat: &Value, prefix: bool) -> Result<bool> {
    match pat {
        Value::Str(p) => Ok(if prefix { s.starts_with(p) } else { s.ends_with(p) }),
        Value::Tuple(items) | Value::List(items) => {
            for item in items {
                let Some(p) = item.as_str() else {
                    return Err(merr("startswith/endswith tuple elements must be strings"));
                };
                if (prefix && s.starts_with(p)) || (!prefix && s.ends_with(p)) {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        _ => Err(merr("startswith/endswith requires a string or tuple of strings")),
    }
}

fn str_split(s: &str, args: &EvalArgs, reverse: bool) -> Result<Value> {
    let sep_val = args.get(0, "sep");
    let maxsplit = args.get(1, "maxsplit").and_then(Value::as_i64).unwrap_or(-1);
    match sep_val {
        None | Some(Value::None) => {
            if maxsplit < 0 {
                Ok(Value::List(
                    s.split_whitespace().map(|p| Value::Str(p.to_string())).collect(),
                ))
            } else if !reverse {
                let mut parts = Vec::new();
                let mut rem = s.trim_start();
                for _ in 0..(maxsplit as usize) {
                    if rem.is_empty() {
                        break;
                    }
                    match rem.find(char::is_whitespace) {
                        Some(idx) => {
                            parts.push(Value::Str(rem[..idx].to_string()));
                            rem = rem[idx..].trim_start();
                        }
                        None => {
                            parts.push(Value::Str(rem.to_string()));
                            rem = "";
                            break;
                        }
                    }
                }
                if !rem.is_empty() {
                    parts.push(Value::Str(rem.to_string()));
                }
                Ok(Value::List(parts))
            } else {
                let mut parts = Vec::new();
                let mut rem = s.trim_end();
                for _ in 0..(maxsplit as usize) {
                    if rem.is_empty() {
                        break;
                    }
                    match rem.rfind(char::is_whitespace) {
                        Some(idx) => {
                            let ch_len = rem[idx..].chars().next().map_or(1, char::len_utf8);
                            parts.push(Value::Str(rem[idx + ch_len..].to_string()));
                            rem = rem[..idx].trim_end();
                        }
                        None => {
                            parts.push(Value::Str(rem.to_string()));
                            rem = "";
                            break;
                        }
                    }
                }
                if !rem.is_empty() {
                    parts.push(Value::Str(rem.to_string()));
                }
                parts.reverse();
                Ok(Value::List(parts))
            }
        }
        Some(Value::Str(sep)) => {
            if sep.is_empty() {
                return Err(merr("empty separator in str.split()"));
            }
            let out: Vec<Value> = match (reverse, maxsplit >= 0) {
                (false, false) => s.split(sep.as_str()).map(|p| Value::Str(p.to_string())).collect(),
                (false, true) => s
                    .splitn(maxsplit as usize + 1, sep.as_str())
                    .map(|p| Value::Str(p.to_string()))
                    .collect(),
                (true, false) => {
                    let mut v: Vec<Value> =
                        s.rsplit(sep.as_str()).map(|p| Value::Str(p.to_string())).collect();
                    v.reverse();
                    v
                }
                (true, true) => {
                    let mut v: Vec<Value> = s
                        .rsplitn(maxsplit as usize + 1, sep.as_str())
                        .map(|p| Value::Str(p.to_string()))
                        .collect();
                    v.reverse();
                    v
                }
            };
            Ok(Value::List(out))
        }
        _ => Err(merr("str.split() separator must be a string or None")),
    }
}

fn str_brace_format(s: &str, args: &EvalArgs) -> Result<Value> {
    let mut out = String::with_capacity(s.len() + 16);
    let mut auto_idx = 0usize;
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'{' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'{' {
                out.push('{');
                i += 2;
                continue;
            }
            let Some(rel_end) = s[i + 1..].find('}') else {
                return Err(merr("unmatched '{' in str.format()"));
            };
            let key = &s[i + 1..i + 1 + rel_end];
            i += rel_end + 2;
            let val = if key.is_empty() {
                let v = args
                    .pos
                    .get(auto_idx)
                    .ok_or_else(|| merr("str.format() positional index out of range"))?;
                auto_idx += 1;
                v
            } else if let Ok(idx) = key.parse::<usize>() {
                args.pos
                    .get(idx)
                    .ok_or_else(|| merr("str.format() index out of range"))?
            } else {
                args.get_kw(key)
                    .ok_or_else(|| merr(format!("str.format() missing keyword '{key}'")))?
            };
            out.push_str(&val.render());
        } else if bytes[i] == b'}' && i + 1 < bytes.len() && bytes[i + 1] == b'}' {
            out.push('}');
            i += 2;
        } else {
            let Some(ch) = s[i..].chars().next() else { break };
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    Ok(Value::Str(out))
}

/// Call a built-in global function (`range`, `namespace`, `raise_exception`, `strftime_now`, `dict`, `loop.cycle`).
pub fn call_builtin(func: &BuiltinFn, args: &EvalArgs) -> Result<Value> {
    match func {
        BuiltinFn::Range => {
            let (start, stop, step) = match args.pos.as_slice() {
                [stop] => (
                    0i64,
                    stop.as_i64().ok_or_else(|| merr("range() integer end expected"))?,
                    1i64,
                ),
                [start, stop] => (
                    start.as_i64().ok_or_else(|| merr("range() integer start expected"))?,
                    stop.as_i64().ok_or_else(|| merr("range() integer end expected"))?,
                    1i64,
                ),
                [start, stop, step] => (
                    start.as_i64().ok_or_else(|| merr("range() integer start expected"))?,
                    stop.as_i64().ok_or_else(|| merr("range() integer end expected"))?,
                    step.as_i64().ok_or_else(|| merr("range() integer step expected"))?,
                ),
                _ => return Err(merr("range() expects 1 to 3 integer arguments")),
            };
            if step == 0 {
                return Err(merr("range() arg 3 must not be zero"));
            }
            let mut out = Vec::new();
            let mut cur = start;
            while (step > 0 && cur < stop) || (step < 0 && cur > stop) {
                if out.len() >= MAX_RANGE_LEN {
                    return Err(merr("range() exceeds maximum template length limit"));
                }
                out.push(Value::Int(cur));
                let Some(next) = cur.checked_add(step) else { break };
                cur = next;
            }
            Ok(Value::List(out))
        }
        BuiltinFn::Namespace => {
            let mut entries = Vec::new();
            if let Some(first) = args.pos.first() {
                match first {
                    Value::Map(m) => entries.extend(m.clone()),
                    _ => return Err(merr("namespace() positional argument must be a dict")),
                }
            }
            for (k, v) in &args.kwargs {
                if let Some((_, slot)) = entries.iter_mut().find(|(ek, _)| ek == k) {
                    *slot = v.clone();
                } else {
                    entries.push((k.clone(), v.clone()));
                }
            }
            Ok(Value::Namespace(Rc::new(RefCell::new(entries))))
        }
        BuiltinFn::Dict => {
            let mut entries = Vec::new();
            if let Some(first) = args.pos.first() {
                match first {
                    Value::Map(m) => entries.extend(m.clone()),
                    _ => return Err(merr("dict() positional argument must be a mapping")),
                }
            }
            for (k, v) in &args.kwargs {
                if let Some((_, slot)) = entries.iter_mut().find(|(ek, _)| ek == k) {
                    *slot = v.clone();
                } else {
                    entries.push((k.clone(), v.clone()));
                }
            }
            Ok(Value::Map(entries))
        }
        BuiltinFn::RaiseException => {
            let msg = args
                .pos
                .first()
                .map_or_else(|| "template exception".into(), Value::render);
            Err(merr(msg))
        }
        BuiltinFn::StrftimeNow => {
            let fmt = args
                .pos
                .first()
                .and_then(Value::as_str)
                .ok_or_else(|| merr("strftime_now() requires a format string"))?;
            let secs = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_secs()) as i64;
            Ok(Value::Str(format_utc_timestamp(secs, fmt)))
        }
        BuiltinFn::LoopCycle(idx0) => {
            if args.pos.is_empty() {
                return Err(merr("loop.cycle() requires at least 1 argument"));
            }
            Ok(args.pos[idx0 % args.pos.len()].clone())
        }
    }
}

/// Pure-Rust UTC civil calendar formatting (Howard Hinnant's `civil_from_days`).
fn format_utc_timestamp(unix_secs: i64, fmt: &str) -> String {
    let days = unix_secs.div_euclid(86_400);
    let sod = unix_secs.rem_euclid(86_400);
    let hour = (sod / 3_600) as u32;
    let min = ((sod % 3_600) / 60) as u32;
    let sec = (sod % 60) as u32;

    // Howard Hinnant's civil_from_days (days since 1970-01-01 -> (year, month 1..=12, day 1..=31))
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u32;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let mut y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    if m <= 2 {
        y += 1;
    }
    let wday = ((days + 4).rem_euclid(7)) as usize; // 0 = Sun .. 6 = Sat

    const MONTHS: [&str; 12] = [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    ];
    const MONTHS_SHORT: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    const DAYS: [&str; 7] = [
        "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday",
    ];
    const DAYS_SHORT: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];

    let mut out = String::with_capacity(fmt.len() + 16);
    let bytes = fmt.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 1 < bytes.len() {
            let code = bytes[i + 1];
            i += 2;
            match code {
                b'%' => out.push('%'),
                b'Y' => {
                    let _ = write!(out, "{y:04}");
                }
                b'y' => {
                    let _ = write!(out, "{:02}", y.rem_euclid(100));
                }
                b'm' => {
                    let _ = write!(out, "{m:02}");
                }
                b'd' => {
                    let _ = write!(out, "{d:02}");
                }
                b'e' => {
                    let _ = write!(out, "{d:2}");
                }
                b'H' => {
                    let _ = write!(out, "{hour:02}");
                }
                b'M' => {
                    let _ = write!(out, "{min:02}");
                }
                b'S' => {
                    let _ = write!(out, "{sec:02}");
                }
                b'B' => out.push_str(MONTHS[(m as usize).saturating_sub(1).min(11)]),
                b'b' | b'h' => out.push_str(MONTHS_SHORT[(m as usize).saturating_sub(1).min(11)]),
                b'A' => out.push_str(DAYS[wday.min(6)]),
                b'a' => out.push_str(DAYS_SHORT[wday.min(6)]),
                other => {
                    out.push('%');
                    out.push(other as char);
                }
            }
        } else {
            let Some(ch) = fmt[i..].chars().next() else { break };
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}
