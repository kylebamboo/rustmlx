//! Dynamic runtime values and RFC 8259 / Hugging Face `tojson` serialization for Jinja2 chat templates.

use crate::json::Json;
use crate::{Error, Result};
use std::cell::RefCell;
use std::cmp::Ordering;
use std::fmt::Write as _;
use std::rc::Rc;

/// Mutable namespace created by `namespace(k=v, ...)` (`{% set ns.k = ... %}`).
pub type SharedNamespace = Rc<RefCell<Vec<(String, Value)>>>;

/// Built-in callable values exposed in template scope or on `loop`.
#[derive(Clone, Debug)]
pub enum BuiltinFn {
    Range,
    Namespace,
    RaiseException,
    StrftimeNow,
    Dict,
    LoopCycle(usize),
}

/// Runtime value in the Jinja2 subset evaluator.
#[derive(Clone, Debug)]
pub enum Value {
    Undefined,
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    List(Vec<Value>),
    Tuple(Vec<Value>),
    Map(Vec<(String, Value)>),
    Namespace(SharedNamespace),
    Builtin(BuiltinFn),
}

impl Value {
    /// Convert a parsed [`Json`] value into a Jinja [`Value`], preserving object key insertion
    /// order and distinguishing integer numbers from floating-point numbers.
    pub fn from_json(j: &Json) -> Self {
        match j {
            Json::Null => Value::None,
            Json::Bool(b) => Value::Bool(*b),
            Json::Number(n) => {
                if let Some(i) = n.as_i64() {
                    Value::Int(i)
                } else if let Some(u) = n.as_u64() {
                    i64::try_from(u).map_or_else(|_| Value::Float(u as f64), Value::Int)
                } else {
                    Value::Float(n.as_f64().unwrap_or(0.0))
                }
            }
            Json::String(s) => Value::Str(s.clone()),
            Json::Array(items) => Value::List(items.iter().map(Value::from_json).collect()),
            Json::Object(entries) => Value::Map(
                entries
                    .iter()
                    .map(|(k, v)| (k.clone(), Value::from_json(v)))
                    .collect(),
            ),
        }
    }

    pub fn type_name(&self) -> &'static str {
        match self {
            Value::Undefined => "undefined",
            Value::None => "NoneType",
            Value::Bool(_) => "bool",
            Value::Int(_) => "int",
            Value::Float(_) => "float",
            Value::Str(_) => "str",
            Value::List(_) => "list",
            Value::Tuple(_) => "tuple",
            Value::Map(_) => "dict",
            Value::Namespace(_) => "Namespace",
            Value::Builtin(_) => "builtin_function",
        }
    }

    pub fn is_undefined(&self) -> bool {
        matches!(self, Value::Undefined)
    }

    /// Python / Jinja2 truthiness.
    pub fn is_truthy(&self) -> bool {
        match self {
            Value::Undefined | Value::None => false,
            Value::Bool(b) => *b,
            Value::Int(n) => *n != 0,
            Value::Float(f) => *f != 0.0 && !f.is_nan(),
            Value::Str(s) => !s.is_empty(),
            Value::List(v) | Value::Tuple(v) => !v.is_empty(),
            Value::Map(m) => !m.is_empty(),
            Value::Namespace(_) | Value::Builtin(_) => true,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => Option::None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Int(i) => Some(*i),
            Value::Bool(b) => Some(i64::from(*b)),
            _ => Option::None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Int(i) => Some(*i as f64),
            Value::Float(f) => Some(*f),
            Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
            _ => Option::None,
        }
    }

    /// Render for `{{ expr }}` and `~` string concatenation (`Undefined` renders as `""`).
    pub fn render(&self) -> String {
        match self {
            Value::Undefined => String::new(),
            Value::None => "None".into(),
            Value::Bool(true) => "True".into(),
            Value::Bool(false) => "False".into(),
            Value::Int(i) => i.to_string(),
            Value::Float(f) => format_python_float(*f),
            Value::Str(s) => s.clone(),
            Value::List(items) => format_seq(items, '[', ']', false),
            Value::Tuple(items) => format_seq(items, '(', ')', items.len() == 1),
            Value::Map(entries) => format_map(entries),
            Value::Namespace(ns) => {
                let b = ns.borrow();
                let mut s = String::from("namespace(");
                for (i, (k, v)) in b.iter().enumerate() {
                    if i > 0 {
                        s.push_str(", ");
                    }
                    s.push_str(k);
                    s.push('=');
                    s.push_str(&v.repr());
                }
                s.push(')');
                s
            }
            Value::Builtin(_) => "<built-in function>".into(),
        }
    }

    /// Python-style `repr` used inside container stringification and `%r`.
    pub fn repr(&self) -> String {
        match self {
            Value::Str(s) => python_quote_str(s),
            other => other.render(),
        }
    }

    /// Value equality following Python/Jinja2 rules (`bool` is distinct from non-0/1 ints in
    /// templates; `1 == 1.0`; `True == 1` is avoided where `is boolean` / `== true` is used,
    /// except `Int`/`Float` cross-compare cleanly; `Map` compares key/value sets).
    pub fn equals(&self, other: &Value) -> bool {
        match (self, other) {
            (Value::Undefined, Value::Undefined) | (Value::None, Value::None) => true,
            (Value::Bool(a), Value::Bool(b)) => a == b,
            (Value::Int(a), Value::Int(b)) => a == b,
            (Value::Float(a), Value::Float(b)) => a == b,
            (Value::Int(a), Value::Float(b)) | (Value::Float(b), Value::Int(a)) => (*a as f64) == *b,
            (Value::Str(a), Value::Str(b)) => a == b,
            (Value::List(a), Value::List(b)) | (Value::Tuple(a), Value::Tuple(b)) => {
                a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.equals(y))
            }
            (Value::Map(a), Value::Map(b)) => {
                a.len() == b.len()
                    && a.iter().all(|(k, va)| {
                        b.iter()
                            .find(|(kb, _)| kb == k)
                            .is_some_and(|(_, vb)| va.equals(vb))
                    })
            }
            _ => false,
        }
    }

    /// Ordering for `<`, `<=`, `>`, `>=` and `sort`.
    pub fn compare(&self, other: &Value) -> Result<Ordering> {
        match (self, other) {
            (Value::Int(a), Value::Int(b)) => Ok(a.cmp(b)),
            (Value::Float(a), Value::Float(b)) => a
                .partial_cmp(b)
                .ok_or_else(|| Error::InvalidArgument("chat_template: NaN comparison".into())),
            (Value::Int(a), Value::Float(b)) => (*a as f64)
                .partial_cmp(b)
                .ok_or_else(|| Error::InvalidArgument("chat_template: NaN comparison".into())),
            (Value::Float(a), Value::Int(b)) => a
                .partial_cmp(&(*b as f64))
                .ok_or_else(|| Error::InvalidArgument("chat_template: NaN comparison".into())),
            (Value::Str(a), Value::Str(b)) => Ok(a.cmp(b)),
            (Value::Bool(a), Value::Bool(b)) => Ok(a.cmp(b)),
            (Value::List(a), Value::List(b)) | (Value::Tuple(a), Value::Tuple(b)) => {
                for (x, y) in a.iter().zip(b) {
                    let c = x.compare(y)?;
                    if c != Ordering::Equal {
                        return Ok(c);
                    }
                }
                Ok(a.len().cmp(&b.len()))
            }
            _ => Err(Error::InvalidArgument(format!(
                "chat_template: cannot order {} and {}",
                self.type_name(),
                other.type_name()
            ))),
        }
    }

    /// Check `needle in self`.
    pub fn contains(&self, needle: &Value) -> Result<bool> {
        match self {
            Value::Str(hay) => match needle {
                Value::Str(sub) => Ok(hay.contains(sub.as_str())),
                _ => Err(Error::InvalidArgument(format!(
                    "chat_template: 'in <string>' requires string left operand, got {}",
                    needle.type_name()
                ))),
            },
            Value::List(items) | Value::Tuple(items) => Ok(items.iter().any(|x| x.equals(needle))),
            Value::Map(entries) => match needle {
                Value::Str(k) => Ok(entries.iter().any(|(ek, _)| ek == k)),
                _ => Ok(false),
            },
            Value::Undefined => Ok(false),
            _ => Err(Error::InvalidArgument(format!(
                "chat_template: argument of type '{}' is not iterable",
                self.type_name()
            ))),
        }
    }

    /// Iterate elements of sequences, map keys, or characters of strings.
    pub fn iter_items(&self) -> Result<Vec<Value>> {
        match self {
            Value::List(v) | Value::Tuple(v) => Ok(v.clone()),
            Value::Map(m) => Ok(m.iter().map(|(k, _)| Value::Str(k.clone())).collect()),
            Value::Str(s) => Ok(s.chars().map(|c| Value::Str(c.to_string())).collect()),
            Value::Undefined => Ok(Vec::new()),
            _ => Err(Error::InvalidArgument(format!(
                "chat_template: '{}' object is not iterable",
                self.type_name()
            ))),
        }
    }

    pub fn item_len(&self) -> Option<usize> {
        match self {
            Value::Str(s) => Some(s.chars().count()),
            Value::List(v) | Value::Tuple(v) => Some(v.len()),
            Value::Map(m) => Some(m.len()),
            Value::Undefined => Some(0),
            _ => Option::None,
        }
    }

    /// Dot attribute access (`obj.field`): checks map keys and namespace fields; missing keys
    /// evaluate to `Value::Undefined`.
    pub fn get_attr(&self, field: &str) -> Value {
        match self {
            Value::Map(entries) => entries
                .iter()
                .find(|(k, _)| k == field)
                .map_or(Value::Undefined, |(_, v)| v.clone()),
            Value::Namespace(ns) => ns
                .borrow()
                .iter()
                .find(|(k, _)| k == field)
                .map_or(Value::Undefined, |(_, v)| v.clone()),
            _ => Value::Undefined,
        }
    }

    /// Subscript access (`obj[idx]`): supports negative indices on sequences/strings and string
    /// keys on maps/namespaces; missing keys or out-of-range indices yield `Value::Undefined`.
    pub fn get_item(&self, key: &Value) -> Value {
        match self {
            Value::Map(entries) => {
                let k_str = match key {
                    Value::Str(s) => Some(s.as_str()),
                    _ => Option::None,
                };
                match k_str {
                    Some(k) => entries
                        .iter()
                        .find(|(ek, _)| ek == k)
                        .map_or(Value::Undefined, |(_, v)| v.clone()),
                    Option::None => Value::Undefined,
                }
            }
            Value::Namespace(ns) => match key.as_str() {
                Some(k) => ns
                    .borrow()
                    .iter()
                    .find(|(ek, _)| ek == k)
                    .map_or(Value::Undefined, |(_, v)| v.clone()),
                Option::None => Value::Undefined,
            },
            Value::List(items) | Value::Tuple(items) => match key.as_i64() {
                Some(idx) => resolve_index(idx, items.len())
                    .and_then(|u| items.get(u).cloned())
                    .unwrap_or(Value::Undefined),
                Option::None => Value::Undefined,
            },
            Value::Str(s) => match key.as_i64() {
                Some(idx) => {
                    let chars: Vec<char> = s.chars().collect();
                    resolve_index(idx, chars.len())
                        .and_then(|u| chars.get(u))
                        .map_or(Value::Undefined, |c| Value::Str(c.to_string()))
                }
                Option::None => Value::Undefined,
            },
            _ => Value::Undefined,
        }
    }

    /// Python slice (`obj[start:stop:step]`) on lists, tuples, and strings.
    pub fn slice(
        &self,
        start: Option<i64>,
        stop: Option<i64>,
        step: Option<i64>,
    ) -> Result<Value> {
        let step = step.unwrap_or(1);
        if step == 0 {
            return Err(Error::InvalidArgument(
                "chat_template: slice step cannot be zero".into(),
            ));
        }
        match self {
            Value::List(items) => Ok(Value::List(slice_vec(items, start, stop, step))),
            Value::Tuple(items) => Ok(Value::Tuple(slice_vec(items, start, stop, step))),
            Value::Str(s) => {
                let chars: Vec<char> = s.chars().collect();
                let sliced = slice_vec(&chars, start, stop, step);
                Ok(Value::Str(sliced.into_iter().collect()))
            }
            Value::Undefined => Ok(Value::List(Vec::new())),
            _ => Err(Error::InvalidArgument(format!(
                "chat_template: '{}' object is not sliceable",
                self.type_name()
            ))),
        }
    }

    /// Serialize to JSON following Python `json.dumps` / Jinja2 `tojson` conventions
    /// (`ensure_ascii=False`, configurable `indent`, `(item_sep, key_sep)`, and `sort_keys`).
    pub fn to_json_with(
        &self,
        indent: Option<usize>,
        separators: Option<(&str, &str)>,
        sort_keys: bool,
    ) -> Result<String> {
        let (item_sep, key_sep) = separators.unwrap_or(match indent {
            Some(_) => (",", ": "),
            Option::None => (", ", ": "),
        });
        let mut out = String::new();
        write_json_val(self, &mut out, indent, 0, item_sep, key_sep, sort_keys)?;
        Ok(out)
    }
}

fn resolve_index(idx: i64, len: usize) -> Option<usize> {
    let n = len as i64;
    let adj = if idx < 0 { n + idx } else { idx };
    if adj >= 0 && adj < n {
        Some(adj as usize)
    } else {
        Option::None
    }
}

fn slice_vec<T: Clone>(items: &[T], start: Option<i64>, stop: Option<i64>, step: i64) -> Vec<T> {
    let n = items.len() as i64;
    if n == 0 {
        return Vec::new();
    }
    let clamp = |idx: i64, neg_floor: i64, ceil: i64| -> i64 {
        let adj = if idx < 0 { n + idx } else { idx };
        adj.clamp(neg_floor, ceil)
    };
    let mut out = Vec::new();
    if step > 0 {
        let mut i = start.map_or(0, |s| clamp(s, 0, n));
        let end = stop.map_or(n, |e| clamp(e, 0, n));
        while i < end {
            if let Some(v) = items.get(i as usize) {
                out.push(v.clone());
            }
            i = i.saturating_add(step);
        }
    } else {
        let mut i = start.map_or(n - 1, |s| clamp(s, -1, n - 1));
        let end = stop.map_or(-1, |e| clamp(e, -1, n - 1));
        while i > end {
            if i >= 0
                && let Some(v) = items.get(i as usize)
            {
                out.push(v.clone());
            }
            i = i.saturating_add(step);
        }
    }
    out
}

fn format_python_float(f: f64) -> String {
    if f.is_nan() {
        return "nan".into();
    }
    if f.is_infinite() {
        return if f.is_sign_negative() { "-inf".into() } else { "inf".into() };
    }
    // Python `repr(float)`: shortest round-trip digits, scientific form when the decimal exponent
    // is below -4 or at least 16 (`1e+20`, `1.5e-07`), fixed form otherwise.
    let sci = format!("{f:e}");
    let (mant, exp) = sci.split_once('e').unwrap_or((sci.as_str(), "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    if !(-4..16).contains(&exp) {
        let sign = if exp < 0 { '-' } else { '+' };
        return format!("{mant}e{sign}{:02}", exp.abs());
    }
    let s = f.to_string();
    if s.contains('.') { s } else { format!("{s}.0") }
}

fn python_quote_str(s: &str) -> String {
    let use_double = s.contains('\'') && !s.contains('"');
    let q = if use_double { '"' } else { '\'' };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(q);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            ch if ch == q => {
                out.push('\\');
                out.push(q);
            }
            ch => out.push(ch),
        }
    }
    out.push(q);
    out
}

fn format_seq(items: &[Value], open: char, close: char, trailing_comma: bool) -> String {
    let mut out = String::new();
    out.push(open);
    for (i, v) in items.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&v.repr());
    }
    if trailing_comma {
        out.push(',');
    }
    out.push(close);
    out
}

fn format_map(entries: &[(String, Value)]) -> String {
    let mut out = String::from("{");
    for (i, (k, v)) in entries.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&python_quote_str(k));
        out.push_str(": ");
        out.push_str(&v.repr());
    }
    out.push('}');
    out
}

fn write_json_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_json_val(
    val: &Value,
    out: &mut String,
    indent: Option<usize>,
    depth: usize,
    item_sep: &str,
    key_sep: &str,
    sort_keys: bool,
) -> Result<()> {
    match val {
        Value::Undefined | Value::None => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Int(i) => {
            let _ = write!(out, "{i}");
        }
        Value::Float(f) => {
            if !f.is_finite() {
                return Err(Error::InvalidArgument(
                    "chat_template: non-finite float in tojson".into(),
                ));
            }
            out.push_str(&format_python_float(*f));
        }
        Value::Str(s) => write_json_str(s, out),
        Value::List(items) | Value::Tuple(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return Ok(());
            }
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                if let Some(ind) = indent {
                    out.push('\n');
                    for _ in 0..(depth + 1) * ind {
                        out.push(' ');
                    }
                }
                write_json_val(item, out, indent, depth + 1, item_sep, key_sep, sort_keys)?;
            }
            if let Some(ind) = indent {
                out.push('\n');
                for _ in 0..depth * ind {
                    out.push(' ');
                }
            }
            out.push(']');
        }
        Value::Map(entries) => {
            if entries.is_empty() {
                out.push_str("{}");
                return Ok(());
            }
            let mut refs: Vec<&(String, Value)> = entries.iter().collect();
            if sort_keys {
                refs.sort_by(|a, b| a.0.cmp(&b.0));
            }
            out.push('{');
            for (i, (k, v)) in refs.into_iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                if let Some(ind) = indent {
                    out.push('\n');
                    for _ in 0..(depth + 1) * ind {
                        out.push(' ');
                    }
                }
                write_json_str(k, out);
                out.push_str(key_sep);
                write_json_val(v, out, indent, depth + 1, item_sep, key_sep, sort_keys)?;
            }
            if let Some(ind) = indent {
                out.push('\n');
                for _ in 0..depth * ind {
                    out.push(' ');
                }
            }
            out.push('}');
        }
        Value::Namespace(ns) => {
            let borrowed = ns.borrow().clone();
            write_json_val(
                &Value::Map(borrowed),
                out,
                indent,
                depth,
                item_sep,
                key_sep,
                sort_keys,
            )?;
        }
        Value::Builtin(_) => {
            return Err(Error::InvalidArgument(
                "chat_template: builtin function is not JSON serializable".into(),
            ));
        }
    }
    Ok(())
}
