//! Strict RFC 8259 JSON, hand-written (shared by safetensors headers and `tokenizer.json`).
//!
//! Policy: rejecting a valid document is acceptable, mis-parsing one is not. So:
//! - the full number grammar is accepted (`-? (0 | [1-9][0-9]*) (. [0-9]+)? ([eE] [+-]? [0-9]+)?`)
//!   and numbers keep their source text; conversions are exact or refuse ([`Number::as_u64`]
//!   only accepts plain integers that fit; [`Number::as_f64`] is correctly rounded and refuses
//!   overflow to infinity);
//! - strings must be valid UTF-8 with valid escapes; unpaired surrogates, raw control
//!   characters, duplicate object keys, a byte-order mark, trailing commas, comments,
//!   trailing content and nesting deeper than [`MAX_DEPTH`] are all rejected.
//!
//! Objects keep their key order (`Vec<(String, Json)>`).

use std::collections::HashSet;
use std::fmt::Write as _;

/// Maximum nesting of arrays/objects (bounds recursion).
pub const MAX_DEPTH: usize = 128;

#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Number(Number),
    String(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

/// A JSON number, stored as its (grammar-checked) source text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Number(String);

impl Number {
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// `true` if the text has no fraction or exponent.
    pub fn is_integer_text(&self) -> bool {
        !self.0.contains(['.', 'e', 'E'])
    }

    /// Exact non-negative integer: plain digits only (no sign, fraction or exponent) that
    /// fit in u64. `None` otherwise (e.g. `1.0`, `1e3`, `-1`, `18446744073709551616`).
    pub fn as_u64(&self) -> Option<u64> {
        if !self.is_integer_text() || self.0.starts_with('-') {
            return None;
        }
        self.0.parse().ok()
    }

    /// Exact integer as i64 (plain integer text only).
    pub fn as_i64(&self) -> Option<i64> {
        if !self.is_integer_text() {
            return None;
        }
        self.0.parse().ok()
    }

    /// Correctly rounded f64 (std's decimal parser). `None` if the value overflows to
    /// infinity. Underflow to (signed) zero or a subnormal is the correctly rounded result.
    pub fn as_f64(&self) -> Option<f64> {
        self.0.parse::<f64>().ok().filter(|v| v.is_finite())
    }
}

/// Parse failure with the byte offset where it was detected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JsonError {
    pub offset: usize,
    pub message: String,
}

impl std::fmt::Display for JsonError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "JSON error at byte {}: {}", self.offset, self.message)
    }
}

impl From<JsonError> for crate::Error {
    fn from(e: JsonError) -> Self {
        crate::Error::Format(e.to_string())
    }
}

/// Parse a complete document from bytes (must be UTF-8).
pub fn parse_bytes(bytes: &[u8]) -> Result<Json, JsonError> {
    let text = std::str::from_utf8(bytes).map_err(|e| JsonError { offset: e.valid_up_to(), message: "invalid UTF-8".into() })?;
    parse(text)
}

/// Parse a complete document.
pub fn parse(text: &str) -> Result<Json, JsonError> {
    let mut p = Parser { s: text.as_bytes(), i: 0 };
    p.ws();
    let v = p.value(0)?;
    p.ws();
    if p.i != p.s.len() {
        return Err(p.err("trailing content after the document"));
    }
    Ok(v)
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
}

impl Parser<'_> {
    fn err(&self, m: &str) -> JsonError {
        JsonError { offset: self.i, message: m.into() }
    }

    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied()
    }

    fn ws(&mut self) {
        while let Some(b' ' | b'\t' | b'\n' | b'\r') = self.peek() {
            self.i += 1;
        }
    }

    fn expect(&mut self, b: u8) -> Result<(), JsonError> {
        if self.peek() == Some(b) {
            self.i += 1;
            Ok(())
        } else {
            Err(self.err(&format!("expected `{}`", b as char)))
        }
    }

    fn literal(&mut self, word: &str, v: Json) -> Result<Json, JsonError> {
        if self.s[self.i..].starts_with(word.as_bytes()) {
            self.i += word.len();
            Ok(v)
        } else {
            Err(self.err("invalid literal"))
        }
    }

    fn value(&mut self, depth: usize) -> Result<Json, JsonError> {
        match self.peek() {
            None => Err(self.err("unexpected end of input")),
            Some(b'n') => self.literal("null", Json::Null),
            Some(b't') => self.literal("true", Json::Bool(true)),
            Some(b'f') => self.literal("false", Json::Bool(false)),
            Some(b'"') => Ok(Json::String(self.string()?)),
            Some(b'-' | b'0'..=b'9') => self.number(),
            Some(b'[') => {
                if depth >= MAX_DEPTH {
                    return Err(self.err("nesting too deep"));
                }
                self.i += 1;
                let mut v = vec![];
                self.ws();
                if self.peek() == Some(b']') {
                    self.i += 1;
                    return Ok(Json::Array(v));
                }
                loop {
                    self.ws();
                    v.push(self.value(depth + 1)?);
                    self.ws();
                    match self.peek() {
                        Some(b',') => self.i += 1,
                        Some(b']') => {
                            self.i += 1;
                            return Ok(Json::Array(v));
                        }
                        _ => return Err(self.err("expected `,` or `]`")),
                    }
                }
            }
            Some(b'{') => {
                if depth >= MAX_DEPTH {
                    return Err(self.err("nesting too deep"));
                }
                self.i += 1;
                let mut v: Vec<(String, Json)> = vec![];
                let mut seen: HashSet<String> = HashSet::new();
                self.ws();
                if self.peek() == Some(b'}') {
                    self.i += 1;
                    return Ok(Json::Object(v));
                }
                loop {
                    self.ws();
                    if self.peek() != Some(b'"') {
                        return Err(self.err("expected a string key"));
                    }
                    let key_at = self.i;
                    let k = self.string()?;
                    if !seen.insert(k.clone()) {
                        return Err(JsonError { offset: key_at, message: format!("duplicate key {k:?}") });
                    }
                    self.ws();
                    self.expect(b':')?;
                    self.ws();
                    let val = self.value(depth + 1)?;
                    v.push((k, val));
                    self.ws();
                    match self.peek() {
                        Some(b',') => self.i += 1,
                        Some(b'}') => {
                            self.i += 1;
                            return Ok(Json::Object(v));
                        }
                        _ => return Err(self.err("expected `,` or `}`")),
                    }
                }
            }
            Some(_) => Err(self.err("unexpected character")),
        }
    }

    fn digits(&mut self) -> usize {
        let start = self.i;
        while let Some(b'0'..=b'9') = self.peek() {
            self.i += 1;
        }
        self.i - start
    }

    fn number(&mut self) -> Result<Json, JsonError> {
        let start = self.i;
        if self.peek() == Some(b'-') {
            self.i += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.i += 1;
                if let Some(b'0'..=b'9') = self.peek() {
                    return Err(self.err("leading zero"));
                }
            }
            Some(b'1'..=b'9') => {
                self.digits();
            }
            _ => return Err(self.err("expected a digit")),
        }
        if self.peek() == Some(b'.') {
            self.i += 1;
            if self.digits() == 0 {
                return Err(self.err("expected a digit after `.`"));
            }
        }
        if let Some(b'e' | b'E') = self.peek() {
            self.i += 1;
            if let Some(b'+' | b'-') = self.peek() {
                self.i += 1;
            }
            if self.digits() == 0 {
                return Err(self.err("expected a digit in the exponent"));
            }
        }
        // the grammar admits only ASCII, so this slice is on char boundaries
        let text = std::str::from_utf8(&self.s[start..self.i]).map_err(|_| self.err("number"))?;
        Ok(Json::Number(Number(text.to_string())))
    }

    fn hex4(&mut self) -> Result<u32, JsonError> {
        let h = self.s.get(self.i..self.i + 4).ok_or_else(|| self.err("truncated \\u escape"))?;
        let mut v = 0u32;
        for &c in h {
            let d = (c as char).to_digit(16).ok_or_else(|| self.err("invalid \\u escape"))?;
            v = v * 16 + d;
        }
        self.i += 4;
        Ok(v)
    }

    fn string(&mut self) -> Result<String, JsonError> {
        self.expect(b'"')?;
        let mut out = String::new();
        loop {
            // copy the longest run without quote, backslash or control characters
            let run = self.i;
            while let Some(c) = self.peek() {
                if c == b'"' || c == b'\\' || c < 0x20 {
                    break;
                }
                self.i += 1;
            }
            // the input is a &str and the run stops only at ASCII bytes: valid UTF-8
            out.push_str(std::str::from_utf8(&self.s[run..self.i]).map_err(|_| self.err("invalid UTF-8"))?);
            match self.peek() {
                None => return Err(self.err("unterminated string")),
                Some(b'"') => {
                    self.i += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    self.i += 1;
                    let e = self.peek().ok_or_else(|| self.err("unterminated escape"))?;
                    self.i += 1;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hi = self.hex4()?;
                            let cp = match hi {
                                0xd800..=0xdbff => {
                                    if !self.s[self.i..].starts_with(b"\\u") {
                                        return Err(self.err("unpaired high surrogate"));
                                    }
                                    self.i += 2;
                                    let lo = self.hex4()?;
                                    if !(0xdc00..=0xdfff).contains(&lo) {
                                        return Err(self.err("invalid low surrogate"));
                                    }
                                    0x10000 + ((hi - 0xd800) << 10) + (lo - 0xdc00)
                                }
                                0xdc00..=0xdfff => return Err(self.err("unpaired low surrogate")),
                                _ => hi,
                            };
                            out.push(char::from_u32(cp).ok_or_else(|| self.err("invalid code point"))?);
                        }
                        _ => return Err(self.err("invalid escape")),
                    }
                }
                Some(_) => return Err(self.err("raw control character in string")),
            }
        }
    }
}

impl Json {
    /// Object member by key (linear scan; objects keep source order).
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(m) => m.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::String(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[Json]> {
        match self {
            Json::Array(a) => Some(a),
            _ => None,
        }
    }
    pub fn as_object(&self) -> Option<&[(String, Json)]> {
        match self {
            Json::Object(m) => Some(m),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            _ => None,
        }
    }
    pub fn as_number(&self) -> Option<&Number> {
        match self {
            Json::Number(n) => Some(n),
            _ => None,
        }
    }
    pub fn as_u64(&self) -> Option<u64> {
        self.as_number()?.as_u64()
    }
    pub fn as_f64(&self) -> Option<f64> {
        self.as_number()?.as_f64()
    }
    pub fn is_null(&self) -> bool {
        matches!(self, Json::Null)
    }

    /// Compact serialisation. Numbers are written as their source text, strings with the
    /// minimal escapes, so `parse(&v.to_json()) == v` for every parsed `v`.
    pub fn to_json(&self) -> String {
        let mut s = String::new();
        self.write(&mut s);
        s
    }

    fn write(&self, out: &mut String) {
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Json::Number(n) => out.push_str(&n.0),
            Json::String(s) => write_string(s, out),
            Json::Array(a) => {
                out.push('[');
                for (i, v) in a.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    v.write(out);
                }
                out.push(']');
            }
            Json::Object(m) => {
                out.push('{');
                for (i, (k, v)) in m.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_string(k, out);
                    out.push(':');
                    v.write(out);
                }
                out.push('}');
            }
        }
    }

    /// A number from an integer.
    pub fn from_u64(v: u64) -> Json {
        Json::Number(Number(v.to_string()))
    }

    /// A number from a finite f64, written in Rust's shortest round-trip form (`16.0` is
    /// written `16`); `None` for inf and NaN, which JSON cannot represent.
    pub fn from_f64(v: f64) -> Option<Json> {
        v.is_finite().then(|| Json::Number(Number(format!("{v}"))))
    }
}

/// Append `s` as a JSON string literal.
pub fn write_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    fn ok(s: &str) -> Json {
        parse(s).unwrap_or_else(|e| panic!("{s:?}: {e}"))
    }

    #[test]
    fn accepts_the_full_grammar() {
        for n in ["0", "-0", "1", "-1", "10", "0.5", "-0.0", "1e5", "1E5", "1e+5", "1e-5", "1.25e-300", "-12.5E+07", "123456789012345678901234567890"] {
            assert_eq!(ok(n), Json::Number(Number(n.into())), "{n}");
        }
        assert_eq!(ok(" \t\r\n[ true , false , null ] \n"), Json::Array(vec![Json::Bool(true), Json::Bool(false), Json::Null]));
        assert_eq!(ok("{}"), Json::Object(vec![]));
        assert_eq!(ok("[]"), Json::Array(vec![]));
        assert_eq!(ok(r#""a\"\\\/\b\f\n\r\t\u0041\u00e9\u4e2d\ud83d\ude00""#), Json::String("a\"\\/\u{8}\u{c}\n\r\tAé中😀".into()));
        assert_eq!(ok("\"héllo 中\""), Json::String("héllo 中".into()));
        let o = ok(r#"{"b": 1, "a": [2, {"c": null}]}"#);
        assert_eq!(o.as_object().unwrap()[0].0, "b", "order kept");
        assert_eq!(o.get("a").unwrap().as_array().unwrap()[0].as_u64(), Some(2));
        let deep = "[".repeat(MAX_DEPTH) + &"]".repeat(MAX_DEPTH);
        ok(&deep);
    }

    #[test]
    fn rejects_malformed_input() {
        let bad = [
            "", " ", "01", "-", "+1", "1.", ".5", "1e", "1e+", "0x10", "NaN", "Infinity", "-Infinity", "1.e5", "--1", "00",
            "tru", "nul", "True", "[1,]", "[,1]", "[1 2]", "{\"a\":1,}", "{\"a\" 1}", "{a:1}", "{'a':1}", "{\"a\":1 \"b\":2}",
            "\"abc", "\"\\x\"", "\"\\u12\"", "\"\\u12g4\"", "\"\\ud800\"", "\"\\udc00\"", "\"\\ud800\\u0041\"", "\"a\tb\"", "\"a\nb\"",
            "[1] x", "1 2", "// c\n1", "/* c */1", "\u{feff}1", "{\"a\":1,\"a\":2}", "[", "]", "{",
        ];
        for b in bad {
            assert!(parse(b).is_err(), "accepted {b:?}");
        }
        let deep = "[".repeat(MAX_DEPTH + 1) + &"]".repeat(MAX_DEPTH + 1);
        assert!(parse(&deep).is_err());
        assert!(parse_bytes(b"\"\xff\"").is_err(), "invalid UTF-8");
        assert!(parse_bytes(b"\"\xed\xa0\x80\"").is_err(), "UTF-8-encoded surrogate");
        let e = parse(r#"{"a":1,"a":2,"b":3}"#).unwrap_err();
        assert_eq!(e.offset, 7, "points at the repeated key: {e}");
    }

    #[test]
    fn number_conversions_are_exact_or_refuse() {
        let n = |s: &str| Number(s.into());
        assert_eq!(n("18446744073709551615").as_u64(), Some(u64::MAX));
        assert_eq!(n("18446744073709551616").as_u64(), None);
        assert_eq!(n("1.0").as_u64(), None);
        assert_eq!(n("1e3").as_u64(), None);
        assert_eq!(n("-1").as_u64(), None);
        assert_eq!(n("-0").as_u64(), None);
        assert_eq!(n("-9223372036854775808").as_i64(), Some(i64::MIN));
        assert_eq!(n("1e400").as_f64(), None);
        assert_eq!(n("1e-400").as_f64(), Some(0.0));
        assert_eq!(n("0.1").as_f64(), Some(0.1));
        // correctly rounded: halfway case between two doubles rounds to even
        assert_eq!(n("9007199254740993").as_f64(), Some(9007199254740992.0));
        assert_eq!(n("5e-324").as_f64(), Some(f64::from_bits(1)));
        assert_eq!(n("1e-5").as_f64(), Some(1e-5));
    }

    #[test]
    fn serialisation_round_trips() {
        let src = r#"{"k\"ey":["\u0001\u001f",-0.5e-3,true,null,{"x":"é\\\n"}],"n":12345678901234567890123}"#;
        let v = ok(src);
        assert_eq!(ok(&v.to_json()), v);
        assert_eq!(v.to_json(), r#"{"k\"ey":["\u0001\u001f",-0.5e-3,true,null,{"x":"é\\\n"}],"n":12345678901234567890123}"#);
    }
}
