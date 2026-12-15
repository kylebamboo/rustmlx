//! Exact GBNF builders for JSON Schema `minLength`/`maxLength` (strings) and
//! `minimum`/`maximum`/`exclusiveMinimum`/`exclusiveMaximum` (integers & numbers).

use crate::json::Json;
use crate::{Error, Result};
use std::fmt::Write as _;

const MAX_STR_BOUND: usize = 65_536;

/// Emit unambiguous `O(log N)` power-of-2 `json-char` repetition rules for `min..=max` chars
/// and return the GBNF rule name for the bounded JSON string `"\"" ... "\""`.
pub(super) fn compile_bounded_string(
    rules: &mut Vec<String>,
    counter: &mut usize,
    schema: &Json,
) -> Result<String> {
    let min_len = parse_len_bound(schema, "minLength")?.unwrap_or(0);
    let max_len = parse_len_bound(schema, "maxLength")?;
    if min_len == 0 && max_len.is_none() {
        return Ok("json-string".into());
    }
    if min_len > MAX_STR_BOUND || max_len.is_some_and(|mx| mx > MAX_STR_BOUND) {
        return Err(Error::Unsupported(format!(
            "JSON Schema: minLength/maxLength exceeds maximum supported bound ({MAX_STR_BOUND})"
        )));
    }
    if let Some(mx) = max_len
        && mx < min_len
    {
        return Err(Error::InvalidArgument(format!(
            "JSON Schema: maxLength ({mx}) < minLength ({min_len})"
        )));
    }

    let max_needed = max_len.unwrap_or(min_len);
    let mut pow_rules: Vec<String> = Vec::new();
    if max_needed > 0 {
        // pow_rules[k] matches exactly 2^k `json-char`s
        let mut p = 1usize;
        while p <= max_needed {
            let name = next_name(counter, "ch");
            if p == 1 {
                rules.push(format!("{name} ::= json-char"));
            } else {
                let prev = &pow_rules[pow_rules.len() - 1];
                rules.push(format!("{name} ::= {prev} {prev}"));
            }
            pow_rules.push(name);
            p = p.saturating_mul(2);
            if p == usize::MAX {
                break;
            }
        }
    }

    let mut parts: Vec<String> = Vec::new();
    parts.push("\"\\\"\"".into());

    // Required `min_len` chars (exact binary sum)
    if min_len > 0 {
        for (k, rname) in pow_rules.iter().enumerate() {
            if (min_len >> k) & 1 == 1 {
                parts.push(rname.clone());
            }
        }
    }

    // Optional tail
    match max_len {
        None => parts.push("json-char*".into()),
        Some(mx) if mx > min_len => {
            let opt_rule = emit_unambiguous_opt(rules, counter, &pow_rules, mx - min_len);
            parts.push(opt_rule);
        }
        Some(_) => {}
    }

    parts.push("\"\\\"\"".into());
    let name = next_name(counter, "str");
    rules.push(format!("{name} ::= {}", parts.join(" ")));
    Ok(name)
}

/// Emit an unambiguous GBNF rule matching `0..=n` repetitions of `json-char` (`n >= 1`).
/// For `n = 2^k - 1`, emits `c_{2^{k-1}}? ... c_1?` (1 rule).
/// Otherwise, splits at largest power of 2 `p <= n`: `c_p opt(n - p) | pow2_opt(p)`.
fn emit_unambiguous_opt(
    rules: &mut Vec<String>,
    counter: &mut usize,
    pow_rules: &[String],
    n: usize,
) -> String {
    let k = (usize::BITS - 1 - n.leading_zeros()) as usize;
    let p = 1usize << k;
    let pow2_minus_1 = |top_k: usize| -> String {
        (0..top_k)
            .rev()
            .map(|b| format!("{}?", pow_rules[b]))
            .collect::<Vec<_>>()
            .join(" ")
    };

    let name = next_name(counter, "sopt");
    if n == (p << 1) - 1 {
        let rhs = pow2_minus_1(k + 1);
        rules.push(format!("{name} ::= {rhs}"));
        return name;
    }
    let rem = n - p;
    let hi_branch = if rem == 0 {
        pow_rules[k].clone()
    } else {
        let sub = emit_unambiguous_opt(rules, counter, pow_rules, rem);
        format!("{} {sub}", pow_rules[k])
    };
    let lo_branch = if k == 0 {
        "\"\"".to_string()
    } else {
        pow2_minus_1(k)
    };
    rules.push(format!("{name} ::= {hi_branch} | {lo_branch}"));
    name
}

fn parse_len_bound(schema: &Json, key: &str) -> Result<Option<usize>> {
    let Some(v) = schema.get(key).filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let n = v.as_u64().ok_or_else(|| {
        Error::InvalidArgument(format!("JSON Schema: {key:?} must be a non-negative integer"))
    })?;
    usize::try_from(n)
        .map(Some)
        .map_err(|_| Error::Unsupported(format!("JSON Schema: {key:?} ({n}) exceeds limit")))
}

fn parse_num_bound(schema: &Json, key: &str) -> Result<Option<f64>> {
    let Some(v) = schema.get(key).filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let f = v.as_f64().filter(|x| x.is_finite()).ok_or_else(|| {
        Error::InvalidArgument(format!("JSON Schema: {key:?} must be a finite number"))
    })?;
    Ok(Some(f))
}

fn next_name(counter: &mut usize, prefix: &str) -> String {
    *counter += 1;
    format!("s-{prefix}-{}", *counter)
}

/// Compile bounded `"type": "integer"` with optional `minimum`/`maximum`/`exclusiveMinimum`/`exclusiveMaximum`.
pub(super) fn compile_bounded_integer(
    rules: &mut Vec<String>,
    counter: &mut usize,
    schema: &Json,
) -> Result<String> {
    let min_v = parse_num_bound(schema, "minimum")?;
    let max_v = parse_num_bound(schema, "maximum")?;
    let ex_min = parse_num_bound(schema, "exclusiveMinimum")?;
    let ex_max = parse_num_bound(schema, "exclusiveMaximum")?;
    if min_v.is_none() && max_v.is_none() && ex_min.is_none() && ex_max.is_none() {
        return Ok("json-int".into());
    }

    let mut lo: Option<i64> = None;
    if let Some(m) = min_v {
        let c = m.ceil();
        if c < (i64::MIN as f64) || c > (i64::MAX as f64) {
            return Err(Error::Unsupported("JSON Schema: integer minimum out of i64 range".into()));
        }
        lo = Some(lo.map_or(c as i64, |cur| cur.max(c as i64)));
    }
    if let Some(m) = ex_min {
        let c = m.floor() + 1.0;
        if c < (i64::MIN as f64) || c > (i64::MAX as f64) {
            return Err(Error::Unsupported("JSON Schema: integer exclusiveMinimum out of i64 range".into()));
        }
        lo = Some(lo.map_or(c as i64, |cur| cur.max(c as i64)));
    }

    let mut hi: Option<i64> = None;
    if let Some(m) = max_v {
        let c = m.floor();
        if c < (i64::MIN as f64) || c > (i64::MAX as f64) {
            return Err(Error::Unsupported("JSON Schema: integer maximum out of i64 range".into()));
        }
        hi = Some(hi.map_or(c as i64, |cur| cur.min(c as i64)));
    }
    if let Some(m) = ex_max {
        let c = m.ceil() - 1.0;
        if c < (i64::MIN as f64) || c > (i64::MAX as f64) {
            return Err(Error::Unsupported("JSON Schema: integer exclusiveMaximum out of i64 range".into()));
        }
        hi = Some(hi.map_or(c as i64, |cur| cur.min(c as i64)));
    }

    if let (Some(l), Some(h)) = (lo, hi)
        && l > h
    {
        return Err(Error::InvalidArgument(format!(
            "JSON Schema: unsatisfiable integer bounds [{l}, {h}]"
        )));
    }

    let alts = signed_int_alts(lo, hi);
    let name = next_name(counter, "int");
    rules.push(format!("{name} ::= {}", alts.join(" | ")));
    Ok(name)
}

/// Compile bounded `"type": "number"` with optional `minimum`/`maximum`/`exclusiveMinimum`/`exclusiveMaximum`.
pub(super) fn compile_bounded_number(
    rules: &mut Vec<String>,
    counter: &mut usize,
    schema: &Json,
) -> Result<String> {
    let min_v = parse_num_bound(schema, "minimum")?;
    let max_v = parse_num_bound(schema, "maximum")?;
    let ex_min = parse_num_bound(schema, "exclusiveMinimum")?;
    let ex_max = parse_num_bound(schema, "exclusiveMaximum")?;
    if min_v.is_none() && max_v.is_none() && ex_min.is_none() && ex_max.is_none() {
        return Ok("json-number".into());
    }

    let lo: Option<(f64, bool)> = match (min_v, ex_min) {
        (Some(a), Some(b)) => Some(if b >= a { (b, true) } else { (a, false) }),
        (Some(a), None) => Some((a, false)),
        (None, Some(b)) => Some((b, true)),
        (None, None) => None,
    };
    let hi: Option<(f64, bool)> = match (max_v, ex_max) {
        (Some(a), Some(b)) => Some(if b <= a { (b, true) } else { (a, false) }),
        (Some(a), None) => Some((a, false)),
        (None, Some(b)) => Some((b, true)),
        (None, None) => None,
    };
    if let (Some((l, le)), Some((h, he))) = (lo, hi)
        && (l > h || (l == h && (le || he)))
    {
        return Err(Error::InvalidArgument(
            "JSON Schema: unsatisfiable number bounds".into(),
        ));
    }

    let mut alts: Vec<String> = Vec::new();
    let frac = "(\".\" [0-9]+)?";
    let frac_pos = "\".\" [0-9]* [1-9] [0-9]*";
    let frac_zero = "(\".\" \"0\"+)?";

    match (lo, hi) {
        (Some((l, le)), Some((h, he))) => {
            let l_int = l.floor() as i64;
            let h_int = h.floor() as i64;
            let l_exact = l == (l_int as f64);
            let h_exact = h == (h_int as f64);
            if l == h && !le && !he {
                alts.push(format!("\"{l}\""));
            } else if l_exact && h_exact && h_int > l_int {
                // Exact integer-endpoint range [l_int, h_int] (covers e.g. 0..=1, -1..=1, -100..=100)
                if l_int < 0 {
                    if !le {
                        alts.push(format!("\"{l_int}\" {frac_zero}"));
                    }
                    let neg_top = h_int.min(0);
                    if neg_top == 0 {
                        alts.push(format!("\"-0\" {frac_pos}"));
                    }
                    let inner_lo = l_int + 1;
                    let inner_hi = if neg_top == 0 { -1 } else { neg_top };
                    if inner_lo <= inner_hi {
                        for u in unsigned_range_alts(inner_hi.unsigned_abs(), inner_lo.unsigned_abs()) {
                            alts.push(format!("\"-\" {u} {frac}"));
                        }
                    }
                    if neg_top < 0 && !he {
                        alts.push(format!("\"{neg_top}\" {frac_zero}"));
                    }
                }
                if h_int >= 0 {
                    let pos_lo = l_int.max(0);
                    if pos_lo == h_int {
                        if !he && !(l_int == 0 && le) {
                            alts.push(format!("\"{h_int}\" {frac_zero}"));
                        }
                    } else {
                        if l_int >= 0 && le {
                            alts.push(format!("\"{pos_lo}\" {frac_pos}"));
                            if pos_lo < h_int - 1 {
                                for a in unsigned_range_alts((pos_lo + 1) as u64, (h_int - 1) as u64) {
                                    alts.push(format!("{a} {frac}"));
                                }
                            }
                        } else {
                            for a in unsigned_range_alts(pos_lo as u64, (h_int - 1) as u64) {
                                alts.push(format!("{a} {frac}"));
                            }
                        }
                        if !he {
                            alts.push(format!("\"{h_int}\" {frac_zero}"));
                        }
                    }
                }
            } else {
                // General finite [l, h]: bound the integer part cleanly in [floor(l), ceil(h)]
                let lo_i = l.floor() as i64;
                let hi_i = if h_exact && he { h_int - 1 } else { h_int };
                if lo_i <= hi_i {
                    for a in signed_int_alts(Some(lo_i), Some(hi_i)) {
                        alts.push(format!("{a} {frac}"));
                    }
                } else {
                    alts.push(format!("\"{lo_i}\" {frac}"));
                }
            }
        }
        (Some((l, le)), None) => {
            if l >= 0.0 {
                let li = l.floor() as u64;
                if le && l == (li as f64) {
                    alts.push(format!("\"{li}\" {frac_pos}"));
                    for a in unsigned_ge_alts(li + 1) {
                        alts.push(format!("{a} {frac}"));
                    }
                } else {
                    for a in unsigned_ge_alts(li) {
                        alts.push(format!("{a} {frac}"));
                    }
                }
            } else {
                let li = l.floor() as i64;
                for a in signed_int_alts(Some(li), None) {
                    alts.push(format!("{a} {frac}"));
                }
            }
        }
        (None, Some((h, he))) => {
            let hi_i = if he && h == h.floor() { h.floor() as i64 - 1 } else { h.floor() as i64 };
            for a in signed_int_alts(None, Some(hi_i)) {
                alts.push(format!("{a} {frac}"));
            }
        }
        (None, None) => return Ok("json-number".into()),
    }

    let name = next_name(counter, "num");
    rules.push(format!("{name} ::= {}", alts.join(" | ")));
    Ok(name)
}

fn signed_int_alts(lo: Option<i64>, hi: Option<i64>) -> Vec<String> {
    let mut alts = Vec::new();
    match (lo, hi) {
        (Some(l), Some(h)) => {
            if l < 0 {
                let neg_hi = h.min(-1);
                let a = neg_hi.unsigned_abs();
                let b = l.unsigned_abs();
                for u in unsigned_range_alts(a, b) {
                    alts.push(format!("\"-\" {u}"));
                }
            }
            if h >= 0 {
                let pos_lo = l.max(0) as u64;
                alts.extend(unsigned_range_alts(pos_lo, h as u64));
            }
        }
        (Some(l), None) => {
            if l < 0 {
                for u in unsigned_range_alts(1, l.unsigned_abs()) {
                    alts.push(format!("\"-\" {u}"));
                }
                alts.push("\"0\"".into());
                alts.push("[1-9] [0-9]{0,18}".into());
            } else {
                alts.extend(unsigned_ge_alts(l as u64));
            }
        }
        (None, Some(h)) => {
            if h < 0 {
                for u in unsigned_ge_alts(h.unsigned_abs()) {
                    alts.push(format!("\"-\" {u}"));
                }
            } else {
                alts.push("\"-\" [1-9] [0-9]{0,18}".into());
                alts.extend(unsigned_range_alts(0, h as u64));
            }
        }
        (None, None) => alts.push("json-int".into()),
    }
    alts
}

fn unsigned_ge_alts(lo: u64) -> Vec<String> {
    if lo == 0 {
        return vec!["\"0\"".into(), "[1-9] [0-9]{0,18}".into()];
    }
    let s = lo.to_string();
    let len = s.len();
    let nine_str = "9".repeat(len);
    let mut alts = Vec::new();
    same_len_range(s.as_bytes(), nine_str.as_bytes(), &mut String::new(), &mut alts);
    if len < 19 {
        alts.push(format!("[1-9] [0-9]{{{len},18}}"));
    }
    alts
}

fn unsigned_range_alts(lo: u64, hi: u64) -> Vec<String> {
    let lo_s = lo.to_string();
    let hi_s = hi.to_string();
    let mut alts = Vec::new();
    for len in lo_s.len()..=hi_s.len() {
        let a = if len == lo_s.len() {
            lo_s.clone()
        } else {
            format!("1{}", "0".repeat(len - 1))
        };
        let b = if len == hi_s.len() {
            hi_s.clone()
        } else {
            "9".repeat(len)
        };
        same_len_range(a.as_bytes(), b.as_bytes(), &mut String::new(), &mut alts);
    }
    alts
}

fn digit_class(a: u8, b: u8) -> String {
    if a == b {
        format!("\"{}\"", a as char)
    } else {
        format!("[{}-{}]", a as char, b as char)
    }
}

fn same_len_range(a: &[u8], b: &[u8], prefix: &mut String, out: &mut Vec<String>) {
    if a.is_empty() {
        out.push(prefix.trim().to_string());
        return;
    }
    if a[0] == b[0] {
        let saved = prefix.len();
        let _ = write!(prefix, "\"{}\" ", a[0] as char);
        same_len_range(&a[1..], &b[1..], prefix, out);
        prefix.truncate(saved);
        return;
    }
    let rest_len = a.len() - 1;
    let a_all_zero = a[1..].iter().all(|&c| c == b'0');
    let b_all_nine = b[1..].iter().all(|&c| c == b'9');

    if a_all_zero && b_all_nine {
        let mut s = prefix.clone();
        s.push_str(&digit_class(a[0], b[0]));
        if rest_len == 1 {
            s.push_str(" [0-9]");
        } else if rest_len > 1 {
            let _ = write!(s, " [0-9]{{{rest_len}}}");
        }
        out.push(s.trim().to_string());
        return;
    }

    let mid_lo = if a_all_zero {
        a[0]
    } else {
        let saved = prefix.len();
        let _ = write!(prefix, "\"{}\" ", a[0] as char);
        let nines = vec![b'9'; rest_len];
        same_len_range(&a[1..], &nines, prefix, out);
        prefix.truncate(saved);
        a[0] + 1
    };

    let mid_hi = if b_all_nine { b[0] } else { b[0] - 1 };

    if mid_lo <= mid_hi {
        let mut s = prefix.clone();
        s.push_str(&digit_class(mid_lo, mid_hi));
        if rest_len == 1 {
            s.push_str(" [0-9]");
        } else if rest_len > 1 {
            let _ = write!(s, " [0-9]{{{rest_len}}}");
        }
        out.push(s.trim().to_string());
    }

    if !b_all_nine {
        let saved = prefix.len();
        let _ = write!(prefix, "\"{}\" ", b[0] as char);
        let zeros = vec![b'0'; rest_len];
        same_len_range(&zeros, &b[1..], prefix, out);
        prefix.truncate(saved);
    }
}

#[cfg(test)]
mod tests {
    use crate::grammar::compile_json_schema;
    use crate::json;

    fn accepts(schema_json: &str, text: &str) -> bool {
        let j = json::parse(schema_json).unwrap();
        let g = compile_json_schema(&j).unwrap();
        let st = g.start_state().unwrap();
        matches!(st.step_bytes(text.as_bytes()).unwrap(), Some(next) if next.is_accepting())
    }

    #[test]
    fn string_min_max_length_enforced_including_pydantic_320() {
        let s = r#"{"type":"string","minLength":2,"maxLength":5}"#;
        assert!(!accepts(s, r#""""#));
        assert!(!accepts(s, r#""a""#));
        assert!(accepts(s, r#""ab""#));
        assert!(accepts(s, r#""abc""#));
        assert!(accepts(s, r#""abcd""#));
        assert!(accepts(s, r#""abcde""#));
        assert!(!accepts(s, r#""abcdef""#));

        // Pydantic 320-char maxLength (the exact bound that previously had to be stripped)
        let s320 = r#"{"type":"string","minLength":1,"maxLength":320}"#;
        assert!(!accepts(s320, r#""""#));
        assert!(accepts(s320, r#""x""#));
        assert!(accepts(s320, &format!("\"{}\"", "x".repeat(320))));
        assert!(!accepts(s320, &format!("\"{}\"", "x".repeat(321))));

        // minLength only
        let smin = r#"{"type":"string","minLength":3}"#;
        assert!(!accepts(smin, r#""ab""#));
        assert!(accepts(smin, r#""abc""#));
        assert!(accepts(smin, &format!("\"{}\"", "z".repeat(40))));

        // Unsatisfiable maxLength < minLength fails closed
        let bad = json::parse(r#"{"type":"string","minLength":5,"maxLength":2}"#).unwrap();
        assert!(compile_json_schema(&bad).is_err());
    }

    #[test]
    fn integer_bounds_enforced_across_signs_and_exclusivity() {
        let s = r#"{"type":"integer","minimum":0,"maximum":10}"#;
        assert!(!accepts(s, "-1"));
        assert!(accepts(s, "0"));
        assert!(accepts(s, "5"));
        assert!(accepts(s, "10"));
        assert!(!accepts(s, "11"));
        assert!(!accepts(s, "05"));

        let s_neg = r#"{"type":"integer","minimum":-15,"maximum":12}"#;
        assert!(!accepts(s_neg, "-16"));
        assert!(accepts(s_neg, "-15"));
        assert!(accepts(s_neg, "-1"));
        assert!(accepts(s_neg, "0"));
        assert!(accepts(s_neg, "12"));
        assert!(!accepts(s_neg, "13"));

        let s_ex = r#"{"type":"integer","exclusiveMinimum":0,"exclusiveMaximum":5}"#;
        assert!(!accepts(s_ex, "0"));
        assert!(accepts(s_ex, "1"));
        assert!(accepts(s_ex, "4"));
        assert!(!accepts(s_ex, "5"));

        let s_ge = r#"{"type":"integer","minimum":100}"#;
        assert!(!accepts(s_ge, "99"));
        assert!(accepts(s_ge, "100"));
        assert!(accepts(s_ge, "99999"));

        let bad = json::parse(r#"{"type":"integer","minimum":5,"maximum":4}"#).unwrap();
        assert!(compile_json_schema(&bad).is_err());
    }

    #[test]
    fn number_bounds_and_full_pydantic_object_schema() {
        let s01 = r#"{"type":"number","minimum":0.0,"maximum":1.0}"#;
        assert!(!accepts(s01, "-0.1"));
        assert!(accepts(s01, "0"));
        assert!(accepts(s01, "0.5"));
        assert!(accepts(s01, "0.999"));
        assert!(accepts(s01, "1"));
        assert!(accepts(s01, "1.0"));
        assert!(!accepts(s01, "1.1"));
        assert!(!accepts(s01, "2"));

        let s_np = r#"{"type":"number","minimum":-1.0,"maximum":1.0}"#;
        assert!(!accepts(s_np, "-1.5"));
        assert!(accepts(s_np, "-1.0"));
        assert!(accepts(s_np, "-0.25"));
        assert!(accepts(s_np, "0.0"));
        assert!(accepts(s_np, "0.75"));
        assert!(accepts(s_np, "1.0"));
        assert!(!accepts(s_np, "1.5"));

        let s_ge0 = r#"{"type":"number","minimum":0}"#;
        assert!(!accepts(s_ge0, "-1"));
        assert!(accepts(s_ge0, "0"));
        assert!(accepts(s_ge0, "42.5"));

        // Full Pydantic-style object schema with unstripped bounds
        let pydantic = r#"{
            "type": "object",
            "properties": {
                "summary": {"type": "string", "minLength": 1, "maxLength": 320},
                "highlight_count": {"type": "integer", "minimum": 0, "maximum": 10},
                "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0}
            },
            "required": ["summary", "highlight_count", "confidence"],
            "additionalProperties": false
        }"#;
        assert!(accepts(
            pydantic,
            r#"{"summary":"AMD 8-K filing","highlight_count":3,"confidence":0.95}"#
        ));
        assert!(!accepts(
            pydantic,
            r#"{"summary":"AMD 8-K filing","highlight_count":11,"confidence":0.95}"#
        ));
    }
}
