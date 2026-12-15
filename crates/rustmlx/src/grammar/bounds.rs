//! Exact, fail-closed GBNF builders for JSON Schema `minLength`/`maxLength` (strings) and
//! `minimum`/`maximum`/`exclusiveMinimum`/`exclusiveMaximum` (integers & integer-endpoint numbers).

use crate::json::Json;
use crate::{Error, Result};
use std::fmt::Write as _;

const MAX_STR_BOUND: usize = 65_536;
const MAX_SAFE_F64_INT: f64 = 9_007_199_254_740_992.0; // 2^53

pub(super) const BOUND_KEYWORDS: &[&str] = &[
    "minLength",
    "maxLength",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
];

/// Refuse any bound keyword on schemas that cannot enforce them (untyped, `const`, `enum`,
/// `anyOf`/`oneOf`), preserving the fail-closed contract.
pub(super) fn reject_bounds(schema: &Json, ctx: &str) -> Result<()> {
    for &kw in BOUND_KEYWORDS {
        if schema.get(kw).is_some_and(|v| !v.is_null()) {
            return Err(Error::Unsupported(format!(
                "JSON Schema keyword {kw:?} is not supported on {ctx} (fail-closed contract)"
            )));
        }
    }
    Ok(())
}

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

    if min_len > 0 {
        for (k, rname) in pow_rules.iter().enumerate() {
            if (min_len >> k) & 1 == 1 {
                parts.push(rname.clone());
            }
        }
    }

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
    // Here k >= 1 (since n == 1 always took the early return above) and p <= n < 2p - 1.
    let rem = n - p;
    let hi_branch = if rem == 0 {
        pow_rules[k].clone()
    } else {
        let sub = emit_unambiguous_opt(rules, counter, pow_rules, rem);
        format!("{} {sub}", pow_rules[k])
    };
    let lo_branch = pow2_minus_1(k);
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

/// Parse a JSON Schema numeric bound for `"type": "integer"` directly into an exact inclusive
/// `i64` bound without `f64` precision loss on `|n| >= 2^53`.
fn parse_int_bound(schema: &Json, key: &str, is_min: bool, exclusive: bool) -> Result<Option<i64>> {
    let Some(v) = schema.get(key).filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    if let Json::Number(n) = v
        && let Some(i) = n.as_i64()
    {
        let eff = match (is_min, exclusive) {
            (true, true) => i.checked_add(1).ok_or_else(|| {
                Error::Unsupported(format!("JSON Schema: {key:?} ({i}) overflows i64"))
            })?,
            (false, true) => i.checked_sub(1).ok_or_else(|| {
                Error::Unsupported(format!("JSON Schema: {key:?} ({i}) underflows i64"))
            })?,
            _ => i,
        };
        return Ok(Some(eff));
    }
    let f = v.as_f64().filter(|x| x.is_finite()).ok_or_else(|| {
        Error::InvalidArgument(format!("JSON Schema: {key:?} must be a finite number"))
    })?;
    if f.abs() >= MAX_SAFE_F64_INT {
        return Err(Error::Unsupported(format!(
            "JSON Schema: {key:?} ({f}) exceeds exact i64 precision"
        )));
    }
    let eff = match (is_min, exclusive) {
        (true, false) => f.ceil() as i64,
        (true, true) => (f.floor() as i64).checked_add(1).ok_or_else(|| {
            Error::Unsupported(format!("JSON Schema: {key:?} overflows i64"))
        })?,
        (false, false) => f.floor() as i64,
        (false, true) => (f.ceil() as i64).checked_sub(1).ok_or_else(|| {
            Error::Unsupported(format!("JSON Schema: {key:?} underflows i64"))
        })?,
    };
    Ok(Some(eff))
}

/// Parse an exact integer-valued bound for `"type": "number"`; fails closed on fractional bounds
/// (e.g. `0.5`) or out-of-range values rather than silently under-constraining.
fn parse_exact_number_int_bound(schema: &Json, key: &str) -> Result<Option<i64>> {
    let Some(v) = schema.get(key).filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    if let Json::Number(n) = v
        && let Some(i) = n.as_i64()
    {
        return Ok(Some(i));
    }
    let f = v.as_f64().filter(|x| x.is_finite()).ok_or_else(|| {
        Error::InvalidArgument(format!("JSON Schema: {key:?} must be a finite number"))
    })?;
    if f.abs() >= MAX_SAFE_F64_INT {
        return Err(Error::Unsupported(format!(
            "JSON Schema: {key:?} ({f}) exceeds supported i64 bound range"
        )));
    }
    let norm = if f == 0.0 { 0.0 } else { f };
    if norm.fract() != 0.0 {
        return Err(Error::Unsupported(format!(
            "JSON Schema: non-integer fractional {key:?} ({norm}) on \"number\" is not supported (fail-closed contract)"
        )));
    }
    Ok(Some(norm as i64))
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
    let min_v = parse_int_bound(schema, "minimum", true, false)?;
    let ex_min = parse_int_bound(schema, "exclusiveMinimum", true, true)?;
    let max_v = parse_int_bound(schema, "maximum", false, false)?;
    let ex_max = parse_int_bound(schema, "exclusiveMaximum", false, true)?;
    if min_v.is_none() && max_v.is_none() && ex_min.is_none() && ex_max.is_none() {
        return Ok("json-int".into());
    }

    let lo = match (min_v, ex_min) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    };
    let hi = match (max_v, ex_max) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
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

/// Compile bounded `"type": "number"` with exact integer-valued bounds
/// (`minimum`/`maximum`/`exclusiveMinimum`/`exclusiveMaximum`). Fails closed on non-integer
/// fractional bounds so the grammar never silently under-constrains.
pub(super) fn compile_bounded_number(
    rules: &mut Vec<String>,
    counter: &mut usize,
    schema: &Json,
) -> Result<String> {
    let min_v = parse_exact_number_int_bound(schema, "minimum")?;
    let ex_min = parse_exact_number_int_bound(schema, "exclusiveMinimum")?;
    let max_v = parse_exact_number_int_bound(schema, "maximum")?;
    let ex_max = parse_exact_number_int_bound(schema, "exclusiveMaximum")?;
    if min_v.is_none() && max_v.is_none() && ex_min.is_none() && ex_max.is_none() {
        return Ok("json-number".into());
    }

    let lo: Option<(i64, bool)> = match (min_v, ex_min) {
        (Some(a), Some(b)) => Some(if b >= a { (b, true) } else { (a, false) }),
        (Some(a), None) => Some((a, false)),
        (None, Some(b)) => Some((b, true)),
        (None, None) => None,
    };
    let hi: Option<(i64, bool)> = match (max_v, ex_max) {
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
            if l == h {
                alts.push(format!("\"{l}\" {frac_zero}"));
            } else {
                // Negative portion: numbers strictly in [l, min(h, 0)]
                if l < 0 {
                    if !le {
                        alts.push(format!("\"{l}\" {frac_zero}"));
                    }
                    let neg_top = h.min(0);
                    if neg_top == 0 {
                        alts.push(format!("\"-0\" {frac_pos}"));
                        if let Some(inner_lo) = l.checked_add(1)
                            && inner_lo <= -1
                        {
                            for u in unsigned_range_alts(1, inner_lo.unsigned_abs()) {
                                alts.push(format!("\"-\" {u} {frac}"));
                            }
                        }
                    } else {
                        // neg_top < 0: numbers in (neg_top - 1, neg_top] have integer part neg_top
                        if he {
                            alts.push(format!("\"{neg_top}\" {frac_pos}"));
                        } else {
                            alts.push(format!("\"{neg_top}\" {frac}"));
                        }
                        if let (Some(inner_lo), Some(inner_hi)) = (l.checked_add(1), neg_top.checked_sub(1))
                            && inner_lo <= inner_hi
                        {
                            for u in unsigned_range_alts(inner_hi.unsigned_abs(), inner_lo.unsigned_abs()) {
                                alts.push(format!("\"-\" {u} {frac}"));
                            }
                        }
                    }
                }
                // Non-negative portion: numbers in [max(l, 0), h]
                if h >= 0 {
                    let pos_lo = l.max(0);
                    if pos_lo == h {
                        if !he && !(l == 0 && le) {
                            alts.push(format!("\"{h}\" {frac_zero}"));
                        }
                    } else {
                        if l >= 0 && le {
                            alts.push(format!("\"{pos_lo}\" {frac_pos}"));
                            if pos_lo < h - 1 {
                                for a in unsigned_range_alts((pos_lo + 1) as u64, (h - 1) as u64) {
                                    alts.push(format!("{a} {frac}"));
                                }
                            }
                        } else {
                            for a in unsigned_range_alts(pos_lo as u64, (h - 1) as u64) {
                                alts.push(format!("{a} {frac}"));
                            }
                        }
                        if !he {
                            alts.push(format!("\"{h}\" {frac_zero}"));
                        }
                    }
                }
            }
        }
        (Some((l, le)), None) => {
            if l < 0 {
                if !le {
                    alts.push(format!("\"{l}\" {frac_zero}"));
                }
                alts.push(format!("\"-0\" {frac_pos}"));
                if let Some(inner_lo) = l.checked_add(1)
                    && inner_lo <= -1
                {
                    for u in unsigned_range_alts(1, inner_lo.unsigned_abs()) {
                        alts.push(format!("\"-\" {u} {frac}"));
                    }
                }
                for a in unsigned_ge_alts(0) {
                    alts.push(format!("{a} {frac}"));
                }
            } else if le {
                alts.push(format!("\"{l}\" {frac_pos}"));
                if let Some(next_l) = (l as u64).checked_add(1) {
                    for a in unsigned_ge_alts(next_l) {
                        alts.push(format!("{a} {frac}"));
                    }
                }
            } else {
                for a in unsigned_ge_alts(l as u64) {
                    alts.push(format!("{a} {frac}"));
                }
            }
        }
        (None, Some((h, he))) => {
            if h < 0 {
                if he {
                    alts.push(format!("\"{h}\" {frac_pos}"));
                } else {
                    alts.push(format!("\"{h}\" {frac}"));
                }
                if let Some(next_mag) = h.unsigned_abs().checked_add(1) {
                    for u in unsigned_ge_alts(next_mag) {
                        alts.push(format!("\"-\" {u} {frac}"));
                    }
                }
            } else {
                alts.push(format!("\"-\" [1-9] [0-9]{{0,18}} {frac}"));
                alts.push(format!("\"-0\" {frac_pos}"));
                if h > 0 {
                    for a in unsigned_range_alts(0, (h - 1) as u64) {
                        alts.push(format!("{a} {frac}"));
                    }
                }
                if !he {
                    alts.push(format!("\"{h}\" {frac_zero}"));
                }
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

        assert!(accepts(r#"{"type":"string","maxLength":0}"#, r#""""#));
        assert!(!accepts(r#"{"type":"string","maxLength":0}"#, r#""a""#));

        let s320 = r#"{"type":"string","minLength":1,"maxLength":320}"#;
        assert!(!accepts(s320, r#""""#));
        assert!(accepts(s320, r#""x""#));
        assert!(accepts(s320, &format!("\"{}\"", "x".repeat(320))));
        assert!(!accepts(s320, &format!("\"{}\"", "x".repeat(321))));

        let smin = r#"{"type":"string","minLength":3}"#;
        assert!(!accepts(smin, r#""ab""#));
        assert!(accepts(smin, r#""abc""#));
        assert!(accepts(smin, &format!("\"{}\"", "z".repeat(40))));

        let bad = json::parse(r#"{"type":"string","minLength":5,"maxLength":2}"#).unwrap();
        assert!(compile_json_schema(&bad).is_err());
    }

    #[test]
    fn integer_bounds_enforced_across_signs_exclusivity_and_large_i64() {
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

        // Exact i64 precision above 2^53 (regression for f64 rounding bug)
        let s_big = r#"{"type":"integer","minimum":9007199254740993,"maximum":9007199254740995}"#;
        assert!(!accepts(s_big, "9007199254740992"));
        assert!(accepts(s_big, "9007199254740993"));
        assert!(accepts(s_big, "9007199254740995"));
        assert!(!accepts(s_big, "9007199254740996"));

        // Overflowing i64 bounds fail closed
        for bad_s in [
            r#"{"type":"integer","minimum":9223372036854775808}"#,
            r#"{"type":"integer","exclusiveMinimum":9223372036854775807}"#,
            r#"{"type":"integer","minimum":5,"maximum":4}"#,
        ] {
            let j = json::parse(bad_s).unwrap();
            assert!(compile_json_schema(&j).is_err(), "expected error for {bad_s}");
        }
    }

    #[test]
    fn number_bounds_negative_one_sided_and_fail_closed_regressions() {
        // Two-sided [0, 1] and [-1, 1]
        let s01 = r#"{"type":"number","minimum":0.0,"maximum":1.0}"#;
        assert!(!accepts(s01, "-0.1"));
        assert!(accepts(s01, "0"));
        assert!(accepts(s01, "0.5"));
        assert!(accepts(s01, "1"));
        assert!(accepts(s01, "1.0"));
        assert!(!accepts(s01, "1.1"));

        let s_np = r#"{"type":"number","minimum":-1.0,"maximum":1.0}"#;
        assert!(!accepts(s_np, "-1.5"));
        assert!(accepts(s_np, "-1.0"));
        assert!(accepts(s_np, "-0.25"));
        assert!(accepts(s_np, "0.0"));
        assert!(accepts(s_np, "0.75"));
        assert!(accepts(s_np, "1.0"));
        assert!(!accepts(s_np, "1.5"));

        // Negative exclusiveMaximum must reject the excluded endpoint (-1, -1.0) and accept -1.5
        let s_neg_ex = r#"{"type":"number","minimum":-5.0,"exclusiveMaximum":-1.0}"#;
        assert!(!accepts(s_neg_ex, "-5.1"));
        assert!(accepts(s_neg_ex, "-5.0"));
        assert!(accepts(s_neg_ex, "-1.5"));
        assert!(!accepts(s_neg_ex, "-1"));
        assert!(!accepts(s_neg_ex, "-1.0"));

        // One-sided minimum:-1.0 must reject -1.5 and accept -0.5
        let s_min_neg = r#"{"type":"number","minimum":-1.0}"#;
        assert!(!accepts(s_min_neg, "-1.5"));
        assert!(accepts(s_min_neg, "-1.0"));
        assert!(accepts(s_min_neg, "-0.5"));
        assert!(accepts(s_min_neg, "0"));
        assert!(accepts(s_min_neg, "42.5"));

        // One-sided maximum:0.0 must reject 0.5 and accept -0.5, 0, 0.0
        let s_max_zero = r#"{"type":"number","maximum":0.0}"#;
        assert!(accepts(s_max_zero, "-42.5"));
        assert!(accepts(s_max_zero, "-0.5"));
        assert!(accepts(s_max_zero, "0"));
        assert!(accepts(s_max_zero, "0.0"));
        assert!(!accepts(s_max_zero, "0.1"));

        // One-sided exclusiveMaximum:-1.0 must accept -1.5 and reject -1 / -1.0
        let s_ex_max_neg = r#"{"type":"number","exclusiveMaximum":-1.0}"#;
        assert!(accepts(s_ex_max_neg, "-1.5"));
        assert!(accepts(s_ex_max_neg, "-2"));
        assert!(!accepts(s_ex_max_neg, "-1"));
        assert!(!accepts(s_ex_max_neg, "-1.0"));

        // Equal endpoints l == h accept both 1 and 1.0
        let s_eq = r#"{"type":"number","minimum":1.0,"maximum":1.0}"#;
        assert!(accepts(s_eq, "1"));
        assert!(accepts(s_eq, "1.0"));
        assert!(!accepts(s_eq, "1.1"));

        // Non-integer fractional bounds, extreme floats, and untyped/enum bounds must fail closed
        for bad_s in [
            r#"{"type":"number","minimum":0.5,"maximum":2.5}"#,
            r#"{"type":"number","exclusiveMaximum":-1e30}"#,
            r#"{"type":"number","exclusiveMinimum":18446744073709551616}"#,
            r#"{"minLength":1,"maxLength":10}"#,
            r#"{"enum":["a","abc"],"minLength":2}"#,
            r#"{"anyOf":[{"type":"string"},{"type":"null"}],"minLength":1}"#,
        ] {
            let j = json::parse(bad_s).unwrap();
            assert!(compile_json_schema(&j).is_err(), "expected fail-closed error for {bad_s}");
        }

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
