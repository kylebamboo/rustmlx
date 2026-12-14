//! Pure-Rust recursive-descent GBNF (`grammar` request field) parser and bytecode compiler
//! onto [`Grammar`] (`docs/FP_CONTRACT_GRAMMAR_MASK.md` §4).
//!
//! Supports `llama.cpp`-compatible GBNF rules `name ::= alt ("|" alt)*`, `#` comments,
//! double-quoted string literals `"..."` (with `\n`, `\r`, `\t`, `\\`, `\"`, `\xXX`, `\uXXXX`,
//! `\UXXXXXXXX`), character classes `[a-z0-9_]` and negated `[^"\\]` (byte-level ASCII + multi-byte
//! UTF-8 expansion), `.` any-UTF-8-char, grouping `(...)`, and suffix quantifiers `?`, `*`, `+`,
//! `{m}`, `{m,n}`. Fails closed (`Error::InvalidArgument`) on syntax errors or undefined rules.

use super::pda::{ByteSet, Grammar, PdaOp};
use crate::{Error, Result};
use std::collections::HashMap;

#[derive(Clone, Debug)]
enum Ast {
    Bytes(ByteSet),
    Seq(Vec<Ast>),
    Alt(Vec<Ast>),
    Rule(String),
    Repeat {
        inner: Box<Ast>,
        min: usize,
        max: Option<usize>,
    },
}

struct Parser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            src: s.as_bytes(),
            pos: 0,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn skip_ws(&mut self, skip_newlines: bool) {
        while let Some(b) = self.peek() {
            if b == b' ' || b == b'\t' || (skip_newlines && (b == b'\n' || b == b'\r')) {
                self.pos += 1;
            } else if b == b'#' {
                while let Some(c) = self.peek() {
                    if c == b'\n' {
                        break;
                    }
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
    }

    fn parse_ident(&mut self) -> Option<String> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_alphanumeric() || b == b'-' || b == b'_' {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos > start {
            Some(String::from_utf8_lossy(&self.src[start..self.pos]).into_owned())
        } else {
            None
        }
    }

    fn is_rule_def_ahead(&self) -> bool {
        let mut p = Self {
            src: self.src,
            pos: self.pos,
        };
        p.skip_ws(false);
        if p.parse_ident().is_none() {
            return false;
        }
        p.skip_ws(false);
        p.src.get(p.pos..p.pos + 3) == Some(b"::=")
    }

    fn hex_val(b: u8) -> Option<u32> {
        match b {
            b'0'..=b'9' => Some((b - b'0') as u32),
            b'a'..=b'f' => Some((b - b'a' + 10) as u32),
            b'A'..=b'F' => Some((b - b'A' + 10) as u32),
            _ => None,
        }
    }

    fn parse_hex(&mut self, digits: usize) -> Result<u32> {
        let mut v = 0u32;
        for _ in 0..digits {
            let b = self
                .peek()
                .ok_or_else(|| Error::InvalidArgument("GBNF: truncated hex escape".into()))?;
            let d = Self::hex_val(b)
                .ok_or_else(|| Error::InvalidArgument("GBNF: invalid hex digit".into()))?;
            self.pos += 1;
            v = (v << 4) | d;
        }
        Ok(v)
    }

    fn parse_escaped_char(&mut self) -> Result<char> {
        let b = self
            .peek()
            .ok_or_else(|| Error::InvalidArgument("GBNF: unexpected EOF in escape".into()))?;
        self.pos += 1;
        match b {
            b'n' => Ok('\n'),
            b'r' => Ok('\r'),
            b't' => Ok('\t'),
            b'"' => Ok('"'),
            b'\'' => Ok('\''),
            b'\\' => Ok('\\'),
            b'[' => Ok('['),
            b']' => Ok(']'),
            b'x' => {
                let v = self.parse_hex(2)?;
                char::from_u32(v)
                    .ok_or_else(|| Error::InvalidArgument("GBNF: invalid \\x escape".into()))
            }
            b'u' => {
                let v = self.parse_hex(4)?;
                char::from_u32(v)
                    .ok_or_else(|| Error::InvalidArgument("GBNF: invalid \\u escape".into()))
            }
            b'U' => {
                let v = self.parse_hex(8)?;
                char::from_u32(v)
                    .ok_or_else(|| Error::InvalidArgument("GBNF: invalid \\U escape".into()))
            }
            other => Ok(other as char),
        }
    }

    fn next_utf8_char(&mut self) -> Result<char> {
        let rest = std::str::from_utf8(&self.src[self.pos..])
            .map_err(|_| Error::InvalidArgument("GBNF: invalid UTF-8".into()))?;
        let ch = rest
            .chars()
            .next()
            .ok_or_else(|| Error::InvalidArgument("GBNF: unexpected EOF".into()))?;
        self.pos += ch.len_utf8();
        Ok(ch)
    }

    fn parse_string_lit(&mut self) -> Result<Ast> {
        self.pos += 1; // skip opening '"'
        let mut seq = Vec::new();
        loop {
            let b = self
                .peek()
                .ok_or_else(|| Error::InvalidArgument("GBNF: unterminated string literal".into()))?;
            if b == b'"' {
                self.pos += 1;
                break;
            }
            let ch = if b == b'\\' {
                self.pos += 1;
                self.parse_escaped_char()?
            } else {
                self.next_utf8_char()?
            };
            let mut buf = [0u8; 4];
            for &ub in ch.encode_utf8(&mut buf).as_bytes() {
                seq.push(Ast::Bytes(ByteSet::singleton(ub)));
            }
        }
        Ok(Ast::Seq(seq))
    }

    fn parse_char_class(&mut self) -> Result<Ast> {
        self.pos += 1; // skip '['
        let negated = if self.peek() == Some(b'^') {
            self.pos += 1;
            true
        } else {
            false
        };
        let mut ascii_set = ByteSet::EMPTY;
        let mut non_ascii_alts: Vec<Ast> = Vec::new();
        let mut has_any = false;

        while let Some(b) = self.peek() {
            if b == b']' && has_any {
                self.pos += 1;
                if negated {
                    // Valid UTF-8 character excluding listed ASCII bytes (multi-byte UTF-8 remains allowed).
                    let mut ascii_allowed = ByteSet::EMPTY;
                    for ab in 0u8..=0x7f {
                        if !ascii_set.contains(ab) {
                            ascii_allowed.insert(ab);
                        }
                    }
                    let mut alts = vec![Ast::Bytes(ascii_allowed)];
                    alts.extend(utf8_multibyte_asts());
                    return Ok(Ast::Alt(alts));
                }
                let mut alts = Vec::new();
                if ascii_set != ByteSet::EMPTY {
                    alts.push(Ast::Bytes(ascii_set));
                }
                alts.extend(non_ascii_alts);
                return if alts.len() == 1 {
                    Ok(alts.swap_remove(0))
                } else {
                    Ok(Ast::Alt(alts))
                };
            }
            has_any = true;
            let lo = if b == b'\\' {
                self.pos += 1;
                self.parse_escaped_char()?
            } else {
                self.next_utf8_char()?
            };
            if self.peek() == Some(b'-') && self.src.get(self.pos + 1) != Some(&b']') {
                self.pos += 1;
                let nb = self
                    .peek()
                    .ok_or_else(|| Error::InvalidArgument("GBNF: unterminated char range".into()))?;
                let hi = if nb == b'\\' {
                    self.pos += 1;
                    self.parse_escaped_char()?
                } else {
                    self.next_utf8_char()?
                };
                if (lo as u32) > (hi as u32) {
                    return Err(Error::InvalidArgument(format!(
                        "GBNF: inverted character range {lo:?}-{hi:?}"
                    )));
                }
                if lo.is_ascii() && hi.is_ascii() {
                    ascii_set.insert_range(lo as u8, hi as u8);
                } else if negated {
                    return Err(Error::InvalidArgument(
                        "GBNF: negated non-ASCII character range is not supported".into(),
                    ));
                } else if (hi as u32) - (lo as u32) <= 2048 {
                    for cp in (lo as u32)..=(hi as u32) {
                        if let Some(ch) = char::from_u32(cp) {
                            if ch.is_ascii() {
                                ascii_set.insert(ch as u8);
                            } else {
                                let mut buf = [0u8; 4];
                                let seq = ch
                                    .encode_utf8(&mut buf)
                                    .as_bytes()
                                    .iter()
                                    .map(|&ub| Ast::Bytes(ByteSet::singleton(ub)))
                                    .collect();
                                non_ascii_alts.push(Ast::Seq(seq));
                            }
                        }
                    }
                } else {
                    non_ascii_alts.extend(utf8_multibyte_asts());
                }
            } else if lo.is_ascii() {
                ascii_set.insert(lo as u8);
            } else if negated {
                return Err(Error::InvalidArgument(
                    "GBNF: negated non-ASCII character class is not supported".into(),
                ));
            } else {
                let mut buf = [0u8; 4];
                let seq = lo
                    .encode_utf8(&mut buf)
                    .as_bytes()
                    .iter()
                    .map(|&ub| Ast::Bytes(ByteSet::singleton(ub)))
                    .collect();
                non_ascii_alts.push(Ast::Seq(seq));
            }
        }
        Err(Error::InvalidArgument(
            "GBNF: unterminated character class '['".into(),
        ))
    }

    fn parse_atom(&mut self, depth: usize) -> Result<Option<Ast>> {
        if depth > 64 {
            return Err(Error::InvalidArgument(
                "GBNF: group nesting exceeds max depth 64".into(),
            ));
        }
        self.skip_ws(false);
        let Some(b) = self.peek() else {
            return Ok(None);
        };
        let base = match b {
            b'"' => self.parse_string_lit()?,
            b'[' => self.parse_char_class()?,
            b'.' => {
                self.pos += 1;
                let mut ascii = ByteSet::EMPTY;
                ascii.insert_range(0x00, 0x7f);
                let mut alts = vec![Ast::Bytes(ascii)];
                alts.extend(utf8_multibyte_asts());
                Ast::Alt(alts)
            }
            b'(' => {
                self.pos += 1;
                let inner = self.parse_alts(true, depth + 1)?;
                self.skip_ws(true);
                if self.peek() != Some(b')') {
                    return Err(Error::InvalidArgument("GBNF: missing closing ')'".into()));
                }
                self.pos += 1;
                inner
            }
            b'|' | b')' | b'\n' | b'\r' => return Ok(None),
            _ if b.is_ascii_alphanumeric() || b == b'_' || b == b'-' => {
                if self.is_rule_def_ahead() {
                    return Ok(None);
                }
                let name = self
                    .parse_ident()
                    .ok_or_else(|| Error::InvalidArgument("GBNF: expected identifier".into()))?;
                Ast::Rule(name)
            }
            other => {
                return Err(Error::InvalidArgument(format!(
                    "GBNF: unexpected character {:?}",
                    other as char
                )));
            }
        };

        self.skip_ws(false);
        let quant = match self.peek() {
            Some(b'?') => {
                self.pos += 1;
                Ast::Repeat {
                    inner: Box::new(base),
                    min: 0,
                    max: Some(1),
                }
            }
            Some(b'*') => {
                self.pos += 1;
                Ast::Repeat {
                    inner: Box::new(base),
                    min: 0,
                    max: None,
                }
            }
            Some(b'+') => {
                self.pos += 1;
                Ast::Repeat {
                    inner: Box::new(base),
                    min: 1,
                    max: None,
                }
            }
            Some(b'{') => {
                self.pos += 1;
                let min = self.parse_uint()?;
                let max = if self.peek() == Some(b',') {
                    self.pos += 1;
                    if self.peek() == Some(b'}') {
                        None
                    } else {
                        Some(self.parse_uint()?)
                    }
                } else {
                    Some(min)
                };
                if self.peek() != Some(b'}') {
                    return Err(Error::InvalidArgument("GBNF: missing '}' in repetition".into()));
                }
                self.pos += 1;
                if let Some(mx) = max
                    && mx < min
                {
                    return Err(Error::InvalidArgument(format!(
                        "GBNF: invalid repetition {{{min},{mx}}}"
                    )));
                }
                if min > 64 || max.is_some_and(|mx| mx > 64) {
                    return Err(Error::InvalidArgument(
                        "GBNF: bounded repetition exceeds max 64".into(),
                    ));
                }
                Ast::Repeat {
                    inner: Box::new(base),
                    min,
                    max,
                }
            }
            _ => base,
        };
        Ok(Some(quant))
    }

    fn parse_uint(&mut self) -> Result<usize> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(Error::InvalidArgument("GBNF: expected integer".into()));
        }
        std::str::from_utf8(&self.src[start..self.pos])
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .ok_or_else(|| Error::InvalidArgument("GBNF: integer overflow".into()))
    }

    fn parse_seq(&mut self, in_parens: bool, depth: usize) -> Result<Ast> {
        let mut items = Vec::new();
        loop {
            self.skip_ws(false);
            if matches!(self.peek(), Some(b'\n' | b'\r')) {
                // Allow multi-line continuation if next non-ws token is NOT a new `rule ::=` and (in parens or starts with `|`).
                let saved = self.pos;
                self.skip_ws(true);
                if in_parens && self.peek() != Some(b')') && self.peek() != Some(b'|') && !self.is_rule_def_ahead() {
                    // continue inside parens across newline
                } else {
                    self.pos = saved;
                    break;
                }
            }
            match self.parse_atom(depth)? {
                Some(a) => items.push(a),
                None => break,
            }
        }
        Ok(if items.len() == 1 {
            items.swap_remove(0)
        } else {
            Ast::Seq(items)
        })
    }

    fn parse_alts(&mut self, in_parens: bool, depth: usize) -> Result<Ast> {
        let mut alts = vec![self.parse_seq(in_parens, depth)?];
        loop {
            let saved = self.pos;
            self.skip_ws(true);
            if self.peek() == Some(b'|') {
                self.pos += 1;
                self.skip_ws(true);
                alts.push(self.parse_seq(in_parens, depth)?);
            } else {
                self.pos = saved;
                break;
            }
        }
        Ok(if alts.len() == 1 {
            alts.swap_remove(0)
        } else {
            Ast::Alt(alts)
        })
    }
}

/// Valid 2-, 3-, and 4-byte UTF-8 byte sequence patterns (RFC 3629).
fn utf8_multibyte_asts() -> Vec<Ast> {
    let range = |lo: u8, hi: u8| {
        let mut s = ByteSet::EMPTY;
        s.insert_range(lo, hi);
        Ast::Bytes(s)
    };
    let cont = || range(0x80, 0xbf);
    vec![
        Ast::Seq(vec![range(0xc2, 0xdf), cont()]),
        Ast::Seq(vec![Ast::Bytes(ByteSet::singleton(0xe0)), range(0xa0, 0xbf), cont()]),
        Ast::Seq(vec![range(0xe1, 0xec), cont(), cont()]),
        Ast::Seq(vec![Ast::Bytes(ByteSet::singleton(0xed)), range(0x80, 0x9f), cont()]),
        Ast::Seq(vec![range(0xee, 0xef), cont(), cont()]),
        Ast::Seq(vec![Ast::Bytes(ByteSet::singleton(0xf0)), range(0x90, 0xbf), cont(), cont()]),
        Ast::Seq(vec![range(0xf1, 0xf3), cont(), cont(), cont()]),
        Ast::Seq(vec![Ast::Bytes(ByteSet::singleton(0xf4)), range(0x80, 0x8f), cont(), cont()]),
    ]
}

struct Compiler {
    ops: Vec<PdaOp>,
    rule_entries: HashMap<String, u32>,
    unresolved_refs: Vec<(usize, String, u32)>,
}

const MAX_PDA_OPS: usize = 65_536;

impl Compiler {
    fn push_op(&mut self, op: PdaOp) -> Result<u32> {
        if self.ops.len() >= MAX_PDA_OPS {
            return Err(Error::InvalidArgument(format!(
                "GBNF: compiled PDA exceeds {MAX_PDA_OPS} instructions"
            )));
        }
        let id = self.ops.len() as u32;
        self.ops.push(op);
        Ok(id)
    }

    fn emit_node(&mut self, ast: &Ast, next: u32, depth: usize) -> Result<u32> {
        if depth > 96 {
            return Err(Error::InvalidArgument(
                "GBNF: AST nesting exceeds maximum compile depth".into(),
            ));
        }
        match ast {
            Ast::Bytes(set) => self.push_op(PdaOp::Bytes { set: *set, next }),
            Ast::Rule(name) => {
                let id = self.push_op(PdaOp::RuleRef {
                    rule_entry: 0,
                    ret_next: next,
                })?;
                self.unresolved_refs.push((id as usize, name.clone(), next));
                Ok(id)
            }
            Ast::Seq(items) => {
                let mut cur_next = next;
                for item in items.iter().rev() {
                    cur_next = self.emit_node(item, cur_next, depth + 1)?;
                }
                Ok(cur_next)
            }
            Ast::Alt(alts) => {
                let mut iter = alts.iter().rev();
                let Some(first) = iter.next() else {
                    return Ok(next);
                };
                let mut acc = self.emit_node(first, next, depth + 1)?;
                for branch in iter {
                    let b_entry = self.emit_node(branch, next, depth + 1)?;
                    acc = self.push_op(PdaOp::Fork { a: b_entry, b: acc })?;
                }
                Ok(acc)
            }
            Ast::Repeat { inner, min, max } => {
                let tail = match max {
                    None => {
                        let fork_idx = self.push_op(PdaOp::Fork { a: 0, b: next })?;
                        let jump_idx = self.push_op(PdaOp::Jump { target: fork_idx })?;
                        let body_entry = self.emit_node(inner, jump_idx, depth + 1)?;
                        if body_entry == jump_idx {
                            return Ok(next);
                        }
                        self.ops[fork_idx as usize] = PdaOp::Fork {
                            a: body_entry,
                            b: next,
                        };
                        fork_idx
                    }
                    Some(mx) => {
                        let opt_count = mx.saturating_sub(*min);
                        let mut cur = next;
                        for _ in 0..opt_count {
                            let body_entry = self.emit_node(inner, cur, depth + 1)?;
                            cur = self.push_op(PdaOp::Fork {
                                a: body_entry,
                                b: cur,
                            })?;
                        }
                        cur
                    }
                };
                let mut cur = tail;
                for _ in 0..*min {
                    cur = self.emit_node(inner, cur, depth + 1)?;
                }
                Ok(cur)
            }
        }
    }
}

/// Compile a GBNF grammar string (requiring a `"root"` start rule) into a [`Grammar`].
pub fn compile_gbnf(src: &str) -> Result<Grammar> {
    let mut p = Parser::new(src);
    let mut rules: Vec<(String, Ast)> = Vec::new();
    loop {
        p.skip_ws(true);
        if p.peek().is_none() {
            break;
        }
        let name = p
            .parse_ident()
            .ok_or_else(|| Error::InvalidArgument("GBNF: expected rule name".into()))?;
        p.skip_ws(false);
        if p.src.get(p.pos..p.pos + 3) != Some(b"::=") {
            return Err(Error::InvalidArgument(format!(
                "GBNF: expected '::=' after rule {name:?}"
            )));
        }
        p.pos += 3;
        p.skip_ws(true);
        let rhs = p.parse_alts(false, 0)?;
        rules.push((name, rhs));
    }
    if rules.is_empty() {
        return Err(Error::InvalidArgument("GBNF: grammar is empty".into()));
    }

    // Merge duplicate rule definitions as alternatives.
    let mut merged: Vec<(String, Ast)> = Vec::new();
    let mut by_name: HashMap<String, usize> = HashMap::new();
    for (name, ast) in rules {
        if let Some(&idx) = by_name.get(&name) {
            let prev = std::mem::replace(&mut merged[idx].1, Ast::Seq(Vec::new()));
            merged[idx].1 = Ast::Alt(vec![prev, ast]);
        } else {
            by_name.insert(name.clone(), merged.len());
            merged.push((name, ast));
        }
    }
    if !by_name.contains_key("root") {
        return Err(Error::InvalidArgument(
            "GBNF: missing required \"root\" start rule".into(),
        ));
    }

    let mut comp = Compiler {
        ops: Vec::new(),
        rule_entries: HashMap::new(),
        unresolved_refs: Vec::new(),
    };
    for (name, ast) in &merged {
        let end_id = comp.push_op(PdaOp::End)?;
        let entry = comp.emit_node(ast, end_id, 0)?;
        comp.rule_entries.insert(name.clone(), entry);
    }
    for (op_idx, target_name, ret_next) in comp.unresolved_refs {
        let Some(&rule_entry) = comp.rule_entries.get(&target_name) else {
            return Err(Error::InvalidArgument(format!(
                "GBNF: undefined rule reference {target_name:?}"
            )));
        };
        comp.ops[op_idx] = PdaOp::RuleRef {
            rule_entry,
            ret_next,
        };
    }
    let root_entry = comp.rule_entries["root"];
    let g = Grammar {
        ops: comp.ops,
        root_entry,
    };
    // Validate initial epsilon closure (rejects left-recursive cycles upfront!).
    let _ = g.start_state()?;
    Ok(g)
}
