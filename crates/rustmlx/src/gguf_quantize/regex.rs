//! A small backtracking regular-expression search for `--tensor-type NAME=TYPE` (the reference
//! quantiser's `std::regex_search` with the default ECMAScript grammar), over ASCII tensor names.
//!
//! Supported: literals, `.`, escapes (`\d \D \w \W \s \S` and escaped punctuation), classes
//! `[...]` / `[^...]` with ranges and class escapes, groups `(...)` / `(?:...)`, alternation `|`,
//! greedy and lazy quantifiers `* + ? {n} {n,} {n,m}` (with a trailing `?` for lazy), and the
//! anchors `^` / `$`. Anything else (backreferences, lookaround) is a parse error.

use crate::{Error, Result};

#[derive(Clone, Debug)]
enum Node {
    Char(u8),
    Any,
    /// (ranges, negated)
    Class(Vec<(u8, u8)>, bool),
    Start,
    End,
    Group(Box<Node>),
    Alt(Vec<Node>),
    Seq(Vec<Node>),
    Repeat { node: Box<Node>, min: usize, max: usize, lazy: bool },
}

/// A compiled pattern.
#[derive(Clone, Debug)]
pub struct Regex {
    root: Node,
}

fn err(p: &str, m: &str) -> Error {
    Error::InvalidArgument(format!("--tensor-type pattern {p:?}: {m}"))
}

fn class_escape(c: u8) -> Option<(Vec<(u8, u8)>, bool)> {
    let digits = vec![(b'0', b'9')];
    let word = vec![(b'0', b'9'), (b'A', b'Z'), (b'a', b'z'), (b'_', b'_')];
    let space = vec![(b' ', b' '), (b'\t', b'\r')];
    match c {
        b'd' => Some((digits, false)),
        b'D' => Some((digits, true)),
        b'w' => Some((word, false)),
        b'W' => Some((word, true)),
        b's' => Some((space, false)),
        b'S' => Some((space, true)),
        _ => None,
    }
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
    pat: &'a str,
}

impl Parser<'_> {
    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied()
    }

    fn alt(&mut self) -> Result<Node> {
        let mut alts = vec![self.seq()?];
        while self.peek() == Some(b'|') {
            self.i += 1;
            alts.push(self.seq()?);
        }
        Ok(if alts.len() == 1 { alts.remove(0) } else { Node::Alt(alts) })
    }

    fn seq(&mut self) -> Result<Node> {
        let mut items = vec![];
        while let Some(c) = self.peek() {
            if c == b'|' || c == b')' {
                break;
            }
            let atom = self.atom()?;
            items.push(self.quantified(atom)?);
        }
        Ok(Node::Seq(items))
    }

    fn number(&mut self) -> Option<usize> {
        let st = self.i;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.i += 1;
        }
        std::str::from_utf8(&self.s[st..self.i]).ok()?.parse().ok()
    }

    fn quantified(&mut self, atom: Node) -> Result<Node> {
        let (min, max) = match self.peek() {
            Some(b'*') => (0, usize::MAX),
            Some(b'+') => (1, usize::MAX),
            Some(b'?') => (0, 1),
            Some(b'{') => {
                self.i += 1;
                let min = self.number().ok_or_else(|| err(self.pat, "bad {n,m}"))?;
                let max = if self.peek() == Some(b',') {
                    self.i += 1;
                    if self.peek() == Some(b'}') { usize::MAX } else { self.number().ok_or_else(|| err(self.pat, "bad {n,m}"))? }
                } else {
                    min
                };
                if self.peek() != Some(b'}') || max < min {
                    return Err(err(self.pat, "bad {n,m}"));
                }
                (min, max)
            }
            _ => return Ok(atom),
        };
        if matches!(atom, Node::Start | Node::End) {
            return Err(err(self.pat, "quantified anchor"));
        }
        self.i += 1;
        let lazy = self.peek() == Some(b'?');
        if lazy {
            self.i += 1;
        }
        Ok(Node::Repeat { node: Box::new(atom), min, max, lazy })
    }

    fn atom(&mut self) -> Result<Node> {
        let c = self.peek().ok_or_else(|| err(self.pat, "unexpected end"))?;
        self.i += 1;
        Ok(match c {
            b'.' => Node::Any,
            b'^' => Node::Start,
            b'$' => Node::End,
            b'(' => {
                if self.s[self.i..].starts_with(b"?:") {
                    self.i += 2;
                } else if self.peek() == Some(b'?') {
                    return Err(err(self.pat, "lookaround is not supported"));
                }
                let inner = self.alt()?;
                if self.peek() != Some(b')') {
                    return Err(err(self.pat, "unbalanced ("));
                }
                self.i += 1;
                Node::Group(Box::new(inner))
            }
            b'[' => self.class()?,
            b'\\' => {
                let e = self.peek().ok_or_else(|| err(self.pat, "trailing \\"))?;
                self.i += 1;
                match class_escape(e) {
                    Some((r, neg)) => Node::Class(r, neg),
                    None if e.is_ascii_alphanumeric() => return Err(err(self.pat, "unsupported escape")),
                    None => Node::Char(e),
                }
            }
            b'*' | b'+' | b'?' | b'{' | b')' => return Err(err(self.pat, "nothing to repeat")),
            c => Node::Char(c),
        })
    }

    fn class(&mut self) -> Result<Node> {
        let neg = self.peek() == Some(b'^');
        if neg {
            self.i += 1;
        }
        let mut ranges = vec![];
        let mut first = true;
        loop {
            let c = self.peek().ok_or_else(|| err(self.pat, "unbalanced ["))?;
            self.i += 1;
            if c == b']' && !first {
                break;
            }
            first = false;
            let lo = if c == b'\\' {
                let e = self.peek().ok_or_else(|| err(self.pat, "trailing \\"))?;
                self.i += 1;
                if let Some((r, false)) = class_escape(e) {
                    ranges.extend(r);
                    continue;
                }
                if e.is_ascii_alphanumeric() {
                    return Err(err(self.pat, "unsupported class escape"));
                }
                e
            } else {
                c
            };
            if self.peek() == Some(b'-') && self.s.get(self.i + 1).is_some_and(|&n| n != b']') {
                let hi = self.s[self.i + 1];
                self.i += 2;
                if hi < lo {
                    return Err(err(self.pat, "bad range"));
                }
                ranges.push((lo, hi));
            } else {
                ranges.push((lo, lo));
            }
        }
        Ok(Node::Class(ranges, neg))
    }
}

impl Regex {
    /// Compile `pattern`.
    pub fn new(pattern: &str) -> Result<Regex> {
        let mut p = Parser { s: pattern.as_bytes(), i: 0, pat: pattern };
        let root = p.alt()?;
        if p.i != p.s.len() {
            return Err(err(pattern, "unbalanced )"));
        }
        Ok(Regex { root })
    }

    /// Whether the pattern matches anywhere in `text` (`std::regex_search`).
    pub fn is_match(&self, text: &str) -> bool {
        let t = text.as_bytes();
        (0..=t.len()).any(|st| m(&self.root, t, st, &mut |_| true))
    }
}

/// Match `n` at `i`, calling `k` with every end position (backtracking: stop at the first `k` true).
fn m(n: &Node, t: &[u8], i: usize, k: &mut dyn FnMut(usize) -> bool) -> bool {
    match n {
        Node::Char(c) => t.get(i) == Some(c) && k(i + 1),
        Node::Any => t.get(i).is_some_and(|&c| c != b'\n' && c != b'\r') && k(i + 1),
        Node::Class(r, neg) => t.get(i).is_some_and(|&c| r.iter().any(|&(a, b)| (a..=b).contains(&c)) != *neg) && k(i + 1),
        Node::Start => i == 0 && k(i),
        Node::End => i == t.len() && k(i),
        Node::Group(g) => m(g, t, i, k),
        Node::Alt(alts) => alts.iter().any(|a| m(a, t, i, k)),
        Node::Seq(items) => seq(items, t, i, k),
        Node::Repeat { node, min, max, lazy } => rep(node, *min, *max, *lazy, t, i, 0, k),
    }
}

fn seq(items: &[Node], t: &[u8], i: usize, k: &mut dyn FnMut(usize) -> bool) -> bool {
    match items.split_first() {
        None => k(i),
        Some((h, rest)) => m(h, t, i, &mut |j| seq(rest, t, j, k)),
    }
}

#[allow(clippy::too_many_arguments)]
fn rep(n: &Node, min: usize, max: usize, lazy: bool, t: &[u8], i: usize, count: usize, k: &mut dyn FnMut(usize) -> bool) -> bool {
    let more = |k: &mut dyn FnMut(usize) -> bool| {
        // an empty iteration past the minimum cannot make progress: stop (ECMAScript semantics)
        count < max && m(n, t, i, &mut |j| (j != i || count < min) && rep(n, min, max, lazy, t, j, count + 1, k))
    };
    if count < min {
        return more(k);
    }
    // lazy: stop here first; greedy: one more iteration first (short-circuit order matters)
    if lazy {
        return k(i) || more(k);
    }
    more(k) || k(i)
}

#[cfg(test)]
mod tests {
    use super::Regex;

    #[test]
    fn search_semantics() {
        let y = |p: &str, s: &str| Regex::new(p).unwrap().is_match(s);
        assert!(y("attn_q", "blk.3.attn_q.weight") && !y("attn_q", "blk.3.attn_k.weight"));
        assert!(y(r"blk\.[0-9]+\.ffn_down", "blk.12.ffn_down.weight") && !y(r"blk\.[0-9]+\.ffn_down", "blk.x.ffn_down.weight"));
        assert!(y(r"ffn_(up|gate)_exps", "blk.0.ffn_gate_exps.weight") && !y(r"ffn_(up|gate)_exps", "blk.0.ffn_down_exps.weight"));
        assert!(y(r"^output\.weight$", "output.weight") && !y(r"^output\.weight$", "xoutput.weight"));
        assert!(y(r"blk\.(1[0-9]|2[0-3])\.attn_v", "blk.17.attn_v.weight") && !y(r"blk\.(1[0-9]|2[0-3])\.attn_v", "blk.27.attn_v.weight"));
        assert!(y(r"\d{2}\.attn", "blk.10.attn_q") && !y(r"blk\.\d{3}", "blk.10.attn_q"));
        assert!(y("a.*?b", "xaxxbx") && y("[^a-c]q", "dq") && !y("^[^a-c]q", "cq") && y("(?:ab)+$", "xabab"));
        assert!(y("", "anything") && y("x*", "") && y("(a*)*b", "aaab") && !y("(a*)*b", "aaaa"));
        for bad in ["(", "a)", "[a", "*a", r"\1", "(?=a)", "a{2,1}"] {
            assert!(Regex::new(bad).is_err(), "{bad}");
        }
    }
}
