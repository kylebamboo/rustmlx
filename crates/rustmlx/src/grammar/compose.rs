//! Op-level composition of byte-level grammars: literal byte strings, embedded fail-closed JSON
//! Schema sub-grammars, embedded GBNF sub-grammars, sequences, alternations and repetition.
//!
//! Used by native tool-call formats whose call envelope is not JSON (`[TOOL_CALLS]name[ARGS]{..}`,
//! DeepSeek `<｜tool▁call▁begin｜>`, ...) but whose arguments are schema-constrained JSON: each
//! embedded sub-grammar is relocated into one flat [`PdaOp`] array and entered via `RuleRef`.

use super::cache::{cached_compile_gbnf, cached_compile_json_schema, get_or_compile};
use super::pda::{ByteSet, Grammar, PdaOp};
use crate::json::Json;
use crate::{Error, Result};

/// A grammar expression node.
#[derive(Clone, Debug)]
pub enum GNode {
    /// Exact UTF-8 byte string.
    Lit(String),
    /// One byte from the set.
    Class(ByteSet),
    /// A fail-closed JSON Schema value grammar.
    Schema(Json),
    /// A GBNF grammar (its `root` rule).
    Gbnf(String),
    /// Concatenation.
    Seq(Vec<GNode>),
    /// Alternation (at least one branch).
    Alt(Vec<GNode>),
    /// Zero or more repetitions (the body must consume at least one byte).
    Star(Box<GNode>),
    /// Zero or one occurrence.
    Opt(Box<GNode>),
}

impl GNode {
    pub fn lit(s: &str) -> Self {
        Self::Lit(s.to_string())
    }
    pub fn seq(items: Vec<GNode>) -> Self {
        Self::Seq(items)
    }
    pub fn opt(n: GNode) -> Self {
        Self::Opt(Box::new(n))
    }
    pub fn star(n: GNode) -> Self {
        Self::Star(Box::new(n))
    }
    /// `first (sep first)*` when `repeat`, else just `first`.
    pub fn one_or_more(first: GNode, sep_then_item: GNode, repeat: bool) -> Self {
        if repeat {
            Self::Seq(vec![first, Self::star(sep_then_item)])
        } else {
            first
        }
    }
    /// Optional single whitespace byte (`" "` / `"\n"`).
    pub fn opt_ws() -> Self {
        let mut set = ByteSet::EMPTY;
        set.insert(b' ');
        set.insert(b'\n');
        Self::opt(Self::Class(set))
    }
}

fn relocate(op: PdaOp, off: u32) -> PdaOp {
    match op {
        PdaOp::Bytes { set, next } => PdaOp::Bytes { set, next: next + off },
        PdaOp::RuleRef { rule_entry, ret_next } => PdaOp::RuleRef {
            rule_entry: rule_entry + off,
            ret_next: ret_next + off,
        },
        PdaOp::Fork { a, b } => PdaOp::Fork { a: a + off, b: b + off },
        PdaOp::Jump { target } => PdaOp::Jump { target: target + off },
        PdaOp::End => PdaOp::End,
    }
}

struct Builder {
    ops: Vec<PdaOp>,
}

impl Builder {
    fn push(&mut self, op: PdaOp) -> u32 {
        self.ops.push(op);
        (self.ops.len() - 1) as u32
    }

    fn embed(&mut self, g: &Grammar, next: u32) -> u32 {
        let off = self.ops.len() as u32;
        for &op in g.ops() {
            self.ops.push(relocate(op, off));
        }
        self.push(PdaOp::RuleRef {
            rule_entry: g.root_entry() + off,
            ret_next: next,
        })
    }

    /// Emit `node` so that it continues at `next`; return its entry pc.
    fn emit(&mut self, node: &GNode, next: u32) -> Result<u32> {
        Ok(match node {
            GNode::Lit(s) => {
                let mut cur = next;
                for &b in s.as_bytes().iter().rev() {
                    cur = self.push(PdaOp::Bytes { set: ByteSet::singleton(b), next: cur });
                }
                cur
            }
            GNode::Class(set) => self.push(PdaOp::Bytes { set: *set, next }),
            GNode::Schema(j) => {
                let g = cached_compile_json_schema(j)?;
                self.embed(&g, next)
            }
            GNode::Gbnf(src) => {
                let g = cached_compile_gbnf(src)?;
                self.embed(&g, next)
            }
            GNode::Seq(items) => {
                let mut cur = next;
                for it in items.iter().rev() {
                    cur = self.emit(it, cur)?;
                }
                cur
            }
            GNode::Alt(branches) => {
                let Some((last, rest)) = branches.split_last() else {
                    return Err(Error::InvalidArgument("empty grammar alternation".into()));
                };
                let mut cur = self.emit(last, next)?;
                for b in rest.iter().rev() {
                    let entry = self.emit(b, next)?;
                    cur = self.push(PdaOp::Fork { a: entry, b: cur });
                }
                cur
            }
            GNode::Opt(inner) => {
                let entry = self.emit(inner, next)?;
                self.push(PdaOp::Fork { a: entry, b: next })
            }
            GNode::Star(inner) => {
                let fork = self.push(PdaOp::Jump { target: next });
                let body = self.emit(inner, fork)?;
                self.ops[fork as usize] = PdaOp::Fork { a: body, b: next };
                fork
            }
        })
    }
}

/// Compile a composed grammar whose root accepts exactly the language of `node`.
pub fn compile_composed(node: &GNode) -> Result<Grammar> {
    let mut b = Builder { ops: vec![PdaOp::End] };
    let entry = b.emit(node, 0)?;
    Grammar::new(b.ops, entry)
}

/// [`compile_composed`] through the process-wide LRU grammar cache (keyed by the node's
/// structural debug form), so repeated requests share one memoised subset-DFA.
pub fn cached_compile_composed(node: &GNode) -> Result<Grammar> {
    let mut buf = b"composed\0".to_vec();
    buf.extend_from_slice(format!("{node:?}").as_bytes());
    get_or_compile(crate::sha256::sha256(&buf), || compile_composed(node))
}
