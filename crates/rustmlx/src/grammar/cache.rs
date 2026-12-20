//! Process-wide SHA-256 LRU [`Grammar`] cache sharing compiled PDA programs AND their memoised
//! subset-DFA transition tables (`Arc<CompiledGrammar>`) across requests and server slots.

use super::gbnf::compile_gbnf;
use super::json_schema::{compile_json_object_grammar, compile_json_schema};
use super::pda::{ByteSet, Grammar, PdaOp};
use crate::Result;
use crate::json::Json;
use crate::sha256::sha256;
use std::collections::VecDeque;
use std::sync::{Mutex, OnceLock};

const GRAMMAR_CACHE_CAP: usize = 64;
type CacheQueue = VecDeque<([u8; 32], Grammar)>;

fn grammar_cache() -> &'static Mutex<CacheQueue> {
    static CACHE: OnceLock<Mutex<CacheQueue>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(VecDeque::with_capacity(GRAMMAR_CACHE_CAP)))
}

pub(super) fn get_or_compile(key: [u8; 32], build: impl FnOnce() -> Result<Grammar>) -> Result<Grammar> {
    if let Ok(mut guard) = grammar_cache().lock()
        && let Some(pos) = guard.iter().position(|(k, _)| *k == key)
        && let Some(entry) = guard.remove(pos)
    {
        let g = entry.1.clone();
        guard.push_front(entry);
        return Ok(g);
    }
    let compiled = build()?;
    if let Ok(mut guard) = grammar_cache().lock() {
        if let Some(pos) = guard.iter().position(|(k, _)| *k == key)
            && let Some(existing) = guard.remove(pos)
        {
            let g = existing.1.clone();
            guard.push_front(existing);
            return Ok(g);
        }
        if guard.len() >= GRAMMAR_CACHE_CAP {
            guard.pop_back();
        }
        guard.push_front((key, compiled.clone()));
    }
    Ok(compiled)
}

fn push_len_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(bytes);
}

fn write_canonical_json(j: &Json, out: &mut Vec<u8>) {
    match j {
        Json::Null => out.push(0),
        Json::Bool(false) => out.push(1),
        Json::Bool(true) => out.push(2),
        Json::Number(n) => {
            out.push(3);
            push_len_bytes(out, n.as_str().as_bytes());
        }
        Json::String(s) => {
            out.push(4);
            push_len_bytes(out, s.as_bytes());
        }
        Json::Array(items) => {
            out.push(5);
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for it in items {
                write_canonical_json(it, out);
            }
        }
        Json::Object(entries) => {
            out.push(6);
            out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
            for (k, v) in entries {
                push_len_bytes(out, k.as_bytes());
                write_canonical_json(v, out);
            }
        }
    }
}

/// Compile or fetch an LRU-cached [`Grammar`] for a GBNF source string.
pub fn cached_compile_gbnf(src: &str) -> Result<Grammar> {
    let mut buf = Vec::with_capacity(8 + src.len());
    buf.extend_from_slice(b"gbnf\0");
    buf.extend_from_slice(src.as_bytes());
    let key = sha256(&buf);
    get_or_compile(key, || compile_gbnf(src))
}

/// Compile or fetch the singleton generic RFC 8259 `json_object` [`Grammar`].
pub fn cached_compile_json_object_grammar() -> Result<Grammar> {
    let key = sha256(b"json_object\0");
    get_or_compile(key, compile_json_object_grammar)
}

/// Compile or fetch an LRU-cached fail-closed JSON Schema [`Grammar`].
pub fn cached_compile_json_schema(schema: &Json) -> Result<Grammar> {
    let mut buf = Vec::with_capacity(128);
    buf.extend_from_slice(b"json_schema\0");
    write_canonical_json(schema, &mut buf);
    let key = sha256(&buf);
    get_or_compile(key, || compile_json_schema(schema))
}

/// Compile or fetch an LRU-cached tag-wrapped JSON Schema [`Grammar`] (used for forced tool calls).
pub fn cached_wrap_schema_in_tags(
    schema: &Json,
    open_tag: &str,
    close_tag: &str,
    optional_open: bool,
) -> Result<Grammar> {
    let mut buf = Vec::with_capacity(160);
    buf.extend_from_slice(b"wrapped_schema\0");
    buf.push(u8::from(optional_open));
    push_len_bytes(&mut buf, open_tag.as_bytes());
    push_len_bytes(&mut buf, close_tag.as_bytes());
    write_canonical_json(schema, &mut buf);
    let key = sha256(&buf);
    get_or_compile(key, || {
        let inner = cached_compile_json_schema(schema)?;
        let mut ops = inner.ops().to_vec();
        let mut cur_next = ops.len() as u32;
        ops.push(PdaOp::End);
        for &b in close_tag.as_bytes().iter().rev() {
            let id = ops.len() as u32;
            ops.push(PdaOp::Bytes {
                set: ByteSet::singleton(b),
                next: cur_next,
            });
            cur_next = id;
        }
        let call_id = ops.len() as u32;
        ops.push(PdaOp::RuleRef {
            rule_entry: inner.root_entry(),
            ret_next: cur_next,
        });
        cur_next = call_id;
        for &b in open_tag.as_bytes().iter().rev() {
            let id = ops.len() as u32;
            ops.push(PdaOp::Bytes {
                set: ByteSet::singleton(b),
                next: cur_next,
            });
            cur_next = id;
        }
        let root_entry = if optional_open && cur_next != call_id {
            let fork_id = ops.len() as u32;
            ops.push(PdaOp::Fork {
                a: cur_next,
                b: call_id,
            });
            fork_id
        } else {
            cur_next
        };
        Grammar::new(ops, root_entry)
    })
}
