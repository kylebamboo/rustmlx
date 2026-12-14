//! Compact sorted-edge byte trie over a [`Tokenizer`]'s non-special token vocabulary for
//! `O(accepted_nodes)` grammar PDA bitmask evaluation (`docs/FP_CONTRACT_GRAMMAR_MASK.md` §4).

use super::pda::ByteSet;
use crate::Result;
use crate::tokenizer::Tokenizer;

/// Exact 8-state RFC-3629 UTF-8 byte DFA matching `gbnf::utf8_multibyte_asts`.
/// State `0` is codepoint start; states `1..=7` await valid multi-byte continuation tails.
#[inline]
pub(crate) const fn utf8_next_state(state: u8, b: u8) -> Option<u8> {
    match state {
        0 => match b {
            0x00..=0x7f => Some(0),
            0xc2..=0xdf => Some(1),
            0xe0 => Some(2),
            0xe1..=0xec | 0xee..=0xef => Some(3),
            0xed => Some(4),
            0xf0 => Some(5),
            0xf1..=0xf3 => Some(6),
            0xf4 => Some(7),
            _ => None,
        },
        1 => {
            if b >= 0x80 && b <= 0xbf {
                Some(0)
            } else {
                None
            }
        }
        2 => {
            if b >= 0xa0 && b <= 0xbf {
                Some(1)
            } else {
                None
            }
        }
        3 | 6 => {
            if b >= 0x80 && b <= 0xbf {
                Some(if state == 3 { 1 } else { 3 })
            } else {
                None
            }
        }
        4 => {
            if b >= 0x80 && b <= 0x9f {
                Some(1)
            } else {
                None
            }
        }
        5 => {
            if b >= 0x90 && b <= 0xbf {
                Some(3)
            } else {
                None
            }
        }
        7 => {
            if b >= 0x80 && b <= 0x8f {
                Some(3)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// One edge `(byte, child_node)` in [`VocabByteTrie`].
#[derive(Copy, Clone, Debug)]
pub struct TrieEdge {
    pub byte: u8,
    pub child: u32,
}

/// One node in [`VocabByteTrie`], referencing contiguous slices of `edges` and pre-order `node_tokens`.
#[derive(Copy, Clone, Debug)]
pub struct TrieNode {
    pub edge_start: u32,
    pub edge_len: u16,
    pub utf8_ok_mask: u8,
    pub tok_start: u32,
    pub tok_len: u32,
    pub subtree_tok_len: u32,
    pub subtree_bytes: ByteSet,
}

/// Byte trie mapping every non-empty, non-stop token ID `0..vocab_size` to its decoded byte sequence.
pub struct VocabByteTrie {
    pub vocab_size: usize,
    pub max_token_id: u32,
    pub nodes: Vec<TrieNode>,
    pub edges: Vec<TrieEdge>,
    pub node_tokens: Vec<u32>,
    token_bytes: Vec<Box<[u8]>>,
    pub stop_ids: Vec<u32>,
}

struct BuildNode {
    children: Vec<(u8, usize)>,
    tokens: Vec<u32>,
}

impl VocabByteTrie {
    /// Build a [`VocabByteTrie`] for `tok`, excluding `stop_ids` and control/empty tokens from
    /// byte-transition edges (EOS/stop tokens are gated separately by PDA accept state).
    pub fn build(tok: &Tokenizer, stop_ids: &[u32], model_vocab_size: usize) -> Result<Self> {
        let mut dedup_stops = Vec::with_capacity(stop_ids.len());
        for &sid in stop_ids {
            if !dedup_stops.contains(&sid) {
                dedup_stops.push(sid);
            }
        }
        let vocab_size = model_vocab_size.max(tok.vocab_size());
        let mut build_nodes = vec![BuildNode {
            children: Vec::new(),
            tokens: Vec::new(),
        }];
        let mut token_bytes = vec![Box::<[u8]>::default(); vocab_size];
        let tok_limit = tok.vocab_size().min(vocab_size);
        let in_band_tool_ids: Vec<u32> = ["<tool_call>", "</tool_call>", "<|python_tag|>"]
            .iter()
            .filter_map(|s| tok.token_to_id(s))
            .collect();
        let mut max_token_id = 0u32;

        for (id, tb_slot) in token_bytes.iter_mut().enumerate().take(tok_limit) {
            let u = id as u32;
            if dedup_stops.contains(&u) {
                continue;
            }
            let skip_special = !in_band_tool_ids.contains(&u);
            let Ok(bytes) = tok.token_piece_bytes(u, skip_special) else {
                continue;
            };
            if bytes.is_empty() {
                continue;
            }
            if u > max_token_id {
                max_token_id = u;
            }
            *tb_slot = bytes.clone().into_boxed_slice();
            let mut cur = 0usize;
            for &b in &bytes {
                let next = match build_nodes[cur].children.binary_search_by_key(&b, |&(eb, _)| eb) {
                    Ok(pos) => build_nodes[cur].children[pos].1,
                    Err(pos) => {
                        let new_idx = build_nodes.len();
                        build_nodes.push(BuildNode {
                            children: Vec::new(),
                            tokens: Vec::new(),
                        });
                        build_nodes[cur].children.insert(pos, (b, new_idx));
                        new_idx
                    }
                };
                cur = next;
            }
            build_nodes[cur].tokens.push(u);
        }

        // Flatten nodes in DFS pre-order so every node's entire subtree of tokens occupies one
        // contiguous slice `node_tokens[tok_start .. tok_start + subtree_tok_len]`.
        let n_nodes = build_nodes.len();
        let mut old_to_new = vec![0u32; n_nodes];
        let mut preorder = Vec::with_capacity(n_nodes);
        let mut dfs = vec![0usize];
        while let Some(old_u) = dfs.pop() {
            let new_u = preorder.len() as u32;
            old_to_new[old_u] = new_u;
            preorder.push(old_u);
            for &(_, child_old) in build_nodes[old_u].children.iter().rev() {
                dfs.push(child_old);
            }
        }

        let mut nodes = Vec::with_capacity(n_nodes);
        let mut edges = Vec::new();
        let mut node_tokens = Vec::new();
        for &old_u in &preorder {
            let bn = &build_nodes[old_u];
            let edge_start = edges.len() as u32;
            let edge_len = bn.children.len() as u16;
            for &(byte, child_old) in &bn.children {
                edges.push(TrieEdge {
                    byte,
                    child: old_to_new[child_old],
                });
            }
            let tok_start = node_tokens.len() as u32;
            let tok_len = bn.tokens.len() as u32;
            node_tokens.extend_from_slice(&bn.tokens);
            nodes.push(TrieNode {
                edge_start,
                edge_len,
                utf8_ok_mask: 0xff,
                tok_start,
                tok_len,
                subtree_tok_len: tok_len,
                subtree_bytes: ByteSet::EMPTY,
            });
        }

        // Bottom-up post-order sweep computing `subtree_tok_len`, `subtree_bytes`, and `utf8_ok_mask`.
        for u in (0..n_nodes).rev() {
            let e_start = nodes[u].edge_start as usize;
            let e_len = nodes[u].edge_len as usize;
            let mut sub_toks = nodes[u].tok_len;
            let mut sub_bytes = ByteSet::EMPTY;
            let mut ok_mask = 0xffu8;
            for e in &edges[e_start..e_start + e_len] {
                let cn = nodes[e.child as usize];
                sub_toks += cn.subtree_tok_len;
                sub_bytes.insert(e.byte);
                sub_bytes.union_with(&cn.subtree_bytes);
                for s in 0..8u8 {
                    if (ok_mask & (1u8 << s)) != 0 {
                        let ok = match utf8_next_state(s, e.byte) {
                            Some(ns) => (cn.utf8_ok_mask & (1u8 << ns)) != 0,
                            None => false,
                        };
                        if !ok {
                            ok_mask &= !(1u8 << s);
                        }
                    }
                }
            }
            nodes[u].subtree_tok_len = sub_toks;
            nodes[u].subtree_bytes = sub_bytes;
            nodes[u].utf8_ok_mask = ok_mask;
        }

        Ok(Self {
            vocab_size,
            max_token_id,
            nodes,
            edges,
            node_tokens,
            token_bytes,
            stop_ids: dedup_stops,
        })
    }

    #[inline]
    pub fn edges_of(&self, node_idx: u32) -> &[TrieEdge] {
        let n = &self.nodes[node_idx as usize];
        let s = n.edge_start as usize;
        &self.edges[s..s + (n.edge_len as usize)]
    }

    #[inline]
    pub fn tokens_at(&self, node_idx: u32) -> &[u32] {
        let n = &self.nodes[node_idx as usize];
        let s = n.tok_start as usize;
        &self.node_tokens[s..s + (n.tok_len as usize)]
    }

    #[inline]
    pub fn subtree_tokens_of(&self, node_idx: u32) -> &[u32] {
        let n = &self.nodes[node_idx as usize];
        let s = n.tok_start as usize;
        &self.node_tokens[s..s + (n.subtree_tok_len as usize)]
    }

    #[inline]
    pub fn bytes_of_token(&self, id: u32) -> &[u8] {
        self.token_bytes
            .get(id as usize)
            .map_or(&[], |b| b.as_ref())
    }
}
