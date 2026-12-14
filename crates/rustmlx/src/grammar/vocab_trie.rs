//! Compact sorted-edge byte trie over a [`Tokenizer`]'s non-special token vocabulary for
//! `O(accepted_nodes)` grammar PDA bitmask evaluation (`docs/FP_CONTRACT_GRAMMAR_MASK.md` §4).

use crate::tokenizer::Tokenizer;
use crate::Result;

/// One edge `(byte, child_node)` in [`VocabByteTrie`].
#[derive(Copy, Clone, Debug)]
pub struct TrieEdge {
    pub byte: u8,
    pub child: u32,
}

/// One node in [`VocabByteTrie`], referencing contiguous slices of `edges` and `token_ids`.
#[derive(Copy, Clone, Debug)]
pub struct TrieNode {
    pub edge_start: u32,
    pub edge_len: u16,
    pub tok_start: u32,
    pub tok_len: u32,
}

/// Byte trie mapping every non-empty, non-stop token ID `0..vocab_size` to its decoded byte sequence.
pub struct VocabByteTrie {
    pub vocab_size: usize,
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

        for (id, tb_slot) in token_bytes.iter_mut().enumerate().take(tok_limit) {
            let u = id as u32;
            if stop_ids.contains(&u) {
                continue;
            }
            let skip_special = !in_band_tool_ids.contains(&u);
            let Ok(bytes) = tok.decode_bytes(&[u], skip_special) else {
                continue;
            };
            if bytes.is_empty() {
                continue;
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

        let mut nodes = Vec::with_capacity(build_nodes.len());
        let mut edges = Vec::new();
        let mut node_tokens = Vec::new();
        for bn in build_nodes {
            let edge_start = edges.len() as u32;
            let edge_len = bn.children.len() as u16;
            for (byte, child) in bn.children {
                edges.push(TrieEdge {
                    byte,
                    child: child as u32,
                });
            }
            let tok_start = node_tokens.len() as u32;
            let tok_len = bn.tokens.len() as u32;
            node_tokens.extend_from_slice(&bn.tokens);
            nodes.push(TrieNode {
                edge_start,
                edge_len,
                tok_start,
                tok_len,
            });
        }

        Ok(Self {
            vocab_size,
            nodes,
            edges,
            node_tokens,
            token_bytes,
            stop_ids: stop_ids.to_vec(),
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
    pub fn bytes_of_token(&self, id: u32) -> &[u8] {
        self.token_bytes
            .get(id as usize)
            .map_or(&[], |b| b.as_ref())
    }
}
