//! Committing a forward call's new stores into the cache (plain, speculative, Qwen4, Inkling2)
//! and the graph-construction undo snapshot. Split from `kvcache.rs`.

use super::{KvCache, KvGraphUndo, NewKv, NewLinear, checkpoint};
use crate::array::Array;

impl KvCache {
    pub(crate) fn commit(&mut self, new: NewKv, linear: NewLinear, t: usize) {
        self.commit_spec(new, linear, t, Vec::new());
    }

    pub(crate) fn commit_spec(
        &mut self,
        new: NewKv,
        linear: NewLinear,
        t: usize,
        spec_lin: Vec<NewLinear>,
    ) {
        let base_len = self.len;
        self.layers = new;
        self.linear = linear;
        self.spec_steps = if !spec_lin.is_empty() {
            Some(checkpoint::KvSpecSteps {
                base_len,
                linear: spec_lin,
                lazy_keep: Vec::new(),
                qwen4_ple_conv: Vec::new(),
                qwen4_prev_tokens: Vec::new(),
            })
        } else {
            None
        };
        self.len += t;
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit_qwen4(
        &mut self,
        new: NewKv,
        linear: NewLinear,
        idx_k: Vec<Option<Array>>,
        idx_pool: Vec<Option<Array>>,
        ple_conv: Vec<Option<Array>>,
        tokens: &[u32],
        ngram_hist: usize,
        spec_lin: Vec<NewLinear>,
        spec_ple: Vec<Vec<Option<Array>>>,
    ) {
        let base_len = self.len;
        let mut spec_prev_toks = Vec::new();
        if !spec_lin.is_empty() {
            spec_prev_toks.reserve(spec_lin.len());
            for p in 1..=spec_lin.len() {
                if ngram_hist > 0 {
                    let mut v = Vec::with_capacity(self.qwen4_prev_tokens.len() + p);
                    v.extend_from_slice(&self.qwen4_prev_tokens);
                    v.extend_from_slice(&tokens[..p]);
                    if v.len() > ngram_hist {
                        v.drain(..v.len() - ngram_hist);
                    }
                    spec_prev_toks.push(v);
                } else {
                    spec_prev_toks.push(Vec::new());
                }
            }
        }
        self.layers = new;
        self.linear = linear;
        self.qwen4_idx_k = idx_k;
        self.qwen4_idx_pool = idx_pool;
        self.qwen4_ple_conv = ple_conv;
        if ngram_hist > 0 {
            self.qwen4_prev_tokens.extend_from_slice(tokens);
            if self.qwen4_prev_tokens.len() > ngram_hist {
                let drop_n = self.qwen4_prev_tokens.len() - ngram_hist;
                self.qwen4_prev_tokens.drain(..drop_n);
            }
        }
        self.spec_steps = if !spec_lin.is_empty() {
            Some(checkpoint::KvSpecSteps {
                base_len,
                linear: spec_lin,
                lazy_keep: Vec::new(),
                qwen4_ple_conv: spec_ple,
                qwen4_prev_tokens: spec_prev_toks,
            })
        } else {
            None
        };
        self.len += tokens.len();
    }

    pub(crate) fn set_spec_lazy_keep(&mut self, keep: Vec<Array>) {
        if let Some(sp) = self.spec_steps.as_mut() {
            sp.lazy_keep = keep;
        }
    }

    pub(crate) fn commit_inkling2(&mut self, new: NewKv, conv: Vec<Option<Array>>, t: usize) {
        self.layers = new;
        self.inkling2_conv = conv;
        self.spec_steps = None;
        self.len += t;
    }

    /// Lightweight pre-graph-construction snapshot so a lazy `forward` / `forward_tapped` whose
    /// `logits_from_hidden` fails after `hidden` committed can restore `self` before returning `Err`.
    /// Dropped before `forward` returns `Ok`, so no extra `Arc` reference survives into `eval`.
    pub(crate) fn graph_undo(&self) -> KvGraphUndo {
        KvGraphUndo {
            layers: self.layers.clone(),
            linear: self.linear.clone(),
            qwen4_idx_k: self.qwen4_idx_k.clone(),
            qwen4_idx_pool: self.qwen4_idx_pool.clone(),
            qwen4_ple_conv: self.qwen4_ple_conv.clone(),
            qwen4_prev_tokens: self.qwen4_prev_tokens.clone(),
            inkling2_conv: self.inkling2_conv.clone(),
            mla_kv: self.mla_kv.clone(),
            spec_steps: self.spec_steps.clone(),
            len: self.len,
        }
    }

    pub(crate) fn restore_graph_undo(&mut self, undo: KvGraphUndo) {
        self.layers = undo.layers;
        self.linear = undo.linear;
        self.qwen4_idx_k = undo.qwen4_idx_k;
        self.qwen4_idx_pool = undo.qwen4_idx_pool;
        self.qwen4_ple_conv = undo.qwen4_ple_conv;
        self.qwen4_prev_tokens = undo.qwen4_prev_tokens;
        self.inkling2_conv = undo.inkling2_conv;
        self.mla_kv = undo.mla_kv;
        self.spec_steps = undo.spec_steps;
        self.len = undo.len;
        self.mm_trim();
    }
}
