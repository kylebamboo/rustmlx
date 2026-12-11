//! Atomic chunked forward (docs/FP_CONTRACT.md "KV cache modes", chunked prefill): what a
//! failed chunked call needs to be undone, gathered chunk by chunk.
//!
//! The chunks update the cache's buffers in place, so nothing here may hold a strong handle
//! to a store while a chunk runs (that would turn each in-place write into a copy of the
//! store, and keep a grown-out-of buffer alive). The checkpoint keeps the length, which
//! layers were empty, weak handles to the stores before the current chunk, and evaluated
//! copies of the visible ring rows each chunk overwrites. The linear-attention layers'
//! states (constant size) are kept whole.

use super::{KvCache, row_runs};
use crate::array::{Array, Node, Prim};
use crate::{Error, Result};
use std::sync::{Arc, Weak};

/// What [`KvCache::rollback`] needs to undo a chunked forward.
pub(crate) struct Checkpoint {
    len: usize,
    /// Per layer: no stores at the checkpoint (a fresh cache); rollback empties it again.
    empty: Vec<bool>,
    /// Per layer: weak handles to the K and V stores before the current chunk (evaluated).
    pre: Vec<Option<(Weak<Node>, Weak<Node>)>>,
    /// Per layer: (first storage row, K rows, V rows), evaluated copies of rows the chunks
    /// overwrite (or are about to) while a query at `len` still sees them.
    saved: Vec<Vec<(usize, Array, Array)>>,
    /// The linear-attention layers' states at the checkpoint (evaluated). Strong handles: the
    /// call's first chunk cannot update them in place (later chunks can), so they stay intact.
    linear: super::NewLinear,
}

impl KvCache {
    /// Prepare to undo a forward that runs as several chunks, each evaluated and committed in
    /// turn. Evaluates the stores first (a previous unchunked call may have left them
    /// pending), so every chunk starts from evaluated stores.
    pub(crate) fn checkpoint(&self) -> Result<Checkpoint> {
        crate::eval(&self.arrays())?;
        let n = self.layers.len();
        Ok(Checkpoint { len: self.len, empty: self.layers.iter().map(Option::is_none).collect(), pre: vec![None; n], saved: vec![vec![]; n], linear: self.linear.clone() })
    }

    /// Before a chunk of `t` tokens: note the stores it starts from and save (evaluated
    /// copies of) the ring rows it will overwrite that are visible at the checkpoint:
    /// positions `j` in `[max(S, len0 + 1 - W), len0)` with `j + R` in this chunk, `len0` the
    /// checkpoint's length. At most `t` rows per layer for this chunk; at most `W - 1` (and
    /// `T - chunk - 1` for a call of T tokens) over the call; none for an empty cache. They
    /// stay alive until the call ends (`KvEstimate::checkpoint_bytes`).
    pub(crate) fn begin_chunk(&self, ck: &mut Checkpoint, t: usize) -> Result<()> {
        let weak = |(k, v): &(Array, Array)| (Arc::downgrade(&k.0), Arc::downgrade(&v.0));
        ck.pre = self.layers.iter().map(|l| l.as_ref().map(weak)).collect();
        let layout = self.config.layout();
        let (s, w, r) = (layout.sinks as usize, layout.window as usize, layout.ring as usize);
        let a = s.max((ck.len + 1).saturating_sub(w)).max(self.len.saturating_sub(r));
        let b = ck.len.min((self.len + t).saturating_sub(r));
        if r == 0 || a >= b {
            return Ok(());
        }
        // real copies: a slice would be a view of the buffer the chunk overwrites in place
        let copy = |x: &Array, row: usize, n: usize| -> Result<Array> {
            let sl = x.try_slice(2, row, row + n)?;
            Array::op(Prim::Copy, sl.dtype(), sl.shape().to_vec(), sl.device(), vec![sl])
        };
        let mut new: Vec<Vec<(usize, Array, Array)>> = vec![vec![]; self.layers.len()];
        for (keep, layer) in new.iter_mut().zip(&self.layers) {
            if let Some((k, v)) = layer {
                for (row, n) in row_runs(layout, a, b) {
                    keep.push((row, copy(k, row, n)?, copy(v, row, n)?));
                }
            }
        }
        crate::eval(&new.iter().flatten().flat_map(|(_, k, v)| [k, v]).collect::<Vec<_>>())?;
        // recorded only once evaluated: a failed save leaves the rows in place (the chunk has
        // not run), and the checkpoint holds what it held before
        for (keep, more) in ck.saved.iter_mut().zip(new) {
            keep.extend(more);
        }
        Ok(())
    }

    /// Undo a failed chunked forward: the length, the empty layers and every row visible
    /// after the length return to their state at [`KvCache::checkpoint`]. Nothing of the
    /// failed chunk is evaluated again: each layer restarts from the evaluated store its
    /// last chunk started from (or the part of that chunk's writes that completed), and the
    /// saved rows are written back one evaluation each (in place). Rows at or beyond the
    /// length, evicted ring rows and the capacity may keep the failed call's state; nothing
    /// reads those rows before they are rewritten. If no evaluated store can be found or a
    /// write-back fails, the cache refuses every later forward.
    pub(crate) fn rollback(&mut self, ck: Checkpoint) {
        self.len = ck.len;
        self.linear = ck.linear;
        // every layer's base first: a later layer's pending graph still reads the earlier
        // layers' stores, so the whole graph is dropped before any write-back (in place)
        let bases: Vec<Option<(Option<Array>, Option<Array>)>> = (self.layers.iter().zip(ck.empty).zip(ck.pre))
            .map(|((layer, empty), pre)| {
                let (wk, wv) = pre.unzip();
                layer.as_ref().filter(|_| !empty).map(|(k, v)| (evaluated_base(k, wk), evaluated_base(v, wv)))
            })
            .collect();
        self.layers.iter_mut().for_each(|l| *l = None);
        let restored = (|| -> Result<()> {
            for ((layer, base), saved) in self.layers.iter_mut().zip(bases).zip(ck.saved) {
                let Some(base) = base else { continue }; // empty at the checkpoint
                let (Some(mut k), Some(mut v)) = base else { return Err(Error::Internal("no evaluated KV store to roll back to".into())) };
                for (row, sk, sv) in saved {
                    k = Array::try_write_slice(&k, &sk, 2, row)?;
                    k.eval()?;
                    v = Array::try_write_slice(&v, &sv, 2, row)?;
                    v.eval()?;
                }
                *layer = Some((k, v));
            }
            Ok(())
        })();
        if restored.is_err() {
            self.poisoned = true;
        }
    }
}

/// The evaluated store a layer's (possibly pending) store `cur` was built on: `cur` itself
/// if evaluated, else the first evaluated array down its chain of `write_slice`s, else the
/// store the chunk started from (`pre`; alive while a pending growth still reads it).
fn evaluated_base(cur: &Array, pre: Option<Weak<Node>>) -> Option<Array> {
    let mut x = cur.clone();
    loop {
        if x.is_evaluated() {
            return Some(x);
        }
        match x.pending() {
            Some((Prim::WriteSlice { .. }, ins)) => x = ins[0].clone(),
            _ => break,
        }
    }
    pre.and_then(|w| w.upgrade()).map(Array).filter(Array::is_evaluated)
}
