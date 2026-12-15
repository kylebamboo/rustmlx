//! The gated delta rule's VJP (docs/FP_CONTRACT_LINEAR_ATTENTION_GRAD.md): checkpoints at chunk
//! starts from the forward primitive itself, then per chunk (last first) one
//! `Prim::GatedDeltaRuleVjp` node that recomputes the chunk's states and runs the backward sweep,
//! and fixed-tree sums across columns. The chunk length changes memory, never bits.

use crate::array::{Array, Prim, invalid};
use crate::{Dtype, Error, Result};
use reference::linear_attention::GdrDims;

/// Bytes one VJP node's two per-token vector outputs (`Kc`, `Qc`) may take: 2^25 B each, so
/// about 64 MiB together (docs/FP_CONTRACT_LINEAR_ATTENTION_GRAD.md, chunk size).
const CHUNK_BYTES: usize = 1 << 25;

/// The chunk length for a call of `t` tokens: `clamp(2^25 / (4·B·Hv·Dv·Dk), 1, T)` (a memory
/// rule; the gradient bits do not depend on it).
pub fn chunk_len(b: usize, hv: usize, dv: usize, dk: usize, t: usize) -> usize {
    let per_token = 4usize.saturating_mul(b).saturating_mul(hv).saturating_mul(dv).saturating_mul(dk).max(1);
    (CHUNK_BYTES / per_token).clamp(1, t.max(1))
}

/// CPU stream of `Prim::GatedDeltaRuleVjp`: the spec per column (`column_vjp`), stored bits of
/// `[Kc | Qc | dv | dbeta | dalpha | dS0]`.
pub(crate) fn run_cpu(d: &GdrDims, vals: &[Vec<f32>]) -> Result<Vec<u32>> {
    let [q, k, v, alpha, beta, s0, dy, ds] = vals else { return Err(Error::Internal("gated_delta_rule_vjp takes eight inputs".into())) };
    let cols = d.b * d.hv * d.dv;
    let per_col = crate::moe::par_map(cols, |c| {
        let (b, h, j) = (c / (d.hv * d.dv), (c / d.dv) % d.hv, c % d.dv);
        let row = c * d.dk..(c + 1) * d.dk;
        reference::linear_attention::column_vjp(d, q, k, v, alpha, beta, dy, b, h, j, &s0[row.clone()], &ds[row])
    })?;
    let f = Dtype::F32;
    let m = d.y_len();
    let n = m * d.dk;
    let mut out = vec![0u32; 2 * n + 3 * m + d.state_len()];
    for (c, r) in per_col.iter().enumerate() {
        let (b, h, j) = (c / (d.hv * d.dv), (c / d.dv) % d.hv, c % d.dv);
        for t in 0..d.t {
            let sc = ((b * d.t + t) * d.hv + h) * d.dv + j;
            for i in 0..d.dk {
                out[sc * d.dk + i] = f.store(r.kc[t * d.dk + i]);
                out[n + sc * d.dk + i] = f.store(r.qc[t * d.dk + i]);
            }
            out[2 * n + sc] = f.store(r.dv[t]);
            out[2 * n + m + sc] = f.store(r.dbeta[t]);
            out[2 * n + 2 * m + sc] = f.store(r.dalpha[t]);
        }
        for (i, &x) in r.ds0.iter().enumerate() {
            out[2 * n + 3 * m + c * d.dk + i] = f.store(x);
        }
    }
    Ok(out)
}

/// Input cotangents of a `Prim::GatedDeltaRule` node with inputs [q, k, v, alpha, beta, state]
/// and packed output cotangent `g` ([dS_T | dy]).
pub(crate) fn vjp(inputs: &[Array], g: &Array) -> Result<Vec<Option<Array>>> {
    let [q, k, v, alpha, beta, s0] = inputs else { return Err(Error::Internal("gated_delta_rule takes six inputs".into())) };
    let (b, t, hv, dv) = (v.shape()[0], v.shape()[1], v.shape()[2], v.shape()[3]);
    let sn = s0.size();
    let ds = g.try_slice(0, 0, sn)?.try_reshape(s0.shape())?;
    let dy = g.try_slice(0, sn, sn + b * t * hv * dv)?.try_reshape(v.shape())?;
    let r = gated_delta_rule_vjp(q, k, v, alpha, beta, s0, &dy, &ds, None)?;
    Ok(r.into_iter().map(Some).collect())
}

/// The gated delta rule's VJP as a lazy graph (docs/FP_CONTRACT_LINEAR_ATTENTION_GRAD.md): given
/// the forward's inputs (shapes as [`Array::try_gated_delta_rule`]), the output cotangent `dy`
/// [B, T, Hv, Dv] and the final-state cotangent `ds` [B, Hv, Dv, Dk], returns
/// `[dq, dk, dv, dalpha, dbeta, dstate]` (f32, the inputs' shapes). `chunk`: tokens per VJP node
/// (`None`: [`chunk_len`]); every choice gives the same bits.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_vjp(q: &Array, k: &Array, v: &Array, alpha: &Array, beta: &Array, s0: &Array, dy: &Array, ds: &Array, chunk: Option<usize>) -> Result<[Array; 6]> {
    if alpha.ndim() == 4 {
        return Err(Error::Unsupported("KDA backward (4-D channel-wise alpha) not implemented".into()));
    }
    // the forward's and the cotangents' shape and dtype checks
    vjp_node(q, k, v, alpha, beta, s0, dy, ds)?;
    let (b, t, hk, dk) = (q.shape()[0], q.shape()[1], q.shape()[2], q.shape()[3]);
    let (hv, dv) = (v.shape()[2], v.shape()[3]);
    let c = chunk.unwrap_or_else(|| chunk_len(b, hv, dv, dk, t));
    if c == 0 {
        return Err(invalid("gated_delta_rule_vjp: chunk length 0".into()));
    }
    let bounds: Vec<(usize, usize)> = (0..t).step_by(c).map(|t0| (t0, (t0 + c).min(t))).collect();
    let sl = |a: &Array, (t0, t1): (usize, usize)| a.try_slice(1, t0, t1)?.try_contiguous();
    // checkpoints: the state at every chunk start, from the forward primitive (chunked == one call)
    let mut starts = vec![s0.clone()];
    for &bd in &bounds[..bounds.len() - 1] {
        let prev = starts.last().ok_or_else(|| Error::Internal("no checkpoint".into()))?;
        let (s1, _) = Array::try_gated_delta_rule(&sl(q, bd)?, &sl(k, bd)?, &sl(v, bd)?, &sl(alpha, bd)?, &sl(beta, bd)?, prev)?;
        starts.push(s1);
    }
    let g = hv / hk;
    // Per chunk (last first) its reduced gradients side by side, [B, n_t, W], and the carried
    // cotangent D, packed into one small array X_c = [rows | D] (bit moves). The next node (the
    // chunk before) reads its D from X_c, and the result is one concatenation of the X_c's rows in
    // time order. The evaluation order is depth-first from the outputs: X_0's rows reach node 0,
    // whose D reaches X_1, and so on down to the last chunk; so each node is followed by its own
    // reductions before the node of the chunk before it runs, and only about one chunk's
    // per-token vectors (Kc, Qc) are live at a time. Total copying is O(T·W) plus one state per
    // chunk. (A concatenation per gradient would run every node, through D, before any reduction;
    // a chain of row writes would copy the whole result once per chunk.)
    let (nk, nv) = (hk * dk, hv * dv);
    let w = 2 * nk + nv + 2 * hv;
    let sn = s0.size();
    let mut d = ds.try_contiguous()?;
    let mut rows: Vec<Array> = vec![];
    for (bd, st) in bounds.iter().zip(&starts).rev() {
        let n_t = bd.1 - bd.0;
        let m = b * n_t * hv * dv;
        let n = m * dk;
        let packed = vjp_node(&sl(q, *bd)?, &sl(k, *bd)?, &sl(v, *bd)?, &sl(alpha, *bd)?, &sl(beta, *bd)?, st, &sl(dy, *bd)?, &d)?;
        let part = |lo: usize, len: usize| packed.try_slice(0, lo, lo + len);
        // tree-sums over the G·Dv columns of each key head, in (value head, column) order
        let heads = |lo: usize| part(lo, n)?.try_reshape(&[b, n_t, hk, g * dv, dk])?.try_sum_axes(&[-2], false)?.try_reshape(&[b * n_t * nk]);
        let per_head = |lo: usize| part(lo, m)?.try_reshape(&[b, n_t, hv, dv])?.try_sum_axes(&[-1], false)?.try_reshape(&[b * n_t * hv]);
        let cols = [heads(n)?.try_reshape(&[b, n_t, nk])?, heads(0)?.try_reshape(&[b, n_t, nk])?, part(2 * n, m)?.try_reshape(&[b, n_t, nv])?, per_head(2 * n + 2 * m)?.try_reshape(&[b, n_t, hv])?, per_head(2 * n + m)?.try_reshape(&[b, n_t, hv])?];
        let comb = Array::try_concatenate(&cols.iter().collect::<Vec<_>>(), 2)?.try_reshape(&[b * n_t * w])?;
        let x = Array::try_concatenate(&[&comb, &part(2 * n + 3 * m, sn)?], 0)?;
        rows.push(x.try_slice(0, 0, b * n_t * w)?.try_reshape(&[b, n_t, w])?);
        d = x.try_slice(0, b * n_t * w, b * n_t * w + sn)?.try_reshape(s0.shape())?;
    }
    rows.reverse();
    let acc = if rows.len() == 1 { rows.pop().ok_or_else(|| Error::Internal("no chunk".into()))? } else { Array::try_concatenate(&rows.iter().collect::<Vec<_>>(), 1)? };
    let field = |lo: usize, len: usize, shape: &[usize]| acc.try_slice(2, lo, lo + len)?.try_reshape(shape);
    Ok([
        field(0, nk, &[b, t, hk, dk])?,
        field(nk, nk, &[b, t, hk, dk])?,
        field(2 * nk, nv, &[b, t, hv, dv])?,
        field(2 * nk + nv, hv, &[b, t, hv])?,
        field(2 * nk + nv + hv, hv, &[b, t, hv])?,
        d,
    ])
}

/// One `Prim::GatedDeltaRuleVjp` node over all T tokens of its inputs (one chunk), from the start
/// state `s` with the carried cotangent `ds`: the packed f32 `[Kc | Qc | dv | dbeta | dalpha | dS0]`
/// (docs/FP_CONTRACT_LINEAR_ATTENTION_GRAD.md). With `dy` = 1, `Qc` holds the recomputed states.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn vjp_node(q: &Array, k: &Array, v: &Array, alpha: &Array, beta: &Array, s: &Array, dy: &Array, ds: &Array) -> Result<Array> {
    if dy.shape() != v.shape() || ds.shape() != s.shape() || dy.dtype() != Dtype::F32 || ds.dtype() != Dtype::F32 {
        return Err(invalid(format!("gated_delta_rule_vjp: cotangents dy {:?} {:?}, dS {:?} {:?} do not match v {:?}, state {:?} (f32)", dy.shape(), dy.dtype(), ds.shape(), ds.dtype(), v.shape(), s.shape())));
    }
    Array::try_gated_delta_rule(q, k, v, alpha, beta, s)?; // the forward's shape and dtype checks (never evaluated)
    let (b, t, hv, dv, dk) = (v.shape()[0], v.shape()[1], v.shape()[2], v.shape()[3], q.shape()[3]);
    let m = b * t * hv * dv;
    let ins = [q, k, v, alpha, beta, s, dy, ds].iter().map(|a| a.try_contiguous()).collect::<Result<Vec<_>>>()?;
    Array::op(Prim::GatedDeltaRuleVjp, Dtype::F32, vec![2 * m * dk + 3 * m + s.size()], q.device(), ins)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Device;
    use std::collections::HashSet;

    /// Bytes written by the pending nodes of the graph below `roots` (views write nothing).
    fn graph_bytes(roots: &[Array]) -> usize {
        let (mut seen, mut stack, mut bytes) = (HashSet::new(), roots.to_vec(), 0);
        while let Some(a) = stack.pop() {
            if !seen.insert(a.ptr_id()) {
                continue;
            }
            if let Some((prim, inputs)) = a.pending() {
                if prim != Prim::View {
                    bytes += a.size() * a.dtype().size();
                }
                stack.extend(inputs);
            }
        }
        bytes
    }

    /// Cost (review: a chain of row writes copied the whole result once per chunk, O(T²/C)): the
    /// bytes the VJP graph's nodes output grow linearly with T at a fixed chunk length. This bounds
    /// the copying (what the CPU stream does for every node; on the GPU a write could be done in
    /// place) and nothing else: the evaluation order and the memory bound rest on the
    /// peak-memory test (`gdr_vjp_memory_is_bounded_by_the_chunk`). The graph is only built, never
    /// evaluated.
    #[test]
    fn vjp_graph_writes_linear_bytes_in_t() -> Result<()> {
        let bytes = |t: usize| -> Result<usize> {
            let (b, hk, hv, dk, dv) = (1, 2, 4, 32, 16);
            let z = |shape: &[usize]| Array::scalar(0.5, Device::Cpu)?.try_broadcast_to(shape)?.try_contiguous();
            let (q, k, v) = (z(&[b, t, hk, dk])?, z(&[b, t, hk, dk])?, z(&[b, t, hv, dv])?);
            let (a, be, s0) = (z(&[b, t, hv])?, z(&[b, t, hv])?, z(&[b, hv, dv, dk])?);
            crate::eval(&[&q, &k, &v, &a, &be, &s0])?;
            let (dy, ds) = (z(&[b, t, hv, dv])?, z(&[b, hv, dv, dk])?);
            crate::eval(&[&dy, &ds])?;
            let g = gated_delta_rule_vjp(&q, &k, &v, &a, &be, &s0, &dy, &ds, Some(4))?;
            Ok(graph_bytes(&g))
        };
        let (b1, b2) = (bytes(256)?, bytes(512)?);
        assert!(b2 < 2 * b1 + b1 / 8, "graph bytes {b1} at T 256, {b2} at T 512: not linear");
        Ok(())
    }
}
