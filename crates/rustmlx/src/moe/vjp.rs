//! Reverse-mode VJPs for MoE primitives (docs/FP_CONTRACT.md "Mixture of experts",
//! docs/FP_CONTRACT_MOE_LORA.md).

use super::route_weights_ops;
use crate::array::{Array, Prim, invalid};
use crate::{BinaryOp, Dtype, Error, Result};

/// Maximum elements in one chunked `outer` `[c, N * K]` intermediate during `GatherMatmul` `dW`
/// (16M elements = 64 MiB in f32). Chunking preserves exact ascending row-major accumulation in
/// f32 with a single rounding to `dt`, so the output bits are invariant to `DW_CHUNK_ELEMS` and
/// large `M = T * slots` never exceeds `u32::MAX` element indexing (docs/FP_CONTRACT_MOE_LORA.md).
const DW_CHUNK_ELEMS: usize = 16 * 1024 * 1024;

/// Input cotangents of the MoE prims. Quantised experts and `idx` get no gradient.
/// For `GatherMatmul`: `dx[t, j, :] = g[t, j, :] @ W_e` (when `need_x`), and
/// `dW[e, n, k] = sum_{idx[r] == e} g[r, n] * x[r, k]` via chunked deterministic `scatter_add_rows`
/// (when `need_w`, docs/FP_CONTRACT_MOE_LORA.md).
pub(crate) fn vjp(prim: Prim, inputs: &[Array], g: &Array, need_x: bool, need_w: bool) -> Result<Vec<Option<Array>>> {
    match prim {
        Prim::TopK { .. } | Prim::RouteTopK { .. } => Ok(vec![None]),
        Prim::GatherQSwiGlu { group, bits } => {
            if !need_x {
                return Ok(vec![None; 8]);
            }
            let (x, idx) = (&inputs[0], &inputs[1]);
            let mk = |p: &Array, j: usize| {
                Array::op(
                    Prim::GatherQMatmul { group, bits },
                    g.dtype(),
                    g.shape().to_vec(),
                    g.device(),
                    vec![p.clone(), idx.clone(), inputs[j].clone(), inputs[j + 1].clone(), inputs[j + 2].clone()],
                )
            };
            let f = |p: &[Array]| Ok(vec![Array::try_swiglu(&mk(&p[0], 2)?, &mk(&p[0], 5)?)?]);
            let (_, gx) = crate::grad::vjp(f, std::slice::from_ref(x), std::slice::from_ref(g))?;
            Ok(vec![gx.into_iter().next(), None, None, None, None, None, None, None])
        }
        Prim::GatherGgufSwiGlu(fmt) | Prim::GatherGgufGeglu(fmt) => {
            if !need_x {
                return Ok(vec![None; 6]);
            }
            let is_geglu = matches!(prim, Prim::GatherGgufGeglu(_));
            // the unfused graph's VJP (both gathered matmuls, then swiglu or geglu)
            let (x, idx) = (&inputs[0], &inputs[1]);
            let mk = |p: &Array, j: usize| Array::op(Prim::GatherGgufMatmul(fmt), g.dtype(), g.shape().to_vec(), g.device(), vec![p.clone(), idx.clone(), inputs[j].clone(), inputs[j + 1].clone()]);
            let f = |p: &[Array]| {
                if is_geglu {
                    Ok(vec![crate::gemma4::geglu(&mk(&p[0], 2)?, &mk(&p[0], 4)?)?])
                } else {
                    Ok(vec![Array::try_swiglu(&mk(&p[0], 2)?, &mk(&p[0], 4)?)?])
                }
            };
            let (_, gx) = crate::grad::vjp(f, std::slice::from_ref(x), std::slice::from_ref(g))?;
            Ok(vec![gx.into_iter().next(), None, None, None, None, None])
        }
        Prim::RouteWeights { norm } => {
            if !need_x {
                return Ok(vec![None, None]);
            }
            // the unfused graph's VJP, with the forward's selection node
            let idx = &inputs[1];
            let f = |p: &[Array]| Ok(vec![route_weights_ops(&p[0], idx, norm, g.dtype())?]);
            let (_, gl) = crate::grad::vjp(f, &inputs[..1], std::slice::from_ref(g))?;
            Ok(vec![gl.into_iter().next(), None])
        }
        Prim::GatherMatmul => {
            let dx = if need_x {
                let wt = inputs[2].try_transpose(&[0, 2, 1])?;
                Some(g.try_gather_matmul(&inputs[1], &wt)?)
            } else {
                None
            };
            let dw = if need_w { Some(gather_matmul_dw(&inputs[0], &inputs[1], &inputs[2], g)?) } else { None };
            Ok(vec![dx, None, dw])
        }
        Prim::GatherMatmulDw { e } => {
            // Second-order derivative of `dW[e, n, k] = sum_{idx[m] == e} R_T(g[m, n] * x[m, k])`
            // flows identically to differentiating the defining chunked outer-product + scatter_add_rows graph.
            let (x, idx, fwd_g) = (&inputs[0], &inputs[1], &inputs[2]);
            let dummy_w = Array::scalar(0.0, g.device())?
                .try_astype(g.dtype())?
                .try_broadcast_to(&[e as usize, g.shape()[1], g.shape()[2]])?;
            let nk = g.shape()[1].saturating_mul(g.shape()[2]);
            let rows = dw_chunk_rows(e as usize, nk);
            let f = |p: &[Array]| Ok(vec![gather_matmul_dw_chunked(&p[0], idx, &dummy_w, &p[1], rows)?]);
            let (_, gs) = crate::grad::vjp(f, &[x.clone(), fwd_g.clone()], std::slice::from_ref(g))?;
            let mut it = gs.into_iter();
            let gx = if need_x { it.next() } else { let _ = it.next(); None };
            let gg = if need_w { it.next() } else { None };
            Ok(vec![gx, None, gg])
        }
        Prim::GatherQMatmul { group, bits } => {
            if !need_x {
                return Ok(vec![None; 5]);
            }
            // dx[r] = g[r] @ dequantize(W[idx[r]]) read directly from packed experts (docs/FP_CONTRACT_QMATMUL_T.md)
            let (x, idx, wq, sc, bi) = (&inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4]);
            let ins = vec![g.clone(), idx.clone(), wq.clone(), sc.clone(), bi.clone()];
            let dx = Array::op(Prim::GatherQMatmulT { group, bits }, g.dtype(), x.shape().to_vec(), g.device(), ins)?;
            Ok(vec![Some(dx), None, None, None, None])
        }
        Prim::GatherQMatmulT { group, bits } => {
            if !need_x {
                return Ok(vec![None; 5]);
            }
            let (wq, sc, bi) = (&inputs[2], &inputs[3], &inputs[4]);
            let (e, n) = (wq.shape()[0], wq.shape()[1]);
            let flat = |a: &Array| a.try_reshape(&[e * n, a.shape()[2]]);
            let w = Array::try_dequantize(&flat(wq)?, &flat(sc)?, &flat(bi)?, group as usize, bits)?;
            let k = w.shape()[1];
            Ok(vec![Some(g.try_gather_matmul(&inputs[1], &w.try_reshape(&[e, n, k])?)?), None, None, None, None])
        }
        Prim::GatherGgufMatmul(fmt) => {
            if !need_x {
                return Ok(vec![None; 4]);
            }
            // dx[r] = g[r] @ gguf_dequantize(W[idx[r]]) read directly from packed GGUF planes
            let (x, idx, qs, meta) = (&inputs[0], &inputs[1], &inputs[2], &inputs[3]);
            let ins = vec![g.clone(), idx.clone(), qs.clone(), meta.clone()];
            let dx = Array::op(Prim::GatherGgufMatmulT(fmt), g.dtype(), x.shape().to_vec(), g.device(), ins)?;
            Ok(vec![Some(dx), None, None, None])
        }
        Prim::GatherGgufMatmulT(fmt) => {
            if !need_x {
                return Ok(vec![None; 4]);
            }
            let (qs, meta) = (&inputs[2], &inputs[3]);
            let (e, n, k) = (qs.shape()[0], qs.shape()[1], fmt.k_of_qs_row(qs.shape()[2]).ok_or_else(|| Error::InvalidArgument(format!("{fmt:?}: qs rows of {} words", qs.shape()[2])))?);
            let flat = |a: &Array| a.try_reshape(&[e * n, a.shape()[2]]);
            let w = Array::op(Prim::GgufDequantize(fmt), g.dtype(), vec![e * n, k], g.device(), vec![flat(qs)?, flat(meta)?])?;
            Ok(vec![Some(g.try_gather_matmul(&inputs[1], &w.try_reshape(&[e, n, k])?)?), None, None, None])
        }
        p => Err(Error::Internal(format!("{p:?} is not a MoE prim"))),
    }
}

fn gather_matmul_dw(x: &Array, idx: &Array, w: &Array, g: &Array) -> Result<Array> {
    let (e, n, k) = (w.shape()[0], w.shape()[1], w.shape()[2]);
    let rows = x.shape()[0].checked_mul(x.shape()[1]).ok_or_else(|| invalid("gather_matmul VJP: row count overflow".into()))?;
    let nk = n.checked_mul(k).ok_or_else(|| invalid("gather_matmul VJP: weight size overflow".into()))?;
    let dev = g.device();
    let dt = w.dtype();
    if rows == 0 || nk == 0 || e == 0 {
        return Array::scalar(0.0, dev)?.try_astype(dt)?.try_broadcast_to(&[e, n, k]);
    }
    let small = rows <= e * super::GATHER_SMALL_ROWS_PER_EXPERT;
    let bm = if small { kernels::MatmulParams::SMALL_TILE_M } else { kernels::MatmulParams::TILE_M };
    let max_items = rows.div_ceil(bm).saturating_add(e).saturating_add(1);
    if max_items <= 65535 && u32::try_from(e).is_ok() && u32::try_from(n).is_ok() && u32::try_from(k).is_ok() {
        let xg = if x.dtype() == dt { x.clone() } else { x.try_astype(dt)? };
        let gg = if g.dtype() == dt { g.clone() } else { g.try_astype(dt)? };
        return Array::op(
            Prim::GatherMatmulDw { e: e as u32 },
            dt,
            vec![e, n, k],
            dev,
            vec![xg, idx.try_contiguous()?, gg],
        );
    }
    gather_matmul_dw_chunked(x, idx, w, g, dw_chunk_rows(e, nk))
}

/// Rows per `dW` chunk for `e` experts of `nk = N * K` elements. Each chunk's `scatter_add_rows`
/// copies the whole `[E, N*K]` accumulator, so a chunk takes at least `E` rows (its `[c, N*K]`
/// intermediate is then no smaller than that copy, bounding the copies to the outer-product work)
/// and otherwise up to `DW_CHUNK_ELEMS` elements; `c * N*K` stays within `u32` indexing.
/// Chunking never changes the output bits.
fn dw_chunk_rows(e: usize, nk: usize) -> usize {
    let nk = nk.max(1);
    let by_elems = DW_CHUNK_ELEMS / nk;
    let by_index = (u32::MAX as usize) / nk;
    by_elems.max(e).min(by_index).max(1)
}

pub(crate) fn gather_matmul_dw_chunked(x: &Array, idx: &Array, w: &Array, g: &Array, chunk_rows: usize) -> Result<Array> {
    let (e, n, k) = (w.shape()[0], w.shape()[1], w.shape()[2]);
    let m = x.shape()[0].checked_mul(x.shape()[1]).ok_or_else(|| invalid("gather_matmul VJP: row count overflow".into()))?;
    let nk = n.checked_mul(k).ok_or_else(|| invalid("gather_matmul VJP: weight size overflow".into()))?;
    if u32::try_from(nk).is_err() || chunk_rows == 0 {
        return Err(invalid(format!("gather_matmul VJP: N*K = {nk} or chunk_rows = {chunk_rows} out of bounds")));
    }
    let dev = g.device();
    let dt = w.dtype();
    if m == 0 || nk == 0 || e == 0 {
        return Array::scalar(0.0, dev)?.try_astype(dt)?.try_broadcast_to(&[e, n, k]);
    }
    let gf = g.try_reshape(&[m, n, 1])?;
    let xf = x.try_reshape(&[m, 1, k])?;
    let idx_f = idx.try_reshape(&[m])?;
    let mut acc = Array::scalar(0.0, dev)?.try_broadcast_to(&[e, nk])?;
    let mut start = 0usize;
    while start < m {
        let end = (start + chunk_rows).min(m);
        let c = end - start;
        let gc = if start == 0 && end == m { gf.clone() } else { gf.try_slice(0, start, end)? };
        let xc = if start == 0 && end == m { xf.clone() } else { xf.try_slice(0, start, end)? };
        let ic = if start == 0 && end == m { idx_f.clone() } else { idx_f.try_slice(0, start, end)? };
        let outer = gc.try_binary(&xc, BinaryOp::Mul)?.try_reshape(&[c, nk])?;
        let outer_f32 = if dt == Dtype::F32 { outer } else { outer.try_astype(Dtype::F32)? };
        acc = Array::try_scatter_add_rows(&acc, &ic, &outer_f32)?;
        start = end;
    }
    let out = if dt == Dtype::F32 { acc } else { acc.try_astype(dt)? };
    out.try_reshape(&[e, n, k])
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use crate::Device;
    use reference::rng::Rng;

    #[test]
    fn dw_chunks_cover_the_accumulator_copy() {
        // Few experts with small N*K: the element cap governs
        assert_eq!(dw_chunk_rows(4, 1024), DW_CHUNK_ELEMS / 1024);
        // Many experts with large N*K: at least E rows per chunk, so ceil(M/C) * E * N*K <= M * N*K + E * N*K
        let (e, nk) = (128usize, 768 * 2048);
        let c = dw_chunk_rows(e, nk);
        assert!(c >= e && c * nk <= u32::MAX as usize, "{c}");
        let m = 4096usize * 8;
        assert!(m.div_ceil(c) * e * nk <= m * nk + e * nk);
        // u32 indexing bound wins over E
        assert_eq!(dw_chunk_rows(1 << 20, 1 << 16), (u32::MAX as usize) >> 16);
        assert_eq!(dw_chunk_rows(1, usize::MAX), 1);
        assert_eq!(dw_chunk_rows(0, 0), DW_CHUNK_ELEMS);
    }

    #[test]
    fn chunked_dw_is_bit_identical_to_unchunked_across_dtypes_and_streams() {
        let (t, s, e, n, k) = (7usize, 2usize, 5usize, 4usize, 6usize);
        let mut r = Rng::new(404);
        let xv: Vec<f32> = (0..t * s * k).map(|_| r.uniform(-1.0, 1.0)).collect();
        let wv: Vec<f32> = (0..e * n * k).map(|_| r.uniform(-1.0, 1.0)).collect();
        let gv: Vec<f32> = (0..t * s * n).map(|_| r.uniform(-1.0, 1.0)).collect();
        let idxv: [u32; 14] = [0, 3, 2, 0, 4, 2, 1, 99, 0, 2, 3, 3, 0, 2];
        for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
            for dev in [Device::Gpu, Device::Cpu] {
                let x = Array::from_slice(&xv, &[t, s, k], dev).unwrap().astype(dt);
                let w = Array::from_slice(&wv, &[e, n, k], dev).unwrap().astype(dt);
                let g = Array::from_slice(&gv, &[t, s, n], dev).unwrap().astype(dt);
                let idx = Array::from_indices(&idxv, &[t, s], dev).unwrap();
                let full = gather_matmul_dw_chunked(&x, &idx, &w, &g, t * s).unwrap().to_bits().unwrap();
                let fast = gather_matmul_dw(&x, &idx, &w, &g).unwrap().to_bits().unwrap();
                assert_eq!(fast, full, "{dt:?} {dev:?} bucketed gather_matmul_dw diverged from unchunked dW");
                for chunk in [1usize, 2, 3, 5, 13] {
                    let got = gather_matmul_dw_chunked(&x, &idx, &w, &g, chunk).unwrap().to_bits().unwrap();
                    assert_eq!(got, full, "{dt:?} {dev:?} chunk={chunk} diverged from unchunked dW");
                }
            }
        }
    }
}
