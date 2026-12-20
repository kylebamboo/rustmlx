//! KV-cache `Array` graph constructors and bit-exact CPU reference execution.

use super::{KvLayout, KvQuant, store, u32_of};
use crate::alloc::Storage;
use crate::array::{Array, Prim, invalid};
use crate::layout::{Win, span};
use crate::{Dtype, Error, Result};
use std::sync::Arc;

impl Array {
    /// Quantise rows of the last axis (D values) into packed U32 rows [.., row words]
    /// (docs/FP_CONTRACT.md "KV cache modes", quantised cache). Never fails on data: a group
    /// with a non-finite value is stored poisoned (dequantises to NaN).
    pub fn try_kv_quantize(&self, quant: KvQuant) -> Result<Array> {
        self.require_float("kv_quantize")?;
        let nd = self.ndim();
        let d = if nd == 0 { 0 } else { self.shape()[nd - 1] };
        quant.check(d).map_err(|e| invalid(format!("kv_quantize: {e}")))?;
        u32_of(self.size() / d * (d / quant.group as usize), "kv_quantize groups")?;
        let mut shape = self.shape().to_vec();
        shape[nd - 1] = quant.row_words(d, self.dtype());
        Array::op(Prim::KvQuantize(quant), Dtype::U32, shape, self.device(), vec![self.try_contiguous()?])
    }

    /// The dense rows [B, Hkv, N, d] in `dt` of a quantised store view [B, Hkv, N, row words]
    /// (rows contiguous, heads evenly spaced: e.g. a slice of a cache buffer along axis 2).
    pub fn try_kv_dequantize(store: &Array, d: usize, quant: KvQuant, dt: Dtype) -> Result<Array> {
        quant.check(d).map_err(|e| invalid(format!("kv_dequantize: {e}")))?;
        let ok = store.dtype() == Dtype::U32
            && dt.is_float()
            && store.ndim() == 4
            && store.shape()[3] == quant.row_words(d, dt)
            && crate::layout::kv_head_stride(store.shape(), store.strides()).is_some();
        if !ok {
            return Err(invalid(format!("kv_dequantize: store {:?} {:?} is not [B, Hkv, N, {}] U32 rows", store.shape(), store.dtype(), quant.row_words(d, dt))));
        }
        let s = store.shape();
        Array::op(Prim::KvDequantize(quant), dt, vec![s[0], s[1], s[2], d], store.device(), vec![store.clone()])
    }

    /// Attention of `q` [B, H, Tq, D] (query row i at position `offset + i`) over KV-cache stores
    /// `k`, `v` [B, Hkv, rows, D] (q's dtype, or f16/bf16 under f32 q: a 16-bit store) or
    /// packed [B, Hkv, rows, row words] (U32, with `quant`), position j read from row
    /// `layout.row(j)`; each query sees its visible set in logical order (docs/FP_CONTRACT.md
    /// "KV cache modes").
    pub fn try_kv_attention(q: &Array, k: &Array, v: &Array, scale: f32, offset: u32, layout: KvLayout, quant: Option<KvQuant>) -> Result<Array> {
        Array::try_kv_attention_with(q, k, v, scale, offset, layout, quant, crate::AttnImpl::Exact)
    }

    /// [`Array::try_kv_attention`] with the attention definition `attn`: `Flash` is flash
    /// attention over the cache (docs/FP_CONTRACT_FLASH_KV.md: unquantised stores with any
    /// layout, or 8-bit stores without a window).
    #[allow(clippy::too_many_arguments)]
    pub fn try_kv_attention_with(q: &Array, k: &Array, v: &Array, scale: f32, offset: u32, layout: KvLayout, quant: Option<KvQuant>, attn: crate::AttnImpl) -> Result<Array> {
        q.require_float("kv_attention")?;
        let flash = attn == crate::AttnImpl::Flash;
        if flash {
            crate::flash::kv_supported(layout.window != 0, quant)?;
        }
        let (qs, ks) = (q.shape(), k.shape());
        let max_d = 512; // the exact KV kernels and flash (`flash::MAX_D`) alike
        let shapes = q.ndim() == 4 && k.ndim() == 4 && ks == v.shape() && qs[0] == ks[0] && ks[1] > 0 && qs[1] % ks[1] == 0 && qs[3] <= max_d && qs[3] > 0;
        if !shapes || q.device() != k.device() || q.device() != v.device() || k.dtype() != v.dtype() || !scale.is_finite() {
            return Err(invalid(format!("kv_attention: q {qs:?}, k {ks:?}, v {:?}: need [B, H, Tq, D] and two equal [B, Hkv, rows, E], H % Hkv == 0, 0 < D <= {max_d}", v.shape())));
        }
        let d = qs[3];
        let (want_dt, want_e) = match quant {
            Some(qz) => {
                qz.check(d).map_err(|e| invalid(format!("kv_attention: {e}")))?;
                (Dtype::U32, qz.row_words(d, q.dtype()))
            }
            None => (if store::kv_dtype_ok(q.dtype(), k.dtype()) { k.dtype() } else { q.dtype() }, d),
        };
        if k.dtype() != want_dt || ks[3] != want_e {
            return Err(invalid(format!("kv_attention: stores {:?} {ks:?} must be {want_dt:?} rows of {want_e}", k.dtype())));
        }
        let tq = qs[2];
        let last = (offset as usize).checked_add(tq).filter(|&e| e >= 1 && u32::try_from(e).is_ok()).ok_or_else(|| invalid(format!("kv_attention: offset {offset} + Tq {tq} must be in 1..2^32")))?;
        let (s, w, r) = (layout.sinks as usize, layout.window as usize, layout.ring as usize);
        if (r > 0 && (w == 0 || r < w)) || (s > 0 && w == 0) {
            return Err(invalid(format!("kv_attention: layout {layout:?} needs a window, and a ring of at least the window")));
        }
        // every row reads the store after all Tq writes: the last write must not have evicted
        // a key the first row sees, so R >= W + Tq - 1 (FP_CONTRACT "Physical layout")
        if r > 0 && r + 1 < w + tq {
            return Err(invalid(format!("kv_attention: a ring of {r} rows cannot serve {tq} query rows with window {w}: need ring >= window + Tq - 1")));
        }
        let rows_needed = if r == 0 { last } else { last.min(s + r) };
        if ks[2] < rows_needed {
            return Err(invalid(format!("kv_attention: stores hold {} rows; positions up to {} need {rows_needed}", ks[2], last - 1)));
        }
        u32_of(ks[0] * ks[1] * ks[2] * ks[3], "kv store elements")?;
        u32_of(qs[0] * qs[1] * tq, "attention rows")?;
        let ins = vec![q.try_contiguous()?, k.try_contiguous()?, v.try_contiguous()?];
        Array::op(Prim::KvAttention { scale_bits: scale.to_bits(), offset, layout, quant, flash }, q.dtype(), qs.to_vec(), q.device(), ins)
    }

    /// [`Array::try_kv_attention`] from precomputed rounded dot products (the multi-row
    /// schedule): `dots` [B, Hkv, G·Tq, nu] holds `R(dot_chain_d(q, k_j))` for query head
    /// `hk·G + g` and query row i at row `g·Tq + i`, key position j at column j (j < sinks) or
    /// `j - shift`; `values` [B, Hkv, nu, D] the (dequantised) values at the same columns.
    /// Output [B, Hkv·G, Tq, D]. `layout` must have no ring (the columns are a gathered range).
    pub fn try_kv_attention_dots(dots: &Array, values: &Array, scale: f32, offset: u32, tq: usize, layout: KvLayout, shift: u32) -> Result<Array> {
        dots.require_float("kv_attention_dots")?;
        let (ds, vs) = (dots.shape(), values.shape());
        let ok = dots.ndim() == 4
            && values.ndim() == 4
            && dots.dtype() == values.dtype()
            && dots.device() == values.device()
            && ds[0] == vs[0]
            && ds[1] == vs[1]
            && ds[3] == vs[2]
            && tq > 0
            && ds[2] % tq == 0
            && vs[3] > 0
            && vs[3] <= 512
            && layout.ring == 0
            && scale.is_finite();
        if !ok {
            return Err(invalid(format!("kv_attention_dots: dots {ds:?}, values {vs:?}, Tq {tq}, layout {layout:?}")));
        }
        let last = (offset as usize).checked_add(tq - 1).filter(|&e| u32::try_from(e + 1).is_ok()).ok_or_else(|| invalid(format!("kv_attention_dots: offset {offset} + Tq {tq} beyond 2^32")))?;
        // every visible column exists: window positions (non-decreasing starts) are >= shift
        let (s, sh) = (layout.sinks as usize, shift as usize);
        let first = layout.visible(offset as usize);
        let max_col = if last < s { last } else { last.checked_sub(sh).unwrap_or(usize::MAX) };
        if max_col >= ds[3] || (first.n > first.s_vis && first.w0 < sh) {
            return Err(invalid(format!("kv_attention_dots: {} columns cannot hold positions up to {last} with shift {shift}", ds[3])));
        }
        u32_of(ds.iter().product(), "dot products")?;
        let tq32 = u32_of(tq, "query rows")?;
        let (dots, values) = (dots.try_contiguous()?, values.try_contiguous()?);
        let pm = Array::op(Prim::KvSoftmaxDots { scale_bits: scale.to_bits(), offset, layout, shift, tq: tq32 }, dots.dtype(), ds.to_vec(), dots.device(), vec![dots.clone()])?;
        let om = pm.try_matmul(&values)?;
        let o = Array::op(Prim::KvPvFix { offset, layout, shift, tq: tq32 }, om.dtype(), om.shape().to_vec(), om.device(), vec![om, pm, values])?;
        o.try_reshape(&[ds[0], ds[1] * (ds[2] / tq), tq, vs[3]])
    }
}

/// The window of `st` that view `a` addresses, as stored bits.
fn bits_of(st: &Storage, a: &Array) -> Result<Win<u32>> {
    let (lo, hi) = span(a.shape(), a.strides(), a.offset());
    Ok(Win::new(st.read_bits_range(a.dtype(), lo, hi)?, lo))
}

/// CPU stream of the KV-cache prims (the spec, executed directly): stored bits of the output.
pub(crate) fn run_cpu(prim: Prim, node: &Array, inputs: &[Array], ins: &[Arc<Storage>]) -> Result<Vec<u32>> {
    let odt = node.dtype();
    match prim {
        Prim::KvQuantize(qz) => {
            let x = &inputs[0];
            let xb = bits_of(&ins[0], x)?;
            let d = x.shape()[x.ndim() - 1];
            let rows = x.size() / d;
            let out = crate::moe::par_map(rows, |r| {
                let row: Vec<f32> = (0..d).map(|c| x.dtype().load(xb[x.offset() + r * d + c])).collect();
                reference::kvcache::quantize_row(&row, qz, x.dtype())
            })?;
            Ok(out.into_iter().flatten().collect())
        }
        Prim::KvDequantize(qz) => {
            let st = &inputs[0];
            let sb = bits_of(&ins[0], st)?;
            let s = st.shape();
            let (w, d) = (s[3], node.shape()[3]);
            let hs = crate::layout::kv_head_stride(s, st.strides()).ok_or_else(|| Error::Internal("KV store is not head-strided".into()))?;
            let out = crate::moe::par_map(s[0] * s[1] * s[2], |r| {
                let (hd, j) = (r / s[2], r % s[2]);
                let base = st.offset() + hd * hs + j * w;
                let row: Vec<u32> = (0..w).map(|c| sb[base + c]).collect();
                reference::kvcache::dequantize_row(&row, qz, d, odt).into_iter().map(|x| odt.store(x)).collect::<Vec<u32>>()
            })?;
            Ok(out.into_iter().flatten().collect())
        }
        Prim::KvAttention { scale_bits, offset, layout, quant, flash } => {
            let (q, k, v) = (&inputs[0], &inputs[1], &inputs[2]);
            let qs = q.shape();
            let (b, h, tq, d) = (qs[0], qs[1], qs[2], qs[3]);
            let (hkv, rows, e) = (k.shape()[1], k.shape()[2], k.shape()[3]);
            let qb = bits_of(&ins[0], q)?;
            let qv: Vec<f32> = (0..q.size()).map(|i| odt.load(qb[q.offset() + i])).collect();
            // every stored row of every KV head as loaded / dequantised values
            let load = |a: &Array, st: &Storage| -> Result<Vec<Vec<f32>>> {
                let ab = bits_of(st, a)?;
                crate::moe::par_map(b * hkv, |hd| {
                    let base = a.offset() + hd * rows * e;
                    match quant {
                        Some(qz) => (0..rows)
                            .flat_map(|j| {
                                let row: Vec<u32> = (0..e).map(|c| ab[base + j * e + c]).collect();
                                reference::kvcache::dequantize_row(&row, qz, d, odt)
                            })
                            .collect(),
                        None => (0..rows * d).map(|x| a.dtype().load(ab[base + x])).collect(),
                    }
                })
            };
            let (kh, vh) = (load(k, &ins[1])?, load(v, &ins[2])?);
            let spec = reference::kvcache::Spec { d, scale_t: odt.load(odt.store(f32::from_bits(scale_bits))), layout, dt: odt };
            let out = crate::moe::par_map(b * h * tq, |row| {
                let (i, hh, bb) = (row % tq, (row / tq) % h, row / (tq * h));
                let hd = bb * hkv + hh / (h / hkv);
                let (kr, vr) = (&kh[hd], &vh[hd]);
                let at = |j: usize| layout.row(j) * d;
                let (qr, kj, vj) = (&qv[row * d..(row + 1) * d], |j| &kr[at(j)..at(j) + d], |j| &vr[at(j)..at(j) + d]);
                let row = if flash { reference::kvcache::flash_row } else { reference::kvcache::attention_row };
                let o = row(&spec, qr, kj, vj, offset as usize + i);
                o.into_iter().map(|x| odt.store(x)).collect::<Vec<u32>>()
            })?;
            Ok(out.into_iter().flatten().collect())
        }
        Prim::KvSoftmaxDots { scale_bits, offset, layout, shift, tq } => {
            let dm = &inputs[0];
            let ds = dm.shape();
            let (tq, nu) = (tq as usize, ds[3]);
            let db = bits_of(&ins[0], dm)?;
            let col = |j: usize| if j < layout.sinks as usize { j } else { j - shift as usize };
            let scale_t = odt.load(odt.store(f32::from_bits(scale_bits)));
            let out = crate::moe::par_map(ds[0] * ds[1] * ds[2], |r| {
                let p = offset as usize + r % tq;
                let base = dm.offset() + r * nu;
                let probs = reference::kvcache::probabilities_from_dots(odt, scale_t, layout, |j| odt.load(db[base + col(j)]), p);
                let mut row = vec![odt.store(0.0); nu];
                for (j, pr) in probs {
                    row[col(j)] = odt.store(pr);
                }
                row
            })?;
            Ok(out.into_iter().flatten().collect())
        }
        Prim::KvPvFix { offset, layout, shift, tq } => {
            let (om, pm, vals) = (&inputs[0], &inputs[1], &inputs[2]);
            let (os, nu) = (om.shape(), pm.shape()[3]);
            let (tq, d) = (tq as usize, os[3]);
            let g = os[2] / tq;
            let (ob, pb, vb) = (bits_of(&ins[0], om)?, bits_of(&ins[1], pm)?, bits_of(&ins[2], vals)?);
            let col = |j: usize| if j < layout.sinks as usize { j } else { j - shift as usize };
            let out = crate::moe::par_map(os[0] * os[1] * os[2], |r| {
                let (i, hd) = (r % tq, r / (tq * g));
                let vis = layout.visible(offset as usize + i);
                (0..d)
                    .map(|dd| {
                        let o = ob[om.offset() + r * d + dd];
                        let x = odt.load(o);
                        if x != 0.0 && !x.is_nan() {
                            return o;
                        }
                        let pr = |l: usize| odt.load(pb[pm.offset() + r * nu + col(vis.pos(l))]);
                        let v = |l: usize| odt.load(vb[vals.offset() + (hd * nu + col(vis.pos(l))) * d + dd]);
                        odt.store(reference::linalg::dot_chain(vis.n, pr, v))
                    })
                    .collect::<Vec<u32>>()
            })?;
            Ok(out.into_iter().flatten().collect())
        }
        p => Err(Error::Internal(format!("{p:?} is not a KV-cache prim"))),
    }
}
