use super::{Quantization, Weights};
use crate::{Array, Device, Error, GgufWeight, Result};

/// `y = x @ W^T (+ b)`: dense `W` [out, in], MLX-quantised, or GGUF block-quantised.
#[derive(Clone)]
pub enum Linear {
    Dense { w: Array, bias: Option<Array> },
    Quantized { wq: Array, scales: Array, biases: Array, group: usize, bits: u32, bias: Option<Array> },
    Gguf { w: GgufWeight, bias: Option<Array> },
}

impl Linear {
    /// `{name}.weight` (+ `{name}.scales`/`{name}.biases` if quantised, `{name}.bias` if any).
    /// A quantised layer must match its configured (group, bits) exactly.
    pub fn load(w: &Weights, name: &str, quant: Option<&Quantization>) -> Result<Linear> {
        let bias = if w.contains(&format!("{name}.bias")) { Some(w.get(&format!("{name}.bias"))?) } else { None };
        if let Some(gw) = w.gguf(&format!("{name}.weight")) {
            if gw.shape().len() != 2 {
                return Err(Error::Format(format!("{name}: GGUF weight of shape {:?}", gw.shape())));
            }
            return Ok(Linear::Gguf { w: gw.clone(), bias });
        }
        let weight = w.get(&format!("{name}.weight"))?;
        if !w.contains(&format!("{name}.scales")) {
            return Ok(Linear::Dense { w: weight, bias });
        }
        let q = quant.ok_or_else(|| Error::Format(format!("{name} is quantised but config.json has no quantization")))?;
        let (group, bits) = q.for_module(name).ok_or_else(|| Error::Format(format!("{name} is quantised but configured unquantised")))?;
        let (scales, biases) = (w.get(&format!("{name}.scales"))?, w.get(&format!("{name}.biases"))?);
        // the packed width must agree: words = K * bits / 32 with K = groups * group
        let k = scales.shape().get(1).copied().unwrap_or(0).checked_mul(group).ok_or_else(|| Error::Format(format!("{name}: size overflow")))?;
        let words = weight.shape().get(1).copied().unwrap_or(0);
        reference::quant::check(k, group, bits).map_err(|m| Error::Format(format!("{name}: {m}")))?;
        if words != reference::quant::words_per_row(k, bits) {
            return Err(Error::Format(format!("{name}: {words} packed words per row, but group {group} / {bits} bits needs {}", reference::quant::words_per_row(k, bits))));
        }
        Ok(Linear::Quantized { wq: weight, scales, biases, group, bits, bias })
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        self.forward_with(x, crate::MatmulImpl::Exact)
    }

    /// As [`Linear::forward`], selecting [`crate::MatmulImpl::Exact`] or [`crate::MatmulImpl::SplitK`]
    /// for dense weights (`docs/FP_CONTRACT_DENSE_SPLIT_K.md`).
    pub fn forward_with(&self, x: &Array, mm: crate::MatmulImpl) -> Result<Array> {
        let (y, bias) = match self {
            Linear::Dense { w, bias } => {
                let y = if x.dtype() == crate::Dtype::F32 && matches!(w.dtype(), crate::Dtype::F16 | crate::Dtype::BF16) {
                    mm.matmul_f32(&x.try_astype(w.dtype())?, &w.try_t()?)?
                } else {
                    mm.matmul(x, &w.try_t()?)?
                };
                (y, bias)
            }
            Linear::Quantized { wq, scales, biases, group, bits, bias } => (x.try_quantized_matmul(wq, scales, biases, *group, *bits)?, bias),
            Linear::Gguf { w, bias } => (mm.gguf_matmul(x, w)?, bias),
        };
        match bias {
            Some(b) if b.dtype() != y.dtype() => y.try_binary(&b.try_astype(y.dtype())?, crate::BinaryOp::Add),
            Some(b) => y.try_binary(b, crate::BinaryOp::Add),
            None => Ok(y),
        }
    }

    /// One layer computing all of `parts` (same input): their weight rows stacked, outputs
    /// concatenated along the last axis. Every output keeps its own FMA chain, so this is
    /// bit-identical to running the parts separately; it only makes fewer, larger
    /// dispatches. `None` if the parts differ in kind, dtype, quantisation or bias presence.
    /// The stacked weights are evaluated (materialised) here.
    /// Whether `self` and `other` can be concatenated along output rows by [`Linear::fuse`] without
    /// changing any bit of output. Zero allocations.
    pub(crate) fn can_fuse(&self, other: &Linear) -> bool {
        let same_bias = |a: &Option<Array>, b: &Option<Array>| match (a, b) {
            (None, None) => true,
            (Some(x), Some(y)) => x.dtype() == y.dtype() && x.device() == y.device() && x.ndim() == 1 && y.ndim() == 1,
            _ => false,
        };
        match (self, other) {
            (Linear::Gguf { w, bias }, Linear::Gguf { w: w2, bias: b2 }) => {
                w.shape().len() == 2
                    && w2.shape().len() == 2
                    && w2.format() == w.format()
                    && w2.cols() == w.cols()
                    && w2.device() == w.device()
                    && same_bias(b2, bias)
            }
            (Linear::Dense { w, bias }, Linear::Dense { w: w2, bias: b2 }) => {
                w2.dtype() == w.dtype() && w2.device() == w.device() && w2.shape()[1..] == w.shape()[1..] && same_bias(b2, bias)
            }
            (
                Linear::Quantized { wq, scales, group, bits, bias, .. },
                Linear::Quantized { wq: q2, scales: s2, biases: b2, group: g2, bits: n2, bias: bias2 },
            ) => {
                g2 == group
                    && n2 == bits
                    && q2.device() == wq.device()
                    && s2.dtype() == scales.dtype()
                    && b2.dtype() == scales.dtype()
                    && s2.device() == wq.device()
                    && b2.device() == wq.device()
                    && q2.shape()[1..] == wq.shape()[1..]
                    && same_bias(bias2, bias)
            }
            _ => false,
        }
    }

    pub fn fuse(parts: &[&Linear]) -> Result<Option<Linear>> {
        // biases must be all absent or all of one dtype and device to be concatenated
        let same_bias = |a: &Option<Array>, b: &Option<Array>| match (a, b) {
            (None, None) => true,
            (Some(x), Some(y)) => x.dtype() == y.dtype() && x.device() == y.device() && x.ndim() == 1 && y.ndim() == 1,
            _ => false,
        };
        let cat = |xs: Vec<&Array>| Array::try_concatenate(&xs, 0);
        let fused = match parts {
            [] => return Ok(None),
            [Linear::Gguf { w, bias }, ..] => {
                if w.shape().len() != 2 {
                    return Ok(None);
                }
                let (mut q, mut m, mut bs, mut total_n) = (vec![], vec![], vec![], 0usize);
                for p in parts {
                    match p {
                        Linear::Gguf { w: w2, bias: b2 }
                            if w2.format() == w.format()
                                && w2.shape().len() == 2
                                && w2.cols() == w.cols()
                                && w2.device() == w.device()
                                && same_bias(b2, bias) =>
                        {
                            let (qs, meta) = w2.planes();
                            q.push(qs);
                            m.push(meta);
                            bs.extend(b2.iter());
                            total_n = total_n.checked_add(w2.rows()).ok_or_else(|| Error::Format("fused GGUF rows overflow".into()))?;
                        }
                        _ => return Ok(None),
                    }
                }
                let qcat = cat(q)?;
                let mcat = if w.format().interleaved() { qcat.clone() } else { cat(m)? };
                Linear::Gguf {
                    w: GgufWeight::from_planes(w.format(), vec![total_n, w.cols()], qcat, mcat),
                    bias: if bias.is_some() { Some(cat(bs)?) } else { None },
                }
            }
            [Linear::Dense { w, bias }, ..] => {
                let mut ws = vec![w];
                let mut bs = vec![];
                for p in parts {
                    match p {
                        Linear::Dense { w: w2, bias: b2 }
                            if w2.dtype() == w.dtype()
                                && w2.device() == w.device()
                                && w2.shape()[1..] == w.shape()[1..]
                                && same_bias(b2, bias) =>
                        {
                            ws.push(w2);
                            bs.extend(b2.iter());
                        }
                        _ => return Ok(None),
                    }
                }
                ws.remove(0);
                Linear::Dense { w: cat(ws)?, bias: if bias.is_some() { Some(cat(bs)?) } else { None } }
            }
            [Linear::Quantized { wq, scales, group, bits, bias, .. }, ..] => {
                let (mut q, mut s, mut b, mut bb) = (vec![], vec![], vec![], vec![]);
                for p in parts {
                    match p {
                        Linear::Quantized { wq: q2, scales: s2, biases: b2, group: g2, bits: n2, bias: bias2 }
                            if g2 == group
                                && n2 == bits
                                && q2.device() == wq.device()
                                && s2.dtype() == scales.dtype()
                                && b2.dtype() == scales.dtype()
                                && s2.device() == wq.device()
                                && b2.device() == wq.device()
                                && q2.shape()[1..] == wq.shape()[1..]
                                && same_bias(bias2, bias) =>
                        {
                            q.push(q2);
                            s.push(s2);
                            b.push(b2);
                            bb.extend(bias2.iter());
                        }
                        _ => return Ok(None),
                    }
                }
                Linear::Quantized { wq: cat(q)?, scales: cat(s)?, biases: cat(b)?, group: *group, bits: *bits, bias: if bias.is_some() { Some(cat(bb)?) } else { None } }
            }
        };
        match &fused {
            Linear::Dense { w, bias } => crate::eval(&[w].into_iter().chain(bias.iter()).collect::<Vec<_>>())?,
            Linear::Quantized { wq, scales, biases, bias, .. } => crate::eval(&[wq, scales, biases].into_iter().chain(bias.iter()).collect::<Vec<_>>())?,
            Linear::Gguf { w, bias } => {
                crate::eval(&w.distinct_planes().into_iter().chain(bias.iter()).collect::<Vec<_>>())?;
            }
        }
        Ok(Some(fused))
    }

    /// Input features.
    pub fn in_features(&self) -> usize {
        match self {
            Linear::Dense { w, .. } => w.shape().get(1).copied().unwrap_or(0),
            Linear::Quantized { scales, group, .. } => scales.shape().get(1).copied().unwrap_or(0) * group,
            Linear::Gguf { w, .. } => w.cols(),
        }
    }

    /// Output features.
    pub fn out_features(&self) -> usize {
        match self {
            Linear::Dense { w, .. } => w.shape()[0],
            Linear::Quantized { wq, .. } => wq.shape()[0],
            Linear::Gguf { w, .. } => w.rows(),
        }
    }

    /// Zero-copy output-row slice `start..end` (`[end - start, in_features]`), preserving 0-ULP
    /// bit-identity with slicing `self.forward_with(x, mm)` along the last axis.
    pub fn try_slice_rows(&self, start: usize, end: usize) -> Result<Linear> {
        if start >= end || end > self.out_features() {
            return Err(Error::InvalidArgument(format!(
                "Linear::try_slice_rows {start}..{end} out of range for out_features {}",
                self.out_features()
            )));
        }
        let bias = self.bias_ref().map(|b| b.try_slice(0, start, end)).transpose()?;
        let align4 = |a: Array| -> Result<Array> {
            if (a.offset() * a.dtype().size()).is_multiple_of(4) {
                Ok(a)
            } else {
                Array::op(crate::array::Prim::Copy, a.dtype(), a.shape().to_vec(), a.device(), vec![a])
            }
        };
        match self {
            Linear::Dense { w, .. } => Ok(Linear::Dense { w: w.try_slice(0, start, end)?, bias }),
            Linear::Quantized { wq, scales, biases, group, bits, .. } => Ok(Linear::Quantized {
                wq: wq.try_slice(0, start, end)?,
                scales: align4(scales.try_slice(0, start, end)?)?,
                biases: align4(biases.try_slice(0, start, end)?)?,
                group: *group,
                bits: *bits,
                bias,
            }),
            Linear::Gguf { w, .. } => Ok(Linear::Gguf { w: w.try_slice_rows(start, end)?, bias }),
        }
    }

    fn bias_ref(&self) -> Option<&Array> {
        match self {
            Linear::Dense { bias, .. } | Linear::Quantized { bias, .. } | Linear::Gguf { bias, .. } => bias.as_ref(),
        }
    }
}

/// Token embedding table (dense or quantised); can serve as a tied output projection.
/// Second field (`f32_out`): when true (`--f32-residual`), widens `F16`/`BF16` gathered rows to `F32`.
pub struct Embedding(pub(crate) Linear, pub(crate) bool);

impl Embedding {
    /// The table as a layer (also the tied output projection).
    pub fn linear(&self) -> &Linear {
        &self.0
    }

    /// Rows for `tokens` (all must be < vocab size), shape [T, D].
    pub fn forward(&self, tokens: &[u32], device: Device) -> Result<Array> {
        let v = self.0.out_features();
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= v) {
            return Err(Error::InvalidArgument(format!("token id {t} >= vocabulary size {v}")));
        }
        let idx = Array::from_indices(tokens, &[tokens.len()], device)?;
        match &self.0 {
            Linear::Dense { w, .. } => {
                let rows = w.try_take_rows(&idx)?;
                if self.1 && rows.dtype() != crate::Dtype::F32 { rows.try_astype(crate::Dtype::F32) } else { Ok(rows) }
            }
            Linear::Quantized { wq, scales, biases, group, bits, .. } => {
                let rows = Array::try_dequantize(&wq.try_take_rows(&idx)?, &scales.try_take_rows(&idx)?, &biases.try_take_rows(&idx)?, *group, *bits)?;
                if self.1 && rows.dtype() != crate::Dtype::F32 { rows.try_astype(crate::Dtype::F32) } else { Ok(rows) }
            }
            // GGUF tables: gather the quantised rows, dequantise to f32 (the activation dtype
            // of GGUF models with a quantised embedding, as in the GGUF reference)
            Linear::Gguf { w, .. } => w.try_take_rows(&idx)?.try_dequantize(crate::Dtype::F32),
        }
    }
}

pub struct RmsNorm {
    pub weight: Array,
    pub eps: f32,
    /// Zero-centred stored weight (`w_raw`, where `weight = f32(w_raw) + 1.0`), when loaded from
    /// a zero-centred checkpoint (Hugging Face Qwen3.5).
    pub(crate) zc_raw: Option<Array>,
}

impl RmsNorm {
    /// `rms_norm(x, w)`; with an f32 weight on a narrower `x` (Qwen3.5's zero-centred norms,
    /// `w = 1 + stored`), the norm runs in f32 and rounds once: `R(rms_norm(f32(x), w))`.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        if self.weight.dtype() == crate::Dtype::F32 && x.dtype() != crate::Dtype::F32 {
            return x.try_astype(crate::Dtype::F32)?.try_rms_norm(&self.weight, self.eps)?.try_astype(x.dtype());
        }
        x.try_rms_norm(&self.weight, self.eps)
    }
}

pub struct Attention {
    /// q, k and v projections, stacked into one layer when possible (see [`Linear::fuse`]).
    pub qkv: Projections,
    pub o: Linear,
    /// Qwen3: RMSNorm over head_dim of q and k, before RoPE.
    pub q_norm: Option<RmsNorm>,
    pub k_norm: Option<RmsNorm>,
    /// Qwen3.5: `q_proj` yields [query | gate] per head, and the attention output is
    /// multiplied by `sigmoid(gate)` before `o_proj`.
    pub output_gate: bool,
}

/// A decoder layer's token mixer: softmax attention or Gated DeltaNet.
pub enum Mixer {
    Attention(Attention),
    Linear(Box<crate::linear::GatedDeltaNet>),
}

pub struct Mlp {
    /// gate and up projections, stacked when possible.
    pub gate_up: Projections,
    pub down: Linear,
}

/// Several projections of one input: one stacked layer (outputs split as views), grouped
/// subsets (for mixed-quant GGUFs where e.g. Q/K share Q4_K and V is Q6_K), or separate layers.
/// All three give 0-ULP identical bits.
pub enum Projections {
    Fused { layer: Linear, sizes: Vec<usize> },
    Grouped { groups: Vec<(Linear, Vec<(usize, usize)>)>, count: usize },
    Separate(Vec<Linear>),
}

impl Projections {
    pub fn new(parts: Vec<Linear>) -> Result<Projections> {
        let refs: Vec<&Linear> = parts.iter().collect();
        if let Some(layer) = Linear::fuse(&refs)? {
            return Ok(Projections::Fused {
                layer,
                sizes: parts.iter().map(Linear::out_features).collect(),
            });
        }
        // For mixed-quant GGUFs with >= 3 projections (e.g. GDN in_proj_{qkv,z,b,a}, Inkling2
        // q_rel_sink_gate, mixed Q/K/V), greedily group compatible GGUF parts into fused stacks.
        if parts.len() >= 3 && parts.iter().all(|p| matches!(p, Linear::Gguf { .. })) {
            let n = parts.len();
            let mut used = vec![false; n];
            let mut groups: Vec<(Linear, Vec<(usize, usize)>)> = Vec::new();
            let mut any_merged = false;
            for i in 0..n {
                if used[i] {
                    continue;
                }
                used[i] = true;
                let mut idxs = vec![i];
                for j in (i + 1)..n {
                    if used[j] {
                        continue;
                    }
                    if parts[i].can_fuse(&parts[j]) {
                        used[j] = true;
                        idxs.push(j);
                    }
                }
                if idxs.len() > 1 {
                    let sub_refs: Vec<&Linear> = idxs.iter().map(|&k| &parts[k]).collect();
                    if let Some(fused) = Linear::fuse(&sub_refs)? {
                        let meta = idxs.iter().map(|&k| (k, parts[k].out_features())).collect();
                        groups.push((fused, meta));
                        any_merged = true;
                        continue;
                    }
                }
                for k in idxs {
                    let sz = parts[k].out_features();
                    groups.push((parts[k].clone(), vec![(k, sz)]));
                }
            }
            if any_merged {
                return Ok(Projections::Grouped { groups, count: n });
            }
        }
        Ok(Projections::Separate(parts))
    }

    /// Append one more projection `extra` sharing the same input, fusing it into an existing
    /// compatible `Fused` or `Grouped` stack (e.g. Muse-Glimmer `[Q, K, V, AttnGate]`) without
    /// duplicating weights.
    pub(crate) fn append(self, extra: Linear) -> Result<Projections> {
        let extra_out = extra.out_features();
        match self {
            Projections::Fused { layer, mut sizes } => {
                if layer.can_fuse(&extra)
                    && let Some(merged) = Linear::fuse(&[&layer, &extra])?
                {
                    sizes.push(extra_out);
                    return Ok(Projections::Fused { layer: merged, sizes });
                }
                let n = sizes.len();
                let meta: Vec<(usize, usize)> = sizes.into_iter().enumerate().collect();
                Ok(Projections::Grouped { groups: vec![(layer, meta), (extra, vec![(n, extra_out)])], count: n + 1 })
            }
            Projections::Grouped { mut groups, count } => {
                for (layer, meta) in &mut groups {
                    if layer.can_fuse(&extra)
                        && let Some(merged) = Linear::fuse(&[layer, &extra])?
                    {
                        *layer = merged;
                        meta.push((count, extra_out));
                        return Ok(Projections::Grouped { groups, count: count + 1 });
                    }
                }
                groups.push((extra, vec![(count, extra_out)]));
                Ok(Projections::Grouped { groups, count: count + 1 })
            }
            Projections::Separate(mut parts) => {
                parts.push(extra);
                Projections::new(parts)
            }
        }
    }

    /// Each projection of `x`, in order.
    pub fn forward(&self, x: &Array) -> Result<Vec<Array>> {
        self.forward_with(x, crate::MatmulImpl::Exact)
    }

    pub fn forward_with(&self, x: &Array, mm: crate::MatmulImpl) -> Result<Vec<Array>> {
        self.forward_from(0, x, mm)
    }

    /// Tier T1 fused `[gate; up]` + SwiGLU (`is_geglu = false`) | GeGLU (`is_geglu = true`) for
    /// GPU decode (`ExecMode::Fast`, `rows == 1`, L2-resident `rows in 2..=4`, or `t1_gguf_mm16_act` for `rows in 5..=16`).
    pub(crate) fn try_fast_gguf_act(&self, x: &Array, is_geglu: bool, mm: crate::MatmulImpl) -> Result<Option<Array>> {
        if mm != crate::MatmulImpl::Fast || x.device() != crate::Device::Gpu || x.ndim() < 2 {
            return Ok(None);
        }
        let rows: usize = x.shape()[..x.ndim() - 1].iter().product();
        if !(1..=crate::eval::params::T1_GGUF_ACT_MAX_ROWS).contains(&rows) {
            return Ok(None);
        }
        let Projections::Fused { layer: Linear::Gguf { w, bias: None }, sizes } = self else {
            return Ok(None);
        };
        // For rows in 2..=4, `t1_gguf_qmv_act` dispatches `grid.z = rows`; only fuse when `[2*N, K]`
        // is small enough to stay L2-resident (e.g., shared experts), avoiding weight amplification
        // on large dense MLPs where `t1_gguf_qmv_m4` streams weights once. For `rows in 5..=16`,
        // `t1_gguf_mm16_act` uses `simdgroup_matrix` tiling and reads weights once for all `N`.
        if rows > 1 && rows <= 4 && sizes[0] > 2048 {
            return Ok(None);
        }
        if sizes.len() != 2
            || sizes[0] != sizes[1]
            || !w.cols().is_multiple_of(32)
            || !crate::eval::fast_quant::supports_t1_fused_gguf(w.format())
        {
            return Ok(None);
        }
        x.try_fast_gguf_act(w, is_geglu).map(Some)
    }

    /// Evaluate only projections `first_idx..` without computing earlier stacked rows (`0-ULP`
    /// identical to `self.forward_with(x, mm)?[first_idx..]`).
    pub fn forward_from(&self, first_idx: usize, x: &Array, mm: crate::MatmulImpl) -> Result<Vec<Array>> {
        match self {
            Projections::Separate(ls) => {
                if first_idx >= ls.len() {
                    return Ok(Vec::new());
                }
                ls[first_idx..].iter().map(|l| l.forward_with(x, mm)).collect()
            }
            Projections::Fused { layer, sizes } => {
                if first_idx >= sizes.len() {
                    return Ok(Vec::new());
                }
                let y = if first_idx == 0 {
                    layer.forward_with(x, mm)?
                } else {
                    let row_start: usize = sizes[..first_idx].iter().sum();
                    layer.try_slice_rows(row_start, layer.out_features())?.forward_with(x, mm)?
                };
                let mut out = Vec::with_capacity(sizes.len() - first_idx);
                let mut start = 0;
                for &n in &sizes[first_idx..] {
                    out.push(y.try_slice(-1, start, start + n)?);
                    start += n;
                }
                Ok(out)
            }
            Projections::Grouped { groups, count } => {
                if first_idx >= *count {
                    return Ok(Vec::new());
                }
                let mut slots: Vec<Option<Array>> = vec![None; count - first_idx];
                for (layer, meta) in groups {
                    if meta.iter().all(|&(idx, _)| idx < first_idx) {
                        continue;
                    }
                    let y = layer.forward_with(x, mm)?;
                    let mut start = 0usize;
                    for &(idx, sz) in meta {
                        if idx >= first_idx {
                            slots[idx - first_idx] = Some(y.try_slice(-1, start, start + sz)?);
                        }
                        start += sz;
                    }
                }
                slots
                    .into_iter()
                    .map(|o| o.ok_or_else(|| Error::Internal("grouped projection missing output slot".into())))
                    .collect()
            }
        }
    }
}

impl Mlp {
    /// `down(silu(gate(x)) * up(x))`; SiLU and the product in f32 (x / (1 + exp(-x))),
    /// rounded once to the activation dtype: one fused kernel (`Array::swiglu`).
    pub fn forward(&self, x: &Array) -> Result<Array> {
        self.forward_with(x, crate::MatmulImpl::Exact)
    }

    pub fn forward_with(&self, x: &Array, mm: crate::MatmulImpl) -> Result<Array> {
        self.forward_down_with(x, mm, mm)
    }

    /// [`Mlp::forward_with`] with the down projection under `mm_down` (gate and up under `mm`).
    pub fn forward_down_with(&self, x: &Array, mm: crate::MatmulImpl, mm_down: crate::MatmulImpl) -> Result<Array> {
        if let Some(act) = self.gate_up.try_fast_gguf_act(x, false, mm)? {
            return self.down.forward_with(&act, mm_down);
        }
        let gu = self.gate_up.forward_with(x, mm)?;
        let [g, u] = gu.as_slice() else { return Err(Error::Internal("gate_up yields two outputs".into())) };
        self.down.forward_with(&Array::try_swiglu(g, u)?, mm_down)
    }
}

/// A block's feed-forward layer: the dense MLP, or a sparse mixture of experts.
pub enum FeedForward {
    Dense(Mlp),
    Moe(Box<crate::moe::SparseMoe>),
}

impl FeedForward {
    pub fn forward(&self, x: &Array) -> Result<Array> {
        self.forward_with(x, crate::MatmulImpl::Exact)
    }

    pub fn forward_with(&self, x: &Array, mm: crate::MatmulImpl) -> Result<Array> {
        match self {
            FeedForward::Dense(m) => m.forward_with(x, mm),
            FeedForward::Moe(m) => m.forward_with(x, mm),
        }
    }

    /// [`FeedForward::forward_with`] with every down projection (the dense MLP's, the routed experts'
    /// and the shared expert's) under `mm_down`.
    pub fn forward_down_with(&self, x: &Array, mm: crate::MatmulImpl, mm_down: crate::MatmulImpl) -> Result<Array> {
        match self {
            FeedForward::Dense(m) => m.forward_down_with(x, mm, mm_down),
            FeedForward::Moe(m) => m.forward_down_with(x, mm, mm_down),
        }
    }
}

pub struct Block {
    pub mixer: Mixer,
    pub mlp: FeedForward,
    pub input_norm: RmsNorm,
    pub post_attn_norm: RmsNorm,
}

impl Block {
    /// The softmax attention of a full-attention layer.
    pub fn attn(&self) -> Option<&Attention> {
        if let Mixer::Attention(a) = &self.mixer { Some(a) } else { None }
    }
    pub fn attn_mut(&mut self) -> Option<&mut Attention> {
        if let Mixer::Attention(a) = &mut self.mixer { Some(a) } else { None }
    }
    /// The Gated DeltaNet of a linear-attention layer.
    pub fn linear(&self) -> Option<&crate::linear::GatedDeltaNet> {
        if let Mixer::Linear(l) = &self.mixer { Some(l) } else { None }
    }
    pub fn linear_mut(&mut self) -> Option<&mut crate::linear::GatedDeltaNet> {
        if let Mixer::Linear(l) = &mut self.mixer { Some(l) } else { None }
    }
}
