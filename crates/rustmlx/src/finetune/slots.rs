//! Trainable parameter slots, model validation, and derived runtime weight updates for
//! [`super::FullTrainer`] (docs/FP_CONTRACT_FULL_FINETUNE.md).

use crate::nn::{FeedForward, Linear, LlamaModel, Mixer, Projections, RmsNorm};
use crate::{Array, AttnImpl, BinaryOp, Dtype, Error, Result};

/// Storage weight plus any load-time f32 derived tensors evaluated together before commit.
pub(super) struct PreparedSlot {
    pub(super) raw: Array,
    pub(super) derived: Vec<Array>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Slot {
    EmbedW,
    InputNorm(usize),
    // Softmax attention (`Mixer::Attention`)
    QkvFusedW(usize),
    QkvFusedB(usize),
    QkvPartW(usize, usize),
    QkvPartB(usize, usize),
    QNorm(usize),
    KNorm(usize),
    OW(usize),
    OB(usize),
    // Linear attention (`Mixer::Linear(GatedDeltaNet)`)
    LinProjFusedW(usize),
    LinProjFusedB(usize),
    LinProjPartW(usize, usize),
    LinProjPartB(usize, usize),
    LinConvW(usize),
    LinDtBias(usize),
    LinALog(usize),
    LinNorm(usize),
    LinOutW(usize),
    LinOutB(usize),
    // Post-mixer norm + dense MLP
    PostAttnNorm(usize),
    GateUpFusedW(usize),
    GateUpFusedB(usize),
    GateUpPartW(usize, usize),
    GateUpPartB(usize, usize),
    DownW(usize),
    DownB(usize),
    FinalNorm,
    LmHeadW,
    LmHeadB,
}

fn to_master_grad(g: Array, target_dtype: Dtype) -> Result<Array> {
    if g.dtype() == target_dtype {
        if target_dtype == Dtype::F32 { Ok(g) } else { g.try_astype(Dtype::F32) }
    } else {
        g.try_astype(target_dtype)?.try_astype(Dtype::F32)
    }
}

impl Slot {
    fn dense_w<'a>(l: &'a Linear, what: &str) -> Result<&'a Array> {
        match l {
            Linear::Dense { w, .. } => Ok(w),
            _ => Err(Error::Unsupported(format!("full fine-tuning requires dense weights ({what} is quantised or GGUF)"))),
        }
    }

    fn dense_w_mut<'a>(l: &'a mut Linear, what: &str) -> Result<&'a mut Array> {
        match l {
            Linear::Dense { w, .. } => Ok(w),
            _ => Err(Error::Unsupported(format!("full fine-tuning requires dense weights ({what} is quantised or GGUF)"))),
        }
    }

    fn dense_b<'a>(l: &'a Linear, what: &str) -> Result<&'a Array> {
        match l {
            Linear::Dense { bias: Some(b), .. } => Ok(b),
            Linear::Dense { bias: None, .. } => Err(Error::InvalidArgument(format!("{what} has no bias"))),
            _ => Err(Error::Unsupported(format!("full fine-tuning requires dense weights ({what} is quantised or GGUF)"))),
        }
    }

    fn dense_b_mut<'a>(l: &'a mut Linear, what: &str) -> Result<&'a mut Array> {
        match l {
            Linear::Dense { bias: Some(b), .. } => Ok(b),
            Linear::Dense { bias: None, .. } => Err(Error::InvalidArgument(format!("{what} has no bias"))),
            _ => Err(Error::Unsupported(format!("full fine-tuning requires dense weights ({what} is quantised or GGUF)"))),
        }
    }

    fn norm_ref(self, m: &LlamaModel) -> Result<Option<&RmsNorm>> {
        let layer = |i: usize| m.layers.get(i).ok_or_else(|| Error::InvalidArgument(format!("layer {i} out of range")));
        let attn = |i: usize| layer(i)?.attn().ok_or_else(|| Error::Unsupported(format!("layer {i} is not softmax attention")));
        Ok(match self {
            Slot::InputNorm(i) => Some(&layer(i)?.input_norm),
            Slot::QNorm(i) => Some(attn(i)?.q_norm.as_ref().ok_or_else(|| Error::InvalidArgument(format!("layer {i} has no q_norm")))?),
            Slot::KNorm(i) => Some(attn(i)?.k_norm.as_ref().ok_or_else(|| Error::InvalidArgument(format!("layer {i} has no k_norm")))?),
            Slot::PostAttnNorm(i) => Some(&layer(i)?.post_attn_norm),
            Slot::FinalNorm => Some(&m.norm),
            _ => None,
        })
    }

    fn norm_mut(self, m: &mut LlamaModel) -> Result<Option<&mut RmsNorm>> {
        Ok(match self {
            Slot::InputNorm(i) => Some(&mut m.layers.get_mut(i).ok_or_else(|| Error::InvalidArgument(format!("layer {i} out of range")))?.input_norm),
            Slot::QNorm(i) => Some(
                m.layers
                    .get_mut(i)
                    .and_then(|b| b.attn_mut())
                    .and_then(|a| a.q_norm.as_mut())
                    .ok_or_else(|| Error::InvalidArgument(format!("layer {i} has no q_norm")))?,
            ),
            Slot::KNorm(i) => Some(
                m.layers
                    .get_mut(i)
                    .and_then(|b| b.attn_mut())
                    .and_then(|a| a.k_norm.as_mut())
                    .ok_or_else(|| Error::InvalidArgument(format!("layer {i} has no k_norm")))?,
            ),
            Slot::PostAttnNorm(i) => Some(&mut m.layers.get_mut(i).ok_or_else(|| Error::InvalidArgument(format!("layer {i} out of range")))?.post_attn_norm),
            Slot::FinalNorm => Some(&mut m.norm),
            _ => None,
        })
    }

    /// Stored checkpoint-representation weight (`w_raw` of dtype `dt`).
    pub(super) fn raw(self, m: &LlamaModel) -> Result<&Array> {
        if let Some(n) = self.norm_ref(m)? {
            return Ok(n.zc_raw.as_ref().unwrap_or(&n.weight));
        }
        let layer = |i: usize| m.layers.get(i).ok_or_else(|| Error::InvalidArgument(format!("layer {i} out of range")));
        let attn = |i: usize| layer(i)?.attn().ok_or_else(|| Error::Unsupported(format!("layer {i} is not softmax attention")));
        let lin = |i: usize| layer(i)?.linear().ok_or_else(|| Error::Unsupported(format!("layer {i} is not linear attention")));
        let mlp = |i: usize| match &layer(i)?.mlp {
            FeedForward::Dense(d) => Ok(d),
            FeedForward::Moe(_) => Err(Error::Unsupported(format!("layer {i} is MoE"))),
        };
        match self {
            Slot::EmbedW => Self::dense_w(&m.embed.0, "embed_tokens"),
            Slot::QkvFusedW(i) => match &attn(i)?.qkv {
                Projections::Fused { layer, .. } => Self::dense_w(layer, "qkv"),
                Projections::Separate(_) => Err(Error::InvalidArgument(format!("layer {i} qkv is not fused"))),
            },
            Slot::QkvFusedB(i) => match &attn(i)?.qkv {
                Projections::Fused { layer, .. } => Self::dense_b(layer, "qkv"),
                Projections::Separate(_) => Err(Error::InvalidArgument(format!("layer {i} qkv is not fused"))),
            },
            Slot::QkvPartW(i, j) => match &attn(i)?.qkv {
                Projections::Separate(ps) => Self::dense_w(ps.get(j).ok_or_else(|| Error::InvalidArgument(format!("layer {i} qkv[{j}] missing")))?, "qkv"),
                Projections::Fused { .. } => Err(Error::InvalidArgument(format!("layer {i} qkv is fused"))),
            },
            Slot::QkvPartB(i, j) => match &attn(i)?.qkv {
                Projections::Separate(ps) => Self::dense_b(ps.get(j).ok_or_else(|| Error::InvalidArgument(format!("layer {i} qkv[{j}] missing")))?, "qkv"),
                Projections::Fused { .. } => Err(Error::InvalidArgument(format!("layer {i} qkv is fused"))),
            },
            Slot::OW(i) => Self::dense_w(&attn(i)?.o, "o_proj"),
            Slot::OB(i) => Self::dense_b(&attn(i)?.o, "o_proj"),
            Slot::LinProjFusedW(i) => match &lin(i)?.proj {
                Projections::Fused { layer, .. } => Self::dense_w(layer, "linear_attn.proj"),
                Projections::Separate(_) => Err(Error::InvalidArgument(format!("layer {i} linear_attn.proj is not fused"))),
            },
            Slot::LinProjFusedB(i) => match &lin(i)?.proj {
                Projections::Fused { layer, .. } => Self::dense_b(layer, "linear_attn.proj"),
                Projections::Separate(_) => Err(Error::InvalidArgument(format!("layer {i} linear_attn.proj is not fused"))),
            },
            Slot::LinProjPartW(i, j) => match &lin(i)?.proj {
                Projections::Separate(ps) => Self::dense_w(ps.get(j).ok_or_else(|| Error::InvalidArgument(format!("layer {i} linear_attn.proj[{j}] missing")))?, "linear_attn.proj"),
                Projections::Fused { .. } => Err(Error::InvalidArgument(format!("layer {i} linear_attn.proj is fused"))),
            },
            Slot::LinProjPartB(i, j) => match &lin(i)?.proj {
                Projections::Separate(ps) => Self::dense_b(ps.get(j).ok_or_else(|| Error::InvalidArgument(format!("layer {i} linear_attn.proj[{j}] missing")))?, "linear_attn.proj"),
                Projections::Fused { .. } => Err(Error::InvalidArgument(format!("layer {i} linear_attn.proj is fused"))),
            },
            Slot::LinConvW(i) => Ok(&lin(i)?.conv_w),
            Slot::LinDtBias(i) => Ok(&lin(i)?.dt_bias_raw),
            Slot::LinALog(i) => lin(i)?.a_log.as_ref().ok_or_else(|| Error::Unsupported(format!("layer {i} linear_attn has no A_log"))),
            Slot::LinNorm(i) => Ok(&lin(i)?.norm_w),
            Slot::LinOutW(i) => Self::dense_w(&lin(i)?.out, "linear_attn.out_proj"),
            Slot::LinOutB(i) => Self::dense_b(&lin(i)?.out, "linear_attn.out_proj"),
            Slot::GateUpFusedW(i) => match &mlp(i)?.gate_up {
                Projections::Fused { layer, .. } => Self::dense_w(layer, "gate_up"),
                Projections::Separate(_) => Err(Error::InvalidArgument(format!("layer {i} gate_up is not fused"))),
            },
            Slot::GateUpFusedB(i) => match &mlp(i)?.gate_up {
                Projections::Fused { layer, .. } => Self::dense_b(layer, "gate_up"),
                Projections::Separate(_) => Err(Error::InvalidArgument(format!("layer {i} gate_up is not fused"))),
            },
            Slot::GateUpPartW(i, j) => match &mlp(i)?.gate_up {
                Projections::Separate(ps) => Self::dense_w(ps.get(j).ok_or_else(|| Error::InvalidArgument(format!("layer {i} gate_up[{j}] missing")))?, "gate_up"),
                Projections::Fused { .. } => Err(Error::InvalidArgument(format!("layer {i} gate_up is fused"))),
            },
            Slot::GateUpPartB(i, j) => match &mlp(i)?.gate_up {
                Projections::Separate(ps) => Self::dense_b(ps.get(j).ok_or_else(|| Error::InvalidArgument(format!("layer {i} gate_up[{j}] missing")))?, "gate_up"),
                Projections::Fused { .. } => Err(Error::InvalidArgument(format!("layer {i} gate_up is fused"))),
            },
            Slot::DownW(i) => Self::dense_w(&mlp(i)?.down, "down_proj"),
            Slot::DownB(i) => Self::dense_b(&mlp(i)?.down, "down_proj"),
            Slot::LmHeadW => Self::dense_w(m.lm_head.as_ref().ok_or_else(|| Error::InvalidArgument("model has tied lm_head".into()))?, "lm_head"),
            Slot::LmHeadB => Self::dense_b(m.lm_head.as_ref().ok_or_else(|| Error::InvalidArgument("model has tied lm_head".into()))?, "lm_head"),
            Slot::InputNorm(_) | Slot::QNorm(_) | Slot::KNorm(_) | Slot::PostAttnNorm(_) | Slot::FinalNorm => {
                Err(Error::Internal("norm slot unhandled".into()))
            }
        }
    }

    /// Forward-graph differentiation leaf tensor(s) read by `LlamaModel::forward`.
    pub(super) fn leaves(self, m: &LlamaModel) -> Result<Vec<Array>> {
        if let Some(n) = self.norm_ref(m)? {
            return Ok(vec![n.weight.clone()]);
        }
        let lin = |i: usize| {
            m.layers
                .get(i)
                .ok_or_else(|| Error::InvalidArgument(format!("layer {i} out of range")))?
                .linear()
                .ok_or_else(|| Error::Unsupported(format!("layer {i} is not linear attention")))
        };
        match self {
            Slot::LinConvW(i) => Ok(lin(i)?.conv_taps.clone()),
            Slot::LinDtBias(i) => Ok(vec![lin(i)?.dt_bias.clone()]),
            Slot::LinALog(i) => Ok(vec![lin(i)?.neg_a.clone()]),
            _ => Ok(vec![self.raw(m)?.clone()]),
        }
    }

    /// Map forward leaf cotangent(s) back to the f32 master gradient `g_master`.
    pub(super) fn master_grad(self, m: &LlamaModel, target_dtype: Dtype, leaf_grads: &[Array]) -> Result<Array> {
        match self {
            Slot::LinConvW(_) => {
                let cols: Vec<Array> = leaf_grads.iter().map(|g| g.try_reshape(&[g.size(), 1])).collect::<Result<_>>()?;
                let refs: Vec<&Array> = cols.iter().collect();
                to_master_grad(Array::try_concatenate(&refs, 1)?, target_dtype)
            }
            Slot::LinALog(_) => {
                let g_neg_a = leaf_grads.first().ok_or_else(|| Error::Internal("missing A_log leaf grad".into()))?;
                let exp_a = self.raw(m)?.try_astype(Dtype::F32)?.try_exp()?;
                let g_f32 = g_neg_a.try_neg()?.try_binary(&exp_a, BinaryOp::Mul)?;
                to_master_grad(g_f32, target_dtype)
            }
            _ => {
                let g = leaf_grads.first().ok_or_else(|| Error::Internal("missing leaf grad".into()))?;
                to_master_grad(g.clone(), target_dtype)
            }
        }
    }

    /// Build lazy storage + derived runtime tensors for `new_master` to evaluate before commit.
    pub(super) fn prepare_install(self, m: &LlamaModel, new_master: &Array, target_dtype: Dtype) -> Result<PreparedSlot> {
        let raw = if target_dtype == Dtype::F32 { new_master.clone() } else { new_master.try_astype(target_dtype)?.try_contiguous()? };
        if let Some(n) = self.norm_ref(m)? {
            let derived = match &n.zc_raw {
                Some(_) => vec![raw.try_astype(Dtype::F32)?.try_binary(&Array::scalar(1.0, raw.device())?, BinaryOp::Add)?],
                None => vec![],
            };
            return Ok(PreparedSlot { raw, derived });
        }
        let derived = match self {
            Slot::LinConvW(_) => crate::linear::conv_taps(&raw)?,
            Slot::LinDtBias(_) => vec![if raw.dtype() == Dtype::F32 { raw.clone() } else { raw.try_astype(Dtype::F32)? }],
            Slot::LinALog(_) => vec![raw.try_astype(Dtype::F32)?.try_exp()?.try_neg()?],
            _ => vec![],
        };
        Ok(PreparedSlot { raw, derived })
    }

    /// Install an already-evaluated [`PreparedSlot`] into `m`, returning `(raw_handle, leaf_handles)`.
    pub(super) fn commit_install(self, m: &mut LlamaModel, mut prep: PreparedSlot) -> Result<(Array, Vec<Array>)> {
        if let Some(n) = self.norm_mut(m)? {
            let raw_handle = prep.raw.clone();
            let leaf_handle = if n.zc_raw.is_some() {
                let eff = prep.derived.pop().ok_or_else(|| Error::Internal("missing zero-centred norm derived weight".into()))?;
                n.zc_raw = Some(prep.raw);
                n.weight = eff.clone();
                eff
            } else {
                n.weight = prep.raw;
                raw_handle.clone()
            };
            return Ok((raw_handle, vec![leaf_handle]));
        }
        match self {
            Slot::LinConvW(i) => {
                let la = m.layers.get_mut(i).and_then(|b| b.linear_mut()).ok_or_else(|| Error::InvalidArgument(format!("layer {i} not linear attention")))?;
                let raw_handle = prep.raw.clone();
                let leaf_handles = prep.derived.clone();
                la.conv_w = prep.raw;
                la.conv_taps = prep.derived;
                return Ok((raw_handle, leaf_handles));
            }
            Slot::LinDtBias(i) => {
                let la = m.layers.get_mut(i).and_then(|b| b.linear_mut()).ok_or_else(|| Error::InvalidArgument(format!("layer {i} not linear attention")))?;
                let f32_dt = prep.derived.pop().ok_or_else(|| Error::Internal("missing dt_bias derived weight".into()))?;
                let raw_handle = prep.raw.clone();
                la.dt_bias_raw = prep.raw;
                la.dt_bias = f32_dt.clone();
                return Ok((raw_handle, vec![f32_dt]));
            }
            Slot::LinALog(i) => {
                let la = m.layers.get_mut(i).and_then(|b| b.linear_mut()).ok_or_else(|| Error::InvalidArgument(format!("layer {i} not linear attention")))?;
                let neg_a = prep.derived.pop().ok_or_else(|| Error::Internal("missing neg_a derived weight".into()))?;
                let raw_handle = prep.raw.clone();
                la.a_log = Some(prep.raw);
                la.neg_a = neg_a.clone();
                return Ok((raw_handle, vec![neg_a]));
            }
            _ => {}
        }
        let dst = match self {
            Slot::EmbedW => Self::dense_w_mut(&mut m.embed.0, "embed_tokens")?,
            Slot::QkvFusedW(i) => {
                let a = m.layers.get_mut(i).and_then(|b| b.attn_mut()).ok_or_else(|| Error::InvalidArgument(format!("layer {i} not attention")))?;
                match &mut a.qkv {
                    Projections::Fused { layer, .. } => Self::dense_w_mut(layer, "qkv")?,
                    Projections::Separate(_) => return Err(Error::InvalidArgument(format!("layer {i} qkv is not fused"))),
                }
            }
            Slot::QkvFusedB(i) => {
                let a = m.layers.get_mut(i).and_then(|b| b.attn_mut()).ok_or_else(|| Error::InvalidArgument(format!("layer {i} not attention")))?;
                match &mut a.qkv {
                    Projections::Fused { layer, .. } => Self::dense_b_mut(layer, "qkv")?,
                    Projections::Separate(_) => return Err(Error::InvalidArgument(format!("layer {i} qkv is not fused"))),
                }
            }
            Slot::QkvPartW(i, j) => {
                let a = m.layers.get_mut(i).and_then(|b| b.attn_mut()).ok_or_else(|| Error::InvalidArgument(format!("layer {i} not attention")))?;
                match &mut a.qkv {
                    Projections::Separate(ps) => Self::dense_w_mut(ps.get_mut(j).ok_or_else(|| Error::InvalidArgument(format!("layer {i} qkv[{j}] missing")))?, "qkv")?,
                    Projections::Fused { .. } => return Err(Error::InvalidArgument(format!("layer {i} qkv is fused"))),
                }
            }
            Slot::QkvPartB(i, j) => {
                let a = m.layers.get_mut(i).and_then(|b| b.attn_mut()).ok_or_else(|| Error::InvalidArgument(format!("layer {i} not attention")))?;
                match &mut a.qkv {
                    Projections::Separate(ps) => Self::dense_b_mut(ps.get_mut(j).ok_or_else(|| Error::InvalidArgument(format!("layer {i} qkv[{j}] missing")))?, "qkv")?,
                    Projections::Fused { .. } => return Err(Error::InvalidArgument(format!("layer {i} qkv is fused"))),
                }
            }
            Slot::OW(i) => {
                let a = m.layers.get_mut(i).and_then(|b| b.attn_mut()).ok_or_else(|| Error::InvalidArgument(format!("layer {i} not attention")))?;
                Self::dense_w_mut(&mut a.o, "o_proj")?
            }
            Slot::OB(i) => {
                let a = m.layers.get_mut(i).and_then(|b| b.attn_mut()).ok_or_else(|| Error::InvalidArgument(format!("layer {i} not attention")))?;
                Self::dense_b_mut(&mut a.o, "o_proj")?
            }
            Slot::LinProjFusedW(i) => {
                let la = m.layers.get_mut(i).and_then(|b| b.linear_mut()).ok_or_else(|| Error::InvalidArgument(format!("layer {i} not linear attention")))?;
                match &mut la.proj {
                    Projections::Fused { layer, .. } => Self::dense_w_mut(layer, "linear_attn.proj")?,
                    Projections::Separate(_) => return Err(Error::InvalidArgument(format!("layer {i} linear_attn.proj is not fused"))),
                }
            }
            Slot::LinProjFusedB(i) => {
                let la = m.layers.get_mut(i).and_then(|b| b.linear_mut()).ok_or_else(|| Error::InvalidArgument(format!("layer {i} not linear attention")))?;
                match &mut la.proj {
                    Projections::Fused { layer, .. } => Self::dense_b_mut(layer, "linear_attn.proj")?,
                    Projections::Separate(_) => return Err(Error::InvalidArgument(format!("layer {i} linear_attn.proj is not fused"))),
                }
            }
            Slot::LinProjPartW(i, j) => {
                let la = m.layers.get_mut(i).and_then(|b| b.linear_mut()).ok_or_else(|| Error::InvalidArgument(format!("layer {i} not linear attention")))?;
                match &mut la.proj {
                    Projections::Separate(ps) => Self::dense_w_mut(ps.get_mut(j).ok_or_else(|| Error::InvalidArgument(format!("layer {i} linear_attn.proj[{j}] missing")))?, "linear_attn.proj")?,
                    Projections::Fused { .. } => return Err(Error::InvalidArgument(format!("layer {i} linear_attn.proj is fused"))),
                }
            }
            Slot::LinProjPartB(i, j) => {
                let la = m.layers.get_mut(i).and_then(|b| b.linear_mut()).ok_or_else(|| Error::InvalidArgument(format!("layer {i} not linear attention")))?;
                match &mut la.proj {
                    Projections::Separate(ps) => Self::dense_b_mut(ps.get_mut(j).ok_or_else(|| Error::InvalidArgument(format!("layer {i} linear_attn.proj[{j}] missing")))?, "linear_attn.proj")?,
                    Projections::Fused { .. } => return Err(Error::InvalidArgument(format!("layer {i} linear_attn.proj is fused"))),
                }
            }
            Slot::LinNorm(i) => &mut m.layers.get_mut(i).and_then(|b| b.linear_mut()).ok_or_else(|| Error::InvalidArgument(format!("layer {i} not linear attention")))?.norm_w,
            Slot::LinOutW(i) => {
                let la = m.layers.get_mut(i).and_then(|b| b.linear_mut()).ok_or_else(|| Error::InvalidArgument(format!("layer {i} not linear attention")))?;
                Self::dense_w_mut(&mut la.out, "linear_attn.out_proj")?
            }
            Slot::LinOutB(i) => {
                let la = m.layers.get_mut(i).and_then(|b| b.linear_mut()).ok_or_else(|| Error::InvalidArgument(format!("layer {i} not linear attention")))?;
                Self::dense_b_mut(&mut la.out, "linear_attn.out_proj")?
            }
            Slot::GateUpFusedW(i) => {
                let b = m.layers.get_mut(i).ok_or_else(|| Error::InvalidArgument(format!("layer {i} out of range")))?;
                let FeedForward::Dense(mlp) = &mut b.mlp else { return Err(Error::Unsupported(format!("layer {i} is MoE"))) };
                match &mut mlp.gate_up {
                    Projections::Fused { layer, .. } => Self::dense_w_mut(layer, "gate_up")?,
                    Projections::Separate(_) => return Err(Error::InvalidArgument(format!("layer {i} gate_up is not fused"))),
                }
            }
            Slot::GateUpFusedB(i) => {
                let b = m.layers.get_mut(i).ok_or_else(|| Error::InvalidArgument(format!("layer {i} out of range")))?;
                let FeedForward::Dense(mlp) = &mut b.mlp else { return Err(Error::Unsupported(format!("layer {i} is MoE"))) };
                match &mut mlp.gate_up {
                    Projections::Fused { layer, .. } => Self::dense_b_mut(layer, "gate_up")?,
                    Projections::Separate(_) => return Err(Error::InvalidArgument(format!("layer {i} gate_up is not fused"))),
                }
            }
            Slot::GateUpPartW(i, j) => {
                let b = m.layers.get_mut(i).ok_or_else(|| Error::InvalidArgument(format!("layer {i} out of range")))?;
                let FeedForward::Dense(mlp) = &mut b.mlp else { return Err(Error::Unsupported(format!("layer {i} is MoE"))) };
                match &mut mlp.gate_up {
                    Projections::Separate(ps) => Self::dense_w_mut(ps.get_mut(j).ok_or_else(|| Error::InvalidArgument(format!("layer {i} gate_up[{j}] missing")))?, "gate_up")?,
                    Projections::Fused { .. } => return Err(Error::InvalidArgument(format!("layer {i} gate_up is fused"))),
                }
            }
            Slot::GateUpPartB(i, j) => {
                let b = m.layers.get_mut(i).ok_or_else(|| Error::InvalidArgument(format!("layer {i} out of range")))?;
                let FeedForward::Dense(mlp) = &mut b.mlp else { return Err(Error::Unsupported(format!("layer {i} is MoE"))) };
                match &mut mlp.gate_up {
                    Projections::Separate(ps) => Self::dense_b_mut(ps.get_mut(j).ok_or_else(|| Error::InvalidArgument(format!("layer {i} gate_up[{j}] missing")))?, "gate_up")?,
                    Projections::Fused { .. } => return Err(Error::InvalidArgument(format!("layer {i} gate_up is fused"))),
                }
            }
            Slot::DownW(i) => {
                let b = m.layers.get_mut(i).ok_or_else(|| Error::InvalidArgument(format!("layer {i} out of range")))?;
                let FeedForward::Dense(mlp) = &mut b.mlp else { return Err(Error::Unsupported(format!("layer {i} is MoE"))) };
                Self::dense_w_mut(&mut mlp.down, "down_proj")?
            }
            Slot::DownB(i) => {
                let b = m.layers.get_mut(i).ok_or_else(|| Error::InvalidArgument(format!("layer {i} out of range")))?;
                let FeedForward::Dense(mlp) = &mut b.mlp else { return Err(Error::Unsupported(format!("layer {i} is MoE"))) };
                Self::dense_b_mut(&mut mlp.down, "down_proj")?
            }
            Slot::LmHeadW => Self::dense_w_mut(m.lm_head.as_mut().ok_or_else(|| Error::InvalidArgument("model has tied lm_head".into()))?, "lm_head")?,
            Slot::LmHeadB => Self::dense_b_mut(m.lm_head.as_mut().ok_or_else(|| Error::InvalidArgument("model has tied lm_head".into()))?, "lm_head")?,
            Slot::InputNorm(_) | Slot::QNorm(_) | Slot::KNorm(_) | Slot::PostAttnNorm(_) | Slot::FinalNorm | Slot::LinConvW(_) | Slot::LinDtBias(_) | Slot::LinALog(_) => {
                return Err(Error::Internal("special slot unhandled".into()));
            }
        };
        let raw_handle = prep.raw.clone();
        *dst = prep.raw;
        Ok((raw_handle.clone(), vec![raw_handle]))
    }
}

pub(crate) fn check_dense_model(model: &LlamaModel, allow_vl_prefix: bool) -> Result<()> {
    check_dense_model_inner(model, allow_vl_prefix, false, false)
}

pub(crate) fn check_exportable_dense_model(
    model: &LlamaModel,
    allow_vl_prefix: bool,
    allow_attached_adapter: bool,
) -> Result<()> {
    check_dense_model_inner(model, allow_vl_prefix, true, allow_attached_adapter)
}

fn check_dense_model_inner(
    model: &LlamaModel,
    allow_vl_prefix: bool,
    allow_dense_moe: bool,
    allow_attached_adapter: bool,
) -> Result<()> {
    if !allow_attached_adapter && model.adapter.is_some() {
        return Err(Error::InvalidArgument("model has a LoRA adapter attached: detach it for full fine-tuning or use LoraTrainer".into()));
    }
    if model.qwen4.is_some() || model.llama4.is_some() || model.inkling2.is_some() || model.muse.is_some() || model.gemma4.is_some() {
        return Err(Error::Unsupported("full fine-tuning does not support Qwen4, Llama 4, Inkling 2, Muse-Glimmer, or Gemma 4 GGUF models".into()));
    }
    if model.steer.is_some() {
        return Err(Error::InvalidArgument("model has residual steering attached: detach it for full fine-tuning or checkpoint export".into()));
    }
    if !allow_vl_prefix && model.config.language_model_prefix {
        return Err(Error::Unsupported(
            "save_safetensors does not support multimodal checkpoints with language_model_prefix (use save_checkpoint with src_dir so non-decoder weights are preserved)".into(),
        ));
    }
    match &model.embed.0 {
        Linear::Dense { w, bias: None } if w.dtype().is_float() => {}
        Linear::Dense { bias: Some(_), .. } => return Err(Error::Unsupported("embedding bias is not supported".into())),
        _ => return Err(Error::Unsupported("full fine-tuning requires a dense float embed_tokens weight".into())),
    }
    let check_norm = |n: &RmsNorm, what: &str| -> Result<()> {
        if !n.weight.dtype().is_float() || n.zc_raw.as_ref().is_some_and(|r| !r.dtype().is_float()) {
            return Err(Error::Unsupported(format!("{what} has non-float weight")));
        }
        Ok(())
    };
    let check_lin = |l: &Linear, what: &str| -> Result<()> {
        match l {
            Linear::Dense { w, bias } if w.dtype().is_float() && bias.as_ref().is_none_or(|b| b.dtype().is_float()) => Ok(()),
            Linear::Dense { .. } => Err(Error::Unsupported(format!("{what} has non-float dense weight"))),
            _ => Err(Error::Unsupported(format!("full fine-tuning requires dense weights ({what} is quantised or GGUF)"))),
        }
    };
    let check_proj = |p: &Projections, what: &str| -> Result<()> {
        match p {
            Projections::Fused { layer, .. } => check_lin(layer, what),
            Projections::Separate(ls) => ls.iter().try_for_each(|l| check_lin(l, what)),
        }
    };
    for (i, b) in model.layers.iter().enumerate() {
        check_norm(&b.input_norm, &format!("layer {i} input_layernorm"))?;
        check_norm(&b.post_attn_norm, &format!("layer {i} post_attention_layernorm"))?;
        match &b.mixer {
            Mixer::Attention(a) => {
                check_proj(&a.qkv, &format!("layer {i} qkv"))?;
                check_lin(&a.o, &format!("layer {i} o_proj"))?;
                if let Some(n) = &a.q_norm {
                    check_norm(n, &format!("layer {i} q_norm"))?;
                }
                if let Some(n) = &a.k_norm {
                    check_norm(n, &format!("layer {i} k_norm"))?;
                }
            }
            Mixer::Linear(la) => {
                if la.out_tiled.is_some() {
                    return Err(Error::Unsupported(format!("layer {i} linear_attn has GGUF tiled out_proj")));
                }
                check_proj(&la.proj, &format!("layer {i} linear_attn.proj"))?;
                if !la.conv_w.dtype().is_float() {
                    return Err(Error::Unsupported(format!("layer {i} linear_attn.conv1d has non-float weight")));
                }
                if !la.dt_bias_raw.dtype().is_float() {
                    return Err(Error::Unsupported(format!("layer {i} linear_attn.dt_bias has non-float weight")));
                }
                match &la.a_log {
                    Some(al) if al.dtype().is_float() => {}
                    Some(_) => return Err(Error::Unsupported(format!("layer {i} linear_attn.A_log has non-float weight"))),
                    None => return Err(Error::Unsupported(format!("layer {i} linear_attn has GGUF A without A_log"))),
                }
                if !la.norm_w.dtype().is_float() {
                    return Err(Error::Unsupported(format!("layer {i} linear_attn.norm has non-float weight")));
                }
                check_lin(&la.out, &format!("layer {i} linear_attn.out_proj"))?;
            }
        }
        match &b.mlp {
            FeedForward::Dense(mlp) => {
                check_proj(&mlp.gate_up, &format!("layer {i} gate_up"))?;
                check_lin(&mlp.down, &format!("layer {i} down_proj"))?;
            }
            FeedForward::Moe(moe) if allow_dense_moe => {
                check_lin(&moe.router, &format!("layer {i} mlp.gate"))?;
                for (en, ex) in [("gate_proj", &moe.gate), ("up_proj", &moe.up), ("down_proj", &moe.down)] {
                    match ex {
                        crate::moe::Experts::Dense { w } if w.dtype().is_float() => {}
                        crate::moe::Experts::Dense { .. } => return Err(Error::Unsupported(format!("layer {i} experts {en} has non-float weight"))),
                        _ => return Err(Error::Unsupported(format!("checkpoint export requires dense weights (layer {i} experts {en} is quantised or GGUF)"))),
                    }
                }
                if let Some(sh) = &moe.shared {
                    check_proj(&sh.mlp.gate_up, &format!("layer {i} shared_expert.gate_up"))?;
                    check_lin(&sh.mlp.down, &format!("layer {i} shared_expert.down_proj"))?;
                    if let Some(g) = &sh.gate {
                        check_lin(g, &format!("layer {i} shared_expert_gate"))?;
                    }
                }
            }
            FeedForward::Moe(_) => return Err(Error::Unsupported(format!("full fine-tuning does not support MoE layer {i}"))),
        }
    }
    check_norm(&model.norm, "final norm")?;
    if let Some(h) = &model.lm_head {
        check_lin(h, "lm_head")?;
    }
    Ok(())
}

pub(super) fn collect_slots(model: &LlamaModel, freeze_embed: bool) -> Result<Vec<Slot>> {
    check_dense_model(model, true)?;
    if model.attn_impl != AttnImpl::Exact {
        return Err(Error::Unsupported("full fine-tuning requires AttnImpl::Exact".into()));
    }
    if model.matmul_impl != crate::MatmulImpl::Exact {
        return Err(Error::Unsupported("full fine-tuning requires MatmulImpl::Exact".into()));
    }
    let mut slots = vec![];
    if !freeze_embed {
        slots.push(Slot::EmbedW);
    }
    let has_bias = |l: &Linear| matches!(l, Linear::Dense { bias: Some(_), .. });
    for (i, b) in model.layers.iter().enumerate() {
        slots.push(Slot::InputNorm(i));
        match &b.mixer {
            Mixer::Attention(a) => {
                match &a.qkv {
                    Projections::Fused { layer, .. } => {
                        slots.push(Slot::QkvFusedW(i));
                        if has_bias(layer) {
                            slots.push(Slot::QkvFusedB(i));
                        }
                    }
                    Projections::Separate(ps) => {
                        for (j, p) in ps.iter().enumerate() {
                            slots.push(Slot::QkvPartW(i, j));
                            if has_bias(p) {
                                slots.push(Slot::QkvPartB(i, j));
                            }
                        }
                    }
                }
                if a.q_norm.is_some() {
                    slots.push(Slot::QNorm(i));
                }
                if a.k_norm.is_some() {
                    slots.push(Slot::KNorm(i));
                }
                slots.push(Slot::OW(i));
                if has_bias(&a.o) {
                    slots.push(Slot::OB(i));
                }
            }
            Mixer::Linear(la) => {
                match &la.proj {
                    Projections::Fused { layer, .. } => {
                        slots.push(Slot::LinProjFusedW(i));
                        if has_bias(layer) {
                            slots.push(Slot::LinProjFusedB(i));
                        }
                    }
                    Projections::Separate(ps) => {
                        for (j, p) in ps.iter().enumerate() {
                            slots.push(Slot::LinProjPartW(i, j));
                            if has_bias(p) {
                                slots.push(Slot::LinProjPartB(i, j));
                            }
                        }
                    }
                }
                slots.push(Slot::LinConvW(i));
                slots.push(Slot::LinDtBias(i));
                slots.push(Slot::LinALog(i));
                slots.push(Slot::LinNorm(i));
                slots.push(Slot::LinOutW(i));
                if has_bias(&la.out) {
                    slots.push(Slot::LinOutB(i));
                }
            }
        }
        slots.push(Slot::PostAttnNorm(i));
        let FeedForward::Dense(mlp) = &b.mlp else {
            return Err(Error::Unsupported(format!("layer {i} is MoE")));
        };
        match &mlp.gate_up {
            Projections::Fused { layer, .. } => {
                slots.push(Slot::GateUpFusedW(i));
                if has_bias(layer) {
                    slots.push(Slot::GateUpFusedB(i));
                }
            }
            Projections::Separate(ps) => {
                for (j, p) in ps.iter().enumerate() {
                    slots.push(Slot::GateUpPartW(i, j));
                    if has_bias(p) {
                        slots.push(Slot::GateUpPartB(i, j));
                    }
                }
            }
        }
        slots.push(Slot::DownW(i));
        if has_bias(&mlp.down) {
            slots.push(Slot::DownB(i));
        }
    }
    slots.push(Slot::FinalNorm);
    if let Some(h) = &model.lm_head {
        slots.push(Slot::LmHeadW);
        if has_bias(h) {
            slots.push(Slot::LmHeadB);
        }
    }
    Ok(slots)
}
