//! Trainable parameter slots, model validation, and derived runtime weight updates for
//! [`super::FullTrainer`] (docs/FP_CONTRACT_FULL_FINETUNE.md).

mod check;

pub(super) use check::collect_slots;
pub(crate) use check::{check_dense_model, check_exportable_dense_model};

use crate::nn::{FeedForward, Linear, LlamaModel, Projections, RmsNorm};
use crate::{Array, Error, Result};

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
                Projections::Separate(_) | Projections::Grouped { .. } => Err(Error::InvalidArgument(format!("layer {i} qkv is not fused"))),
            },
            Slot::QkvFusedB(i) => match &attn(i)?.qkv {
                Projections::Fused { layer, .. } => Self::dense_b(layer, "qkv"),
                Projections::Separate(_) | Projections::Grouped { .. } => Err(Error::InvalidArgument(format!("layer {i} qkv is not fused"))),
            },
            Slot::QkvPartW(i, j) => match &attn(i)?.qkv {
                Projections::Separate(ps) => Self::dense_w(ps.get(j).ok_or_else(|| Error::InvalidArgument(format!("layer {i} qkv[{j}] missing")))?, "qkv"),
                Projections::Fused { .. } | Projections::Grouped { .. } => Err(Error::InvalidArgument(format!("layer {i} qkv is fused"))),
            },
            Slot::QkvPartB(i, j) => match &attn(i)?.qkv {
                Projections::Separate(ps) => Self::dense_b(ps.get(j).ok_or_else(|| Error::InvalidArgument(format!("layer {i} qkv[{j}] missing")))?, "qkv"),
                Projections::Fused { .. } | Projections::Grouped { .. } => Err(Error::InvalidArgument(format!("layer {i} qkv is fused"))),
            },
            Slot::OW(i) => Self::dense_w(&attn(i)?.o, "o_proj"),
            Slot::OB(i) => Self::dense_b(&attn(i)?.o, "o_proj"),
            Slot::LinProjFusedW(i) => match &lin(i)?.proj {
                Projections::Fused { layer, .. } => Self::dense_w(layer, "linear_attn.proj"),
                Projections::Separate(_) | Projections::Grouped { .. } => Err(Error::InvalidArgument(format!("layer {i} linear_attn.proj is not fused"))),
            },
            Slot::LinProjFusedB(i) => match &lin(i)?.proj {
                Projections::Fused { layer, .. } => Self::dense_b(layer, "linear_attn.proj"),
                Projections::Separate(_) | Projections::Grouped { .. } => Err(Error::InvalidArgument(format!("layer {i} linear_attn.proj is not fused"))),
            },
            Slot::LinProjPartW(i, j) => match &lin(i)?.proj {
                Projections::Separate(ps) => Self::dense_w(ps.get(j).ok_or_else(|| Error::InvalidArgument(format!("layer {i} linear_attn.proj[{j}] missing")))?, "linear_attn.proj"),
                Projections::Fused { .. } | Projections::Grouped { .. } => Err(Error::InvalidArgument(format!("layer {i} linear_attn.proj is fused"))),
            },
            Slot::LinProjPartB(i, j) => match &lin(i)?.proj {
                Projections::Separate(ps) => Self::dense_b(ps.get(j).ok_or_else(|| Error::InvalidArgument(format!("layer {i} linear_attn.proj[{j}] missing")))?, "linear_attn.proj"),
                Projections::Fused { .. } | Projections::Grouped { .. } => Err(Error::InvalidArgument(format!("layer {i} linear_attn.proj is fused"))),
            },
            Slot::LinConvW(i) => Ok(&lin(i)?.conv_w),
            Slot::LinDtBias(i) => Ok(&lin(i)?.dt_bias_raw),
            Slot::LinALog(i) => lin(i)?.a_log.as_ref().ok_or_else(|| Error::Unsupported(format!("layer {i} linear_attn has no A_log"))),
            Slot::LinNorm(i) => Ok(&lin(i)?.norm_w),
            Slot::LinOutW(i) => Self::dense_w(&lin(i)?.out, "linear_attn.out_proj"),
            Slot::LinOutB(i) => Self::dense_b(&lin(i)?.out, "linear_attn.out_proj"),
            Slot::GateUpFusedW(i) => match &mlp(i)?.gate_up {
                Projections::Fused { layer, .. } => Self::dense_w(layer, "gate_up"),
                Projections::Separate(_) | Projections::Grouped { .. } => Err(Error::InvalidArgument(format!("layer {i} gate_up is not fused"))),
            },
            Slot::GateUpFusedB(i) => match &mlp(i)?.gate_up {
                Projections::Fused { layer, .. } => Self::dense_b(layer, "gate_up"),
                Projections::Separate(_) | Projections::Grouped { .. } => Err(Error::InvalidArgument(format!("layer {i} gate_up is not fused"))),
            },
            Slot::GateUpPartW(i, j) => match &mlp(i)?.gate_up {
                Projections::Separate(ps) => Self::dense_w(ps.get(j).ok_or_else(|| Error::InvalidArgument(format!("layer {i} gate_up[{j}] missing")))?, "gate_up"),
                Projections::Fused { .. } | Projections::Grouped { .. } => Err(Error::InvalidArgument(format!("layer {i} gate_up is fused"))),
            },
            Slot::GateUpPartB(i, j) => match &mlp(i)?.gate_up {
                Projections::Separate(ps) => Self::dense_b(ps.get(j).ok_or_else(|| Error::InvalidArgument(format!("layer {i} gate_up[{j}] missing")))?, "gate_up"),
                Projections::Fused { .. } | Projections::Grouped { .. } => Err(Error::InvalidArgument(format!("layer {i} gate_up is fused"))),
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
                    Projections::Separate(_) | Projections::Grouped { .. } => return Err(Error::InvalidArgument(format!("layer {i} qkv is not fused"))),
                }
            }
            Slot::QkvFusedB(i) => {
                let a = m.layers.get_mut(i).and_then(|b| b.attn_mut()).ok_or_else(|| Error::InvalidArgument(format!("layer {i} not attention")))?;
                match &mut a.qkv {
                    Projections::Fused { layer, .. } => Self::dense_b_mut(layer, "qkv")?,
                    Projections::Separate(_) | Projections::Grouped { .. } => return Err(Error::InvalidArgument(format!("layer {i} qkv is not fused"))),
                }
            }
            Slot::QkvPartW(i, j) => {
                let a = m.layers.get_mut(i).and_then(|b| b.attn_mut()).ok_or_else(|| Error::InvalidArgument(format!("layer {i} not attention")))?;
                match &mut a.qkv {
                    Projections::Separate(ps) => Self::dense_w_mut(ps.get_mut(j).ok_or_else(|| Error::InvalidArgument(format!("layer {i} qkv[{j}] missing")))?, "qkv")?,
                    Projections::Fused { .. } | Projections::Grouped { .. } => return Err(Error::InvalidArgument(format!("layer {i} qkv is fused"))),
                }
            }
            Slot::QkvPartB(i, j) => {
                let a = m.layers.get_mut(i).and_then(|b| b.attn_mut()).ok_or_else(|| Error::InvalidArgument(format!("layer {i} not attention")))?;
                match &mut a.qkv {
                    Projections::Separate(ps) => Self::dense_b_mut(ps.get_mut(j).ok_or_else(|| Error::InvalidArgument(format!("layer {i} qkv[{j}] missing")))?, "qkv")?,
                    Projections::Fused { .. } | Projections::Grouped { .. } => return Err(Error::InvalidArgument(format!("layer {i} qkv is fused"))),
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
                    Projections::Separate(_) | Projections::Grouped { .. } => return Err(Error::InvalidArgument(format!("layer {i} linear_attn.proj is not fused"))),
                }
            }
            Slot::LinProjFusedB(i) => {
                let la = m.layers.get_mut(i).and_then(|b| b.linear_mut()).ok_or_else(|| Error::InvalidArgument(format!("layer {i} not linear attention")))?;
                match &mut la.proj {
                    Projections::Fused { layer, .. } => Self::dense_b_mut(layer, "linear_attn.proj")?,
                    Projections::Separate(_) | Projections::Grouped { .. } => return Err(Error::InvalidArgument(format!("layer {i} linear_attn.proj is not fused"))),
                }
            }
            Slot::LinProjPartW(i, j) => {
                let la = m.layers.get_mut(i).and_then(|b| b.linear_mut()).ok_or_else(|| Error::InvalidArgument(format!("layer {i} not linear attention")))?;
                match &mut la.proj {
                    Projections::Separate(ps) => Self::dense_w_mut(ps.get_mut(j).ok_or_else(|| Error::InvalidArgument(format!("layer {i} linear_attn.proj[{j}] missing")))?, "linear_attn.proj")?,
                    Projections::Fused { .. } | Projections::Grouped { .. } => return Err(Error::InvalidArgument(format!("layer {i} linear_attn.proj is fused"))),
                }
            }
            Slot::LinProjPartB(i, j) => {
                let la = m.layers.get_mut(i).and_then(|b| b.linear_mut()).ok_or_else(|| Error::InvalidArgument(format!("layer {i} not linear attention")))?;
                match &mut la.proj {
                    Projections::Separate(ps) => Self::dense_b_mut(ps.get_mut(j).ok_or_else(|| Error::InvalidArgument(format!("layer {i} linear_attn.proj[{j}] missing")))?, "linear_attn.proj")?,
                    Projections::Fused { .. } | Projections::Grouped { .. } => return Err(Error::InvalidArgument(format!("layer {i} linear_attn.proj is fused"))),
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
                    Projections::Separate(_) | Projections::Grouped { .. } => return Err(Error::InvalidArgument(format!("layer {i} gate_up is not fused"))),
                }
            }
            Slot::GateUpFusedB(i) => {
                let b = m.layers.get_mut(i).ok_or_else(|| Error::InvalidArgument(format!("layer {i} out of range")))?;
                let FeedForward::Dense(mlp) = &mut b.mlp else { return Err(Error::Unsupported(format!("layer {i} is MoE"))) };
                match &mut mlp.gate_up {
                    Projections::Fused { layer, .. } => Self::dense_b_mut(layer, "gate_up")?,
                    Projections::Separate(_) | Projections::Grouped { .. } => return Err(Error::InvalidArgument(format!("layer {i} gate_up is not fused"))),
                }
            }
            Slot::GateUpPartW(i, j) => {
                let b = m.layers.get_mut(i).ok_or_else(|| Error::InvalidArgument(format!("layer {i} out of range")))?;
                let FeedForward::Dense(mlp) = &mut b.mlp else { return Err(Error::Unsupported(format!("layer {i} is MoE"))) };
                match &mut mlp.gate_up {
                    Projections::Separate(ps) => Self::dense_w_mut(ps.get_mut(j).ok_or_else(|| Error::InvalidArgument(format!("layer {i} gate_up[{j}] missing")))?, "gate_up")?,
                    Projections::Fused { .. } | Projections::Grouped { .. } => return Err(Error::InvalidArgument(format!("layer {i} gate_up is fused"))),
                }
            }
            Slot::GateUpPartB(i, j) => {
                let b = m.layers.get_mut(i).ok_or_else(|| Error::InvalidArgument(format!("layer {i} out of range")))?;
                let FeedForward::Dense(mlp) = &mut b.mlp else { return Err(Error::Unsupported(format!("layer {i} is MoE"))) };
                match &mut mlp.gate_up {
                    Projections::Separate(ps) => Self::dense_b_mut(ps.get_mut(j).ok_or_else(|| Error::InvalidArgument(format!("layer {i} gate_up[{j}] missing")))?, "gate_up")?,
                    Projections::Fused { .. } | Projections::Grouped { .. } => return Err(Error::InvalidArgument(format!("layer {i} gate_up is fused"))),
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
