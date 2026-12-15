//! Staged weight/projection/norm patch planning and atomic commit helpers for `LoraAdapter::merge_into`.

use crate::lora::LoraLayer;
use crate::lora::{dora, ia3};
use crate::nn::{Linear, Projections, RmsNorm};
use crate::{Array, BinaryOp, Dtype, Error, Result};

pub(super) fn merge_weight(w: &Array, lora: Option<&LoraLayer>, target_dt: Option<Dtype>) -> Result<Option<Array>> {
    let dt_out = target_dt.unwrap_or(w.dtype());
    if let Some(l) = lora {
        if let Some(ia3_st) = &l.ia3 {
            return Ok(Some(ia3::merge_ia3_weight(w, ia3_st, dt_out)?));
        }
        if let Some(dora) = &l.dora {
            return Ok(Some(dora::merge_dora_weight(w, &l.a, &l.b, l.scale, &dora.m, dt_out)?));
        }
        let ba = l.b.try_matmul(&l.a)?;
        let delta = ba.try_binary(&Array::scalar(l.scale, w.device())?, BinaryOp::Mul)?;
        let w32 = w.try_astype(Dtype::F32)?.try_binary(&delta, BinaryOp::Add)?;
        Ok(Some(w32.try_astype(dt_out)?.try_contiguous()?))
    } else if w.dtype() != dt_out {
        Ok(Some(w.try_astype(dt_out)?.try_contiguous()?))
    } else {
        Ok(None)
    }
}

pub(super) struct LinPatch {
    pub(super) w: Option<Array>,
    pub(super) bias: Option<Array>,
}

impl LinPatch {
    pub(super) fn collect<'a>(&'a self, out: &mut Vec<&'a Array>) {
        if let Some(w) = &self.w {
            out.push(w);
        }
        if let Some(b) = &self.bias {
            out.push(b);
        }
    }

    pub(super) fn apply(self, dst: &mut Linear) -> Result<()> {
        let Linear::Dense { w, bias } = dst else {
            return Err(Error::Internal("LinPatch applied to non-dense Linear".into()));
        };
        if let Some(nw) = self.w {
            *w = nw;
        }
        if let Some(nb) = self.bias
            && let Some(b) = bias
        {
            *b = nb;
        }
        Ok(())
    }
}

pub(super) fn plan_linear(l: &Linear, lora: Option<&LoraLayer>, target_dt: Option<Dtype>) -> Result<LinPatch> {
    let Linear::Dense { w, bias } = l else {
        return Err(Error::Internal("plan_linear called on non-dense Linear".into()));
    };
    let nw = merge_weight(w, lora, target_dt)?;
    let nb = match (bias, lora.and_then(|lo| lo.ia3.as_ref()), target_dt) {
        (Some(b), Some(ia3_st), _) => ia3::merge_ia3_bias(b, ia3_st, target_dt.unwrap_or(b.dtype()))?,
        (Some(b), None, Some(dt)) if b.dtype() != dt => Some(b.try_astype(dt)?.try_contiguous()?),
        _ => None,
    };
    Ok(LinPatch { w: nw, bias: nb })
}

pub(super) enum ProjPatch {
    Fused(LinPatch),
    Separate(Vec<LinPatch>),
}

impl ProjPatch {
    pub(super) fn collect<'a>(&'a self, out: &mut Vec<&'a Array>) {
        match self {
            ProjPatch::Fused(p) => p.collect(out),
            ProjPatch::Separate(ps) => ps.iter().for_each(|p| p.collect(out)),
        }
    }

    pub(super) fn apply(self, dst: &mut Projections) -> Result<()> {
        match (self, dst) {
            (ProjPatch::Fused(p), Projections::Fused { layer, .. }) => p.apply(layer),
            (ProjPatch::Separate(ps), Projections::Separate(ls)) => {
                for (p, l) in ps.into_iter().zip(ls) {
                    p.apply(l)?;
                }
                Ok(())
            }
            _ => Err(Error::Internal("ProjPatch variant mismatch".into())),
        }
    }
}

pub(super) fn plan_projections(p: &Projections, loras: &[Option<&LoraLayer>], target_dt: Option<Dtype>) -> Result<ProjPatch> {
    match p {
        Projections::Separate(ls) => {
            if ls.len() != loras.len() {
                return Err(Error::Internal("projection count != lora count".into()));
            }
            Ok(ProjPatch::Separate(ls.iter().zip(loras).map(|(l, lo)| plan_linear(l, *lo, target_dt)).collect::<Result<_>>()?))
        }
        Projections::Grouped { .. } => Err(Error::Unsupported("lora-merge does not support grouped mixed-quant projections".into())),
        Projections::Fused { layer, sizes } => {
            if sizes.len() != loras.len() {
                return Err(Error::Internal("fused sizes count != lora count".into()));
            }
            let Linear::Dense { w, bias } = layer else {
                return Err(Error::Internal("plan_projections fused non-dense".into()));
            };
            let nw = if loras.iter().all(Option::is_none) && target_dt.is_none_or(|dt| w.dtype() == dt) {
                None
            } else {
                let mut parts = Vec::with_capacity(sizes.len());
                let mut start = 0usize;
                for (&sz, lo) in sizes.iter().zip(loras) {
                    let sl = w.try_slice(0, start, start + sz)?;
                    parts.push(merge_weight(&sl, *lo, target_dt)?.unwrap_or(sl));
                    start += sz;
                }
                let refs: Vec<&Array> = parts.iter().collect();
                Some(Array::try_concatenate(&refs, 0)?.try_contiguous()?)
            };
            let nb = match bias {
                None => None,
                Some(b) => {
                    let dt_b = target_dt.unwrap_or(b.dtype());
                    let any_ia3_out = loras.iter().flatten().any(|lo| lo.ia3.as_ref().is_some_and(|s| !s.is_feedforward));
                    if any_ia3_out {
                        let mut b_parts = Vec::with_capacity(sizes.len());
                        let mut b_off = 0usize;
                        for (&sz, lo) in sizes.iter().zip(loras) {
                            let b_sl = b.try_slice(0, b_off, b_off + sz)?;
                            let upd = match lo.and_then(|l| l.ia3.as_ref()) {
                                Some(ia3_st) => ia3::merge_ia3_bias(&b_sl, ia3_st, dt_b)?.unwrap_or(b_sl),
                                None if b_sl.dtype() != dt_b => b_sl.try_astype(dt_b)?.try_contiguous()?,
                                None => b_sl,
                            };
                            b_parts.push(upd);
                            b_off += sz;
                        }
                        let refs: Vec<&Array> = b_parts.iter().collect();
                        Some(Array::try_concatenate(&refs, 0)?.try_contiguous()?)
                    } else if b.dtype() != dt_b {
                        Some(b.try_astype(dt_b)?.try_contiguous()?)
                    } else {
                        None
                    }
                }
            };
            Ok(ProjPatch::Fused(LinPatch { w: nw, bias: nb }))
        }
    }
}

pub(super) struct NormPatch {
    pub(super) weight: Option<Array>,
    pub(super) zc_raw: Option<Array>,
}

impl NormPatch {
    pub(super) fn collect<'a>(&'a self, out: &mut Vec<&'a Array>) {
        if let Some(w) = &self.weight {
            out.push(w);
        }
        if let Some(r) = &self.zc_raw {
            out.push(r);
        }
    }

    pub(super) fn apply(self, dst: &mut RmsNorm) {
        if let Some(r) = self.zc_raw {
            dst.zc_raw = Some(r);
        }
        if let Some(w) = self.weight {
            dst.weight = w;
        }
    }
}

pub(super) fn plan_norm(n: &RmsNorm, target_dt: Option<Dtype>) -> Result<NormPatch> {
    let Some(dt) = target_dt else {
        return Ok(NormPatch { weight: None, zc_raw: None });
    };
    match &n.zc_raw {
        Some(raw) if raw.dtype() != dt => {
            let nr = raw.try_astype(dt)?.try_contiguous()?;
            let nw = nr.try_astype(Dtype::F32)?.try_binary(&Array::scalar(1.0, nr.device())?, BinaryOp::Add)?.try_contiguous()?;
            Ok(NormPatch { weight: Some(nw), zc_raw: Some(nr) })
        }
        Some(_) => Ok(NormPatch { weight: None, zc_raw: None }),
        None if n.weight.dtype() != dt => Ok(NormPatch { weight: Some(n.weight.try_astype(dt)?.try_contiguous()?), zc_raw: None }),
        None => Ok(NormPatch { weight: None, zc_raw: None }),
    }
}

pub(super) enum MixerPatch {
    Attention {
        qkv: ProjPatch,
        o: LinPatch,
        q_norm: Option<NormPatch>,
        k_norm: Option<NormPatch>,
    },
    Linear {
        proj: ProjPatch,
        out: LinPatch,
        conv_w: Option<(Array, Vec<Array>)>,
        dt_bias: Option<(Array, Array)>,
        ones: Option<Array>,
    },
}

pub(super) enum FfnPatch {
    Dense {
        gate_up: ProjPatch,
        down: LinPatch,
    },
    Moe {
        router: LinPatch,
        gate: Option<Array>,
        up: Option<Array>,
        down: Option<Array>,
        shared_gu: Option<ProjPatch>,
        shared_down: Option<LinPatch>,
        shared_gate: Option<LinPatch>,
    },
}

pub(super) struct BlockPatch {
    pub(super) input_norm: NormPatch,
    pub(super) post_attn_norm: NormPatch,
    pub(super) mixer: MixerPatch,
    pub(super) ffn: FfnPatch,
}
