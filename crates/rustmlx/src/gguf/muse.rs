//! Muse-Glimmer (`general.architecture = "muse-glimmer"`) GGUF metadata parser and per-layer
//! `attn_gate` / post-norm loader (`docs/FP_CONTRACT_MUSE_GLIMMER.md`).

use super::model::md_err;
use super::{Gguf, SUPPORTED_QUANT, Value};
use crate::muse::{MuseConfig, MuseExtra, MuseLayerExtra, POST_NORM_EPS};
use crate::nn::{Config, Linear, RmsNorm};
use crate::{Array, Dtype, Error, GgufFormat, GgufWeight, Result};

/// Whether `gguf` is a `muse-glimmer`-only tensor handled by [`Gguf::load_muse_extra`] rather than
/// [`crate::nn::LlamaModel::from_weights`].
pub(super) fn is_muse_tensor(gguf: &str, layers: usize) -> bool {
    let Some((l, rest)) = gguf.strip_prefix("blk.").and_then(|r| r.split_once('.')) else {
        return false;
    };
    let Ok(i) = l.parse::<usize>() else { return false };
    if i >= layers || l != i.to_string() {
        return false;
    }
    matches!(rest, "attn_gate.weight" | "post_attention_norm.weight" | "post_ffw_norm.weight")
}

impl Gguf {
    pub(super) fn muse_config(&self, arch: &str, num_layers: usize, rope_theta: f64) -> Result<MuseConfig> {
        let k = |s: &str| format!("{arch}.{s}");
        let sliding_window = self
            .usize_key(&k("attention.sliding_window"))?
            .ok_or_else(|| md_err(format!("missing {}", k("attention.sliding_window"))))?;
        let is_swa = match self.get(&k("attention.sliding_window_pattern")) {
            Some(v) if v.as_array().is_some() => {
                let bs = v
                    .as_array()
                    .and_then(|a| a.as_bools())
                    .ok_or_else(|| md_err(format!("{} must be a boolean array or integer period", k("attention.sliding_window_pattern"))))?;
                if bs.len() < num_layers {
                    return Err(md_err(format!("{} has {} entries, need {num_layers}", k("attention.sliding_window_pattern"), bs.len())));
                }
                bs[..num_layers].to_vec()
            }
            Some(v) => {
                let p = v
                    .as_u64()
                    .and_then(|x| usize::try_from(x).ok())
                    .ok_or_else(|| md_err(format!("{} must be a boolean array or non-negative integer", k("attention.sliding_window_pattern"))))?;
                reference::muse::swa_pattern_from_period(num_layers, p)
            }
            None => reference::muse::swa_pattern_from_period(num_layers, 4),
        };
        if is_swa.iter().any(|&s| s) && sliding_window == 0 {
            return Err(md_err(format!("{} must be >= 1 when SWA layers are active", k("attention.sliding_window"))));
        }
        let rope_freq_base_swa = self.f64_key(&k("rope.freq_base_swa"))?.unwrap_or(rope_theta);
        if !(rope_freq_base_swa.is_finite() && rope_freq_base_swa > 0.0) {
            return Err(md_err(format!("{} must be finite and > 0", k("rope.freq_base_swa"))));
        }
        let logit_scale = match self.get(&k("logit_scale")) {
            None => None,
            Some(Value::F32(s)) if s.is_finite() && *s > 0.0 => Some(*s),
            Some(v) => {
                let s = v.as_f64().ok_or_else(|| md_err(format!("{} must be a float", k("logit_scale"))))? as f32;
                if !(s.is_finite() && s > 0.0) {
                    return Err(md_err(format!("{} must be finite and > 0", k("logit_scale"))));
                }
                Some(s)
            }
        };
        let final_logit_softcapping = match self.f64_key(&k("final_logit_softcapping"))? {
            None => 0.0,
            Some(c) if c.is_finite() && c >= 0.0 => c as f32,
            Some(c) => return Err(md_err(format!("{} ({c}) must be finite and >= 0", k("final_logit_softcapping")))),
        };
        Ok(MuseConfig {
            sliding_window,
            is_swa,
            rope_freq_base_swa,
            post_norm_eps: POST_NORM_EPS,
            logit_scale,
            final_logit_softcapping,
        })
    }

    pub(super) fn load_muse_extra(
        &self,
        c: &Config,
        mu: &MuseConfig,
        act: Dtype,
        f32_residual: bool,
        detach: bool,
    ) -> Result<MuseExtra> {
        let q_out = c.num_heads * c.head_dim;
        let load_linear = |name: &str, out_dim: usize, in_dim: usize| -> Result<(Linear, Option<Array>)> {
            let t = self.need(name)?;
            if t.shape() != [out_dim, in_dim] {
                return Err(Error::Format(format!("{name}: expected shape [{out_dim}, {in_dim}], got {:?}", t.shape())));
            }
            if t.ty.dtype().is_none() {
                let fmt = GgufFormat::from_ggml_type(t.ty.id()).ok_or_else(|| {
                    Error::Unsupported(format!("GGUF tensor {name:?} is {}: supported quantised types are {SUPPORTED_QUANT}", t.ty.name()))
                })?;
                let raw = self.tensor_slice(name, t.offset, t.offset + t.nbytes)?;
                let gw = GgufWeight::from_blocks(raw, fmt, &[out_dim, in_dim], self.device)?;
                Ok((Linear::Gguf { w: gw, bias: None }, None))
            } else {
                let mut a = self.array(name)?;
                if !f32_residual {
                    a = a.try_astype(act)?;
                }
                if detach {
                    a = a.try_copy()?;
                }
                Ok((Linear::Dense { w: a.clone(), bias: None }, Some(a)))
            }
        };
        let load_norm = |name: &str, dim: usize, eps: f32| -> Result<(RmsNorm, Array)> {
            let t = self.need(name)?;
            if t.shape() != [dim] || t.ty.dtype().is_none() {
                return Err(Error::Format(format!("{name}: expected 1-D float [{dim}], got {:?} {}", t.shape(), t.ty.name())));
            }
            let mut w = self.array(name)?;
            if f32_residual {
                w = w.try_astype(Dtype::F32)?;
            }
            if detach {
                w = w.try_copy()?;
            }
            Ok((RmsNorm { weight: w.clone(), eps, zc_raw: None }, w))
        };

        let mut layers = Vec::with_capacity(c.num_layers);
        let mut to_eval = Vec::new();
        for i in 0..c.num_layers {
            // Fail closed if required QK-norms are missing on any Muse-Glimmer layer
            for qkn in [format!("blk.{i}.attn_q_norm.weight"), format!("blk.{i}.attn_k_norm.weight")] {
                let qt = self.need(&qkn)?;
                if qt.shape() != [c.head_dim] || qt.ty.dtype().is_none() {
                    return Err(Error::Format(format!("{qkn}: expected 1-D float [{}], got {:?} {}", c.head_dim, qt.shape(), qt.ty.name())));
                }
            }
            let (attn_gate, ag_arr) = load_linear(&format!("blk.{i}.attn_gate.weight"), q_out, c.hidden_size)?;
            if let Some(a) = ag_arr {
                to_eval.push(a);
            }
            let (post_attn_norm, pan_w) = load_norm(&format!("blk.{i}.post_attention_norm.weight"), c.hidden_size, mu.post_norm_eps)?;
            let (post_ffn_norm, pfn_w) = load_norm(&format!("blk.{i}.post_ffw_norm.weight"), c.hidden_size, mu.post_norm_eps)?;
            to_eval.push(pan_w);
            to_eval.push(pfn_w);
            layers.push(MuseLayerExtra { attn_gate: Some(attn_gate), post_attn_norm, post_ffn_norm });
        }
        if !to_eval.is_empty() {
            let refs: Vec<&Array> = to_eval.iter().collect();
            crate::eval(&refs)?;
        }
        Ok(MuseExtra { config: mu.clone(), layers })
    }
}
