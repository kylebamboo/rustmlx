//! Mixture-of-experts files (GGUF reference architectures `qwen3moe`, `qwen2moe`, `qwen35moe`,
//! `qwen4exp`, `llama4`, `inkling2` / `inkling2_loop`, `deepseek2` (incl. `glm_moe_dsa`,
//! `glm4_moe_lite`), `glm5next`, `kimi-linear`, `gpt-oss`, and Mixtral-style `llama` with `expert_count > 0`):
//! the MoE configuration from the GGUF reference's keys and the expert tensor names (docs/moe.md,
//! "GGUF files").
//!
//! Keys (as the GGUF reference names and reads them):
//! `{arch}.expert_count` (E), `{arch}.expert_used_count` (k), `{arch}.expert_feed_forward_length`
//! (the expert width; the GGUF reference's fallback when absent: `feed_forward_length / k`),
//! `{arch}.expert_shared_feed_forward_length` (shared expert; its tensors decide),
//! `{arch}.expert_weights_norm` (renormalise the selected weights; written by the converter for
//! some architectures only). The GGUF reference's `qwen3moe` / `qwen35moe` / `qwen4exp` / Mixtral `llama` /
//! `inkling2` graphs renormalise by default and the others do not: we follow the key where present,
//! else that default.
//! `expert_gating_func`: softmax (1) on every architecture but `llama4` / `inkling2`; sigmoid (2)
//! on `llama4` (pre-input sigmoid; also the default when absent), `inkling2` (its own biased-sigmoid
//! router, `crate::inkling2`) and `deepseek2` / `glm5next` / `kimi-linear` (V3 sigmoid routing); softmax-weight (3) on `gpt-oss`.
//! `expert_weights_scale` > 0 is the V3 routed scaling factor on `deepseek2` / `glm5next` and
//! ignored on `inkling2`; elsewhere only 0/1. `expert_group_count` > 1 (grouped selection) is
//! accepted on `deepseek2` / `glm5next` only. Everything else is refused.
//!
//! Tensors: `blk.N.ffn_gate_inp` (router [E, D]), `ffn_{gate,up,down}_exps` ([E, I, D], [E, I,
//! D], [E, D, I]: one tensor per projection, any supported type; block-quantised ones load as
//! [`crate::moe::Experts::Gguf`]), `ffn_{gate,up,down}_shexp` and `ffn_gate_inp_shexp` (the
//! shared expert and its gate, `{n_embd}` in the GGUF reference, [1, D] here). A layer without
//! `ffn_gate_inp` is dense (`mlp_only_layers`).

use super::Gguf;
use super::config::{Arch, md_err};
use crate::moe::{MAX_EXPERTS, MoeConfig};
use crate::{Error, Result};

impl Gguf {
    /// The MoE configuration of an MoE file of architecture `arch` (any listed in the module
    /// docs) with `layers` layers and `feed_forward_length` `ff` (if present).
    pub(super) fn moe_config(&self, arch: Arch, name: &str, layers: usize, ff: Option<usize>) -> Result<MoeConfig> {
        let k = |s: &str| format!("{name}.{s}");
        let num_experts = self.usize_key(&k("expert_count"))?.filter(|&e| e > 0).ok_or_else(|| md_err(format!("missing {}", k("expert_count"))))?;
        if num_experts > MAX_EXPERTS {
            return Err(Error::Unsupported(format!("GGUF: {num_experts} experts (at most {MAX_EXPERTS})")));
        }
        let used = self.usize_key(&k("expert_used_count"))?.ok_or_else(|| md_err(format!("missing {}", k("expert_used_count"))))?;
        if used == 0 || used > num_experts {
            return Err(md_err(format!("expert_used_count {used} with {num_experts} experts")));
        }
        let (sigmoid_pre_input, sigmoid_routing) = match self.usize_key(&k("expert_gating_func"))? {
            Some(1) if !matches!(arch, Arch::Llama4 | Arch::KimiLinear | Arch::MiniCpm5Moe) && !arch.is_inkling2() => (false, false),
            // SOFTMAX_WEIGHT (softmax over the selected logits), applied by crate::gpt_oss
            Some(3) if arch == Arch::GptOss => (false, false),
            Some(2) if arch == Arch::Llama4 => (true, false),
            Some(2) if arch.is_inkling2() => (false, false),
            Some(2) if matches!(arch, Arch::DeepSeek2 | Arch::Glm5Next | Arch::KimiLinear | Arch::MiniCpm5Moe) => (false, true),
            Some(g) => return Err(Error::Unsupported(format!("GGUF expert_gating_func {g} on {name} (expected softmax=1, sigmoid=2 on llama4/inkling2/deepseek2/glm5next/kimi-linear (sigmoid only), or softmax-weight=3 on gpt-oss)"))),
            // the reference loader requires this key on Kimi-Linear (no default; its converter writes it
            // from `moe_router_activation_func`): a file without it was not converted by that path
            None if arch == Arch::MiniCpm5Moe => (false, true),
            None if arch == Arch::KimiLinear => return Err(md_err(format!("missing {} (required on {name})", k("expert_gating_func")))),
            None => (arch == Arch::Llama4, false),
        };
        let routed_scaling_factor = match self.f64_key(&k("expert_weights_scale"))? {
            Some(s) if matches!(arch, Arch::DeepSeek2 | Arch::Glm5Next | Arch::KimiLinear | Arch::MiniCpm5Moe) && s > 0.0 => s as f32,
            Some(s) if !arch.is_inkling2() && s != 0.0 && s != 1.0 => {
                return Err(Error::Unsupported(format!("GGUF expert_weights_scale {s}")));
            }
            _ => 1.0f32,
        };
        let n_group = self.usize_key(&k("expert_group_count"))?.unwrap_or(1).max(1);
        let topk_group = self.usize_key(&k("expert_group_used_count"))?.unwrap_or(1).max(1);
        if n_group > 1 && !matches!(arch, Arch::DeepSeek2 | Arch::Glm5Next | Arch::KimiLinear) {
            return Err(Error::Unsupported("GGUF grouped expert selection (expert_group_count > 1)".into()));
        }
        let width_val = if arch.is_inkling2() {
            self.uniform_usize_key(&k("expert_feed_forward_length"), Some(layers))?
        } else {
            self.usize_key(&k("expert_feed_forward_length"))?
        };
        let width = match width_val {
            Some(w) if w > 0 => w,
            Some(_) => return Err(md_err(format!("{} must be positive", k("expert_feed_forward_length")))),
            // Mixtral (`general.architecture = "llama"` with `expert_count > 0`) writes the per-expert
            // width directly in `llama.feed_forward_length` without `llama.expert_feed_forward_length`.
            None if arch == Arch::Llama => ff.filter(|&w| w > 0).ok_or_else(|| md_err(format!("missing {}", k("feed_forward_length"))))?,
            None => ff.map(|f| f / used).filter(|&w| w > 0).ok_or_else(|| md_err(format!("missing {}", k("expert_feed_forward_length"))))?,
        };
        let norm = match self.get(&k("expert_weights_norm")) {
            // the reference always renormalises Kimi-Linear's top-k and its converter writes no such key,
            // so absence is the reference behaviour; an explicit `false` is not one it can reproduce
            Some(v) if arch == Arch::KimiLinear && v.as_bool() == Some(false) => {
                return Err(Error::Unsupported(format!("{} = false on {name} (the reference always renormalises the selected weights)", k("expert_weights_norm"))));
            }
            Some(v) => v.as_bool().ok_or_else(|| md_err("expert_weights_norm must be a bool"))?,
            None => matches!(arch, Arch::Llama | Arch::Qwen3Moe | Arch::Qwen35Moe | Arch::Qwen4Exp | Arch::Inkling2 | Arch::Inkling2Loop | Arch::KimiLinear | Arch::MiniCpm5Moe),
        };
        let decoder_sparse_step = self.usize_key(&k("interleave_moe_layer_step"))?.unwrap_or(1).max(1);
        let mlp_only_layers = (0..layers).filter(|i| self.info(&format!("blk.{i}.ffn_gate_inp.weight")).is_none()).collect();
        let tensor_shared = (0..layers)
            .find_map(|i| self.info(&format!("blk.{i}.ffn_gate_shexp.weight")).and_then(|t| t.shape().first().copied()))
            .filter(|&w| w > 0);
        let meta_shared = self.usize_key(&k("expert_shared_feed_forward_length"))?.filter(|&w| w > 0);
        if let (Some(ms), Some(ts)) = (meta_shared, tensor_shared)
            && ms != ts
        {
            return Err(md_err(format!("{} is {ms}, but ffn_gate_shexp has {ts} rows", k("expert_shared_feed_forward_length"))));
        }
        Ok(MoeConfig {
            num_experts,
            num_experts_per_tok: used,
            moe_intermediate_size: width,
            shared_intermediate_size: tensor_shared,
            norm_topk_prob: norm,
            decoder_sparse_step,
            mlp_only_layers,
            sigmoid_pre_input,
            v3_routing: crate::moe::V3RoutingConfig {
                sigmoid_routing,
                routed_scaling_factor,
                n_group,
                topk_group,
            },
        })
    }
}

/// The Hugging Face (mlx-lm packed) module of an MoE per-layer tensor `part`.
pub(super) fn hf_module(part: &str) -> Option<&'static str> {
    Some(match part {
        "ffn_gate_inp" => "mlp.gate",
        "ffn_gate_exps" => "mlp.switch_mlp.gate_proj",
        "ffn_up_exps" => "mlp.switch_mlp.up_proj",
        "ffn_down_exps" => "mlp.switch_mlp.down_proj",
        "ffn_gate_shexp" => "mlp.shared_expert.gate_proj",
        "ffn_up_shexp" => "mlp.shared_expert.up_proj",
        "ffn_down_shexp" => "mlp.shared_expert.down_proj",
        "ffn_gate_inp_shexp" => "mlp.shared_expert_gate",
        "exp_probs_b" => "mlp.exp_probs_b",
        _ => return None,
    })
}

/// Hugging Face module name for `phi3` / Phi-4 fused QKV and Gate+Up GGUF tensors.
pub(super) fn phi3_hf_module(base: &str, suffix: Option<&str>) -> Option<String> {
    let s = suffix.filter(|&s| s == "weight" || s == "bias")?;
    let m = match base {
        "attn_qkv" => "self_attn.qkv_proj",
        "ffn_up" => "mlp.gate_up_proj",
        _ => return None,
    };
    Some(format!("{m}.{s}"))
}

/// Whether `name` is a legacy split per-expert GGUF tensor `blk.{i}.ffn_{gate,up,down}.{e}.weight`.
pub(super) fn parse_split_expert(name: &str, layers: usize) -> Option<(usize, &'static str, usize)> {
    let rest = name.strip_prefix("blk.")?;
    let (l_str, tail) = rest.split_once('.')?;
    let layer = l_str.parse::<usize>().ok().filter(|&i| i < layers && l_str == i.to_string())?;
    let (part, tail2) = tail.split_once('.')?;
    let proj = match part {
        "ffn_gate" => "gate_proj",
        "ffn_up" => "up_proj",
        "ffn_down" => "down_proj",
        _ => return None,
    };
    let (e_str, suffix) = tail2.split_once('.')?;
    if suffix != "weight" {
        return None;
    }
    let exp = e_str.parse::<usize>().ok().filter(|&e| e_str == e.to_string())?;
    Some((layer, proj, exp))
}

impl Gguf {
    /// Stack legacy split per-expert GGUF tensors `blk.{i}.ffn_{gate,up,down}.{0..E}.weight`
    /// into 3-D `model.layers.{i}.mlp.switch_mlp.{gate,up,down}_proj.weight` entries.
    pub(super) fn load_split_moe_experts(
        &self,
        mc: &super::ModelConfig,
        act: crate::Dtype,
        f32_residual: bool,
        arrays: &mut std::collections::HashMap<String, crate::Array>,
        quantised: &mut std::collections::HashMap<String, crate::GgufWeight>,
    ) -> Result<()> {
        let Some(moe) = &mc.config.moe else { return Ok(()) };
        let num_layers = mc.config.num_layers;
        let num_experts = moe.num_experts;
        for t in self.tensors() {
            if let Some((_, _, e)) = parse_split_expert(&t.name, num_layers)
                && e >= num_experts
            {
                return Err(Error::Format(format!(
                    "GGUF tensor {:?}: expert index {e} >= expert_count {num_experts}",
                    t.name
                )));
            }
        }
        for i in 0..num_layers {
            if !moe.is_sparse(i) {
                continue;
            }
            for (gg_part, hf_proj) in [("ffn_gate", "gate_proj"), ("ffn_up", "up_proj"), ("ffn_down", "down_proj")] {
                let first_name = format!("blk.{i}.{gg_part}.0.weight");
                let Some(t0) = self.info(&first_name) else { continue };
                let hf_key = format!("model.layers.{i}.mlp.switch_mlp.{hf_proj}.weight");
                if arrays.contains_key(&hf_key) || quantised.contains_key(&hf_key) {
                    return Err(Error::Format(format!(
                        "GGUF layer {i} mixes packed {gg_part}_exps and split {gg_part}.N.weight"
                    )));
                }
                let s0 = t0.shape();
                if s0.len() != 2 {
                    return Err(Error::Format(format!("{first_name} has shape {s0:?}, expected 2-D")));
                }
                if t0.ty.dtype().is_none() {
                    let fmt = crate::GgufFormat::from_ggml_type(t0.ty.id()).ok_or_else(|| {
                        Error::Unsupported(format!(
                            "GGUF tensor {first_name:?} is {}: supported quantised types are {}",
                            t0.ty.name(),
                            super::SUPPORTED_QUANT
                        ))
                    })?;
                    let mut raw = Vec::with_capacity(num_experts * t0.nbytes);
                    for e in 0..num_experts {
                        let en = format!("blk.{i}.{gg_part}.{e}.weight");
                        let te = self.need(&en)?;
                        if te.ty != t0.ty || te.shape() != s0 {
                            return Err(Error::Format(format!(
                                "{en} has {:?} {}, expected {s0:?} {}",
                                te.shape(),
                                te.ty.name(),
                                t0.ty.name()
                            )));
                        }
                        self.refuse_tensor_scale(&en)?;
                        raw.extend_from_slice(self.tensor_slice(&en, te.offset, te.offset + te.nbytes)?);
                        self.release_tensor_bytes(&en, te.offset, te.offset + te.nbytes)?;
                    }
                    quantised.insert(hf_key, crate::GgufWeight::from_blocks(&raw, fmt, &[num_experts, s0[0], s0[1]], self.device)?);
                } else {
                    let mut parts = Vec::with_capacity(num_experts);
                    for e in 0..num_experts {
                        let en = format!("blk.{i}.{gg_part}.{e}.weight");
                        let te = self.need(&en)?;
                        if te.ty != t0.ty || te.shape() != s0 {
                            return Err(Error::Format(format!(
                                "{en} has {:?} {}, expected {s0:?} {}",
                                te.shape(),
                                te.ty.name(),
                                t0.ty.name()
                            )));
                        }
                        let mut a = self.array(&en)?.try_reshape(&[1, s0[0], s0[1]])?;
                        if !f32_residual {
                            a = a.try_astype(act)?;
                        }
                        parts.push(a);
                    }
                    let refs: Vec<&crate::Array> = parts.iter().collect();
                    arrays.insert(hf_key, crate::Array::try_concatenate(&refs, 0)?);
                }
            }
        }
        Ok(())
    }
}
