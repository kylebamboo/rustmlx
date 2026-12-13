//! Mixture-of-experts files (llama.cpp architectures `qwen3moe`, `qwen2moe`, `qwen35moe`,
//! `qwen4exp`, `llama4`): the MoE configuration from llama.cpp's keys and the expert tensor
//! names (docs/moe.md, "GGUF files").
//!
//! Keys (llama.cpp `llama-arch.cpp`, read by `llama_model::load_hparams`):
//! `{arch}.expert_count` (E), `{arch}.expert_used_count` (k), `{arch}.expert_feed_forward_length`
//! (the expert width; llama.cpp's fallback when absent: `feed_forward_length / k`),
//! `{arch}.expert_shared_feed_forward_length` (shared expert; its tensors decide),
//! `{arch}.expert_weights_norm` (renormalise the selected weights; written by the converter for
//! some architectures only). llama.cpp's `qwen3moe` / `qwen35moe` / `qwen4exp` graphs renormalise
//! by default and `qwen2moe` / `llama4` do not: we follow the key where present, else that default.
//! Refused: `expert_gating_func` other than softmax (1) on Qwen-MoE or sigmoid (2) on `llama4`,
//! `expert_weights_scale` other than 0/1, `expert_group_count` > 1 (grouped selection).
//!
//! Tensors: `blk.N.ffn_gate_inp` (router [E, D]), `ffn_{gate,up,down}_exps` ([E, I, D], [E, I,
//! D], [E, D, I]: one tensor per projection, any supported type; block-quantised ones load as
//! [`crate::moe::Experts::Gguf`]), `ffn_{gate,up,down}_shexp` and `ffn_gate_inp_shexp` (the
//! shared expert and its gate, `{n_embd}` in llama.cpp, [1, D] here). A layer without
//! `ffn_gate_inp` is dense (`mlp_only_layers`).

use super::Gguf;
use super::model::{Arch, md_err};
use crate::moe::{MAX_EXPERTS, MoeConfig};
use crate::{Error, Result};

impl Gguf {
    /// The MoE configuration of a `qwen3moe` / `qwen2moe` file with `layers` layers and
    /// `feed_forward_length` `ff` (if present).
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
        let sigmoid_pre_input = match self.usize_key(&k("expert_gating_func"))? {
            Some(1) if arch != Arch::Llama4 && !arch.is_inkling2() => false,
            Some(2) if arch == Arch::Llama4 => true,
            Some(2) if arch.is_inkling2() => false,
            Some(g) => return Err(Error::Unsupported(format!("GGUF expert_gating_func {g} on {name} (expected softmax=1, or sigmoid=2 on llama4/inkling2)"))),
            None => arch == Arch::Llama4,
        };
        if let Some(s) = self.f64_key(&k("expert_weights_scale"))?
            && !arch.is_inkling2()
            && s != 0.0
            && s != 1.0
        {
            return Err(Error::Unsupported(format!("GGUF expert_weights_scale {s}")));
        }
        if self.usize_key(&k("expert_group_count"))?.is_some_and(|g| g > 1) {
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
            None => ff.map(|f| f / used).filter(|&w| w > 0).ok_or_else(|| md_err(format!("missing {}", k("expert_feed_forward_length"))))?,
        };
        let norm = match self.get(&k("expert_weights_norm")) {
            Some(v) => v.as_bool().ok_or_else(|| md_err("expert_weights_norm must be a bool"))?,
            None => matches!(arch, Arch::Qwen3Moe | Arch::Qwen35Moe | Arch::Qwen4Exp | Arch::Inkling2 | Arch::Inkling2Loop),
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
        _ => return None,
    })
}
