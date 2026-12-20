//! Model configuration: `Arch`, `RopeScaling`, `ModelConfig`, `GgufLoadOptions` and `Gguf::model_config`.

use super::{Gguf, Value};
use crate::nn::Config;
use crate::{Error, Result};

// ---- model configuration -------------------------------------------------------------

/// Architectures [`Gguf::load_model`] maps onto [`LlamaModel`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Arch {
    Llama,
    Qwen2,
    Qwen3,
    Qwen3Moe,
    Qwen2Moe,
    Qwen35,
    Qwen35Moe,
    Qwen4Exp,
    Llama4,
    Inkling2,
    Inkling2Loop,
    MuseGlimmer,
    Gemma4,
    Phi3,
    DeepSeek2,
    Glm5Next,
    KimiLinear,
    GptOss,
    NemotronH,
    NemotronHMoe,
    Nanbeige,
    MiniCpm5Moe,
    Lfm2,
    Lfm2Moe,
}

/// The GGUF reference's `general.architecture` names, in [`Arch`] order (each has a partial-RoPE factor
/// in `rope::DEFAULT_PARTIAL_FACTORS`).
const ARCH_NAMES: [(&str, Arch); 31] = [
    ("llama", Arch::Llama),
    ("mistral3", Arch::Llama),
    ("ministral3", Arch::Llama),
    ("qwen2", Arch::Qwen2),
    ("qwen3", Arch::Qwen3),
    ("qwen3moe", Arch::Qwen3Moe),
    ("qwen2moe", Arch::Qwen2Moe),
    ("qwen35", Arch::Qwen35),
    ("qwen35moe", Arch::Qwen35Moe),
    ("qwen4exp", Arch::Qwen4Exp),
    ("llama4", Arch::Llama4),
    ("inkling2", Arch::Inkling2),
    ("inkling2_loop", Arch::Inkling2Loop),
    ("muse-glimmer", Arch::MuseGlimmer),
    ("gemma4", Arch::Gemma4),
    ("phi3", Arch::Phi3),
    ("deepseek2", Arch::DeepSeek2),
    ("kimi_k2", Arch::DeepSeek2),
    ("mistral4", Arch::DeepSeek2),
    ("glm_moe_dsa", Arch::DeepSeek2),
    ("glm4_moe_lite", Arch::DeepSeek2),
    ("glm5next", Arch::Glm5Next),
    ("glm5-next", Arch::Glm5Next),
    ("kimi-linear", Arch::KimiLinear),
    ("gpt-oss", Arch::GptOss),
    ("nemotron_h", Arch::NemotronH),
    ("nemotron_h_moe", Arch::NemotronHMoe),
    ("nanbeige", Arch::Nanbeige),
    ("minicpm5_moe", Arch::MiniCpm5Moe),
    ("lfm2", Arch::Lfm2),
    ("lfm2moe", Arch::Lfm2Moe),
];

/// Mistral Small 4's YaRN `original_max_position_embeddings`, also the query temperature's bucket length.
const MISTRAL4_YARN_ORIGINAL: u64 = 8192;

/// Mistral Small 4's Llama-4 query temperature `beta` (`rope_parameters.llama_4_scaling_beta`,
/// 0.1 on every released checkpoint) when a `mistral4` file lacks `attention.temperature_scale`:
/// the reference converter does not write the key although the Hugging Face model applies the
/// scale from position 8192 on, so an absent key means 0.1 there, not "no scaling".
fn mistral4_default_temp_scale(name: &str, rs: &RopeScaling) -> Option<f64> {
    (name == "mistral4" && rs.kind.as_deref() == Some("yarn")).then_some(0.1)
}

impl Arch {
    /// The canonical `general.architecture` name.
    pub fn name(self) -> &'static str {
        ARCH_NAMES.iter().find(|(_, a)| *a == self).map_or("", |&(n, _)| n)
    }

    /// Whether the architecture is Nemotron-H (`nemotron_h` / `nemotron_h_moe`).
    pub fn is_nemotron_h(self) -> bool {
        matches!(self, Arch::NemotronH | Arch::NemotronHMoe)
    }

    /// Whether the architecture is LFM2 (`lfm2` / `lfm2moe`).
    pub fn is_lfm2(self) -> bool {
        matches!(self, Arch::Lfm2 | Arch::Lfm2Moe)
    }

    fn from_name(name: &str) -> Option<Arch> {
        ARCH_NAMES.iter().find(|(n, _)| *n == name).map(|&(_, a)| a)
    }

    /// Single canonical supported-architecture check for GGUF `general.architecture` tags.
    pub fn check_supported(name: &str) -> Result<Arch> {
        if let Some(arch) = Self::from_name(name) {
            return Ok(arch);
        }
        let supported = ARCH_NAMES.iter().map(|(n, _)| *n).collect::<Vec<_>>().join(", ");
        let hint = if name == "qwen4" { "; expected the GGUF reference's \"qwen4exp\" tag" } else { "" };
        Err(Error::Unsupported(format!(
            "unsupported GGUF architecture {name:?}{hint} (supported: {supported})"
        )))
    }

    /// Whether the architecture has sparse MoE layers.
    pub fn is_moe(self) -> bool {
        matches!(self, Arch::Qwen3Moe | Arch::Qwen2Moe | Arch::Qwen35Moe | Arch::Qwen4Exp | Arch::Llama4 | Arch::Inkling2 | Arch::Inkling2Loop | Arch::DeepSeek2 | Arch::Glm5Next | Arch::KimiLinear | Arch::GptOss | Arch::MiniCpm5Moe)
    }

    /// Whether the architecture is `inkling2` or `inkling2_loop`.
    pub fn is_inkling2(self) -> bool {
        matches!(self, Arch::Inkling2 | Arch::Inkling2Loop)
    }

    /// Whether the architecture has Qwen3.5/Qwen4 Gated DeltaNet + gated partial-RoPE attention layers.
    pub fn is_hybrid(self) -> bool {
        matches!(self, Arch::Qwen35 | Arch::Qwen35Moe | Arch::Qwen4Exp)
    }
}

/// RoPE scaling metadata, recorded as found (`{arch}.rope.scaling.*`, the older
/// `{arch}.rope.scale_linear`, and a `rope_freqs.weight` tensor, which is how the GGUF reference's
/// converter stores Llama-3.1 frequency factors).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RopeScaling {
    pub kind: Option<String>,
    pub factor: Option<f64>,
    pub original_context_length: Option<u64>,
    pub attn_factor: Option<f64>,
    pub yarn_beta_fast: Option<f64>,
    pub yarn_beta_slow: Option<f64>,
    pub yarn_log_mul: Option<f64>,
    pub finetuned: Option<bool>,
    pub scale_linear: Option<f64>,
    /// A `rope_freqs.weight` tensor exists.
    pub freq_factors: bool,
}

impl RopeScaling {
    /// Whether the scaling leaves plain RoPE unchanged.
    pub fn is_identity(&self) -> bool {
        let kind_ok = match self.kind.as_deref() {
            None | Some("none") => true,
            Some("linear") => self.factor.is_none_or(|f| f == 1.0),
            Some(_) => false,
        };
        kind_ok && self.scale_linear.is_none_or(|s| s == 1.0) && !self.freq_factors
    }
}

/// Hyper-parameters of a GGUF model.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelConfig {
    pub arch: Arch,
    /// The decoder configuration ([`Config::quantization`] is always `None`; tied
    /// embeddings = no `output.weight` tensor).
    pub config: Config,
    /// `{arch}.context_length` (training context), if present.
    pub context_length: Option<u64>,
    pub rope_scaling: RopeScaling,
    /// Multi-token-prediction blocks stored after the decoder (`{arch}.nextn_predict_layers`):
    /// not loaded.
    pub mtp_layers: usize,
    /// Qwen4 (`qwen4exp`) hyper-connection, QSA indexer, and PLE hyper-parameters.
    pub qwen4: Option<crate::qwen4::Qwen4Config>,
    /// Llama 4 (`llama4`) iRoPE and attention temperature hyper-parameters.
    pub llama4: Option<crate::llama4::Llama4Config>,
    /// Inkling 2 (`inkling2` / `inkling2_loop`) relative-attention, shortconv, and loop schedule.
    pub inkling2: Option<crate::inkling2::Inkling2Config>,
    /// Muse-Glimmer (`muse-glimmer`) 3:1 SWA + RoPE/NoPE schedule and logit scaling / softcap.
    pub muse: Option<crate::muse::MuseConfig>,
    /// Gemma 4 (`gemma4`) 5:1 SWA / global `k_eq_v` attention and optional parallel MoE config.
    pub gemma4: Option<crate::gemma4::Gemma4Config>,
    /// DeepSeek-V2 / V3 / R1 & Kimi K2 (`deepseek2` / `kimi_k2`) native MLA config.
    pub deepseek2: Option<crate::deepseek2::DeepSeek2Config>,
    /// GLM-5.3 / `Glm5Next` (`glm5next` / `glm5-next`) hybrid 3:1 KDA + DSA + 4-stream mHC config,
    /// or the Kimi-Linear (`kimi-linear`) KDA + NoPE MLA hybrid, which shares the decoder.
    pub glm5: Option<crate::glm5::Glm5Config>,
    /// gpt-oss (`gpt-oss`) sliding-window pattern and expert geometry.
    pub gpt_oss: Option<crate::gpt_oss::GptOssConfig>,
    /// Nemotron-H (`nemotron_h` / `nemotron_h_moe`) block kinds, Mamba2 and routing hyper-parameters.
    pub nemotron_h: Option<crate::nemotron_h::NemotronHConfig>,
    /// Nanbeige (`nanbeige`) looped-stack schedule.
    pub nanbeige: Option<crate::nanbeige::NanbeigeLoop>,
}

/// Opt-in loading mode for [`Gguf::load_model_with`] (`docs/FP_CONTRACT_GGUF_F32_RESIDUAL.md`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct GgufLoadOptions {
    /// Run an `F32` residual stream while keeping 2-D and 3-D `F16`/`BF16` projection and expert
    /// weights in their native file dtype (`--f32-residual`).
    pub f32_residual: bool,
    /// Leave DeepSeek2 / GLM / GLM-5 `nextn` MTP blocks unloaded (their weights, which include a
    /// full MoE layer on DeepSeek-V3, are then neither mapped into the model nor counted in
    /// [`crate::nn::LlamaModel::weight_bytes`]). Set it when MTP will not run: `--mtp 0`,
    /// `--draft-model`, or a static adapter.
    pub skip_mtp: bool,
}

pub(super) fn md_err(m: impl std::fmt::Display) -> Error {
    Error::Format(format!("GGUF metadata: {m}"))
}

impl Gguf {
    pub(super) fn usize_key(&self, key: &str) -> Result<Option<usize>> {
        match self.get(key) {
            None => Ok(None),
            Some(v) => v.as_u64().and_then(|x| usize::try_from(x).ok()).map(Some).ok_or_else(|| {
                if v.as_array().is_some() {
                    Error::Unsupported(format!("GGUF metadata: {key} is an array (per-layer values are not supported)"))
                } else {
                    md_err(format!("{key} must be a non-negative integer, got {}", v.type_name()))
                }
            }),
        }
    }

    pub(super) fn f64_key(&self, key: &str) -> Result<Option<f64>> {
        match self.get(key) {
            None => Ok(None),
            Some(v) => v.as_f64().map(Some).ok_or_else(|| md_err(format!("{key} must be a float, got {}", v.type_name()))),
        }
    }

    /// The model hyper-parameters (`general.architecture` one of [`Arch`]'s: `llama`, `llama4`,
    /// `qwen2`, `qwen3`, `qwen3moe`, `qwen2moe`, `qwen35`, `qwen35moe`, `qwen4exp`). Missing keys follow the GGUF reference's defaults where it has one (RoPE base
    /// 10000, KV heads = heads, head dim = hidden / heads); scaling is recorded, not
    /// judged (see [`Gguf::load_model`]).
    /// Validate `general.architecture` against [`Arch`]'s contracted set before loading tokenizer or weights.
    pub fn check_arch(&self) -> Result<Arch> {
        let name = self.get("general.architecture").and_then(Value::as_str).ok_or_else(|| md_err("missing general.architecture"))?;
        Arch::check_supported(name)
    }

    pub fn model_config(&self) -> Result<ModelConfig> {
        let name = self.get("general.architecture").and_then(Value::as_str).ok_or_else(|| md_err("missing general.architecture"))?;
        let arch = Arch::check_supported(name)?;
        if arch.is_nemotron_h() {
            return self.nemotron_h_config(arch, name);
        }
        if arch.is_lfm2() {
            return self.lfm2_config(arch, name);
        }
        let k = |s: &str| format!("{name}.{s}");
        let need = |s: &str| self.usize_key(&k(s))?.ok_or_else(|| md_err(format!("missing {}", k(s))));
        let hidden_size = need("embedding_length")?;
        let mtp_layers = self.usize_key(&k("nextn_predict_layers"))?.unwrap_or(0);
        let num_layers = need("block_count")?.checked_sub(mtp_layers).filter(|&l| l > 0).ok_or_else(|| md_err("block_count must exceed nextn_predict_layers"))?;
        let num_heads = if arch.is_inkling2() {
            self.uniform_usize_key(&k("attention.head_count"), Some(num_layers))?
                .ok_or_else(|| md_err(format!("missing {}", k("attention.head_count"))))?
        } else {
            need("attention.head_count")?
        };
        if num_heads == 0 || hidden_size == 0 {
            return Err(md_err("embedding_length and attention.head_count must be positive"));
        }
        let g4_kv_heads = if arch == Arch::Gemma4 {
            Some(self.gemma4_kv_heads(name, num_layers, num_heads)?)
        } else {
            None
        };
        let num_kv_heads = if let Some(ref kv_list) = g4_kv_heads {
            kv_list[0]
        } else if arch == Arch::KimiLinear {
            num_heads // per-layer `head_count_kv` marks the KDA layers; the MLA layers are per-head
        } else if arch.is_inkling2() {
            self.uniform_usize_key(&k("attention.head_count_kv"), Some(num_layers))?.unwrap_or(num_heads)
        } else {
            self.usize_key(&k("attention.head_count_kv"))?.unwrap_or(num_heads)
        };
        if num_kv_heads == 0 || !num_heads.is_multiple_of(num_kv_heads) {
            return Err(md_err(format!("attention.head_count_kv {num_kv_heads} must be positive and divide head_count {num_heads}")));
        }
        let head_dim = match self.usize_key(&k("attention.key_length"))? {
            Some(0) => return Err(md_err("attention.key_length must be positive")),
            Some(d) => d,
            None if hidden_size.is_multiple_of(num_heads) => hidden_size / num_heads,
            None => return Err(md_err(format!("no attention.key_length and embedding_length {hidden_size} is not a multiple of head_count {num_heads}"))),
        };
        if !matches!(arch, Arch::DeepSeek2 | Arch::Glm5Next | Arch::KimiLinear)
            && let Some(vl) = self.usize_key(&k("attention.value_length"))?
            && vl != head_dim
        {
            return Err(Error::Unsupported(format!("value head size {vl} != key head size {head_dim}")));
        }
        let rotary = self.usize_key(&k("rope.dimension_count"))?;
        if !matches!(arch, Arch::DeepSeek2 | Arch::Glm5Next | Arch::KimiLinear)
            && let Some(rd) = rotary
            && rd != head_dim
            && !arch.is_hybrid()
            && !(arch.is_inkling2() && rd == 0)
        {
            return Err(Error::Unsupported(format!("partial RoPE ({rd} of {head_dim} dimensions)")));
        }
        if !arch.is_moe() && !matches!(arch, Arch::Llama | Arch::Gemma4) && self.usize_key(&k("expert_count"))?.is_some_and(|e| e > 0) {
            return Err(Error::Unsupported(format!("mixture-of-experts layers in a {name:?} GGUF file")));
        }
        let ff = self.usize_key(&k("feed_forward_length"))?;
        let moe = if matches!(arch, Arch::Llama | Arch::Qwen4Exp | Arch::Glm5Next | Arch::KimiLinear | Arch::MiniCpm5Moe) {
            if self.usize_key(&k("expert_count"))?.is_some_and(|e| e > 0) {
                Some(self.moe_config(arch, name, num_layers, ff)?)
            } else {
                None
            }
        } else if arch.is_moe() {
            Some(self.moe_config(arch, name, num_layers, ff)?)
        } else {
            None
        };
        let hybrid = if arch.is_hybrid() { Some(self.hybrid_config(name, num_layers, head_dim, rotary)?) } else { None };
        let qwen4 = match (arch, &hybrid) {
            (Arch::Qwen4Exp, Some(hy)) => Some(self.qwen4_config(name, hidden_size, num_layers, hy.rotary_dim, &hy.layer_types)?),
            _ => None,
        };
        let llama4 = if arch == Arch::Llama4 {
            let swa = self.usize_key(&k("attention.sliding_window"))?;
            let (no_rope_layer_step, attn_chunk_size) = match swa {
                Some(0) => (0, 0),
                Some(w) => (4, w),
                None => (4, 8192),
            };
            let ne = moe.as_ref().map_or(0, |m| m.num_experts);
            Some(crate::llama4::Llama4Config {
                no_rope_layer_step,
                attn_chunk_size,
                use_qk_norm: ne != 128,
                attn_temp_floor_scale: self.usize_key(&k("attention.temperature_floor_scale"))?.unwrap_or(8192),
                attn_temp_scale: self.f64_key(&k("attention.temperature_scale"))?.map_or(0.1, |x| x as f32),
            })
        } else {
            None
        };
        let vocab_size = match self.usize_key(&k("vocab_size"))? {
            Some(v) => v,
            None => match self.get("tokenizer.ggml.tokens").and_then(Value::as_array) {
                Some(t) => t.len(),
                None => self.info("token_embd.weight").and_then(|t| t.dims.get(1).copied()).ok_or_else(|| md_err("cannot tell the vocabulary size"))?,
            },
        };
        let inkling2 = if arch.is_inkling2() {
            Some(self.inkling2_config(arch, name, hidden_size, num_layers, num_heads, num_kv_heads, head_dim, vocab_size)?)
        } else {
            None
        };
        let eps = self.f64_key(&k("attention.layer_norm_rms_epsilon"))?.ok_or_else(|| md_err(format!("missing {}", k("attention.layer_norm_rms_epsilon"))))?;
        let rope_theta = self.f64_key(&k("rope.freq_base"))?.unwrap_or(10000.0);
        let muse = if arch == Arch::MuseGlimmer {
            Some(self.muse_config(name, num_layers, rope_theta)?)
        } else {
            None
        };
        let gemma4 = match (arch, g4_kv_heads) {
            (Arch::Gemma4, Some(kv_list)) => Some(self.gemma4_config(name, num_layers, num_heads, head_dim, kv_list, rope_theta)?),
            _ => None,
        };
        let mut rope_scaling = RopeScaling {
            kind: match self.get(&k("rope.scaling.type")) {
                None => None,
                Some(v) => Some(v.as_str().ok_or_else(|| md_err("rope.scaling.type must be a string"))?.to_string()),
            },
            factor: self.f64_key(&k("rope.scaling.factor"))?,
            original_context_length: self.usize_key(&k("rope.scaling.original_context_length"))?.map(|x| x as u64),
            attn_factor: self.f64_key(&k("rope.scaling.attn_factor"))?,
            yarn_beta_fast: self.f64_key(&k("rope.scaling.yarn_beta_fast"))?,
            yarn_beta_slow: self.f64_key(&k("rope.scaling.yarn_beta_slow"))?,
            yarn_log_mul: self.f64_key(&k("rope.scaling.yarn_log_multiplier"))?,
            finetuned: self.get(&k("rope.scaling.finetuned")).and_then(Value::as_bool),
            scale_linear: self.f64_key(&k("rope.scale_linear"))?,
            freq_factors: self.info("rope_freqs.weight").is_some()
                || self.info("rope_factors_long.weight").is_some()
                || self.info("rope_factors_short.weight").is_some()
                || (0..num_layers).any(|i| {
                    self.info(&format!("blk.{i}.rope_freqs.weight")).is_some()
                        || self.info(&format!("blk.{i}.rope_factors_long.weight")).is_some()
                        || self.info(&format!("blk.{i}.rope_factors_short.weight")).is_some()
                }),
        };
        // Mistral Small 4 trains YaRN from 8192 (HF `original_max_position_embeddings`): a file without
        // the key means that, not the 1M training context the generic default would pick
        if name == "mistral4" && rope_scaling.kind.as_deref() == Some("yarn") && rope_scaling.original_context_length.is_none() {
            rope_scaling.original_context_length = Some(MISTRAL4_YARN_ORIGINAL);
        }
        let deepseek2 = if arch == Arch::DeepSeek2 {
            Some(self.deepseek2_config(name, num_heads, head_dim, &rope_scaling)?)
        } else {
            None
        };
        let glm5 = if arch == Arch::Glm5Next {
            Some(self.glm5_config(name, num_layers, num_heads, head_dim, &rope_scaling)?)
        } else {
            None
        };
        let glm5 = if arch == Arch::KimiLinear {
            Some(self.kimi_linear_config(name, num_layers, num_heads, head_dim, &rope_scaling)?)
        } else {
            glm5
        };
        let gpt_oss = if arch == Arch::GptOss { Some(self.gpt_oss_config(name, num_layers, moe.as_ref())?) } else { None };
        let nanbeige = if arch == Arch::Nanbeige {
            let loops = self.usize_key(&k("num_loops"))?.unwrap_or(1);
            let skip = match self.get(&k("skip_loop_final_norm")) {
                None => false,
                Some(v) => v.as_bool().ok_or_else(|| md_err(format!("{} must be a bool", k("skip_loop_final_norm"))))?,
            };
            Some(crate::nanbeige::NanbeigeLoop::new(num_layers, loops, skip)?)
        } else {
            None
        };
        let resolved_rope_scaling =
            super::names::resolve_rope_scaling(arch, &rope_scaling, self.usize_key(&k("context_length"))?.map(|x| x as u64));
        let mut config = Config {
            hidden_size,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_size: match (ff, &moe) {
                (Some(f), _) => f,
                (None, Some(m)) => m.moe_intermediate_size,
                (None, None) => need("feed_forward_length")?,
            },
            vocab_size,
            rms_norm_eps: eps as f32,
            rope_theta,
            rope_scaling: resolved_rope_scaling,
            tie_word_embeddings: Some(self.info("output.weight").is_none()),
            quantization: None,
            moe,
            // a qwen35 file is converted from Qwen3_5ForConditionalGeneration (the GGUF reference's converter)
            language_model_prefix: hybrid.is_some() || arch == Arch::Llama4 || arch.is_inkling2() || arch == Arch::MuseGlimmer || arch == Arch::Gemma4,
            hybrid,
            layer_attn: (arch == Arch::MuseGlimmer || arch.is_inkling2()).then(|| {
                vec![
                    crate::nn::LayerAttnLayout {
                        head_dim,
                        num_kv_heads,
                        has_v_proj: true,
                        has_attn_gate: true,
                    };
                    num_layers
                ]
            }),
            attn_temp_scale: if !matches!(arch, Arch::Llama4 | Arch::Glm5Next | Arch::KimiLinear)
                && let Some(ts) = self
                    .f64_key(&k("attention.temperature_scale"))?
                    .or(mistral4_default_temp_scale(name, &rope_scaling))
                    .filter(|&v| v.is_finite() && v != 0.0)
            {
                let fl = self.usize_key(&k("attention.temperature_length"))?
                    .or(rope_scaling.original_context_length.and_then(|v| usize::try_from(v).ok()))
                    .filter(|&n| n > 0)
                    .ok_or_else(|| Error::Format("attention.temperature_scale needs original_context_length".into()))?;
                Some((ts as f32, fl))
            } else { None },
            sliding_window: None,
        };
        let context_length = self.usize_key(&k("context_length"))?.map(|x| x as u64);
        // `{arch}.attention.sliding_window` W (> 0, < context_length): on `llama` (incl.
        // mistral3 / ministral3) and `phi3`, a uniform window on every attention layer
        // (`Config::sliding_window`, docs/FP_CONTRACT_MIXTRAL_PHI4.md §1.1). The Qwen
        // architectures ignore it: their HF configs carry `sliding_window` inactive unless
        // `use_sliding_window` is set, which GGUF does not record, so the default is full
        // attention. The architectures with their own per-layer windows read it themselves; the
        // rest refuse an active one.
        let qwen = matches!(arch, Arch::Qwen2 | Arch::Qwen3 | Arch::Qwen3Moe | Arch::Qwen2Moe | Arch::Qwen35 | Arch::Qwen35Moe);
        if !qwen
            && !matches!(
                arch,
                Arch::Llama4 | Arch::Inkling2 | Arch::Inkling2Loop | Arch::MuseGlimmer | Arch::Gemma4 | Arch::GptOss
            )
            && let Some(sw) = self.usize_key(&k("attention.sliding_window"))?.filter(|&w| w > 0)
            && context_length.is_none_or(|ctx| (sw as u64) < ctx)
        {
            let generic = matches!(arch, Arch::Llama | Arch::Phi3);
            if !generic || self.get(&k("attention.sliding_window_pattern")).is_some() || u32::try_from(sw).is_err() {
                return Err(Error::Unsupported(format!(
                    "GGUF {name}.attention.sliding_window = {sw} (< context_length {context_length:?}) on {name} (or with a sliding_window_pattern)"
                )));
            }
            config.sliding_window = Some(sw);
        }
        Ok(ModelConfig { arch, config, context_length, rope_scaling, mtp_layers, qwen4, llama4, inkling2, muse, gemma4, deepseek2, glm5, gpt_oss, nemotron_h: None, nanbeige })
    }
}
