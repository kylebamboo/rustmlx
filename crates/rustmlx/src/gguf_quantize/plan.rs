//! Tensor-type planning, row-length fallbacks, and K-quant / IQ4 mixing rules for
//! [`super::quantize`], matching the reference quantiser.

use super::{QuantSource, QuantType};
use super::regex::Regex;
use crate::gguf::{GgmlType, TensorInfo, Value};
use crate::{Error, Result};

/// The reference quantiser's per-tensor options.
#[derive(Clone, Debug, Default)]
pub struct PlanOverrides {
    /// `--tensor-type PATTERN=TYPE` in order: the first pattern found (regex search) in a tensor's
    /// name whose type differs from the run's base type replaces the mixing rules for that tensor
    /// (the row-length fallback still applies). Not with a pure type.
    pub tensor_types: Vec<(Regex, GgmlType)>,
    /// `--leave-output-tensor`: `output.weight` is copied unchanged.
    pub leave_output_tensor: bool,
    /// `--output-tensor-type`: the type of `output.weight` (no fallback), or, with tied embeddings
    /// (no `output.weight`), of the token embeddings when no `--token-embedding-type` or matching
    /// `--tensor-type` takes precedence and the type is not pure (the row-length fallback applies).
    pub output_tensor_type: Option<GgmlType>,
    /// `--token-embedding-type`: the type of `token_embd.weight` (no fallback).
    pub token_embedding_type: Option<GgmlType>,
}

impl PlanOverrides {
    /// Parse one `--tensor-type` argument `NAME=TYPE` (the name lower-cased, as the reference
    /// quantiser does; the type a ggml type name, case-insensitive).
    pub fn push_tensor_type(&mut self, arg: &str) -> Result<()> {
        let (name, ty) = arg.split_once('=').filter(|(n, t)| !n.is_empty() && !t.is_empty()).ok_or_else(|| Error::InvalidArgument(format!("malformed --tensor-type {arg:?} (expected NAME=TYPE)")))?;
        self.tensor_types.push((Regex::new(&name.to_ascii_lowercase())?, parse_ggml_type(ty)?));
        Ok(())
    }
}

/// A ggml type by its name (`q8_0`, `Q4_K`, `bf16`, ...), case-insensitive.
pub fn parse_ggml_type(s: &str) -> Result<GgmlType> {
    let ty = (0..64u32).chain([143]).filter_map(GgmlType::from_id).find(|t| t.name().eq_ignore_ascii_case(s)).ok_or_else(|| Error::InvalidArgument(format!("unknown ggml type {s:?}")))?;
    if ty == GgmlType::NVFP4 {
        // the blocks are encodable (`encode`), but a GGUF NVFP4 tensor needs the F32 `.scale` tensor next to it, which this tool does not write
        return Err(Error::Unsupported("quantising to NVFP4: the output would lack the per-tensor scale tensors that NVFP4 files carry".into()));
    }
    Ok(ty)
}

/// The GGUF reference's tensor categories (`tensor_get_category`), the subset its K-quant mixing rules use.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Category {
    Output,
    TokenEmbd,
    AttnK,
    AttnV, // attn_v, attn_qkv, attn_qkv_gate, attn_kv_b (`category_is_attn_v`)
    AttnOut,
    FfnDown,
    Other,
}

pub(super) fn category(name: &str) -> Category {
    if name == "output.weight" {
        Category::Output
    } else if name == "token_embd.weight" || name == "per_layer_token_embd.weight" {
        Category::TokenEmbd
    } else if name.contains("attn_k.weight") {
        Category::AttnK
    } else if ["attn_qkv.weight", "attn_qkv_gate.weight", "attn_kv_b.weight", "attn_v.weight"].iter().any(|p| name.contains(p)) {
        Category::AttnV
    } else if name.contains("attn_output.weight") {
        Category::AttnOut
    } else if ["attn_q.weight", "ffn_up", "ffn_gate", "ffn_latent", "attn_gate.weight"].iter().any(|p| name.contains(p)) {
        Category::Other // matched before ffn_down in the GGUF reference, so e.g. "ffn_gate_down" is not ffn_down
    } else if name.contains("ffn_down") {
        Category::FfnDown
    } else {
        Category::Other
    }
}

/// `ggml_n_dims`: 1 + the index of the last dimension > 1.
pub(super) fn n_dims(dims: &[usize]) -> usize {
    dims.iter().rposition(|&d| d > 1).map_or(1, |i| i + 1)
}

/// GGUF reference `tensor_allows_quantization` for dense, hybrid (Qwen3.5), and MoE models.
fn allows_quantization(t: &TensorInfo, leave_output: bool) -> bool {
    let n = &t.name;
    n_dims(&t.dims) >= 2
        && n.ends_with("weight")
        && !(leave_output && n == "output.weight")
        && !n.contains("_norm.weight")
        && !n.contains("ffn_gate_inp.weight")
        && !n.contains("ffn_gate_inp_shexp.weight")
        && !n.contains("ffn_gate_tid2eid.weight")
        && !n.contains("ssm_conv1d.weight")
        && !n.contains("rope_freqs.weight")
        && !n.contains("mm.a.code_embd")
}

/// GGUF reference `use_more_bits`.
pub(super) fn use_more_bits(i: usize, n: usize) -> bool {
    i < n / 8 || i >= 7 * n / 8 || (i - n / 8) % 3 == 2 // i >= n/8 here: no negative %
}

/// The layer of `blk.N.` names (-1 otherwise), as the GGUF reference's `weight_name_comparer` reads it.
pub(super) fn layer_of(name: &str) -> i64 {
    name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|n| n.parse().ok()).unwrap_or(-1)
}

/// `tensor_type_fallback` for a row length the target's block size does not divide:
/// Q6_K -> Q8_0, Q5_K -> Q5_1, Q4_K -> Q5_0, Q3_K / Q2_K -> Q4_0, IQ4_XS -> IQ4_NL,
/// F16 when the fallback does not fit either (or there is none, Q8_0 / IQ4_NL).
fn fallback(t: &TensorInfo, ty: GgmlType) -> Result<GgmlType> {
    let nx = t.dims[0];
    if nx.is_multiple_of(ty.block_size()) {
        return Ok(ty);
    }
    Ok(match ty {
        GgmlType::Q6_K if nx.is_multiple_of(32) => GgmlType::Q8_0,
        GgmlType::Q5_K if nx.is_multiple_of(32) => GgmlType::Q5_1,
        GgmlType::Q4_K if nx.is_multiple_of(32) => GgmlType::Q5_0,
        GgmlType::Q3_K | GgmlType::Q2_K if nx.is_multiple_of(32) => GgmlType::Q4_0,
        GgmlType::IQ4_XS if nx.is_multiple_of(32) => GgmlType::IQ4_NL,
        // The GGUF reference (installed build 1579b02, verified with the reference quantiser): any other target whose
        // row length does not fit its block falls back to F16 ("must use F16 due to unusual
        // shape"), Q8_0 and IQ4_NL included
        _ => GgmlType::F16,
    })
}

/// The order in which the reference quantiser visits and writes tensors: its `weights_map` order
/// (`llama-model-loader.h` `weight_name_comparer`), by layer number (`blk.N.`; -1 for other
/// names), then by name.
pub fn reference_order(tensors: &[TensorInfo]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..tensors.len()).collect();
    order.sort_by(|&a, &b| (layer_of(&tensors[a].name), &tensors[a].name).cmp(&(layer_of(&tensors[b].name), &tensors[b].name)));
    order
}

/// The output type of every tensor of `g` (a [`Gguf`](crate::gguf::Gguf), an
/// [`HfSource`](super::HfSource) or any other [`QuantSource`]; in file order), with the GGUF
/// reference's rules for `qt` without an imatrix. Use [`plan_with`] when `has_imatrix` may alter
/// `IQ4_NL`/`IQ4_XS` mixing.
pub fn plan(g: &(impl QuantSource + ?Sized), qt: QuantType) -> Result<Vec<GgmlType>> {
    plan_with(g, qt, false)
}

/// The output type of every tensor of `g` (in file order), with the GGUF reference's rules for `qt` and
/// `has_imatrix` (`IQ4_NL`/`IQ4_XS` upgrade `ffn_down` layers `< n_layer / 8` to `Q5_K` only when
/// `!has_imatrix`).
pub fn plan_with(g: &(impl QuantSource + ?Sized), qt: QuantType, has_imatrix: bool) -> Result<Vec<GgmlType>> {
    plan_overridden(g, qt, has_imatrix, &PlanOverrides::default())
}

/// The architectures whose K-quant mixes are implemented: the GGUF reference's rules depend on the
/// architecture only through `LLM_ARCH_FALCON` and the `LLM_TYPE_70B` size class (80-layer
/// `llama` with GQA and `qwen2`), so every listed one runs the same rules.
const K_MIX_ARCHS: [&str; 18] = [
    "llama", "llama4", "qwen2", "qwen3", "qwen2moe", "qwen3moe", "qwen35", "qwen35moe", "gemma4", "phi3", "deepseek2", "kimi_k2",
    "mistral4", "glm4_moe_lite", "glm_moe_dsa", "gpt-oss", "mistral3", "qwen4exp",
];

/// First entry of a per-layer metadata value (an integer or an integer array, as Gemma 4's
/// `head_count_kv`): the GGUF reference's `n_head_kv(0)`.
fn first_u64(v: Option<&Value>) -> Option<u64> {
    let v = v?;
    v.as_u64().or_else(|| v.as_array().and_then(|a| a.to_u64s()).and_then(|a| a.first().copied()))
}

/// [`plan_with`] with the reference quantiser's per-tensor options ([`PlanOverrides`]).
pub fn plan_overridden(g: &(impl QuantSource + ?Sized), qt: QuantType, has_imatrix: bool, ov: &PlanOverrides) -> Result<Vec<GgmlType>> {
    let tensors = g.tensors();
    let arch = g.get("general.architecture").and_then(Value::as_str).unwrap_or("");
    let n_layer = g.get(&format!("{arch}.block_count")).and_then(Value::as_u64).unwrap_or(0) as usize;
    let n_expert = g.get(&format!("{arch}.expert_count")).and_then(Value::as_u64).unwrap_or(0) as usize;
    if qt == QuantType::Q2KS && !has_imatrix {
        return Err(Error::InvalidArgument("Q2_K_S requires an importance matrix (--imatrix), matching the reference quantiser".into()));
    }
    if qt.is_k_mix() {
        if n_layer == 0 {
            return Err(Error::Format(format!("{qt:?} needs {arch}.block_count (its layer rules depend on it)")));
        }
        if !K_MIX_ARCHS.contains(&arch) {
            return Err(Error::Unsupported(format!("K-quant mixing rules are implemented for {}, not {arch:?}", K_MIX_ARCHS.join(", "))));
        }
    }
    let heads = |k: &str| first_u64(g.get(&format!("{arch}.attention.{k}")));
    let n_head = heads("head_count").unwrap_or(0);
    let n_head_kv = heads("head_count_kv").unwrap_or(n_head);
    let gqa = n_head_kv > 0 && n_head_kv != n_head;
    let n_gqa = n_head.checked_div(n_head_kv).unwrap_or(1).max(1);
    let is_70b = n_layer == 80 && ((arch == "llama" && gqa) || arch == "qwen2");
    let tied = !tensors.iter().any(|t| category(&t.name) == Category::Output);
    let n_attn_v = tensors.iter().filter(|t| category(&t.name) == Category::AttnV).count();
    let ffn_idx = |name: &str, ctr: usize| -> Result<(usize, usize)> {
        let total = if n_layer > 0 { n_layer } else { tensors.iter().filter(|t| category(&t.name) == Category::FfnDown).count() };
        if n_expert >= 2 {
            let l = layer_of(name);
            let lu = usize::try_from(l).ok().filter(|&u| u < total).ok_or_else(|| {
                Error::Format(format!("MoE ffn_down tensor {name:?} has layer {l} outside 0..{total}"))
            })?;
            Ok((lu, total))
        } else {
            Ok((ctr, total))
        }
    };
    let order = reference_order(tensors);
    let (mut i_attn_v, mut i_ffn_down) = (0usize, 0usize);
    let mut out = vec![GgmlType::F32; tensors.len()];
    for i in order {
        let t = &tensors[i];
        if !allows_quantization(t, ov.leave_output_tensor) {
            out[i] = t.ty;
            continue;
        }
        if t.ty.dtype().is_none() {
            return Err(Error::Unsupported(format!("tensor {:?} is {}: dense F32/F16/BF16 input is required", t.name, t.ty.name())));
        }
        let c = category(&t.name);
        match (c, ov.token_embedding_type, ov.output_tensor_type) {
            (Category::TokenEmbd, Some(ty), _) | (Category::Output, _, Some(ty)) => {
                out[i] = ty;
                continue;
            }
            _ => {}
        }
        let mut ty = qt.base();
        let manual = if qt.is_pure() {
            None
        } else {
            ov.tensor_types.iter().find(|(re, q)| re.is_match(&t.name) && *q != ty).map(|&(_, q)| q)
        };
        if let Some(m) = manual {
            ty = m;
        } else if !qt.is_pure() {
            if c == Category::Output || (c == Category::TokenEmbd && tied) {
                // only tied token embeddings get here with an output type (an untied output returned
                // above); unlike that early return, the row-length fallback still applies
                if let Some(ot) = ov.output_tensor_type {
                    ty = ot;
                } else if qt == QuantType::MXFP4MoE {
                    ty = GgmlType::Q8_0;
                } else if qt != QuantType::Q8_0 {
                    ty = if !t.dims[0].is_multiple_of(GgmlType::Q6_K.block_size()) { GgmlType::Q8_0 } else { GgmlType::Q6_K };
                }
            } else if qt == QuantType::MXFP4MoE {
                ty = if t.dims.get(2).is_some_and(|&e| e > 1) { GgmlType::MXFP4 } else { GgmlType::Q8_0 };
            } else if n_expert == 8 && matches!(c, Category::AttnK | Category::AttnV) && qt != QuantType::Q8_0 {
                if c == Category::AttnV {
                    i_attn_v += 1;
                }
                ty = GgmlType::Q8_0;
            } else if n_expert == 8 && c == Category::AttnOut {
                // the 8-expert list; the other types (Q3_K_L, Q2_K_S, Q5_K_*, ...) keep the base type
                if matches!(
                    qt,
                    QuantType::Q2K | QuantType::Q3KS | QuantType::Q3KM | QuantType::Q4KS | QuantType::Q4KM | QuantType::IQ4NL | QuantType::IQ4XS
                ) {
                    ty = GgmlType::Q5_K;
                }
            } else {
                match (qt, c) {
                    (QuantType::Q4KM | QuantType::Q5KM, Category::AttnV) => {
                        if use_more_bits(i_attn_v, n_attn_v) {
                            ty = GgmlType::Q6_K;
                        } else if qt == QuantType::Q4KM && is_70b {
                            ty = GgmlType::Q5_K;
                        }
                        i_attn_v += 1;
                    }
                    (QuantType::Q3KM, Category::AttnV) => {
                        ty = if i_attn_v < 2 || is_70b { GgmlType::Q5_K } else { GgmlType::Q4_K };
                        i_attn_v += 1;
                    }
                    (QuantType::Q3KM, Category::AttnOut) => {
                        ty = GgmlType::Q4_K;
                    }
                    (QuantType::Q4KS, Category::AttnV) => {
                        if i_attn_v < 4 || is_70b {
                            ty = GgmlType::Q5_K;
                        }
                        i_attn_v += 1;
                    }
                    (QuantType::Q3KS, Category::AttnV) => {
                        if is_70b {
                            ty = GgmlType::Q5_K;
                        }
                        i_attn_v += 1;
                    }
                    (QuantType::Q3KL, Category::AttnV | Category::AttnOut) => {
                        ty = GgmlType::Q5_K;
                        i_attn_v += usize::from(c == Category::AttnV);
                    }
                    (QuantType::Q3KL, Category::FfnDown) => {
                        let _ = ffn_idx(&t.name, i_ffn_down)?;
                        ty = GgmlType::Q5_K;
                        i_ffn_down += 1;
                    }
                    (QuantType::Q4KS, Category::FfnDown) => {
                        let (idx, total) = ffn_idx(&t.name, i_ffn_down)?;
                        if idx < total / 8 {
                            ty = GgmlType::Q5_K;
                        }
                        i_ffn_down += 1;
                    }
                    (QuantType::Q4_0 | QuantType::Q5_0, Category::FfnDown) => {
                        // the GGUF reference's guard for the first ffn_down layers, imatrix runs only
                        let (idx, total) = ffn_idx(&t.name, i_ffn_down)?;
                        if has_imatrix && idx < total / 8 {
                            ty = if qt == QuantType::Q4_0 { GgmlType::Q4_1 } else { GgmlType::Q5_1 };
                        }
                        i_ffn_down += 1;
                    }
                    (QuantType::Q2K, Category::AttnV) => {
                        ty = if is_70b {
                            GgmlType::Q5_K
                        } else if n_gqa >= 4 {
                            GgmlType::Q4_K
                        } else {
                            GgmlType::Q3_K
                        };
                        i_attn_v += 1;
                    }
                    (QuantType::Q2K, Category::AttnOut) => {
                        ty = GgmlType::Q3_K;
                    }
                    (QuantType::Q2K, Category::FfnDown) => {
                        let _ = ffn_idx(&t.name, i_ffn_down)?;
                        ty = GgmlType::Q3_K;
                        i_ffn_down += 1;
                    }
                    (QuantType::Q2KS, Category::AttnV) => {
                        if n_gqa >= 4 {
                            ty = if is_70b { GgmlType::Q5_K } else { GgmlType::Q4_K };
                        }
                        i_attn_v += 1;
                    }
                    (QuantType::Q2KS, Category::FfnDown) => {
                        let (idx, total) = ffn_idx(&t.name, i_ffn_down)?;
                        if idx < total / 8 {
                            ty = GgmlType::Q4_K;
                        }
                        i_ffn_down += 1;
                    }
                    (QuantType::IQ4NL | QuantType::IQ4XS, Category::AttnV) => {
                        if n_gqa >= 4 {
                            ty = GgmlType::Q5_K;
                        }
                        i_attn_v += 1;
                    }
                    (QuantType::IQ4NL | QuantType::IQ4XS, Category::FfnDown) => {
                        let (idx, total) = ffn_idx(&t.name, i_ffn_down)?;
                        if !has_imatrix && idx < total / 8 {
                            ty = GgmlType::Q5_K;
                        }
                        i_ffn_down += 1;
                    }
                    (QuantType::Q4KM | QuantType::Q5KM, Category::FfnDown) => {
                        let (idx, total) = ffn_idx(&t.name, i_ffn_down)?;
                        if use_more_bits(idx, total) {
                            ty = GgmlType::Q6_K;
                        }
                        i_ffn_down += 1;
                    }
                    (QuantType::Q3KM, Category::FfnDown) => {
                        let (idx, total) = ffn_idx(&t.name, i_ffn_down)?;
                        ty = if idx < total / 16 { GgmlType::Q5_K } else { GgmlType::Q4_K };
                        i_ffn_down += 1;
                    }
                    _ => {}
                }
            }
        }
        out[i] = fallback(t, ty)?;
    }
    Ok(out)
}
