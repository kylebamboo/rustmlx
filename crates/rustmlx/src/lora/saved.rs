//! Full-rank trainable decoder modules (`modules_to_save`: RMSNorms and untied dense `lm_head`)
//! trained alongside LoRA adapters with f32 master weights
//! (docs/FP_CONTRACT_MODULES_TO_SAVE.md).

use super::PEFT_PREFIX;
use super::config::{canonical_path, prefixed_path};
use crate::nn::{FeedForward, Linear, LlamaModel, Mixer, Projections, RmsNorm};
use crate::{Array, Dtype, Error, Result};

/// A decoder module that can be trained full-rank via `modules_to_save`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum SavedKind {
    InputNorm(usize),
    PostAttnNorm(usize),
    QNorm(usize),
    KNorm(usize),
    FinalNorm,
    LmHead,
}

impl SavedKind {
    /// Canonical Hugging Face path (`model.layers.{i}.input_layernorm`, `model.norm`, `lm_head`).
    pub fn path(self) -> String {
        match self {
            SavedKind::InputNorm(i) => format!("model.layers.{i}.input_layernorm"),
            SavedKind::PostAttnNorm(i) => format!("model.layers.{i}.post_attention_layernorm"),
            SavedKind::QNorm(i) => format!("model.layers.{i}.self_attn.q_norm"),
            SavedKind::KNorm(i) => format!("model.layers.{i}.self_attn.k_norm"),
            SavedKind::FinalNorm => "model.norm".into(),
            SavedKind::LmHead => "lm_head".into(),
        }
    }

    /// Tensor name in `adapter_model.safetensors` under PEFT 0.22.0's naming
    /// (`base_model.model.{prefix}layers.{i}...weight`, `base_model.model.{prefix}norm.weight`,
    /// `base_model.model.lm_head.weight`).
    pub fn peft_name(self, prefix: &str) -> String {
        match self {
            SavedKind::InputNorm(i) => format!("{PEFT_PREFIX}{prefix}layers.{i}.input_layernorm.weight"),
            SavedKind::PostAttnNorm(i) => format!("{PEFT_PREFIX}{prefix}layers.{i}.post_attention_layernorm.weight"),
            SavedKind::QNorm(i) => format!("{PEFT_PREFIX}{prefix}layers.{i}.self_attn.q_norm.weight"),
            SavedKind::KNorm(i) => format!("{PEFT_PREFIX}{prefix}layers.{i}.self_attn.k_norm.weight"),
            SavedKind::FinalNorm => format!("{PEFT_PREFIX}{prefix}norm.weight"),
            SavedKind::LmHead => format!("{PEFT_PREFIX}lm_head.weight"),
        }
    }

    pub fn is_norm(self) -> bool {
        !matches!(self, SavedKind::LmHead)
    }

    /// Read the current weight array of `self` from `model`.
    pub fn model_weight(self, model: &LlamaModel) -> Result<&Array> {
        match self {
            SavedKind::InputNorm(i) => model.layers.get(i).map(|b| &b.input_norm.weight).ok_or_else(|| Error::InvalidArgument(format!("layer {i} out of range"))),
            SavedKind::PostAttnNorm(i) => model.layers.get(i).map(|b| &b.post_attn_norm.weight).ok_or_else(|| Error::InvalidArgument(format!("layer {i} out of range"))),
            SavedKind::QNorm(i) => model
                .layers
                .get(i)
                .and_then(|b| b.attn())
                .and_then(|a| a.q_norm.as_ref())
                .map(|n| &n.weight)
                .ok_or_else(|| Error::Unsupported(format!("layer {i} has no q_norm"))),
            SavedKind::KNorm(i) => model
                .layers
                .get(i)
                .and_then(|b| b.attn())
                .and_then(|a| a.k_norm.as_ref())
                .map(|n| &n.weight)
                .ok_or_else(|| Error::Unsupported(format!("layer {i} has no k_norm"))),
            SavedKind::FinalNorm => Ok(&model.norm.weight),
            SavedKind::LmHead => match &model.lm_head {
                Some(Linear::Dense { w, bias: None }) => Ok(w),
                Some(Linear::Dense { bias: Some(_), .. }) => Err(Error::Unsupported("modules_to_save on lm_head with bias is not supported".into())),
                Some(_) => Err(Error::Unsupported("modules_to_save on a quantised or GGUF lm_head is not supported".into())),
                None => Err(Error::Unsupported("modules_to_save on tied lm_head is not supported".into())),
            },
        }
    }

    /// Replace the weight array of `self` in `model`.
    pub fn set_model_weight(self, model: &mut LlamaModel, w: Array) -> Result<()> {
        match self {
            SavedKind::InputNorm(i) => {
                let b = model.layers.get_mut(i).ok_or_else(|| Error::InvalidArgument(format!("layer {i} out of range")))?;
                b.input_norm.weight = w;
            }
            SavedKind::PostAttnNorm(i) => {
                let b = model.layers.get_mut(i).ok_or_else(|| Error::InvalidArgument(format!("layer {i} out of range")))?;
                b.post_attn_norm.weight = w;
            }
            SavedKind::QNorm(i) => {
                let n = model
                    .layers
                    .get_mut(i)
                    .and_then(|b| b.attn_mut())
                    .and_then(|a| a.q_norm.as_mut())
                    .ok_or_else(|| Error::Unsupported(format!("layer {i} has no q_norm")))?;
                n.weight = w;
            }
            SavedKind::KNorm(i) => {
                let n = model
                    .layers
                    .get_mut(i)
                    .and_then(|b| b.attn_mut())
                    .and_then(|a| a.k_norm.as_mut())
                    .ok_or_else(|| Error::Unsupported(format!("layer {i} has no k_norm")))?;
                n.weight = w;
            }
            SavedKind::FinalNorm => model.norm.weight = w,
            SavedKind::LmHead => match &mut model.lm_head {
                Some(Linear::Dense { w: dst, bias: None }) => *dst = w,
                Some(Linear::Dense { bias: Some(_), .. }) => return Err(Error::Unsupported("modules_to_save on lm_head with bias is not supported".into())),
                Some(_) => return Err(Error::Unsupported("modules_to_save on a quantised or GGUF lm_head is not supported".into())),
                None => return Err(Error::Unsupported("modules_to_save on tied lm_head is not supported".into())),
            },
        }
        Ok(())
    }
}

/// One full-rank saved module attached to a [`super::LoraAdapter`]: its f32 master weight,
/// storage dtype in `LlamaModel`, the base model's original weight (restored on detach/replace),
/// and a handle to the currently installed model weight `Array` (zero extra buffer memory while
/// installed; prevents allocator pointer-reuse ABA in `check_model`).
#[derive(Clone)]
pub(crate) struct SavedModule {
    pub kind: SavedKind,
    pub master: Array,
    pub target_dtype: Dtype,
    pub original: Array,
    pub installed: Option<Array>,
    /// For a clone: the weight its source had installed (never used to decide whether this
    /// adapter is installed; only to keep `original` as the base when the clone is installed over
    /// its source's trained weight).
    pub inherited: Option<Array>,
}

fn entry_matches(entry: &str, path: &str) -> bool {
    path == entry || path.strip_suffix(entry).is_some_and(|p| p.ends_with('.'))
}

/// All candidate [`SavedKind`]s of `model` in the contract's fixed parameter order.
pub(crate) fn candidates(model: &LlamaModel) -> Vec<SavedKind> {
    let mut out = Vec::with_capacity(model.layers.len() * 4 + 2);
    for (i, b) in model.layers.iter().enumerate() {
        out.push(SavedKind::InputNorm(i));
        out.push(SavedKind::PostAttnNorm(i));
        if let Some(a) = b.attn() {
            if a.q_norm.is_some() {
                out.push(SavedKind::QNorm(i));
            }
            if a.k_norm.is_some() {
                out.push(SavedKind::KNorm(i));
            }
        }
    }
    out.push(SavedKind::FinalNorm);
    out.push(SavedKind::LmHead);
    out
}

/// Resolve `modules_to_save` entries against `model` in fixed parameter order, validating every
/// entry fail-closed (docs/FP_CONTRACT_MODULES_TO_SAVE.md).
pub(crate) fn resolve(entries: &[String], model: &LlamaModel) -> Result<Vec<SavedKind>> {
    if entries.is_empty() {
        return Ok(vec![]);
    }
    let canon: Vec<String> = entries.iter().map(|s| canonical_path(s)).collect();
    let all = candidates(model);
    let is_hybrid = model.config.hybrid.is_some() || model.qwen4.is_some() || model.muse.is_some() || model.gemma4.is_some();
    for e in &canon {
        if e.is_empty() {
            return Err(Error::InvalidArgument("empty entry in modules_to_save".into()));
        }
        if entry_matches(e, "model.embed_tokens") || e == "embed_tokens" {
            return Err(Error::Unsupported(format!("modules_to_save {e:?}: training embed_tokens is not supported")));
        }
        let hits: Vec<SavedKind> = all.iter().copied().filter(|k| entry_matches(e, &k.path())).collect();
        if hits.is_empty() {
            return Err(Error::Unsupported(format!(
                "modules_to_save {e:?} matches no supported module (supported: input_layernorm, post_attention_layernorm, q_norm, k_norm, model.norm, untied dense lm_head)"
            )));
        }
        for k in &hits {
            if k.is_norm() && is_hybrid {
                return Err(Error::Unsupported(format!("modules_to_save {e:?}: norm modules_to_save on hybrid models is not supported")));
            }
            // Also validate model_weight availability (e.g. refuses tied or quantised lm_head)
            let w = k.model_weight(model)?;
            if !w.dtype().is_float() {
                return Err(Error::Unsupported(format!("modules_to_save {}: non-float dtype {:?}", k.path(), w.dtype())));
            }
        }
    }
    Ok(all.into_iter().filter(|k| canon.iter().any(|e| entry_matches(e, &k.path()))).collect())
}

/// Parse a `modules_to_save` tensor name from `adapter_model.safetensors`:
/// `base_model.model.{model.|model.language_model.}layers.{i}.{input_layernorm|post_attention_layernorm|self_attn.q_norm|self_attn.k_norm}.weight`,
/// `base_model.model.{model.|model.language_model.}norm.weight`, or `base_model.model.lm_head.weight`.
pub(crate) fn parse_saved_name(name: &str, num_layers: usize) -> Option<SavedKind> {
    let rest = name.strip_prefix(PEFT_PREFIX)?;
    let rest = rest.strip_suffix(".weight")?;
    if rest == "lm_head" {
        return Some(SavedKind::LmHead);
    }
    let body = rest.strip_prefix("model.language_model.").or_else(|| rest.strip_prefix("model."))?;
    if body == "norm" {
        return Some(SavedKind::FinalNorm);
    }
    let after = body.strip_prefix("layers.")?;
    let (idx_s, leaf) = after.split_once('.')?;
    if idx_s.is_empty() || !idx_s.bytes().all(|b| b.is_ascii_digit()) || (idx_s.len() > 1 && idx_s.starts_with('0')) {
        return None;
    }
    let i: usize = idx_s.parse().ok().filter(|&l| l < num_layers)?;
    match leaf {
        "input_layernorm" => Some(SavedKind::InputNorm(i)),
        "post_attention_layernorm" => Some(SavedKind::PostAttnNorm(i)),
        "self_attn.q_norm" => Some(SavedKind::QNorm(i)),
        "self_attn.k_norm" => Some(SavedKind::KNorm(i)),
        _ => None,
    }
}

/// Format a `modules_to_save` entry with the model's decoder prefix for `adapter_config.json`.
/// Always expands bare `"norm"` to `"{prefix}norm"` so PEFT's `key.endswith(target)` matches only
/// the final norm (never `input_layernorm`, `q_norm`, etc.; docs/LORA_INTEROP.md).
pub(crate) fn prefixed_saved_entry(entry: &str, prefix: &str) -> String {
    let c = canonical_path(entry);
    if c == "norm" || c == "model.norm" {
        format!("{prefix}norm")
    } else {
        prefixed_path(&c, prefix)
    }
}

/// Every base-model array (frozen weights and derived conv taps): training must not change them
/// when `modules_to_save` is empty.
#[doc(hidden)]
pub fn base_arrays(model: &LlamaModel) -> Vec<Array> {
    let mut v = vec![];
    let lin = |l: &Linear, v: &mut Vec<Array>| match l {
        Linear::Dense { w, bias } => v.extend([w.clone()].into_iter().chain(bias.clone())),
        Linear::Quantized { wq, scales, biases, bias, .. } => v.extend([wq.clone(), scales.clone(), biases.clone()].into_iter().chain(bias.clone())),
        Linear::Gguf { w, bias } => {
            let (a, b) = w.planes();
            v.extend([a.clone(), b.clone()].into_iter().chain(bias.clone()))
        }
    };
    let proj = |p: &Projections, v: &mut Vec<Array>| match p {
        Projections::Fused { layer, .. } => lin(layer, v),
        Projections::Grouped { groups, .. } => groups.iter().for_each(|(l, _)| lin(l, v)),
        Projections::Separate(ls) => ls.iter().for_each(|l| lin(l, v)),
    };
    let hc = |m: &crate::qwen4::HcMixer, v: &mut Vec<Array>| {
        v.push(m.norm_w.clone());
        for l in [&m.down_inject, &m.down, &m.inject].into_iter().flatten() {
            lin(l, v);
        }
        lin(&m.up, v);
    };
    let push_norm = |n: &RmsNorm, v: &mut Vec<Array>| {
        v.push(n.weight.clone());
        if let Some(raw) = &n.zc_raw {
            v.push(raw.clone());
        }
    };
    lin(model.embed.linear(), &mut v);
    for b in &model.layers {
        let (p, o, extra) = match &b.mixer {
            Mixer::Attention(a) => (
                &a.qkv,
                &a.o,
                a.q_norm
                    .iter()
                    .chain(&a.k_norm)
                    .flat_map(|n| std::iter::once(n.weight.clone()).chain(n.zc_raw.clone()))
                    .collect(),
            ),
            Mixer::Linear(la) => (
                &la.proj,
                &la.out,
                [&la.conv_w, &la.dt_bias_raw, &la.dt_bias, &la.neg_a, &la.norm_w, &la.ones]
                    .into_iter()
                    .chain(la.a_log.as_ref())
                    .chain(&la.conv_taps)
                    .cloned()
                    .collect::<Vec<_>>(),
            ),
        };
        proj(p, &mut v);
        lin(o, &mut v);
        v.extend(extra);
        match &b.mlp {
            FeedForward::Dense(m) => {
                proj(&m.gate_up, &mut v);
                lin(&m.down, &mut v);
            }
            FeedForward::Moe(m) => {
                lin(&m.router, &mut v);
                for e in [&m.gate, &m.up, &m.down] {
                    v.extend(e.arrays());
                }
                if let Some(sh) = &m.shared {
                    proj(&sh.mlp.gate_up, &mut v);
                    lin(&sh.mlp.down, &mut v);
                    if let Some(g) = &sh.gate {
                        lin(g, &mut v);
                    }
                }
            }
        }
        push_norm(&b.input_norm, &mut v);
        push_norm(&b.post_attn_norm, &mut v);
    }
    push_norm(&model.norm, &mut v);
    if let Some(h) = &model.lm_head {
        lin(h, &mut v);
    }
    if let Some(q4) = &model.qwen4 {
        hc(&q4.head_hc, &mut v);
        for ql in &q4.layers {
            hc(&ql.hc_attn, &mut v);
            hc(&ql.hc_ffn, &mut v);
            if let Some(idx) = &ql.indexer {
                lin(&idx.q_proj, &mut v);
                lin(&idx.k_proj, &mut v);
                v.extend([idx.q_norm.clone(), idx.k_norm.clone()]);
            }
            if let Some(ple) = &ql.ple {
                lin(&ple.key, &mut v);
                lin(&ple.value, &mut v);
                v.extend([ple.norm_key.clone(), ple.norm_query.clone(), ple.norm_conv.clone()]);
                v.extend(ple.conv_taps.iter().cloned());
            }
        }
        if let Some(mtp) = &q4.mtp {
            v.extend([mtp.enorm.weight.clone(), mtp.hnorm_w.clone()]);
            lin(&mtp.eh_proj, &mut v);
            hc(&mtp.hc_attn, &mut v);
            hc(&mtp.hc_ffn, &mut v);
            hc(&mtp.hc_head, &mut v);
            proj(&mtp.attn.qkv, &mut v);
            lin(&mtp.attn.o, &mut v);
            v.extend(
                mtp.attn
                    .q_norm
                    .iter()
                    .chain(&mtp.attn.k_norm)
                    .map(|n| n.weight.clone()),
            );
            if let Some(idx) = &mtp.indexer {
                lin(&idx.q_proj, &mut v);
                lin(&idx.k_proj, &mut v);
                v.extend([idx.q_norm.clone(), idx.k_norm.clone()]);
            }
            match &mtp.ffn {
                FeedForward::Dense(m) => {
                    proj(&m.gate_up, &mut v);
                    lin(&m.down, &mut v);
                }
                FeedForward::Moe(m) => {
                    lin(&m.router, &mut v);
                    for e in [&m.gate, &m.up, &m.down] {
                        v.extend(e.arrays());
                    }
                    if let Some(sh) = &m.shared {
                        proj(&sh.mlp.gate_up, &mut v);
                        lin(&sh.mlp.down, &mut v);
                        if let Some(g) = &sh.gate {
                            lin(g, &mut v);
                        }
                    }
                }
            }
        }
    }
    if let Some(mu) = &model.muse {
        for ml in &mu.layers {
            if let Some(ag) = &ml.attn_gate {
                lin(ag, &mut v);
            }
            v.extend([ml.post_attn_norm.weight.clone(), ml.post_ffn_norm.weight.clone()]);
        }
    }
    if let Some(ds) = &model.deepseek2 {
        for l in &ds.layers {
            push_norm(&l.input_norm, &mut v);
            match &l.q_proj {
                crate::deepseek2::MlaQueryProj::Direct(q) => lin(q, &mut v),
                crate::deepseek2::MlaQueryProj::LowRank { q_a, q_a_norm, q_b } => {
                    lin(q_a, &mut v);
                    push_norm(q_a_norm, &mut v);
                    lin(q_b, &mut v);
                }
            }
            lin(&l.kv_a, &mut v);
            push_norm(&l.kv_a_norm, &mut v);
            v.extend([l.w_uk.clone(), l.w_uv.clone()]);
            lin(&l.o_proj, &mut v);
            push_norm(&l.post_attn_norm, &mut v);
            match &l.mlp {
                FeedForward::Dense(m) => {
                    proj(&m.gate_up, &mut v);
                    lin(&m.down, &mut v);
                }
                FeedForward::Moe(m) => {
                    lin(&m.router, &mut v);
                    for e in [&m.gate, &m.up, &m.down] {
                        v.extend(e.arrays());
                    }
                    if let Some(b) = &m.exp_probs_b {
                        v.push(b.clone());
                    }
                    if let Some(sh) = &m.shared {
                        proj(&sh.mlp.gate_up, &mut v);
                        lin(&sh.mlp.down, &mut v);
                        if let Some(g) = &sh.gate {
                            lin(g, &mut v);
                        }
                    }
                }
            }
        }
    }
    if let Some(g4) = &model.gemma4 {
        for gl in &g4.layers {
            v.extend([gl.post_attn_norm.weight.clone(), gl.post_ffn_norm.weight.clone()]);
            v.extend(gl.layer_output_scale.iter().cloned());
            if let Some(moe) = &gl.moe {
                lin(&moe.router, &mut v);
                v.push(moe.router_scale.clone());
                for ex in [&moe.gate_exps, &moe.up_exps, &moe.down_exps] {
                    v.extend(ex.arrays());
                }
                v.extend(moe.down_exps_scale.iter().cloned());
                v.extend([
                    moe.pre_ffw_norm_2.weight.clone(),
                    moe.post_ffw_norm_1.weight.clone(),
                    moe.post_ffw_norm_2.weight.clone(),
                ]);
            }
        }
    }
    if let Some(ink) = &model.inkling2 {
        v.extend([ink.tok_norm.weight.clone(), ink.output_res_query.clone()]);
        for il in &ink.layers {
            match &il.kind {
                crate::inkling2::Inkling2AttnKind::Swa { norm } => v.push(norm.weight.clone()),
                crate::inkling2::Inkling2AttnKind::Global { q_norm, k_norm, v_norm, k_conv_proj, v_conv_proj } => {
                    v.extend([q_norm.weight.clone(), k_norm.weight.clone(), v_norm.weight.clone()]);
                    lin(k_conv_proj, &mut v);
                    lin(v_conv_proj, &mut v);
                }
            }
            proj(&il.q_rel_sink_gate, &mut v);
            for l in [&il.k_proj, &il.v_proj, &il.o_proj, &il.moe.router] {
                lin(l, &mut v);
            }
            v.extend([il.q_clip.clone(), il.rel_clip.clone(), il.rel_bias_padded.clone(), il.ffn_res_query.clone(), il.ffn_norm.weight.clone()]);
            v.extend(il.attn_res_query.iter().cloned());
            v.extend(il.moe.exp_probs_b.iter().cloned());
            for ex in [&il.moe.gate_up, &il.moe.down] {
                v.extend(ex.arrays());
            }
            for sc in [&il.k_conv, &il.v_conv, &il.attn_post_conv, &il.ffn_post_conv] {
                v.extend(sc.taps.iter().cloned());
                v.push(sc.w_kc.clone());
            }
        }
        for ll in &ink.loop_layers {
            v.push(ll.msg_query.clone());
            for ctrl in &ll.ctrls {
                lin(&ctrl.down, &mut v);
                proj(&ctrl.gain_forget, &mut v);
            }
        }
    }
    v
}
