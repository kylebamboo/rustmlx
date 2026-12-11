//! Transformer building blocks and a Llama-family decoder (Llama, Qwen2, Qwen3) loaded from
//! a Hugging Face / MLX model directory (`config.json` + `*.safetensors`), dense or
//! MLX-quantised (4/8-bit affine).
//!
//! Every forward is a lazy graph of the bit-exact ops, so a model's logits are identical
//! on the GPU and CPU streams. Activations stay in the weights' dtype (e.g. bf16); the
//! SiLU gate is computed in f32 and rounded once.

use crate::json::{self, Json};
use crate::safetensors::SafeTensors;
use crate::{Array, AttnMask, Device, Error, GgufWeight, Result};
use std::collections::HashMap;
use std::path::Path;

fn cfg_err(m: impl std::fmt::Display) -> Error {
    Error::Format(format!("config.json: {m}"))
}

/// Decoder hyper-parameters (`config.json`, or its `text_config` for multimodal models).
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    /// `None` if config.json does not say: tied exactly when the checkpoint has no
    /// separate output projection (as mlx-lm does).
    pub tie_word_embeddings: Option<bool>,
    /// MLX affine quantisation, if the checkpoint is quantised.
    pub quantization: Option<Quantization>,
    /// Mixture of experts (Qwen3-MoE, Qwen2-MoE), if `num_experts` > 0.
    pub moe: Option<crate::moe::MoeConfig>,
    /// Hybrid linear attention (Qwen3.5), if the config has `layer_types`.
    pub hybrid: Option<HybridConfig>,
}

/// The token mixer of one decoder layer.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LayerKind {
    /// Softmax attention with the KV cache.
    Full,
    /// Gated DeltaNet (gated delta rule) with a recurrent state.
    Linear,
}

/// Qwen3.5 hybrid decoder (docs/LINEAR_ATTENTION.md): which layers are linear, their
/// hyper-parameters, and the full-attention layers' differences from Qwen3.
#[derive(Clone, Debug, PartialEq)]
pub struct HybridConfig {
    pub layer_types: Vec<LayerKind>,
    pub linear: crate::linear::LinearAttnConfig,
    /// Features rotated by RoPE: `head_dim * partial_rotary_factor` (the rest pass through).
    pub rotary_dim: usize,
    /// `q_proj` also yields a per-head output gate (`attn_output_gate`).
    pub attn_output_gate: bool,
    /// Decoder RMSNorm weights are stored zero-centred (applied as `1 + w`, in f32).
    pub zero_centred_norms: bool,
}

impl HybridConfig {
    /// `None` for a config without `layer_types`; errors for hybrids we do not support.
    fn from_json(t: &Json, head_dim: usize, num_layers: usize, has_moe: bool) -> Result<Option<HybridConfig>> {
        let mt = t.get("model_type").and_then(Json::as_str).unwrap_or("");
        if mt == "qwen3_next" || mt.starts_with("qwen3_5_moe") {
            return Err(Error::Unsupported(format!("model_type {mt:?}: mixture-of-experts hybrid linear attention is not supported (docs/LINEAR_ATTENTION.md)")));
        }
        let Some(lt) = t.get("layer_types").filter(|l| !l.is_null()) else {
            if mt.starts_with("qwen3_5") {
                return Err(cfg_err(format!("model_type {mt:?} without layer_types")));
            }
            return Ok(None);
        };
        if !mt.starts_with("qwen3_5") {
            // transformers v5 writes layer_types for every model (e.g. all "full_attention"
            // for Qwen3): only a linear layer makes a hybrid, which we support for Qwen3.5 only
            if matches!(lt, Json::Array(a) if a.iter().any(|x| x.as_str() == Some("linear_attention"))) {
                return Err(Error::Unsupported(format!("linear_attention layers in a {mt:?} config: only Qwen3.5 (qwen3_5_text) hybrids are supported")));
            }
            return Ok(None);
        }
        if has_moe {
            return Err(Error::Unsupported("hybrid linear attention with mixture-of-experts layers".into()));
        }
        let arr = match lt {
            Json::Array(a) => a,
            _ => return Err(cfg_err("layer_types is not a list")),
        };
        let layer_types = arr
            .iter()
            .map(|x| match x.as_str() {
                Some("linear_attention") => Ok(LayerKind::Linear),
                Some("full_attention") => Ok(LayerKind::Full),
                other => Err(Error::Unsupported(format!("layer type {other:?}"))),
            })
            .collect::<Result<Vec<_>>>()?;
        if layer_types.len() != num_layers {
            return Err(cfg_err(format!("{} layer_types for {num_layers} layers", layer_types.len())));
        }
        let int = |k: &str| t.get(k).and_then(Json::as_u64).and_then(|v| usize::try_from(v).ok()).ok_or_else(|| cfg_err(format!("missing integer {k}")));
        let linear = crate::linear::LinearAttnConfig {
            num_k_heads: int("linear_num_key_heads")?,
            num_v_heads: int("linear_num_value_heads")?,
            k_head_dim: int("linear_key_head_dim")?,
            v_head_dim: int("linear_value_head_dim")?,
            conv_kernel: int("linear_conv_kernel_dim")?,
        };
        let l = &linear;
        if l.num_k_heads == 0 || !l.num_v_heads.is_multiple_of(l.num_k_heads) || l.k_head_dim == 0 || l.k_head_dim > reference::linear_attention::MAX_DK || l.v_head_dim == 0 || l.conv_kernel == 0 {
            return Err(Error::Unsupported(format!("linear attention {l:?}: need Hv % Hk == 0, 1 <= Dk <= {}, Dv >= 1, kernel >= 1", reference::linear_attention::MAX_DK)));
        }
        let rp = t.get("rope_parameters").filter(|r| !r.is_null());
        let prf = t.get("partial_rotary_factor").or_else(|| rp.and_then(|r| r.get("partial_rotary_factor"))).and_then(Json::as_f64).unwrap_or(1.0);
        let rotary_dim = (head_dim as f64 * prf) as usize; // HF: int(head_dim * factor)
        if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) || rotary_dim > head_dim {
            return Err(Error::Unsupported(format!("partial_rotary_factor {prf} gives {rotary_dim} rotary dims of {head_dim}")));
        }
        let attn_output_gate = t.get("attn_output_gate").and_then(Json::as_bool).unwrap_or(true);
        Ok(Some(HybridConfig { layer_types, linear, rotary_dim, attn_output_gate, zero_centred_norms: true }))
    }
}

/// MLX `quantization` config: default (group, bits) plus per-module overrides
/// (`"<module>": {group_size, bits}`, or `false` for a module left unquantised).
#[derive(Clone, Debug, PartialEq)]
pub struct Quantization {
    pub group_size: usize,
    pub bits: u32,
    pub overrides: HashMap<String, Option<(usize, u32)>>,
}

impl Quantization {
    fn from_json(q: &Json) -> Result<Quantization> {
        let gb = |o: &Json, what: &str| -> Result<(usize, u32)> {
            let g = o.get("group_size").and_then(Json::as_u64).and_then(|v| usize::try_from(v).ok());
            let b = o.get("bits").and_then(Json::as_u64).and_then(|v| u32::try_from(v).ok());
            g.zip(b).ok_or_else(|| cfg_err(format!("quantization{what} needs integer group_size and bits")))
        };
        if let Some(mode) = q.get("mode").and_then(Json::as_str)
            && mode != "affine"
        {
            return Err(Error::Unsupported(format!("quantization mode {mode:?}")));
        }
        let (group_size, bits) = gb(q, "")?;
        let mut overrides = HashMap::new();
        for (k, v) in q.as_object().unwrap_or(&[]) {
            match v {
                Json::Object(_) => {
                    overrides.insert(k.clone(), Some(gb(v, &format!(".{k}"))?));
                }
                Json::Bool(false) => {
                    overrides.insert(k.clone(), None);
                }
                _ => {}
            }
        }
        Ok(Quantization { group_size, bits, overrides })
    }

    /// (group, bits) for `module`, or `None` if it is configured unquantised.
    pub fn for_module(&self, module: &str) -> Option<(usize, u32)> {
        match self.overrides.get(module) {
            Some(o) => *o,
            None => Some((self.group_size, self.bits)),
        }
    }
}

impl Config {
    pub fn from_json(root: &Json) -> Result<Config> {
        let t = root.get("text_config").unwrap_or(root);
        let int = |k: &str| t.get(k).and_then(Json::as_u64).and_then(|v| usize::try_from(v).ok());
        let need = |k: &str| int(k).ok_or_else(|| cfg_err(format!("missing integer {k}")));
        let (hidden_size, num_heads) = (need("hidden_size")?, need("num_attention_heads")?);
        if num_heads == 0 {
            return Err(cfg_err("num_attention_heads is 0"));
        }
        // rope: plain (or multimodal sections, which reduce to plain RoPE for text) only.
        // Older configs: rope_theta + rope_scaling; newer (transformers v5): rope_parameters.
        let rp = t.get("rope_parameters").filter(|r| !r.is_null());
        for rs in [t.get("rope_scaling").filter(|r| !r.is_null()), rp].into_iter().flatten() {
            let ty = rs.get("rope_type").or_else(|| rs.get("type")).and_then(Json::as_str).unwrap_or("default");
            if ty != "default" {
                return Err(Error::Unsupported(format!("rope type {ty:?}")));
            }
        }
        let rope_theta = t
            .get("rope_theta")
            .or_else(|| rp.and_then(|r| r.get("rope_theta")))
            .and_then(Json::as_f64)
            .ok_or_else(|| cfg_err("missing rope_theta (top level or rope_parameters)"))?;
        let tie = t.get("tie_word_embeddings").or_else(|| root.get("tie_word_embeddings")).and_then(Json::as_bool);
        let num_layers = need("num_hidden_layers")?;
        let head_dim = int("head_dim").unwrap_or(hidden_size / num_heads);
        let moe = crate::moe::MoeConfig::from_json(t)?;
        let hybrid = HybridConfig::from_json(t, head_dim, num_layers, moe.is_some())?;
        let quantization = match root.get("quantization").filter(|q| !q.is_null()) {
            Some(q) => Some(Quantization::from_json(q)?),
            None => None,
        };
        Ok(Config {
            hidden_size,
            num_layers,
            num_heads,
            num_kv_heads: int("num_key_value_heads").unwrap_or(num_heads),
            head_dim,
            intermediate_size: need("intermediate_size")?,
            vocab_size: need("vocab_size")?,
            rms_norm_eps: t.get("rms_norm_eps").and_then(Json::as_f64).ok_or_else(|| cfg_err("missing rms_norm_eps"))? as f32,
            rope_theta,
            tie_word_embeddings: tie,
            quantization,
            moe,
            hybrid,
        })
    }
}

/// All tensors of a model directory (one or more safetensors files).
pub struct Weights {
    files: Vec<SafeTensors>,
    index: HashMap<String, usize>,
    arrays: HashMap<String, Array>,
    /// GGUF block-quantised weights (Q8_0, Q4_K, Q6_K) by name.
    gguf: HashMap<String, GgufWeight>,
}

impl Weights {
    /// Which files: those named by `model.safetensors.index.json` (its `weight_map`) if it
    /// exists and every file it names exists (published indexes can be stale); else
    /// `model.safetensors`; else every `model*.safetensors` (as mlx-lm). Other files
    /// (adapters, consolidated copies) are never mixed in.
    pub fn open_dir(dir: &Path, device: Device) -> Result<Weights> {
        let index_path = dir.join("model.safetensors.index.json");
        let mut from_index = None;
        if index_path.exists() {
            let text = std::fs::read(&index_path).map_err(|e| Error::Io(format!("{}: {e}", index_path.display())))?;
            let j = json::parse_bytes(&text)?;
            let map = j.get("weight_map").and_then(Json::as_object).ok_or_else(|| Error::Format("index without weight_map".into()))?;
            let mut names: Vec<&str> = map.iter().map(|(_, f)| f.as_str().ok_or_else(|| Error::Format("weight_map value".into()))).collect::<Result<_>>()?;
            names.sort_unstable();
            names.dedup();
            if let Some(bad) = names.iter().find(|n| n.contains('/') || n.contains('\\') || n.starts_with('.')) {
                return Err(Error::Format(format!("weight_map file name {bad:?}")));
            }
            let paths: Vec<_> = names.into_iter().map(|n| dir.join(n)).collect();
            if paths.iter().all(|p| p.exists()) {
                from_index = Some(paths);
            }
        }
        let mut paths = match from_index {
            Some(p) => p,
            None if dir.join("model.safetensors").exists() => vec![dir.join("model.safetensors")],
            None => std::fs::read_dir(dir)
                .map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    n.starts_with("model") && n.ends_with(".safetensors")
                })
                .collect(),
        };
        paths.sort();
        if paths.is_empty() {
            return Err(Error::InvalidArgument(format!("no .safetensors files in {}", dir.display())));
        }
        let mut files = vec![];
        let mut index = HashMap::new();
        for p in paths {
            let st = SafeTensors::open(&p, device)?;
            for name in st.names() {
                if index.insert(name.to_string(), files.len()).is_some() {
                    return Err(Error::Format(format!("tensor {name:?} appears in more than one file")));
                }
            }
            files.push(st);
        }
        Ok(Weights { files, index, arrays: HashMap::new(), gguf: HashMap::new() })
    }

    /// Weights given as arrays by name (e.g. a GGUF file's tensors under Hugging Face names).
    pub fn from_arrays(arrays: HashMap<String, Array>) -> Weights {
        Weights { files: vec![], index: HashMap::new(), arrays, gguf: HashMap::new() }
    }

    /// Arrays plus GGUF block-quantised weights, by name.
    pub fn from_parts(arrays: HashMap<String, Array>, gguf: HashMap<String, GgufWeight>) -> Weights {
        Weights { files: vec![], index: HashMap::new(), arrays, gguf }
    }

    /// A GGUF block-quantised weight by name, if `name` is one.
    pub fn gguf(&self, name: &str) -> Option<&GgufWeight> {
        self.gguf.get(name)
    }

    pub fn contains(&self, name: &str) -> bool {
        self.index.contains_key(name) || self.arrays.contains_key(name) || self.gguf.contains_key(name)
    }

    pub fn get(&self, name: &str) -> Result<Array> {
        if let Some(a) = self.arrays.get(name) {
            return Ok(a.clone());
        }
        let &f = self.index.get(name).ok_or_else(|| Error::Format(format!("missing tensor {name:?}")))?;
        self.files[f].get(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.index.keys().chain(self.arrays.keys()).chain(self.gguf.keys()).map(String::as_str)
    }
}

/// `y = x @ W^T (+ b)`: dense `W` [out, in], MLX-quantised, or GGUF block-quantised.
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
        let (y, bias) = match self {
            Linear::Dense { w, bias } => (x.try_matmul(&w.t())?, bias),
            Linear::Quantized { wq, scales, biases, group, bits, bias } => (x.try_quantized_matmul(wq, scales, biases, *group, *bits)?, bias),
            Linear::Gguf { w, bias } => (x.try_gguf_matmul(w)?, bias),
        };
        match bias {
            Some(b) => y.try_binary(b, crate::BinaryOp::Add),
            None => Ok(y),
        }
    }

    /// One layer computing all of `parts` (same input): their weight rows stacked, outputs
    /// concatenated along the last axis. Every output keeps its own FMA chain, so this is
    /// bit-identical to running the parts separately; it only makes fewer, larger
    /// dispatches. `None` if the parts differ in kind, dtype, quantisation or bias presence.
    /// The stacked weights are evaluated (materialised) here.
    pub fn fuse(parts: &[&Linear]) -> Result<Option<Linear>> {
        // biases must be all absent or all of one dtype and device to be concatenated
        let same_bias = |a: &Option<Array>, b: &Option<Array>| match (a, b) {
            (None, None) => true,
            (Some(x), Some(y)) => x.dtype() == y.dtype() && x.device() == y.device() && x.ndim() == 1 && y.ndim() == 1,
            _ => false,
        };
        let cat = |xs: Vec<&Array>| Array::try_concatenate(&xs, 0);
        let fused = match parts {
            // GGUF weights stay separate (stacking only saves dispatches, never changes bits)
            [] | [Linear::Gguf { .. }, ..] => return Ok(None),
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
            Linear::Gguf { .. } => {}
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
}

/// Token embedding table (dense or quantised); can serve as a tied output projection.
pub struct Embedding(Linear);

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
            Linear::Dense { w, .. } => w.try_take_rows(&idx),
            Linear::Quantized { wq, scales, biases, group, bits, .. } => {
                Array::try_dequantize(&wq.try_take_rows(&idx)?, &scales.try_take_rows(&idx)?, &biases.try_take_rows(&idx)?, *group, *bits)
            }
            // GGUF tables: gather the quantised rows, dequantise to f32 (the activation dtype
            // of GGUF models with a quantised embedding, as in llama.cpp)
            Linear::Gguf { w, .. } => w.try_take_rows(&idx)?.try_dequantize(crate::Dtype::F32),
        }
    }
}

pub struct RmsNorm {
    pub weight: Array,
    pub eps: f32,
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

/// Several projections of one input: one stacked layer (outputs split as views) or the
/// separate layers. Both give identical bits.
pub enum Projections {
    Fused { layer: Linear, sizes: Vec<usize> },
    Separate(Vec<Linear>),
}

impl Projections {
    pub fn new(parts: Vec<Linear>) -> Result<Projections> {
        let refs: Vec<&Linear> = parts.iter().collect();
        Ok(match Linear::fuse(&refs)? {
            Some(layer) => Projections::Fused { layer, sizes: parts.iter().map(Linear::out_features).collect() },
            None => Projections::Separate(parts),
        })
    }

    /// Each projection of `x`, in order.
    pub fn forward(&self, x: &Array) -> Result<Vec<Array>> {
        match self {
            Projections::Separate(ls) => ls.iter().map(|l| l.forward(x)).collect(),
            Projections::Fused { layer, sizes } => {
                // last-axis slices: for one token ([.., 1, N]) they are row-major views, so
                // the reshape/swiglu that follow copy nothing; with T > 1 (prefill) they do
                let y = layer.forward(x)?;
                let mut out = vec![];
                let mut start = 0;
                for &n in sizes {
                    out.push(y.try_slice(-1, start, start + n)?);
                    start += n;
                }
                Ok(out)
            }
        }
    }
}

impl Mlp {
    /// `down(silu(gate(x)) * up(x))`; SiLU and the product in f32 (x / (1 + exp(-x))),
    /// rounded once to the activation dtype: one fused kernel (`Array::swiglu`).
    pub fn forward(&self, x: &Array) -> Result<Array> {
        let gu = self.gate_up.forward(x)?;
        let [g, u] = gu.as_slice() else { return Err(Error::Internal("gate_up yields two outputs".into())) };
        self.down.forward(&Array::try_swiglu(g, u)?)
    }
}

/// A block's feed-forward layer: the dense MLP, or a sparse mixture of experts.
pub enum FeedForward {
    Dense(Mlp),
    Moe(Box<crate::moe::SparseMoe>),
}

impl FeedForward {
    pub fn forward(&self, x: &Array) -> Result<Array> {
        match self {
            FeedForward::Dense(m) => m.forward(x),
            FeedForward::Moe(m) => m.forward(x),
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
    /// The softmax attention, if this is a full-attention layer.
    pub fn attn(&self) -> Option<&Attention> {
        match &self.mixer {
            Mixer::Attention(a) => Some(a),
            Mixer::Linear(_) => None,
        }
    }
    pub fn attn_mut(&mut self) -> Option<&mut Attention> {
        match &mut self.mixer {
            Mixer::Attention(a) => Some(a),
            Mixer::Linear(_) => None,
        }
    }
}

/// Per-layer keys and values of the tokens processed so far. Each layer keeps K and V in
/// capacity buffers [1, Hkv, cap, head_dim] (positions >= len unused); a step writes its
/// new rows with `Array::write_slice`, which reuses the buffer in place because the cache
/// is its only holder, and attention reads a [.., 0..len, ..] view (no copy). Capacity
/// doubles (from 256) when exhausted.
pub struct KvCache {
    layers: Vec<Option<(Array, Array)>>,
    /// Linear-attention layers' recurrent states (`None` for attention layers and before the
    /// first token).
    linear: Vec<Option<crate::linear::LinearState>>,
    len: usize,
}

/// Smallest cache capacity, in tokens.
const KV_MIN_CAPACITY: usize = 256;

impl KvCache {
    /// Tokens of storage currently reserved per layer.
    pub fn capacity(&self) -> usize {
        self.layers.iter().flatten().map(|(k, _)| k.shape()[2]).next().unwrap_or(0)
    }
}

impl KvCache {
    /// Tokens cached.
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Layer `i`'s recurrent state, if it is a linear-attention layer that has seen tokens.
    pub fn linear_state(&self, i: usize) -> Option<&crate::linear::LinearState> {
        self.linear.get(i).and_then(Option::as_ref)
    }
}

/// Llama-family decoder: Llama, Qwen2 (q/k/v biases), Qwen3 (q/k norms); tied or separate
/// output projection.
pub struct LlamaModel {
    pub config: Config,
    pub embed: Embedding,
    pub layers: Vec<Block>,
    pub norm: RmsNorm,
    /// `None`: tied to the embedding.
    pub lm_head: Option<Linear>,
    pub device: Device,
    /// A LoRA adapter applied by every forward (`None`: the base model).
    pub adapter: Option<crate::lora::LoraAdapter>,
    /// Attention implementation: `Exact` (default) or the opt-in `Flash` (a different
    /// numerical definition; docs/FP_CONTRACT.md, "Flash attention (opt-in)").
    pub attn_impl: crate::AttnImpl,
}

impl LlamaModel {
    /// Load `config.json` and the safetensors weights of `dir`.
    pub fn load(dir: impl AsRef<Path>, device: Device) -> Result<LlamaModel> {
        let dir = dir.as_ref();
        let cfg_path = dir.join("config.json");
        let text = std::fs::read(&cfg_path).map_err(|e| Error::Io(format!("{}: {e}", cfg_path.display())))?;
        let config = Config::from_json(&json::parse_bytes(&text)?)?;
        let w = Weights::open_dir(dir, device)?;
        LlamaModel::from_weights(config, &w, device)
    }

    pub fn from_weights(config: Config, w: &Weights, device: Device) -> Result<LlamaModel> {
        // locate the decoder: "<prefix>embed_tokens.weight" (e.g. "model." or "language_model.model.")
        let embed_name = w
            .names()
            .filter(|n| n.ends_with("embed_tokens.weight"))
            .min_by_key(|n| n.len())
            .ok_or_else(|| Error::Format("no embed_tokens.weight tensor".into()))?
            .to_string();
        let p = embed_name.trim_end_matches("embed_tokens.weight").to_string();
        let g = config.quantization.as_ref();
        // mlx-lm's conversion (`sanitize`) stores conv weights as [C, K, 1] and has already
        // added 1 to the zero-centred norms: such a checkpoint's norms are applied as stored
        let mlx_layout = config.hybrid.as_ref().is_some_and(|h| {
            let first = h.layer_types.iter().position(|&k| k == LayerKind::Linear);
            first.is_some_and(|i| {
                let cw = w.get(&format!("{p}layers.{i}.linear_attn.conv1d.weight"));
                cw.is_ok_and(|a| a.ndim() == 3 && a.shape()[2] == 1 && h.linear.conv_kernel > 1)
            })
        });
        let zc = !mlx_layout && config.hybrid.as_ref().is_some_and(|h| h.zero_centred_norms);
        let norm = |name: &str| -> Result<RmsNorm> {
            let weight = w.get(&format!("{name}.weight"))?;
            // zero-centred (Qwen3.5): 1 + w in f32, once
            let weight = if zc {
                let w1 = weight.try_astype(crate::Dtype::F32)?.try_binary(&Array::scalar(1.0, device)?, crate::BinaryOp::Add)?;
                crate::eval(&[&w1])?;
                w1
            } else {
                weight
            };
            Ok(RmsNorm { weight, eps: config.rms_norm_eps })
        };
        let lin = |name: &str| Linear::load(w, name, g);
        let opt_norm = |name: &str| if w.contains(&format!("{name}.weight")) { norm(name).map(Some) } else { Ok(None) };
        let mut layers = vec![];
        for i in 0..config.num_layers {
            let l = format!("{p}layers.{i}");
            let kind = config.hybrid.as_ref().map_or(LayerKind::Full, |h| h.layer_types[i]);
            let mixer = match kind {
                LayerKind::Linear => {
                    let hy = config.hybrid.as_ref().ok_or_else(|| Error::Internal("linear layer without a hybrid config".into()))?;
                    Mixer::Linear(Box::new(crate::linear::GatedDeltaNet::load(w, &format!("{l}.linear_attn"), &hy.linear, config.rms_norm_eps, g)?))
                }
                LayerKind::Full => {
                    let output_gate = config.hybrid.as_ref().is_some_and(|h| h.attn_output_gate);
                    let q = lin(&format!("{l}.self_attn.q_proj"))?;
                    let want = config.num_heads * config.head_dim * if output_gate { 2 } else { 1 };
                    if output_gate && q.out_features() != want {
                        return Err(Error::Format(format!("{l}.self_attn.q_proj has {} outputs; a gated attention needs {want}", q.out_features())));
                    }
                    Mixer::Attention(Attention {
                        qkv: Projections::new(vec![q, lin(&format!("{l}.self_attn.k_proj"))?, lin(&format!("{l}.self_attn.v_proj"))?])?,
                        o: lin(&format!("{l}.self_attn.o_proj"))?,
                        q_norm: opt_norm(&format!("{l}.self_attn.q_norm"))?,
                        k_norm: opt_norm(&format!("{l}.self_attn.k_norm"))?,
                        output_gate,
                    })
                }
            };
            layers.push(Block {
                mixer,
                mlp: match &config.moe {
                    Some(mc) if mc.is_sparse(i) => FeedForward::Moe(Box::new(crate::moe::SparseMoe::load(w, &format!("{l}.mlp"), mc, g)?)),
                    _ => FeedForward::Dense(Mlp {
                        gate_up: Projections::new(vec![lin(&format!("{l}.mlp.gate_proj"))?, lin(&format!("{l}.mlp.up_proj"))?])?,
                        down: lin(&format!("{l}.mlp.down_proj"))?,
                    }),
                },
                input_norm: norm(&format!("{l}.input_layernorm"))?,
                post_attn_norm: norm(&format!("{l}.post_attention_layernorm"))?,
            });
        }
        // output projection: "<root>lm_head" next to "<root>model." (a whole dotted
        // component), else a top-level "lm_head"
        let root = if p == "model." { Some("") } else { p.strip_suffix(".model.").map(|r| &p[..r.len() + 1]) };
        let head = root.map(|r| format!("{r}lm_head")).into_iter().chain([String::from("lm_head")]).find(|h| w.contains(&format!("{h}.weight")));
        let lm_head = match (config.tie_word_embeddings, head) {
            (Some(true), _) | (None, None) => None,
            (_, Some(h)) => Some(lin(&h)?),
            (Some(false), None) => return Err(Error::Format("tie_word_embeddings is false but there is no lm_head.weight".into())),
        };
        let embed = Embedding(lin(embed_name.trim_end_matches(".weight"))?);
        if embed.0.out_features() != config.vocab_size || embed.0.in_features() != config.hidden_size {
            return Err(Error::Format(format!(
                "embedding is [{}, {}], config has vocab_size {} and hidden_size {}",
                embed.0.out_features(),
                embed.0.in_features(),
                config.vocab_size,
                config.hidden_size
            )));
        }
        let final_norm = norm(&format!("{p}norm"))?;
        Ok(LlamaModel { config, embed, layers, norm: final_norm, lm_head, device, adapter: None, attn_impl: crate::AttnImpl::Exact })
    }

    pub fn new_cache(&self) -> KvCache {
        KvCache { layers: (0..self.layers.len()).map(|_| None).collect(), linear: (0..self.layers.len()).map(|_| None).collect(), len: 0 }
    }

    /// Logits for `tokens` appended after the cached ones: [T, vocab], or [1, vocab] for
    /// the last position only. Builds a lazy graph and extends `cache` with it (the cache's
    /// arrays are evaluated together with the logits). An attached [`LlamaModel::adapter`]
    /// is applied (docs/FP_CONTRACT.md "LoRA").
    pub fn forward(&self, tokens: &[u32], cache: &mut KvCache, last_only: bool) -> Result<Array> {
        let x = self.hidden(tokens, 1, Some(cache))?;
        let t = tokens.len();
        let x = if last_only { x.try_slice(0, t - 1, t)? } else { x };
        self.logits_from_hidden(&x)
    }

    /// Hidden states [T, hidden] (before the final norm) of `tokens` from position 0,
    /// without a KV cache: the training path. Always uses the default exact attention
    /// (differentiable), whatever [`LlamaModel::attn_impl`] is. So it is bit-identical to the
    /// rows a cached prefill computes with `AttnImpl::Exact` (attention reads the keys directly
    /// instead of a cache view), but not to a cached prefill with `AttnImpl::Flash`, which is a
    /// different numerical definition.
    pub fn hidden_states(&self, tokens: &[u32]) -> Result<Array> {
        self.hidden(tokens, 1, None)
    }

    /// Hidden states [B, T, hidden] of `batch` sequences of T tokens each (`tokens` row-major,
    /// [B·T]), all from position 0, without a KV cache: the batched training path. The causal
    /// mask is the single-sequence one, so with RIGHT padding (each row's real tokens first, then
    /// pad ids) every real row equals the single-sequence forward of that row's real tokens, bit
    /// for bit, except for an FTZ zero-sign corner (docs/FP_CONTRACT.md "LoRA", padded batch).
    pub fn hidden_states_batch(&self, tokens: &[u32], batch: usize) -> Result<Array> {
        if batch == 0 || !tokens.len().is_multiple_of(batch) {
            return Err(Error::InvalidArgument(format!("{} tokens do not form {batch} equal rows", tokens.len())));
        }
        let t = tokens.len() / batch;
        self.hidden(tokens, batch, None)?.try_reshape(&[batch, t, self.config.hidden_size])
    }

    /// Final norm and output projection of hidden rows [N, hidden]: logits [N, vocab]. Every
    /// op is per row, so any subset of rows gives the bits of the full forward's rows.
    pub fn logits_from_hidden(&self, x: &Array) -> Result<Array> {
        let x = self.norm.forward(x)?;
        match &self.lm_head {
            Some(h) => h.forward(&x),
            None => self.embed.0.forward(&x),
        }
    }

    /// `b` rows of `tokens.len() / b` tokens (row-major); a cache only with `b == 1`. Returns
    /// [b·T, hidden].
    fn hidden(&self, tokens: &[u32], b: usize, cache: Option<&mut KvCache>) -> Result<Array> {
        let c = &self.config;
        if b == 0 || !tokens.len().is_multiple_of(b) || (b > 1 && cache.is_some()) {
            return Err(Error::InvalidArgument(format!("forward of {} tokens as {b} rows (a KV cache needs one row)", tokens.len())));
        }
        let t = tokens.len() / b;
        if t == 0 {
            return Err(Error::InvalidArgument("forward needs at least one token".into()));
        }
        let offset = match &cache {
            Some(cache) if cache.layers.len() != self.layers.len() => {
                return Err(Error::InvalidArgument(format!("cache has {} layers, model {}", cache.layers.len(), self.layers.len())));
            }
            Some(cache) => cache.len,
            None => 0,
        };
        if let Some(ad) = &self.adapter {
            if self.config.hybrid.is_some() {
                return Err(Error::Unsupported("LoRA adapters on a hybrid linear-attention model".into()));
            }
            ad.check_model(self)?;
        }
        let dev = self.device;
        let off32 = u32::try_from(offset).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
        let rotary = c.hybrid.as_ref().map_or(c.head_dim, |h| h.rotary_dim);
        let (cos, sin) = crate::rope_tables(off32, t, rotary, c.rope_theta, 1.0, dev)?;
        let scale = 1.0 / (c.head_dim as f32).sqrt();
        let mask = AttnMask::Causal { offset: off32, window: 0 };
        let mut x = self.embed.forward(tokens, dev)?.try_reshape(&[b, t, c.hidden_size])?;
        // new per-layer keys/values, committed to `cache` only if the whole forward succeeds
        let mut new_kv = Vec::with_capacity(self.layers.len());
        let mut new_lin = Vec::with_capacity(self.layers.len());
        let add = |a: &Array, b: &Array| a.try_binary(b, crate::BinaryOp::Add);
        for (i, layer) in self.layers.iter().enumerate() {
            let lora = |m: crate::lora::Module| self.adapter.as_ref().and_then(|ad| ad.get(i, m));
            use crate::lora::Module as M;
            let h = layer.input_norm.forward(&x)?;
            let a = match &layer.mixer {
                Mixer::Attention(a) => a,
                Mixer::Linear(la) => {
                    let prev = match cache.as_deref() {
                        Some(cache) => cache.linear[i].clone(),
                        None => None,
                    };
                    let (y, st) = la.forward(&h, prev.as_ref())?;
                    new_kv.push(None);
                    new_lin.push(Some(st));
                    x = add(&x, &y)?;
                    let hm = layer.post_attn_norm.forward(&x)?;
                    x = add(&x, &layer.mlp.forward(&hm)?)?;
                    continue;
                }
            };
            let qkv = crate::lora::adapt_all(a.qkv.forward(&h)?, &h, &[lora(M::Q), lora(M::K), lora(M::V)])?;
            let [yq, yk, yv] = qkv.as_slice() else { return Err(Error::Internal("qkv yields three outputs".into())) };
            // gated attention: per head [query | gate]
            let (yq, gate) = if a.output_gate {
                let qg = yq.try_reshape(&[b, t, c.num_heads, 2 * c.head_dim])?;
                let gate = qg.try_slice(-1, c.head_dim, 2 * c.head_dim)?.try_reshape(&[b, t, c.num_heads * c.head_dim])?;
                (qg.try_slice(-1, 0, c.head_dim)?, Some(gate))
            } else {
                (yq.clone(), None)
            };
            let yq = &yq;
            let heads = |y: &Array, n: usize, norm: &Option<RmsNorm>| -> Result<Array> {
                let y = y.try_reshape(&[b, t, n, c.head_dim])?;
                let y = match norm {
                    Some(nm) => nm.forward(&y)?,
                    None => y,
                };
                y.try_transpose(&[0, 2, 1, 3]) // [1, n, T, hd]
            };
            let q = heads(yq, c.num_heads, &a.q_norm)?.try_rope(&cos, &sin, false)?;
            let k = heads(yk, c.num_kv_heads, &a.k_norm)?.try_rope(&cos, &sin, false)?;
            let v = heads(yv, c.num_kv_heads, &None)?;
            let o = match cache.as_deref() {
                // without a cache: the training/loss path, always the default (exact, differentiable)
                // attention whatever `attn_impl` says; flash is for cached generation
                None => crate::AttnImpl::Exact.attend(&q, &k, &v, scale, mask)?,
                Some(cache) => {
                    let need = offset + t;
                    let append = |buf: Option<&Array>, new: &Array| -> Result<Array> {
                        match buf {
                            Some(b) if b.shape()[2] >= need => Array::try_write_slice(b, new, 2, offset),
                            _ => {
                                // (re)allocate: zeros of the new capacity, old rows, then the new ones
                                let cap = need.next_power_of_two().max(KV_MIN_CAPACITY);
                                let zeros = Array::scalar(0.0, dev)?.try_astype(new.dtype())?.try_broadcast_to(&[1, c.num_kv_heads, cap, c.head_dim])?.try_contiguous()?;
                                let grown = match buf {
                                    Some(b) if offset > 0 => Array::try_write_slice(&zeros, &b.try_slice(2, 0, offset)?, 2, 0)?,
                                    _ => zeros,
                                };
                                Array::try_write_slice(&grown, new, 2, offset)
                            }
                        }
                    };
                    let (kb, vb) = match &cache.layers[i] {
                        Some((pk, pv)) => (append(Some(pk), &k)?, append(Some(pv), &v)?),
                        None => (append(None, &k)?, append(None, &v)?),
                    };
                    let o = self.attn_impl.attend(&q, &kb.try_slice(2, 0, need)?, &vb.try_slice(2, 0, need)?, scale, mask)?;
                    new_kv.push(Some((kb, vb)));
                    new_lin.push(None);
                    o
                }
            };
            let o = o.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[b, t, c.num_heads * c.head_dim])?;
            let o = match &gate {
                Some(g) => o.try_binary(&crate::linear::sigmoid_f32(&g.try_astype(crate::Dtype::F32)?)?.try_astype(o.dtype())?, crate::BinaryOp::Mul)?,
                None => o,
            };
            let [yo] = crate::lora::adapt_all(vec![a.o.forward(&o)?], &o, &[lora(M::O)])?.try_into().map_err(|_| Error::Internal("o yields one output".into()))?;
            x = add(&x, &yo)?;
            let h = layer.post_attn_norm.forward(&x)?;
            let yd = match &layer.mlp {
                FeedForward::Dense(mlp) => {
                    let gu = crate::lora::adapt_all(mlp.gate_up.forward(&h)?, &h, &[lora(M::Gate), lora(M::Up)])?;
                    let [g, u] = gu.as_slice() else { return Err(Error::Internal("gate_up yields two outputs".into())) };
                    let s = Array::try_swiglu(g, u)?;
                    let [yd] = crate::lora::adapt_all(vec![mlp.down.forward(&s)?], &s, &[lora(M::Down)])?.try_into().map_err(|_| Error::Internal("down yields one output".into()))?;
                    yd
                }
                // MoE layers: adapters attach to attention only (v1); `LoraAdapter::new`/`load`
                // refuse MLP targets on them, so none can be present here
                FeedForward::Moe(moe) => {
                    if [M::Gate, M::Up, M::Down].into_iter().any(|m| lora(m).is_some()) {
                        return Err(Error::Unsupported(format!("LoRA on the experts of MoE layer {i}")));
                    }
                    moe.forward(&h)?
                }
            };
            x = add(&x, &yd)?;
        }
        if let Some(cache) = cache {
            cache.layers = new_kv;
            cache.linear = new_lin;
            cache.len += t;
        }
        x.try_reshape(&[b * t, c.hidden_size])
    }

    /// Greedy decoding: feed `prompt`, then append argmax tokens until one of `stop` or
    /// `max_new` tokens. Calls `on_token` with each new token as soon as it is known.
    pub fn generate_greedy(&self, prompt: &[u32], max_new: usize, stop: &[u32], mut on_token: impl FnMut(u32)) -> Result<Vec<u32>> {
        let mut cache = self.new_cache();
        let mut out = vec![];
        let mut next = self.forward(prompt, &mut cache, true)?;
        for _ in 0..max_new {
            let tok = next.try_argmax(-1)?.to_bits()?[0];
            out.push(tok);
            on_token(tok);
            if stop.contains(&tok) {
                break;
            }
            next = self.forward(&[tok], &mut cache, true)?;
        }
        Ok(out)
    }

    /// Sampled decoding: as [`LlamaModel::generate_greedy`], but the token at step s is
    /// `random::sample(logits_s, params, key.fold_in(s))`. With temperature 0 it equals
    /// greedy decoding token for token. The same key gives the same tokens on every run and
    /// on either device.
    pub fn generate_sampled(
        &self,
        prompt: &[u32],
        max_new: usize,
        stop: &[u32],
        params: &crate::random::SamplingParams,
        key: crate::random::Key,
        mut on_token: impl FnMut(u32),
    ) -> Result<Vec<u32>> {
        params.validate()?;
        let mut cache = self.new_cache();
        let mut out = vec![];
        let mut next = self.forward(prompt, &mut cache, true)?;
        for s in 0..max_new {
            let step = u32::try_from(s).map_err(|_| Error::Unsupported("more than 2^32 sampled tokens".into()))?;
            let tok = crate::random::sample(&next, params, key.fold_in(step))?.to_bits()?[0];
            out.push(tok);
            on_token(tok);
            if stop.contains(&tok) {
                break;
            }
            next = self.forward(&[tok], &mut cache, true)?;
        }
        Ok(out)
    }
}
