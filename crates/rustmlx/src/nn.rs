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
pub use crate::kvcache::{KvCache, KvCacheConfig};
use std::collections::HashMap;
use std::path::Path;

pub(crate) fn cfg_err(m: impl std::fmt::Display) -> Error {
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
    /// RoPE frequency scaling (docs/FP_CONTRACT_ROPE.md).
    pub rope_scaling: crate::rope::Scaling,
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

pub use crate::linear::{HybridConfig, LayerKind};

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
        let (rope_theta, rope_scaling) = (crate::rope::theta_from_config(t)?, crate::rope::scaling_from_config(t)?);
        let tie = t.get("tie_word_embeddings").or_else(|| root.get("tie_word_embeddings")).and_then(Json::as_bool);
        let num_layers = need("num_hidden_layers")?;
        let head_dim = int("head_dim").unwrap_or(hidden_size / num_heads);
        let moe = crate::moe::MoeConfig::from_json(t)?;
        let hybrid = crate::linear::hybrid_from_json(t, head_dim, num_layers, moe.is_some())?;
        crate::rope::check_config(t, head_dim, hybrid.as_ref().map(|h| h.rotary_dim), &rope_scaling)?;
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
            rope_scaling,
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
    /// The softmax attention of a full-attention layer.
    pub fn attn(&self) -> Option<&Attention> {
        if let Mixer::Attention(a) = &self.mixer { Some(a) } else { None }
    }
    pub fn attn_mut(&mut self) -> Option<&mut Attention> {
        if let Mixer::Attention(a) = &mut self.mixer { Some(a) } else { None }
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
            let kind = crate::linear::layer_kind(&config, i)?;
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

    /// An empty cache in the default (full) mode.
    pub fn new_cache(&self) -> KvCache {
        KvCache::new(self.layers.len(), KvCacheConfig::default())
    }

    /// An empty cache in mode `config` (docs/FP_CONTRACT.md "KV cache modes": every mode other
    /// than the default is a different model).
    pub fn new_cache_with(&self, config: KvCacheConfig) -> Result<KvCache> {
        config.validate(self.config.head_dim)?;
        Ok(KvCache::new(self.layers.len(), config))
    }

    /// KV memory of this model for a cache in mode `config` whose first call has `prompt`
    /// tokens and which reaches `context` tokens, used as `usage` says ([`crate::kvcache::estimate`];
    /// hybrids: the attention layers' rows plus the linear layers' constant-size states).
    pub fn kv_estimate(&self, prompt: usize, context: usize, config: &KvCacheConfig, usage: crate::kvcache::KvUse) -> crate::kvcache::KvEstimate {
        crate::linear::kv_estimate(self, prompt, context, config, usage)
    }

    /// Logits for `tokens` appended after the cached ones: [T, vocab], or [1, vocab] for
    /// the last position only. Builds a lazy graph and extends `cache` with it (the cache's
    /// arrays are evaluated together with the logits). An attached [`LlamaModel::adapter`]
    /// is applied (docs/FP_CONTRACT.md "LoRA").
    ///
    /// When the cache's mode bounds the tokens per call ([`KvCacheConfig::chunk`]), longer
    /// inputs run as consecutive chunks, each evaluated before the next (bounded activation
    /// memory); the rows equal one call's rows (docs/FP_CONTRACT.md "KV cache modes", chunked
    /// prefill). Such a chunked call is atomic: if any chunk fails, the cache is rolled back
    /// to its state before the call (docs/inference.md; `KvEstimate::checkpoint_bytes`).
    ///
    /// A call that runs as one chunk (decode steps, and every call when the mode has no
    /// chunk) is not atomic: it extends `cache` as it builds the lazy graph and the caller's
    /// evaluation computes the new rows. If that evaluation fails, the cache holds the call's
    /// pending rows: evaluate them again or discard the cache. (A hybrid's multi-token call
    /// evaluates here, with its linear states, and is atomic.)
    pub fn forward(&self, tokens: &[u32], cache: &mut KvCache, last_only: bool) -> Result<Array> {
        self.forward_in(tokens, cache, last_only, None)
    }

    /// `forward`; a chunk passes its call's end as `rope_len` (read by dynamic NTK RoPE).
    fn forward_in(&self, tokens: &[u32], cache: &mut KvCache, last_only: bool, rope_len: Option<u64>) -> Result<Array> {
        let t = tokens.len();
        if let Some(c) = cache.config().chunk()
            && t > c
        {
            let end = rope_len.unwrap_or((cache.len() + t) as u64);
            let mut ck = cache.checkpoint()?;
            let mut chunks = |cache: &mut KvCache| -> Result<Array> {
                let mut rows = vec![];
                for (n, part) in tokens.chunks(c).enumerate() {
                    cache.begin_chunk(&mut ck, part.len())?;
                    let last = (n + 1) * c >= t;
                    if last || !last_only {
                        let y = self.forward_in(part, cache, last_only, Some(end))?;
                        let mut roots = cache.arrays();
                        roots.push(&y);
                        crate::eval(&roots)?;
                        rows.push(y);
                    } else {
                        // only the cache is needed from this chunk
                        self.hidden(part, 1, Some(cache), Some(end))?;
                        crate::eval(&cache.arrays())?;
                    }
                }
                let refs: Vec<&Array> = rows.iter().collect();
                if refs.len() == 1 { Ok(rows.swap_remove(0)) } else { Array::try_concatenate(&refs, 0) }
            };
            let out = chunks(cache);
            if out.is_err() {
                cache.rollback(ck);
            }
            return out;
        }
        let ck = if t > 1 && self.config.hybrid.is_some() { Some(cache.checkpoint_chunk(t)?) } else { None };
        let run = |cache: &mut KvCache| -> Result<Array> {
            let x = self.hidden(tokens, 1, Some(cache), rope_len)?;
            let y = self.logits_from_hidden(&if last_only { x.try_slice(0, t - 1, t)? } else { x })?;
            ck.is_some().then(|| crate::linear::eval_with_states(&y, cache)).transpose()?;
            Ok(y)
        };
        let out = run(cache);
        if let (Err(_), Some(ck)) = (&out, ck) {
            cache.rollback(ck);
        }
        out
    }

    /// Hidden states [T, hidden] (before the final norm) of `tokens` from position 0,
    /// without a KV cache: the training path. Always uses the default exact attention
    /// (differentiable), whatever [`LlamaModel::attn_impl`] is. So it is bit-identical to the
    /// rows a cached prefill computes with `AttnImpl::Exact` (attention reads the keys directly
    /// instead of a cache view), but not to a cached prefill with `AttnImpl::Flash`, which is a
    /// different numerical definition.
    pub fn hidden_states(&self, tokens: &[u32]) -> Result<Array> {
        self.hidden(tokens, 1, None, None)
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
        self.hidden(tokens, batch, None, None)?.try_reshape(&[batch, t, self.config.hidden_size])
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
    /// [b·T, hidden]. `rope_len`: dynamic NTK's L (default: offset + T).
    fn hidden(&self, tokens: &[u32], b: usize, cache: Option<&mut KvCache>, rope_len: Option<u64>) -> Result<Array> {
        let c = &self.config;
        if b == 0 || !tokens.len().is_multiple_of(b) || (b > 1 && cache.is_some()) {
            return Err(Error::InvalidArgument(format!("forward of {} tokens as {b} rows (a KV cache needs one row)", tokens.len())));
        }
        let t = tokens.len() / b;
        if t == 0 {
            return Err(Error::InvalidArgument("forward needs at least one token".into()));
        }
        let offset = match &cache {
            Some(cache) if cache.num_layers() != self.layers.len() => {
                return Err(Error::InvalidArgument(format!("cache has {} layers, model {}", cache.num_layers(), self.layers.len())));
            }
            Some(cache) => cache.len(),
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
        let rope_len = rope_len.unwrap_or((offset + t) as u64);
        let (cos, sin) = crate::rope::scaled_tables(off32, t, rotary, c.rope_theta, &c.rope_scaling, rope_len, dev)?;
        let scale = 1.0 / (c.head_dim as f32).sqrt();
        let mask = AttnMask::Causal { offset: off32, window: 0 };
        let mut x = self.embed.forward(tokens, dev)?.try_reshape(&[b, t, c.hidden_size])?;
        // new per-layer keys/values, committed to `cache` only if this whole graph is built (a
        // chunked `forward` rolls back its earlier chunks if a later one fails)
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
                    let prev = cache.as_deref().and_then(|c| c.linear_state(i)).cloned();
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
                    let (o, kv) = cache.attend(i, &q, &k, &v, scale, self.attn_impl)?;
                    new_kv.push(Some(kv));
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
            cache.commit(new_kv, new_lin, t);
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
        on_token: impl FnMut(u32),
    ) -> Result<Vec<u32>> {
        self.generate_sampled_in(&mut self.new_cache(), prompt, max_new, stop, params, key, on_token)
    }

    /// As [`LlamaModel::generate_sampled`], continuing `cache` (of any mode, see
    /// [`LlamaModel::new_cache_with`]): the prompt is appended after the cached tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_sampled_in(
        &self,
        cache: &mut KvCache,
        prompt: &[u32],
        max_new: usize,
        stop: &[u32],
        params: &crate::random::SamplingParams,
        key: crate::random::Key,
        mut on_token: impl FnMut(u32),
    ) -> Result<Vec<u32>> {
        params.validate()?;
        let mut out = vec![];
        let mut next = self.forward(prompt, cache, true)?;
        for s in 0..max_new {
            let step = u32::try_from(s).map_err(|_| Error::Unsupported("more than 2^32 sampled tokens".into()))?;
            let tok = crate::random::sample(&next, params, key.fold_in(step))?.to_bits()?[0];
            out.push(tok);
            on_token(tok);
            if stop.contains(&tok) {
                break;
            }
            next = self.forward(&[tok], cache, true)?;
        }
        Ok(out)
    }
}
