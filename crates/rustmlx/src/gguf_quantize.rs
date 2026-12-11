//! Quantise a dense GGUF model (F32/F16/BF16 tensors) to Q8_0, Q4_K, Q6_K or a Q4_K_M mix,
//! optionally with an importance matrix.
//!
//! The per-row encoder is `reference::gguf_quant` (pinned in docs/FP_CONTRACT.md, "GGUF
//! quantisation (encoder)"). This module decides each tensor's output type the way
//! `llama-quantize` (llama.cpp `src/llama-quant.cpp`) does, for the dense `llama`/`qwen2`/`qwen3`
//! models rustmlx loads; docs/QUANTIZE.md lists the rules implemented and the ones refused. It
//! copies the metadata (every key with its original type tag), sets `general.file_type` and
//! `general.quantization_version` (and the `quantize.imatrix.*` keys with an imatrix) as
//! llama-quantize does, and writes the tensors in llama-quantize's order (by layer, then name)
//! with [`crate::gguf_write::GgufWriter`].
//!
//! With an imatrix ([`QuantImatrix`]), each quantised tensor whose name has an entry is encoded
//! with that entry's per-column weights ([`crate::imatrix::Imatrix::quant_weights`]) on every
//! row, as `llama-quantize --imatrix` does; tensors without an entry are encoded without.
//!
//! Deterministic: the output bytes depend only on the input, the [`QuantType`] and the imatrix
//! (the thread count only splits rows between workers; rows are independent).

use crate::gguf::{GgmlType, Gguf, TensorInfo, Value};
use crate::gguf_write::{GgufWriter, TensorSpec};
use crate::imatrix::Imatrix;
use crate::{Device, Error, Result};
use reference::gguf::GgufFormat;
use std::collections::BTreeMap;
use std::path::Path;

/// Target of a quantisation run.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum QuantType {
    /// Every quantisable tensor Q8_0 (`llama-quantize ... Q8_0`).
    Q8_0,
    /// Every quantisable tensor Q4_K, no mixing (`llama-quantize --pure ... Q4_K_M`).
    Q4K,
    /// Every quantisable tensor Q6_K (`llama-quantize ... Q6_K`).
    Q6K,
    /// llama.cpp's Q4_K_M mix: Q4_K, with Q6_K for the output (or tied) embedding and for some
    /// `attn_v` and `ffn_down` layers.
    Q4KM,
}

impl QuantType {
    /// Parse `q8_0`, `q6_k`, `q4_k_m`, `q4_k` (an alias of `q4_k_m`, as in `llama-quantize`) or
    /// `q4_k_pure` (every tensor Q4_K, as `llama-quantize --pure`), case-insensitive.
    pub fn parse(s: &str) -> Option<QuantType> {
        match s.to_ascii_lowercase().as_str() {
            "q8_0" => Some(QuantType::Q8_0),
            "q4_k" => Some(QuantType::Q4KM),
            "q4_k_pure" => Some(QuantType::Q4K),
            "q6_k" => Some(QuantType::Q6K),
            "q4_k_m" => Some(QuantType::Q4KM),
            _ => None,
        }
    }

    /// llama.cpp `llama_ftype` written to `general.file_type` (`include/llama.h`):
    /// MOSTLY_Q8_0 = 7, MOSTLY_Q4_K_M = 15 (also for the pure Q4_K mix, as `--pure` writes it),
    /// MOSTLY_Q6_K = 18.
    pub fn file_type(self) -> u32 {
        match self {
            QuantType::Q8_0 => 7,
            QuantType::Q4K | QuantType::Q4KM => 15,
            QuantType::Q6K => 18,
        }
    }

    fn base(self) -> GgmlType {
        match self {
            QuantType::Q8_0 => GgmlType::Q8_0,
            QuantType::Q4K | QuantType::Q4KM => GgmlType::Q4_K,
            QuantType::Q6K => GgmlType::Q6_K,
        }
    }
}

/// `GGML_QNT_VERSION`, written to `general.quantization_version`.
pub const QUANTIZATION_VERSION: u32 = 2;

/// An importance matrix for [`quantize_gguf`], with the file name llama-quantize records.
#[derive(Clone, Debug)]
pub struct QuantImatrix {
    /// Written to `quantize.imatrix.file` (llama-quantize writes the file name without its
    /// directory).
    pub file_name: String,
    pub imatrix: Imatrix,
}

impl QuantImatrix {
    /// Read an imatrix file (GGUF or legacy `.dat`).
    pub fn open(path: impl AsRef<Path>) -> Result<QuantImatrix> {
        let path = path.as_ref();
        Ok(QuantImatrix { file_name: base_name(&path.to_string_lossy()), imatrix: Imatrix::open(path)? })
    }
}

/// `std::filesystem::path(p).filename()`: the part after the last `/` (empty for a trailing `/`).
fn base_name(p: &str) -> String {
    p.rsplit('/').next().unwrap_or("").to_string()
}

/// Options of [`quantize_gguf`].
#[derive(Clone, Debug)]
pub struct QuantizeOptions {
    /// Worker threads for the encoder (>= 1). Does not change the output.
    pub threads: usize,
    /// Importance matrix (`llama-quantize --imatrix`), if any.
    pub imatrix: Option<QuantImatrix>,
}

impl Default for QuantizeOptions {
    fn default() -> Self {
        QuantizeOptions { threads: std::thread::available_parallelism().map_or(1, |n| n.get()), imatrix: None }
    }
}

/// What happened to one tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorReport {
    pub name: String,
    pub dims: Vec<usize>,
    pub from: GgmlType,
    pub to: GgmlType,
    /// Bytes written (without alignment padding).
    pub nbytes: usize,
    /// Encoded with importance weights from the imatrix.
    pub imatrix: bool,
}

/// llama.cpp's tensor categories (`tensor_get_category`), the subset its Q4_K_M rules use.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Category {
    Output,
    TokenEmbd,
    AttnV, // attn_v, attn_qkv, attn_kv_b (`category_is_attn_v`)
    FfnDown,
    Other,
}

fn category(name: &str) -> Category {
    if name == "output.weight" {
        Category::Output
    } else if name == "token_embd.weight" || name == "per_layer_token_embd.weight" {
        Category::TokenEmbd
    } else if ["attn_qkv.weight", "attn_qkv_gate.weight", "attn_kv_b.weight", "attn_v.weight"].iter().any(|p| name.contains(p)) {
        Category::AttnV
    } else if ["attn_k.weight", "attn_q.weight", "attn_output.weight", "ffn_up", "ffn_gate", "ffn_latent", "attn_gate.weight"].iter().any(|p| name.contains(p)) {
        Category::Other // matched before ffn_down in llama.cpp, so e.g. "ffn_gate_down" is not ffn_down
    } else if name.contains("ffn_down") {
        Category::FfnDown
    } else {
        Category::Other
    }
}

/// `ggml_n_dims`: 1 + the index of the last dimension > 1.
fn n_dims(dims: &[usize]) -> usize {
    dims.iter().rposition(|&d| d > 1).map_or(1, |i| i + 1)
}

/// llama.cpp `tensor_allows_quantization` for the tensors of dense llama/qwen models.
fn allows_quantization(t: &TensorInfo) -> bool {
    let n = &t.name;
    n_dims(&t.dims) >= 2
        && n.ends_with("weight")
        && !n.contains("_norm.weight")
        && !n.contains("ffn_gate_inp.weight")
        && !n.contains("ffn_gate_tid2eid.weight")
        && !n.contains("mm.a.code_embd")
}

/// llama.cpp `use_more_bits`.
fn use_more_bits(i: usize, n: usize) -> bool {
    i < n / 8 || i >= 7 * n / 8 || (i - n / 8) % 3 == 2 // i >= n/8 here: no negative %
}

/// The layer of `blk.N.` names (-1 otherwise), as llama.cpp's `weight_name_comparer` reads it.
fn layer_of(name: &str) -> i64 {
    name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|n| n.parse().ok()).unwrap_or(-1)
}

/// `tensor_type_fallback` for a row length the target's block size does not divide:
/// Q6_K -> Q8_0, Q4_K -> Q5_0, Q5_K -> Q5_1 (not implemented: an error), F16 when the fallback
/// does not fit either (or there is none, Q8_0).
fn fallback(t: &TensorInfo, ty: GgmlType) -> Result<GgmlType> {
    let nx = t.dims[0];
    if nx.is_multiple_of(ty.block_size()) {
        return Ok(ty);
    }
    match ty {
        GgmlType::Q6_K if nx.is_multiple_of(32) => Ok(GgmlType::Q8_0),
        GgmlType::Q4_K if nx.is_multiple_of(32) => Ok(GgmlType::Q5_0),
        GgmlType::Q5_K if nx.is_multiple_of(32) => Err(Error::Unsupported(format!(
            "tensor {:?}: row length {nx} is not a multiple of 256; llama.cpp falls back to Q5_1, which is not implemented",
            t.name
        ))),
        // llama.cpp (installed build 1579b02, verified with llama-quantize): any other target whose
        // row length does not fit its block falls back to F16 ("must use F16 due to unusual
        // shape"), Q8_0 included
        _ => Ok(GgmlType::F16),
    }
}

/// The order in which llama-quantize visits and writes tensors: its `weights_map` order
/// (`llama-model-loader.h` `weight_name_comparer`), by layer number (`blk.N.`; -1 for other
/// names), then by name.
pub fn llama_order(tensors: &[TensorInfo]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..tensors.len()).collect();
    order.sort_by(|&a, &b| (layer_of(&tensors[a].name), &tensors[a].name).cmp(&(layer_of(&tensors[b].name), &tensors[b].name)));
    order
}

/// The output type of every tensor of `g` (in file order), with llama.cpp's rules for `qt`.
pub fn plan(g: &Gguf, qt: QuantType) -> Result<Vec<GgmlType>> {
    let tensors = g.tensors();
    let arch = g.get("general.architecture").and_then(Value::as_str).unwrap_or("");
    let n_layer = g.get(&format!("{arch}.block_count")).and_then(Value::as_u64).unwrap_or(0) as usize;
    if qt == QuantType::Q4KM {
        if n_layer == 0 {
            return Err(Error::Format(format!("q4_k_m needs {arch}.block_count (its layer rules depend on it)")));
        }
        if !matches!(arch, "llama" | "qwen2" | "qwen3") {
            return Err(Error::Unsupported(format!("q4_k_m mixing rules are implemented for llama, qwen2 and qwen3, not {arch:?}")));
        }
        if g.get(&format!("{arch}.expert_count")).and_then(Value::as_u64).unwrap_or(0) > 1 {
            return Err(Error::Unsupported("q4_k_m: mixture-of-experts rules are not implemented".into()));
        }
    }
    // llama.cpp's LLM_TYPE_70B (llama-model.cpp): llama with 80 layers and GQA (80 layers
    // without GQA is 65B), and qwen2 with 80 layers. Its q4_k_m raises Q4_K attn_v to Q5_K
    // (`llama-quant.cpp` 662-667).
    let heads = |k: &str| g.get(&format!("{arch}.attention.{k}")).and_then(Value::as_u64);
    let gqa = heads("head_count_kv").is_some_and(|kv| Some(kv) != heads("head_count"));
    let is_70b = n_layer == 80 && ((arch == "llama" && gqa) || arch == "qwen2");
    let tied = !tensors.iter().any(|t| category(&t.name) == Category::Output);
    let n_attn_v = tensors.iter().filter(|t| category(&t.name) == Category::AttnV).count();
    // llama-quantize visits tensors sorted by (layer, name): its attn_v/ffn_down counters follow that order
    let order = llama_order(tensors);
    let (mut i_attn_v, mut i_ffn_down) = (0usize, 0usize);
    let mut out = vec![GgmlType::F32; tensors.len()];
    for i in order {
        let t = &tensors[i];
        if !allows_quantization(t) {
            out[i] = t.ty;
            continue;
        }
        if t.ty.dtype().is_none() {
            return Err(Error::Unsupported(format!("tensor {:?} is {}: dense F32/F16/BF16 input is required", t.name, t.ty.name())));
        }
        let mut ty = qt.base();
        if qt == QuantType::Q4KM {
            let c = category(&t.name);
            match c {
                _ if c == Category::Output || (c == Category::TokenEmbd && tied) => {
                    ty = if !t.dims[0].is_multiple_of(ty.block_size()) { GgmlType::Q8_0 } else { GgmlType::Q6_K };
                }
                Category::AttnV => {
                    if use_more_bits(i_attn_v, n_attn_v) {
                        ty = GgmlType::Q6_K;
                    }
                    if is_70b && ty == GgmlType::Q4_K {
                        ty = GgmlType::Q5_K;
                    }
                    i_attn_v += 1;
                }
                Category::FfnDown => {
                    if use_more_bits(i_ffn_down, n_layer) {
                        ty = GgmlType::Q6_K;
                    }
                    i_ffn_down += 1;
                }
                _ => {}
            }
        }
        out[i] = fallback(t, ty)?;
    }
    Ok(out)
}

/// Metadata keys llama.cpp needs to load a llama/qwen model; refused if the input lacks one.
fn check_required(g: &Gguf) -> Result<()> {
    let arch = g
        .get("general.architecture")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::Format("input has no general.architecture string".into()))?;
    for k in ["block_count", "context_length", "embedding_length", "attention.head_count"] {
        let key = format!("{arch}.{k}");
        if g.get(&key).is_none() {
            return Err(Error::Format(format!("input lacks {key}, which llama.cpp requires")));
        }
    }
    if g.get("tokenizer.ggml.model").is_none() {
        return Err(Error::Format("input lacks tokenizer.ggml.model, which llama.cpp requires".into()));
    }
    Ok(())
}

/// The output metadata as llama-quantize builds it (`llama-quant.cpp` 3316-3343): the input's
/// keys in order (each with its type tag), minus `split.*`; then `general.quantization_version`
/// and `general.file_type` (ggml's `gguf_set_val_*` removes a key and appends it); then, with an
/// imatrix of `n_entries` usable entries, `quantize.imatrix.file`, `quantize.imatrix.dataset`
/// (if the imatrix names one), `quantize.imatrix.entries_count` and
/// `quantize.imatrix.chunks_count` (if positive).
pub fn out_metadata(input: &[(String, Value)], qt: QuantType, imatrix: Option<(&QuantImatrix, usize)>) -> Result<Vec<(String, Value)>> {
    let mut md: Vec<(String, Value)> = input.iter().filter(|(k, _)| !matches!(k.as_str(), "split.no" | "split.count" | "split.tensors.count")).cloned().collect();
    let mut set = |k: &str, v: Value| {
        md.retain(|(key, _)| key != k);
        md.push((k.to_string(), v));
    };
    set("general.quantization_version", Value::U32(QUANTIZATION_VERSION));
    set("general.file_type", Value::U32(qt.file_type()));
    if let Some((im, n_entries)) = imatrix {
        // llama_model_kv_override::val_str is char[128]: strncpy keeps 127 bytes
        let short = |s: String| -> Result<String> {
            match s.len() {
                0..=127 => Ok(s),
                _ if s.is_char_boundary(127) => Ok(s[..127].to_string()),
                _ => Err(Error::Unsupported(format!("imatrix name {s:?}: llama-quantize would cut it inside a UTF-8 character"))),
            }
        };
        set("quantize.imatrix.file", Value::String(short(im.file_name.clone())?));
        if let Some(d) = im.imatrix.datasets.first() {
            set("quantize.imatrix.dataset", Value::String(short(base_name(d))?));
        }
        set("quantize.imatrix.entries_count", Value::U32(n_entries as u32));
        if im.imatrix.chunk_count > 0 {
            set("quantize.imatrix.chunks_count", Value::U32(im.imatrix.chunk_count as u32));
        }
    }
    Ok(md)
}

/// Tensor bytes as f32 values (exact widening).
fn to_f32(ty: GgmlType, raw: &[u8]) -> Result<Vec<f32>> {
    Ok(match ty {
        GgmlType::F32 => raw.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
        GgmlType::F16 => raw.as_chunks::<2>().0.iter().map(|b| reference::fp::f16_to_f32(u16::from_le_bytes(*b))).collect(),
        GgmlType::BF16 => raw.as_chunks::<2>().0.iter().map(|b| reference::fp::bf16_to_f32(u16::from_le_bytes(*b))).collect(),
        t => return Err(Error::Internal(format!("to_f32 of {}", t.name()))),
    })
}

/// Encode `x` (rows of `k` values) as `ty`, splitting whole rows between `threads` workers.
/// `weights` are per-column importance weights (`k` values, used for every row), or `None`.
pub fn encode(ty: GgmlType, x: &[f32], k: usize, threads: usize, weights: Option<&[f32]>) -> Result<Vec<u8>> {
    let fmt = match ty {
        GgmlType::Q8_0 => GgufFormat::Q8_0,
        GgmlType::Q4_K => GgufFormat::Q4K,
        GgmlType::Q6_K => GgufFormat::Q6K,
        GgmlType::Q5_0 => GgufFormat::Q5_0,
        GgmlType::Q5_K => GgufFormat::Q5K,
        GgmlType::F16 => return Ok(x.iter().flat_map(|&v| reference::fp::f32_to_f16(v).to_le_bytes()).collect()),
        GgmlType::F32 => return Ok(x.iter().flat_map(|v| v.to_le_bytes()).collect()),
        t => return Err(Error::Unsupported(format!("encoding to {} is not implemented", t.name()))),
    };
    if k == 0 || !x.len().is_multiple_of(k) {
        return Err(Error::InvalidArgument(format!("encode: {} values are not rows of {k}", x.len())));
    }
    if let Some(w) = weights.filter(|w| w.len() != k) {
        return Err(Error::InvalidArgument(format!("encode: {} importance weights for rows of {k}", w.len())));
    }
    let rows = x.len() / k;
    let per = rows.div_ceil(threads.max(1)).max(1);
    let chunk = move |c: &[f32]| -> std::result::Result<Vec<u8>, String> {
        let Some(w) = weights else { return reference::gguf_quant::quantize(fmt, c, None) };
        let mut out = Vec::new();
        for row in c.chunks(k) {
            out.extend(reference::gguf_quant::quantize(fmt, row, Some(w))?);
        }
        Ok(out)
    };
    let parts: Vec<std::result::Result<Vec<u8>, String>> = std::thread::scope(|s| {
        let hs: Vec<_> = x.chunks(per * k).map(|c| s.spawn(move || chunk(c))).collect();
        hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("encoder thread panicked".into()))).collect()
    });
    let mut out = Vec::with_capacity(fmt.raw_len(rows, k).map_err(Error::InvalidArgument)?);
    for p in parts {
        out.extend(p.map_err(Error::InvalidArgument)?);
    }
    Ok(out)
}

/// The importance weights llama-quantize uses for tensor `t`: the entry of that name, if its
/// size is `ne0 * ne2 * ne3`; a size mismatch is an error, except for the token embedding,
/// which is then quantised without weights (`llama-quant.cpp` 3662-3682).
fn tensor_weights<'a>(values: &'a BTreeMap<String, Vec<f32>>, t: &TensorInfo) -> Result<Option<&'a [f32]>> {
    let Some(v) = values.get(&t.name) else { return Ok(None) };
    let want = t.dims[0] * t.dims.get(2).copied().unwrap_or(1) * t.dims.get(3).copied().unwrap_or(1);
    if v.len() == want {
        if want != t.dims[0] {
            return Err(Error::Unsupported(format!("tensor {:?}: per-expert imatrix weights (3-D tensors) are not implemented", t.name)));
        }
        Ok(Some(v))
    } else if t.name == "token_embd.weight" || t.name == "per_layer_token_embd.weight" {
        Ok(None)
    } else {
        Err(Error::InvalidArgument(format!("imatrix size {} is different from tensor size {want} for {}", v.len(), t.name)))
    }
}

/// Quantise the GGUF at `input` into `output`, tensors (and the report) in [`llama_order`]. Tensors that stay in their type are copied
/// byte for byte. On error, a partly written `output` is removed.
pub fn quantize_gguf(input: &Path, output: &Path, qt: QuantType, opts: &QuantizeOptions) -> Result<Vec<TensorReport>> {
    // never truncate the input (it is memory-mapped: a truncated mapping faults on read)
    if let (Ok(a), Ok(b)) = (std::fs::canonicalize(input), std::fs::canonicalize(output))
        && a == b
    {
        return Err(Error::InvalidArgument(format!("output {} is the input file", output.display())));
    }
    let g = Gguf::open(input, Device::Cpu)?;
    check_required(&g)?;
    let types = plan(&g, qt)?;
    let values = match &opts.imatrix {
        Some(im) => {
            let v = im.imatrix.quant_weights();
            if let Some((name, x)) = v.iter().find_map(|(n, w)| w.iter().find(|x| !x.is_finite()).map(|x| (n, x))) {
                return Err(Error::Format(format!("imatrix contains non-finite value {x} (entry {name:?})")));
            }
            v
        }
        None => BTreeMap::new(),
    };
    let md = out_metadata(&g.header().metadata, qt, opts.imatrix.as_ref().map(|im| (im, values.len())))?;
    // written in llama-quantize's order (sorted by layer, then name), whatever the input's
    let order = llama_order(g.tensors());
    let specs: Vec<TensorSpec> = order.iter().map(|&i| TensorSpec { name: g.tensors()[i].name.clone(), ty: types[i], dims: g.tensors()[i].dims.clone() }).collect();
    let file = std::fs::File::create(output).map_err(|e| Error::Io(format!("{}: {e}", output.display())))?;
    let run = || -> Result<Vec<TensorReport>> {
        let mut w = GgufWriter::new(std::io::BufWriter::new(file), &md, specs)?;
        let mut report = Vec::with_capacity(types.len());
        for &i in &order {
            let (t, ty) = (&g.tensors()[i], types[i]);
            let raw = g.raw_bytes(&t.name)?;
            let (data, weighted) = if ty == t.ty {
                (raw, false)
            } else {
                let x = to_f32(t.ty, &raw)?;
                let qw = tensor_weights(&values, t)?;
                let d = encode(ty, &x, t.dims[0], opts.threads, qw).map_err(|e| match e {
                    Error::InvalidArgument(m) => Error::InvalidArgument(format!("tensor {:?}: {m}", t.name)),
                    e => e,
                })?;
                // weights only matter to the importance-weighted encoders
                (d, qw.is_some() && matches!(ty, GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K | GgmlType::Q5_0))
            };
            w.write_tensor(&data)?;
            report.push(TensorReport { name: t.name.clone(), dims: t.dims.clone(), from: t.ty, to: ty, nbytes: data.len(), imatrix: weighted });
        }
        w.finish()?;
        Ok(report)
    };
    run().inspect_err(|_| {
        let _ = std::fs::remove_file(output);
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn use_more_bits_matches_llama_cpp() {
        // n = 28 (Qwen3-0.6B): i < 3, i >= 24, or (i - 3) % 3 == 2
        let got: Vec<usize> = (0..28).filter(|&i| use_more_bits(i, 28)).collect();
        assert_eq!(got, [0, 1, 2, 5, 8, 11, 14, 17, 20, 23, 24, 25, 26, 27]);
        // C's % on a negative left operand never matters: i < n/8 is already true there
        assert_eq!((0..8).filter(|&i| use_more_bits(i, 8)).collect::<Vec<_>>(), [0, 3, 6, 7]);
    }

    #[test]
    fn categories_and_layers() {
        assert_eq!(category("blk.3.attn_v.weight"), Category::AttnV);
        assert_eq!(category("blk.3.ffn_down.weight"), Category::FfnDown);
        assert_eq!(category("blk.3.ffn_gate.weight"), Category::Other);
        assert_eq!(category("output.weight"), Category::Output);
        assert_eq!(category("token_embd.weight"), Category::TokenEmbd);
        assert_eq!(layer_of("blk.12.attn_q.weight"), 12);
        assert_eq!(layer_of("output_norm.weight"), -1);
        assert_eq!(n_dims(&[1024, 1]), 1);
        assert_eq!(n_dims(&[1024, 3, 1]), 2);
    }
}
