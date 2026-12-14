//! Quantise a dense GGUF model (F32/F16/BF16 tensors) to Q8_0, Q6_K, Q5_K_M/S, Q4_K_M, Q3_K_M/S,
//! Q2_K/Q2_K_S, IQ4_NL, IQ4_XS, Q5_1, Q5_0, or Q4_0, optionally with an importance matrix.
//!
//! The per-row encoder is `reference::gguf_quant` (pinned in `docs/FP_CONTRACT.md`,
//! `docs/FP_CONTRACT_GGUF_QUANT_EXT.md`, and `docs/FP_CONTRACT_GGUF_QUANT_IQ4_Q2.md`). Tensor-type
//! selection (`plan` / `plan_with` in [`plan`]) mirrors `llama-quantize` (`src/llama-quant.cpp`),
//! copies metadata with original type tags, sets `general.file_type`, `general.quantization_version`,
//! and `quantize.imatrix.*` keys, and writes tensors in [`llama_order`] via
//! [`crate::gguf_write::GgufWriter`].
//!
//! Deterministic: output bytes depend only on the input, [`QuantType`], and the imatrix.

use crate::gguf::{GgmlType, Gguf, TensorInfo, Value};
use crate::gguf_write::{GgufWriter, TensorSpec};
use crate::imatrix::Imatrix;
use crate::{Device, Error, Result};
use reference::gguf::GgufFormat;
use std::collections::BTreeMap;
use std::path::Path;

mod plan;
pub use plan::{llama_order, plan, plan_with};

/// Target of a quantisation run.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum QuantType {
    /// Every quantisable tensor Q8_0 (`llama-quantize ... Q8_0`).
    Q8_0,
    /// Every quantisable tensor Q4_0 (`llama-quantize ... Q4_0`).
    Q4_0,
    /// Every quantisable tensor Q5_0 (`llama-quantize ... Q5_0`).
    Q5_0,
    /// Every quantisable tensor Q5_1 (`llama-quantize ... Q5_1`).
    Q5_1,
    /// Every quantisable tensor Q2_K, no mixing (`llama-quantize --pure ... Q2_K`).
    Q2KPure,
    /// llama.cpp's Q2_K_S mix (`ftype = 21`).
    Q2KS,
    /// llama.cpp's Q2_K mix (`ftype = 10`, `llama-quantize ... Q2_K`).
    Q2K,
    /// Every quantisable tensor Q3_K, no mixing (`llama-quantize --pure ... Q3_K_M`).
    Q3K,
    /// llama.cpp's Q3_K_S mix.
    Q3KS,
    /// llama.cpp's Q3_K_M mix.
    Q3KM,
    /// Every quantisable tensor Q4_K, no mixing (`llama-quantize --pure ... Q4_K_M`).
    Q4K,
    /// llama.cpp's Q4_K_M mix.
    Q4KM,
    /// Every quantisable tensor Q5_K, no mixing (`llama-quantize --pure ... Q5_K_M`).
    Q5K,
    /// llama.cpp's Q5_K_S mix.
    Q5KS,
    /// llama.cpp's Q5_K_M mix.
    Q5KM,
    /// Every quantisable tensor Q6_K (`llama-quantize ... Q6_K`).
    Q6K,
    /// Every quantisable tensor IQ4_NL, no mixing (`llama-quantize --pure ... IQ4_NL`).
    IQ4NLPure,
    /// llama.cpp's IQ4_NL mix (`ftype = 25`).
    IQ4NL,
    /// Every quantisable tensor IQ4_XS, no mixing (`llama-quantize --pure ... IQ4_XS`).
    IQ4XSPure,
    /// llama.cpp's IQ4_XS mix (`ftype = 30`).
    IQ4XS,
}

impl QuantType {
    /// Parse a quantisation target name, case-insensitive.
    pub fn parse(s: &str) -> Option<QuantType> {
        match s.to_ascii_lowercase().as_str() {
            "q8_0" => Some(QuantType::Q8_0),
            "q4_0" => Some(QuantType::Q4_0),
            "q5_0" => Some(QuantType::Q5_0),
            "q5_1" => Some(QuantType::Q5_1),
            "q2_k_pure" => Some(QuantType::Q2KPure),
            "q2_k_s" => Some(QuantType::Q2KS),
            "q2_k" | "q2_k_m" => Some(QuantType::Q2K),
            "q3_k_pure" => Some(QuantType::Q3K),
            "q3_k_s" => Some(QuantType::Q3KS),
            "q3_k" | "q3_k_m" => Some(QuantType::Q3KM),
            "q4_k_pure" => Some(QuantType::Q4K),
            "q4_k" | "q4_k_m" => Some(QuantType::Q4KM),
            "q5_k_pure" => Some(QuantType::Q5K),
            "q5_k_s" => Some(QuantType::Q5KS),
            "q5_k" | "q5_k_m" => Some(QuantType::Q5KM),
            "q6_k" => Some(QuantType::Q6K),
            "iq4_nl_pure" => Some(QuantType::IQ4NLPure),
            "iq4_nl" => Some(QuantType::IQ4NL),
            "iq4_xs_pure" => Some(QuantType::IQ4XSPure),
            "iq4_xs" => Some(QuantType::IQ4XS),
            _ => None,
        }
    }

    /// llama.cpp `llama_ftype` written to `general.file_type` (`include/llama.h`).
    pub fn file_type(self) -> u32 {
        match self {
            QuantType::Q4_0 => 2,
            QuantType::Q8_0 => 7,
            QuantType::Q5_0 => 8,
            QuantType::Q5_1 => 9,
            QuantType::Q2KPure | QuantType::Q2K => 10,
            QuantType::Q3KS => 11,
            QuantType::Q3K | QuantType::Q3KM => 12,
            QuantType::Q4K | QuantType::Q4KM => 15,
            QuantType::Q5KS => 16,
            QuantType::Q5K | QuantType::Q5KM => 17,
            QuantType::Q6K => 18,
            QuantType::Q2KS => 21,
            QuantType::IQ4NLPure | QuantType::IQ4NL => 25,
            QuantType::IQ4XSPure | QuantType::IQ4XS => 30,
        }
    }

    pub(super) fn base(self) -> GgmlType {
        match self {
            QuantType::Q8_0 => GgmlType::Q8_0,
            QuantType::Q4_0 => GgmlType::Q4_0,
            QuantType::Q5_0 => GgmlType::Q5_0,
            QuantType::Q5_1 => GgmlType::Q5_1,
            QuantType::Q2KPure | QuantType::Q2KS | QuantType::Q2K => GgmlType::Q2_K,
            QuantType::Q3K | QuantType::Q3KS | QuantType::Q3KM => GgmlType::Q3_K,
            QuantType::Q4K | QuantType::Q4KM => GgmlType::Q4_K,
            QuantType::Q5K | QuantType::Q5KS | QuantType::Q5KM => GgmlType::Q5_K,
            QuantType::Q6K => GgmlType::Q6_K,
            QuantType::IQ4NLPure | QuantType::IQ4NL => GgmlType::IQ4_NL,
            QuantType::IQ4XSPure | QuantType::IQ4XS => GgmlType::IQ4_XS,
        }
    }

    pub(super) fn is_pure(self) -> bool {
        matches!(
            self,
            QuantType::Q2KPure | QuantType::Q3K | QuantType::Q4K | QuantType::Q5K | QuantType::IQ4NLPure | QuantType::IQ4XSPure
        )
    }

    pub(super) fn is_k_mix(self) -> bool {
        matches!(
            self,
            QuantType::Q2KS
                | QuantType::Q2K
                | QuantType::Q3KS
                | QuantType::Q3KM
                | QuantType::Q4KM
                | QuantType::Q5KS
                | QuantType::Q5KM
                | QuantType::IQ4NL
                | QuantType::IQ4XS
        )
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

/// The output metadata as llama-quantize builds it (`llama-quant.cpp` 3316-3343).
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
pub fn encode(ty: GgmlType, x: &[f32], k: usize, threads: usize, weights: Option<&[f32]>) -> Result<Vec<u8>> {
    let fmt = match ty {
        GgmlType::Q8_0 => GgufFormat::Q8_0,
        GgmlType::Q4_0 => GgufFormat::Q4_0,
        GgmlType::Q5_0 => GgufFormat::Q5_0,
        GgmlType::Q5_1 => GgufFormat::Q5_1,
        GgmlType::Q2_K => GgufFormat::Q2K,
        GgmlType::Q3_K => GgufFormat::Q3K,
        GgmlType::Q4_K => GgufFormat::Q4K,
        GgmlType::Q5_K => GgufFormat::Q5K,
        GgmlType::Q6_K => GgufFormat::Q6K,
        GgmlType::IQ4_NL => GgufFormat::IQ4NL,
        GgmlType::IQ4_XS => GgufFormat::IQ4XS,
        GgmlType::F16 => return Ok(x.iter().flat_map(|&v| reference::fp::f32_to_f16(v).to_le_bytes()).collect()),
        GgmlType::F32 => return Ok(x.iter().flat_map(|v| v.to_le_bytes()).collect()),
        t => return Err(Error::Unsupported(format!("encoding to {} is not implemented", t.name()))),
    };
    if k == 0 || !x.len().is_multiple_of(k) {
        return Err(Error::InvalidArgument(format!("encode: {} values are not rows of {k}", x.len())));
    }
    let rows = x.len() / k;
    if let Some(w) = weights
        && w.len() != k
    {
        if w.is_empty() || !w.len().is_multiple_of(k) {
            return Err(Error::InvalidArgument(format!("encode: {} importance weights for rows of {k}", w.len())));
        }
        let n_mat = w.len() / k;
        if !rows.is_multiple_of(n_mat) {
            return Err(Error::InvalidArgument(format!("encode: {rows} rows are not divisible by {n_mat} imatrix matrices")));
        }
        let rows_per_mat = rows / n_mat;
        let per_threads = (threads.max(1) / n_mat.max(1)).max(1);
        let mut out = Vec::with_capacity(fmt.raw_len(rows, k).map_err(Error::InvalidArgument)?);
        for m in 0..n_mat {
            let xm = &x[m * rows_per_mat * k..(m + 1) * rows_per_mat * k];
            let wm = &w[m * k..(m + 1) * k];
            out.extend(encode(ty, xm, k, per_threads, Some(wm))?);
        }
        return Ok(out);
    }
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

/// The importance weights llama-quantize uses for tensor `t`.
fn tensor_weights<'a>(values: &'a BTreeMap<String, Vec<f32>>, t: &TensorInfo) -> Result<Option<&'a [f32]>> {
    let Some(v) = values.get(&t.name) else { return Ok(None) };
    let want = t.dims[0] * t.dims.get(2).copied().unwrap_or(1) * t.dims.get(3).copied().unwrap_or(1);
    if v.len() == want {
        Ok(Some(v))
    } else if t.name == "token_embd.weight" || t.name == "per_layer_token_embd.weight" {
        Ok(None)
    } else {
        Err(Error::InvalidArgument(format!("imatrix size {} is different from tensor size {want} for {}", v.len(), t.name)))
    }
}

/// Quantise the GGUF at `input` into `output`, tensors (and the report) in [`llama_order`].
pub fn quantize_gguf(input: &Path, output: &Path, qt: QuantType, opts: &QuantizeOptions) -> Result<Vec<TensorReport>> {
    // never truncate the input (it is memory-mapped: a truncated mapping faults on read)
    if let (Ok(a), Ok(b)) = (std::fs::canonicalize(input), std::fs::canonicalize(output))
        && a == b
    {
        return Err(Error::InvalidArgument(format!("output {} is the input file", output.display())));
    }
    let g = Gguf::open(input, Device::Cpu)?;
    check_required(&g)?;
    let types = plan_with(&g, qt, opts.imatrix.is_some())?;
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
                (
                    d,
                    qw.is_some()
                        && matches!(
                            ty,
                            GgmlType::Q2_K
                                | GgmlType::Q3_K
                                | GgmlType::Q4_K
                                | GgmlType::Q5_K
                                | GgmlType::Q6_K
                                | GgmlType::Q4_0
                                | GgmlType::Q5_0
                                | GgmlType::Q5_1
                                | GgmlType::IQ4_NL
                                | GgmlType::IQ4_XS
                        ),
                )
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
    use super::plan::{Category, category, layer_of, n_dims, use_more_bits};

    #[test]
    fn use_more_bits_matches_llama_cpp() {
        let got: Vec<usize> = (0..28).filter(|&i| use_more_bits(i, 28)).collect();
        assert_eq!(got, [0, 1, 2, 5, 8, 11, 14, 17, 20, 23, 24, 25, 26, 27]);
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
