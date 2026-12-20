//! GGUF files (versions 2 and 3, little-endian): metadata, tensor directory, zero-copy
//! tensor data, Llama-family model configuration and weights.
//!
//! Layout: magic `GGUF`, version (u32), tensor count and metadata count (u64), the
//! metadata key/value pairs, the tensor infos (name, dims innermost first, ggml type,
//! offset), padding to `general.alignment` (default 32), then the data section. Tensor
//! offsets are relative to the data section and multiples of the alignment.
//!
//! The reader never trusts a count or size: every length is checked against the bytes
//! left in the file before anything is allocated, so a malformed file is an
//! `Error::Format` (never a panic, an out-of-bounds read or an allocation larger than a
//! small multiple of the file size). Nested arrays are limited to [`MAX_DEPTH`] levels.
//! Strings must be UTF-8, bools 0 or 1, keys and tensor names unique, tensors within the
//! data section and non-overlapping.
//!
//! Tensor data is mapped as for safetensors ([`crate::safetensors`]): zero-copy when the
//! data section is 8-byte aligned (always, for the default alignment), else one aligned
//! copy of the file. F32, F16 and BF16 tensors become arrays ([`Gguf::array`]); every
//! other ggml type is available as raw blocks ([`Gguf::raw_bytes`], [`Gguf::raw_words`]).
//!
//! Model loading ([`Gguf::load_model`]) supports the `llama`, `llama4` (`llama4.rs`),
//! `qwen2` and `qwen3` architectures, the MoE `qwen3moe` / `qwen2moe` (`gguf/moe.rs`), the
//! Qwen3.5 hybrid `qwen35` (`gguf/hybrid.rs`), the hybrid MoE `qwen35moe`, and Qwen4 `qwen4exp`
//! (`gguf/qwen4.rs`), from single-file or `llama-gguf-split` multi-shard
//! (`*-00001-of-0000N.gguf`) GGUF files, with float or block-quantised weights. The reference converter permutes the Q and K
//! projection rows of `llama` checkpoints so that its interleaved ("normal") RoPE equals
//! the Hugging Face split-half rotation; `qwen2`/`qwen3` use the GGUF reference's NeoX RoPE (split
//! half) and are stored unpermuted (`llama4` runs native interleaved RoPE without row permutation). The loader undoes the `llama` permutation (an exact
//! row reordering).

#[cfg(not(target_endian = "little"))]
compile_error!("GGUF data is read as little-endian; big-endian targets would need byte swapping");

use crate::filemap::FileImage;
use crate::{Array, Device, Dtype, Error, Result};
use std::collections::HashMap;
use std::path::Path;

mod config;
mod deepseek2;
mod kimi_linear;
mod gemma4;
mod glm5;
mod lfm2;
mod nemotron_h;
mod gpt_oss;
mod hybrid;
mod inkling2;
mod minicpm5;
mod model;
mod moe;
mod names;
mod muse;
mod parse;
mod qwen4;
mod repack;
mod scale;
mod tensor_load;

pub use config::{Arch, GgufLoadOptions, ModelConfig, RopeScaling};
pub use model::{hf_name, hf_name_for, unpermute_rows};
use parse::{parse, parse_with};

/// Deepest nesting of array values accepted (an array of arrays is depth 2).
pub const MAX_DEPTH: usize = 8;
/// Most dimensions a tensor may have (ggml's `GGML_MAX_DIMS`).
pub const MAX_DIMS: usize = 4;
/// Alignment of the data section and of tensor offsets when `general.alignment` is absent.
pub const DEFAULT_ALIGNMENT: usize = 32;

/// ggml tensor types (ids as stored in the file). Ids that ggml has retired are unknown.
#[allow(non_camel_case_types)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    Q8_K,
    IQ2_XXS,
    IQ2_XS,
    IQ3_XXS,
    IQ1_S,
    IQ4_NL,
    IQ3_S,
    IQ2_S,
    IQ4_XS,
    I8,
    I16,
    I32,
    I64,
    F64,
    IQ1_M,
    BF16,
    TQ1_0,
    TQ2_0,
    MXFP4,
    NVFP4,
    Q1_0,
    Q2_0,
    PTQ1_0,
}

/// The block-quantised ggml types that [`Gguf::load_model`] loads (as [`crate::GgufFormat`]).
pub const SUPPORTED_QUANT: &str = "Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, IQ1_S, IQ1_M, TQ1_0, TQ2_0, MXFP4, NVFP4, Q1_0, Q2_0 and PTQ1_0";

/// (type, id, elements per block, bytes per block), as ggml defines them.
const GGML_TYPES: [(GgmlType, u32, usize, usize); 36] = [
    (GgmlType::F32, 0, 1, 4),
    (GgmlType::F16, 1, 1, 2),
    (GgmlType::Q4_0, 2, 32, 18),
    (GgmlType::Q4_1, 3, 32, 20),
    (GgmlType::Q5_0, 6, 32, 22),
    (GgmlType::Q5_1, 7, 32, 24),
    (GgmlType::Q8_0, 8, 32, 34),
    (GgmlType::Q8_1, 9, 32, 36),
    (GgmlType::Q2_K, 10, 256, 84),
    (GgmlType::Q3_K, 11, 256, 110),
    (GgmlType::Q4_K, 12, 256, 144),
    (GgmlType::Q5_K, 13, 256, 176),
    (GgmlType::Q6_K, 14, 256, 210),
    (GgmlType::Q8_K, 15, 256, 292),
    (GgmlType::IQ2_XXS, 16, 256, 66),
    (GgmlType::IQ2_XS, 17, 256, 74),
    (GgmlType::IQ3_XXS, 18, 256, 98),
    (GgmlType::IQ1_S, 19, 256, 50),
    (GgmlType::IQ4_NL, 20, 32, 18),
    (GgmlType::IQ3_S, 21, 256, 110),
    (GgmlType::IQ2_S, 22, 256, 82),
    (GgmlType::IQ4_XS, 23, 256, 136),
    (GgmlType::I8, 24, 1, 1),
    (GgmlType::I16, 25, 1, 2),
    (GgmlType::I32, 26, 1, 4),
    (GgmlType::I64, 27, 1, 8),
    (GgmlType::F64, 28, 1, 8),
    (GgmlType::IQ1_M, 29, 256, 56),
    (GgmlType::BF16, 30, 1, 2),
    (GgmlType::TQ1_0, 34, 256, 54),
    (GgmlType::TQ2_0, 35, 256, 66),
    (GgmlType::MXFP4, 39, 32, 17),
    (GgmlType::NVFP4, 40, 64, 36),
    (GgmlType::Q1_0, 41, 128, 18),
    (GgmlType::Q2_0, 42, 64, 18),
    (GgmlType::PTQ1_0, 143, 128, 28),
];

impl GgmlType {
    pub fn from_id(id: u32) -> Option<GgmlType> {
        GGML_TYPES.iter().find(|t| t.1 == id).map(|t| t.0)
    }

    fn entry(self) -> (GgmlType, u32, usize, usize) {
        // every variant has exactly one table entry (unit test `type_table_is_complete`)
        GGML_TYPES.iter().copied().find(|t| t.0 == self).unwrap_or((self, u32::MAX, 1, 0))
    }

    /// The id stored in files.
    pub fn id(self) -> u32 {
        self.entry().1
    }

    /// Elements per block (1 for plain types, 32 or 256 for quantised ones).
    pub fn block_size(self) -> usize {
        self.entry().2
    }

    /// Bytes per block.
    pub fn type_size(self) -> usize {
        self.entry().3
    }

    /// The rustmlx dtype of a plain float type (F32, F16, BF16).
    pub fn dtype(self) -> Option<Dtype> {
        match self {
            GgmlType::F32 => Some(Dtype::F32),
            GgmlType::F16 => Some(Dtype::F16),
            GgmlType::BF16 => Some(Dtype::BF16),
            _ => None,
        }
    }

    /// ggml's name for the type (`"Q8_0"`, `"BF16"`, ...).
    pub fn name(self) -> String {
        format!("{self:?}")
    }
}

/// A metadata value.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(ArrayValue),
    U64(u64),
    I64(i64),
    F64(f64),
}

/// An array value: elements of one type, stored compactly.
#[derive(Clone, Debug, PartialEq)]
pub enum ArrayValue {
    U8(Vec<u8>),
    I8(Vec<i8>),
    U16(Vec<u16>),
    I16(Vec<i16>),
    U32(Vec<u32>),
    I32(Vec<i32>),
    F32(Vec<f32>),
    Bool(Vec<bool>),
    String(Vec<String>),
    Array(Vec<ArrayValue>),
    U64(Vec<u64>),
    I64(Vec<i64>),
    F64(Vec<f64>),
}

impl Value {
    /// Any integer value that is non-negative.
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U8(x) => Some(x.into()),
            Value::U16(x) => Some(x.into()),
            Value::U32(x) => Some(x.into()),
            Value::U64(x) => Some(x),
            Value::I8(x) => u64::try_from(x).ok(),
            Value::I16(x) => u64::try_from(x).ok(),
            Value::I32(x) => u64::try_from(x).ok(),
            Value::I64(x) => u64::try_from(x).ok(),
            _ => None,
        }
    }

    /// An F32 or F64 value (F32 widened exactly).
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::F32(x) => Some(x.into()),
            Value::F64(x) => Some(x),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Value::Bool(b) => Some(b),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&ArrayValue> {
        match self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }

    /// The file's name for the value type (`"u32"`, `"array"`, ...), for messages.
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::U8(_) => "u8",
            Value::I8(_) => "i8",
            Value::U16(_) => "u16",
            Value::I16(_) => "i16",
            Value::U32(_) => "u32",
            Value::I32(_) => "i32",
            Value::F32(_) => "f32",
            Value::Bool(_) => "bool",
            Value::String(_) => "string",
            Value::Array(_) => "array",
            Value::U64(_) => "u64",
            Value::I64(_) => "i64",
            Value::F64(_) => "f64",
        }
    }
}

impl ArrayValue {
    pub fn len(&self) -> usize {
        match self {
            ArrayValue::U8(v) => v.len(),
            ArrayValue::I8(v) => v.len(),
            ArrayValue::U16(v) => v.len(),
            ArrayValue::I16(v) => v.len(),
            ArrayValue::U32(v) => v.len(),
            ArrayValue::I32(v) => v.len(),
            ArrayValue::F32(v) => v.len(),
            ArrayValue::Bool(v) => v.len(),
            ArrayValue::String(v) => v.len(),
            ArrayValue::Array(v) => v.len(),
            ArrayValue::U64(v) => v.len(),
            ArrayValue::I64(v) => v.len(),
            ArrayValue::F64(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn as_strings(&self) -> Option<&[String]> {
        match self {
            ArrayValue::String(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_i32s(&self) -> Option<&[i32]> {
        match self {
            ArrayValue::I32(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_f32s(&self) -> Option<&[f32]> {
        match self {
            ArrayValue::F32(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_bools(&self) -> Option<&[bool]> {
        match self {
            ArrayValue::Bool(v) => Some(v),
            _ => None,
        }
    }

    /// Non-negative integer array elements widened to `u64`.
    pub fn to_u64s(&self) -> Option<Vec<u64>> {
        match self {
            ArrayValue::U8(v) => Some(v.iter().map(|&x| u64::from(x)).collect()),
            ArrayValue::U16(v) => Some(v.iter().map(|&x| u64::from(x)).collect()),
            ArrayValue::U32(v) => Some(v.iter().map(|&x| u64::from(x)).collect()),
            ArrayValue::U64(v) => Some(v.clone()),
            ArrayValue::I8(v) => v.iter().map(|&x| u64::try_from(x).ok()).collect(),
            ArrayValue::I16(v) => v.iter().map(|&x| u64::try_from(x).ok()).collect(),
            ArrayValue::I32(v) => v.iter().map(|&x| u64::try_from(x).ok()).collect(),
            ArrayValue::I64(v) => v.iter().map(|&x| u64::try_from(x).ok()).collect(),
            _ => None,
        }
    }
}

/// One tensor's directory entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub ty: GgmlType,
    /// ggml dimensions, innermost (contiguous) first: `ne[0]` is the row length.
    pub dims: Vec<usize>,
    /// Byte offset within the data section.
    pub offset: usize,
    /// Bytes of data: `ne[0] / block_size * type_size * ne[1] * ne[2] * ne[3]`.
    pub nbytes: usize,
}

impl TensorInfo {
    /// Row-major shape (the dims reversed): a ggml `[in, out]` matrix is `[out, in]`.
    pub fn shape(&self) -> Vec<usize> {
        self.dims.iter().rev().copied().collect()
    }

    /// Bytes of one row of `dims[0]` elements.
    pub fn row_bytes(&self) -> usize {
        self.dims.first().map_or(0, |&n| n / self.ty.block_size() * self.ty.type_size())
    }
}

/// The parsed header (everything before the data section).
#[derive(Clone, Debug, PartialEq)]
pub struct Header {
    pub version: u32,
    pub alignment: usize,
    /// File offset of the data section.
    pub data_start: usize,
    /// Key/value pairs in file order.
    pub metadata: Vec<(String, Value)>,
    /// Tensors in file order.
    pub tensors: Vec<TensorInfo>,
}

/// Parse and validate the header of a complete file image. Never panics; every
/// allocation is bounded by a small multiple of `file.len()`.
pub fn parse_header(file: &[u8]) -> Result<Header> {
    parse(file).map_err(Error::Format)
}

fn header_usize(h: &Header, key: &str) -> Result<Option<usize>> {
    match h.metadata.iter().find(|(k, _)| k == key) {
        None => Ok(None),
        Some((_, v)) => v
            .as_u64()
            .and_then(|x| usize::try_from(x).ok())
            .map(Some)
            .ok_or_else(|| Error::Format(format!("GGUF metadata: {key} must be a non-negative integer, got {}", v.type_name()))),
    }
}

/// Parse `<stem>-00001-of-<count:05>.<ext>` on shard 1 of a split GGUF, returning `(dir, stem, ext)`.
fn split_shard1_parts(path: &Path, count: usize) -> Result<(std::path::PathBuf, String, String)> {
    let fname = path.file_name().and_then(|n| n.to_str()).ok_or_else(|| Error::Format(format!("non-UTF-8 GGUF filename: {}", path.display())))?;
    let (base, ext) = fname.rsplit_once('.').filter(|(_, e)| e.eq_ignore_ascii_case("gguf")).ok_or_else(|| {
        Error::Format(format!("GGUF split.count is {count}, expected shard 1 filename ending with -00001-of-{count:05}.gguf: {}", path.display()))
    })?;
    let suffix = format!("-00001-of-{count:05}");
    let stem = base.strip_suffix(&suffix).filter(|s| !s.is_empty()).ok_or_else(|| {
        Error::Format(format!("GGUF split.count is {count}, expected shard 1 filename ending with {suffix}.{ext}: {}", path.display()))
    })?;
    let dir = path.parent().unwrap_or_else(|| Path::new("")).to_path_buf();
    Ok((dir, stem.to_string(), ext.to_string()))
}

/// An opened GGUF file (or multi-shard `*-00001-of-0000N.gguf` split set).
pub struct Gguf {
    header: Header,
    images: Vec<FileImage>,
    shard_files: Vec<(std::path::PathBuf, usize)>,
    tensor_shard: Vec<usize>,
    by_key: HashMap<String, usize>,
    by_name: HashMap<String, usize>,
    device: Device,
}

impl Gguf {
    /// Open `path` and parse its header (and any sibling shards when `split.count > 1` on
    /// `*-00001-of-0000N.gguf`). Arrays from it are on `device`. As for safetensors, a mapped
    /// file must not be modified or truncated while it (or an array from it) is alive.
    pub fn open(path: impl AsRef<Path>, device: Device) -> Result<Gguf> {
        let max = crate::context()?.device.max_buffer_length();
        Gguf::open_inner(path.as_ref(), device, max, false)
    }

    /// Open `path` to read its metadata and tensor directory only (router memory estimates, architecture sniffing):
    /// the file is mapped and only the header is touched, whatever [`crate::set_map_weight_files`] and
    /// [`crate::set_prefetch_weight_files`] say. Do not load a model from it.
    pub fn open_header_only(path: impl AsRef<Path>, device: Device) -> Result<Gguf> {
        let max = crate::context()?.device.max_buffer_length();
        Gguf::open_inner(path.as_ref(), device, max, true)
    }

    /// [`Gguf::open`] as if the device's largest buffer were `max` bytes.
    #[doc(hidden)]
    pub fn open_with_buffer_limit(path: impl AsRef<Path>, device: Device, max: usize) -> Result<Gguf> {
        Gguf::open_inner(path.as_ref(), device, max, false)
    }

    fn open_inner(path: &Path, device: Device, max: usize, header_only: bool) -> Result<Gguf> {
        let (image0, mut header) = FileImage::open(path, max, header_only, |file, total| {
            let h = parse_with(file, total)?;
            Ok((h.data_start, h))
        })?;
        let split_no = header_usize(&header, "split.no")?;
        let split_count = header_usize(&header, "split.count")?;
        let split_total = header_usize(&header, "split.tensors.count")?;
        if split_count == Some(0) {
            return Err(Error::Format("GGUF metadata: split.count must be positive".into()));
        }
        if let Some(no) = split_no.filter(|&n| n > 0) {
            let msg = match split_count {
                Some(c) if no < c => format!("GGUF split shard {} of {c}: open shard 1 (*-00001-of-{c:05}.gguf) instead", no + 1),
                Some(c) => return Err(Error::Format(format!("GGUF metadata: split.no {no} >= split.count {c}"))),
                None => format!("GGUF split shard {}: open shard 1 instead", no + 1),
            };
            return Err(Error::InvalidArgument(msg));
        }
        let mut images = vec![image0];
        let mut shard_files = vec![(path.to_path_buf(), header.data_start)];
        let mut tensor_shard = vec![0usize; header.tensors.len()];
        let by_key = header.metadata.iter().enumerate().map(|(i, (k, _))| (k.clone(), i)).collect();
        let mut by_name: HashMap<String, usize> = header.tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
        if let Some(count) = split_count.filter(|&c| c > 1) {
            let (dir, stem, ext) = split_shard1_parts(path, count)?;
            for s in 1..count {
                let sib_path = dir.join(format!("{stem}-{:05}-of-{count:05}.{ext}", s + 1));
                if !sib_path.is_file() {
                    return Err(Error::Io(format!("missing GGUF split shard {} of {count}: {}", s + 1, sib_path.display())));
                }
                let (sib_img, sib_hdr) = FileImage::open(&sib_path, max, header_only, |file, total| {
                    let h = parse_with(file, total)?;
                    Ok((h.data_start, h))
                })?;
                let sib_no = header_usize(&sib_hdr, "split.no")?
                    .ok_or_else(|| Error::Format(format!("GGUF shard {} missing split.no metadata", sib_path.display())))?;
                if sib_no != s {
                    return Err(Error::Format(format!("GGUF shard {} has split.no {sib_no} (expected {s})", sib_path.display())));
                }
                let sib_cnt = header_usize(&sib_hdr, "split.count")?
                    .ok_or_else(|| Error::Format(format!("GGUF shard {} missing split.count metadata", sib_path.display())))?;
                if sib_cnt != count {
                    return Err(Error::Format(format!("GGUF shard {} has split.count {sib_cnt} (expected {count})", sib_path.display())));
                }
                if let (Some(want), Some(got)) = (split_total, header_usize(&sib_hdr, "split.tensors.count")?)
                    && got != want
                {
                    return Err(Error::Format(format!("GGUF shard {} has split.tensors.count {got} (expected {want})", sib_path.display())));
                }
                let sib_data_start = sib_hdr.data_start;
                images.push(sib_img);
                shard_files.push((sib_path, sib_data_start));
                for t in sib_hdr.tensors {
                    let idx = header.tensors.len();
                    if by_name.insert(t.name.clone(), idx).is_some() {
                        return Err(Error::Format(format!("duplicate tensor {:?} across GGUF split shards", t.name)));
                    }
                    header.tensors.push(t);
                    tensor_shard.push(s);
                }
            }
        }
        if let Some(want) = split_total
            && header.tensors.len() != want
        {
            return Err(Error::Format(format!(
                "GGUF metadata: split.tensors.count is {want}, found {} tensors across {} shard(s)",
                header.tensors.len(),
                images.len()
            )));
        }
        let g = Gguf { header, images, shard_files, tensor_shard, by_key, by_name, device };
        if !header_only && crate::filemap::prefetch_weight_files() {
            g.prefetch_weights();
        }
        Ok(g)
    }

    /// Parsed GGUF header (for multi-shard split GGUFs, `tensors` concatenates all shards'
    /// tensor entries with their shard-local `offset`s; read data via [`Gguf::array`] or
    /// [`Gguf::raw_bytes`]).
    pub fn header(&self) -> &Header {
        &self.header
    }

    pub fn device(&self) -> Device {
        self.device
    }

    /// Number of GGUF shards opened (`1` for a single file, `split.count` for a split GGUF).
    pub fn shard_count(&self) -> usize {
        self.images.len()
    }

    /// `true` if tensor arrays are views of the file mapping(s) themselves (zero-copy).
    pub fn is_mapped(&self) -> bool {
        self.images.iter().all(FileImage::is_mapped)
    }

    /// Metadata value of `key`.
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.by_key.get(key).map(|&i| &self.header.metadata[i].1)
    }

    pub fn tensors(&self) -> &[TensorInfo] {
        &self.header.tensors
    }

    /// The files opened: the given path, then any split shards in order.
    pub fn shard_paths(&self) -> impl Iterator<Item = &Path> {
        self.shard_files.iter().map(|(p, _)| p.as_path())
    }

    pub fn info(&self, name: &str) -> Option<&TensorInfo> {
        self.by_name.get(name).map(|&i| &self.header.tensors[i])
    }

    fn lookup(&self, name: &str) -> Result<(&TensorInfo, &FileImage)> {
        let &i = self.by_name.get(name).ok_or_else(|| Error::InvalidArgument(format!("no tensor named {name:?}")))?;
        Ok((&self.header.tensors[i], &self.images[self.tensor_shard[i]]))
    }

    fn need(&self, name: &str) -> Result<&TensorInfo> {
        self.lookup(name).map(|(t, _)| t)
    }

    pub(super) fn tensor_slice(&self, name: &str, begin: usize, end: usize) -> Result<&[u8]> {
        let (_, img) = self.lookup(name)?;
        img.slice(begin, end)
    }

    /// Drop the process's resident file pages of `name`'s bytes `[begin, end)` (the range given
    /// to [`Gguf::tensor_slice`]) once they have been copied or repacked into their own storage.
    /// The bytes stay readable; float tensors that view the file's storage are not affected.
    pub(crate) fn release_tensor_bytes(&self, name: &str, begin: usize, end: usize) -> Result<()> {
        let (_, img) = self.lookup(name)?;
        img.release(begin, end);
        Ok(())
    }

    /// What [`Gguf::release_tensor_bytes`] would release, as a `Sync` handle for worker threads:
    /// `(view, byte offset, byte length)`, `None` if the file has no read-only view.
    pub(crate) fn release_target(&self, name: &str, begin: usize, end: usize) -> Result<Option<(&kernels::metal::ReadOnlyMap, usize, usize)>> {
        let (_, img) = self.lookup(name)?;
        Ok(img.release_target(begin, end))
    }

    /// The block-quantised tensor `name` repacked by [`crate::GgufWeight::from_blocks`] (`shape` in
    /// rustmlx order), then its file pages released ([`Gguf::release_tensor_bytes`]).
    pub(crate) fn gguf_weight(&self, name: &str, format: crate::GgufFormat, shape: &[usize]) -> Result<crate::GgufWeight> {
        let (t, img) = self.lookup(name)?;
        let (begin, end) = (t.offset, t.offset + t.nbytes);
        if let Some(w) = self.mapped_weight(name, begin, end, format, shape)? {
            return Ok(w);
        }
        let raw = img.slice(begin, end)?;
        let w = if format == crate::GgufFormat::NVFP4 {
            let scales = self.tensor_scale(name, shape[..shape.len() - 1].iter().product(), shape[0])?;
            crate::GgufWeight::from_blocks_scaled(raw, format, shape, self.device, &scales)?
        } else {
            crate::GgufWeight::from_blocks(raw, format, shape, self.device)?
        };
        img.release(begin, end);
        Ok(w)
    }

    /// The tensor's bytes `[begin, end)` (offsets as for [`Gguf::tensor_slice`]) used in place as a weight of
    /// `shape`: no copy, the arrays view the file's mapping ([`crate::GgufWeight::from_file_words`]). `None` for a
    /// format whose stored words are not the file's bytes ([`crate::GgufFormat::verbatim`]), for a file that is
    /// not one shared buffer or a misaligned tensor: the caller repacks (copies) those.
    pub(crate) fn mapped_weight(&self, name: &str, begin: usize, end: usize, format: crate::GgufFormat, shape: &[usize]) -> Result<Option<crate::GgufWeight>> {
        if !format.verbatim() {
            return Ok(None);
        }
        let (_, img) = self.lookup(name)?;
        let k = shape.last().copied().unwrap_or(0);
        let n: usize = shape[..shape.len().saturating_sub(1)].iter().product();
        let q_shape = [n, format.qs_per_row(k)];
        if format.raw_len(n, k).map_err(|m| Error::Format(format!("GGUF tensor {name:?}: {m}")))? != end - begin {
            return Ok(None); // the caller's own length check reports it
        }
        match img.words_view(&q_shape, begin, end, self.device)? {
            Some(qs) => Ok(Some(crate::GgufWeight::from_file_words(format, shape.to_vec(), qs))),
            None => Ok(None),
        }
    }

    /// Hint the kernel to read every shard's tensor data into the page cache now, sequentially and in the
    /// background (`--prefetch`): a model that is not cached otherwise pages its weights in on demand, in the order
    /// its first tokens touch them. Advisory, nothing waits; it can evict other cached files when the weights
    /// do not fit in memory. No effect on a file read into memory ([`crate::set_map_weight_files`]). Every `Gguf::open` does
    /// this when [`crate::set_prefetch_weight_files`] is on.
    pub fn prefetch_weights(&self) {
        self.images.iter().for_each(FileImage::prefetch);
    }

    /// Bytes of block-quantised tensor data whose resident file pages the loaders released after
    /// repacking them (all shards). Diagnostics: the resident set no longer holds both the file's
    /// pages and the repacked copy of a quantised tensor.
    pub fn released_bytes(&self) -> usize {
        self.images.iter().map(FileImage::released_bytes).sum()
    }

    pub(super) fn tensor_file_offset(&self, name: &str) -> Result<(&TensorInfo, &Path, usize)> {
        let &i = self.by_name.get(name).ok_or_else(|| Error::InvalidArgument(format!("no tensor named {name:?}")))?;
        let t = &self.header.tensors[i];
        let (path, data_start) = &self.shard_files[self.tensor_shard[i]];
        Ok((t, path.as_path(), data_start + t.offset))
    }

    /// An F32, F16 or BF16 tensor as an array of its row-major [`TensorInfo::shape`]: a view
    /// of the file's storage when aligned (always for the default alignment), else a copy.
    /// Other types are `Error::Unsupported` (use [`Gguf::raw_bytes`] / [`Gguf::raw_words`]).
    pub fn array(&self, name: &str) -> Result<Array> {
        let (t, img) = self.lookup(name)?;
        let dt = t.ty.dtype().ok_or_else(|| Error::Unsupported(format!("GGUF tensor {name:?} is {}: only F32, F16 and BF16 tensors become arrays", t.ty.name())))?;
        img.array(dt, &t.shape(), t.offset, t.offset + t.nbytes, self.device)
    }

    /// Whether [`Gguf::array`] shares the file's storage for `name` (no per-tensor copy).
    pub fn is_shared(&self, name: &str) -> bool {
        self.by_name
            .get(name)
            .and_then(|&i| {
                let t = &self.header.tensors[i];
                t.ty.dtype().map(|dt| (t, dt, &self.images[self.tensor_shard[i]]))
            })
            .is_some_and(|(t, dt, img)| img.is_shared(t.offset, t.offset + t.nbytes, dt.size()))
    }

    /// A copy of the tensor's bytes exactly as stored: ggml blocks, little-endian, rows of
    /// `dims[0]` elements (`dims[0] / block_size` blocks of `type_size` bytes each), rows
    /// ordered by `dims[1]`, then `dims[2]`, then `dims[3]`.
    pub fn raw_bytes(&self, name: &str) -> Result<Vec<u8>> {
        let (t, img) = self.lookup(name)?;
        img.bytes(t.offset, t.offset + t.nbytes)
    }

    /// The tensor's bytes (as [`Gguf::raw_bytes`]) as a U32 array of `ceil(nbytes / 4)`
    /// little-endian words for kernels: a view of the file's storage when the bytes start on
    /// a 4-byte boundary and fill whole words, else a copy zero-padded to a whole word.
    pub fn raw_words(&self, name: &str) -> Result<Array> {
        let (t, img) = self.lookup(name)?;
        let (begin, end) = (t.offset, t.offset + t.nbytes);
        if t.nbytes.is_multiple_of(4) {
            return img.array(Dtype::U32, &[t.nbytes / 4], begin, end, self.device);
        }
        let mut b = img.bytes(begin, end)?;
        b.resize(t.nbytes.div_ceil(4) * 4, 0);
        let words: Vec<u32> = b.as_chunks::<4>().0.iter().map(|&w| u32::from_le_bytes(w)).collect();
        Array::from_indices(&words, &[words.len()], self.device)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn type_table_is_complete() {
        for (ty, id, block, size) in GGML_TYPES {
            assert_eq!(GgmlType::from_id(id), Some(ty));
            assert_eq!((ty.id(), ty.block_size(), ty.type_size()), (id, block, size));
        }
        let ids: std::collections::HashSet<u32> = GGML_TYPES.iter().map(|t| t.1).collect();
        assert_eq!(ids.len(), GGML_TYPES.len());
        assert_eq!(GgmlType::from_id(4), None, "retired id");
    }

    #[test]
    fn names_map() {
        assert_eq!(hf_name("blk.3.attn_q.bias", 4).as_deref(), Some("model.layers.3.self_attn.q_proj.bias"));
        assert_eq!(hf_name("token_embd.weight", 1).as_deref(), Some("model.embed_tokens.weight"));
        assert_eq!(hf_name("blk.4.attn_q.weight", 4), None, "layer out of range");
        assert_eq!(hf_name("blk.01.attn_q.weight", 4), None, "non-canonical layer number");
        assert_eq!(hf_name("blk.0.attn_q.scales", 4), None);
        assert_eq!(hf_name("rope_freqs.weight", 4), None);
    }
}
