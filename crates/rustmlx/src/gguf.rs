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
//! Model loading ([`Gguf::load_model`]) supports the `llama`, `qwen2` and `qwen3`
//! architectures, the MoE `qwen3moe` / `qwen2moe` (`gguf/moe.rs`) and the Qwen3.5 hybrid
//! `qwen35` (`gguf/hybrid.rs`), with float or block-quantised weights. llama.cpp's converter permutes the Q and K
//! projection rows of `llama` checkpoints so that its interleaved ("normal") RoPE equals
//! the Hugging Face split-half rotation; `qwen2`/`qwen3` use llama.cpp's NeoX RoPE (split
//! half) and are stored unpermuted. The loader undoes the `llama` permutation (an exact
//! row reordering), so every architecture runs the split-half RoPE of [`crate::nn`].

#[cfg(not(target_endian = "little"))]
compile_error!("GGUF data is read as little-endian; big-endian targets would need byte swapping");

use crate::filemap::FileImage;
use crate::{Array, Device, Dtype, Error, Result};
use std::collections::HashMap;
use std::path::Path;

mod hybrid;
mod model;
mod moe;
mod parse;

pub use model::{Arch, ModelConfig, RopeScaling, hf_name, hf_name_for, unpermute_rows};
use parse::parse;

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
}

/// The block-quantised ggml types that [`Gguf::load_model`] loads (as [`crate::GgufFormat`]).
pub const SUPPORTED_QUANT: &str = "Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL and IQ4_XS";

/// (type, id, elements per block, bytes per block), as ggml defines them.
const GGML_TYPES: [(GgmlType, u32, usize, usize); 32] = [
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

/// An opened GGUF file.
pub struct Gguf {
    header: Header,
    image: FileImage,
    by_key: HashMap<String, usize>,
    by_name: HashMap<String, usize>,
    device: Device,
}

impl Gguf {
    /// Open `path` and parse its header. Arrays from it are on `device`. As for safetensors,
    /// a mapped file must not be modified or truncated while it (or an array from it) is
    /// alive.
    pub fn open(path: impl AsRef<Path>, device: Device) -> Result<Gguf> {
        let max = crate::context()?.device.max_buffer_length();
        Gguf::open_with_buffer_limit(path, device, max)
    }

    /// [`Gguf::open`] as if the device's largest buffer were `max` bytes.
    #[doc(hidden)]
    pub fn open_with_buffer_limit(path: impl AsRef<Path>, device: Device, max: usize) -> Result<Gguf> {
        let (image, header) = FileImage::open(path.as_ref(), max, |file| {
            let h = parse(file)?;
            Ok((h.data_start, h))
        })?;
        let by_key = header.metadata.iter().enumerate().map(|(i, (k, _))| (k.clone(), i)).collect();
        let by_name = header.tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
        Ok(Gguf { header, image, by_key, by_name, device })
    }

    pub fn header(&self) -> &Header {
        &self.header
    }

    pub fn device(&self) -> Device {
        self.device
    }

    /// `true` if tensor arrays are views of the file mapping itself (zero-copy).
    pub fn is_mapped(&self) -> bool {
        self.image.is_mapped()
    }

    /// Metadata value of `key`.
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.by_key.get(key).map(|&i| &self.header.metadata[i].1)
    }

    pub fn tensors(&self) -> &[TensorInfo] {
        &self.header.tensors
    }

    pub fn info(&self, name: &str) -> Option<&TensorInfo> {
        self.by_name.get(name).map(|&i| &self.header.tensors[i])
    }

    fn need(&self, name: &str) -> Result<&TensorInfo> {
        self.info(name).ok_or_else(|| Error::InvalidArgument(format!("no tensor named {name:?}")))
    }

    /// An F32, F16 or BF16 tensor as an array of its row-major [`TensorInfo::shape`]: a view
    /// of the file's storage when aligned (always for the default alignment), else a copy.
    /// Other types are `Error::Unsupported` (use [`Gguf::raw_bytes`] / [`Gguf::raw_words`]).
    pub fn array(&self, name: &str) -> Result<Array> {
        let t = self.need(name)?;
        let dt = t.ty.dtype().ok_or_else(|| Error::Unsupported(format!("GGUF tensor {name:?} is {}: only F32, F16 and BF16 tensors become arrays", t.ty.name())))?;
        self.image.array(dt, &t.shape(), t.offset, t.offset + t.nbytes, self.device)
    }

    /// Whether [`Gguf::array`] shares the file's storage for `name` (no per-tensor copy).
    pub fn is_shared(&self, name: &str) -> bool {
        self.info(name).and_then(|t| t.ty.dtype().map(|dt| (t, dt))).is_some_and(|(t, dt)| self.image.is_shared(t.offset, t.offset + t.nbytes, dt.size()))
    }

    /// A copy of the tensor's bytes exactly as stored: ggml blocks, little-endian, rows of
    /// `dims[0]` elements (`dims[0] / block_size` blocks of `type_size` bytes each), rows
    /// ordered by `dims[1]`, then `dims[2]`, then `dims[3]`.
    pub fn raw_bytes(&self, name: &str) -> Result<Vec<u8>> {
        let t = self.need(name)?;
        self.image.bytes(t.offset, t.offset + t.nbytes)
    }

    /// The tensor's bytes (as [`Gguf::raw_bytes`]) as a U32 array of `ceil(nbytes / 4)`
    /// little-endian words for kernels: a view of the file's storage when the bytes start on
    /// a 4-byte boundary and fill whole words, else a copy zero-padded to a whole word.
    pub fn raw_words(&self, name: &str) -> Result<Array> {
        let t = self.need(name)?;
        let (begin, end) = (t.offset, t.offset + t.nbytes);
        if t.nbytes.is_multiple_of(4) {
            return self.image.array(Dtype::U32, &[t.nbytes / 4], begin, end, self.device);
        }
        let mut b = self.image.bytes(begin, end)?;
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
