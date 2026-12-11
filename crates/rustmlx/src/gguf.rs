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
//! architectures with F32/F16/BF16 weights. llama.cpp's converter permutes the Q and K
//! projection rows of `llama` checkpoints so that its interleaved ("normal") RoPE equals
//! the Hugging Face split-half rotation; `qwen2`/`qwen3` use llama.cpp's NeoX RoPE (split
//! half) and are stored unpermuted. The loader undoes the `llama` permutation (an exact
//! row reordering), so every architecture runs the split-half RoPE of [`crate::nn`].

#[cfg(not(target_endian = "little"))]
compile_error!("GGUF data is read as little-endian; big-endian targets would need byte swapping");

use crate::filemap::FileImage;
use crate::nn::{Config, LlamaModel, Weights};
use crate::{Array, Device, Dtype, Error, Result};
use std::collections::HashMap;
use std::path::Path;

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

struct Cursor<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn remaining(&self) -> usize {
        self.b.len() - self.pos
    }

    fn take(&mut self, n: usize, what: &str) -> std::result::Result<&'a [u8], String> {
        if n > self.remaining() {
            return Err(format!("{what}: needs {n} bytes at offset {}, file has {} left", self.pos, self.remaining()));
        }
        let s = &self.b[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn array<const N: usize>(&mut self, what: &str) -> std::result::Result<[u8; N], String> {
        let s = self.take(N, what)?;
        let mut a = [0u8; N];
        a.copy_from_slice(s);
        Ok(a)
    }

    fn u32(&mut self, what: &str) -> std::result::Result<u32, String> {
        Ok(u32::from_le_bytes(self.array(what)?))
    }

    fn u64(&mut self, what: &str) -> std::result::Result<u64, String> {
        Ok(u64::from_le_bytes(self.array(what)?))
    }

    /// A u64 count or length, as usize.
    fn len(&mut self, what: &str) -> std::result::Result<usize, String> {
        let n = self.u64(what)?;
        usize::try_from(n).map_err(|_| format!("{what}: {n} does not fit in memory"))
    }

    fn string(&mut self, what: &str) -> std::result::Result<String, String> {
        let n = self.len(what)?;
        let bytes = self.take(n, what)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| format!("{what}: not valid UTF-8"))
    }
}

/// Smallest encoding of one element of value type `ty` (strings: the length; arrays: type
/// and count), so `count * min_size <= bytes left` bounds every allocation by the file.
fn min_size(ty: u32) -> Option<usize> {
    Some(match ty {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        8 | 10..=12 => 8,
        9 => 12,
        _ => return None,
    })
}

fn read_n<const N: usize, T>(c: &mut Cursor, n: usize, what: &str, f: impl Fn([u8; N]) -> T) -> std::result::Result<Vec<T>, String> {
    // the caller checked n * N <= remaining
    let bytes = c.take(n * N, what)?;
    Ok(bytes.as_chunks::<N>().0.iter().map(|&ch| f(ch)).collect())
}

fn read_bool(b: u8, what: &str) -> std::result::Result<bool, String> {
    match b {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(format!("{what}: bool byte {b} is neither 0 nor 1")),
    }
}

fn read_value(c: &mut Cursor, ty: u32, what: &str) -> std::result::Result<Value, String> {
    Ok(match ty {
        0 => Value::U8(u8::from_le_bytes(c.array(what)?)),
        1 => Value::I8(i8::from_le_bytes(c.array(what)?)),
        2 => Value::U16(u16::from_le_bytes(c.array(what)?)),
        3 => Value::I16(i16::from_le_bytes(c.array(what)?)),
        4 => Value::U32(u32::from_le_bytes(c.array(what)?)),
        5 => Value::I32(i32::from_le_bytes(c.array(what)?)),
        6 => Value::F32(f32::from_le_bytes(c.array(what)?)),
        7 => Value::Bool(read_bool(c.array::<1>(what)?[0], what)?),
        8 => Value::String(c.string(what)?),
        9 => Value::Array(read_array(c, 1, what)?),
        10 => Value::U64(u64::from_le_bytes(c.array(what)?)),
        11 => Value::I64(i64::from_le_bytes(c.array(what)?)),
        12 => Value::F64(f64::from_le_bytes(c.array(what)?)),
        _ => return Err(format!("{what}: unknown value type {ty}")),
    })
}

fn read_array(c: &mut Cursor, depth: usize, what: &str) -> std::result::Result<ArrayValue, String> {
    if depth > MAX_DEPTH {
        return Err(format!("{what}: arrays nested deeper than {MAX_DEPTH}"));
    }
    let ty = c.u32(what)?;
    let n = c.len(what)?;
    let min = min_size(ty).ok_or_else(|| format!("{what}: unknown array element type {ty}"))?;
    if n.checked_mul(min).is_none_or(|b| b > c.remaining()) {
        return Err(format!("{what}: array of {n} elements of type {ty} exceeds the {} bytes left", c.remaining()));
    }
    Ok(match ty {
        0 => ArrayValue::U8(c.take(n, what)?.to_vec()),
        1 => ArrayValue::I8(read_n(c, n, what, i8::from_le_bytes)?),
        2 => ArrayValue::U16(read_n(c, n, what, u16::from_le_bytes)?),
        3 => ArrayValue::I16(read_n(c, n, what, i16::from_le_bytes)?),
        4 => ArrayValue::U32(read_n(c, n, what, u32::from_le_bytes)?),
        5 => ArrayValue::I32(read_n(c, n, what, i32::from_le_bytes)?),
        6 => ArrayValue::F32(read_n(c, n, what, f32::from_le_bytes)?),
        7 => ArrayValue::Bool(c.take(n, what)?.iter().map(|&b| read_bool(b, what)).collect::<std::result::Result<_, _>>()?),
        8 => {
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(c.string(what)?);
            }
            ArrayValue::String(v)
        }
        9 => {
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(read_array(c, depth + 1, what)?);
            }
            ArrayValue::Array(v)
        }
        10 => ArrayValue::U64(read_n(c, n, what, u64::from_le_bytes)?),
        11 => ArrayValue::I64(read_n(c, n, what, i64::from_le_bytes)?),
        12 => ArrayValue::F64(read_n(c, n, what, f64::from_le_bytes)?),
        _ => return Err(format!("{what}: unknown array element type {ty}")),
    })
}

/// Parse and validate the header of a complete file image. Never panics; every
/// allocation is bounded by a small multiple of `file.len()`.
pub fn parse_header(file: &[u8]) -> Result<Header> {
    parse(file).map_err(Error::Format)
}

fn parse(file: &[u8]) -> std::result::Result<Header, String> {
    let mut c = Cursor { b: file, pos: 0 };
    if c.array::<4>("magic")? != *b"GGUF" {
        return Err("not a GGUF file (bad magic)".into());
    }
    let version = c.u32("version")?;
    if version & 0xffff == 0 && version != 0 {
        return Err(format!("big-endian GGUF (version field {version:#x}) is not supported"));
    }
    if version != 2 && version != 3 {
        return Err(format!("GGUF version {version} is not supported (only 2 and 3)"));
    }
    let n_tensors = c.len("tensor count")?;
    let n_kv = c.len("metadata count")?;
    // smallest metadata pair: key length (8) + value type (4) + a 1-byte value
    if n_kv.checked_mul(13).is_none_or(|b| b > c.remaining()) {
        return Err(format!("{n_kv} metadata pairs cannot fit in the {} bytes left", c.remaining()));
    }
    let mut metadata = Vec::with_capacity(n_kv);
    let mut keys = std::collections::HashSet::with_capacity(n_kv);
    for i in 0..n_kv {
        let key = c.string(&format!("metadata key {i}"))?;
        let ty = c.u32(&format!("type of {key:?}"))?;
        let v = read_value(&mut c, ty, &format!("value of {key:?}"))?;
        if !keys.insert(key.clone()) {
            return Err(format!("duplicate metadata key {key:?}"));
        }
        metadata.push((key, v));
    }
    let alignment = match metadata.iter().find(|(k, _)| k == "general.alignment") {
        None => DEFAULT_ALIGNMENT,
        Some((_, Value::U32(a))) if a.is_power_of_two() => *a as usize,
        Some((_, v)) => return Err(format!("general.alignment must be a u32 power of two, got {v:?}")),
    };
    // smallest tensor info: name length (8) + dim count (4) + type (4) + offset (8)
    if n_tensors.checked_mul(24).is_none_or(|b| b > c.remaining()) {
        return Err(format!("{n_tensors} tensor infos cannot fit in the {} bytes left", c.remaining()));
    }
    let mut tensors = Vec::with_capacity(n_tensors);
    let mut names = std::collections::HashSet::with_capacity(n_tensors);
    for i in 0..n_tensors {
        let name = c.string(&format!("tensor {i} name"))?;
        let what = format!("tensor {name:?}");
        let nd = c.u32(&what)? as usize;
        if !(1..=MAX_DIMS).contains(&nd) {
            return Err(format!("{what}: {nd} dimensions (1 to {MAX_DIMS} supported)"));
        }
        let mut dims = Vec::with_capacity(nd);
        for _ in 0..nd {
            let d = c.u64(&what)?;
            dims.push(usize::try_from(d).ok().filter(|&d| d <= i64::MAX as usize).ok_or_else(|| format!("{what}: dimension {d} out of range"))?);
        }
        let id = c.u32(&what)?;
        let ty = GgmlType::from_id(id).ok_or_else(|| format!("{what}: unknown ggml type {id}"))?;
        let offset = c.len(&what)?;
        if !dims[0].is_multiple_of(ty.block_size()) {
            return Err(format!("{what}: row length {} is not a multiple of the {} block size {}", dims[0], ty.name(), ty.block_size()));
        }
        let nbytes = dims[1..]
            .iter()
            .try_fold((dims[0] / ty.block_size()).checked_mul(ty.type_size()), |acc, &d| acc.and_then(|a| a.checked_mul(d)).map(Some))
            .flatten()
            .ok_or_else(|| format!("{what}: size overflows"))?;
        if !offset.is_multiple_of(alignment) {
            return Err(format!("{what}: offset {offset} is not a multiple of the alignment {alignment}"));
        }
        if !names.insert(name.clone()) {
            return Err(format!("duplicate tensor name {name:?}"));
        }
        tensors.push(TensorInfo { name, ty, dims, offset, nbytes });
    }
    let mut data_start = c.pos.checked_next_multiple_of(alignment).ok_or("data section offset overflows")?;
    if data_start > file.len() {
        if tensors.iter().any(|t| t.nbytes > 0) {
            return Err(format!("data section starts at {data_start}, past the end of the file ({} bytes)", file.len()));
        }
        data_start = file.len(); // no tensor data: a header-only file need not be padded
    }
    let data_len = file.len() - data_start;
    for t in &tensors {
        if t.offset.checked_add(t.nbytes).is_none_or(|e| e > data_len) {
            return Err(format!("tensor {:?}: bytes [{}, +{}) outside the data section of {data_len} bytes", t.name, t.offset, t.nbytes));
        }
    }
    let mut spans: Vec<(usize, usize, &str)> = tensors.iter().filter(|t| t.nbytes > 0).map(|t| (t.offset, t.offset + t.nbytes, t.name.as_str())).collect();
    spans.sort_unstable();
    for w in spans.windows(2) {
        if w[1].0 < w[0].1 {
            return Err(format!("tensors {:?} and {:?} overlap", w[0].2, w[1].2));
        }
    }
    Ok(Header { version, alignment, data_start, metadata, tensors })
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

// ---- model configuration -------------------------------------------------------------

/// Architectures [`Gguf::load_model`] maps onto [`LlamaModel`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Arch {
    /// Q/K rows stored permuted for llama.cpp's interleaved RoPE (undone on load).
    Llama,
    /// q/k/v biases.
    Qwen2,
    /// q/k RMSNorm.
    Qwen3,
}

impl Arch {
    fn from_name(name: &str) -> Option<Arch> {
        match name {
            "llama" => Some(Arch::Llama),
            "qwen2" => Some(Arch::Qwen2),
            "qwen3" => Some(Arch::Qwen3),
            _ => None,
        }
    }
}

/// RoPE scaling metadata, recorded as found (`{arch}.rope.scaling.*`, the older
/// `{arch}.rope.scale_linear`, and a `rope_freqs.weight` tensor, which is how llama.cpp's
/// converter stores Llama-3.1 frequency factors).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RopeScaling {
    pub kind: Option<String>,
    pub factor: Option<f64>,
    pub original_context_length: Option<u64>,
    pub attn_factor: Option<f64>,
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
}

fn md_err(m: impl std::fmt::Display) -> Error {
    Error::Format(format!("GGUF metadata: {m}"))
}

impl Gguf {
    fn usize_key(&self, key: &str) -> Result<Option<usize>> {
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

    fn f64_key(&self, key: &str) -> Result<Option<f64>> {
        match self.get(key) {
            None => Ok(None),
            Some(v) => v.as_f64().map(Some).ok_or_else(|| md_err(format!("{key} must be a float, got {}", v.type_name()))),
        }
    }

    /// The model hyper-parameters (`general.architecture` must be `llama`, `qwen2` or
    /// `qwen3`). Missing keys follow llama.cpp's defaults where it has one (RoPE base
    /// 10000, KV heads = heads, head dim = hidden / heads); scaling is recorded, not
    /// judged (see [`Gguf::load_model`]).
    pub fn model_config(&self) -> Result<ModelConfig> {
        let name = self.get("general.architecture").and_then(Value::as_str).ok_or_else(|| md_err("missing general.architecture"))?;
        let arch = Arch::from_name(name).ok_or_else(|| Error::Unsupported(format!("GGUF architecture {name:?} (supported: llama, qwen2, qwen3)")))?;
        let k = |s: &str| format!("{name}.{s}");
        let need = |s: &str| self.usize_key(&k(s))?.ok_or_else(|| md_err(format!("missing {}", k(s))));
        let hidden_size = need("embedding_length")?;
        let num_heads = need("attention.head_count")?;
        if num_heads == 0 || hidden_size == 0 {
            return Err(md_err("embedding_length and attention.head_count must be positive"));
        }
        let num_kv_heads = self.usize_key(&k("attention.head_count_kv"))?.unwrap_or(num_heads);
        if num_kv_heads == 0 || !num_heads.is_multiple_of(num_kv_heads) {
            return Err(md_err(format!("attention.head_count_kv {num_kv_heads} must be positive and divide head_count {num_heads}")));
        }
        let head_dim = match self.usize_key(&k("attention.key_length"))? {
            Some(0) => return Err(md_err("attention.key_length must be positive")),
            Some(d) => d,
            None if hidden_size.is_multiple_of(num_heads) => hidden_size / num_heads,
            None => return Err(md_err(format!("no attention.key_length and embedding_length {hidden_size} is not a multiple of head_count {num_heads}"))),
        };
        if let Some(vl) = self.usize_key(&k("attention.value_length"))?
            && vl != head_dim
        {
            return Err(Error::Unsupported(format!("value head size {vl} != key head size {head_dim}")));
        }
        if let Some(rd) = self.usize_key(&k("rope.dimension_count"))?
            && rd != head_dim
        {
            return Err(Error::Unsupported(format!("partial RoPE ({rd} of {head_dim} dimensions)")));
        }
        if self.usize_key(&k("expert_count"))?.is_some_and(|e| e > 0) {
            return Err(Error::Unsupported("mixture-of-experts GGUF models".into()));
        }
        let vocab_size = match self.usize_key(&k("vocab_size"))? {
            Some(v) => v,
            None => match self.get("tokenizer.ggml.tokens").and_then(Value::as_array) {
                Some(t) => t.len(),
                None => self.info("token_embd.weight").and_then(|t| t.dims.get(1).copied()).ok_or_else(|| md_err("cannot tell the vocabulary size"))?,
            },
        };
        let eps = self.f64_key(&k("attention.layer_norm_rms_epsilon"))?.ok_or_else(|| md_err(format!("missing {}", k("attention.layer_norm_rms_epsilon"))))?;
        let rope_theta = self.f64_key(&k("rope.freq_base"))?.unwrap_or(10000.0);
        let rope_scaling = RopeScaling {
            kind: match self.get(&k("rope.scaling.type")) {
                None => None,
                Some(v) => Some(v.as_str().ok_or_else(|| md_err("rope.scaling.type must be a string"))?.to_string()),
            },
            factor: self.f64_key(&k("rope.scaling.factor"))?,
            original_context_length: self.usize_key(&k("rope.scaling.original_context_length"))?.map(|x| x as u64),
            attn_factor: self.f64_key(&k("rope.scaling.attn_factor"))?,
            finetuned: self.get(&k("rope.scaling.finetuned")).and_then(Value::as_bool),
            scale_linear: self.f64_key(&k("rope.scale_linear"))?,
            freq_factors: self.info("rope_freqs.weight").is_some(),
        };
        let config = Config {
            hidden_size,
            num_layers: need("block_count")?,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_size: need("feed_forward_length")?,
            vocab_size,
            rms_norm_eps: eps as f32,
            rope_theta,
            tie_word_embeddings: Some(self.info("output.weight").is_none()),
            quantization: None,
            moe: None,
            hybrid: None,
        };
        Ok(ModelConfig { arch, config, context_length: self.usize_key(&k("context_length"))?.map(|x| x as u64), rope_scaling })
    }

    /// Load the decoder as a [`LlamaModel`] on the file's device. Tensors are mapped from
    /// llama.cpp names (`token_embd`, `blk.N.attn_q`, ...) to the Hugging Face names
    /// [`LlamaModel::from_weights`] expects; unknown tensors are refused. Activations take
    /// the embedding's dtype; any F32/F16/BF16 tensor of another dtype (e.g. llama.cpp's
    /// F32 norms in an F16 file) is converted to it (exact when widening, rounded to
    /// nearest even when narrowing). Tensors of the block-quantised types in
    /// [`SUPPORTED_QUANT`] become GGUF block-quantised layers (a quantised embedding makes
    /// activations f32). `llama` Q/K rows are un-permuted (exact, also for quantised rows).
    /// Other quantised types (IQ1-IQ3, TQ1_0/TQ2_0, MXFP4, Q8_1, Q8_K, integer types) and
    /// RoPE scaling other than the identity are `Error::Unsupported`.
    pub fn load_model(&self) -> Result<LlamaModel> {
        let mc = self.model_config()?;
        if !mc.rope_scaling.is_identity() {
            return Err(Error::Unsupported(format!("GGUF RoPE scaling {:?}", mc.rope_scaling)));
        }
        let c = &mc.config;
        let embd = self.need("token_embd.weight")?;
        // activations: the embedding's dtype; f32 if the embedding is quantised (llama.cpp's
        // activation dtype)
        let act = embd.ty.dtype().unwrap_or(Dtype::F32);
        let mut arrays = HashMap::new();
        let mut quantised = HashMap::new();
        for t in self.tensors() {
            let hf = hf_name(&t.name, c.num_layers).ok_or_else(|| Error::Unsupported(format!("GGUF tensor {:?} has no counterpart in LlamaModel", t.name)))?;
            if t.ty.dtype().is_none() {
                let format = crate::GgufFormat::from_ggml_type(t.ty.id()).ok_or_else(|| {
                    Error::Unsupported(format!("GGUF tensor {:?} is {}: supported quantised types are {SUPPORTED_QUANT}", t.name, t.ty.name()))
                })?;
                let shape = t.shape();
                if shape.len() != 2 {
                    return Err(Error::Unsupported(format!("GGUF quantised tensor {:?} of shape {shape:?}", t.name)));
                }
                let mut raw = self.raw_bytes(&t.name)?;
                if mc.arch == Arch::Llama {
                    if t.name.ends_with("attn_q.weight") {
                        raw = unpermute_raw_rows(&raw, t.row_bytes(), c.num_heads, c.head_dim)?;
                    } else if t.name.ends_with("attn_k.weight") {
                        raw = unpermute_raw_rows(&raw, t.row_bytes(), c.num_kv_heads, c.head_dim)?;
                    }
                }
                quantised.insert(hf, crate::GgufWeight::from_blocks(&raw, format, &shape, self.device)?);
                continue;
            }
            let mut a = self.array(&t.name)?.try_astype(act)?;
            if mc.arch == Arch::Llama {
                if t.name.ends_with("attn_q.weight") || t.name.ends_with("attn_q.bias") {
                    a = unpermute_rows(&a, c.num_heads, c.head_dim)?;
                } else if t.name.ends_with("attn_k.weight") || t.name.ends_with("attn_k.bias") {
                    a = unpermute_rows(&a, c.num_kv_heads, c.head_dim)?;
                }
            }
            arrays.insert(hf, a);
        }
        LlamaModel::from_weights(mc.config, &Weights::from_parts(arrays, quantised), self.device)
    }
}

/// [`unpermute_rows`] on raw rows of `row_bytes` bytes each (quantised blocks): whole rows
/// move, so it is exact for any block format.
fn unpermute_raw_rows(raw: &[u8], row_bytes: usize, heads: usize, head_dim: usize) -> Result<Vec<u8>> {
    let rows = heads.checked_mul(head_dim).ok_or_else(|| Error::Format("GGUF Q/K rows overflow".into()))?;
    if !head_dim.is_multiple_of(2) || row_bytes == 0 || rows.checked_mul(row_bytes) != Some(raw.len()) {
        return Err(Error::Format(format!("cannot un-permute {} bytes as {heads} heads of {head_dim} rows of {row_bytes} bytes", raw.len())));
    }
    let half = head_dim / 2;
    let mut out = vec![0u8; raw.len()];
    for h in 0..heads {
        for i in 0..half {
            for j in 0..2 {
                // stored row h*hd + 2i + j is Hugging Face row h*hd + j*hd/2 + i
                let (src, dst) = (h * head_dim + 2 * i + j, h * head_dim + j * half + i);
                out[dst * row_bytes..(dst + 1) * row_bytes].copy_from_slice(&raw[src * row_bytes..(src + 1) * row_bytes]);
            }
        }
    }
    Ok(out)
}

/// The Hugging Face name of a llama.cpp tensor name, for layers `0..layers`.
pub fn hf_name(gguf: &str, layers: usize) -> Option<String> {
    let (base, suffix) = gguf.rsplit_once('.')?;
    if suffix != "weight" && suffix != "bias" {
        return None;
    }
    let top = match base {
        "token_embd" => Some("model.embed_tokens"),
        "output_norm" => Some("model.norm"),
        "output" => Some("lm_head"),
        _ => None,
    };
    if let Some(t) = top {
        return Some(format!("{t}.{suffix}"));
    }
    let rest = base.strip_prefix("blk.")?;
    let (layer, part) = rest.split_once('.')?;
    let i = layer.parse::<usize>().ok().filter(|&i| i < layers && layer == i.to_string())?;
    let module = match part {
        "attn_norm" => "input_layernorm",
        "attn_q" => "self_attn.q_proj",
        "attn_k" => "self_attn.k_proj",
        "attn_v" => "self_attn.v_proj",
        "attn_output" => "self_attn.o_proj",
        "attn_q_norm" => "self_attn.q_norm",
        "attn_k_norm" => "self_attn.k_norm",
        "ffn_norm" => "post_attention_layernorm",
        "ffn_gate" => "mlp.gate_proj",
        "ffn_up" => "mlp.up_proj",
        "ffn_down" => "mlp.down_proj",
        _ => return None,
    };
    Some(format!("model.layers.{i}.{module}.{suffix}"))
}

/// Undo llama.cpp's Q/K permutation for `heads` heads of `head_dim` rows: stored row
/// `h*hd + 2i + j` is Hugging Face row `h*hd + j*hd/2 + i`. `a` is [heads*hd, ...] (a
/// weight) or [heads*hd] (a bias). A pure reordering, so exact.
pub fn unpermute_rows(a: &Array, heads: usize, head_dim: usize) -> Result<Array> {
    let rows = a.shape().first().copied().unwrap_or(0);
    if !head_dim.is_multiple_of(2) || heads.checked_mul(head_dim) != Some(rows) {
        return Err(Error::Format(format!("cannot un-permute {:?} as {heads} heads of {head_dim}", a.shape())));
    }
    let rest = &a.shape()[1..];
    let mut split = vec![heads, head_dim / 2, 2];
    split.extend_from_slice(rest);
    let mut perm = vec![0, 2, 1];
    perm.extend(3..split.len());
    a.try_reshape(&split)?.try_transpose(&perm)?.try_reshape(a.shape())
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
