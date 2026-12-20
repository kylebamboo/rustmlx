//! The header parser: a bounds-checked `Cursor` over the file image, the value and array
//! readers, and `parse` (behind [`super::parse_header`]).

use super::{ArrayValue, DEFAULT_ALIGNMENT, GgmlType, Header, MAX_DEPTH, MAX_DIMS, TensorInfo, Value};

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

pub(super) fn parse(file: &[u8]) -> std::result::Result<Header, String> {
    parse_with(file, file.len())
}

/// [`parse`] of a file whose first bytes are `file` and whose length is `total_len` (a header-only read: the tensor
/// extents are checked against the whole file, the data section may lie past `file`).
pub(super) fn parse_with(file: &[u8], total_len: usize) -> std::result::Result<Header, String> {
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
    // llama.cpp 1.2.0 (ggml 1.3.0) writes every tensor with 4 dimensions, padded with 1s. In such a
    // file drop the padding (ggml's `ggml_n_dims`), so shapes read as in a file that wrote its real
    // dimensions; a file that wrote any tensor with fewer dimensions keeps them as written (a
    // genuine `[in, 1]`, e.g. a rank-1 LoRA's lora_a, stays 2-D). Loaders that expect `[1, x]`
    // restore it from `[x]` for padded files (lora/gguf.rs, bert/load.rs).
    if !tensors.is_empty() && tensors.iter().all(|t| t.dims.len() == MAX_DIMS) {
        for t in &mut tensors {
            while t.dims.len() > 1 && t.dims.last() == Some(&1) {
                t.dims.pop();
            }
        }
    }
    let mut data_start = c.pos.checked_next_multiple_of(alignment).ok_or("data section offset overflows")?;
    if data_start > total_len {
        if tensors.iter().any(|t| t.nbytes > 0) {
            return Err(format!("data section starts at {data_start}, past the end of the file ({} bytes)", total_len));
        }
        data_start = total_len; // no tensor data: a header-only file need not be padded
    }
    let data_len = total_len - data_start;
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
