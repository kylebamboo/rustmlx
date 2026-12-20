//! GGUF writer (version 3, little-endian): the inverse of [`crate::gguf::parse_header`].
//!
//! Layout (GGUF reference `ggml/docs/gguf.md`): magic `GGUF`, version (u32 3), tensor count and
//! metadata count (u64), the key/value pairs (u64-length-prefixed UTF-8 key, u32 value tag,
//! value), the tensor infos (name, u32 dimension count, u64 dims innermost first, u32 ggml type,
//! u64 offset), zero padding to the alignment, then the data section. Every tensor's offset is a
//! multiple of the alignment (`general.alignment` if present, else 32), and each tensor's data is
//! followed by zero padding to the alignment, as the GGUF reference's `gguf_write_to_file` does.
//!
//! Metadata values are written with exactly the type tag they carry ([`Value`] keeps the file's
//! tag), so a key read from one file and written to another keeps its type.
//!
//! [`GgufWriter`] streams: the header is written up front (sizes follow from types and dims),
//! then each tensor's bytes in directory order. Every mistake (unknown order, wrong size, bad
//! shape, duplicate names or keys, a non-UTF-8-safe value) is an `Error`, never a panic.

use crate::gguf::{ArrayValue, DEFAULT_ALIGNMENT, GgmlType, MAX_DEPTH, MAX_DIMS, Value};
use crate::{Error, Result};
use std::collections::HashSet;
use std::io::Write;

mod replace;
pub use replace::{check_output, clear_interrupt, install_interrupt_handler, reraise_interrupt_signal, request_interrupt};
pub(crate) use replace::{InterruptScope, ReplacingFile, check_interrupt};

/// One tensor of the directory: name, ggml type and dims (innermost first, as in the file).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorSpec {
    pub name: String,
    pub ty: GgmlType,
    pub dims: Vec<usize>,
}

impl TensorSpec {
    /// Bytes of data: `dims[0] / block_size * type_size * dims[1..]`.
    pub fn nbytes(&self) -> Result<usize> {
        let bad = |m: String| Error::InvalidArgument(format!("GGUF tensor {:?}: {m}", self.name));
        if !(1..=MAX_DIMS).contains(&self.dims.len()) {
            return Err(bad(format!("{} dimensions (1 to {MAX_DIMS} supported)", self.dims.len())));
        }
        if self.ty.type_size() == 0 || !self.dims[0].is_multiple_of(self.ty.block_size()) {
            return Err(bad(format!("row length {} is not a multiple of the {} block size {}", self.dims[0], self.ty.name(), self.ty.block_size())));
        }
        self.dims[1..]
            .iter()
            .try_fold((self.dims[0] / self.ty.block_size()).checked_mul(self.ty.type_size()), |a, &d| a.map(|a| a.checked_mul(d)))
            .flatten()
            .ok_or_else(|| bad("size overflows".into()))
    }
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

/// The file's value tag of a value (0 u8 ... 12 f64).
pub fn value_tag(v: &Value) -> u32 {
    match v {
        Value::U8(_) => 0,
        Value::I8(_) => 1,
        Value::U16(_) => 2,
        Value::I16(_) => 3,
        Value::U32(_) => 4,
        Value::I32(_) => 5,
        Value::F32(_) => 6,
        Value::Bool(_) => 7,
        Value::String(_) => 8,
        Value::Array(_) => 9,
        Value::U64(_) => 10,
        Value::I64(_) => 11,
        Value::F64(_) => 12,
    }
}

fn array_tag(a: &ArrayValue) -> u32 {
    match a {
        ArrayValue::U8(_) => 0,
        ArrayValue::I8(_) => 1,
        ArrayValue::U16(_) => 2,
        ArrayValue::I16(_) => 3,
        ArrayValue::U32(_) => 4,
        ArrayValue::I32(_) => 5,
        ArrayValue::F32(_) => 6,
        ArrayValue::Bool(_) => 7,
        ArrayValue::String(_) => 8,
        ArrayValue::Array(_) => 9,
        ArrayValue::U64(_) => 10,
        ArrayValue::I64(_) => 11,
        ArrayValue::F64(_) => 12,
    }
}

fn put_value(out: &mut Vec<u8>, v: &Value) -> std::result::Result<(), String> {
    match v {
        Value::U8(x) => out.push(*x),
        Value::I8(x) => out.extend(x.to_le_bytes()),
        Value::U16(x) => out.extend(x.to_le_bytes()),
        Value::I16(x) => out.extend(x.to_le_bytes()),
        Value::U32(x) => out.extend(x.to_le_bytes()),
        Value::I32(x) => out.extend(x.to_le_bytes()),
        Value::F32(x) => out.extend(x.to_le_bytes()),
        Value::Bool(x) => out.push(*x as u8),
        Value::String(s) => put_str(out, s),
        Value::Array(a) => put_array(out, a, 1)?,
        Value::U64(x) => out.extend(x.to_le_bytes()),
        Value::I64(x) => out.extend(x.to_le_bytes()),
        Value::F64(x) => out.extend(x.to_le_bytes()),
    }
    Ok(())
}

/// Element tag, u64 count, elements (nested arrays recursively, as the reader expects).
fn put_array(out: &mut Vec<u8>, a: &ArrayValue, depth: usize) -> std::result::Result<(), String> {
    if depth > MAX_DEPTH {
        return Err(format!("arrays nested deeper than {MAX_DEPTH}"));
    }
    out.extend(array_tag(a).to_le_bytes());
    out.extend((a.len() as u64).to_le_bytes());
    match a {
        ArrayValue::U8(v) => out.extend(v),
        ArrayValue::I8(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
        ArrayValue::U16(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
        ArrayValue::I16(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
        ArrayValue::U32(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
        ArrayValue::I32(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
        ArrayValue::F32(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
        ArrayValue::Bool(v) => out.extend(v.iter().map(|&b| b as u8)),
        ArrayValue::String(v) => v.iter().for_each(|s| put_str(out, s)),
        ArrayValue::Array(v) => {
            for inner in v {
                put_array(out, inner, depth + 1)?;
            }
        }
        ArrayValue::U64(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
        ArrayValue::I64(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
        ArrayValue::F64(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
    }
    Ok(())
}

/// The alignment a metadata list declares: `general.alignment` (a u32 power of two) or 32.
pub fn alignment_of(metadata: &[(String, Value)]) -> Result<usize> {
    match metadata.iter().find(|(k, _)| k == "general.alignment") {
        None => Ok(DEFAULT_ALIGNMENT),
        Some((_, Value::U32(a))) if a.is_power_of_two() => Ok(*a as usize),
        Some((_, v)) => Err(Error::InvalidArgument(format!("general.alignment must be a u32 power of two, got {v:?}"))),
    }
}

/// Each tensor's (offset within the data section, nbytes).
pub type Layout = Vec<(usize, usize)>;

/// Header bytes (everything before the data section, padding included) and the [`Layout`]
/// for a file with this metadata and tensor directory.
pub fn header_bytes(metadata: &[(String, Value)], tensors: &[TensorSpec]) -> Result<(Vec<u8>, Layout)> {
    let align = alignment_of(metadata)?;
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend((tensors.len() as u64).to_le_bytes());
    out.extend((metadata.len() as u64).to_le_bytes());
    let mut keys = HashSet::with_capacity(metadata.len());
    for (k, v) in metadata {
        if !keys.insert(k.as_str()) {
            return Err(Error::InvalidArgument(format!("duplicate metadata key {k:?}")));
        }
        put_str(&mut out, k);
        out.extend(value_tag(v).to_le_bytes());
        put_value(&mut out, v).map_err(|e| Error::InvalidArgument(format!("metadata {k:?}: {e}")))?;
    }
    let mut names = HashSet::with_capacity(tensors.len());
    let mut layout = Vec::with_capacity(tensors.len());
    let mut offset = 0usize;
    for t in tensors {
        if !names.insert(t.name.as_str()) {
            return Err(Error::InvalidArgument(format!("duplicate tensor name {:?}", t.name)));
        }
        let nbytes = t.nbytes()?;
        layout.push((offset, nbytes));
        put_str(&mut out, &t.name);
        out.extend((t.dims.len() as u32).to_le_bytes());
        t.dims.iter().for_each(|&d| out.extend((d as u64).to_le_bytes()));
        out.extend(t.ty.id().to_le_bytes());
        out.extend((offset as u64).to_le_bytes());
        offset = offset
            .checked_add(nbytes)
            .and_then(|o| o.checked_next_multiple_of(align))
            .ok_or_else(|| Error::InvalidArgument("GGUF data section size overflows".into()))?;
    }
    out.resize(out.len().next_multiple_of(align), 0);
    Ok((out, layout))
}

fn io(e: std::io::Error) -> Error {
    Error::Io(format!("GGUF write: {e}"))
}

/// A streaming GGUF writer: [`GgufWriter::new`] writes the header, then
/// [`GgufWriter::write_tensor`] is called once per tensor in directory order, then
/// [`GgufWriter::finish`].
pub struct GgufWriter<W: Write> {
    out: W,
    tensors: Vec<TensorSpec>,
    layout: Layout,
    align: usize,
    next: usize,
}

impl<W: Write> GgufWriter<W> {
    /// Validate the metadata and directory and write the header (with its padding).
    pub fn new(mut out: W, metadata: &[(String, Value)], tensors: Vec<TensorSpec>) -> Result<GgufWriter<W>> {
        let align = alignment_of(metadata)?;
        let (header, layout) = header_bytes(metadata, &tensors)?;
        out.write_all(&header).map_err(io)?;
        Ok(GgufWriter { out, tensors, layout, align, next: 0 })
    }

    /// [`GgufWriter::new`] with every tensor's dimensions padded with 1s to [`MAX_DIMS`], as
    /// llama.cpp 1.2.0 (ggml 1.3.0) writes them; the reader drops the padding of a file whose tensors
    /// all have 4 dims.
    pub fn new_padded(out: W, metadata: &[(String, Value)], mut tensors: Vec<TensorSpec>) -> Result<GgufWriter<W>> {
        for t in &mut tensors {
            if t.dims.len() < MAX_DIMS {
                t.dims.resize(MAX_DIMS, 1);
            }
        }
        GgufWriter::new(out, metadata, tensors)
    }

    /// The next tensor still to be written, if any.
    pub fn next_tensor(&self) -> Option<&TensorSpec> {
        self.tensors.get(self.next)
    }

    /// Write the next tensor's bytes (exactly its `nbytes`), then zero padding to the alignment.
    pub fn write_tensor(&mut self, data: &[u8]) -> Result<()> {
        let t = self.tensors.get(self.next).ok_or_else(|| Error::InvalidArgument("GGUF write: every tensor is already written".into()))?;
        let (_, nbytes) = self.layout[self.next];
        if data.len() != nbytes {
            return Err(Error::InvalidArgument(format!("GGUF tensor {:?} ({} {:?}): {} bytes, expected {nbytes}", t.name, t.ty.name(), t.dims, data.len())));
        }
        self.out.write_all(data).map_err(io)?;
        let pad = nbytes.next_multiple_of(self.align) - nbytes;
        self.out.write_all(&vec![0u8; pad]).map_err(io)?;
        self.next += 1;
        Ok(())
    }

    /// Check that every tensor was written, flush, and return the sink.
    pub fn finish(mut self) -> Result<W> {
        if let Some(t) = self.tensors.get(self.next) {
            return Err(Error::InvalidArgument(format!("GGUF write: tensor {:?} and {} more not written", t.name, self.tensors.len() - self.next - 1)));
        }
        self.out.flush().map_err(io)?;
        Ok(self.out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::parse_header;

    fn md() -> Vec<(String, Value)> {
        vec![
            ("general.architecture".into(), Value::String("qwen3".into())),
            ("a.u8".into(), Value::U8(7)),
            ("a.i8".into(), Value::I8(-7)),
            ("a.u16".into(), Value::U16(700)),
            ("a.i16".into(), Value::I16(-700)),
            ("a.u32".into(), Value::U32(7_000_000)),
            ("a.i32".into(), Value::I32(-7)),
            ("a.f32".into(), Value::F32(f32::from_bits(0x7fc0_1234))), // NaN payload kept
            ("a.bool".into(), Value::Bool(true)),
            ("a.u64".into(), Value::U64(u64::MAX)),
            ("a.i64".into(), Value::I64(i64::MIN)),
            ("a.f64".into(), Value::F64(-0.0)),
            ("a.strs".into(), Value::Array(ArrayValue::String(vec!["x".into(), "".into(), "é".into()]))),
            ("a.nested".into(), Value::Array(ArrayValue::Array(vec![ArrayValue::I32(vec![1, -2]), ArrayValue::U8(vec![]), ArrayValue::Array(vec![ArrayValue::Bool(vec![false, true])])]))),
            ("a.empty".into(), Value::Array(ArrayValue::F64(vec![]))),
        ]
    }

    fn specs() -> Vec<TensorSpec> {
        vec![
            TensorSpec { name: "a".into(), ty: GgmlType::F32, dims: vec![3] },
            TensorSpec { name: "b".into(), ty: GgmlType::Q8_0, dims: vec![64, 2] },
            TensorSpec { name: "c".into(), ty: GgmlType::Q6_K, dims: vec![256, 1, 1] },
        ]
    }

    fn write(metadata: &[(String, Value)]) -> Vec<u8> {
        let mut w = GgufWriter::new(Vec::new(), metadata, specs()).unwrap();
        for (i, n) in [12usize, 136, 210].into_iter().enumerate() {
            w.write_tensor(&vec![i as u8 + 1; n]).unwrap();
        }
        w.finish().unwrap()
    }

    #[test]
    fn padded_headers_write_four_dims_and_read_back_canonical() {
        let mut w = GgufWriter::new_padded(Vec::new(), &md(), specs()).unwrap();
        for t in specs() {
            w.write_tensor(&vec![0u8; t.nbytes().unwrap()]).unwrap();
        }
        let file = w.finish().unwrap();
        let plain = write(&md());
        let h = parse_header(&file).unwrap();
        assert_eq!(h.tensors.iter().map(|t| t.dims.clone()).collect::<Vec<_>>(), [vec![3], vec![64, 2], vec![256]]);
        // each tensor info: u64 name length, name, u32 n_dims = 4, four u64 dims
        for (name, dims) in [("a", [3u64, 1, 1, 1]), ("b", [64, 2, 1, 1]), ("c", [256, 1, 1, 1])] {
            let mut info = (name.len() as u64).to_le_bytes().to_vec();
            info.extend(name.as_bytes());
            info.extend(4u32.to_le_bytes());
            dims.iter().for_each(|d| info.extend(d.to_le_bytes()));
            assert!(file.windows(info.len()).any(|w| w == info), "{name}");
        }
        // the data section keeps its size
        assert_eq!(file.len() - h.data_start, plain.len() - parse_header(&plain).unwrap().data_start);
    }

    #[test]
    fn round_trips_through_the_reader() {
        for align in [None, Some(1u32), Some(64)] {
            let mut m = md();
            if let Some(a) = align {
                m.push(("general.alignment".into(), Value::U32(a)));
            }
            let file = write(&m);
            let h = parse_header(&file).unwrap();
            let a = align.unwrap_or(32) as usize;
            assert_eq!((h.version, h.alignment), (3, a));
            // values and their type tags survive (NaN payload compared as bits)
            assert_eq!(h.metadata.len(), m.len());
            for ((k1, v1), (k2, v2)) in h.metadata.iter().zip(&m) {
                assert_eq!(k1, k2);
                assert_eq!(value_tag(v1), value_tag(v2), "{k1}");
                match (v1, v2) {
                    (Value::F32(x), Value::F32(y)) => assert_eq!(x.to_bits(), y.to_bits()),
                    _ => assert_eq!(v1, v2),
                }
            }
            let got: Vec<TensorSpec> = h.tensors.iter().map(|t| TensorSpec { name: t.name.clone(), ty: t.ty, dims: t.dims.clone() }).collect();
            // a file that wrote its real dims reads them back as written: "c" stays [256, 1, 1]
            assert_eq!(got, specs());
            assert_eq!(h.data_start % a, 0);
            for (i, t) in h.tensors.iter().enumerate() {
                assert_eq!(t.offset % a, 0);
                assert!(file[h.data_start + t.offset..][..t.nbytes].iter().all(|&b| b == i as u8 + 1));
            }
            // every tensor (the last included) is padded to the alignment
            assert_eq!((file.len() - h.data_start) % a, 0);
        }
    }

    #[test]
    fn mistakes_are_errors() {
        let m = md();
        let mut w = GgufWriter::new(Vec::new(), &m, specs()).unwrap();
        assert!(w.write_tensor(&[0; 11]).is_err()); // wrong size
        w.write_tensor(&[0; 12]).unwrap();
        assert!(GgufWriter::new(Vec::new(), &m, specs()).unwrap().finish().is_err()); // missing tensors
        let mut dup = m.clone();
        dup.push(("a.u8".into(), Value::U8(1)));
        assert!(GgufWriter::new(Vec::new(), &dup, specs()).is_err());
        let mut bad = specs();
        bad[2].name = "a".into();
        assert!(GgufWriter::new(Vec::new(), &m, bad).is_err());
        let bad = vec![TensorSpec { name: "q".into(), ty: GgmlType::Q4_K, dims: vec![100, 2] }];
        assert!(GgufWriter::new(Vec::new(), &m, bad).is_err());
        let bad = vec![TensorSpec { name: "q".into(), ty: GgmlType::F32, dims: vec![1; 5] }];
        assert!(GgufWriter::new(Vec::new(), &m, bad).is_err());
        let mut al = m.clone();
        al.push(("general.alignment".into(), Value::U32(48)));
        assert!(GgufWriter::new(Vec::new(), &al, specs()).is_err());
        let mut al = m;
        al.push(("general.alignment".into(), Value::U64(32))); // must be u32
        assert!(GgufWriter::new(Vec::new(), &al, specs()).is_err());
        let mut w = GgufWriter::new(Vec::new(), &[], vec![]).unwrap();
        assert!(w.write_tensor(&[]).is_err());
        let file = w.finish().unwrap();
        assert_eq!(parse_header(&file).unwrap().tensors.len(), 0);
    }
}
