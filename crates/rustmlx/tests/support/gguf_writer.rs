//! A test-side GGUF writer (shared by the GGUF test crates).
#![allow(dead_code)]

use rustmlx::gguf::GgmlType;

#[derive(Clone)]
pub enum Md {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    /// element type id, elements (all of that type)
    Arr(u32, Vec<Md>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Md {
    fn ty(&self) -> u32 {
        match self {
            Md::U8(_) => 0,
            Md::I8(_) => 1,
            Md::U16(_) => 2,
            Md::I16(_) => 3,
            Md::U32(_) => 4,
            Md::I32(_) => 5,
            Md::F32(_) => 6,
            Md::Bool(_) => 7,
            Md::Str(_) => 8,
            Md::Arr(..) => 9,
            Md::U64(_) => 10,
            Md::I64(_) => 11,
            Md::F64(_) => 12,
        }
    }

    fn payload(&self, out: &mut Vec<u8>) {
        match self {
            Md::U8(x) => out.push(*x),
            Md::I8(x) => out.extend(x.to_le_bytes()),
            Md::U16(x) => out.extend(x.to_le_bytes()),
            Md::I16(x) => out.extend(x.to_le_bytes()),
            Md::U32(x) => out.extend(x.to_le_bytes()),
            Md::I32(x) => out.extend(x.to_le_bytes()),
            Md::F32(x) => out.extend(x.to_le_bytes()),
            Md::Bool(x) => out.push(*x as u8),
            Md::Str(s) => put_str(out, s),
            Md::Arr(t, items) => {
                out.extend(t.to_le_bytes());
                out.extend((items.len() as u64).to_le_bytes());
                items.iter().for_each(|i| i.payload(out));
            }
            Md::U64(x) => out.extend(x.to_le_bytes()),
            Md::I64(x) => out.extend(x.to_le_bytes()),
            Md::F64(x) => out.extend(x.to_le_bytes()),
        }
    }
}

pub fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

pub fn strs(v: &[&str]) -> Md {
    Md::Arr(8, v.iter().map(|s| Md::Str(s.to_string())).collect())
}

pub struct T {
    pub name: String,
    pub ty: GgmlType,
    /// ggml order (innermost first)
    pub dims: Vec<u64>,
    pub data: Vec<u8>,
}

/// A GGUF file: header, padding to `align`, tensors each at a multiple of `align` (no
/// padding after the last one).
pub fn build(kvs: &[(&str, Md)], tensors: &[T], align: usize) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend((tensors.len() as u64).to_le_bytes());
    out.extend((kvs.len() as u64).to_le_bytes());
    for (k, v) in kvs {
        put_str(&mut out, k);
        out.extend(v.ty().to_le_bytes());
        v.payload(&mut out);
    }
    let mut offset = 0usize;
    let mut offsets = vec![];
    for t in tensors {
        offset = offset.next_multiple_of(align);
        offsets.push(offset);
        put_str(&mut out, &t.name);
        out.extend((t.dims.len() as u32).to_le_bytes());
        t.dims.iter().for_each(|d| out.extend(d.to_le_bytes()));
        out.extend(t.ty.id().to_le_bytes());
        out.extend((offset as u64).to_le_bytes());
        offset += t.data.len();
    }
    if !tensors.is_empty() {
        out.resize(out.len().next_multiple_of(align), 0);
    }
    let data_start = out.len();
    for (t, &o) in tensors.iter().zip(&offsets) {
        out.resize(data_start + o, 0);
        out.extend(&t.data);
    }
    out
}

#[path = "tmp_path.rs"]
mod tmp_path;
pub use tmp_path::TmpPath;

/// A scratch file path, deleted when the guard drops.
pub fn tmp(name: &str) -> TmpPath {
    TmpPath::new("rustmlx-gguf", name)
}

/// [`build`] for a file whose data section is mostly a hole: every tensor sits `base` bytes (a multiple of `align`)
/// further into the data section. Returns the header (padded to the data section) and each tensor's
/// `(offset from the start of the data section, bytes)`; write them into a file with `set_len` and seeks (a sparse file).
pub fn build_sparse(kvs: &[(&str, Md)], tensors: &[T], align: usize, base: usize) -> (Vec<u8>, Vec<(usize, Vec<u8>)>) {
    let shifted: Vec<T> = tensors.iter().map(|t| T { name: t.name.clone(), ty: t.ty, dims: t.dims.clone(), data: Vec::new() }).collect();
    // header sizes do not depend on the data: build the header with empty tensors, then patch each offset
    let mut offsets = vec![];
    let mut off = base;
    for t in tensors {
        off = off.next_multiple_of(align);
        offsets.push(off);
        off += t.data.len();
    }
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend((tensors.len() as u64).to_le_bytes());
    out.extend((kvs.len() as u64).to_le_bytes());
    for (k, v) in kvs {
        put_str(&mut out, k);
        out.extend(v.ty().to_le_bytes());
        v.payload(&mut out);
    }
    for (t, &o) in shifted.iter().zip(&offsets) {
        put_str(&mut out, &t.name);
        out.extend((t.dims.len() as u32).to_le_bytes());
        t.dims.iter().for_each(|d| out.extend(d.to_le_bytes()));
        out.extend(t.ty.id().to_le_bytes());
        out.extend((o as u64).to_le_bytes());
    }
    out.resize(out.len().next_multiple_of(align), 0);
    (out, tensors.iter().zip(offsets).map(|(t, o)| (o, t.data.clone())).collect())
}
