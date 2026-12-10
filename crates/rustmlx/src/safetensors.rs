//! safetensors files: zero-copy loading and saving.
//!
//! Loading maps the whole file privately (copy-on-write). If the data section starts on an
//! 8-byte boundary (files written with a padded header, as [`save`] and the reference
//! `safetensors` writer do), the page-aligned mapping is wrapped as one Metal buffer and
//! every tensor is an array over that shared storage at an element offset: zero-copy, only
//! the header is read and the OS pages weights in on use. Otherwise (MLX writes unpadded
//! headers, so its data section usually starts at an odd byte) the file is copied once into
//! page-aligned memory shifted so the data section is 8-byte aligned, and tensors share
//! that copy. A tensor whose position is still not a multiple of its element size, or
//! whose element range exceeds the kernels' 32-bit indexing, is copied on its own. The format is little-endian; so is every supported target (checked at
//! compile time).
//!
//! The header is validated strictly: known dtypes only, `data_offsets` within the data
//! section, sizes equal to `prod(shape) * dtype size`, no overlapping tensors, no unknown
//! fields. A tensor of a dtype rustmlx cannot compute with (e.g. I64) is listed but
//! [`SafeTensors::get`] refuses it.

#[cfg(not(target_endian = "little"))]
compile_error!("safetensors data is little-endian; big-endian targets would need byte swapping");

use crate::alloc::Storage;
use crate::json::{self, Json};
use crate::{Array, Device, Dtype, Error, Result};
use kernels::metal::HostMem;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

/// Largest header accepted (the format's reference implementation uses the same limit).
pub const MAX_HEADER_BYTES: usize = 100 * 1024 * 1024;

/// Largest element index the kernels address (`uint`).
const MAX_ELEMENT: usize = u32::MAX as usize;

/// One tensor's header entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    /// safetensors dtype name (`"BF16"`, `"U32"`, `"I64"`, ...).
    pub dtype: String,
    pub shape: Vec<usize>,
    /// Byte range within the data section.
    pub begin: usize,
    pub end: usize,
}

impl TensorInfo {
    /// The rustmlx dtype, if supported.
    pub fn rustmlx_dtype(&self) -> Option<Dtype> {
        dtype_from_name(&self.dtype)
    }
}

fn dtype_from_name(name: &str) -> Option<Dtype> {
    match name {
        "F32" => Some(Dtype::F32),
        "F16" => Some(Dtype::F16),
        "BF16" => Some(Dtype::BF16),
        "U32" => Some(Dtype::U32),
        _ => None,
    }
}

fn dtype_name(dt: Dtype) -> &'static str {
    match dt {
        Dtype::F32 => "F32",
        Dtype::F16 => "F16",
        Dtype::BF16 => "BF16",
        Dtype::U32 => "U32",
    }
}

/// Element size of every dtype the format defines.
fn format_dtype_size(name: &str) -> Option<usize> {
    Some(match name {
        "BOOL" | "U8" | "I8" | "F8_E5M2" | "F8_E4M3" => 1,
        "I16" | "U16" | "F16" | "BF16" => 2,
        "I32" | "U32" | "F32" => 4,
        "I64" | "U64" | "F64" => 8,
        _ => return None,
    })
}

/// An opened safetensors file.
pub struct SafeTensors {
    storage: Arc<Storage>,
    /// Position of the data section within `storage`, in bytes.
    data_start: usize,
    mapped: bool,
    tensors: Vec<TensorInfo>,
    by_name: HashMap<String, usize>,
    metadata: Vec<(String, String)>,
    device: Device,
}

fn bad(path: &Path, m: impl std::fmt::Display) -> Error {
    Error::Format(format!("{}: {m}", path.display()))
}

impl SafeTensors {
    /// Map `path` and parse its header. Arrays from [`SafeTensors::get`] are on `device`.
    pub fn open(path: impl AsRef<Path>, device: Device) -> Result<SafeTensors> {
        let path = path.as_ref();
        let file = std::fs::File::open(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        let (mem, file_len) = HostMem::map_file(&file).map_err(|e| match e {
            Error::InvalidArgument(m) => bad(path, m),
            e => e,
        })?;
        let bytes: &[u8] = &mem.as_slice::<u8>()[..file_len];
        let (data_start, tensors, metadata) = parse_header(bytes).map_err(|m| bad(path, m))?;
        let by_name = tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
        let mapped = data_start.is_multiple_of(8);
        let (storage, data_start) = if mapped {
            (Storage::from_host_mem(mem)?, data_start)
        } else {
            // one aligned copy: shift the image so the data section starts on 8 bytes
            let shift = (8 - data_start % 8) % 8;
            let mut copy = HostMem::zeroed(shift + file_len)?;
            copy.as_mut_slice::<u8>()[shift..shift + file_len].copy_from_slice(bytes);
            drop(mem);
            (Storage::from_host_mem(copy)?, shift + data_start)
        };
        Ok(SafeTensors { storage: Arc::new(storage), data_start, mapped, tensors, by_name, metadata, device })
    }

    /// `true` if tensors are views of the file mapping itself (zero-copy); `false` if the
    /// file was copied once into aligned memory (its data section was not 8-byte aligned).
    pub fn is_mapped(&self) -> bool {
        self.mapped
    }

    /// Header entries in file order.
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.iter().map(|t| t.name.as_str())
    }

    pub fn info(&self, name: &str) -> Option<&TensorInfo> {
        self.by_name.get(name).map(|&i| &self.tensors[i])
    }

    /// `__metadata__` (string to string), in file order.
    pub fn metadata(&self) -> &[(String, String)] {
        &self.metadata
    }

    /// The tensor as an array over the file's shared storage when its position is aligned
    /// to its element size (and within 32-bit element indexing), otherwise a copy of its
    /// bytes.
    pub fn get(&self, name: &str) -> Result<Array> {
        let t = self.info(name).ok_or_else(|| Error::InvalidArgument(format!("no tensor named {name:?}")))?;
        let dt = t.rustmlx_dtype().ok_or_else(|| Error::Unsupported(format!("tensor {name:?} has dtype {}", t.dtype)))?;
        let (abs, bytes) = (self.data_start + t.begin, t.end - t.begin);
        let size = dt.size();
        if abs.is_multiple_of(size) && (abs + bytes) / size <= MAX_ELEMENT {
            return Array::from_storage(self.storage.clone(), dt, &t.shape, abs / size, self.device);
        }
        // copy fallback
        let data: Vec<u8> = self.storage.buffer().to_vec(abs, bytes)?;
        let mut s = Storage::alloc(bytes)?;
        s.write(0, &data)?;
        Array::from_storage(Arc::new(s), dt, &t.shape, 0, self.device)
    }

    /// Whether [`SafeTensors::get`] shares the file's storage for `name` (no per-tensor
    /// copy). Zero-copy overall if also [`SafeTensors::is_mapped`].
    pub fn is_shared(&self, name: &str) -> bool {
        self.info(name).and_then(|t| t.rustmlx_dtype().map(|dt| (t, dt))).is_some_and(|(t, dt)| {
            let abs = self.data_start + t.begin;
            abs.is_multiple_of(dt.size()) && (abs + t.end - t.begin) / dt.size() <= MAX_ELEMENT
        })
    }
}

type Header = (usize, Vec<TensorInfo>, Vec<(String, String)>);

/// Parse and validate the header of a complete file image. Returns (data section start,
/// tensors in file order, metadata).
fn parse_header(file: &[u8]) -> std::result::Result<Header, String> {
    let n8: [u8; 8] = file.get(..8).and_then(|b| b.try_into().ok()).ok_or("file shorter than the 8-byte header length")?;
    let n = usize::try_from(u64::from_le_bytes(n8)).map_err(|_| "header length overflows")?;
    if n > MAX_HEADER_BYTES {
        return Err(format!("header of {n} bytes exceeds {MAX_HEADER_BYTES}"));
    }
    let data_start = 8usize.checked_add(n).filter(|&e| e <= file.len()).ok_or("header extends past the end of the file")?;
    let head = &file[8..data_start];
    if head.first() != Some(&b'{') {
        return Err("header does not start with `{`".into());
    }
    let j = json::parse_bytes(head).map_err(|e| format!("header: {e}"))?;
    let data_len = file.len() - data_start;
    let mut tensors = vec![];
    let mut metadata = vec![];
    for (name, v) in j.as_object().ok_or("header is not an object")? {
        if name == "__metadata__" {
            for (k, mv) in v.as_object().ok_or("__metadata__ is not an object")? {
                metadata.push((k.clone(), mv.as_str().ok_or_else(|| format!("__metadata__.{k} is not a string"))?.to_string()));
            }
            continue;
        }
        tensors.push(parse_entry(name, v, data_len)?);
    }
    // no two tensors may share bytes
    let mut spans: Vec<(usize, usize, &str)> = tensors.iter().filter(|t| t.end > t.begin).map(|t| (t.begin, t.end, t.name.as_str())).collect();
    spans.sort_unstable();
    for w in spans.windows(2) {
        if w[1].0 < w[0].1 {
            return Err(format!("tensors {:?} and {:?} overlap", w[0].2, w[1].2));
        }
    }
    Ok((data_start, tensors, metadata))
}

fn parse_entry(name: &str, v: &Json, data_len: usize) -> std::result::Result<TensorInfo, String> {
    let fields = v.as_object().ok_or_else(|| format!("{name}: entry is not an object"))?;
    if let Some((k, _)) = fields.iter().find(|(k, _)| !matches!(k.as_str(), "dtype" | "shape" | "data_offsets")) {
        return Err(format!("{name}: unknown field {k:?}"));
    }
    let dtype = v.get("dtype").and_then(Json::as_str).ok_or_else(|| format!("{name}: missing dtype"))?.to_string();
    let esize = format_dtype_size(&dtype).ok_or_else(|| format!("{name}: unknown dtype {dtype:?}"))?;
    let as_usize = |j: &Json| j.as_u64().and_then(|x| usize::try_from(x).ok());
    let shape: Vec<usize> = v
        .get("shape")
        .and_then(Json::as_array)
        .ok_or_else(|| format!("{name}: missing shape"))?
        .iter()
        .map(|d| as_usize(d).ok_or_else(|| format!("{name}: shape entries must be non-negative integers")))
        .collect::<std::result::Result<_, _>>()?;
    let offs = v.get("data_offsets").and_then(Json::as_array).ok_or_else(|| format!("{name}: missing data_offsets"))?;
    let [b, e] = offs else { return Err(format!("{name}: data_offsets must have two entries")) };
    let (begin, end) = (as_usize(b), as_usize(e));
    let (Some(begin), Some(end)) = (begin, end) else { return Err(format!("{name}: data_offsets must be non-negative integers")) };
    if begin > end || end > data_len {
        return Err(format!("{name}: data_offsets [{begin}, {end}) outside the data section of {data_len} bytes"));
    }
    let bytes = shape.iter().try_fold(esize, |a, &d| a.checked_mul(d)).ok_or_else(|| format!("{name}: size overflows"))?;
    if bytes != end - begin {
        return Err(format!("{name}: {dtype} {shape:?} is {bytes} bytes but data_offsets span {}", end - begin));
    }
    Ok(TensorInfo { name: name.to_string(), dtype, shape, begin, end })
}

/// Write `tensors` (F32, F16, BF16 or U32) and string `metadata` to `path` in safetensors
/// format: header padded with spaces to a multiple of 8 bytes, data in the given order.
pub fn save(path: impl AsRef<Path>, tensors: &[(&str, &Array)], metadata: &[(&str, &str)]) -> Result<()> {
    let path = path.as_ref();
    let mut header = vec![];
    if !metadata.is_empty() {
        let m = metadata.iter().map(|(k, v)| (k.to_string(), Json::String(v.to_string()))).collect();
        header.push(("__metadata__".to_string(), Json::Object(m)));
    }
    let mut data: Vec<u8> = vec![];
    for (name, a) in tensors {
        if *name == "__metadata__" {
            return Err(Error::InvalidArgument("tensor name __metadata__ is reserved".into()));
        }
        let begin = data.len();
        let bits = a.to_bits()?;
        match a.dtype().size() {
            4 => bits.iter().for_each(|b| data.extend_from_slice(&b.to_le_bytes())),
            _ => bits.iter().for_each(|&b| data.extend_from_slice(&(b as u16).to_le_bytes())),
        }
        let entry = vec![
            ("dtype".to_string(), Json::String(dtype_name(a.dtype()).into())),
            ("shape".to_string(), Json::Array(a.shape().iter().map(|&d| Json::from_u64(d as u64)).collect())),
            ("data_offsets".to_string(), Json::Array(vec![Json::from_u64(begin as u64), Json::from_u64(data.len() as u64)])),
        ];
        header.push((name.to_string(), Json::Object(entry)));
    }
    let mut h = Json::Object(header).to_json().into_bytes();
    // reject duplicate names (the reader would refuse the file)
    json::parse_bytes(&h).map_err(|e| Error::InvalidArgument(format!("tensor names: {e}")))?;
    h.resize(h.len().div_ceil(8) * 8, b' ');
    let mut out = Vec::with_capacity(8 + h.len() + data.len());
    out.extend_from_slice(&(h.len() as u64).to_le_bytes());
    out.extend_from_slice(&h);
    out.extend_from_slice(&data);
    std::fs::write(path, out).map_err(|e| Error::Io(format!("{}: {e}", path.display())))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(header: &str, data: &[u8]) -> Vec<u8> {
        let mut f = (header.len() as u64).to_le_bytes().to_vec();
        f.extend_from_slice(header.as_bytes());
        f.extend_from_slice(data);
        f
    }

    #[test]
    fn header_validation() {
        let ok = file(r#"{"__metadata__":{"format":"pt"},"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"I64","shape":[],"data_offsets":[8,16]}}"#, &[0; 16]);
        let (start, t, m) = parse_header(&ok).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!((start, t.len(), m), (ok.len() - 16, 2, vec![("format".to_string(), "pt".to_string())]));
        let bad = [
            r#"{"a":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}}"#,  // size mismatch
            r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[8,16]}}"#, // past the data
            r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[8,0]}}"#,
            r#"{"a":{"dtype":"Q4","shape":[2],"data_offsets":[0,8]}}"#,
            r#"{"a":{"dtype":"F32","shape":[2.0],"data_offsets":[0,8]}}"#,
            r#"{"a":{"dtype":"F32","shape":[-2],"data_offsets":[0,8]}}"#,
            r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8],"x":1}}"#,
            r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0]}}"#,
            r#"{"a":{"dtype":"F16","shape":[2],"data_offsets":[0,4]},"b":{"dtype":"F16","shape":[2],"data_offsets":[2,6]}}"#, // overlap
            r#"{"__metadata__":{"k":1}}"#,
            r#"[]"#,
            r#"{"a":{"dtype":"F32","shape":[18446744073709551615,2],"data_offsets":[0,8]}}"#,
        ];
        for h in bad {
            assert!(parse_header(&file(h, &[0; 8])).is_err(), "accepted {h}");
        }
        let mut long = file("{}", &[]);
        long[..8].copy_from_slice(&1000u64.to_le_bytes());
        assert!(parse_header(&long).is_err(), "header past EOF");
        assert!(parse_header(&[1, 2, 3]).is_err());
        // trailing spaces (padding) in the header are fine
        assert!(parse_header(&file("{}      ", &[])).is_ok());
    }
}
