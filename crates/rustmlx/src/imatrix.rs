//! Importance matrices (imatrix) for GGUF quantisation: the files the reference imatrix tool
//! writes, read the way the reference quantiser's `--imatrix` reads them.
//!
//! An imatrix holds, for each weight matrix W that multiplies activations x (`y = W x`), the sum
//! over calibration tokens of `x_c^2` for each input column c (`in_sum2`), and how many token
//! rows were summed (`counts`, one per expert matrix; dense tensors have one). The quantiser's
//! per-column importance weight is the mean, `in_sum2[c] / count` (see [`Imatrix::quant_weights`]).
//!
//! Two file formats (docs/QUANTIZE.md, "imatrix"):
//! - **GGUF** (the default since GGUF reference b5500-ish): tensors `<name>.in_sum2` (F32,
//!   `[cols, n_mat]`), `<name>.counts` (F32, `[1, n_mat]`), optionally `<name>.in_sum` (Σx) and
//!   `<name>.stats`; keys `imatrix.datasets` (string array), `imatrix.chunk_count` and
//!   `imatrix.chunk_size` (u32).
//! - **Legacy `.dat`**: i32 entry count; per entry an i32 name length, the name, i32 `ncall`,
//!   i32 value count and that many f32 values (already `in_sum2 / count * ncall`); then,
//!   optionally, an i32 chunk count and an i32-length-prefixed dataset name.
//!
//! Mirrors `common/imatrix-loader.cpp` and `load_imatrix` in `tools/quantize/quantize.cpp`
//! (GGUF reference 1579b02), including which entries are skipped and which files are refused.

use crate::gguf::{ArrayValue, GgmlType, Value, parse_header};
use crate::{Error, Result};
use reference::ops::div;
use std::collections::BTreeMap;
use std::path::Path;

pub mod collect;
pub use collect::{CollectOptions, ImatrixCollector, collect_imatrix};

/// One imatrix entry (one weight matrix, or one stack of expert matrices).
#[derive(Clone, Debug, PartialEq)]
pub struct ImatrixEntry {
    /// Σ x² per input column, `counts.len()` matrices of `in_sum2.len() / counts.len()`
    /// columns each. In a legacy file these are the stored values (`Σx²/count·ncall`).
    pub in_sum2: Vec<f32>,
    /// Token rows accumulated per matrix (GGUF: the stored f32 rounded half away from zero;
    /// legacy: the single `ncall`).
    pub counts: Vec<i64>,
    /// Σ x per input column, when the file has it (GGUF `in_sum`).
    pub in_sum: Option<Vec<f32>>,
}

/// Which file format an [`Imatrix`] was read from.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ImatrixFormat {
    Gguf,
    Legacy,
}

/// A parsed importance matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct Imatrix {
    pub format: ImatrixFormat,
    /// Entries by weight name (GGUF tensor names, e.g. `blk.0.attn_q.weight`), sorted.
    pub entries: BTreeMap<String, ImatrixEntry>,
    /// Calibration datasets recorded in the file (GGUF `imatrix.datasets`, or the legacy
    /// trailing name).
    pub datasets: Vec<String>,
    /// Chunks the matrix was computed on (`imatrix.chunk_count`, or the legacy trailer; 0 if
    /// absent).
    pub chunk_count: i32,
    /// Tokens per chunk (`imatrix.chunk_size`; 0 for legacy files or if absent).
    pub chunk_size: u32,
}

fn fmt_err(m: impl std::fmt::Display) -> Error {
    Error::Format(format!("imatrix: {m}"))
}

impl Imatrix {
    /// Read an imatrix file (GGUF, or the legacy format if the file is not GGUF).
    pub fn open(path: impl AsRef<Path>) -> Result<Imatrix> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        Imatrix::from_bytes(&bytes)
    }

    /// Parse a file image: GGUF when it starts with the GGUF magic, else legacy (as
    /// the GGUF reference's loader falls back to the legacy reader when the GGUF reader fails).
    pub fn from_bytes(b: &[u8]) -> Result<Imatrix> {
        if b.starts_with(b"GGUF") { Imatrix::from_gguf(b) } else { Imatrix::from_legacy(b) }
    }

    fn from_gguf(file: &[u8]) -> Result<Imatrix> {
        let h = parse_header(file)?;
        if h.tensors.is_empty() {
            return Err(fmt_err("no data (no tensors)"));
        }
        let get = |k: &str| h.metadata.iter().find(|(key, _)| key == k).map(|(_, v)| v);
        let u32_key = |k: &str| -> Result<Option<u32>> {
            match get(k) {
                None => Ok(None),
                Some(Value::U32(v)) => Ok(Some(*v)),
                Some(v) => Err(fmt_err(format!("{k} must be a u32, got {}", v.type_name()))),
            }
        };
        let datasets = match get("imatrix.datasets") {
            Some(Value::Array(ArrayValue::String(s))) => s.clone(),
            _ => vec![],
        };
        // The reference quantiser refuses a GGUF imatrix without these three keys
        let has_metadata = get("imatrix.datasets").is_some() && get("imatrix.chunk_count").is_some() && get("imatrix.chunk_size").is_some();
        if !has_metadata {
            return Err(fmt_err("missing imatrix metadata (imatrix.datasets, imatrix.chunk_count, imatrix.chunk_size)"));
        }
        let chunk_count = u32_key("imatrix.chunk_count")?.unwrap_or(0) as i32;
        let chunk_size = u32_key("imatrix.chunk_size")?.unwrap_or(0);

        #[derive(Default)]
        struct Parts<'a> {
            in_sum: Option<&'a crate::gguf::TensorInfo>,
            in_sum2: Option<&'a crate::gguf::TensorInfo>,
            counts: Option<&'a crate::gguf::TensorInfo>,
        }
        let mut parts: BTreeMap<&str, Parts> = BTreeMap::new();
        for t in &h.tensors {
            // suffixes in the GGUF reference's order of tests; `.stats` and others are ignored
            if let Some(n) = t.name.strip_suffix(".in_sum") {
                parts.entry(n).or_default().in_sum = Some(t);
            } else if let Some(n) = t.name.strip_suffix(".in_sum2") {
                parts.entry(n).or_default().in_sum2 = Some(t);
            } else if let Some(n) = t.name.strip_suffix(".counts") {
                parts.entry(n).or_default().counts = Some(t);
            }
        }
        let f32s = |t: &crate::gguf::TensorInfo| -> Vec<f32> {
            let b = &file[h.data_start + t.offset..h.data_start + t.offset + t.nbytes];
            b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
        };
        let nel = |t: &crate::gguf::TensorInfo| -> Option<usize> {
            t.dims.iter().try_fold(1usize, |a, &d| a.checked_mul(d))
        };
        let mut entries = BTreeMap::new();
        for (name, p) in parts {
            let (Some(s2), Some(c)) = (p.in_sum2, p.counts) else {
                return Err(fmt_err(format!("mismatched sums and counts for {name:?}")));
            };
            if s2.ty != GgmlType::F32 || c.ty != GgmlType::F32 {
                return Err(fmt_err(format!("sums and counts for {name:?} must be F32")));
            }
            let (Some(n_s2), Some(n_c)) = (nel(s2), nel(c)) else {
                return Err(fmt_err(format!("dimension overflow for {name:?}")));
            };
            if p.in_sum.is_some_and(|s| nel(s) != Some(n_s2)) {
                return Err(fmt_err(format!("mismatched sums and counts for {name:?}")));
            }
            // The GGUF reference indexes sums by their ne0 (columns) x ne1 (matrices), one count per matrix
            let (cols, mats) = (s2.dims.first().copied().unwrap_or(0), s2.dims.get(1).copied().unwrap_or(1));
            if n_c != mats || cols == 0 || cols.checked_mul(mats) != Some(n_s2) {
                return Err(fmt_err(format!("mismatched sums and counts for {name:?}")));
            }
            let in_sum = p.in_sum.filter(|s| s.ty == GgmlType::F32).map(f32s);
            // std::lround: half away from zero, as f32::round
            let counts = f32s(c).iter().map(|&v| v.round() as i64).collect();
            entries.insert(name.to_string(), ImatrixEntry { in_sum2: f32s(s2), counts, in_sum });
        }
        Ok(Imatrix { format: ImatrixFormat::Gguf, entries, datasets, chunk_count, chunk_size })
    }

    fn from_legacy(b: &[u8]) -> Result<Imatrix> {
        struct Rd<'a> {
            b: &'a [u8],
            pos: usize,
        }
        impl<'a> Rd<'a> {
            fn bytes(&mut self, n: usize) -> Option<&'a [u8]> {
                let s = self.b.get(self.pos..self.pos.checked_add(n)?)?;
                self.pos += n;
                Some(s)
            }
            fn i32(&mut self) -> Option<i32> {
                self.bytes(4).map(|s| i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
            }
        }
        // a C string: cut at the first NUL
        fn cstr(s: &[u8]) -> &[u8] {
            s.split(|&c| c == 0).next().unwrap_or(&[])
        }
        let mut r = Rd { b, pos: 0 };
        let n_entries = r.i32().unwrap_or(0);
        if n_entries < 1 {
            return Err(fmt_err("not a GGUF file, and no data as a legacy imatrix"));
        }
        let mut entries = BTreeMap::new();
        for i in 0..n_entries {
            let name = r
                .i32()
                .and_then(|l| usize::try_from(l).ok())
                .and_then(|l| r.bytes(l))
                .ok_or_else(|| fmt_err(format!("failed reading name for entry {}", i + 1)))?;
            let name = String::from_utf8(cstr(name).to_vec()).map_err(|_| fmt_err(format!("entry {} name is not UTF-8", i + 1)))?;
            let ncall = r.i32().ok_or_else(|| fmt_err(format!("failed reading ncall for entry {i}")))?;
            let nval = r.i32().filter(|&n| n >= 1).ok_or_else(|| fmt_err(format!("failed reading number of values for entry {i}")))?;
            let vals = r.bytes(nval as usize * 4).ok_or_else(|| fmt_err(format!("failed reading data for entry {i}")))?;
            let in_sum2 = vals.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
            // a repeated name overwrites, as std::map's operator[] does
            entries.insert(name, ImatrixEntry { in_sum2, counts: vec![ncall as i64], in_sum: None });
        }
        // optional trailer: i32 chunk count, then an i32-length-prefixed dataset name; a short
        // read keeps the bytes it got (zero-filled), as std::istream::read does
        let (mut chunk_count, mut datasets) = (0i32, vec![]);
        if r.pos < b.len() {
            let got = (b.len() - r.pos).min(4);
            let mut c = [0u8; 4];
            c[..got].copy_from_slice(&b[r.pos..r.pos + got]);
            r.pos += got;
            chunk_count = i32::from_le_bytes(c);
            if got == 4
                && let Some(d) = r.i32().and_then(|l| usize::try_from(l).ok()).filter(|&l| l > 0).and_then(|l| r.bytes(l))
            {
                datasets.push(String::from_utf8_lossy(cstr(d)).into_owned());
            }
        }
        Ok(Imatrix { format: ImatrixFormat::Legacy, entries, datasets, chunk_count, chunk_size: 0 })
    }

    /// The per-column importance weights the reference quantiser passes to the quantiser
    /// (`quant_weights`), by weight name: for each matrix j of an entry, GGUF
    /// `in_sum2[j][c] / f32(counts[j])` (1 for every column when the count is not positive),
    /// legacy `values[c] / f32(ncall)` (the stored values when ncall is 0). Entries without
    /// counts or values are left out, as the reference quantiser skips them. All in f32, through
    /// `reference::ops::div`.
    pub fn quant_weights(&self) -> BTreeMap<String, Vec<f32>> {
        let mut out = BTreeMap::new();
        for (name, e) in &self.entries {
            let (nc, ns) = (e.counts.len(), e.in_sum2.len());
            if nc == 0 || ns == 0 || (self.format == ImatrixFormat::Gguf && !ns.is_multiple_of(nc)) {
                continue; // malformed entries are rejected when the file is read
            }
            let v = match self.format {
                ImatrixFormat::Gguf => {
                    let ne0 = ns / nc;
                    let mut v = vec![0.0f32; ns];
                    for (j, &c) in e.counts.iter().enumerate() {
                        let c = c as f32;
                        for i in 0..ne0 {
                            v[j * ne0 + i] = if c > 0.0 { div(e.in_sum2[j * ne0 + i], c) } else { 1.0 };
                        }
                    }
                    v
                }
                ImatrixFormat::Legacy => {
                    let ncall = e.counts[0];
                    if ncall > 0 { e.in_sum2.iter().map(|&s| div(s, ncall as f32)).collect() } else { e.in_sum2.clone() }
                }
            };
            out.insert(name.clone(), v);
        }
        out
    }

    /// Write this imatrix as a GGUF imatrix file image in the reference imatrix tool's layout: keys
    /// `general.type = "imatrix"`, `imatrix.datasets`, `imatrix.chunk_count`,
    /// `imatrix.chunk_size`; per entry (sorted by name) `<name>.in_sum2` (F32 `[cols, n_mat]`),
    /// `<name>.counts` (F32 `[1, n_mat]`) and, if present, `<name>.in_sum`. (The reference imatrix tool also
    /// writes `imatrix.stats_schema` and per-entry `.stats`, which the reference quantiser does not need.)
    pub fn to_gguf_bytes(&self) -> Result<Vec<u8>> {
        use crate::gguf_write::{GgufWriter, TensorSpec};
        let md = vec![
            ("general.type".to_string(), Value::String("imatrix".into())),
            ("imatrix.datasets".to_string(), Value::Array(ArrayValue::String(self.datasets.clone()))),
            ("imatrix.chunk_count".to_string(), Value::U32(self.chunk_count.max(0) as u32)),
            ("imatrix.chunk_size".to_string(), Value::U32(self.chunk_size)),
        ];
        let mut specs = vec![];
        let mut data: Vec<Vec<u8>> = vec![];
        let f32b = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        for (name, e) in &self.entries {
            let nmat = e.counts.len();
            if nmat == 0 || e.in_sum2.is_empty() || !e.in_sum2.len().is_multiple_of(nmat) {
                return Err(Error::InvalidArgument(format!("imatrix entry {name:?}: {} sums for {nmat} matrices", e.in_sum2.len())));
            }
            if e.in_sum2.iter().any(|v| !v.is_finite()) {
                return Err(Error::InvalidArgument(format!("imatrix entry {name:?}: non-finite in_sum2 value")));
            }
            let cols = e.in_sum2.len() / nmat;
            specs.push(TensorSpec { name: format!("{name}.in_sum2"), ty: GgmlType::F32, dims: vec![cols, nmat] });
            data.push(f32b(&e.in_sum2));
            specs.push(TensorSpec { name: format!("{name}.counts"), ty: GgmlType::F32, dims: vec![1, nmat] });
            data.push(f32b(&e.counts.iter().map(|&c| c as f32).collect::<Vec<_>>()));
            if let Some(s) = &e.in_sum {
                if s.len() != e.in_sum2.len() {
                    return Err(Error::InvalidArgument(format!("imatrix entry {name:?}: in_sum and in_sum2 lengths differ")));
                }
                if s.iter().any(|v| !v.is_finite()) {
                    return Err(Error::InvalidArgument(format!("imatrix entry {name:?}: non-finite in_sum value")));
                }
                specs.push(TensorSpec { name: format!("{name}.in_sum"), ty: GgmlType::F32, dims: vec![cols, nmat] });
                data.push(f32b(s));
            }
        }
        let mut w = GgufWriter::new(Vec::new(), &md, specs)?;
        for d in &data {
            w.write_tensor(d)?;
        }
        w.finish()
    }

    /// Write this imatrix in the GGUF reference's legacy `.dat` format (`save_imatrix_legacy`):
    /// i32 entry count; per entry i32 name length, name bytes, i32 `ncall`
    /// (`ceil(max_count / chunk_size)` when `format == Gguf` and `chunk_size > 0`, else
    /// `max_count`), i32 value count, f32 values (`(in_sum2 / count) * ncall` for GGUF entries,
    /// or `in_sum2` directly for `Legacy` entries); followed by i32 `chunk_count` and optional
    /// i32-length-prefixed first dataset name. Refuses multi-matrix (`counts.len() > 1`) entries,
    /// which legacy `.dat` cannot represent per expert.
    pub fn to_legacy_bytes(&self) -> Result<Vec<u8>> {
        if self.entries.is_empty() {
            return Err(Error::InvalidArgument("imatrix: cannot write an empty legacy .dat file".into()));
        }
        let n_entries = i32::try_from(self.entries.len()).map_err(|_| Error::InvalidArgument("imatrix: too many entries for legacy .dat".into()))?;
        let mut out = n_entries.to_le_bytes().to_vec();
        for (name, e) in &self.entries {
            if e.counts.len() != 1 || e.in_sum2.is_empty() {
                return Err(Error::Unsupported(format!(
                    "imatrix entry {name:?}: legacy .dat format supports single-matrix entries only (got {} matrices; write .gguf instead)",
                    e.counts.len()
                )));
            }
            if e.in_sum2.iter().any(|v| !v.is_finite()) {
                return Err(Error::InvalidArgument(format!("imatrix entry {name:?}: non-finite in_sum2 value")));
            }
            let nlen = i32::try_from(name.len()).map_err(|_| Error::InvalidArgument(format!("imatrix entry {name:?}: name too long")))?;
            let nval = i32::try_from(e.in_sum2.len()).map_err(|_| Error::InvalidArgument(format!("imatrix entry {name:?}: too many values")))?;
            let count = e.counts[0];
            let (ncall, vals): (i32, Vec<f32>) = match self.format {
                ImatrixFormat::Legacy => {
                    let nc = i32::try_from(count).map_err(|_| Error::InvalidArgument(format!("imatrix entry {name:?}: ncall overflow")))?;
                    (nc, e.in_sum2.clone())
                }
                ImatrixFormat::Gguf => {
                    let cs = i64::from(self.chunk_size.max(1));
                    let nc_i64 = if count > 0 { (count + cs - 1) / cs } else { 0 };
                    let nc = i32::try_from(nc_i64).map_err(|_| Error::InvalidArgument(format!("imatrix entry {name:?}: ncall overflow")))?;
                    let v = if count > 0 {
                        let cf = count as f32;
                        let nf = nc as f32;
                        e.in_sum2.iter().map(|&s| reference::ops::mul(div(s, cf), nf)).collect()
                    } else {
                        vec![0.0; e.in_sum2.len()]
                    };
                    (nc, v)
                }
            };
            out.extend(nlen.to_le_bytes());
            out.extend(name.as_bytes());
            out.extend(ncall.to_le_bytes());
            out.extend(nval.to_le_bytes());
            out.extend(vals.iter().flat_map(|x| x.to_le_bytes()));
        }
        out.extend(self.chunk_count.to_le_bytes());
        if let Some(d) = self.datasets.first() {
            let dlen = i32::try_from(d.len()).map_err(|_| Error::InvalidArgument("imatrix: dataset name too long".into()))?;
            out.extend(dlen.to_le_bytes());
            out.extend(d.as_bytes());
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn legacy(entries: &[(&str, i32, &[f32])], trailer: Option<(i32, &str)>) -> Vec<u8> {
        let mut b = (entries.len() as i32).to_le_bytes().to_vec();
        for (n, ncall, v) in entries {
            b.extend((n.len() as i32).to_le_bytes());
            b.extend(n.as_bytes());
            b.extend(ncall.to_le_bytes());
            b.extend((v.len() as i32).to_le_bytes());
            b.extend(v.iter().flat_map(|x| x.to_le_bytes()));
        }
        if let Some((c, d)) = trailer {
            b.extend(c.to_le_bytes());
            b.extend((d.len() as i32).to_le_bytes());
            b.extend(d.as_bytes());
        }
        b
    }

    #[test]
    fn legacy_round_trip_and_weights() {
        let b = legacy(&[("blk.0.attn_q.weight", 4, &[8.0, 2.0, 0.0]), ("blk.0.ffn_down.weight", 0, &[3.0, 5.0])], Some((7, "calib.txt")));
        let m = Imatrix::from_bytes(&b).unwrap();
        assert_eq!(m.format, ImatrixFormat::Legacy);
        assert_eq!((m.chunk_count, m.datasets.as_slice()), (7, ["calib.txt".to_string()].as_slice()));
        let w = m.quant_weights();
        assert_eq!(w["blk.0.attn_q.weight"], [2.0, 0.5, 0.0]);
        assert_eq!(w["blk.0.ffn_down.weight"], [3.0, 5.0], "ncall 0 keeps the stored values");
        // the trailer is optional
        let m = Imatrix::from_bytes(&legacy(&[("a", 1, &[1.0])], None)).unwrap();
        assert_eq!((m.chunk_count, m.datasets.len()), (0, 0));
    }

    #[test]
    fn legacy_errors() {
        assert!(Imatrix::from_bytes(&[]).is_err());
        assert!(Imatrix::from_bytes(&0i32.to_le_bytes()).is_err(), "no entries");
        let mut b = legacy(&[("a", 1, &[1.0, 2.0])], None);
        b.truncate(b.len() - 2);
        assert!(Imatrix::from_bytes(&b).is_err(), "truncated values");
        let b = legacy(&[("a", 1, &[])], None);
        assert!(Imatrix::from_bytes(&b).is_err(), "no values");
    }

    #[test]
    fn gguf_round_trip_and_weights() {
        let mut m = Imatrix { format: ImatrixFormat::Gguf, entries: BTreeMap::new(), datasets: vec!["c.txt".into()], chunk_count: 3, chunk_size: 512 };
        m.entries.insert("blk.0.attn_k.weight".into(), ImatrixEntry { in_sum2: vec![6.0, 3.0, 0.0, 9.0], counts: vec![3], in_sum: Some(vec![1.0, -1.0, 0.0, 2.0]) });
        // two expert matrices, the second never routed to
        m.entries.insert("blk.0.ffn_up_exps.weight".into(), ImatrixEntry { in_sum2: vec![4.0, 2.0, 7.0, 7.0], counts: vec![2, 0], in_sum: None });
        let b = m.to_gguf_bytes().unwrap();
        let r = Imatrix::from_bytes(&b).unwrap();
        assert_eq!(r, m);
        let w = r.quant_weights();
        assert_eq!(w["blk.0.attn_k.weight"], [2.0, 1.0, 0.0, 3.0]);
        assert_eq!(w["blk.0.ffn_up_exps.weight"], [2.0, 1.0, 1.0, 1.0], "a zero count gives weight 1");
    }

    #[test]
    fn gguf_requires_metadata_and_pairs() {
        let base = || Imatrix { format: ImatrixFormat::Gguf, entries: BTreeMap::new(), datasets: vec![], chunk_count: 1, chunk_size: 8 };
        let mut m = base();
        m.entries.insert("w".into(), ImatrixEntry { in_sum2: vec![1.0], counts: vec![1], in_sum: None });
        let ok = m.to_gguf_bytes().unwrap();
        assert!(Imatrix::from_bytes(&ok).is_ok());
        // an in_sum2 without counts
        use crate::gguf_write::{GgufWriter, TensorSpec};
        let md = vec![
            ("imatrix.datasets".to_string(), Value::Array(ArrayValue::String(vec![]))),
            ("imatrix.chunk_count".to_string(), Value::U32(1)),
            ("imatrix.chunk_size".to_string(), Value::U32(8)),
        ];
        let mut w = GgufWriter::new(Vec::new(), &md, vec![TensorSpec { name: "w.in_sum2".into(), ty: GgmlType::F32, dims: vec![1, 1] }]).unwrap();
        w.write_tensor(&1f32.to_le_bytes()).unwrap();
        let e = Imatrix::from_bytes(&w.finish().unwrap()).unwrap_err().to_string();
        assert!(e.contains("mismatched"), "{e}");
        // no metadata
        let mut w = GgufWriter::new(Vec::new(), &[], vec![TensorSpec { name: "w.in_sum2".into(), ty: GgmlType::F32, dims: vec![1, 1] }]).unwrap();
        w.write_tensor(&1f32.to_le_bytes()).unwrap();
        assert!(Imatrix::from_bytes(&w.finish().unwrap()).unwrap_err().to_string().contains("metadata"));
    }
}
