//! Byte-exact (de)serialisation of a [`KvCache`]'s state for `rustmlx serve` slot save/restore
//! (`POST /slots/{id}?action=save|restore`) and the persistent `--cache-disk` prompt cache.
//!
//! The state is written as a stream of little-endian fields through a [`StateWriter`] that keeps
//! a running 64-bit checksum (appended by [`StateWriter::finish`] and verified by
//! [`StateReader::finish`]). Arrays are stored with their dtype, full shape and raw stored bits;
//! positional stores (attention K/V, MLA latents) are trimmed on disk to the cached length along
//! their row axis and padded back with zeros to their original capacity on load, so a restored
//! cache is a bit-identical replica of the saved one for every row attention can read.

use super::KvCache;
use crate::alloc::Storage;
use crate::array::Array;
use crate::{Device, Dtype, Error, Result};
use std::io::{Read, Write};
use std::sync::Arc;

/// Largest single array payload accepted on read (corrupt-length guard): 64 GiB.
const MAX_ARRAY_BYTES: u64 = 64 << 30;
/// Largest token / u32 list accepted on read.
const MAX_U32S: u64 = 1 << 28;
const NO_TRIM: u8 = u8::MAX;

/// Streaming 64-bit checksum (word-wise multiply-rotate mix; chunking-independent).
#[derive(Clone)]
pub(crate) struct StateHash {
    h: u64,
    tail: [u8; 8],
    nt: usize,
    total: u64,
}

impl StateHash {
    pub(crate) fn new() -> Self {
        StateHash { h: 0x9e37_79b9_7f4a_7c15, tail: [0; 8], nt: 0, total: 0 }
    }

    fn mix(&mut self, w: u64) {
        self.h = (self.h ^ w).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(29) ^ 0xff51_afd7_ed55_8ccd;
    }

    pub(crate) fn update(&mut self, mut b: &[u8]) {
        self.total = self.total.wrapping_add(b.len() as u64);
        while self.nt > 0 && !b.is_empty() {
            self.tail[self.nt] = b[0];
            self.nt += 1;
            b = &b[1..];
            if self.nt == 8 {
                self.mix(u64::from_le_bytes(self.tail));
                self.nt = 0;
            }
        }
        let (words, rest) = b.as_chunks::<8>();
        for w in words {
            self.mix(u64::from_le_bytes(*w));
        }
        for &x in rest {
            self.tail[self.nt] = x;
            self.nt += 1;
        }
    }

    pub(crate) fn digest(&self) -> u64 {
        let mut c = self.clone();
        let mut w = [0u8; 8];
        w[..c.nt].copy_from_slice(&c.tail[..c.nt]);
        c.mix(u64::from_le_bytes(w));
        c.mix(c.total);
        c.h
    }
}

fn io_err(what: &str, e: std::io::Error) -> Error {
    Error::Io(format!("{what}: {e}"))
}

fn dtype_code(dt: Dtype) -> u8 {
    match dt {
        Dtype::F32 => 0,
        Dtype::F16 => 1,
        Dtype::BF16 => 2,
        Dtype::U32 => 3,
    }
}

fn dtype_of(code: u8) -> Result<Dtype> {
    match code {
        0 => Ok(Dtype::F32),
        1 => Ok(Dtype::F16),
        2 => Ok(Dtype::BF16),
        3 => Ok(Dtype::U32),
        c => Err(Error::Format(format!("KV state: unknown dtype code {c}"))),
    }
}

/// Checksummed little-endian field writer.
pub(crate) struct StateWriter<W: Write> {
    w: W,
    hash: StateHash,
    written: u64,
}

impl<W: Write> StateWriter<W> {
    pub(crate) fn new(w: W) -> Self {
        StateWriter { w, hash: StateHash::new(), written: 0 }
    }

    pub(crate) fn bytes(&mut self, b: &[u8]) -> Result<()> {
        self.w.write_all(b).map_err(|e| io_err("write KV state", e))?;
        self.hash.update(b);
        self.written += b.len() as u64;
        Ok(())
    }

    pub(crate) fn u8(&mut self, v: u8) -> Result<()> {
        self.bytes(&[v])
    }

    pub(crate) fn u32(&mut self, v: u32) -> Result<()> {
        self.bytes(&v.to_le_bytes())
    }

    pub(crate) fn u64(&mut self, v: u64) -> Result<()> {
        self.bytes(&v.to_le_bytes())
    }

    pub(crate) fn usize(&mut self, v: usize) -> Result<()> {
        self.u64(v as u64)
    }

    pub(crate) fn str(&mut self, s: &str) -> Result<()> {
        self.usize(s.len())?;
        self.bytes(s.as_bytes())
    }

    pub(crate) fn u32s(&mut self, v: &[u32]) -> Result<()> {
        self.usize(v.len())?;
        let mut buf = Vec::with_capacity(v.len() * 4);
        for x in v {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        self.bytes(&buf)
    }

    /// One optional array: its dtype, full shape and stored bits; with `trim = Some((axis, n))`
    /// only rows `0..n` along `axis` are written (the rest reads back as zeros).
    pub(crate) fn array(&mut self, a: Option<&Array>, trim: Option<(usize, usize)>) -> Result<()> {
        let Some(a) = a else { return self.u8(0) };
        self.u8(1)?;
        self.u8(dtype_code(a.dtype()))?;
        let shape = a.shape().to_vec();
        self.u8(u8::try_from(shape.len()).map_err(|_| Error::Unsupported("KV state: array rank > 255".into()))?)?;
        for &d in &shape {
            self.usize(d)?;
        }
        let trim = trim.filter(|&(axis, n)| axis < shape.len() && n < shape[axis]);
        let part = match trim {
            Some((axis, n)) => {
                self.u8(u8::try_from(axis).map_err(|_| Error::Internal("trim axis".into()))?)?;
                self.usize(n)?;
                let ax = isize::try_from(axis).map_err(|_| Error::Internal("trim axis".into()))?;
                a.try_slice(ax, 0, n)?
            }
            None => {
                self.u8(NO_TRIM)?;
                self.usize(0)?;
                a.clone()
            }
        };
        let es = part.dtype().size();
        let nbytes = part.size() * es;
        self.usize(nbytes)?;
        if nbytes == 0 {
            return Ok(());
        }
        let c = part.try_contiguous()?;
        crate::eval(&[&c])?;
        let st = c.storage().ok_or_else(|| Error::Internal("KV state: evaluated array without storage".into()))?;
        let raw = st.buffer().to_vec::<u8>(c.offset() * es, nbytes)?;
        self.bytes(&raw)
    }

    /// Append the checksum and flush; returns the inner writer and the total bytes written.
    pub(crate) fn finish(mut self) -> Result<(W, u64)> {
        let d = self.hash.digest();
        self.w.write_all(&d.to_le_bytes()).map_err(|e| io_err("write KV state", e))?;
        self.w.flush().map_err(|e| io_err("flush KV state", e))?;
        Ok((self.w, self.written + 8))
    }
}

/// Checksummed reader of a [`StateWriter`] stream.
pub(crate) struct StateReader<R: Read> {
    r: R,
    hash: StateHash,
    read: u64,
}

impl<R: Read> StateReader<R> {
    pub(crate) fn new(r: R) -> Self {
        StateReader { r, hash: StateHash::new(), read: 0 }
    }

    pub(crate) fn fill(&mut self, buf: &mut [u8]) -> Result<()> {
        self.r.read_exact(buf).map_err(|e| io_err("read KV state (truncated file?)", e))?;
        self.hash.update(buf);
        self.read += buf.len() as u64;
        Ok(())
    }

    pub(crate) fn u8(&mut self) -> Result<u8> {
        let mut b = [0u8; 1];
        self.fill(&mut b)?;
        Ok(b[0])
    }

    pub(crate) fn u32(&mut self) -> Result<u32> {
        let mut b = [0u8; 4];
        self.fill(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    pub(crate) fn u64(&mut self) -> Result<u64> {
        let mut b = [0u8; 8];
        self.fill(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    pub(crate) fn usize(&mut self) -> Result<usize> {
        usize::try_from(self.u64()?).map_err(|_| Error::Format("KV state: length beyond usize".into()))
    }

    pub(crate) fn str(&mut self) -> Result<String> {
        let n = self.u64()?;
        if n > MAX_U32S {
            return Err(Error::Format(format!("KV state: string of {n} bytes")));
        }
        let mut b = vec![0u8; usize::try_from(n).map_err(|_| Error::Format("KV state: length".into()))?];
        self.fill(&mut b)?;
        String::from_utf8(b).map_err(|_| Error::Format("KV state: string is not UTF-8".into()))
    }

    pub(crate) fn u32s(&mut self) -> Result<Vec<u32>> {
        let n = self.u64()?;
        if n > MAX_U32S {
            return Err(Error::Format(format!("KV state: list of {n} u32 values")));
        }
        let n = usize::try_from(n).map_err(|_| Error::Format("KV state: length".into()))?;
        let mut b = vec![0u8; n * 4];
        self.fill(&mut b)?;
        Ok(b.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect())
    }

    /// An optional array written by [`StateWriter::array`], on `device`.
    pub(crate) fn array(&mut self, device: Device) -> Result<Option<Array>> {
        if self.u8()? == 0 {
            return Ok(None);
        }
        let dt = dtype_of(self.u8()?)?;
        let ndim = usize::from(self.u8()?);
        let mut shape = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            shape.push(self.usize()?);
        }
        let (axis, kept) = (self.u8()?, self.usize()?);
        let nbytes = self.u64()?;
        let es = dt.size();
        let full_elems = shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d)).ok_or_else(|| Error::Format("KV state: shape overflow".into()))?;
        let full_bytes = full_elems.checked_mul(es).ok_or_else(|| Error::Format("KV state: shape overflow".into()))?;
        if full_bytes as u64 > MAX_ARRAY_BYTES {
            return Err(Error::Format(format!("KV state: array of {full_bytes} bytes")));
        }
        let mut host = vec![0u8; full_bytes];
        if axis == NO_TRIM {
            if nbytes != full_bytes as u64 {
                return Err(Error::Format(format!("KV state: payload {nbytes} != {full_bytes} bytes of {shape:?}")));
            }
            self.fill(&mut host)?;
        } else {
            let axis = usize::from(axis);
            if axis >= ndim || kept > shape[axis] {
                return Err(Error::Format(format!("KV state: trim {axis}:{kept} outside {shape:?}")));
            }
            let outer: usize = shape[..axis].iter().product();
            let inner: usize = shape[axis + 1..].iter().product::<usize>() * es;
            let (saved_row, full_row) = (kept * inner, shape[axis] * inner);
            if nbytes != (outer * saved_row) as u64 {
                return Err(Error::Format(format!("KV state: trimmed payload {nbytes} bytes does not match {shape:?} @ {kept}")));
            }
            for o in 0..outer {
                let base = o * full_row;
                self.fill(&mut host[base..base + saved_row])?;
            }
        }
        let mut s = Storage::alloc(full_bytes.max(es))?;
        s.write(0, &host)?;
        Ok(Some(Array::from_storage(Arc::new(s), dt, &shape, 0, device)?))
    }

    /// Read and verify the trailing checksum; returns the bytes read (including it).
    pub(crate) fn finish(mut self) -> Result<u64> {
        let want = self.hash.digest();
        let mut b = [0u8; 8];
        self.r.read_exact(&mut b).map_err(|e| io_err("read KV state checksum (truncated file?)", e))?;
        if u64::from_le_bytes(b) != want {
            return Err(Error::Format("KV state checksum mismatch: the file is corrupt".into()));
        }
        Ok(self.read + 8)
    }
}

type OptArrays = Vec<Option<Array>>;

fn write_opts<W: Write>(w: &mut StateWriter<W>, v: &[Option<Array>], trim: Option<(usize, usize)>) -> Result<()> {
    w.usize(v.len())?;
    for a in v {
        w.array(a.as_ref(), trim)?;
    }
    Ok(())
}

fn read_opts<R: Read>(r: &mut StateReader<R>, n: usize, device: Device, what: &str) -> Result<OptArrays> {
    let got = r.usize()?;
    if got != n {
        return Err(Error::InvalidArgument(format!("KV state: {got} {what} entries, this model's cache has {n}")));
    }
    (0..n).map(|_| r.array(device)).collect()
}

impl KvCache {
    /// Serialise the cache state at its current length (every store and recurrent state; not
    /// the transient speculative captures). Full-history caches only.
    pub(crate) fn write_state<W: Write>(&self, w: &mut StateWriter<W>) -> Result<()> {
        if self.poisoned {
            return Err(Error::Unsupported("cannot save a poisoned KV cache".into()));
        }
        if self.config.window.is_some() {
            return Err(Error::Unsupported("saving a sliding-window (--kv-window) KV cache is not supported".into()));
        }
        if self.has_mm_positions() {
            return Err(Error::Unsupported("saving a KV cache that holds image tokens is not supported".into()));
        }
        crate::eval(&self.arrays())?;
        let len = self.len;
        let n = self.layers.len();
        w.usize(len)?;
        w.usize(n)?;
        let pos = Some((2usize, len));
        for l in &self.layers {
            match (len, l) {
                (1.., Some((k, v))) => {
                    w.u8(1)?;
                    w.array(Some(k), pos)?;
                    w.array(Some(v), pos)?;
                }
                _ => w.u8(0)?,
            }
        }
        for st in &self.linear {
            match st {
                Some(s) => {
                    w.u8(1)?;
                    w.array(Some(&s.conv), None)?;
                    w.array(Some(&s.s), None)?;
                }
                None => w.u8(0)?,
            }
        }
        let live = |v: &OptArrays| -> OptArrays { if len == 0 { vec![None; v.len()] } else { v.clone() } };
        write_opts(w, &live(&self.qwen4_idx_k), None)?;
        write_opts(w, &live(&self.qwen4_idx_pool), None)?;
        write_opts(w, &self.qwen4_ple_conv, None)?;
        w.u32s(&self.qwen4_prev_tokens)?;
        write_opts(w, &self.inkling2_conv, None)?;
        write_opts(w, &live(&self.mla_kv), pos)
    }

    /// Replace this (fresh, same-model) cache's state with one written by [`KvCache::write_state`].
    pub(crate) fn read_state<R: Read>(&mut self, r: &mut StateReader<R>, device: Device) -> Result<()> {
        let len = r.usize()?;
        let n = r.usize()?;
        if n != self.layers.len() {
            return Err(Error::InvalidArgument(format!("KV state has {n} layers, this model's cache has {}", self.layers.len())));
        }
        let mut layers = Vec::with_capacity(n);
        for _ in 0..n {
            layers.push(if r.u8()? == 1 {
                let k = r.array(device)?.ok_or_else(|| Error::Format("KV state: missing K".into()))?;
                let v = r.array(device)?.ok_or_else(|| Error::Format("KV state: missing V".into()))?;
                Some((k, v))
            } else {
                None
            });
        }
        let mut linear = Vec::with_capacity(n);
        for _ in 0..n {
            linear.push(if r.u8()? == 1 {
                let conv = r.array(device)?.ok_or_else(|| Error::Format("KV state: missing conv".into()))?;
                let s = r.array(device)?.ok_or_else(|| Error::Format("KV state: missing state".into()))?;
                Some(crate::linear::LinearState { conv, s })
            } else {
                None
            });
        }
        let idx_k = read_opts(r, n, device, "indexer")?;
        let idx_pool = read_opts(r, n, device, "indexer pool")?;
        let ple = read_opts(r, n, device, "PLE conv")?;
        let prev = r.u32s()?;
        let ink = read_opts(r, n, device, "shortconv")?;
        let mla = read_opts(r, n, device, "MLA")?;
        for (k, v) in layers.iter().flatten() {
            if k.ndim() != 4 || k.shape()[2] < len || v.shape()[2] < len {
                return Err(Error::Format("KV state: K/V store shorter than its length".into()));
            }
        }
        self.layers = layers;
        self.linear = linear;
        self.qwen4_idx_k = idx_k;
        self.qwen4_idx_pool = idx_pool;
        self.qwen4_ple_conv = ple;
        self.qwen4_prev_tokens = prev;
        self.inkling2_conv = ink;
        self.mla_kv = mla;
        self.qwen4_last_res_hc = None;
        self.spec_steps = None;
        self.capture_spec_steps = false;
        self.poisoned = false;
        self.len = len;
        self.mm_pos = Default::default();
        Ok(())
    }

    /// Deep-copy all evaluated stores and states into independent single-owner buffers so fault-sweep
    /// tests can prefill a long prefix once and still test in-place buffer donation (`donatable(2, 2)`).
    #[cfg(test)]
    pub(crate) fn deep_clone_for_tests(&self) -> Result<KvCache> {
        let cp_opt = |x: &Option<Array>| -> Result<Option<Array>> { x.as_ref().map(Array::try_copy).transpose() };
        let layers = self
            .layers
            .iter()
            .map(|l| match l {
                Some((k, v)) => Ok(Some((k.try_copy()?, v.try_copy()?))),
                None => Ok(None),
            })
            .collect::<Result<_>>()?;
        let linear = self
            .linear
            .iter()
            .map(|st| match st {
                Some(s) => Ok(Some(crate::linear::LinearState { conv: s.conv.try_copy()?, s: s.s.try_copy()? })),
                None => Ok(None),
            })
            .collect::<Result<_>>()?;
        let out = KvCache {
            config: self.config,
            layers,
            linear,
            qwen4_idx_k: self.qwen4_idx_k.iter().map(cp_opt).collect::<Result<_>>()?,
            qwen4_idx_pool: self.qwen4_idx_pool.iter().map(cp_opt).collect::<Result<_>>()?,
            qwen4_ple_conv: self.qwen4_ple_conv.iter().map(cp_opt).collect::<Result<_>>()?,
            qwen4_prev_tokens: self.qwen4_prev_tokens.clone(),
            inkling2_conv: self.inkling2_conv.iter().map(cp_opt).collect::<Result<_>>()?,
            mla_kv: self.mla_kv.iter().map(cp_opt).collect::<Result<_>>()?,
            qwen4_capture_res_hc: self.qwen4_capture_res_hc,
            qwen4_last_res_hc: cp_opt(&self.qwen4_last_res_hc)?,
            capture_spec_steps: false,
            spec_steps: None,
            len: self.len,
            reserve: self.reserve,
            mm_pos: self.mm_pos.clone(),
            poisoned: self.poisoned,
        };
        crate::eval(&out.arrays())?;
        Ok(out)
    }
}
