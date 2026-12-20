//! Tensor loading shared by the hybrid-decoder GGUF loaders (GLM-5 and Kimi-Linear): dense tensors
//! cast to the activation dtype and detached from the mapped file, quantised ones kept as GGUF
//! weights, with the same refusal for types the kernels do not run.

use super::{Gguf, SUPPORTED_QUANT};
use crate::moe::Experts;
use crate::nn::{Linear, RmsNorm};
use crate::{Array, Dtype, Error, GgufFormat, Result};

/// Loads the tensors of one file for activations of dtype `act` and norms with epsilon `eps`.
pub(super) struct TensorLoader<'a> {
    pub(super) gguf: &'a Gguf,
    pub(super) act: Dtype,
    pub(super) eps: f32,
}

impl TensorLoader<'_> {
    /// An evaluated copy that owns its memory (not a view of the mapped file).
    pub(super) fn detach(a: Array) -> Result<Array> {
        let cp = a.try_copy()?;
        crate::eval(&[&cp])?;
        Ok(cp)
    }

    fn format(&self, name: &str) -> Result<GgufFormat> {
        let info = self.gguf.need(name)?;
        GgufFormat::from_ggml_type(info.ty.id()).ok_or_else(|| {
            Error::Unsupported(format!("GGUF tensor {name:?} is {}: supported quantised types are {SUPPORTED_QUANT}", info.ty.name()))
        })
    }

    /// A dense tensor in the activation dtype.
    pub(super) fn dense(&self, name: &str) -> Result<Array> {
        let w = self.gguf.array(name)?;
        Self::detach(if w.dtype() != self.act { w.try_astype(self.act)? } else { w })
    }

    pub(super) fn linear(&self, name: &str) -> Result<Linear> {
        let info = self.gguf.need(name)?;
        if info.ty.dtype().is_none() {
            return Ok(Linear::Gguf { w: self.gguf.gguf_weight(name, self.format(name)?, &info.shape())?, bias: None });
        }
        Ok(Linear::Dense { w: self.dense(name)?, bias: None })
    }

    pub(super) fn norm(&self, name: &str) -> Result<RmsNorm> {
        let w = self.gguf.array(name)?;
        let w = if w.dtype() != self.act && w.dtype() != Dtype::F32 { w.try_astype(self.act)? } else { w };
        Ok(RmsNorm { weight: Self::detach(w)?, eps: self.eps, zc_raw: None })
    }

    pub(super) fn f32(&self, name: &str) -> Result<Array> {
        let a = self.gguf.array(name)?;
        Self::detach(if a.dtype() != Dtype::F32 { a.try_astype(Dtype::F32)? } else { a })
    }

    /// A 3-D weight as a dense array (quantised ones dequantised).
    pub(super) fn dense_3d(&self, name: &str) -> Result<Array> {
        let info = self.gguf.need(name)?;
        if info.ty.dtype().is_none() {
            return self.gguf.gguf_weight(name, self.format(name)?, &info.shape())?.try_dequantize(self.act);
        }
        self.dense(name)
    }

    pub(super) fn experts(&self, name: &str) -> Result<Experts> {
        let info = self.gguf.need(name)?;
        if info.ty.dtype().is_none() {
            return Ok(Experts::Gguf { w: self.gguf.gguf_weight(name, self.format(name)?, &info.shape())? });
        }
        Ok(Experts::Dense { w: self.dense(name)? })
    }
}
