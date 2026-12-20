//! The F32 per-tensor scale tensors that travel with NVFP4 weights: `<base>.scale` (the weight's
//! second-level scale; a scalar, one value per output row, or one per expert) and `<base>.input_scale`
//! (the activation scale of W4A4 inference; it cancels without activation quantisation, which rustmlx
//! does not do, so it is not read). The weight scale is required (the reference refuses an NVFP4 tensor without one) and is baked into
//! the repacked planes ([`crate::GgufWeight::from_blocks_scaled`]).

use super::{Gguf, GgmlType};
use crate::{Error, Result};

fn base(weight: &str) -> Option<&str> {
    weight.strip_suffix(".weight")
}

impl Gguf {
    /// Whether `name` is the `.scale` / `.input_scale` tensor of an NVFP4 weight present in the file (a loader
    /// that consumes the weight's scale through [`Gguf::tensor_scale`] skips it).
    pub(crate) fn is_nvfp4_scale_of(&self, name: &str) -> bool {
        let Some(b) = name.strip_suffix(".input_scale").or_else(|| name.strip_suffix(".scale")) else { return false };
        self.info(&format!("{b}.weight")).is_some_and(|t| t.ty == GgmlType::NVFP4)
    }

    /// The weight scale of the NVFP4 tensor `weight` (`rows` rows over `lead` leading-axis slices). Errors on a file
    /// without one (the reference refuses such a tensor too: the file needs re-converting), on a scale tensor that is
    /// not F32 and on one whose length is not 1, `rows` or `lead`.
    pub(crate) fn tensor_scale(&self, weight: &str, rows: usize, lead: usize) -> Result<Vec<f32>> {
        let name = format!("{}.scale", base(weight).unwrap_or(weight));
        let Some(t) = self.info(&name) else {
            return Err(Error::Unsupported(format!("GGUF tensor {weight:?} is NVFP4 and needs its weight scale tensor {name:?}, which the file lacks (re-convert the model)")));
        };
        let n: usize = t.dims.iter().product();
        if t.ty != GgmlType::F32 || !(n == 1 || n == rows || n == lead) {
            return Err(Error::Unsupported(format!("GGUF scale tensor {name:?} ({} x {n}) for {weight:?} of {rows} rows in {lead} slices", t.ty.name())));
        }
        let raw = self.raw_bytes(&name)?;
        Ok(raw.as_chunks::<4>().0.iter().map(|&w| f32::from_le_bytes(w)).collect())
    }

    /// `Unsupported` when `weight` is NVFP4: the caller rebuilds its rows from raw bytes and cannot apply the tensor
    /// scale (other formats are untouched, whatever sibling `.scale` tensor they have).
    pub(crate) fn refuse_tensor_scale(&self, weight: &str) -> Result<()> {
        match self.info(weight) {
            Some(t) if t.ty == GgmlType::NVFP4 => Err(Error::Unsupported(format!("GGUF tensor {weight:?} is NVFP4: this loader cannot apply its weight scale tensor"))),
            _ => Ok(()),
        }
    }
}
