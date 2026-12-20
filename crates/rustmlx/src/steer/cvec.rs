//! llama.cpp GGUF control vectors (`--control-vector`, `--control-vector-scaled`,
//! `--control-vector-layer-range`): per-layer directions added to the residual stream.
//!
//! A control vector file holds F32/F16 tensors `direction.N` (`[D]`, `N >= 1`); `direction.N`
//! is added to the output of 0-based block `N`, as in the reference. Several files are summed
//! with their scales; `layer_range` (inclusive) keeps only blocks `A..=B`. The result is one
//! [`ResidualSteer`] of `AddDirection` hooks for [`crate::nn::LlamaModel::steer`].

use super::{PositionTarget, ResidualSteer};
use crate::gguf::Gguf;
use crate::nn::LlamaModel;
use crate::{Array, BinaryOp, Dtype, Error, Result};
use std::collections::BTreeMap;
use std::path::Path;

/// Load and sum the control vectors `files` (`(path, scale)`) for `model`; `None` when no
/// direction survives the layer range.
pub fn load_control_vectors(files: &[(String, f32)], layer_range: Option<(usize, usize)>, model: &LlamaModel) -> Result<Option<ResidualSteer>> {
    let c = &model.config;
    let n_layers = model.steerable_layers()?;
    let mut sums: BTreeMap<usize, Array> = BTreeMap::new();
    for (path, scale) in files {
        if !scale.is_finite() {
            return Err(Error::InvalidArgument(format!("control vector {path}: scale must be finite")));
        }
        let g = Gguf::open(Path::new(path), model.device)?;
        let ctx = |m: String| Error::Format(format!("{path}: {m}"));
        for t in g.tensors() {
            let Some(n) = t.name.strip_prefix("direction.") else { continue };
            let layer: usize = n.parse().map_err(|_| ctx(format!("bad tensor name {:?}", t.name)))?;
            if layer == 0 || layer >= n_layers {
                return Err(ctx(format!("{:?}: layer out of range 1..{n_layers}", t.name)));
            }
            if layer_range.is_some_and(|(a, b)| layer < a || layer > b) {
                continue;
            }
            let dir = g.array(&t.name)?.try_astype(Dtype::F32)?.try_reshape(&[c.hidden_size])?;
            let scaled = dir.try_binary(&Array::scalar(*scale, model.device)?, BinaryOp::Mul)?;
            let acc = match sums.remove(&layer) {
                Some(prev) => prev.try_binary(&scaled, BinaryOp::Add)?,
                None => scaled,
            };
            sums.insert(layer, acc);
        }
    }
    if sums.is_empty() {
        return Ok(None);
    }
    let dirs: Vec<Array> = sums.values().map(Array::try_contiguous).collect::<Result<_>>()?;
    crate::eval(&dirs.iter().collect::<Vec<_>>())?;
    let hooks = sums
        .keys()
        .zip(dirs)
        .map(|(&layer, dir)| ResidualSteer::add_direction(layer, PositionTarget::All, dir, 1.0))
        .collect::<Result<Vec<_>>>()?;
    ResidualSteer::multi(hooks).map(Some)
}
