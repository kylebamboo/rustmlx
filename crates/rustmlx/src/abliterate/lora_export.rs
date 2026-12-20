//! Reversible rank-1 PEFT LoRA export for abliteration (`docs/FP_CONTRACT_ABLITERATE.md` Phase 2).
//!
//! For any residual-write projection `W [D, K]`, standard orthogonal projection
//! `W' = W - alpha * d (d^T W)` is identically a rank-1 LoRA with `B = -alpha * d [D, 1]`,
//! `A = d^T W [1, K]`, and `scale = 1.0`. Because `d^T W` uses `try_quantized_matmul_t` /
//! `try_gguf_matmul_t`, this works natively on dense, MLX-quantized, AND GGUF checkpoints
//! without mutating or dequantizing base weights.

use super::project::resolve_layer_dirs;
use super::{DirectionBundle, SteerLayers, inv};
use crate::lora::{LoraAdapter, LoraConfig, Module, Targets};
use crate::nn::{FeedForward, Linear, LlamaModel, Mixer};
use crate::{Array, BinaryOp, Dtype, Error, Result};
use std::collections::HashMap;

/// Configuration for [`to_rank1_lora`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rank1LoraConfig {
    /// Which layers in the bundle to adapt (`Best`, `Single`, `AllExtracted`, or `BroadcastBest`).
    pub target: SteerLayers,
    /// Ablation strength (`1.0` = full removal, `< 0.0` = refusal amplification, `0.0` = no-op).
    pub alpha: f32,
    /// Include attention `o_proj` (and hybrid linear-attention `out_proj`).
    pub include_attn_out: bool,
    /// Include dense MLP `down_proj` (and MoE `shared_expert.down_proj` when present).
    pub include_mlp_down: bool,
}

impl Rank1LoraConfig {
    /// Default reversible rank-1 LoRA config targeting `o_proj`/`out_proj` + `down_proj` across
    /// all `num_layers` using the bundle's best direction.
    pub fn default_for(num_layers: usize) -> Self {
        Self {
            target: SteerLayers::BroadcastBest { num_layers },
            alpha: 1.0,
            include_attn_out: true,
            include_mlp_down: true,
        }
    }
}

/// Compute `U^T [k, D] @ W [D, K] -> F32 [k, K]` for any [`Linear`] (dense, MLX-quantized, or GGUF),
/// accepting either 1-D `[D]` (rank-1) or 2-D `[D, k]` orthonormal basis.
fn dir_transpose_matmul(dir: &Array, lin: &Linear) -> Result<Array> {
    let d_rows = match dir.shape() {
        [d] => dir.try_reshape(&[1, *d])?,
        [_d, _k] => dir.try_t()?.try_contiguous()?,
        s => return Err(inv(format!("dir_transpose_matmul: invalid direction/basis shape {s:?}"))),
    };
    let out = match lin {
        Linear::Dense { w, .. } => {
            let w32 = if w.dtype() == Dtype::F32 { w.clone() } else { w.try_astype(Dtype::F32)? };
            d_rows.try_matmul(&w32)?
        }
        Linear::Quantized { wq, scales, biases, group, bits, .. } => {
            let dt = scales.dtype();
            let d_in = if dt == Dtype::F32 { d_rows } else { d_rows.try_astype(dt)? };
            let y = d_in.try_quantized_matmul_t(wq, scales, biases, *group, *bits)?;
            if y.dtype() == Dtype::F32 { y } else { y.try_astype(Dtype::F32)? }
        }
        Linear::Gguf { w, .. } => {
            let (qs, meta) = w.planes();
            d_rows.try_gguf_matmul_t(w.format(), qs, meta)?
        }
    };
    out.try_contiguous()
}

/// The architecture checks of [`to_rank1_lora`], with no forward and no bundle: `Unsupported`,
/// naming the architecture, where the export is refused, so a caller (the `abliterate --mode lora`
/// CLI) can refuse before probing or [`super::auto_select`] sweeps.
pub fn check_rank1_lora_supported(model: &LlamaModel) -> Result<()> {
    if let Some(arch) = model.adapter_unsupported_arch() {
        return Err(Error::Unsupported(format!(
            "to_rank1_lora is not supported on {arch} models (their forward refuses LoRA adapters, so the exported adapter could not be applied)"
        )));
    }
    if model.qwen4.is_some() || model.inkling2.is_some() || model.gemma4.is_some() || model.muse.is_some() {
        return Err(Error::Unsupported(
            "to_rank1_lora is not supported on Qwen4, Inkling 2, Gemma 4, or Muse models (post-sublayer norm / hyper-connection breaks direct residual-write projection)".into(),
        ));
    }
    Ok(())
}

/// Construct a reversible, PEFT-compatible rank-`k` (`k >= 1`) [`LoraAdapter`] implementing
/// `W + (-alpha * U)(U^T W) = W - alpha * U (U^T W)` on `model`.
///
/// **PEFT scale convention:** sets `r = k` and `lora_alpha = k as f64` (`use_rslora = false`),
/// so PEFT's internal scale `lora_alpha / r == 1.0`. The effective ablation strength is therefore
/// `alpha`, **not** `alpha / k`.
///
/// Works on dense, MLX-quantized, and GGUF checkpoints. Save with `adapter.save(dir)`,
/// attach at runtime via `--adapter dir`, or merge permanently into a dense checkpoint
/// via `LoraAdapter::merge_into` / `rustmlx lora-merge`.
pub fn to_rank1_lora(
    model: &LlamaModel,
    bundle: &DirectionBundle,
    cfg: &Rank1LoraConfig,
) -> Result<LoraAdapter> {
    if !cfg.alpha.is_finite() {
        return Err(inv(format!("to_rank1_lora alpha must be finite, got {}", cfg.alpha)));
    }
    if !cfg.include_attn_out && !cfg.include_mlp_down {
        return Err(inv("to_rank1_lora requires at least one of include_attn_out or include_mlp_down"));
    }
    check_rank1_lora_supported(model)?;
    if bundle.hidden_size != model.config.hidden_size {
        return Err(inv(format!(
            "DirectionBundle hidden_size {} != model hidden_size {}",
            bundle.hidden_size, model.config.hidden_size
        )));
    }

    let layer_dirs = resolve_layer_dirs(bundle, cfg.target, model.layers.len(), model.device)?;
    let rank = match layer_dirs.first().map(|(_, a)| a.shape()) {
        Some([_]) => 1usize,
        Some([_, k]) => *k,
        _ => return Err(inv("empty layer_dirs in to_rank1_lora")),
    };
    for &(l, ref arr) in &layer_dirs {
        let r_l = if arr.ndim() == 1 { 1 } else { arr.shape()[1] };
        if r_l != rank {
            return Err(inv(format!(
                "to_rank1_lora requires uniform subspace rank across targeted layers (layer {l} has rank {r_l} != {rank})"
            )));
        }
    }
    let dir_map: HashMap<usize, Array> = layer_dirs.iter().cloned().collect();
    let target_layers: Vec<usize> = layer_dirs.iter().map(|(l, _)| *l).collect();

    let mut target_names: Vec<String> = Vec::new();
    let has_attn = target_layers.iter().any(|&l| matches!(model.layers[l].mixer, Mixer::Attention(_)));
    let has_lin = target_layers.iter().any(|&l| matches!(model.layers[l].mixer, Mixer::Linear(_)));
    let has_dense_mlp = target_layers.iter().any(|&l| matches!(model.layers[l].mlp, FeedForward::Dense(_)));
    let has_shared_mlp = target_layers
        .iter()
        .any(|&l| matches!(&model.layers[l].mlp, FeedForward::Moe(m) if m.shared.is_some()));
    if cfg.include_attn_out {
        if has_attn {
            target_names.push("o_proj".into());
        }
        if has_lin {
            target_names.push("out_proj".into());
        }
    }
    if cfg.include_mlp_down {
        if has_dense_mlp {
            target_names.push("mlp.down_proj".into());
        }
        if has_shared_mlp {
            target_names.push("mlp.shared_expert.down_proj".into());
        }
    }
    if target_names.is_empty() {
        return Err(inv("no compatible residual-write modules found in targeted layers for rank-1 LoRA"));
    }

    let lora_cfg = LoraConfig {
        r: rank,
        alpha: rank as f64, // PEFT scale = alpha / r == 1.0, so effective strength is `cfg.alpha` (not `cfg.alpha / rank`).
        target_modules: Targets::Modules(target_names),
        layers_to_transform: Some(target_layers),
        ..Default::default()
    };
    let mut adapter = LoraAdapter::new(model, lora_cfg)?;

    let d = model.config.hidden_size;
    let neg_alpha = Array::scalar(-cfg.alpha, model.device)?;
    let mut params = Vec::new();
    for (i, layer) in model.layers.iter().enumerate() {
        let Some(dir) = dir_map.get(&i) else {
            continue;
        };
        let b_mat = dir.try_binary(&neg_alpha, BinaryOp::Mul)?.try_reshape(&[d, rank])?.try_contiguous()?;
        for m in Module::ALL {
            if adapter.get(i, m).is_none() {
                continue;
            }
            let lin = match (m, &layer.mixer, &layer.mlp) {
                (Module::O, Mixer::Attention(a), _) => &a.o,
                (Module::OutProj, Mixer::Linear(la), _) => {
                    if la.out_tiled.is_some() {
                        return Err(Error::Unsupported(format!(
                            "to_rank1_lora is not yet supported on quantised hybrid models with tiled linear-attention heads (layer {i})"
                        )));
                    }
                    &la.out
                }
                (Module::Down, _, FeedForward::Dense(mlp)) => &mlp.down,
                (Module::SharedDown, _, FeedForward::Moe(moe)) => {
                    &moe.shared.as_ref().ok_or_else(|| Error::Internal(format!("missing shared_expert at layer {i}")))?.mlp.down
                }
                _ => return Err(Error::Internal(format!("unexpected targeted module {m:?} at layer {i}"))),
            };
            let a_mat = dir_transpose_matmul(dir, lin)?;
            params.push(a_mat);
            params.push(b_mat.clone());
        }
    }
    let refs: Vec<&Array> = params.iter().collect();
    crate::eval(&refs)?;
    adapter.set_params(params)?;
    Ok(adapter)
}
