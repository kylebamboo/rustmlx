//! Permanent dense weight projection and atomic Hugging Face safetensors export
//! (`docs/FP_CONTRACT_ABLITERATE.md` Phase 2).

use super::moe::{ExpertSelection, project_experts_left, score_moe_experts, select_experts};
use super::{DirectionBundle, SteerLayers, inv};
use crate::finetune::{precheck_merged_export, save_safetensors_merged};
use crate::moe::Experts;
use crate::nn::{FeedForward, Linear, LlamaModel, Mixer};
use crate::steer::{validate_basis_host, validate_dir_host};
use crate::{Array, BinaryOp, CompareOp, Dtype, Error, Result};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Minimum column/row norm threshold below which norm-preserving rescaling is skipped
/// to prevent division by zero or amplification of numerical noise.
pub const NORM_PRESERVE_EPS: f32 = 1e-12;

/// Permanent weight-projection formula.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ProjectionMode {
    /// Standard orthogonal projection: `W' = W - alpha * d (d^T W)`.
    Standard,
    /// Norm-preserving orthogonalization: rescales each projected column (or row for
    /// `embed_tokens`) back to its original `l2` norm so downstream RMSNorm gain stays intact.
    #[default]
    NormPreserving,
}

/// Configuration for [`excise_model`] and [`excise_and_export`].
#[derive(Clone, Debug, PartialEq)]
pub struct ExciseConfig {
    /// Which layers in the bundle to project (supports `Best`, `Single`, `AllExtracted`,
    /// or `BroadcastBest { num_layers }`).
    pub target: SteerLayers,
    /// Standard vs norm-preserving column rescaling.
    pub mode: ProjectionMode,
    /// Projection strength (default `1.0`; `0.0` is an exact no-op).
    pub alpha: f32,
    /// Project attention `o_proj` (and hybrid linear-attention `out_proj`).
    pub include_attn_out: bool,
    /// Project MLP `down_proj` (and MoE `shared_expert.down_proj` when present).
    pub include_mlp_down: bool,
    /// Also right-project `embed_tokens` using the best direction in the bundle.
    /// Note: on `tie_word_embeddings` models (`lm_head == None`), this also updates the tied output head.
    pub include_embed: bool,
    /// Also project biases on targeted `Linear` layers when present.
    pub project_bias: bool,
    /// Selective projection policy for packed MoE `experts.down_proj` (`[E, D, I]`).
    pub moe_experts: ExpertSelection,
}

impl ExciseConfig {
    /// Sensible default for dense Llama / Qwen / Gemma / Qwen3.5-hybrid models:
    /// norm-preserving broadcast across all `num_layers` on `o_proj`/`out_proj` + `down_proj`.
    pub fn dense_default(num_layers: usize) -> Self {
        Self {
            target: SteerLayers::BroadcastBest { num_layers },
            mode: ProjectionMode::NormPreserving,
            alpha: 1.0,
            include_attn_out: true,
            include_mlp_down: true,
            include_embed: false,
            project_bias: true,
            moe_experts: ExpertSelection::None,
        }
    }

    /// Sensible default for MoE models: projects `o_proj`/`out_proj`, `shared_expert.down_proj`,
    /// and the top-`top_k_experts` routed experts per sparse layer ranked by refusal alignment.
    pub fn moe_default(num_layers: usize, top_k_experts: usize) -> Self {
        Self {
            moe_experts: ExpertSelection::TopKByAlignment(top_k_experts),
            ..Self::dense_default(num_layers)
        }
    }
}

/// Summary of tensors modified by [`excise_model`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExciseReport {
    pub layers_modified: Vec<usize>,
    pub matrices_modified: usize,
    pub biases_modified: usize,
    pub experts_modified: usize,
    pub embed_modified: bool,
}

fn as_basis_2d(dir: &Array, d: usize, device: crate::Device, label: &str) -> Result<Array> {
    if dir.dtype() != Dtype::F32 || dir.device() != device {
        return Err(inv(format!("{label}: direction/basis must be F32 on {device:?}, got {:?} on {:?}", dir.dtype(), dir.device())));
    }
    match dir.shape() {
        [d2] if *d2 == d => dir.try_reshape(&[d, 1]),
        [d2, k] if *d2 == d && *k >= 1 => Ok(dir.clone()),
        s => Err(inv(format!("{label}: expected [{d}] or [{d}, k>=1], got {s:?}"))),
    }
}

/// Left-project unit direction `[D]` or orthonormal basis `[D, k]` out of residual-write weight `w [D, K]`:
/// `W' = W - alpha * U (U^T W)`, with optional column-wise `l2` norm preservation.
/// Executes in `f32` with one final `R_dt` cast back to `w.dtype()`.
pub fn project_weight_left(w: &Array, dir: &Array, alpha: f32, mode: ProjectionMode) -> Result<Array> {
    if !alpha.is_finite() {
        return Err(inv(format!("project_weight_left alpha must be finite, got {alpha}")));
    }
    if !w.dtype().is_float() || w.ndim() != 2 {
        return Err(inv(format!("project_weight_left expects 2-D float weight, got {:?} {:?}", w.dtype(), w.shape())));
    }
    let d = w.shape()[0];
    let basis = as_basis_2d(dir, d, w.device(), "project_weight_left")?;
    if alpha == 0.0 {
        return Ok(w.clone());
    }
    let dt = w.dtype();
    let w32 = if dt == Dtype::F32 { w.clone() } else { w.try_astype(Dtype::F32)? };
    let proj = basis.try_t()?.try_matmul(&w32)?; // [k, K]
    let scaled = if alpha == 1.0 {
        proj
    } else {
        proj.try_binary(&Array::scalar(alpha, w.device())?, BinaryOp::Mul)?
    };
    let delta = basis.try_matmul(&scaled)?; // [D, K]
    let w_perp = w32.try_binary(&delta, BinaryOp::Sub)?;
    let out32 = match mode {
        ProjectionMode::Standard => w_perp,
        ProjectionMode::NormPreserving => rescale_norms(&w32, &w_perp, 0)?,
    };
    let out = if dt == Dtype::F32 { out32 } else { out32.try_astype(dt)? };
    out.try_contiguous()
}

/// Right-project unit direction `[D]` or orthonormal basis `[D, k]` out of embedding weight `w [V, D]`:
/// `E' = E - alpha * (E U) U^T`, with optional row-wise `l2` norm preservation.
pub fn project_weight_right(w: &Array, dir: &Array, alpha: f32, mode: ProjectionMode) -> Result<Array> {
    if !alpha.is_finite() {
        return Err(inv(format!("project_weight_right alpha must be finite, got {alpha}")));
    }
    if !w.dtype().is_float() || w.ndim() != 2 {
        return Err(inv(format!("project_weight_right expects 2-D float weight, got {:?} {:?}", w.dtype(), w.shape())));
    }
    let d = w.shape()[1];
    let basis = as_basis_2d(dir, d, w.device(), "project_weight_right")?;
    if alpha == 0.0 {
        return Ok(w.clone());
    }
    let dt = w.dtype();
    let w32 = if dt == Dtype::F32 { w.clone() } else { w.try_astype(Dtype::F32)? };
    let proj = w32.try_matmul(&basis)?; // [V, k]
    let scaled = if alpha == 1.0 {
        proj
    } else {
        proj.try_binary(&Array::scalar(alpha, w.device())?, BinaryOp::Mul)?
    };
    let delta = scaled.try_matmul(&basis.try_t()?)?; // [V, D]
    let w_perp = w32.try_binary(&delta, BinaryOp::Sub)?;
    let out32 = match mode {
        ProjectionMode::Standard => w_perp,
        ProjectionMode::NormPreserving => rescale_norms(&w32, &w_perp, -1)?,
    };
    let out = if dt == Dtype::F32 { out32 } else { out32.try_astype(dt)? };
    out.try_contiguous()
}

/// Orthogonalize a 1-D bias `b [D]` against unit direction `[D]` or orthonormal basis `[D, k]`:
/// `b' = b - alpha * (b U) U^T`.
pub fn project_bias(bias: &Array, dir: &Array, alpha: f32) -> Result<Array> {
    if !alpha.is_finite() {
        return Err(inv(format!("project_bias alpha must be finite, got {alpha}")));
    }
    if !bias.dtype().is_float() || bias.ndim() != 1 {
        return Err(inv(format!("project_bias expects 1-D float bias, got {:?} {:?}", bias.dtype(), bias.shape())));
    }
    let d = bias.shape()[0];
    let basis = as_basis_2d(dir, d, bias.device(), "project_bias")?;
    if alpha == 0.0 {
        return Ok(bias.clone());
    }
    let dt = bias.dtype();
    let b32 = if dt == Dtype::F32 { bias.clone() } else { bias.try_astype(Dtype::F32)? };
    let bd = b32.try_reshape(&[1, d])?.try_matmul(&basis)?; // [1, k]
    let b_scaled = if alpha == 1.0 {
        bd
    } else {
        bd.try_binary(&Array::scalar(alpha, bias.device())?, BinaryOp::Mul)?
    };
    let delta = b_scaled.try_matmul(&basis.try_t()?)?.try_reshape(&[d])?;
    let out32 = b32.try_binary(&delta, BinaryOp::Sub)?;
    let out = if dt == Dtype::F32 { out32 } else { out32.try_astype(dt)? };
    out.try_contiguous()
}

fn rescale_norms(w_orig: &Array, w_perp: &Array, axis: isize) -> Result<Array> {
    let dev = w_orig.device();
    let norm_orig = w_orig.try_binary(w_orig, BinaryOp::Mul)?.try_sum_axes(&[axis], true)?.try_sqrt()?;
    let norm_new = w_perp.try_binary(w_perp, BinaryOp::Mul)?.try_sum_axes(&[axis], true)?.try_sqrt()?;
    let eps = Array::scalar(NORM_PRESERVE_EPS, dev)?;
    let one = Array::scalar(1.0, dev)?;
    let safe = norm_new.try_compare(&eps, CompareOp::Gt)?;
    let denom = Array::try_where(&safe, &norm_new, &one)?;
    let ratio = norm_orig.try_binary(&denom, BinaryOp::Div)?;
    let scale = Array::try_where(&safe, &ratio, &one)?;
    w_perp.try_binary(&scale, BinaryOp::Mul)
}

/// Resolve `(layer, basis_array)` pairs for `target`, validating each uploaded direction/basis on host.
pub(crate) fn resolve_layer_dirs(
    bundle: &DirectionBundle,
    target: SteerLayers,
    num_layers: usize,
    device: crate::Device,
) -> Result<Vec<(usize, Array)>> {
    let upload = |fit: &super::DirectionFit| -> Result<Array> {
        let arr = DirectionBundle::basis_array(fit, device)?;
        if fit.rank == 1 {
            validate_dir_host(&arr, true)?;
        } else {
            validate_basis_host(&arr)?;
        }
        Ok(arr)
    };
    let out = match target {
        SteerLayers::Best => {
            let best = bundle.best_layer().ok_or_else(|| inv("DirectionBundle is empty"))?;
            vec![(best.layer, upload(&best.fit)?)]
        }
        SteerLayers::Single(l) => {
            let ld = bundle.get(l).ok_or_else(|| inv(format!("layer {l} not present in DirectionBundle")))?;
            vec![(ld.layer, upload(&ld.fit)?)]
        }
        SteerLayers::AllExtracted => {
            if bundle.layers.is_empty() {
                return Err(inv("DirectionBundle is empty"));
            }
            let mut pairs = Vec::with_capacity(bundle.layers.len());
            for ld in &bundle.layers {
                pairs.push((ld.layer, upload(&ld.fit)?));
            }
            pairs
        }
        SteerLayers::BroadcastBest { num_layers: n } => {
            if n == 0 || n > num_layers {
                return Err(inv(format!("BroadcastBest num_layers={n} invalid for model with {num_layers} layers")));
            }
            let best = bundle.best_layer().ok_or_else(|| inv("DirectionBundle is empty"))?;
            let arr = upload(&best.fit)?;
            (0..n).map(|l| (l, arr.clone())).collect()
        }
        SteerLayers::Window { start, end } => {
            if start >= end || end > num_layers {
                return Err(inv(format!("Window {start}..{end} invalid for model with {num_layers} layers")));
            }
            let best = bundle.best_layer().ok_or_else(|| inv("DirectionBundle is empty"))?;
            let arr = upload(&best.fit)?;
            (start..end).map(|l| (l, arr.clone())).collect()
        }
    };
    for &(l, _) in &out {
        if l >= num_layers {
            return Err(inv(format!("target layer {l} out of range for model with {num_layers} layers")));
        }
    }
    Ok(out)
}

struct LinearPatch {
    w: Array,
    bias: Option<Array>,
}

fn plan_dense_left(lin: &Linear, dir: &Array, cfg: &ExciseConfig, name: &str) -> Result<LinearPatch> {
    let Linear::Dense { w, bias } = lin else {
        return Err(Error::Unsupported(format!(
            "excise_model requires dense float weights on {name} (use --mode lora for quantized models)"
        )));
    };
    let nw = project_weight_left(w, dir, cfg.alpha, cfg.mode)?;
    let nb = match (bias, cfg.project_bias) {
        (Some(b), true) => Some(project_bias(b, dir, cfg.alpha)?),
        _ => None,
    };
    Ok(LinearPatch { w: nw, bias: nb })
}

fn apply_linear_patch(lin: &mut Linear, patch: LinearPatch) -> Result<()> {
    let Linear::Dense { w, bias } = lin else {
        return Err(Error::Internal("LinearPatch applied to non-dense Linear".into()));
    };
    *w = patch.w;
    if let (Some(dst_b), Some(new_b)) = (bias, patch.bias) {
        *dst_b = new_b;
    }
    Ok(())
}

/// Permanently project refusal directions out of dense weights of `model` in place using an
/// atomic plan-then-commit pass. On error, `model` is left completely unchanged.
pub fn excise_model(model: &mut LlamaModel, bundle: &DirectionBundle, cfg: &ExciseConfig) -> Result<ExciseReport> {
    excise_model_with_routing(model, bundle, cfg, None)
}

/// The model / architecture checks of [`excise_model`] for `cfg`'s edit kinds (attention / MLP /
/// embedding / MoE experts), with no forward and no bundle: `Unsupported`, naming the
/// architecture, where the edit is refused, so a caller (the `abliterate --mode excise` CLI) can
/// refuse before probing or [`super::auto_select`] sweeps.
pub fn check_excise_supported(model: &LlamaModel, cfg: &ExciseConfig) -> Result<()> {
    let has_moe_sel = !matches!(cfg.moe_experts, ExpertSelection::None);
    if model.adapter.is_some() {
        return Err(Error::Unsupported("detach or merge model.adapter before running excise_model".into()));
    }
    if model.nemotron_h.is_some() {
        return Err(Error::Unsupported(format!("excise_model is not supported on {} models (their decoder blocks are not in `model.layers`)", model.nh_label())));
    }
    if model.is_f32_residual() {
        return Err(Error::Unsupported("excise_model is not supported on --f32-residual models".into()));
    }
    if model.deepseek2.is_some() || model.glm5.is_some() {
        return Err(Error::Unsupported(format!(
            "excise_model is not supported on DeepSeek2 / Kimi K2 / GLM-4.7 or {} models (their decoder blocks are not in `model.layers`)",
            model.hybrid_arch_label()
        )));
    }
    if model.gpt_oss.is_some() && has_moe_sel {
        return Err(Error::Unsupported(
            "excise_model moe_experts is not supported on gpt-oss models (the per-expert down_proj biases would keep writing along the direction)".into(),
        ));
    }
    if model.nanbeige.is_some() {
        return Err(Error::Unsupported("excise_model is not supported on looped Nanbeige models (one weight set serves several logical layers)".into()));
    }
    if model.qwen4.is_some() || model.inkling2.is_some() {
        return Err(Error::Unsupported(
            "excise_model is not supported on Qwen4 or Inkling 2 models (hyper-connection / looped residual)".into(),
        ));
    }
    // the embedding write does not pass through a post-sublayer norm, so embed-only edits stay valid
    if (model.gemma4.is_some() || model.muse.is_some()) && (cfg.include_attn_out || cfg.include_mlp_down || has_moe_sel) {
        return Err(Error::Unsupported(
            "excise_model attention / MLP / MoE edits are not supported on Gemma 4 or Muse models (the post-sublayer norm gain breaks direct residual-write projection)".into(),
        ));
    }
    Ok(())
}

/// Like [`excise_model`], additionally supplying optional per-layer contrastive MoE routing-mass
/// deltas (from [`super::probe_moe_routing`]) to weight expert selection.
pub fn excise_model_with_routing(
    model: &mut LlamaModel,
    bundle: &DirectionBundle,
    cfg: &ExciseConfig,
    routing_deltas: Option<&HashMap<usize, Vec<f64>>>,
) -> Result<ExciseReport> {
    if !cfg.alpha.is_finite() {
        return Err(inv(format!("excise_model alpha must be finite, got {}", cfg.alpha)));
    }
    let has_moe_sel = !matches!(cfg.moe_experts, ExpertSelection::None);
    if !cfg.include_attn_out && !cfg.include_mlp_down && !cfg.include_embed && !has_moe_sel {
        return Err(inv(
            "excise_model requires at least one of include_attn_out, include_mlp_down, include_embed, or moe_experts",
        ));
    }
    check_excise_supported(model, cfg)?;
    if bundle.hidden_size != model.config.hidden_size {
        return Err(inv(format!(
            "DirectionBundle hidden_size {} != model hidden_size {}",
            bundle.hidden_size, model.config.hidden_size
        )));
    }

    let layer_dirs = resolve_layer_dirs(bundle, cfg.target, model.layers.len(), model.device)?;

    let embed_patch = if cfg.include_embed {
        let best = bundle.best_layer().ok_or_else(|| inv("DirectionBundle is empty"))?;
        let arr = DirectionBundle::basis_array(&best.fit, model.device)?;
        if best.fit.rank == 1 {
            validate_dir_host(&arr, true)?;
        } else {
            validate_basis_host(&arr)?;
        }
        let Linear::Dense { w, .. } = &model.embed.0 else {
            return Err(Error::Unsupported("excise_model --include-embed requires dense embed_tokens".into()));
        };
        Some(project_weight_right(w, &arr, cfg.alpha, cfg.mode)?)
    } else {
        None
    };

    struct BlockPlan {
        layer: usize,
        attn_out: Option<LinearPatch>,
        mlp_down: Option<LinearPatch>,
        moe_down: Option<(Array, usize)>,
    }

    let mut plans = Vec::with_capacity(layer_dirs.len());
    for &(layer, ref dir) in &layer_dirs {
        let blk = &model.layers[layer];
        let attn_out = if cfg.include_attn_out {
            match &blk.mixer {
                Mixer::Attention(a) => Some(plan_dense_left(&a.o, dir, cfg, &format!("layers.{layer}.self_attn.o_proj"))?),
                Mixer::Linear(la) => Some(plan_dense_left(&la.out, dir, cfg, &format!("layers.{layer}.linear_attn.out_proj"))?),
            }
        } else {
            None
        };
        let mlp_down = if cfg.include_mlp_down {
            match &blk.mlp {
                FeedForward::Dense(m) => Some(plan_dense_left(&m.down, dir, cfg, &format!("layers.{layer}.mlp.down_proj"))?),
                FeedForward::Moe(moe) => match &moe.shared {
                    Some(se) => Some(plan_dense_left(&se.mlp.down, dir, cfg, &format!("layers.{layer}.mlp.shared_expert.down_proj"))?),
                    None => None,
                },
            }
        } else {
            None
        };
        let moe_down = if has_moe_sel {
            if let FeedForward::Moe(moe) = &blk.mlp {
                let Experts::Dense { w } = &moe.down else {
                    return Err(Error::Unsupported(format!(
                        "excise_model moe_experts requires dense float weights on layers.{layer}.mlp.experts.down_proj"
                    )));
                };
                let e_count = moe.down.num_experts();
                let mask = match &cfg.moe_experts {
                    ExpertSelection::All | ExpertSelection::Explicit(_) => select_experts(&[], &cfg.moe_experts, e_count)?,
                    _ => {
                        let rd = routing_deltas.and_then(|m| m.get(&layer)).map(Vec::as_slice);
                        let scores = score_moe_experts(&moe.down, dir, rd)?;
                        select_experts(&scores, &cfg.moe_experts, e_count)?
                    }
                };
                let selected_count = mask.iter().filter(|&&b| b).count();
                if selected_count > 0 {
                    let nw = project_experts_left(w, dir, &mask, cfg.alpha, cfg.mode)?;
                    Some((nw, selected_count))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        plans.push(BlockPlan { layer, attn_out, mlp_down, moe_down });
    }

    // Evaluate every planned tensor before mutating `model` (atomic plan-then-commit).
    let mut roots: Vec<&Array> = Vec::new();
    if let Some(ep) = &embed_patch {
        roots.push(ep);
    }
    for p in &plans {
        if let Some(a) = &p.attn_out {
            roots.push(&a.w);
            if let Some(b) = &a.bias {
                roots.push(b);
            }
        }
        if let Some(m) = &p.mlp_down {
            roots.push(&m.w);
            if let Some(b) = &m.bias {
                roots.push(b);
            }
        }
        if let Some((mw, _)) = &p.moe_down {
            roots.push(mw);
        }
    }
    if !roots.is_empty() {
        crate::eval(&roots)?;
    }

    let mut layers_modified = Vec::with_capacity(plans.len());
    let mut matrices_modified = 0usize;
    let mut biases_modified = 0usize;
    let mut experts_modified = 0usize;
    let embed_modified = if let Some(ep) = embed_patch {
        if let Linear::Dense { w, .. } = &mut model.embed.0 {
            *w = ep;
        }
        matrices_modified += 1;
        true
    } else {
        false
    };

    for p in plans {
        let mut touched = false;
        let blk = &mut model.layers[p.layer];
        if let Some(ap) = p.attn_out {
            biases_modified += usize::from(ap.bias.is_some());
            matrices_modified += 1;
            touched = true;
            match &mut blk.mixer {
                Mixer::Attention(a) => apply_linear_patch(&mut a.o, ap)?,
                Mixer::Linear(la) => apply_linear_patch(&mut la.out, ap)?,
            }
        }
        if let Some(mp) = p.mlp_down {
            biases_modified += usize::from(mp.bias.is_some());
            matrices_modified += 1;
            touched = true;
            match &mut blk.mlp {
                FeedForward::Dense(m) => apply_linear_patch(&mut m.down, mp)?,
                FeedForward::Moe(moe) => {
                    if let Some(se) = &mut moe.shared {
                        apply_linear_patch(&mut se.mlp.down, mp)?;
                    }
                }
            }
        }
        if let Some((mw, cnt)) = p.moe_down {
            experts_modified += cnt;
            matrices_modified += 1;
            touched = true;
            if let FeedForward::Moe(moe) = &mut blk.mlp
                && let Experts::Dense { w } = &mut moe.down
            {
                *w = mw;
            }
        }
        if touched {
            layers_modified.push(p.layer);
        }
    }

    Ok(ExciseReport { layers_modified, matrices_modified, biases_modified, experts_modified, embed_modified })
}

/// Permanently excise refusal directions from `model` and export a standalone Hugging Face
/// safetensors checkpoint to `out_dir` (copying metadata files from `src_dir` when given)
/// alongside `abliterate_meta.json`.
pub fn excise_and_export(
    model: &mut LlamaModel,
    bundle: &DirectionBundle,
    cfg: &ExciseConfig,
    src_dir: Option<&Path>,
    out_dir: impl AsRef<Path>,
) -> Result<(ExciseReport, Vec<PathBuf>)> {
    excise_and_export_with_routing(model, bundle, cfg, None, src_dir, out_dir)
}

/// Every model-side refusal of [`excise_and_export`] for `cfg`, `src_dir` and `out_dir`, with no
/// bundle and no forward: [`check_excise_supported`] (architecture and edit kinds) plus the
/// merged-checkpoint export precheck (dense float weights only, so quantised / GGUF bases and
/// Llama 4 are refused; `src_dir` readable; `out_dir` writable). The `abliterate --mode excise`
/// CLI calls it before probing, auto-select sweeps or evals.
pub fn check_excise_export_supported(model: &LlamaModel, cfg: &ExciseConfig, src_dir: Option<&Path>, out_dir: impl AsRef<Path>) -> Result<()> {
    check_excise_supported(model, cfg)?;
    precheck_merged_export(model, src_dir, out_dir.as_ref())
}

/// Like [`excise_and_export`], passing optional per-layer contrastive MoE routing deltas.
pub fn excise_and_export_with_routing(
    model: &mut LlamaModel,
    bundle: &DirectionBundle,
    cfg: &ExciseConfig,
    routing_deltas: Option<&HashMap<usize, Vec<f64>>>,
    src_dir: Option<&Path>,
    out_dir: impl AsRef<Path>,
) -> Result<(ExciseReport, Vec<PathBuf>)> {
    let out = out_dir.as_ref();
    precheck_merged_export(model, src_dir, out)?;
    let report = excise_model_with_routing(model, bundle, cfg, routing_deltas)?;
    let shards = save_safetensors_merged(model, out)?;
    if let Some(src) = src_dir {
        copy_metadata_files(src, out)?;
    }
    let meta_json = format!(
        "{{\n  \"format_version\": \"{}\",\n  \"mode\": \"{}\",\n  \"alpha\": {},\n  \"include_attn_out\": {},\n  \"include_mlp_down\": {},\n  \"include_embed\": {},\n  \"project_bias\": {},\n  \"layers_modified\": {:?},\n  \"matrices_modified\": {},\n  \"biases_modified\": {},\n  \"experts_modified\": {}\n}}\n",
        super::FORMAT_VERSION,
        match cfg.mode {
            ProjectionMode::Standard => "standard",
            ProjectionMode::NormPreserving => "norm_preserving",
        },
        f64::from(cfg.alpha),
        cfg.include_attn_out,
        cfg.include_mlp_down,
        cfg.include_embed,
        cfg.project_bias,
        report.layers_modified,
        report.matrices_modified,
        report.biases_modified,
        report.experts_modified,
    );
    std::fs::write(out.join("abliterate_meta.json"), meta_json)
        .map_err(|e| Error::Io(format!("{}: {e}", out.join("abliterate_meta.json").display())))?;
    Ok((report, shards))
}

fn copy_metadata_files(src: &Path, dst: &Path) -> Result<()> {
    const FILES: [&str; 13] = [
        "config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json",
        "special_tokens_map.json", "added_tokens.json", "tokenizer.model", "vocab.json",
        "merges.txt", "chat_template.jinja", "chat_template.json",
        "preprocessor_config.json", "video_preprocessor_config.json",
    ];
    let same = std::fs::canonicalize(src).ok().zip(std::fs::canonicalize(dst).ok()).is_some_and(|(a, b)| a == b);
    if same {
        return Ok(());
    }
    for name in FILES {
        let s = src.join(name);
        if s.is_file() {
            std::fs::copy(&s, dst.join(name))
                .map_err(|e| Error::Io(format!("copy {} -> {}: {e}", s.display(), dst.join(name).display())))?;
        }
    }
    Ok(())
}
