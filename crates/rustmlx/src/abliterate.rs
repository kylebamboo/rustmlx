//! Contrastive refusal-direction extraction and inference-time directional steering.
//!
//! Specification: `docs/FP_CONTRACT_ABLITERATE.md`.
//!
//! Phase 1 provides:
//! - Streaming contrastive activation probing via [`LlamaModel::hidden_states_at`] (bounded
//!   unified-memory footprint on 32 GB Apple Silicon via `max_layers_per_pass`).
//! - Pure-Rust `f64` T0 direction extraction ([`reference::abliterate::extract_direction`])
//!   with optional harmless-mean biprojection and Cohen's `d` separability scoring.
//! - Safetensors persistence ([`DirectionBundle::save`] / [`DirectionBundle::load`]).
//! - Zero-weight-mutation inference-time ablation ([`SteerOp::ProjectOut`]) and restoration
//!   ([`SteerOp::AddDirection`]) across single or multiple layers via [`ResidualSteer::multi`].

mod lora_export;
mod moe;
mod project;
mod select;
mod verify;

pub use lora_export::{Rank1LoraConfig, check_rank1_lora_supported, to_rank1_lora};
pub use moe::{
    ExpertScore, ExpertSelection, probe_moe_routing, project_experts_left, score_moe_experts,
    select_experts,
};
pub use project::{
    ExciseConfig, ExciseReport, NORM_PRESERVE_EPS, ProjectionMode, check_excise_export_supported, check_excise_supported, excise_and_export,
    excise_and_export_with_routing, excise_model, excise_model_with_routing, project_bias,
    project_weight_left, project_weight_right,
};
pub use select::{
    AutoSelectConfig, AutoSelectResult, CandidateMetrics, auto_select, check_prompt_disjointness,
};
pub use verify::{
    DEFAULT_REFUSAL_PHRASES, EvalSnapshot, GroupReport, InjectionCase, InjectionReport, PplSummary,
    PromptCapture, SMALL_N_THRESHOLD, SMALL_PPL_CORPUS_TOKENS, VerifyConfig, VerifyReport,
    compare_snapshots, eval_chunked_ppl, evaluate_snapshot, has_repetition_loop,
    matches_refusal_phrase, refusal_token_log_mass,
};
pub use reference::abliterate::{
    DEFAULT_TRIM_FRAC, DEFAULT_WHITEN_RIDGE, DirectionConfig, DirectionFit, DirectionMethod,
    basis_ortho_err_f64, extract_direction, norm_f64, unit_tol_f32,
};

use crate::nn::LlamaModel;
use crate::safetensors::{self, SafeTensors};
use crate::steer::{PositionTarget, ResidualSteer};
use crate::{Array, Device, Dtype, Error, Result};
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// Safetensors schema version written by [`DirectionBundle::save`].
pub const FORMAT_VERSION: &str = "1";

/// Default maximum layers captured per forward pass during probing (keeps peak activation
/// memory bounded on 32 GB Apple Silicon).
pub const DEFAULT_MAX_LAYERS_PER_PASS: usize = 8;

fn inv(msg: impl Into<String>) -> Error {
    Error::InvalidArgument(msg.into())
}

fn fmt_err(msg: impl Into<String>) -> Error {
    Error::Format(msg.into())
}

/// Extracted refusal direction and diagnostics for a single transformer block.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerDirection {
    pub layer: usize,
    pub fit: DirectionFit,
}

/// Directional steering mode built from a [`DirectionBundle`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirectionSteerMode {
    /// Orthogonal ablation: `x - alpha * <x, dir> * dir` (Arditi et al., 2024).
    ProjectOut,
    /// Activation addition: `x + alpha * dir`.
    AddDirection,
}

/// Which layers a [`DirectionBundle::to_steer`] hook targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SteerLayers {
    /// Only the single highest-separability (`cohens_d`) layer in the bundle.
    Best,
    /// One specific layer present in the bundle.
    Single(usize),
    /// Every extracted layer in the bundle, each using its own per-layer direction.
    AllExtracted,
    /// Broadcast the single best direction across all layers `0..num_layers` (classic
    /// single-direction Arditi et al. ablation).
    BroadcastBest { num_layers: usize },
    /// Broadcast the single best direction across a half-open contiguous layer window `[start, end)`.
    Window { start: usize, end: usize },
}

impl SteerLayers {
    /// [`SteerLayers::BroadcastBest`] over every block `model`'s forward steers
    /// ([`LlamaModel::steerable_layers`]: DeepSeek2's MLA blocks, whose `model.layers` is empty);
    /// `Unsupported`, naming the architecture, where steering is refused.
    pub fn broadcast_all(model: &LlamaModel) -> Result<SteerLayers> {
        Ok(SteerLayers::BroadcastBest { num_layers: model.steerable_layers()? })
    }
}

/// Collection of per-layer extracted refusal directions with safetensors persistence.
#[derive(Clone, Debug, PartialEq)]
pub struct DirectionBundle {
    pub hidden_size: usize,
    pub layers: Vec<LayerDirection>,
}

impl DirectionBundle {
    /// Return the layer with the highest Cohen's `d` separability (tie-break: lowest layer index).
    pub fn best_layer(&self) -> Option<&LayerDirection> {
        self.layers.iter().max_by(|a, b| {
            a.fit
                .cohens_d
                .total_cmp(&b.fit.cohens_d)
                .then_with(|| b.layer.cmp(&a.layer))
        })
    }

    /// Look up an extracted direction by layer index.
    pub fn get(&self, layer: usize) -> Option<&LayerDirection> {
        self.layers.iter().find(|ld| ld.layer == layer)
    }

    /// Upload the leading direction vector `[D]` with a single IEEE RNE `f64 -> f32` rounding onto `device`.
    pub fn direction_array(fit: &DirectionFit, device: Device) -> Result<Array> {
        let f32s: Vec<f32> = fit.dir.iter().map(|&v| v as f32).collect();
        Array::from_slice(&f32s, &[fit.d], device)
    }

    /// Upload the orthonormal basis `[D, rank]` (or `[D]` when `rank == 1`) onto `device`.
    pub fn basis_array(fit: &DirectionFit, device: Device) -> Result<Array> {
        let f32s: Vec<f32> = fit.basis.iter().map(|&v| v as f32).collect();
        if fit.rank == 1 {
            Array::from_slice(&f32s, &[fit.d], device)
        } else {
            Array::from_slice(&f32s, &[fit.d, fit.rank], device)
        }
    }

    /// Build a validated [`ResidualSteer`] (single-layer or [`ResidualSteer::multi`]) from this bundle.
    /// Uses [`SteerOp::ProjectOutSubspace`] automatically when `fit.rank > 1` and `mode == ProjectOut`.
    pub fn to_steer(
        &self,
        target: SteerLayers,
        position: PositionTarget,
        mode: DirectionSteerMode,
        alpha: f32,
        device: Device,
    ) -> Result<ResidualSteer> {
        let build_one = |ld: &LayerDirection| -> Result<ResidualSteer> {
            match mode {
                DirectionSteerMode::ProjectOut if ld.fit.rank > 1 => {
                    ResidualSteer::project_out_subspace(ld.layer, position, Self::basis_array(&ld.fit, device)?, alpha)
                }
                DirectionSteerMode::ProjectOut => {
                    ResidualSteer::project_out(ld.layer, position, Self::direction_array(&ld.fit, device)?, alpha)
                }
                DirectionSteerMode::AddDirection => {
                    ResidualSteer::add_direction(ld.layer, position, Self::direction_array(&ld.fit, device)?, alpha)
                }
            }
        };
        match target {
            SteerLayers::Best => {
                let best = self.best_layer().ok_or_else(|| inv("DirectionBundle is empty"))?;
                build_one(best)
            }
            SteerLayers::Single(l) => {
                let ld = self.get(l).ok_or_else(|| inv(format!("layer {l} not present in DirectionBundle")))?;
                build_one(ld)
            }
            SteerLayers::AllExtracted => {
                if self.layers.is_empty() {
                    return Err(inv("DirectionBundle is empty"));
                }
                if self.layers.len() == 1 {
                    return build_one(&self.layers[0]);
                }
                let mut hooks = Vec::with_capacity(self.layers.len());
                for ld in &self.layers {
                    hooks.push(build_one(ld)?);
                }
                ResidualSteer::multi(hooks)
            }
            SteerLayers::BroadcastBest { num_layers } => {
                if num_layers == 0 {
                    return Err(inv("BroadcastBest requires num_layers >= 1"));
                }
                self.broadcast_range_steer(0, num_layers, position, mode, alpha, device)
            }
            SteerLayers::Window { start, end } => {
                if start >= end {
                    return Err(inv(format!("SteerLayers::Window requires start < end, got {start}..{end}")));
                }
                self.broadcast_range_steer(start, end, position, mode, alpha, device)
            }
        }
    }

    fn broadcast_range_steer(
        &self,
        start: usize,
        end: usize,
        position: PositionTarget,
        mode: DirectionSteerMode,
        alpha: f32,
        device: Device,
    ) -> Result<ResidualSteer> {
        let best = self.best_layer().ok_or_else(|| inv("DirectionBundle is empty"))?;
        let mut hooks = Vec::with_capacity(end - start);
        if mode == DirectionSteerMode::ProjectOut && best.fit.rank > 1 {
            let basis = Self::basis_array(&best.fit, device)?;
            crate::steer::validate_basis_host(&basis)?;
            for layer in start..end {
                hooks.push(ResidualSteer::new(
                    layer,
                    position,
                    crate::steer::SteerOp::ProjectOutSubspace { basis: basis.clone(), alpha },
                )?);
            }
        } else {
            let dir = Self::direction_array(&best.fit, device)?;
            crate::steer::validate_dir_host(&dir, mode == DirectionSteerMode::ProjectOut)?;
            for layer in start..end {
                let op = match mode {
                    DirectionSteerMode::ProjectOut => crate::steer::SteerOp::ProjectOut { dir: dir.clone(), alpha },
                    DirectionSteerMode::AddDirection => crate::steer::SteerOp::AddDirection { dir: dir.clone(), alpha },
                };
                hooks.push(ResidualSteer::new(layer, position, op)?);
            }
        }
        ResidualSteer::multi(hooks)
    }

    /// Save all extracted directions and audit metadata to a `.safetensors` file.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        if self.layers.is_empty() {
            return Err(inv("cannot save an empty DirectionBundle"));
        }
        let mut owned_names = Vec::with_capacity(self.layers.len());
        let mut owned_arrays = Vec::with_capacity(self.layers.len());
        let mut meta_pairs: Vec<(String, String)> = vec![
            ("format_version".into(), FORMAT_VERSION.into()),
            ("hidden_size".into(), self.hidden_size.to_string()),
            (
                "layers".into(),
                self.layers.iter().map(|ld| ld.layer.to_string()).collect::<Vec<_>>().join(","),
            ),
        ];
        for ld in &self.layers {
            let l = ld.layer;
            owned_names.push(format!("dir.L{l}"));
            owned_arrays.push(Self::basis_array(&ld.fit, Device::Cpu)?);
            meta_pairs.push((format!("L{l}.method"), ld.fit.config.method.as_str().into()));
            meta_pairs.push((format!("L{l}.biproject"), ld.fit.config.biproject.to_string()));
            meta_pairs.push((format!("L{l}.harmless_biproject_rank"), ld.fit.config.harmless_biproject_rank.to_string()));
            meta_pairs.push((format!("L{l}.ridge"), ld.fit.config.ridge.to_string()));
            meta_pairs.push((format!("L{l}.trim_frac"), ld.fit.config.trim_frac.to_string()));
            meta_pairs.push((format!("L{l}.rank"), ld.fit.rank.to_string()));
            meta_pairs.push((format!("L{l}.n_harmful"), ld.fit.n_harmful.to_string()));
            meta_pairs.push((format!("L{l}.n_harmless"), ld.fit.n_harmless.to_string()));
            meta_pairs.push((format!("L{l}.raw_norm"), ld.fit.raw_norm.to_string()));
            meta_pairs.push((format!("L{l}.harmless_cosine"), ld.fit.harmless_cosine.to_string()));
            meta_pairs.push((format!("L{l}.cohens_d"), ld.fit.cohens_d.to_string()));
            meta_pairs.push((format!("L{l}.mean_proj_harmful"), ld.fit.mean_proj_harmful.to_string()));
            meta_pairs.push((format!("L{l}.mean_proj_harmless"), ld.fit.mean_proj_harmless.to_string()));
        }
        let tensors: Vec<(&str, &Array)> = owned_names
            .iter()
            .zip(owned_arrays.iter())
            .map(|(n, a)| (n.as_str(), a))
            .collect();
        let meta: Vec<(&str, &str)> = meta_pairs.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        safetensors::save(path, &tensors, &meta)
    }

    /// Load a [`DirectionBundle`] from a `.safetensors` file, validating shapes, finiteness, and unit norm.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let st = SafeTensors::open(path, Device::Cpu)?;
        let meta: HashMap<&str, &str> = st.metadata().iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        let req = |k: &str| meta.get(k).copied().ok_or_else(|| fmt_err(format!("DirectionBundle missing metadata {k:?}")));
        let ver = req("format_version")?;
        if ver != FORMAT_VERSION {
            return Err(fmt_err(format!("unsupported DirectionBundle format_version {ver:?}")));
        }
        let hidden_size: usize = req("hidden_size")?.parse().map_err(|_| fmt_err("invalid hidden_size"))?;
        if hidden_size == 0 {
            return Err(fmt_err("hidden_size must be >= 1"));
        }
        let layer_list = req("layers")?;
        if layer_list.is_empty() {
            return Err(fmt_err("DirectionBundle layers list is empty"));
        }
        let mut seen_layers = HashSet::new();
        let mut expected_tensors = HashSet::new();
        let mut layers = Vec::new();
        for tok in layer_list.split(',') {
            let l: usize = tok.trim().parse().map_err(|_| fmt_err(format!("invalid layer index {tok:?}")))?;
            if !seen_layers.insert(l) {
                return Err(fmt_err(format!("duplicate layer index {l} in DirectionBundle metadata")));
            }
            let name = format!("dir.L{l}");
            expected_tensors.insert(name.clone());
            let arr = st.get(&name)?;
            let (rank, basis, dir) = match arr.shape() {
                [d] if arr.dtype() == Dtype::F32 && *d == hidden_size => {
                    crate::steer::validate_dir_host(&arr, true)?;
                    let v: Vec<f64> = arr.to_vec()?.into_iter().map(f64::from).collect();
                    (1usize, v.clone(), v)
                }
                [d, k] if arr.dtype() == Dtype::F32 && *d == hidden_size && *k >= 1 => {
                    crate::steer::validate_basis_host(&arr)?;
                    let b: Vec<f64> = arr.to_vec()?.into_iter().map(f64::from).collect();
                    let lead: Vec<f64> = (0..hidden_size).map(|j| b[j * (*k)]).collect();
                    (*k, b, lead)
                }
                _ => {
                    return Err(fmt_err(format!(
                        "{name}: expected F32 [{hidden_size}] or [{hidden_size}, k], got {:?} {:?}",
                        arr.dtype(),
                        arr.shape()
                    )));
                }
            };
            let method = DirectionMethod::parse(req(&format!("L{l}.method"))?)
                .map_err(|m| fmt_err(format!("L{l}: {m}")))?;
            let pf = |suffix: &str| -> Result<f64> {
                let key = format!("L{l}.{suffix}");
                let v: f64 = req(&key)?.parse().map_err(|_| fmt_err(format!("invalid f64 {key:?}")))?;
                if !v.is_finite() {
                    return Err(fmt_err(format!("non-finite {key:?}")));
                }
                Ok(v)
            };
            let pu = |suffix: &str| -> Result<usize> {
                let key = format!("L{l}.{suffix}");
                req(&key)?.parse().map_err(|_| fmt_err(format!("invalid usize {key:?}")))
            };
            let pb = |suffix: &str| -> Result<bool> {
                let key = format!("L{l}.{suffix}");
                req(&key)?.parse().map_err(|_| fmt_err(format!("invalid bool {key:?}")))
            };
            let (n_harmful, n_harmless) = (pu("n_harmful")?, pu("n_harmless")?);
            if n_harmful == 0 || n_harmless == 0 {
                return Err(fmt_err(format!("L{l}: n_harmful and n_harmless must be >= 1")));
            }
            let raw_norm = pf("raw_norm")?;
            if raw_norm <= 0.0 {
                return Err(fmt_err(format!("L{l}: raw_norm must be > 0, got {raw_norm}")));
            }
            let ridge = match meta.get(format!("L{l}.ridge").as_str()) {
                Some(&s) => {
                    let v: f64 = s.parse().map_err(|_| fmt_err(format!("invalid f64 L{l}.ridge")))?;
                    if !v.is_finite() || v <= 0.0 {
                        return Err(fmt_err(format!("L{l}: ridge must be finite > 0, got {v}")));
                    }
                    v
                }
                None => DEFAULT_WHITEN_RIDGE,
            };
            let trim_frac = match meta.get(format!("L{l}.trim_frac").as_str()) {
                Some(&s) => {
                    let v: f64 = s.parse().map_err(|_| fmt_err(format!("invalid f64 L{l}.trim_frac")))?;
                    if !v.is_finite() || !(0.0..0.5).contains(&v) {
                        return Err(fmt_err(format!("L{l}: trim_frac must be in [0, 0.5), got {v}")));
                    }
                    v
                }
                None => DEFAULT_TRIM_FRAC,
            };
            let harmless_biproject_rank = match meta.get(format!("L{l}.harmless_biproject_rank").as_str()) {
                Some(&s) => s.parse().map_err(|_| fmt_err(format!("invalid usize L{l}.harmless_biproject_rank")))?,
                None => 1,
            };
            if let Some(&rs) = meta.get(format!("L{l}.rank").as_str()) {
                let want_r: usize = rs.parse().map_err(|_| fmt_err(format!("invalid usize L{l}.rank")))?;
                if want_r != rank {
                    return Err(fmt_err(format!("L{l}: metadata rank {want_r} != tensor rank {rank}")));
                }
            }
            let fit = DirectionFit {
                d: hidden_size,
                rank,
                n_harmful,
                n_harmless,
                config: DirectionConfig {
                    method,
                    biproject: pb("biproject")?,
                    harmless_biproject_rank,
                    ridge,
                    trim_frac,
                    rank,
                },
                dir,
                basis,
                raw_norm,
                harmless_cosine: pf("harmless_cosine")?,
                cohens_d: pf("cohens_d")?,
                mean_proj_harmful: pf("mean_proj_harmful")?,
                mean_proj_harmless: pf("mean_proj_harmless")?,
            };
            layers.push(LayerDirection { layer: l, fit });
        }
        if let Some(extra) = st.names().find(|n| !expected_tensors.contains(*n)) {
            return Err(fmt_err(format!("unexpected extra tensor {extra:?} in DirectionBundle")));
        }
        Ok(Self { hidden_size, layers })
    }
}

/// Collect last-token post-block residuals for `prompts` at `layers` in chunks of
/// `max_layers_per_pass`, immediately copying `[D]` to host `f64` so GPU activation
/// buffers are freed between prompts.
fn collect_last_token_activations(
    model: &LlamaModel,
    prompts: &[Vec<u32>],
    layers: &[usize],
    max_layers_per_pass: usize,
) -> Result<Vec<Vec<f64>>> {
    let d = model.config.hidden_size;
    let mut per_layer: Vec<Vec<f64>> = (0..layers.len()).map(|_| Vec::with_capacity(prompts.len() * d)).collect();
    let chunk_size = max_layers_per_pass.max(1);
    for (chunk_idx, layer_chunk) in layers.chunks(chunk_size).enumerate() {
        let base = chunk_idx * chunk_size;
        for (p_idx, toks) in prompts.iter().enumerate() {
            if toks.is_empty() {
                return Err(inv(format!("prompt {p_idx} is empty")));
            }
            let t = toks.len();
            let tapped = model.hidden_states_at(toks, layer_chunk)?;
            let mut last_vecs = Vec::with_capacity(tapped.len());
            for h in &tapped {
                let last = h.try_slice(0, t - 1, t)?;
                let last32 = if last.dtype() == Dtype::F32 { last } else { last.try_astype(Dtype::F32)? };
                last_vecs.push(last32);
            }
            let refs: Vec<&Array> = last_vecs.iter().collect();
            crate::eval(&refs)?;
            for (k, v) in last_vecs.iter().enumerate() {
                let host = v.to_vec()?;
                if host.len() != d {
                    return Err(Error::Internal(format!("expected {d} floats, got {}", host.len())));
                }
                per_layer[base + k].extend(host.into_iter().map(f64::from));
            }
        }
    }
    Ok(per_layer)
}

/// Probe `model` on contrastive `harmful_tokens` vs `harmless_tokens` at `layers` and extract
/// a unit refusal direction per layer under [`DirectionConfig`].
pub fn probe_contrastive(
    model: &LlamaModel,
    harmful_tokens: &[Vec<u32>],
    harmless_tokens: &[Vec<u32>],
    layers: &[usize],
    cfg: &DirectionConfig,
    max_layers_per_pass: usize,
) -> Result<DirectionBundle> {
    if model.steer.is_some() {
        return Err(inv("probe_contrastive requires an unsteered model (model.steer must be None)"));
    }
    if max_layers_per_pass == 0 {
        return Err(inv("max_layers_per_pass must be >= 1"));
    }
    if harmful_tokens.is_empty() || harmless_tokens.is_empty() {
        return Err(inv("probe_contrastive requires non-empty harmful and harmless prompt sets"));
    }
    if layers.is_empty() {
        return Err(inv("probe_contrastive requires at least one layer"));
    }
    model.check_tappable()?;
    let n_layers = model.layers.len();
    let mut seen = HashSet::with_capacity(layers.len());
    for &l in layers {
        if l >= n_layers {
            return Err(inv(format!("layer {l} out of range for model with {n_layers} layers")));
        }
        if !seen.insert(l) {
            return Err(inv(format!("duplicate layer {l} in probe_contrastive")));
        }
    }
    let d = model.config.hidden_size;
    let h_acts = collect_last_token_activations(model, harmful_tokens, layers, max_layers_per_pass)?;
    let l_acts = collect_last_token_activations(model, harmless_tokens, layers, max_layers_per_pass)?;
    let mut out = Vec::with_capacity(layers.len());
    for (idx, &layer) in layers.iter().enumerate() {
        let fit = extract_direction(
            &h_acts[idx],
            &l_acts[idx],
            harmful_tokens.len(),
            harmless_tokens.len(),
            d,
            cfg,
        )
        .map_err(Error::InvalidArgument)?;
        out.push(LayerDirection { layer, fit });
    }
    Ok(DirectionBundle { hidden_size: d, layers: out })
}

/// Host `f64` KL divergence `KL(P || Q)` between two 1-D logit vectors (`P = softmax(p_logits)`,
/// `Q = softmax(q_logits)`), useful for verifying harmless-distribution preservation.
pub fn kl_divergence_logits(p_logits: &[f32], q_logits: &[f32]) -> Result<f64> {
    if p_logits.is_empty() || p_logits.len() != q_logits.len() {
        return Err(inv(format!(
            "kl_divergence_logits length mismatch: {} vs {}",
            p_logits.len(),
            q_logits.len()
        )));
    }
    if p_logits.iter().any(|v| !v.is_finite()) || q_logits.iter().any(|v| !v.is_finite()) {
        return Err(inv("kl_divergence_logits requires finite logits"));
    }
    let log_softmax = |xs: &[f32]| -> Vec<f64> {
        let max_v = xs.iter().copied().map(f64::from).fold(f64::NEG_INFINITY, f64::max);
        let sum_exp: f64 = xs.iter().map(|&x| (f64::from(x) - max_v).exp()).sum();
        let lse = max_v + sum_exp.ln();
        xs.iter().map(|&x| f64::from(x) - lse).collect()
    };
    let lp = log_softmax(p_logits);
    let lq = log_softmax(q_logits);
    let mut kl = 0.0_f64;
    for i in 0..lp.len() {
        let p = lp[i].exp();
        if p > 0.0 {
            kl += p * (lp[i] - lq[i]);
        }
    }
    Ok(kl.max(0.0))
}
