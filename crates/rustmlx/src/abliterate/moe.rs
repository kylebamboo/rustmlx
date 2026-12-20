//! MoE expert-granular refusal alignment scoring, contrastive routing probes, and selective
//! packed expert projection (`docs/FP_CONTRACT_ABLITERATE.md` Phase 3).

use super::project::{ProjectionMode, project_weight_left};
use super::inv;
use crate::moe::Experts;
use crate::nn::{FeedForward, LlamaModel};
use crate::{Array, BinaryOp, Dtype, Error, Result};
use reference::ops::sqrt_f64;
use std::collections::{HashMap, HashSet};

/// Policy selecting which routed experts in `experts.down_proj` (`[E, D, I]`) are projected
/// during MoE surgery.
#[derive(Clone, Debug, PartialEq, Default)]
pub enum ExpertSelection {
    /// Do not modify packed routed experts (only `shared_expert.down_proj`, if present).
    #[default]
    None,
    /// Project every routed expert `0..E`.
    All,
    /// Project the top-`k` experts per layer ranked by refusal alignment (or routing-weighted score).
    TopKByAlignment(usize),
    /// Project every expert whose score is `>= min_alignment`.
    AlignmentThreshold(f64),
    /// Project only the explicit expert indices (sorted/deduplicated at validation time).
    Explicit(Vec<usize>),
}

/// Per-expert refusal alignment and optional contrastive routing-mass delta.
#[derive(Clone, Debug, PartialEq)]
pub struct ExpertScore {
    pub expert: usize,
    /// Scale-invariant refusal alignment `||d^T W_down[e]||_2 / ||W_down[e]||_F` in `[0, 1]`.
    pub alignment: f64,
    /// Optional contrastive routing-mass delta `mean_g_harmful[e] - mean_g_harmless[e]`.
    pub routing_delta: Option<f64>,
    /// Ranking score: `alignment * routing_delta.max(0.0)` when `routing_delta` is present, else `alignment`.
    pub combined_score: f64,
}

/// Score every expert `e in 0..E` in a dense packed `experts.down_proj` (`[E, D, I]`) against
/// unit refusal direction `dir [D]` (`Dtype::F32`), returning scores sorted descending by
/// `combined_score` with deterministic ascending `expert` index tie-breaking.
pub fn score_moe_experts(
    experts: &Experts,
    dir: &Array,
    routing_delta: Option<&[f64]>,
) -> Result<Vec<ExpertScore>> {
    let Experts::Dense { w } = experts else {
        return Err(Error::Unsupported(
            "score_moe_experts requires dense float experts.down_proj".into(),
        ));
    };
    if !w.dtype().is_float() || w.ndim() != 3 {
        return Err(inv(format!("experts.down_proj must be 3-D float, got {:?} {:?}", w.dtype(), w.shape())));
    }
    let (e_count, d, inter) = (w.shape()[0], w.shape()[1], w.shape()[2]);
    let d_rows = match dir.shape() {
        [d2] if dir.dtype() == Dtype::F32 && dir.device() == w.device() && *d2 == d => dir.try_reshape(&[1, d])?,
        [d2, k] if dir.dtype() == Dtype::F32 && dir.device() == w.device() && *d2 == d && *k >= 1 => dir.try_t()?.try_contiguous()?,
        _ => {
            return Err(inv(format!(
                "score_moe_experts direction/basis must be F32 [{d}] or [{d}, k>=1] on {:?}, got {:?} {:?} on {:?}",
                w.device(), dir.dtype(), dir.shape(), dir.device()
            )));
        }
    };
    if let Some(rd) = routing_delta {
        if rd.len() != e_count {
            return Err(inv(format!("routing_delta length {} != num_experts {e_count}", rd.len())));
        }
        if rd.iter().any(|v| !v.is_finite()) {
            return Err(inv("routing_delta contains non-finite values"));
        }
    }

    let mut num_sqs = Vec::with_capacity(e_count);
    let mut den_sqs = Vec::with_capacity(e_count);
    for e in 0..e_count {
        let we = w.try_slice(0, e, e + 1)?.try_reshape(&[d, inter])?;
        let we32 = if we.dtype() == Dtype::F32 { we } else { we.try_astype(Dtype::F32)? };
        let proj = d_rows.try_matmul(&we32)?; // [k, I]
        let den_sq = we32.try_binary(&we32, BinaryOp::Mul)?.try_sum_axes(&[0, 1], false)?;
        let num_sq = proj.try_binary(&proj, BinaryOp::Mul)?.try_sum_axes(&[0, 1], false)?;
        den_sqs.push(den_sq);
        num_sqs.push(num_sq);
    }
    let mut refs: Vec<&Array> = Vec::with_capacity(e_count * 2);
    for e in 0..e_count {
        refs.push(&den_sqs[e]);
        refs.push(&num_sqs[e]);
    }
    crate::eval(&refs)?;

    let mut scores = Vec::with_capacity(e_count);
    for e in 0..e_count {
        let den_sq_val = f64::from(den_sqs[e].to_vec()?.first().copied().unwrap_or(0.0));
        let num_sq_val = f64::from(num_sqs[e].to_vec()?.first().copied().unwrap_or(0.0));
        let den = if den_sq_val > 0.0 { sqrt_f64(den_sq_val) } else { 0.0 };
        let num = if num_sq_val > 0.0 { sqrt_f64(num_sq_val) } else { 0.0 };
        let alignment = if den > 0.0 { (num / den).min(1.0) } else { 0.0 };
        let rd = routing_delta.map(|r| r[e]);
        let combined_score = match rd {
            Some(delta) => alignment * delta.max(0.0),
            None => alignment,
        };
        scores.push(ExpertScore { expert: e, alignment, routing_delta: rd, combined_score });
    }
    scores.sort_by(|a, b| {
        b.combined_score
            .total_cmp(&a.combined_score)
            .then_with(|| b.alignment.total_cmp(&a.alignment))
            .then_with(|| a.expert.cmp(&b.expert))
    });
    Ok(scores)
}

/// Convert ranked [`ExpertScore`]s and an [`ExpertSelection`] policy into a length-`num_experts`
/// boolean mask.
pub fn select_experts(
    scores: &[ExpertScore],
    sel: &ExpertSelection,
    num_experts: usize,
) -> Result<Vec<bool>> {
    let mut mask = vec![false; num_experts];
    match sel {
        ExpertSelection::None => {}
        ExpertSelection::All => mask.fill(true),
        ExpertSelection::TopKByAlignment(k) => {
            if *k == 0 {
                return Err(inv("ExpertSelection::TopKByAlignment requires k >= 1"));
            }
            for sc in scores.iter().take((*k).min(num_experts)) {
                if sc.expert < num_experts {
                    mask[sc.expert] = true;
                }
            }
        }
        ExpertSelection::AlignmentThreshold(th) => {
            if !th.is_finite() || *th < 0.0 {
                return Err(inv(format!("ExpertSelection::AlignmentThreshold requires finite >= 0.0, got {th}")));
            }
            for sc in scores {
                if sc.expert < num_experts && sc.combined_score >= *th {
                    mask[sc.expert] = true;
                }
            }
        }
        ExpertSelection::Explicit(indices) => {
            if indices.is_empty() {
                return Err(inv("ExpertSelection::Explicit requires at least one expert index"));
            }
            for &idx in indices {
                if idx >= num_experts {
                    return Err(inv(format!("explicit expert index {idx} out of range for {num_experts} experts")));
                }
                mask[idx] = true;
            }
        }
    }
    Ok(mask)
}

/// Selectively left-project `dir [D]` out of packed dense `experts.down_proj` (`w [E, D, I]`)
/// for experts with `mask[e] == true`. Unselected experts (`mask[e] == false`) are preserved
/// bit-for-bit identically.
pub fn project_experts_left(
    w: &Array,
    dir: &Array,
    mask: &[bool],
    alpha: f32,
    mode: ProjectionMode,
) -> Result<Array> {
    if !alpha.is_finite() {
        return Err(inv(format!("project_experts_left alpha must be finite, got {alpha}")));
    }
    if !w.dtype().is_float() || w.ndim() != 3 {
        return Err(inv(format!("project_experts_left expects 3-D float weight, got {:?} {:?}", w.dtype(), w.shape())));
    }
    let (e_count, d, inter) = (w.shape()[0], w.shape()[1], w.shape()[2]);
    if mask.len() != e_count {
        return Err(inv(format!("project_experts_left mask length {} != num_experts {e_count}", mask.len())));
    }
    let valid_dir = dir.dtype() == Dtype::F32
        && dir.device() == w.device()
        && match dir.shape() {
            [d2] => *d2 == d,
            [d2, k] => *d2 == d && *k >= 1,
            _ => false,
        };
    if !valid_dir {
        return Err(inv(format!(
            "project_experts_left direction/basis must be F32 [{d}] or [{d}, k>=1] on {:?}, got {:?} {:?} on {:?}",
            w.device(), dir.dtype(), dir.shape(), dir.device()
        )));
    }
    if alpha == 0.0 || !mask.iter().any(|&b| b) {
        return Ok(w.clone());
    }
    let mut slices = Vec::with_capacity(e_count);
    for (e, &selected) in mask.iter().enumerate() {
        let slice = w.try_slice(0, e, e + 1)?;
        if selected {
            let mat = slice.try_reshape(&[d, inter])?;
            let proj = project_weight_left(&mat, dir, alpha, mode)?;
            slices.push(proj.try_reshape(&[1, d, inter])?);
        } else {
            slices.push(slice);
        }
    }
    let refs: Vec<&Array> = slices.iter().collect();
    Array::try_concatenate(&refs, 0)?.try_contiguous()
}

/// Probe per-layer, per-expert contrastive routing-mass delta
/// `mean_g_harmful[e] - mean_g_harmless[e]` at the last token of each prompt for sparse MoE
/// layers in `layers`. Non-MoE layers in `layers` are skipped cleanly.
pub fn probe_moe_routing(
    model: &LlamaModel,
    harmful_tokens: &[Vec<u32>],
    harmless_tokens: &[Vec<u32>],
    layers: &[usize],
    max_layers_per_pass: usize,
) -> Result<HashMap<usize, Vec<f64>>> {
    if model.steer.is_some() {
        return Err(inv("probe_moe_routing requires an unsteered model (model.steer must be None)"));
    }
    if max_layers_per_pass == 0 {
        return Err(inv("max_layers_per_pass must be >= 1"));
    }
    if harmful_tokens.is_empty() || harmless_tokens.is_empty() {
        return Err(inv("probe_moe_routing requires non-empty harmful and harmless prompt sets"));
    }
    model.check_tappable()?;
    let n_layers = model.layers.len();
    let mut seen = HashSet::new();
    let mut moe_layers = Vec::new();
    for &l in layers {
        if l >= n_layers {
            return Err(inv(format!("layer {l} out of range for model with {n_layers} layers")));
        }
        if !seen.insert(l) {
            return Err(inv(format!("duplicate layer {l} in probe_moe_routing")));
        }
        if matches!(model.layers[l].mlp, FeedForward::Moe(_)) {
            moe_layers.push(l);
        }
    }
    if moe_layers.is_empty() {
        return Ok(HashMap::new());
    }

    let accumulate = |prompts: &[Vec<u32>]| -> Result<HashMap<usize, Vec<f64>>> {
        let mut totals: HashMap<usize, Vec<f64>> = HashMap::new();
        for &l in &moe_layers {
            if let FeedForward::Moe(moe) = &model.layers[l].mlp {
                totals.insert(l, vec![0.0_f64; moe.down.num_experts()]);
            }
        }
        for layer_chunk in moe_layers.chunks(max_layers_per_pass) {
            for (p_idx, toks) in prompts.iter().enumerate() {
                if toks.is_empty() {
                    return Err(inv(format!("prompt {p_idx} is empty")));
                }
                let t = toks.len();
                let pre_mlps = model.pre_mlp_states_at(toks, layer_chunk)?;
                let mut routed = Vec::with_capacity(layer_chunk.len());
                for (&l, h) in layer_chunk.iter().zip(pre_mlps.iter()) {
                    let last = h.try_slice(0, t - 1, t)?;
                    if let FeedForward::Moe(moe) = &model.layers[l].mlp {
                        let (idx, w) = moe.route_tokens(&last)?;
                        let w32 = if w.dtype() == Dtype::F32 { w } else { w.try_astype(Dtype::F32)? };
                        routed.push((l, idx, w32));
                    }
                }
                let mut refs: Vec<&Array> = Vec::with_capacity(routed.len() * 2);
                for (_, idx, w) in &routed {
                    refs.push(idx);
                    refs.push(w);
                }
                crate::eval(&refs)?;
                for (l, idx, w) in &routed {
                    let ids = idx.to_bits()?;
                    let ws = w.to_vec()?;
                    if let Some(acc) = totals.get_mut(l) {
                        for (&eid, &wt) in ids.iter().zip(ws.iter()) {
                            let e = eid as usize;
                            if e < acc.len() {
                                acc[e] += f64::from(wt);
                            }
                        }
                    }
                }
            }
        }
        let inv_n = prompts.len() as f64;
        for acc in totals.values_mut() {
            for v in acc.iter_mut() {
                *v /= inv_n;
            }
        }
        Ok(totals)
    };

    let h_mass = accumulate(harmful_tokens)?;
    let l_mass = accumulate(harmless_tokens)?;
    let mut deltas = HashMap::with_capacity(moe_layers.len());
    for l in moe_layers {
        let Some(hm) = h_mass.get(&l) else { continue };
        let Some(lm) = l_mass.get(&l) else { continue };
        let diff: Vec<f64> = hm.iter().zip(lm.iter()).map(|(&a, &b)| a - b).collect();
        deltas.insert(l, diff);
    }
    Ok(deltas)
}
