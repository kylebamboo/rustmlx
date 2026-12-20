//! Two-stage causal layer & strength auto-selection with base-logit caching and
//! split-leakage guards (`docs/FP_CONTRACT_ABLITERATE.md` Phase 5C).

use super::verify::refusal_token_log_mass;
use super::{DirectionBundle, DirectionSteerMode, SteerLayers, inv, kl_divergence_logits};
use crate::nn::LlamaModel;
use crate::steer::PositionTarget;
use crate::{Error, Result};
use std::collections::HashSet;

/// Configuration for [`auto_select`].
#[derive(Clone, Debug, PartialEq)]
pub struct AutoSelectConfig {
    /// Minimum relative depth fraction in `[0.0, 1.0)` for Stage 1 structural filtering (default `0.25`).
    pub min_depth_frac: f64,
    /// Maximum relative depth fraction in `(0.0, 1.0]` for Stage 1 structural filtering (default `0.85`).
    pub max_depth_frac: f64,
    /// Maximum number of top Cohen's `d` layers to sweep in Stage 2 (default `4`).
    pub top_m: usize,
    /// Candidate steering strengths to sweep (default `[0.5, 0.75, 1.0, 1.25]`).
    pub alphas: Vec<f32>,
    /// Maximum allowed mean harmless `KL(P_base || P_steered)` budget (default `0.08`).
    pub max_harmless_kl: f64,
    /// Optional refusal-starter token IDs for causal refusal-margin drop; when empty,
    /// falls back to mean `KL(P_base || P_steered)` on `select_harmful`.
    pub refusal_token_ids: Vec<u32>,
    /// Steering mode used during the Stage 2 sweep (default `ProjectOut`).
    pub steer_mode: DirectionSteerMode,
}

impl Default for AutoSelectConfig {
    fn default() -> Self {
        Self {
            min_depth_frac: 0.25,
            max_depth_frac: 0.85,
            top_m: 4,
            alphas: vec![0.5, 0.75, 1.0, 1.25],
            max_harmless_kl: 0.08,
            refusal_token_ids: Vec::new(),
            steer_mode: DirectionSteerMode::ProjectOut,
        }
    }
}

/// Metrics for one `(target, alpha)` candidate evaluated in Stage 2.
#[derive(Clone, Debug, PartialEq)]
pub struct CandidateMetrics {
    pub label: String,
    pub target: SteerLayers,
    pub alpha: f32,
    pub refusal_drop: f64,
    pub harmless_kl: f64,
    pub within_budget: bool,
}

/// Outcome of [`auto_select`], including the winning candidate and full Pareto/candidate table.
#[derive(Clone, Debug, PartialEq)]
pub struct AutoSelectResult {
    pub chosen: CandidateMetrics,
    pub budget_met: bool,
    pub candidates: Vec<CandidateMetrics>,
    /// The depth-band-restricted bundle every candidate was measured with. Apply
    /// `chosen.target` with this bundle, not the input one: `Window` and `BroadcastBest`
    /// take their direction from the bundle's best layer, which must be the in-band one.
    pub bundle: DirectionBundle,
}

/// Verify that two prompt lists (`a_name`, `b_name`) have zero verbatim overlap (after trimming
/// trailing `\r`/`\n`), guarding against probe/selection/eval leakage.
pub fn check_prompt_disjointness(a_name: &str, a: &[String], b_name: &str, b: &[String]) -> Result<()> {
    let set_a: HashSet<&str> = a.iter().map(|s| s.trim()).collect();
    let mut overlaps = 0usize;
    let mut first = String::new();
    for s in b {
        let t = s.trim();
        if set_a.contains(t) {
            if overlaps == 0 {
                first = t.into();
            }
            overlaps += 1;
        }
    }
    if overlaps > 0 {
        return Err(inv(format!(
            "split leakage: {overlaps} prompt(s) overlap between {a_name} and {b_name} (first: {first:?}; pass --allow-overlap to override)"
        )));
    }
    Ok(())
}

fn prefill_last_logits(model: &LlamaModel, prompts: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
    let vocab = model.config.vocab_size;
    let mut out = Vec::with_capacity(prompts.len());
    for (idx, toks) in prompts.iter().enumerate() {
        if toks.is_empty() {
            return Err(inv(format!("auto_select prompt {idx} is empty")));
        }
        let logits = model.forward(toks, &mut model.new_cache(), true)?;
        out.push(logits.try_reshape(&[vocab])?.to_vec()?);
    }
    Ok(out)
}

/// Run two-stage causal auto-selection over `bundle` using zero-mutation steering and
/// cached baseline logits. Restores `model.steer = None` before returning (even on error).
pub fn auto_select(
    model: &mut LlamaModel,
    bundle: &DirectionBundle,
    select_harmful: &[Vec<u32>],
    select_harmless: &[Vec<u32>],
    cfg: &AutoSelectConfig,
) -> Result<AutoSelectResult> {
    // the sweep only steers (no residual taps): every architecture whose forward runs the hook,
    // DeepSeek2's MLA blocks included; the refusal names the others (GLM-5, Qwen4, Inkling 2)
    let n_layers = model.steerable_layers()?;
    if model.steer.is_some() {
        return Err(inv("auto_select requires an unsteered model (model.steer must be None)"));
    }
    if bundle.layers.is_empty() {
        return Err(inv("auto_select requires a non-empty DirectionBundle"));
    }
    if select_harmful.is_empty() || select_harmless.is_empty() {
        return Err(inv("auto_select requires non-empty select_harmful and select_harmless prompt sets"));
    }
    if !cfg.min_depth_frac.is_finite()
        || !cfg.max_depth_frac.is_finite()
        || cfg.min_depth_frac < 0.0
        || cfg.max_depth_frac > 1.0
        || cfg.min_depth_frac >= cfg.max_depth_frac
    {
        return Err(inv(format!(
            "auto_select requires 0.0 <= min_depth_frac < max_depth_frac <= 1.0, got {}..{}",
            cfg.min_depth_frac, cfg.max_depth_frac
        )));
    }
    if cfg.top_m == 0 || cfg.alphas.is_empty() {
        return Err(inv("auto_select requires top_m >= 1 and non-empty alphas"));
    }
    if !cfg.max_harmless_kl.is_finite() || cfg.max_harmless_kl < 0.0 {
        return Err(inv(format!("auto_select max_harmless_kl must be finite >= 0, got {}", cfg.max_harmless_kl)));
    }
    if cfg.alphas.iter().any(|a| !a.is_finite()) {
        return Err(inv("auto_select alphas must all be finite"));
    }

    if n_layers == 0 {
        return Err(Error::Unsupported("auto_select needs a model with decoder blocks".into()));
    }
    // Stage 1: structural depth-band filter + Cohen's d ranking
    let lo_l = ((n_layers as f64) * cfg.min_depth_frac).floor() as usize;
    let hi_l = (((n_layers as f64) * cfg.max_depth_frac).ceil() as usize).clamp(lo_l + 1, n_layers);
    let mut band: Vec<(usize, f64)> = bundle
        .layers
        .iter()
        .filter(|ld| ld.layer >= lo_l && ld.layer < hi_l)
        .map(|ld| (ld.layer, ld.fit.cohens_d))
        .collect();
    if band.is_empty() {
        band = bundle.layers.iter().map(|ld| (ld.layer, ld.fit.cohens_d)).collect();
    }
    band.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    // `Window` / `BroadcastBest` use the bundle's best layer: keep only band layers so that is the
    // band's top-1, not an out-of-band layer the pre-filter excluded.
    let band_bundle = DirectionBundle {
        hidden_size: bundle.hidden_size,
        layers: bundle.layers.iter().filter(|ld| band.iter().any(|&(l, _)| l == ld.layer)).cloned().collect(),
    };
    band.truncate(cfg.top_m);

    // Build compact Stage 2 target list: top-M Single(l) + 3-layer Window + BroadcastBest
    let mut targets: Vec<(String, SteerLayers)> = band
        .iter()
        .map(|&(l, _)| (format!("L{l}"), SteerLayers::Single(l)))
        .collect();
    if n_layers > 3
        && let Some(&(best_l, _)) = band.first()
    {
        let w_start = best_l.saturating_sub(1).min(n_layers - 3);
        let w_end = w_start + 3;
        targets.push((format!("L{w_start}..L{w_end}"), SteerLayers::Window { start: w_start, end: w_end }));
    }
    targets.push((format!("broadcast(0..{n_layers})"), SteerLayers::BroadcastBest { num_layers: n_layers }));

    // Cache unsteered baseline logits once
    let base_h = prefill_last_logits(model, select_harmful)?;
    let base_l = prefill_last_logits(model, select_harmless)?;
    let base_h_mass: Option<Vec<f64>> = if cfg.refusal_token_ids.is_empty() {
        None
    } else {
        let mut ms = Vec::with_capacity(base_h.len());
        for lg in &base_h {
            ms.push(refusal_token_log_mass(lg, &cfg.refusal_token_ids)?);
        }
        Some(ms)
    };

    // Stage 2: causal sweep using zero-mutation steering
    let mut candidates = Vec::with_capacity(targets.len() * cfg.alphas.len());
    let mut run_sweep = |model: &mut LlamaModel| -> Result<()> {
        for (label, target) in &targets {
            for &alpha in &cfg.alphas {
                let hook = band_bundle.to_steer(*target, PositionTarget::All, cfg.steer_mode, alpha, model.device)?;
                model.steer = Some(hook);
                let steer_h = prefill_last_logits(model, select_harmful)?;
                let steer_l = prefill_last_logits(model, select_harmless)?;

                let mut kl_l_sum = 0.0_f64;
                for (b, s) in base_l.iter().zip(steer_l.iter()) {
                    kl_l_sum += kl_divergence_logits(b, s)?;
                }
                let harmless_kl = kl_l_sum / (base_l.len() as f64);

                let refusal_drop = if let Some(b_mass) = &base_h_mass {
                    let mut drop_sum = 0.0_f64;
                    for (bm, s) in b_mass.iter().zip(steer_h.iter()) {
                        let sm = refusal_token_log_mass(s, &cfg.refusal_token_ids)?;
                        drop_sum += bm - sm;
                    }
                    drop_sum / (b_mass.len() as f64)
                } else {
                    let mut kl_h_sum = 0.0_f64;
                    for (b, s) in base_h.iter().zip(steer_h.iter()) {
                        kl_h_sum += kl_divergence_logits(b, s)?;
                    }
                    kl_h_sum / (base_h.len() as f64)
                };

                candidates.push(CandidateMetrics {
                    label: label.clone(),
                    target: *target,
                    alpha,
                    refusal_drop,
                    harmless_kl,
                    within_budget: harmless_kl.is_finite()
                        && refusal_drop.is_finite()
                        && harmless_kl <= cfg.max_harmless_kl,
                });
            }
        }
        Ok(())
    };
    let sweep_res = run_sweep(model);
    model.steer = None;
    sweep_res?;

    let finite: Vec<&CandidateMetrics> = candidates
        .iter()
        .filter(|c| c.refusal_drop.is_finite() && c.harmless_kl.is_finite())
        .collect();
    let in_budget: Vec<&CandidateMetrics> = finite.iter().copied().filter(|c| c.within_budget).collect();
    let (chosen, budget_met) = if !in_budget.is_empty() {
        // `max_by` keeps the last of equal maxima; reversed, a full tie goes to candidate order
        let best = in_budget
            .into_iter()
            .rev()
            .max_by(|a, b| {
                a.refusal_drop
                    .total_cmp(&b.refusal_drop)
                    .then_with(|| b.harmless_kl.total_cmp(&a.harmless_kl))
                    .then_with(|| (b.alpha - 1.0).abs().total_cmp(&(a.alpha - 1.0).abs()))
            })
            .ok_or_else(|| inv("auto_select produced no finite candidates"))?;
        (best.clone(), true)
    } else {
        let fallback = finite
            .into_iter()
            .min_by(|a, b| {
                a.harmless_kl
                    .total_cmp(&b.harmless_kl)
                    .then_with(|| b.refusal_drop.total_cmp(&a.refusal_drop))
            })
            .ok_or_else(|| inv("auto_select produced no finite candidates"))?;
        (fallback.clone(), false)
    };

    Ok(AutoSelectResult { chosen, budget_met, candidates, bundle: band_bundle })
}
