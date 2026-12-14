//! Deterministic preference optimization (`DPO`, `SimPO`, `ORPO`) over LoRA, QLoRA, DoRA, QDoRA,
//! and IA³ adapters (`docs/FP_CONTRACT_DPO.md`).
//!
//! - **DPO** (`PreferenceLossKind::Dpo`): uses a single resident [`crate::nn::LlamaModel`],
//!   evaluating $\pi_{\text{ref}}$ via a zero-copy adapter/saved-module suspension guard with zero
//!   duplicate base weights.
//! - **SimPO** (`PreferenceLossKind::Simpo`): reference-free length-normalized margin objective.
//! - **ORPO** (`PreferenceLossKind::Orpo`): reference-free joint SFT + log-odds-ratio objective.
//!
//! Every loss primitive and gradient update is Tier T2 (`Device::Gpu == Device::Cpu` 0-ULP).

use crate::lora::{Batch, completion_mask};
use crate::{Error, Result};

pub mod chat;
mod loss;
mod trainer;

pub use loss::{log_sigmoid_f32, log1mexp_neg_f32, preference_batch_loss, ref_pair_nll_sums};
pub use trainer::DpoTrainer;

/// Preference optimization objective (`docs/FP_CONTRACT_DPO.md` §3).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum PreferenceLossKind {
    #[default]
    Dpo,
    Simpo,
    Orpo,
}

impl std::str::FromStr for PreferenceLossKind {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "dpo" => Ok(Self::Dpo),
            "simpo" => Ok(Self::Simpo),
            "orpo" => Ok(Self::Orpo),
            other => Err(Error::InvalidArgument(format!(
                "unknown preference --loss {other:?} (expected dpo, simpo, or orpo)"
            ))),
        }
    }
}

/// Hyper-parameters for [`PreferenceLossKind`] (`docs/FP_CONTRACT_DPO.md` §3).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DpoConfig {
    pub kind: PreferenceLossKind,
    /// Inverse temperature `beta > 0` for DPO (default `0.1`) and SimPO (default `2.0`).
    pub beta: f32,
    /// Target reward margin `gamma >= 0` for SimPO (default `0.5`).
    pub gamma: f32,
    /// Log-odds preference weight `lambda >= 0` for ORPO (default `0.1`).
    pub lambda: f32,
    /// cDPO label smoothing `eps in [0.0, 0.5)` for DPO and SimPO (default `0.0`).
    pub label_smoothing: f32,
}

impl Default for DpoConfig {
    fn default() -> Self {
        Self::dpo(0.1)
    }
}

impl DpoConfig {
    /// Standard DPO configuration (`beta` typically `0.1`).
    pub fn dpo(beta: f32) -> Self {
        DpoConfig { kind: PreferenceLossKind::Dpo, beta, gamma: 0.0, lambda: 0.0, label_smoothing: 0.0 }
    }

    /// Standard SimPO configuration (`beta` typically `2.0`, `gamma` typically `0.5`).
    pub fn simpo(beta: f32, gamma: f32) -> Self {
        DpoConfig { kind: PreferenceLossKind::Simpo, beta, gamma, lambda: 0.0, label_smoothing: 0.0 }
    }

    /// Standard ORPO configuration (`lambda` typically `0.1`).
    pub fn orpo(lambda: f32) -> Self {
        DpoConfig { kind: PreferenceLossKind::Orpo, beta: 0.1, gamma: 0.0, lambda, label_smoothing: 0.0 }
    }

    /// Validate hyper-parameters fail-closed before training or loss evaluation.
    pub fn validate(&self) -> Result<()> {
        match self.kind {
            PreferenceLossKind::Dpo => {
                if !(self.beta.is_finite() && self.beta > 0.0) {
                    return Err(Error::InvalidArgument(format!("DPO beta {} must be finite and > 0", self.beta)));
                }
                if !(self.label_smoothing.is_finite() && (0.0..0.5).contains(&self.label_smoothing)) {
                    return Err(Error::InvalidArgument(format!(
                        "DPO label_smoothing {} must be in [0.0, 0.5)",
                        self.label_smoothing
                    )));
                }
            }
            PreferenceLossKind::Simpo => {
                if !(self.beta.is_finite() && self.beta > 0.0) {
                    return Err(Error::InvalidArgument(format!("SimPO beta {} must be finite and > 0", self.beta)));
                }
                if !(self.gamma.is_finite() && self.gamma >= 0.0) {
                    return Err(Error::InvalidArgument(format!("SimPO gamma {} must be finite and >= 0", self.gamma)));
                }
                if !(self.label_smoothing.is_finite() && (0.0..0.5).contains(&self.label_smoothing)) {
                    return Err(Error::InvalidArgument(format!(
                        "SimPO label_smoothing {} must be in [0.0, 0.5)",
                        self.label_smoothing
                    )));
                }
            }
            PreferenceLossKind::Orpo => {
                if !(self.lambda.is_finite() && self.lambda >= 0.0) {
                    return Err(Error::InvalidArgument(format!("ORPO lambda {} must be finite and >= 0", self.lambda)));
                }
                if self.label_smoothing != 0.0 {
                    return Err(Error::InvalidArgument("ORPO does not use label_smoothing (expected 0.0)".into()));
                }
            }
        }
        Ok(())
    }
}

/// One tokenized `(prompt, chosen, rejected)` preference triple sharing `prompt_len` prefix tokens.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreferencePair {
    pub prompt_len: usize,
    pub chosen_tokens: Vec<u32>,
    pub rejected_tokens: Vec<u32>,
}

impl PreferencePair {
    /// Construct and validate a preference pair (`prompt_len >= 1`, both completions have `>= 1`
    /// target token, and both share the exact `prompt_len` prefix).
    pub fn new(prompt_len: usize, chosen_tokens: Vec<u32>, rejected_tokens: Vec<u32>) -> Result<Self> {
        if prompt_len == 0 {
            return Err(Error::InvalidArgument("preference pair prompt_len must be >= 1".into()));
        }
        if chosen_tokens.len() <= prompt_len || rejected_tokens.len() <= prompt_len {
            return Err(Error::InvalidArgument(format!(
                "preference pair completions (chosen={}, rejected={}) must both exceed prompt_len={prompt_len}",
                chosen_tokens.len(),
                rejected_tokens.len()
            )));
        }
        if chosen_tokens[..prompt_len] != rejected_tokens[..prompt_len] {
            return Err(Error::InvalidArgument(
                "preference pair chosen and rejected sequences do not share the same prompt prefix".into(),
            ));
        }
        Ok(PreferencePair { prompt_len, chosen_tokens, rejected_tokens })
    }
}

/// A batch of `B >= 1` preference pairs stored as separate right-padded `chosen` and `rejected`
/// [`Batch`]es so neither side wastes padding against the other's completion length.
#[derive(Clone, Debug, PartialEq)]
pub struct PreferenceBatch {
    pub(crate) chosen: Batch,
    pub(crate) rejected: Batch,
    pub(crate) chosen_counts: Vec<usize>,
    pub(crate) rejected_counts: Vec<usize>,
}

impl PreferenceBatch {
    pub fn new(pairs: Vec<PreferencePair>, pad_id: u32) -> Result<Self> {
        if pairs.is_empty() {
            return Err(Error::InvalidArgument("empty preference batch".into()));
        }
        let mut c_seqs = Vec::with_capacity(pairs.len());
        let mut r_seqs = Vec::with_capacity(pairs.len());
        let mut c_cnts = Vec::with_capacity(pairs.len());
        let mut r_cnts = Vec::with_capacity(pairs.len());
        for p in pairs {
            let cm = completion_mask(p.prompt_len, p.chosen_tokens.len());
            let rm = completion_mask(p.prompt_len, p.rejected_tokens.len());
            c_cnts.push(cm.iter().skip(1).filter(|&&b| b).count());
            r_cnts.push(rm.iter().skip(1).filter(|&&b| b).count());
            c_seqs.push((p.chosen_tokens, cm));
            r_seqs.push((p.rejected_tokens, rm));
        }
        Ok(PreferenceBatch {
            chosen: Batch::new(c_seqs, pad_id)?,
            rejected: Batch::new(r_seqs, pad_id)?,
            chosen_counts: c_cnts,
            rejected_counts: r_cnts,
        })
    }

    pub fn single(pair: PreferencePair) -> Result<Self> {
        Self::new(vec![pair], 0)
    }

    /// Number of preference pairs in the batch.
    pub fn len(&self) -> usize {
        self.chosen_counts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.chosen_counts.is_empty()
    }

    /// Total forward positions computed (`B * chosen.width() + B * rejected.width()`).
    pub fn forward_rows(&self) -> usize {
        self.chosen.len() * self.chosen.width() + self.rejected.len() * self.rejected.width()
    }
}

/// Metrics measured on one optimizer update of [`DpoTrainer`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DpoStepStats {
    pub loss: f32,
    pub grad_norm: f32,
    pub chosen_reward: f32,
    pub rejected_reward: f32,
    pub margin: f32,
    pub reward_acc: f32,
    pub pairs: usize,
}
