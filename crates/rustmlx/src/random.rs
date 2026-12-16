//! Seeded random numbers and sampling (docs/FP_CONTRACT.md "Sampling").
//!
//! Keys are explicit values: there is no global RNG state. Every random op takes a [`Key`],
//! and the caller derives fresh keys with [`Key::split`] or [`Key::fold_in`]. The generator
//! is Philox-4x32-10 (integer-only), so every op here gives identical bits on both streams.
//!
//! ```no_run
//! use rustmlx::random::{Key, SamplingParams, sample};
//! # fn f(logits: &rustmlx::Array) -> rustmlx::Result<()> {
//! let key = Key::new(42);
//! let params = SamplingParams { temperature: 0.8, top_k: 40, top_p: 0.95 };
//! let token = sample(logits, &params, key.fold_in(0))?.to_bits()?;
//! # Ok(()) }
//! ```

use crate::{Array, BinaryOp, CompareOp, Device, Dtype, Error, Result};

mod chain;
pub use chain::{
    DRY_MAX_BREAKER_CHARS, DRY_MAX_TAIL_TOKENS, DryBreakers, MIROSTAT_V2_FOLD_TAG,
    SamplerChainParams, SamplerState, XTC_FOLD_TAG, default_dry_breakers,
    dry_breakers_from_tokenizer, sample_chain, sample_chain_f32, sample_chain_f32_in_place,
};

/// A Philox key. `Key::new(seed)`; derive subkeys with [`Key::split`] / [`Key::fold_in`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Key(pub [u32; 2]);

impl Key {
    /// `(low 32 bits, high 32 bits)` of the seed.
    pub fn new(seed: u64) -> Key {
        Key(reference::random::key_from_seed(seed))
    }

    /// `n` independent subkeys: subkey i = words 0, 1 of philox(key, (i, 0, 0, 1)).
    pub fn split(self, n: u32) -> Vec<Key> {
        (0..n).map(|i| Key(reference::random::split_key(self.0, i))).collect()
    }

    /// A subkey for `data` (e.g. a step number): words 0, 1 of philox(key, (data, 0, 0, 2)).
    pub fn fold_in(self, data: u32) -> Key {
        Key(reference::random::fold_in(self.0, data))
    }
}

/// Random u32 words of `shape`: element i (row-major) is word i mod 4 of
/// philox(key, (i div 4, 0, 0, 0)).
pub fn bits(key: Key, shape: &[usize], device: Device) -> Result<Array> {
    Array::random(key.0, false, shape, device)
}

/// f32 uniforms in the open interval (0, 1): `(2*(b >> 9) + 1) * 2^-24` of [`bits`]
/// (2^23 equally likely values, exact).
pub fn uniform(key: Key, shape: &[usize], device: Device) -> Result<Array> {
    Array::random(key.0, true, shape, device)
}

/// Standard Gumbel noise (f32): `-log(-log(u))` of [`uniform`], with the owned log. Always
/// finite.
pub fn gumbel(key: Key, shape: &[usize], device: Device) -> Result<Array> {
    uniform(key, shape, device)?.try_log()?.try_neg()?.try_log()?.try_neg()
}

/// One index (u32) per row of `logits` (last axis), drawn with probability proportional to
/// `exp(logits)`: Gumbel-max, `argmax(f32(logits) + gumbel(key))`. Ties go to the lower
/// index; a row's first `+inf` wins; an all `-inf` row gives 0; a NaN gives the first NaN.
pub fn categorical(logits: &Array, key: Key) -> Result<Array> {
    let x = logits.try_astype(Dtype::F32)?;
    let g = gumbel(key, x.shape(), x.device())?;
    x.try_binary(&g, BinaryOp::Add)?.try_argmax(-1)
}

/// Sampling parameters. The default is greedy decoding.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SamplingParams {
    /// 0: greedy (argmax; the key is unused). Otherwise logits are divided by it. Finite, >= 0.
    pub temperature: f32,
    /// Keep the k largest logits (ties: lower index first); 0 or >= vocabulary: off.
    pub top_k: usize,
    /// Nucleus: keep the smallest prefix (in logit order) whose probability mass reaches p;
    /// always at least one token. In [0, 1]; 1: off.
    pub top_p: f32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        SamplingParams { temperature: 0.0, top_k: 0, top_p: 1.0 }
    }
}

impl SamplingParams {
    /// `Err` unless the temperature is finite and >= 0 and top_p is in [0, 1].
    pub fn validate(&self) -> Result<()> {
        if !(self.temperature.is_finite() && self.temperature >= 0.0) {
            return Err(Error::InvalidArgument(format!("temperature must be finite and >= 0, got {}", self.temperature)));
        }
        if !(0.0..=1.0).contains(&self.top_p) {
            return Err(Error::InvalidArgument(format!("top_p must be in [0, 1], got {}", self.top_p)));
        }
        Ok(())
    }
}

/// `-inf` of shape `lead + [len]` (a broadcast view of one scalar).
fn neg_inf(lead: &[usize], len: usize, device: Device) -> Result<Array> {
    let mut shape = lead.to_vec();
    shape.push(len);
    Array::scalar(f32::NEG_INFINITY, device)?.try_reshape(&vec![1; shape.len()])?.try_broadcast_to(&shape)
}

/// One token (u32) per row of `logits` (last axis): temperature, then top-k, then top-p,
/// then [`categorical`] in vocabulary order. Exactly the graph in docs/FP_CONTRACT.md
/// "Sampling"; identical bits on both streams.
pub fn sample(logits: &Array, params: &SamplingParams, key: Key) -> Result<Array> {
    params.validate()?;
    let nd = logits.ndim();
    if nd == 0 || logits.shape()[nd - 1] == 0 {
        return Err(Error::InvalidArgument(format!("sample needs a non-empty last axis, got {:?}", logits.shape())));
    }
    let x = logits.try_astype(Dtype::F32)?;
    if params.temperature == 0.0 {
        return x.try_argmax(-1);
    }
    let dev = x.device();
    let v = x.shape()[nd - 1];
    let lead = x.shape()[..nd - 1].to_vec();
    let x = x.try_binary(&Array::scalar(params.temperature, dev)?, BinaryOp::Div)?;
    let k_on = params.top_k >= 1 && params.top_k < v;
    let p_on = params.top_p < 1.0;
    let x = if k_on || p_on {
        // descending order, lower index first on ties, NaN last
        let (order, ranks) = x.try_neg()?.try_argsort_ranks()?;
        let mut xs = x.try_gather_last(&order)?;
        if k_on {
            let k = params.top_k;
            xs = Array::try_concatenate(&[&xs.try_slice(-1, 0, k)?, &neg_inf(&lead, v - k, dev)?], -1)?;
        }
        if p_on {
            let c = xs.try_softmax(-1)?.try_cumsum(-1)?;
            // e_0 = -inf, e_j = c_{j-1}: the mass strictly before position j
            let e = Array::try_concatenate(&[&neg_inf(&lead, 1, dev)?, &c.try_slice(-1, 0, v - 1)?], -1)?;
            let keep = e.try_compare(&Array::scalar(params.top_p, dev)?, CompareOp::Lt)?;
            xs = Array::try_where(&keep, &xs, &neg_inf(&lead, v, dev)?)?;
        }
        xs.try_gather_last(&ranks)?
    } else {
        x
    };
    categorical(&x, key)
}
