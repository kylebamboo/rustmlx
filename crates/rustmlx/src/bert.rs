//! Bidirectional BERT (`model_type = "bert"`, GGUF `general.architecture = "bert"`) and
//! `nomic-bert` (`model_type = "nomic_bert"`, GGUF `general.architecture = "nomic-bert"`)
//! encoder, pooling (`Cls`, `Mean`, `Last`, `None`), Matryoshka truncation, and L2 normalisation.
//!
//! See `docs/FP_CONTRACT_BERT.md`. Every forward pass is built exclusively from Tier-2 primitives
//! (`LayerNorm`, `Linear`, `Projections`, `Rope`, `Attention`, `SwiGlu`, and owned `erf`/`tanh`
//! GELU graphs), so `GPU == CPU` is `0`-ULP bit-identical on dense, MLX-quantised, and GGUF
//! block-quantised (`Q8_0`..`IQ3_S`) checkpoints.

mod load;

use crate::nn::{Embedding, Linear, Projections};
use crate::{Array, AttnMask, BinaryOp, CompareOp, Device, Dtype, Error, MatmulImpl, Result};

/// Encoder architecture variant.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BertArch {
    /// Post-LayerNorm encoder with learned absolute position embeddings and GELU FFN
    /// (BERT, BGE, MiniLM, GTE-base).
    Bert,
    /// Post-LayerNorm encoder with Rotary Position Embeddings (RoPE) and SwiGLU FFN
    /// (`nomic-embed-text-v1`, `nomic-embed-text-v1.5`).
    NomicBert,
}

/// GELU variant for [`BertArch::Bert`] feed-forward blocks.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GeluKind {
    /// Exact Gaussian error-function GELU (`0.5 * x * (1 + erf(x / sqrt(2)))`), PyTorch / HF
    /// `"hidden_act": "gelu"` default.
    Erf,
    /// `tanh`-approximated GELU (`0.5 * x * (1 + tanh(sqrt(2/pi) * x * (1 + 0.044715 * x^2)))`),
    /// HF `"gelu_new"` / `"gelu_pytorch_tanh"` and `llama.cpp` `LLM_FFN_GELU`.
    Tanh,
}

/// Sequence pooling mode producing fixed-size sentence embeddings from `[T, D]` token states.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Pooling {
    /// Unpooled per-token representations `[T, D]` (GGUF `pooling_type = 0`).
    None,
    /// Mean across valid (non-padding) tokens (GGUF `pooling_type = 1`; MiniLM, `nomic-bert`).
    Mean,
    /// First token (`[CLS]`, index `0`; GGUF `pooling_type = 2`; BGE, standard BERT).
    Cls,
    /// Last valid (non-padding) token (GGUF `pooling_type = 3`).
    Last,
}

/// Hyper-parameters of a [`BertModel`].
#[derive(Clone, Debug, PartialEq)]
pub struct BertConfig {
    pub arch: BertArch,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub type_vocab_size: usize,
    pub layer_norm_eps: f32,
    pub gelu: GeluKind,
    pub rotary_dim: usize,
    pub rope_theta: f64,
    pub rope_scaling: crate::rope::Scaling,
    pub rope_interleaved: bool,
    pub default_pooling: Pooling,
    pub normalize_by_default: bool,
    pub quantization: Option<crate::nn::Quantization>,
}

/// Affine LayerNorm (`((x - mu) * rsqrt(var + eps)) * weight + bias` via `Prim::LayerNorm`).
pub struct LayerNorm {
    pub weight: Array,
    pub bias: Array,
    pub eps: f32,
}

impl LayerNorm {
    pub fn forward(&self, x: &Array) -> Result<Array> {
        x.try_layer_norm(&self.weight, &self.bias, self.eps)
    }
}

/// Per-layer feed-forward sub-block.
pub enum BertFfn {
    Gelu { up: Linear, down: Linear, kind: GeluKind },
    SwiGlu { gate: Linear, up: Linear, down: Linear },
}

/// One bidirectional post-LayerNorm transformer encoder block.
pub struct BertLayer {
    pub qkv: Projections,
    pub o: Linear,
    pub attn_norm: LayerNorm,
    pub ffn: BertFfn,
    pub ffn_norm: LayerNorm,
}

/// Bidirectional BERT / `nomic-bert` encoder model.
pub struct BertModel {
    pub config: BertConfig,
    pub word_embeddings: Embedding,
    pub position_embeddings: Option<Array>,
    pub token_type_embeddings: Option<Array>,
    pub embed_norm: LayerNorm,
    pub layers: Vec<BertLayer>,
    /// Optional SentenceTransformers `2_Dense` post-pooling projection (`dense_2.weight`).
    pub dense_out: Option<Linear>,
    pub device: Device,
    pub matmul_impl: MatmulImpl,
    pub exec_mode: crate::ExecMode,
}

impl BertModel {
    pub fn effective_matmul(&self) -> MatmulImpl {
        if self.exec_mode == crate::ExecMode::Fast {
            MatmulImpl::Fast
        } else {
            self.matmul_impl
        }
    }
}

/// Owned 2-region `F32` `erf(z)` graph (`|err| <= 1.8e-7`, `<= 3` ULP everywhere):
/// - `|z| <= 1`: degree-5 Chebyshev odd polynomial `z * P(z^2)` (avoids `1 - exp(-z^2)` cancellation
///   near `0` and preserves `erf(±0.0) = ±0.0`),
/// - `1 < |z| < 4`: Abramowitz & Stegun 7.1.26 `sign(z) * (1 - poly(t) * exp(-z^2))`,
/// - `|z| >= 4`: `±1.0` (`1 - erfc(|z|) == 1.0_f32` to 0 ULP).
///
/// Built solely from Tier-2 elementwise ops so `GPU == CPU` is 0-ULP bit-exact.
#[allow(clippy::approx_constant)]
pub fn erf_f32(z: &Array) -> Result<Array> {
    if z.dtype() != Dtype::F32 {
        return Err(Error::InvalidArgument(format!("erf_f32 expects F32, got {:?}", z.dtype())));
    }
    let dev = z.device();
    let sc = |v: f32| Array::scalar(v, dev);
    let one = sc(1.0)?;
    let four = sc(4.0)?;
    let a = z.try_abs()?;
    let a_clamped = a.try_minimum(&four)?;
    let u = a_clamped.try_binary(&a_clamped, BinaryOp::Mul)?;

    // Small region (|z| <= 1): z * (c0 + u * (c1 + u * (c2 + u * (c3 + u * (c4 + u * c5)))))
    let p = sc(-0.000_564_806)?.try_binary(&u, BinaryOp::Mul)?;
    let p = sc(0.004_921_762)?.try_binary(&p, BinaryOp::Add)?.try_binary(&u, BinaryOp::Mul)?;
    let p = sc(-0.026_715_055)?.try_binary(&p, BinaryOp::Add)?.try_binary(&u, BinaryOp::Mul)?;
    let p = sc(0.112_803_17)?.try_binary(&p, BinaryOp::Add)?.try_binary(&u, BinaryOp::Mul)?;
    let p = sc(-0.376_123_43)?.try_binary(&p, BinaryOp::Add)?.try_binary(&u, BinaryOp::Mul)?;
    let small = z.try_binary(&sc(1.128_379_1)?.try_binary(&p, BinaryOp::Add)?, BinaryOp::Mul)?;

    // Tail region (1 < |z| < 4): A&S 7.1.26 rational * exp(-u)
    let t = one.try_binary(
        &one.try_binary(&sc(0.327_591_1)?.try_binary(&a, BinaryOp::Mul)?, BinaryOp::Add)?,
        BinaryOp::Div,
    )?;
    let h = sc(1.061_405_4)?.try_binary(&t, BinaryOp::Mul)?;
    let h = sc(-1.453_152)?.try_binary(&h, BinaryOp::Add)?.try_binary(&t, BinaryOp::Mul)?;
    let h = sc(1.421_413_7)?.try_binary(&h, BinaryOp::Add)?.try_binary(&t, BinaryOp::Mul)?;
    let h = sc(-0.284_496_74)?.try_binary(&h, BinaryOp::Add)?.try_binary(&t, BinaryOp::Mul)?;
    let poly = sc(0.254_829_6)?.try_binary(&h, BinaryOp::Add)?.try_binary(&t, BinaryOp::Mul)?;
    let exp_neg_u = u.try_neg()?.try_exp()?;
    let mag_raw = one.try_binary(&poly.try_binary(&exp_neg_u, BinaryOp::Mul)?, BinaryOp::Sub)?;
    let mag = Array::try_where(&a.try_compare(&four, CompareOp::Ge)?, &one, &mag_raw)?;
    let zero = sc(0.0)?;
    let tail = Array::try_where(&z.try_compare(&zero, CompareOp::Lt)?, &mag.try_neg()?, &mag)?;

    // Use `a <= 1` -> `small` (for NaN, `a <= 1` is false, falling through to `tail` which preserves NaN).
    Array::try_where(&a.try_compare(&one, CompareOp::Le)?, &small, &tail)
}

/// Owned `F32` exact-`erf` GELU: `(0.5 * x) * (1 + erf(x * (1 / sqrt(2))))`, returning `+0.0`
/// for `x <= -10.0` (avoiding `-inf * 0 = NaN` at `x = -inf`, where `0.5 * x * erfc(|x|/sqrt(2))`
/// has already vanished below `1e-22`).
pub fn gelu_erf_f32(x: &Array) -> Result<Array> {
    if x.dtype() != Dtype::F32 {
        return Err(Error::InvalidArgument(format!("gelu_erf_f32 expects F32, got {:?}", x.dtype())));
    }
    let dev = x.device();
    let half_x = Array::scalar(0.5, dev)?.try_binary(x, BinaryOp::Mul)?;
    let z = x.try_binary(&Array::scalar(std::f32::consts::FRAC_1_SQRT_2, dev)?, BinaryOp::Mul)?;
    let one_plus = Array::scalar(1.0, dev)?.try_binary(&erf_f32(&z)?, BinaryOp::Add)?;
    let raw = half_x.try_binary(&one_plus, BinaryOp::Mul)?;
    let neg_ten = Array::scalar(-10.0, dev)?;
    let zero = Array::scalar(0.0, dev)?;
    Array::try_where(&x.try_compare(&neg_ten, CompareOp::Le)?, &zero, &raw)
}

/// L2-normalise along the last axis in `F32`: `x / max(||x||_2, 1e-12)`.
pub fn l2_normalize_f32(x: &Array) -> Result<Array> {
    let x32 = x.try_astype(Dtype::F32)?;
    let sq = x32.try_binary(&x32, BinaryOp::Mul)?.try_sum_axes(&[-1], true)?;
    let eps = Array::scalar(1e-12_f32, x.device())?;
    let denom = sq.try_sqrt()?.try_maximum(&eps)?;
    x32.try_binary(&denom, BinaryOp::Div)
}

impl BertModel {
    /// Override the GELU implementation (`GeluKind::Erf` vs `GeluKind::Tanh`) on BERT layers.
    pub fn with_gelu(mut self, kind: GeluKind) -> Self {
        self.config.gelu = kind;
        for layer in &mut self.layers {
            if let BertFfn::Gelu { kind: k, .. } = &mut layer.ffn {
                *k = kind;
            }
        }
        self
    }

    /// Output embedding dimension (after optional `dense_out` projection).
    pub fn embedding_dim(&self) -> usize {
        self.dense_out.as_ref().map_or(self.config.hidden_size, Linear::out_features)
    }

    /// Unpooled hidden states `[T, hidden_size]` for a single token sequence (`token_type_ids = 0`).
    pub fn forward(&self, tokens: &[u32]) -> Result<Array> {
        self.forward_with_types(tokens, None)
    }

    /// Unpooled hidden states `[T, hidden_size]` with optional `token_type_ids` (segment A/B ids).
    pub fn forward_with_types(&self, tokens: &[u32], token_type_ids: Option<&[u32]>) -> Result<Array> {
        if tokens.is_empty() {
            return Err(Error::InvalidArgument("BertModel::forward needs at least one token".into()));
        }
        if let Some(tt) = token_type_ids
            && tt.len() != tokens.len()
        {
            return Err(Error::InvalidArgument(format!(
                "token_type_ids length {} != tokens length {}",
                tt.len(),
                tokens.len()
            )));
        }
        let y = self.encode_hidden(tokens, 1, token_type_ids, None)?;
        y.try_reshape(&[tokens.len(), self.config.hidden_size])
    }

    /// Batched unpooled hidden states `[B, T_max, hidden_size]` with right-padding `pad_id` and an
    /// exact `-inf` key-padding attention mask so padded positions receive zero attention weight.
    pub fn forward_batch(&self, sequences: &[&[u32]], pad_id: u32) -> Result<(Array, Vec<usize>)> {
        if sequences.is_empty() {
            return Err(Error::InvalidArgument("BertModel::forward_batch needs at least one sequence".into()));
        }
        if sequences.iter().any(|s| s.is_empty()) {
            return Err(Error::InvalidArgument("BertModel::forward_batch cannot encode an empty sequence".into()));
        }
        if pad_id as usize >= self.config.vocab_size {
            return Err(Error::InvalidArgument(format!(
                "pad_id {pad_id} >= vocab_size {}",
                self.config.vocab_size
            )));
        }
        let b = sequences.len();
        let lengths: Vec<usize> = sequences.iter().map(|s| s.len()).collect();
        let t_max = lengths.iter().copied().max().unwrap_or(0);
        let all_equal = lengths.iter().all(|&l| l == t_max);
        let mut flat = Vec::with_capacity(b * t_max);
        for s in sequences {
            flat.extend_from_slice(s);
            flat.resize(flat.len() + (t_max - s.len()), pad_id);
        }
        let key_mask = if all_equal {
            None
        } else {
            let mut m = Vec::with_capacity(b * t_max);
            for &len in &lengths {
                m.extend(std::iter::repeat_n(0.0_f32, len));
                m.extend(std::iter::repeat_n(f32::NEG_INFINITY, t_max - len));
            }
            Some(Array::from_slice(&m, &[b, 1, 1, t_max], self.device)?)
        };
        let h = self.encode_hidden(&flat, b, None, key_mask.as_ref())?;
        Ok((h, lengths))
    }

    /// Pooled (and optionally L2-normalised) embedding `[D]` (or `[T, D]` for [`Pooling::None`]).
    pub fn embed(&self, tokens: &[u32], pooling: Option<Pooling>, normalize: bool) -> Result<Array> {
        self.embed_truncated(tokens, pooling, None, normalize)
    }

    /// Pooled embedding with optional Matryoshka dimension truncation `dim` (`1 <= dim <= D_out`)
    /// applied before L2 normalisation.
    pub fn embed_truncated(
        &self,
        tokens: &[u32],
        pooling: Option<Pooling>,
        dim: Option<usize>,
        normalize: bool,
    ) -> Result<Array> {
        let h = self.forward(tokens)?;
        let t = tokens.len();
        let d = self.config.hidden_size;
        let mode = pooling.unwrap_or(self.config.default_pooling);
        let mut out = match mode {
            Pooling::None => h,
            Pooling::Cls => h.try_slice(0, 0, 1)?.try_reshape(&[d])?,
            Pooling::Last => h.try_slice(0, t - 1, t)?.try_reshape(&[d])?,
            Pooling::Mean => h.try_mean_axes(&[0], false)?,
        };
        if let Some(proj) = &self.dense_out {
            if out.ndim() == 1 {
                let y = proj.forward_with(&out.try_reshape(&[1, d])?, self.effective_matmul())?;
                out = y.try_reshape(&[proj.out_features()])?;
            } else {
                out = proj.forward_with(&out, self.effective_matmul())?;
            }
        }
        out = slice_matryoshka(&out, dim, self.embedding_dim())?;
        if normalize { l2_normalize_f32(&out) } else { out.try_astype(Dtype::F32) }
    }

    /// Batched sentence embeddings `[B, D_out]` over variable-length sequences with mask-aware
    /// pooling (`Mean`, `Cls`, `Last`; `Pooling::None` is rejected for ragged batches).
    pub fn embed_batch(
        &self,
        sequences: &[&[u32]],
        pad_id: u32,
        pooling: Option<Pooling>,
        normalize: bool,
    ) -> Result<Array> {
        let mode = pooling.unwrap_or(self.config.default_pooling);
        if mode == Pooling::None {
            return Err(Error::InvalidArgument("BertModel::embed_batch requires Cls, Mean, or Last pooling".into()));
        }
        let (h, lengths) = self.forward_batch(sequences, pad_id)?;
        let b = sequences.len();
        let t_max = h.shape()[1];
        let d = self.config.hidden_size;
        let mut out = match mode {
            Pooling::Cls => h.try_slice(1, 0, 1)?.try_reshape(&[b, d])?,
            Pooling::Last => {
                let mut rows = Vec::with_capacity(b);
                for (bi, &len) in lengths.iter().enumerate() {
                    rows.push(
                        h.try_slice(0, bi, bi + 1)?
                            .try_slice(1, len - 1, len)?
                            .try_reshape(&[1, d])?,
                    );
                }
                let refs: Vec<&Array> = rows.iter().collect();
                Array::try_concatenate(&refs, 0)?
            }
            Pooling::Mean => {
                let h32 = h.try_astype(Dtype::F32)?;
                let mut valid = Vec::with_capacity(b * t_max);
                let mut inv_lens = Vec::with_capacity(b);
                for &len in &lengths {
                    valid.extend(std::iter::repeat_n(1.0_f32, len));
                    valid.extend(std::iter::repeat_n(0.0_f32, t_max - len));
                    inv_lens.push(1.0 / (len as f32));
                }
                let m = Array::from_slice(&valid, &[b, t_max, 1], self.device)?;
                let sum = h32.try_binary(&m, BinaryOp::Mul)?.try_sum_axes(&[1], false)?;
                let inv = Array::from_slice(&inv_lens, &[b, 1], self.device)?;
                sum.try_binary(&inv, BinaryOp::Mul)?.try_astype(h.dtype())?
            }
            Pooling::None => unreachable!(),
        };
        if let Some(proj) = &self.dense_out {
            if out.ndim() == 1 {
                let y = proj.forward_with(&out.try_reshape(&[1, d])?, self.effective_matmul())?;
                out = y.try_reshape(&[proj.out_features()])?;
            } else {
                out = proj.forward_with(&out, self.effective_matmul())?;
            }
        }
        if normalize { l2_normalize_f32(&out) } else { out.try_astype(Dtype::F32) }
    }

    fn encode_hidden(
        &self,
        tokens: &[u32],
        b: usize,
        token_type_ids: Option<&[u32]>,
        key_mask: Option<&Array>,
    ) -> Result<Array> {
        let c = &self.config;
        let t = tokens.len() / b;
        if c.arch == BertArch::Bert && t > c.max_position_embeddings {
            return Err(Error::InvalidArgument(format!(
                "sequence length {t} exceeds BERT max_position_embeddings {}",
                c.max_position_embeddings
            )));
        }
        let dev = self.device;
        let add = |a: &Array, rhs: &Array| -> Result<Array> {
            if rhs.dtype() != a.dtype() {
                a.try_binary(&rhs.try_astype(a.dtype())?, BinaryOp::Add)
            } else {
                a.try_binary(rhs, BinaryOp::Add)
            }
        };

        let mut x = self.word_embeddings.forward(tokens, dev)?.try_reshape(&[b, t, c.hidden_size])?;
        if let Some(pos_w) = &self.position_embeddings {
            let pos = pos_w.try_slice(0, 0, t)?.try_reshape(&[1, t, c.hidden_size])?;
            x = add(&x, &pos)?;
        }
        if let Some(tt_w) = &self.token_type_embeddings {
            let tt_emb = match token_type_ids {
                None => tt_w.try_slice(0, 0, 1)?.try_reshape(&[1, 1, c.hidden_size])?,
                Some(ids) => {
                    if let Some(&bad) = ids.iter().find(|&&id| id as usize >= c.type_vocab_size) {
                        return Err(Error::InvalidArgument(format!(
                            "token_type_id {bad} >= type_vocab_size {}",
                            c.type_vocab_size
                        )));
                    }
                    let idx = Array::from_indices(ids, &[ids.len()], dev)?;
                    tt_w.try_take_rows(&idx)?.try_reshape(&[b, t, c.hidden_size])?
                }
            };
            x = add(&x, &tt_emb)?;
        }
        x = self.embed_norm.forward(&x)?;

        let rope = if c.arch == BertArch::NomicBert && c.rotary_dim > 0 {
            Some(crate::rope::scaled_tables(
                0,
                t,
                c.rotary_dim,
                c.rope_theta,
                &c.rope_scaling,
                t as u64,
                dev,
            )?)
        } else {
            None
        };
        let scale = 1.0 / (c.head_dim as f32).sqrt();

        for layer in &self.layers {
            let qkv = layer.qkv.forward_with(&x, self.effective_matmul())?;
            let [yq, yk, yv] = qkv.as_slice() else {
                return Err(Error::Internal("BertLayer qkv must yield 3 projections".into()));
            };
            let mut q = yq.try_reshape(&[b, t, c.num_heads, c.head_dim])?.try_transpose(&[0, 2, 1, 3])?;
            let mut k = yk.try_reshape(&[b, t, c.num_kv_heads, c.head_dim])?.try_transpose(&[0, 2, 1, 3])?;
            let v = yv.try_reshape(&[b, t, c.num_kv_heads, c.head_dim])?.try_transpose(&[0, 2, 1, 3])?;
            if let Some((cos, sin)) = &rope {
                q = q.try_rope(cos, sin, c.rope_interleaved)?;
                k = k.try_rope(cos, sin, c.rope_interleaved)?;
            }
            let attn_out = match key_mask {
                None => Array::try_attention(&q, &k, &v, scale, AttnMask::None)?,
                Some(mask_f32) => masked_bidirectional_attention(&q, &k, &v, scale, mask_f32)?,
            };
            let merged = attn_out
                .try_transpose(&[0, 2, 1, 3])?
                .try_reshape(&[b, t, c.num_heads * c.head_dim])?;
            let proj_o = layer.o.forward_with(&merged, self.effective_matmul())?;
            let u = layer.attn_norm.forward(&add(&x, &proj_o)?)?;

            let ffn_out = match &layer.ffn {
                BertFfn::Gelu { up, down, kind } => {
                    let h_up = up.forward_with(&u, self.effective_matmul())?;
                    let h32 = h_up.try_astype(Dtype::F32)?;
                    let act32 = match kind {
                        GeluKind::Erf => gelu_erf_f32(&h32)?,
                        GeluKind::Tanh => crate::gemma4::gelu_tanh_f32(&h32)?,
                    };
                    let act = if h_up.dtype() == Dtype::F32 { act32 } else { act32.try_astype(h_up.dtype())? };
                    down.forward_with(&act, self.effective_matmul())?
                }
                BertFfn::SwiGlu { gate, up, down } => {
                    let g = gate.forward_with(&u, self.effective_matmul())?;
                    let up_v = up.forward_with(&u, self.effective_matmul())?;
                    down.forward_with(&Array::try_swiglu(&g, &up_v)?, self.effective_matmul())?
                }
            };
            x = layer.ffn_norm.forward(&add(&u, &ffn_out)?)?;
        }
        Ok(x)
    }
}

fn slice_matryoshka(x: &Array, dim: Option<usize>, full_dim: usize) -> Result<Array> {
    let Some(d) = dim else { return Ok(x.clone()) };
    if d == 0 || d > full_dim {
        return Err(Error::InvalidArgument(format!(
            "Matryoshka truncation dim {d} must be in 1..={full_dim}"
        )));
    }
    if d == full_dim { Ok(x.clone()) } else { x.try_slice(-1, 0, d) }
}

/// Unfused `F32`-accumulated bidirectional attention with additive key padding mask `[B, 1, 1, T]`.
fn masked_bidirectional_attention(
    q: &Array,
    k: &Array,
    v: &Array,
    scale: f32,
    key_mask_f32: &Array,
) -> Result<Array> {
    let dt = q.dtype();
    let (b, h, t, hd) = (q.shape()[0], q.shape()[1], q.shape()[2], q.shape()[3]);
    let hkv = k.shape()[1];
    let expand_kv = |x: &Array| -> Result<Array> {
        if hkv == h {
            return Ok(x.clone());
        }
        let rep = h / hkv;
        x.try_reshape(&[b, hkv, 1, t, hd])?
            .try_broadcast_to(&[b, hkv, rep, t, hd])?
            .try_reshape(&[b, h, t, hd])
    };
    let q32 = q.try_astype(Dtype::F32)?;
    let k32 = expand_kv(k)?.try_astype(Dtype::F32)?;
    let v32 = expand_kv(v)?.try_astype(Dtype::F32)?;
    let scores = q32
        .try_matmul(&k32.try_transpose(&[0, 1, 3, 2])?)?
        .try_binary(&Array::scalar(scale, q.device())?, BinaryOp::Mul)?
        .try_binary(key_mask_f32, BinaryOp::Add)?;
    let probs = scores.try_softmax(-1)?;
    let out32 = probs.try_matmul(&v32)?;
    if dt == Dtype::F32 { Ok(out32) } else { out32.try_astype(dt) }
}
