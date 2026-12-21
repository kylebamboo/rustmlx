//! The encoder stack's forward pass ([`BertModel::encode_hidden`]).

use super::ops::{alibi_bias_f32, apply_gelu, bidirectional_attention_with};
use super::{BertArch, BertFfn, BertModel};
use crate::{Array, AttnMask, BinaryOp, Error, Result};

impl BertModel {
    pub(super) fn encode_hidden(
        &self,
        tokens: &[u32],
        b: usize,
        token_type_ids: Option<&[u32]>,
        key_mask: Option<&Array>,
    ) -> Result<Array> {
        let c = &self.config;
        let t = tokens.len() / b;
        if self.position_embeddings.is_some() && t + c.pos_id_offset > c.max_position_embeddings {
            return Err(Error::InvalidArgument(format!(
                "sequence length {t} (+ offset {}) exceeds max_position_embeddings {}",
                c.pos_id_offset, c.max_position_embeddings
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
            let start = c.pos_id_offset;
            let pos = pos_w.try_slice(0, start, start + t)?.try_reshape(&[1, t, c.hidden_size])?;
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
        if let Some(en) = &self.embed_norm {
            x = en.forward(&x)?;
        }

        let rope_global = if c.rotary_dim > 0 {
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
        let rope_local = if let Some(ltheta) = c.local_rope_theta
            && c.rotary_dim > 0
        {
            Some(crate::rope::scaled_tables(
                0,
                t,
                c.rotary_dim,
                ltheta,
                &c.rope_scaling,
                t as u64,
                dev,
            )?)
        } else {
            None
        };
        let alibi = if c.arch == BertArch::JinaBertV2 {
            Some(alibi_bias_f32(c.num_heads, t, dev)?)
        } else {
            None
        };
        let scale = 1.0 / (c.head_dim as f32).sqrt();

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let is_local = c.global_attn_every_n_layers > 0
                && !layer_idx.is_multiple_of(c.global_attn_every_n_layers)
                && c.local_attention > 0;
            let attn_mask = if is_local {
                AttnMask::BidirectionalWindow { half_window: (c.local_attention / 2) as u32 }
            } else {
                AttnMask::None
            };
            let rope = if is_local && rope_local.is_some() {
                rope_local.as_ref()
            } else {
                rope_global.as_ref()
            };

            let attn_in = if c.pre_norm {
                match &layer.attn_norm {
                    Some(n) => n.forward(&x)?,
                    None => x.clone(),
                }
            } else {
                x.clone()
            };

            let qkv = layer.qkv.forward_with(&attn_in, self.effective_matmul())?;
            let heads = |y: &Array, n: usize| y.try_reshape(&[b, t, n, c.head_dim])?.try_transpose(&[0, 2, 1, 3]);
            let (mut q, mut k, v) = match (qkv.as_slice(), layer.qkv_per_head) {
                ([y], true) => {
                    // [B, T, H, 3 * hd] chunked along the last axis into q | k | v per head
                    let y = y.try_reshape(&[b, t, c.num_heads, 3 * c.head_dim])?;
                    let part = |i: usize| -> Result<Array> {
                        y.try_slice(-1, i * c.head_dim, (i + 1) * c.head_dim)?.try_transpose(&[0, 2, 1, 3])
                    };
                    (part(0)?, part(1)?, part(2)?)
                }
                ([yq, yk, yv], false) => (heads(yq, c.num_heads)?, heads(yk, c.num_kv_heads)?, heads(yv, c.num_kv_heads)?),
                _ => return Err(Error::Internal("BertLayer qkv must yield 3 projections (or 1 per-head fused)".into())),
            };
            if let Some((cos, sin)) = rope {
                q = q.try_rope(cos, sin, c.rope_interleaved)?;
                k = k.try_rope(cos, sin, c.rope_interleaved)?;
            }
            let attn_out = bidirectional_attention_with(
                &q,
                &k,
                &v,
                scale,
                attn_mask,
                alibi.as_ref(),
                key_mask,
                self.exec_mode,
            )?;
            let merged = attn_out
                .try_transpose(&[0, 2, 1, 3])?
                .try_reshape(&[b, t, c.num_heads * c.head_dim])?;
            let proj_o = layer.o.forward_with(&merged, self.effective_matmul())?;
            let u = if c.pre_norm {
                add(&x, &proj_o)?
            } else {
                match &layer.attn_norm {
                    Some(n) => n.forward(&add(&x, &proj_o)?)?,
                    None => add(&x, &proj_o)?,
                }
            };

            let ffn_in = if c.pre_norm { layer.ffn_norm.forward(&u)? } else { u.clone() };
            let ffn_out = match &layer.ffn {
                BertFfn::Gelu { up, down, kind } => {
                    let h_up = up.forward_with(&ffn_in, self.effective_matmul())?;
                    let act = apply_gelu(&h_up, *kind)?;
                    down.forward_with(&act, self.effective_matmul())?
                }
                BertFfn::SwiGlu { gate, up, down } => {
                    let g = gate.forward_with(&ffn_in, self.effective_matmul())?;
                    let up_v = up.forward_with(&ffn_in, self.effective_matmul())?;
                    down.forward_with(&Array::try_swiglu(&g, &up_v)?, self.effective_matmul())?
                }
                BertFfn::SwiGluFused { gate_up, down } => {
                    let both = gate_up.forward_with(&ffn_in, self.effective_matmul())?;
                    let half = both.shape()[both.ndim() - 1] / 2;
                    let (g, up_v) = (both.try_slice(-1, 0, half)?, both.try_slice(-1, half, 2 * half)?);
                    down.forward_with(&Array::try_swiglu(&g, &up_v)?, self.effective_matmul())?
                }
                BertFfn::GeGlu { gate_up, down, kind, gate_first } => {
                    let both = gate_up.forward_with(&ffn_in, self.effective_matmul())?;
                    let half = both.shape()[both.ndim() - 1] / 2;
                    let a = both.try_slice(-1, 0, half)?;
                    let b_part = both.try_slice(-1, half, 2 * half)?;
                    let (gate, up_v) = if *gate_first { (a, b_part) } else { (b_part, a) };
                    let act_gate = apply_gelu(&gate, *kind)?;
                    let prod = act_gate.try_binary(&up_v, BinaryOp::Mul)?;
                    down.forward_with(&prod, self.effective_matmul())?
                }
            };
            x = if c.pre_norm {
                add(&u, &ffn_out)?
            } else {
                layer.ffn_norm.forward(&add(&u, &ffn_out)?)?
            };
        }
        if let Some(fnorm) = &self.final_norm {
            x = fnorm.forward(&x)?;
        }
        Ok(x)
    }
}
