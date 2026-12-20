//! The Nemotron-H decoder forward (`x = x + mixer(norm(x))` per block).

use super::{NemotronHExtra, NhMixer};
use crate::array::Array;
use crate::kvcache::KvCache;
use crate::nn::{Attention, LlamaModel};
use crate::{BinaryOp, Error, Result};

/// NoPE grouped-query attention of block `i` on the normed input `h` `[B, T, D]`.
fn attention(model: &LlamaModel, a: &Attention, i: usize, h: &Array, cache: Option<&KvCache>) -> Result<(Array, Option<(Array, Array)>)> {
    let c = &model.config;
    let (b, t) = (h.shape()[0], h.shape()[1]);
    let mm = model.effective_matmul();
    let qkv = a.qkv.forward_with(h, mm)?;
    let [yq, yk, yv] = qkv.as_slice() else { return Err(Error::Internal("Nemotron-H qkv yields three outputs".into())) };
    let heads = |y: &Array, n: usize| y.try_reshape(&[b, t, n, c.head_dim])?.try_transpose(&[0, 2, 1, 3]);
    let (q, k, v) = (heads(yq, c.num_heads)?, heads(yk, c.num_kv_heads)?, heads(yv, c.num_kv_heads)?);
    let scale = 1.0 / (c.head_dim as f32).sqrt();
    let (o, kv) = match cache {
        None => (crate::AttnImpl::Exact.attend(&q, &k, &v, scale, crate::AttnMask::Causal { offset: 0, window: 0 })?, None),
        Some(ca) => {
            let (o, kv) = ca.attend_window_mode(i, &q, &k, &v, scale, 0, model.attn_impl, model.exec_mode == crate::ExecMode::Fast)?;
            (o, Some(kv))
        }
    };
    let o = o.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[b, t, c.num_heads * c.head_dim])?;
    Ok((a.o.forward_with(&o, mm)?, kv))
}

/// Nemotron-H hidden forward returning the pre-final-norm rows `[b * T, hidden_size]`.
pub(crate) fn forward_hidden(model: &LlamaModel, nh: &NemotronHExtra, tokens: &[u32], b: usize, cache: Option<&mut KvCache>, _rope_len: Option<u64>) -> Result<Array> {
    if let Some(ca) = cache.as_deref()
        && ca.poisoned
    {
        return Err(Error::Unsupported("this KV cache was left inconsistent by a failed forward whose rollback also failed: start a new cache".into()));
    }
    if model.active_adapter().is_some() {
        return Err(Error::Unsupported("LoRA adapters are not yet supported on Nemotron-H models".into()));
    }
    if model.steer.is_some() {
        return Err(Error::Unsupported("residual steering is not yet supported on Nemotron-H models".into()));
    }
    let c = &model.config;
    let (n, t, dev) = (nh.layers.len(), tokens.len() / b, model.device);
    let mm = model.effective_matmul();
    let mut x = model.embed.forward(tokens, dev)?.try_reshape(&[b, t, c.hidden_size])?;
    let dt = x.dtype();
    let mut new_kv = Vec::with_capacity(n);
    let mut new_lin = Vec::with_capacity(n);
    for (i, blk) in nh.layers.iter().enumerate() {
        let h = blk.norm.forward(&x)?;
        let (out, kv, lin) = match &blk.mixer {
            NhMixer::Mamba(m) => {
                let prev = cache.as_deref().and_then(|ca| ca.linear_state(i));
                let (y, st) = m.forward(&h, prev, mm)?;
                (y, None, Some(st))
            }
            NhMixer::Attention(a) => {
                let (y, kv) = attention(model, a, i, &h, cache.as_deref())?;
                (y, kv, None)
            }
            NhMixer::Mlp { up, down } => {
                let a = super::relu_sq(&up.forward_with(&h, mm)?)?;
                (down.forward_with(&a, mm)?, None, None)
            }
            NhMixer::Moe(m) => (m.forward(&h.try_reshape(&[b * t, c.hidden_size])?, mm)?.try_reshape(&[b, t, c.hidden_size])?, None, None),
        };
        x = x.try_binary(&out.try_astype(dt)?, BinaryOp::Add)?;
        // A multi-token call evaluates block by block: a lazy graph over all blocks would keep every
        // block's intermediates (about 0.4 of `[t, 2 * inner + ..]` f32 each) alive until its end.
        if t > 1 {
            let mut roots = vec![&x];
            roots.extend(lin.iter().flat_map(|s| [&s.conv, &s.s]));
            roots.extend(kv.iter().flat_map(|(k, v)| [k, v]));
            crate::eval(&roots)?;
        }
        new_kv.push(kv);
        new_lin.push(lin);
    }
    if let Some(ca) = cache {
        ca.commit(new_kv, new_lin, t);
    }
    x.try_reshape(&[b * t, c.hidden_size])
}
