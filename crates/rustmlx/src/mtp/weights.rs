//! Weight arrays of the DeepSeek2 / GLM and `Glm5Next` MTP heads and of the `Glm5Next` trunk
//! (whose blocks live in [`crate::glm5::Glm5Extra`], not `LlamaModel::layers`), so resident-weight
//! accounting ([`crate::nn::LlamaModel::weight_bytes`], serve memory budgets, `/v1/models`)
//! includes them. The per-type walkers ([`lin`], [`proj`], [`norm`], [`ffn`], [`query`]) are
//! shared with [`crate::lora::base_arrays`].

use crate::deepseek2::MlaQueryProj;
use crate::glm5::Glm5MtpHnorm;
use crate::glm5::model::{Glm5DsaBlock, Glm5Mixer};
use crate::nn::{FeedForward, Linear, LlamaModel, Projections, RmsNorm};
use crate::Array;

pub(crate) fn lin(l: &Linear, v: &mut Vec<Array>) {
    match l {
        Linear::Dense { w, bias } => v.extend(std::iter::once(w.clone()).chain(bias.clone())),
        Linear::Quantized { wq, scales, biases, bias, .. } => {
            v.extend([wq.clone(), scales.clone(), biases.clone()].into_iter().chain(bias.clone()));
        }
        Linear::Gguf { w, bias } => {
            v.extend(w.distinct_planes().into_iter().cloned().chain(bias.clone()));
        }
    }
}

pub(crate) fn proj(p: &Projections, v: &mut Vec<Array>) {
    match p {
        Projections::Fused { layer, .. } => lin(layer, v),
        Projections::Grouped { groups, .. } => groups.iter().for_each(|(l, _)| lin(l, v)),
        Projections::Separate(ls) => ls.iter().for_each(|l| lin(l, v)),
    }
}

pub(crate) fn norm(n: &RmsNorm, v: &mut Vec<Array>) {
    v.push(n.weight.clone());
    v.extend(n.zc_raw.clone());
}

pub(crate) fn ffn(f: &FeedForward, v: &mut Vec<Array>) {
    match f {
        FeedForward::Dense(m) => {
            proj(&m.gate_up, v);
            lin(&m.down, v);
        }
        FeedForward::Moe(m) => {
            lin(&m.router, v);
            for e in [&m.gate, &m.up, &m.down] {
                v.extend(e.arrays());
            }
            v.extend(m.exp_probs_b.clone());
            if let Some(sh) = &m.shared {
                proj(&sh.mlp.gate_up, v);
                lin(&sh.mlp.down, v);
                if let Some(g) = &sh.gate {
                    lin(g, v);
                }
            }
        }
    }
}

pub(crate) fn query(q: &MlaQueryProj, v: &mut Vec<Array>) {
    match q {
        MlaQueryProj::Direct(q) => lin(q, v),
        MlaQueryProj::LowRank { q_a, q_a_norm, q_b } => {
            lin(q_a, v);
            norm(q_a_norm, v);
            lin(q_b, v);
        }
    }
}

/// A DSA (sparse MLA) sublayer with its lightning indexer.
fn dsa(b: &Glm5DsaBlock, v: &mut Vec<Array>) {
    query(&b.q_proj, v);
    lin(&b.kv_a, v);
    norm(&b.kv_a_norm, v);
    v.extend([b.w_uk.clone(), b.w_uv.clone()]);
    lin(&b.o_proj, v);
    if let Some(ix) = &b.indexer {
        lin(&ix.q_proj, v);
        lin(&ix.k_proj, v);
        if let Some(n) = &ix.k_norm {
            norm(n, v);
        }
        lin(&ix.head_weights, v);
    }
}

/// Every weight array of the `Glm5Next` trunk blocks (KDA / DSA mixers, mHC mixing weights,
/// norms, MLP / MoE); empty for other models. The embedding, final norm and LM head are
/// `LlamaModel` fields and are walked by [`crate::lora::base_arrays`].
pub(crate) fn glm5_trunk_arrays(model: &LlamaModel) -> Vec<Array> {
    let mut v = Vec::new();
    let Some(g5) = model.glm5.as_deref() else { return v };
    for l in &g5.layers {
        norm(&l.input_norm, &mut v);
        match &l.mixer {
            Glm5Mixer::Kda(k) => {
                for p in k.qkv.linears().into_iter().chain([&k.f_a, &k.f_b, &k.beta_proj, &k.g_a, &k.o_proj]).chain(&k.g_b) {
                    lin(p, &mut v);
                }
                v.extend([k.conv_weight.clone(), k.a_log.clone()].into_iter().chain(k.dt_bias.clone()));
                norm(&k.out_norm, &mut v);
            }
            Glm5Mixer::Dsa(d) => dsa(d, &mut v),
        }
        for m in [&l.attn_mhc, &l.ffn_mhc].into_iter().flatten() {
            if let Some(p) = &m.proj {
                lin(p, &mut v);
            }
            v.extend([m.b_pre.clone(), m.b_post.clone(), m.b_res.clone()]);
        }
        norm(&l.post_attn_norm, &mut v);
        ffn(&l.mlp, &mut v);
    }
    v
}

fn head(head_norm: Option<&RmsNorm>, head_proj: Option<&Linear>, v: &mut Vec<Array>) {
    if let Some(n) = head_norm {
        norm(n, v);
    }
    if let Some(p) = head_proj {
        lin(p, v);
    }
}

/// Every weight array held by the model's DeepSeek2 / GLM or `Glm5Next` MTP head (empty when
/// none is loaded; the Qwen4 head is part of [`crate::lora::base_arrays`]).
pub(crate) fn head_arrays(model: &LlamaModel) -> Vec<Array> {
    let mut v = Vec::new();
    if let Some(mtp) = model.deepseek2.as_deref().and_then(|d| d.mtp.as_deref()) {
        for b in &mtp.blocks {
            norm(&b.enorm, &mut v);
            norm(&b.hnorm, &mut v);
            lin(&b.eh_proj, &mut v);
            let l = &b.block;
            norm(&l.input_norm, &mut v);
            query(&l.q_proj, &mut v);
            lin(&l.kv_a, &mut v);
            norm(&l.kv_a_norm, &mut v);
            v.extend([l.w_uk.clone(), l.w_uv.clone()]);
            lin(&l.o_proj, &mut v);
            norm(&l.post_attn_norm, &mut v);
            ffn(&l.mlp, &mut v);
            head(b.head_norm.as_ref(), b.head_proj.as_ref(), &mut v);
        }
    }
    if let Some(mtp) = model.glm5.as_deref().and_then(|g| g.mtp.as_deref()) {
        for b in &mtp.blocks {
            norm(&b.enorm, &mut v);
            match &b.hnorm {
                Glm5MtpHnorm::Single(n) => norm(n, &mut v),
                Glm5MtpHnorm::MultiStream { weight, .. } => v.push(weight.clone()),
            }
            lin(&b.eh_proj, &mut v);
            norm(&b.input_norm, &mut v);
            dsa(&b.dsa, &mut v);
            norm(&b.post_attn_norm, &mut v);
            ffn(&b.mlp, &mut v);
            head(b.head_norm.as_ref(), b.head_proj.as_ref(), &mut v);
        }
    }
    v
}
