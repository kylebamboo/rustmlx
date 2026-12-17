//! GGUF-to-HuggingFace tensor name mapping and Llama Q/K row un-permutation.

use super::model::Arch;
use crate::{Array, Error, Result};

/// (layer, part) of a tensor name: `blk.3.attn_q.weight` -> (Some(3), "attn_q"); top-level
/// tensors -> (None, "").
pub(super) fn layer_part(name: &str) -> (Option<usize>, &str) {
    match name.strip_prefix("blk.").and_then(|r| r.split_once('.')) {
        Some((l, rest)) => (l.parse().ok(), rest.split('.').next().unwrap_or("")),
        None => (None, ""),
    }
}

/// [`unpermute_rows`] on raw rows of `row_bytes` bytes each (quantised blocks): whole rows
/// move, so it is exact for any block format.
pub(super) fn unpermute_raw_rows(raw: &[u8], row_bytes: usize, heads: usize, head_dim: usize) -> Result<Vec<u8>> {
    let rows = heads.checked_mul(head_dim).ok_or_else(|| Error::Format("GGUF Q/K rows overflow".into()))?;
    if !head_dim.is_multiple_of(2) || row_bytes == 0 || rows.checked_mul(row_bytes) != Some(raw.len()) {
        return Err(Error::Format(format!(
            "cannot un-permute {} bytes as {heads} heads of {head_dim} rows of {row_bytes} bytes",
            raw.len()
        )));
    }
    let half = head_dim / 2;
    let mut out = vec![0u8; raw.len()];
    for h in 0..heads {
        for i in 0..half {
            for j in 0..2 {
                // stored row h*hd + 2i + j is Hugging Face row h*hd + j*hd/2 + i
                let (src, dst) = (h * head_dim + 2 * i + j, h * head_dim + j * half + i);
                out[dst * row_bytes..(dst + 1) * row_bytes].copy_from_slice(&raw[src * row_bytes..(src + 1) * row_bytes]);
            }
        }
    }
    Ok(out)
}

/// The Hugging Face name of a tensor of a file of architecture `arch`: [`hf_name`], plus the
/// MoE tensors (`gguf::moe`) and the Qwen3.5 linear-attention ones (`gguf::hybrid`).
pub fn hf_name_for(arch: Arch, gguf: &str, layers: usize) -> Option<String> {
    let layer = gguf.strip_prefix("blk.").and_then(|r| r.split_once('.'));
    let Some((i, p)) = layer.and_then(|(l, p)| l.parse::<usize>().ok().filter(|&i| i < layers && l == i.to_string()).map(|i| (i, p))) else {
        return hf_name(gguf, layers);
    };
    let (base, suffix) = p.split_once('.').map_or((p, None), |(b, s)| (b, Some(s)));
    let moe_mod = || super::moe::hf_module(base).filter(|_| suffix == Some("weight")).map(|m| format!("{m}.weight"));
    let module = match arch {
        Arch::Llama | Arch::Qwen3Moe | Arch::Qwen2Moe | Arch::Llama4 => moe_mod(),
        Arch::Qwen35 => super::hybrid::hf_module(base, suffix),
        Arch::Qwen35Moe | Arch::Qwen4Exp => moe_mod().or_else(|| super::hybrid::hf_module(base, suffix)),
        Arch::Phi3 => super::moe::phi3_hf_module(base, suffix),
        _ => None,
    };
    match module {
        Some(m) => Some(format!("model.layers.{i}.{m}")),
        // qwen35 / qwen35moe name post_attention_layernorm `post_attention_norm`, never `ffn_norm`;
        // phi3 fuses gate+up in `ffn_up` and never carries a separate `ffn_gate`.
        None if (arch.is_hybrid() && base == "ffn_norm") || (arch == Arch::Phi3 && base == "ffn_gate") => None,
        None => hf_name(gguf, layers),
    }
}

/// The Hugging Face name of a llama.cpp tensor name, for layers `0..layers`.
pub fn hf_name(gguf: &str, layers: usize) -> Option<String> {
    let (base, suffix) = gguf.rsplit_once('.')?;
    if suffix != "weight" && suffix != "bias" {
        return None;
    }
    let top = match base {
        "token_embd" => Some("model.embed_tokens"),
        "output_norm" => Some("model.norm"),
        "output" => Some("lm_head"),
        _ => None,
    };
    if let Some(t) = top {
        return Some(format!("{t}.{suffix}"));
    }
    let rest = base.strip_prefix("blk.")?;
    let (layer, part) = rest.split_once('.')?;
    let i = layer.parse::<usize>().ok().filter(|&i| i < layers && layer == i.to_string())?;
    let module = match part {
        "attn_norm" => "input_layernorm",
        "attn_q" => "self_attn.q_proj",
        "attn_k" => "self_attn.k_proj",
        "attn_v" => "self_attn.v_proj",
        "attn_output" => "self_attn.o_proj",
        "attn_q_norm" => "self_attn.q_norm",
        "attn_k_norm" => "self_attn.k_norm",
        "ffn_norm" => "post_attention_layernorm",
        "ffn_gate" => "mlp.gate_proj",
        "ffn_up" => "mlp.up_proj",
        "ffn_down" => "mlp.down_proj",
        _ => return None,
    };
    Some(format!("model.layers.{i}.{module}.{suffix}"))
}

/// Undo llama.cpp's Q/K permutation for `heads` heads of `head_dim` rows: stored row
/// `h*hd + 2i + j` is Hugging Face row `h*hd + j*hd/2 + i`. `a` is [heads*hd, ...] (a
/// weight) or [heads*hd] (a bias). A pure reordering, so exact.
pub fn unpermute_rows(a: &Array, heads: usize, head_dim: usize) -> Result<Array> {
    let rows = a.shape().first().copied().unwrap_or(0);
    if !head_dim.is_multiple_of(2) || heads.checked_mul(head_dim) != Some(rows) {
        return Err(Error::Format(format!("cannot un-permute {:?} as {heads} heads of {head_dim}", a.shape())));
    }
    let rest = &a.shape()[1..];
    let mut split = vec![heads, head_dim / 2, 2];
    split.extend_from_slice(rest);
    let mut perm = vec![0, 2, 1];
    perm.extend(3..split.len());
    a.try_reshape(&split)?.try_transpose(&perm)?.try_reshape(a.shape())
}
