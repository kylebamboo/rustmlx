//! Qwen3.5 hybrid files (GGUF reference architecture `qwen35`): the Gated DeltaNet configuration
//! from the GGUF reference's keys, the linear-attention tensor names, and undoing the converter's
//! value-head reorder (docs/LINEAR_ATTENTION.md, "GGUF files").
//!
//! The reference converter (`Qwen3NextModel.modify_tensors` and
//! `_LinearAttentionVReorderBase`) widens every tensor to f32 first, then stores
//! - `A_log` as `ssm_a = -exp(A_log)` (f32), `dt_bias` as `ssm_dt.bias` (f32),
//! - `conv1d.weight` squeezed to [C, K] (ne `{K, C}`, f32),
//! - every decoder norm except `linear_attn.norm` as `w + 1` (f32): the zero-centred norms are
//!   stored as applied,
//! - with Hk < Hv key/value heads, the value heads of `in_proj_qkv` (v rows), `in_proj_z`,
//!   `in_proj_b`/`in_proj_a`, `A_log`, `dt_bias`, the conv's v channels and `out_proj`'s input
//!   columns in "tiled" order: position `r * Hk + g` holds Hugging Face head `g * (Hv/Hk) + r`.
//!
//! The loader undoes the reorder exactly (whole rows move; for a dense `out_proj` whole
//! columns), so a F32/BF16 file loads the checkpoint's weights in the checkpoint's order. A
//! block-quantised `out_proj` cannot have its columns moved; its input is moved instead (the
//! layer's output heads put in tiled order, a bit copy), so the projection runs over the file's
//! column order.

use super::Gguf;
use super::config::md_err;
use crate::linear::{HybridConfig, LayerKind, LinearAttnConfig};
use crate::{Array, Error, Result};

impl Gguf {
    /// The hybrid configuration of a `qwen35` file with `layers` layers and attention head
    /// size `head_dim`; `rotary` is `rope.dimension_count` if present.
    pub(super) fn hybrid_config(&self, arch: &str, layers: usize, head_dim: usize, rotary: Option<usize>) -> Result<HybridConfig> {
        let need = |s: &str| self.usize_key(&format!("{arch}.{s}"))?.ok_or_else(|| md_err(format!("missing {arch}.{s}")));
        let (kernel, dk, hk, hv, inner) = (need("ssm.conv_kernel")?, need("ssm.state_size")?, need("ssm.group_count")?, need("ssm.time_step_rank")?, need("ssm.inner_size")?);
        if hv == 0 || !inner.is_multiple_of(hv) {
            return Err(md_err(format!("{arch}.ssm.inner_size {inner} is not a multiple of ssm.time_step_rank {hv}")));
        }
        let linear = LinearAttnConfig { num_k_heads: hk, num_v_heads: hv, k_head_dim: dk, v_head_dim: inner / hv, conv_kernel: kernel };
        let l = &linear;
        if l.num_k_heads == 0 || !l.num_v_heads.is_multiple_of(l.num_k_heads) || l.k_head_dim == 0 || l.k_head_dim > reference::linear_attention::MAX_DK || l.v_head_dim == 0 || l.conv_kernel == 0 {
            return Err(Error::Unsupported(format!("GGUF linear attention {l:?}: need Hv % Hk == 0, 1 <= Dk <= {}, Dv >= 1, kernel >= 1", reference::linear_attention::MAX_DK)));
        }
        // `attention.recurrent_layers` (per layer, newer converters), else the GGUF reference's rule: layer
        // i is recurrent iff (i + 1) % full_attention_interval != 0; the tensors must agree
        let interval = self.usize_key(&format!("{arch}.full_attention_interval"))?.unwrap_or(4);
        if interval == 0 {
            return Err(md_err(format!("{arch}.full_attention_interval is 0")));
        }
        let listed = match self.get(&format!("{arch}.attention.recurrent_layers")) {
            None => None,
            Some(v) => match v.as_array() {
                Some(crate::gguf::ArrayValue::Bool(b)) if b.len() >= layers => Some(b.clone()),
                _ => return Err(md_err(format!("{arch}.attention.recurrent_layers must be {layers} or more bools"))),
            },
        };
        let mut layer_types = vec![];
        for i in 0..layers {
            let linear = listed.as_ref().map_or(!(i + 1).is_multiple_of(interval), |b| b[i]);
            if self.info(&format!("blk.{i}.ssm_a")).is_some() != linear {
                return Err(md_err(format!("layer {i}: the tensors do not match the layer types (recurrent_layers / full_attention_interval {interval})")));
            }
            layer_types.push(if linear { LayerKind::Linear } else { LayerKind::Full });
        }
        // rope.dimension_count (head_dim * partial_rotary_factor, as the converter writes it),
        // else the factor the GGUF reference's architecture implies (rope::DEFAULT_PARTIAL_FACTORS)
        let factor = crate::rope::default_partial_factor(arch).ok_or_else(|| Error::Internal(format!("no partial RoPE factor for {arch}")))?;
        let rotary_dim = match rotary {
            // used as stored (rd / head_dim * head_dim need not round-trip exactly)
            Some(rd) if rd >= 2 && rd <= head_dim && rd.is_multiple_of(2) => rd,
            Some(rd) => return Err(md_err(format!("{arch}.rope.dimension_count {rd}: need an even value in 2..={head_dim}"))),
            None => crate::rope::rotary_dim(head_dim, factor)?,
        };
        // the attention output gate is part of the architecture (q rows = 2 * heads * head_dim,
        // checked at load); the norms are stored as applied (w + 1)
        Ok(HybridConfig { layer_types, linear, rotary_dim, attn_output_gate: true, zero_centred_norms: false, sigmoid_gate: arch == "qwen4exp" })
    }
}

/// The Hugging Face module of a `qwen35` per-layer tensor (`part` after `blk.N.`), with its
/// suffix: `ssm_a` has none (it is not `A_log`: it holds `-exp(A_log)`, loaded as `A`).
pub(super) fn hf_module(part: &str, suffix: Option<&str>) -> Option<String> {
    let m = match (part, suffix) {
        ("ssm_a", None) => return Some("linear_attn.A".into()),
        ("ssm_dt", Some("bias")) => return Some("linear_attn.dt_bias".into()),
        (_, None) => return None,
        ("post_attention_norm", _) => "post_attention_layernorm",
        ("attn_qkv", _) => "linear_attn.in_proj_qkv",
        ("attn_gate", _) => "linear_attn.in_proj_z",
        ("ssm_beta", _) => "linear_attn.in_proj_b",
        ("ssm_alpha", _) => "linear_attn.in_proj_a",
        ("ssm_conv1d", _) => "linear_attn.conv1d",
        ("ssm_norm", _) => "linear_attn.norm",
        ("ssm_out", _) => "linear_attn.out_proj",
        _ => return None,
    };
    Some(format!("{m}.{}", suffix.unwrap_or("weight")))
}

/// The projections a newer converter (GGUF reference 1579b02) stacks along the rows of one tensor
/// for linear layers: `attn_qkv_gate` = [in_proj_qkv | in_proj_z], `ssm_beta_alpha` =
/// [in_proj_b | in_proj_a] (each already in tiled value-head order): (part, rows) of each.
pub(super) fn stacked_parts(part: &str, cfg: &LinearAttnConfig) -> Option<[(&'static str, usize); 2]> {
    let (hv, nv) = (cfg.num_v_heads, cfg.num_v_heads * cfg.v_head_dim);
    match part {
        "attn_qkv_gate" => Some([("attn_qkv", cfg.conv_dim()), ("attn_gate", nv)]),
        "ssm_beta_alpha" => Some([("ssm_beta", hv), ("ssm_alpha", hv)]),
        _ => None,
    }
}

/// The rows (or, for `ssm_out`, the input columns) of a linear-attention tensor that the
/// converter stored in tiled value-head order: (first row, head size); `None` if untouched.
pub(super) fn tiled_rows(part: &str, cfg: &LinearAttnConfig) -> Option<(usize, usize)> {
    if cfg.num_k_heads == cfg.num_v_heads {
        return None;
    }
    let qk = 2 * cfg.num_k_heads * cfg.k_head_dim;
    match part {
        "attn_qkv" | "ssm_conv1d" => Some((qk, cfg.v_head_dim)),
        "attn_gate" | "ssm_out" => Some((0, cfg.v_head_dim)),
        "ssm_beta" | "ssm_alpha" | "ssm_a" | "ssm_dt" => Some((0, 1)),
        _ => None,
    }
}

/// The stored position of grouped (Hugging Face) value head `h`: tiled `r * Hk + g` for
/// `h = g * R + r`, R = Hv / Hk.
fn tiled_of(h: usize, cfg: &LinearAttnConfig) -> usize {
    let r = cfg.num_v_heads / cfg.num_k_heads;
    (h % r) * cfg.num_k_heads + h / r
}

/// Undo the value-head reorder on axis `axis` (0: rows, 1: columns) of `a` from index
/// `start`, heads of `hd` entries: grouped head h takes stored head `tiled_of(h)`. Exact (a
/// gather of whole rows or columns).
pub(super) fn untile(a: &Array, axis: usize, start: usize, hd: usize, cfg: &LinearAttnConfig) -> Result<Array> {
    let len = a.shape().get(axis).copied().unwrap_or(0);
    if axis > 1 || a.ndim() <= axis || start + cfg.num_v_heads * hd != len {
        return Err(Error::Format(format!("GGUF value-head reorder: {:?} axis {axis} from {start} is not {} heads of {hd}", a.shape(), cfg.num_v_heads)));
    }
    let idx: Vec<u32> = (0..len).map(|i| (if i < start { i } else { start + tiled_of((i - start) / hd, cfg) * hd + (i - start) % hd }) as u32).collect();
    let ix = Array::from_indices(&idx, &[len], a.device())?;
    if a.ndim() == 1 {
        a.try_reshape(&[len, 1])?.try_contiguous()?.try_take_rows(&ix)?.try_reshape(&[len])
    } else if axis == 0 {
        a.try_contiguous()?.try_take_rows(&ix)
    } else {
        let t = a.try_transpose(&[1, 0])?.try_contiguous()?.try_take_rows(&ix)?;
        t.try_transpose(&[1, 0])?.try_contiguous()
    }
}

/// [`untile`] on raw rows of `row_bytes` bytes (block-quantised rows move whole: exact).
pub(super) fn untile_raw_rows(raw: &[u8], row_bytes: usize, start: usize, hd: usize, cfg: &LinearAttnConfig) -> Result<Vec<u8>> {
    let rows = start + cfg.num_v_heads * hd;
    if row_bytes == 0 || rows.checked_mul(row_bytes) != Some(raw.len()) {
        return Err(Error::Format(format!("GGUF value-head reorder: {} bytes are not {rows} rows of {row_bytes}", raw.len())));
    }
    let mut out = raw[..start * row_bytes].to_vec();
    for i in start..rows {
        let src = start + tiled_of((i - start) / hd, cfg) * hd + (i - start) % hd;
        out.extend_from_slice(&raw[src * row_bytes..(src + 1) * row_bytes]);
    }
    Ok(out)
}
