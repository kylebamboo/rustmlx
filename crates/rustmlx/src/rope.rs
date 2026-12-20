//! RoPE configuration: the frequency-scaling scheme of a config (`rope_scaling` /
//! `rope_parameters`), the rotary-dims validator, and the cos/sin tables of a forward.
//! The arithmetic is `reference::rope`; its definition is docs/FP_CONTRACT_ROPE.md.

use crate::json::Json;
use crate::{Array, Device, Error, Result};
pub use reference::rope::Scaling;

fn cfg_err(m: impl std::fmt::Display) -> Error {
    crate::nn::cfg_err(m)
}

/// The default `partial_rotary_factor` of every text `model_type` the loaders accept, used when
/// a config does not set it (data only; f64 so that `head_dim * factor` is exact). Qwen3.5
/// hybrids rotate a quarter of each head (HF configuration_qwen3_5.py); every dense
/// architecture we load rotates all of it. A new architecture needs an entry here
/// (`model_types_the_loaders_accept_have_a_partial_factor` in crates/policy checks the loaders).
pub const DEFAULT_PARTIAL_FACTORS: &[(&str, f64)] = &[
    ("llama", 1.0),
    ("mistral", 1.0),
    ("mixtral", 1.0),
    ("phi3", 1.0),
    ("bert", 0.0),
    ("nomic-bert", 1.0),
    ("nomic_bert", 1.0),
    ("qwen2", 1.0),
    ("qwen2_moe", 1.0),
    ("qwen3", 1.0),
    ("qwen3_moe", 1.0),
    ("qwen3_vl", 1.0),
    ("qwen3_vl_text", 1.0),
    ("qwen3_vl_moe", 1.0),
    ("qwen3_vl_moe_text", 1.0),
    ("qwen3_5", 0.25),
    ("qwen3_5_text", 0.25),
    ("qwen3_5_moe", 0.25),
    ("qwen3_5_moe_text", 0.25),
    // The GGUF reference's `general.architecture` names (crate::gguf::Arch)
    ("qwen2moe", 1.0),
    ("qwen3moe", 1.0),
    ("qwen35", 0.25),
    ("qwen35moe", 0.25),
    ("qwen4exp", 0.25),
    ("llama4", 1.0),
    ("inkling2", 0.0),
    ("inkling2_loop", 0.0),
    ("muse-glimmer", 1.0),
    ("muse_glimmer", 1.0),
    ("gemma4", 1.0),
    ("gemma4_text", 1.0),
    // bidirectional EmbeddingGemma: HF `gemma3_text`, GGUF `gemma-embedding` (full-head RoPE)
    ("gemma3_text", 1.0),
    ("gemma-embedding", 1.0),
    ("deepseek2", 1.0),
    ("kimi_k2", 1.0),
    ("mistral4", 1.0),
    ("glm_moe_dsa", 1.0),
    ("glm4_moe_lite", 1.0),
    ("nemotron_h", 1.0),
    ("nemotron_h_moe", 1.0),
    ("nanbeige", 1.0),
    ("minicpm5_moe", 1.0),
    ("lfm2", 1.0),
    ("lfm2moe", 1.0),
    ("glm5next", 1.0),
    ("glm5-next", 1.0),
    ("kimi-linear", 1.0),
    ("gpt-oss", 1.0),
    ("mistral3", 1.0),
    ("ministral3", 1.0),
];

/// The table's factor for `model_type`, if it has one ([`DEFAULT_PARTIAL_FACTORS`]).
pub fn default_partial_factor(model_type: &str) -> Option<f64> {
    DEFAULT_PARTIAL_FACTORS.iter().find(|(m, _)| *m == model_type).map(|&(_, f)| f)
}

/// The partial factor of a text config: its own value if it sets one (null = absent), else
/// the table's for its `model_type`, else a config error naming the type.
pub fn resolve_partial_factor(t: &Json) -> Result<f64> {
    if let Some(f) = partial_rotary_factor(t)? {
        return Ok(f);
    }
    let known = DEFAULT_PARTIAL_FACTORS.iter().map(|(m, _)| *m).collect::<Vec<_>>();
    match t.get("model_type").and_then(Json::as_str) {
        Some(mt) => default_partial_factor(mt).ok_or_else(|| {
            cfg_err(format!("model_type {mt:?} is not an architecture rustmlx knows (known: {known:?}), and the config sets no partial_rotary_factor"))
        }),
        None => Err(cfg_err(format!("no model_type (in text_config or at the top level) and no partial_rotary_factor (known model types: {known:?})"))),
    }
}

/// The text config of a `config.json`: its `text_config` (VL and other wrapper configs), else
/// the root, given the root's `model_type` when it has none of its own (the type selects the
/// MoE, hybrid and RoPE defaults). Checked first: an unknown or missing `model_type` without a
/// `partial_rotary_factor` is refused here, by name, before anything else is parsed.
pub(crate) fn text_config(root: &Json) -> Result<Json> {
    let mut t = root.get("text_config").filter(|t| !t.is_null()).unwrap_or(root).clone();
    let own = t.get("model_type").is_some_and(|m| !m.is_null());
    if let (Json::Object(kv), false, Some(mt)) = (&mut t, own, root.get("model_type")) {
        kv.retain(|(k, _)| k != "model_type");
        kv.push(("model_type".into(), mt.clone()));
    }
    resolve_partial_factor(&t)?;
    Ok(t)
}

/// The rotary dims `head_dim * partial_rotary_factor`, which must be an exact integer (never
/// truncated), even, and in `2..=head_dim`.
pub fn rotary_dim(head_dim: usize, partial_rotary_factor: f64) -> Result<usize> {
    let f = partial_rotary_factor;
    let rd = head_dim as f64 * f;
    let bad = |why: &str| Err(cfg_err(format!("partial_rotary_factor {f} with head_dim {head_dim} gives {rd} rotary dims: {why}")));
    if !rd.is_finite() || rd.fract() != 0.0 {
        return bad("not an integer");
    }
    if rd < 2.0 || rd > head_dim as f64 {
        return bad("need 2 <= rotary dims <= head_dim");
    }
    let rd = rd as usize;
    if !rd.is_multiple_of(2) {
        return bad("odd");
    }
    Ok(rd)
}

/// `partial_rotary_factor` of a text config: top level, else in `rope_parameters`; a null
/// counts as absent; anything else that is not a number is an error.
pub fn partial_rotary_factor(t: &Json) -> Result<Option<f64>> {
    let rp = t.get("rope_parameters").filter(|r| !r.is_null());
    match t.get("partial_rotary_factor").filter(|v| !v.is_null()).or_else(|| rp.and_then(|r| r.get("partial_rotary_factor")).filter(|v| !v.is_null())) {
        None => Ok(None),
        Some(v) => v.as_f64().map(Some).ok_or_else(|| cfg_err(format!("partial_rotary_factor {} is not a number", v.to_json()))),
    }
}

/// The RoPE scaling of a text config (docs/FP_CONTRACT_ROPE.md, "Config resolution"):
/// `rope_parameters`, else `rope_scaling`; type `rope_type`, else `type`, else `default`.
/// `default` is the identity; `linear`, `dynamic`, `llama3` and `yarn` are resolved to their
/// parameters; any other type, or a missing or invalid parameter, is an error.
pub fn scaling_from_config(t: &Json) -> Result<Scaling> {
    let rp = t.get("rope_parameters").filter(|r| !r.is_null());
    let rs = t.get("rope_scaling").filter(|r| !r.is_null());
    let ty = |o: &Json| -> Result<String> {
        match o.get("rope_type").filter(|v| !v.is_null()).or_else(|| o.get("type").filter(|v| !v.is_null())) {
            None => Ok("default".into()),
            Some(v) => v.as_str().map(str::to_string).ok_or_else(|| cfg_err(format!("rope type {} is not a string", v.to_json()))),
        }
    };
    let Some(o) = rp.or(rs) else { return Ok(Scaling::None) };
    let kind = ty(o)?;
    if let (Some(a), Some(b)) = (rp, rs)
        && ty(a)? != ty(b)?
    {
        return Err(cfg_err(format!("rope_parameters type {:?} and rope_scaling type {:?} disagree", ty(a)?, ty(b)?)));
    }
    // a number, or None if absent or null
    let num = |o: &Json, k: &str| -> Result<Option<f64>> {
        match o.get(k).filter(|v| !v.is_null()) {
            None => Ok(None),
            Some(v) => match v.as_f64() {
                Some(x) if x.is_finite() => Ok(Some(x)),
                _ => Err(cfg_err(format!("rope {k} {} is not a finite number", v.to_json()))),
            },
        }
    };
    let positive = |k: &str, x: Option<f64>| -> Result<f64> {
        match x {
            Some(x) if x > 0.0 => Ok(x),
            Some(x) => Err(cfg_err(format!("rope {kind} {k} {x} must be > 0"))),
            None => Err(cfg_err(format!("rope {kind} needs {k}"))),
        }
    };
    // a context length: at least 1
    let length = |k: &str, x: Option<f64>| -> Result<f64> {
        match positive(k, x)? {
            x if x >= 1.0 => Ok(x),
            x => Err(cfg_err(format!("rope {kind} {k} {x} must be >= 1"))),
        }
    };
    let max_pos = || length("max_position_embeddings", num(t, "max_position_embeddings")?);
    // L0: the rope parameters', else the config's; `fallback` (yarn only) then allows
    // max_position_embeddings, as HF does without a warning for yarn
    let orig = |fallback: bool| -> Result<f64> {
        let k = "original_max_position_embeddings";
        match (num(o, k)?, num(t, k)?) {
            (Some(a), Some(b)) if a != b => Err(cfg_err(format!("{k} {a} in the rope parameters and {b} in the config disagree"))),
            (Some(a), _) | (None, Some(a)) => length(k, Some(a)),
            (None, None) if fallback => max_pos(),
            (None, None) => Err(cfg_err(format!("rope {kind} needs {k}"))),
        }
    };
    let factor = || positive("factor", num(o, "factor")?);
    match kind.as_str() {
        "default" => Ok(Scaling::None),
        "linear" => Ok(Scaling::Linear { factor: factor()? }),
        "dynamic" => Ok(Scaling::Dynamic { factor: factor()?, max_position_embeddings: max_pos()? }),
        "llama3" => {
            let (lo, hi) = (positive("low_freq_factor", num(o, "low_freq_factor")?)?, positive("high_freq_factor", num(o, "high_freq_factor")?)?);
            if hi <= lo {
                return Err(cfg_err(format!("rope llama3 needs high_freq_factor {hi} > low_freq_factor {lo}")));
            }
            Ok(Scaling::Llama3 { factor: factor()?, low_freq_factor: lo, high_freq_factor: hi, original_max_position_embeddings: orig(false)? })
        }
        "yarn" => {
            let l0 = orig(true)?;
            let factor = match num(o, "factor")? {
                Some(f) => positive("factor", Some(f))?,
                None => max_pos()? / l0,
            };
            // HF: `beta_fast or 32`, `beta_slow or 1`, `mscale and mscale_all_dim` (0 counts as absent)
            let nz = |k: &str| -> Result<Option<f64>> { Ok(num(o, k)?.filter(|&x| x != 0.0)) };
            // a negative beta has no correction dim (ln of a negative; HF raises ValueError)
            let beta = |k: &str, default: f64| -> Result<f64> {
                match nz(k)? {
                    None => Ok(default),
                    Some(b) if b > 0.0 => Ok(b),
                    Some(b) => Err(cfg_err(format!("rope yarn {k} {b} must be > 0"))),
                }
            };
            let truncate = match o.get("truncate").filter(|v| !v.is_null()) {
                None => true,
                Some(v) => v.as_bool().ok_or_else(|| cfg_err(format!("rope yarn truncate {} is not a bool", v.to_json())))?,
            };
            let attention_factor = match num(o, "attention_factor")? {
                Some(a) => positive("attention_factor", Some(a))?,
                None => match (nz("mscale")?, nz("mscale_all_dim")?) {
                    (Some(m), Some(ma)) => reference::rope::yarn_mscale(factor, m) / reference::rope::yarn_mscale(factor, ma),
                    _ => reference::rope::yarn_mscale(factor, 1.0),
                },
            };
            if !(attention_factor.is_finite() && attention_factor > 0.0) {
                return Err(cfg_err(format!("rope yarn attention factor {attention_factor} must be finite and > 0")));
            }
            Ok(Scaling::Yarn {
                factor,
                original_max_position_embeddings: l0,
                beta_fast: beta("beta_fast", 32.0)?,
                beta_slow: beta("beta_slow", 1.0)?,
                truncate,
                attention_factor,
            })
        }
        other => Err(Error::Unsupported(format!("rope type {other:?} (supported: default, linear, dynamic, llama3, yarn)"))),
    }
}

/// `rope_theta`: top level (older configs), else in `rope_parameters` (transformers v5).
/// Required: a missing base is an error, not a default.
pub fn theta_from_config(t: &Json) -> Result<f64> {
    let rp = t.get("rope_parameters").filter(|r| !r.is_null());
    t.get("rope_theta")
        .or_else(|| rp.and_then(|r| r.get("rope_theta")))
        .and_then(Json::as_f64)
        .ok_or_else(|| cfg_err("missing rope_theta (top level or rope_parameters)"))
}

/// The RoPE checks of a decoder config: a dense model's `partial_rotary_factor` is validated
/// ([`rotary_dim`]) and then refused unless it is the identity (no dense architecture we load
/// uses partial RoPE); a hybrid's rotary dims (`hybrid_rotary`) come from its own loader.
/// Then the scaling must suit the rotary dims ([`check_dims`]).
pub(crate) fn check_config(t: &Json, head_dim: usize, hybrid_rotary: Option<usize>, scaling: &Scaling) -> Result<()> {
    let rotary = match hybrid_rotary {
        Some(rd) => rd,
        None => {
            let rd = rotary_dim(head_dim, resolve_partial_factor(t)?)?;
            if rd != head_dim {
                return Err(Error::Unsupported(format!("partial RoPE ({rd} of {head_dim} dims) on a dense model")));
            }
            rd
        }
    };
    check_dims(scaling, rotary)
}

/// Checks that `scaling` can run with `dims` rotary features (dynamic NTK needs more than 2).
pub fn check_dims(scaling: &Scaling, dims: usize) -> Result<()> {
    if matches!(scaling, Scaling::Dynamic { .. }) && dims <= 2 {
        return Err(cfg_err(format!("rope dynamic needs more than 2 rotary dims, got {dims}")));
    }
    if let Scaling::FreqDivisors { divisors } = scaling {
        if divisors.len() != dims / 2 {
            return Err(cfg_err(format!("rope_freqs has {} entries for {dims} rotary dims (need {})", divisors.len(), dims / 2)));
        }
        if let Some(f) = divisors.iter().find(|f| !(f.is_finite() && **f > 0.0)) {
            return Err(cfg_err(format!("rope_freqs entry {f} must be finite and > 0")));
        }
    }
    Ok(())
}

/// Uploads the tables of `inv` (see `reference::rope::tables_from_inv_freq`) after checking
/// every angle stays within the owned sin/cos range.
pub(crate) fn upload(offset: u32, t: usize, inv: &[f64], scale: f64, amp: f64, device: Device) -> Result<(Array, Array)> {
    let max_inv = inv.iter().fold(0.0f64, |m, &x| if x > m { x } else { m });
    let last = if t == 0 { 0.0 } else { (offset as f64 + (t - 1) as f64) * scale };
    let ok = |x: f64| x.is_finite() && x > 0.0;
    if let Some((j, x)) = inv.iter().enumerate().find(|&(_, &x)| !ok(x)) {
        return Err(Error::InvalidArgument(format!("rope inverse frequency {j} is {x}: must be finite and > 0")));
    }
    if !ok(scale) || !ok(amp) {
        return Err(Error::InvalidArgument(format!("rope position scale {scale} and attention factor {amp} must be finite and > 0")));
    }
    let angle = last * max_inv;
    if angle > reference::rope::SIN_COS_MAX_ARG {
        return Err(Error::InvalidArgument(format!(
            "rope tables for positions {offset}..{offset}+{t} (scale {scale}): |angle| up to {angle} out of range (max {})",
            reference::rope::SIN_COS_MAX_ARG
        )));
    }
    let (c, s) = reference::rope::tables_from_inv_freq(offset, t, inv, scale, amp);
    let half = inv.len();
    Ok((Array::from_slice(&c, &[t, half], device)?, Array::from_slice(&s, &[t, half], device)?))
}

/// cos/sin tables `[pos.len() / inv.len(), inv.len()]` (F32 on `device`) in which every (row,
/// pair) has its own position (`reference::rope::tables_from_positions`, scale 1, amplitude 1):
/// multi-axis RoPE such as M-RoPE or the vision encoders' 2-D RoPE.
pub fn position_tables(pos: &[u32], inv: &[f64], device: Device) -> Result<(Array, Array)> {
    position_tables_amp(pos, inv, 1.0, device)
}

/// As [`position_tables`], with cos and sin multiplied by `amp` (a scheme's attention factor).
pub fn position_tables_amp(pos: &[u32], inv: &[f64], amp: f64, device: Device) -> Result<(Array, Array)> {
    let n = inv.len();
    if n == 0 || !pos.len().is_multiple_of(n) {
        return Err(Error::InvalidArgument(format!("rope position table: {} positions for {n} pairs", pos.len())));
    }
    if let Some((j, x)) = inv.iter().enumerate().find(|&(_, &x)| !(x.is_finite() && x > 0.0)) {
        return Err(Error::InvalidArgument(format!("rope inverse frequency {j} is {x}: must be finite and > 0")));
    }
    let max_inv = inv.iter().fold(0.0f64, |m, &x| m.max(x));
    let max_pos = pos.iter().copied().max().unwrap_or(0) as f64;
    if max_pos * max_inv > reference::rope::SIN_COS_MAX_ARG {
        return Err(Error::InvalidArgument(format!("rope position {max_pos}: angle out of range (max {})", reference::rope::SIN_COS_MAX_ARG)));
    }
    if !(amp.is_finite() && amp > 0.0) {
        return Err(Error::InvalidArgument(format!("rope attention factor {amp} must be finite and > 0")));
    }
    let (c, s) = reference::rope::tables_from_positions(pos, inv, 1.0, amp);
    let rows = pos.len() / n;
    Ok((Array::from_slice(&c, &[rows, n], device)?, Array::from_slice(&s, &[rows, n], device)?))
}

/// RoPE cos/sin tables `[t, dims/2]` (F32 on `device`) of a scaling scheme for positions
/// `offset..offset + t`; `seq_len` is the forward's sequence length (read by dynamic NTK).
pub fn scaled_tables(offset: u32, t: usize, dims: usize, base: f64, scaling: &Scaling, seq_len: u64, device: Device) -> Result<(Array, Array)> {
    scaled_strided_tables(offset, t, 1, dims, base, scaling, seq_len, device)
}

/// RoPE cos/sin tables `[t, dims/2]` (F32 on `device`) at strided positions
/// `(offset + p) * stride` for `p in 0..t` (`stride >= 1`, e.g. Qwen4 QSA block start positions
/// `b * r` for `b in b0..b0 + t`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn scaled_strided_tables(
    offset: u32,
    t: usize,
    stride: usize,
    dims: usize,
    base: f64,
    scaling: &Scaling,
    seq_len: u64,
    device: Device,
) -> Result<(Array, Array)> {
    if stride == 0 {
        return Err(Error::InvalidArgument("rope stride must be >= 1".into()));
    }
    if dims == 0 || !dims.is_multiple_of(2) {
        return Err(Error::InvalidArgument(format!("rope dims must be even and > 0, got {dims}")));
    }
    if !(base.is_finite() && base > 1.0) {
        return Err(Error::InvalidArgument(format!("rope base {base} must be finite and > 1")));
    }
    check_dims(scaling, dims)?;
    let inv = reference::rope::inv_freq(dims, base, scaling, seq_len);
    upload(offset, t, &inv, stride as f64, scaling.attention_factor(), device)
}
