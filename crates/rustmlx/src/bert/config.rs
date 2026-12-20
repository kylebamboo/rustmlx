//! `config.json` parsing for [`BertConfig`] (`bert`, `roberta`, `xlm-roberta`, `nomic-bert`,
//! `jina-bert-v2`, `modernbert`, `neobert`, `eurobert`), MLX quantisation metadata, and the
//! SentenceTransformers `modules.json` / `1_Pooling` / `2_Dense` / `3_Dense` discovery.

use super::{BertArch, BertConfig, GeluKind, Pooling};
use crate::json::{self, Json};
use crate::nn::{Linear, Quantization};
use crate::safetensors::SafeTensors;
use crate::{Device, Error, Result};
use std::collections::HashMap;
use std::path::Path;

fn cfg_err(m: impl std::fmt::Display) -> Error {
    Error::Format(format!("encoder config.json: {m}"))
}

impl BertConfig {
    /// Parse a Hugging Face encoder `config.json` (`bert`, `roberta`, `xlm-roberta`, `camembert`,
    /// `nomic_bert`, `jina-bert-v2`, `modernbert`, `neobert`, `eurobert`).
    pub fn from_json(root: &Json) -> Result<BertConfig> {
        let mt = root
            .get("model_type")
            .and_then(Json::as_str)
            .ok_or_else(|| cfg_err("missing string model_type"))?;
        let pos_type = root.get("position_embedding_type").and_then(Json::as_str);
        let ffn_type = root.get("feed_forward_type").and_then(Json::as_str);
        let arch = match mt {
            "bert" if pos_type == Some("alibi") || ffn_type == Some("geglu") => BertArch::JinaBertV2,
            "jina_bert" | "jina-bert-v2" => BertArch::JinaBertV2,
            "bert" => BertArch::Bert,
            "roberta" | "xlm-roberta" | "camembert" => BertArch::Roberta,
            "nomic_bert" | "nomic-bert" => BertArch::NomicBert,
            "modernbert" => BertArch::ModernBert,
            "neobert" => BertArch::NeoBert,
            "eurobert" => BertArch::EuroBert,
            other => {
                return Err(Error::Unsupported(format!(
                    "BERT/encoder loader does not support model_type {other:?}"
                )));
            }
        };

        let int = |k: &str| root.get(k).and_then(Json::as_u64).and_then(|v| usize::try_from(v).ok());
        let int2 = |a: &str, b: &str| int(a).or_else(|| int(b));
        let hidden_size = int2("hidden_size", "n_embd")
            .filter(|&x| x > 0)
            .ok_or_else(|| cfg_err("missing hidden_size / n_embd"))?;
        let num_layers = int2("num_hidden_layers", "n_layer")
            .filter(|&x| x > 0)
            .ok_or_else(|| cfg_err("missing num_hidden_layers / n_layer"))?;
        let num_heads = int2("num_attention_heads", "n_head")
            .filter(|&x| x > 0)
            .ok_or_else(|| cfg_err("missing num_attention_heads / n_head"))?;
        if !hidden_size.is_multiple_of(num_heads) {
            return Err(cfg_err(format!(
                "hidden_size {hidden_size} is not divisible by num_attention_heads {num_heads}"
            )));
        }
        let head_dim = int("head_dim").unwrap_or(hidden_size / num_heads);
        let num_kv_heads = int("num_key_value_heads").unwrap_or(num_heads);
        if num_kv_heads == 0 || !num_heads.is_multiple_of(num_kv_heads) {
            return Err(cfg_err(format!(
                "num_key_value_heads {num_kv_heads} must divide num_attention_heads {num_heads}"
            )));
        }
        let intermediate_size = int2("intermediate_size", "n_inner").unwrap_or(4 * hidden_size);
        if intermediate_size == 0 {
            return Err(cfg_err("intermediate_size must be > 0"));
        }
        let vocab_size = int("vocab_size")
            .filter(|&x| x > 0)
            .ok_or_else(|| cfg_err("missing vocab_size"))?;
        let max_position_embeddings = int2("max_position_embeddings", "n_positions").unwrap_or(512);
        let type_vocab_size = int("type_vocab_size").unwrap_or(match arch {
            BertArch::Roberta => 1,
            BertArch::ModernBert | BertArch::NeoBert | BertArch::EuroBert => 0,
            _ => 2,
        });
        let pad_token_id = root
            .get("pad_token_id")
            .and_then(Json::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(if arch == BertArch::Roberta { 1 } else { 0 });
        let pos_id_offset = if arch == BertArch::Roberta {
            pad_token_id as usize + 1
        } else {
            0
        };
        let layer_norm_eps = root
            .get("norm_eps")
            .or_else(|| root.get("rms_norm_eps"))
            .or_else(|| root.get("layer_norm_eps"))
            .or_else(|| root.get("layer_norm_epsilon"))
            .and_then(Json::as_f64)
            .unwrap_or(match arch {
                BertArch::ModernBert | BertArch::Roberta => 1e-5,
                BertArch::NeoBert | BertArch::EuroBert => 1e-6,
                _ => 1e-12,
            }) as f32;

        if let Some(pet) = pos_type
            && pet != "absolute"
            && matches!(arch, BertArch::Bert | BertArch::Roberta)
        {
            return Err(Error::Unsupported(format!("encoder position_embedding_type {pet:?}")));
        }
        if root.get("prenorm").and_then(Json::as_bool) == Some(true) && arch == BertArch::NomicBert {
            return Err(Error::Unsupported("nomic_bert prenorm = true is not supported".into()));
        }
        if root.get("parallel_block").and_then(Json::as_bool) == Some(true) {
            return Err(Error::Unsupported("parallel_block = true is not supported".into()));
        }
        if root.get("causal").and_then(Json::as_bool) == Some(true)
            || root.get("is_decoder").and_then(Json::as_bool) == Some(true)
        {
            return Err(Error::Unsupported("causal / decoder BERT is not supported".into()));
        }
        if root.get("rotary_emb_scale_base").is_some_and(|v| !v.is_null()) {
            return Err(Error::Unsupported("XPos rotary_emb_scale_base is not supported".into()));
        }

        let gelu = match arch {
            BertArch::Bert | BertArch::Roberta | BertArch::JinaBertV2 | BertArch::ModernBert => {
                match root
                    .get("hidden_activation")
                    .or_else(|| root.get("hidden_act"))
                    .and_then(Json::as_str)
                {
                    None | Some("gelu") => GeluKind::Erf,
                    Some("gelu_new" | "gelu_pytorch_tanh" | "gelu_fast") => GeluKind::Tanh,
                    Some(other) => return Err(Error::Unsupported(format!("encoder hidden_act {other:?}"))),
                }
            }
            BertArch::NomicBert => {
                // a gated SiLU MLP (fc12 gate, fc11 up); refuse other activations rather than run SwiGLU
                let act = root
                    .get("activation_function")
                    .or_else(|| root.get("hidden_act"))
                    .and_then(Json::as_str)
                    .unwrap_or("swiglu");
                if !matches!(act, "swiglu" | "silu" | "gated-silu") {
                    return Err(Error::Unsupported(format!("nomic_bert activation_function {act:?}")));
                }
                GeluKind::Erf
            }
            BertArch::NeoBert | BertArch::EuroBert => GeluKind::Erf,
        };

        let pre_norm = matches!(arch, BertArch::ModernBert | BertArch::NeoBert | BertArch::EuroBert);
        let (rotary_dim, rope_theta, local_rope_theta, global_attn_every_n_layers, local_attention, rope_scaling, rope_interleaved) =
            match arch {
                BertArch::NomicBert => {
                    let frac = root.get("rotary_emb_fraction").and_then(Json::as_f64).unwrap_or(1.0);
                    let rd = if frac == 0.0 { 0 } else { crate::rope::rotary_dim(head_dim, frac)? };
                    let theta = root
                        .get("rotary_emb_base")
                        .or_else(|| root.get("rope_theta"))
                        .and_then(Json::as_f64)
                        .unwrap_or(10_000.0);
                    let interleaved = root.get("rotary_emb_interleaved").and_then(Json::as_bool).unwrap_or(false);
                    let scaling = if let Some(f) = root.get("rotary_scaling_factor").filter(|v| !v.is_null()) {
                        let factor = f
                            .as_f64()
                            .filter(|&x| x.is_finite() && x > 0.0)
                            .ok_or_else(|| cfg_err("rotary_scaling_factor must be > 0"))?;
                        let trained = int("max_trained_positions").unwrap_or(2048) as f64;
                        crate::rope::Scaling::Dynamic { factor, max_position_embeddings: trained }
                    } else {
                        crate::rope::scaling_from_config(root)?
                    };
                    if rd > 0 {
                        crate::rope::check_dims(&scaling, rd)?;
                    }
                    (rd, theta, None, 0, 0, scaling, interleaved)
                }
                BertArch::ModernBert => {
                    let g_theta = root
                        .get("global_rope_theta")
                        .or_else(|| root.get("rope_theta"))
                        .and_then(Json::as_f64)
                        .unwrap_or(160_000.0);
                    let l_theta = root.get("local_rope_theta").and_then(Json::as_f64).unwrap_or(10_000.0);
                    let every_n = int("global_attn_every_n_layers").unwrap_or(3);
                    let local_attn = int("local_attention").unwrap_or(128);
                    (head_dim, g_theta, Some(l_theta), every_n, local_attn, crate::rope::Scaling::None, false)
                }
                BertArch::NeoBert | BertArch::EuroBert => {
                    let default_theta = if arch == BertArch::EuroBert { 250_000.0 } else { 10_000.0 };
                    let theta = root.get("rope_theta").and_then(Json::as_f64).unwrap_or(default_theta);
                    let scaling = crate::rope::scaling_from_config(root)?;
                    crate::rope::check_dims(&scaling, head_dim)?;
                    // NeoBERT `apply_rotary_emb`: view_as_complex(reshape(.., -1, 2)) rotates adjacent
                    // pairs; EuroBERT uses rotate_half (NeoX halves)
                    (head_dim, theta, None, 0, 0, scaling, arch == BertArch::NeoBert)
                }
                BertArch::Bert | BertArch::Roberta | BertArch::JinaBertV2 => {
                    (0, 10_000.0, None, 0, 0, crate::rope::Scaling::None, false)
                }
            };

        let quantization = parse_quantization(root)?;
        let default_pooling = match root
            .get("emb_pooler")
            .or_else(|| root.get("classifier_pooling"))
            .and_then(Json::as_str)
        {
            Some("mean") => Pooling::Mean,
            Some("cls") => Pooling::Cls,
            _ => match arch {
                BertArch::Bert | BertArch::Roberta => Pooling::Cls,
                BertArch::NomicBert
                | BertArch::ModernBert
                | BertArch::JinaBertV2
                | BertArch::NeoBert
                | BertArch::EuroBert => Pooling::Mean,
            },
        };

        Ok(BertConfig {
            arch,
            hidden_size,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_size,
            vocab_size,
            max_position_embeddings,
            type_vocab_size,
            pad_token_id,
            pos_id_offset,
            layer_norm_eps,
            pre_norm,
            gelu,
            rotary_dim,
            rope_theta,
            local_rope_theta,
            global_attn_every_n_layers,
            local_attention,
            rope_scaling,
            rope_interleaved,
            default_pooling,
            normalize_by_default: !matches!(arch, BertArch::Bert | BertArch::Roberta),
            quantization,
        })
    }
}

pub(crate) fn parse_quantization(root: &Json) -> Result<Option<Quantization>> {
    let Some(q) = root.get("quantization").filter(|q| !q.is_null()) else {
        return Ok(None);
    };
    let gb = |o: &Json, what: &str| -> Result<(usize, u32)> {
        let g = o.get("group_size").and_then(Json::as_u64).and_then(|v| usize::try_from(v).ok());
        let b = o.get("bits").and_then(Json::as_u64).and_then(|v| u32::try_from(v).ok());
        g.zip(b).ok_or_else(|| cfg_err(format!("quantization{what} needs integer group_size and bits")))
    };
    if let Some(mode) = q.get("mode").and_then(Json::as_str)
        && mode != "affine"
    {
        return Err(Error::Unsupported(format!("quantization mode {mode:?}")));
    }
    let (group_size, bits) = gb(q, "")?;
    let mut overrides = HashMap::new();
    for (k, v) in q.as_object().unwrap_or(&[]) {
        match v {
            Json::Object(_) => {
                overrides.insert(k.clone(), Some(gb(v, &format!(".{k}"))?));
            }
            Json::Bool(false) => {
                overrides.insert(k.clone(), None);
            }
            _ => {}
        }
    }
    Ok(Some(Quantization { group_size, bits, overrides }))
}

/// Read SentenceTransformers `modules.json` / `1_Pooling/config.json` / `2_Dense` / `3_Dense` if
/// present, updating `default_pooling` and `normalize_by_default` and returning the ordered
/// post-pooling `Linear` projection chain.
pub(crate) fn discover_sentence_transformers(
    dir: &Path,
    default_pooling: &mut Pooling,
    normalize_by_default: &mut bool,
    device: Device,
) -> Result<Vec<Linear>> {
    let mut pool_cfg_path = dir.join("1_Pooling").join("config.json");
    let mut dense_dirs: Vec<std::path::PathBuf> = Vec::new();
    let mods_path = dir.join("modules.json");
    if mods_path.exists() {
        let bytes = std::fs::read(&mods_path).map_err(|e| Error::Io(format!("{}: {e}", mods_path.display())))?;
        if let Some(arr) = json::parse_bytes(&bytes)?.as_array() {
            for item in arr {
                let ty = item.get("type").and_then(Json::as_str).unwrap_or("");
                let rel = item.get("path").and_then(Json::as_str).unwrap_or("");
                if ty.ends_with("Pooling") && !rel.is_empty() {
                    pool_cfg_path = dir.join(rel).join("config.json");
                } else if ty.ends_with("Normalize") {
                    *normalize_by_default = true;
                } else if ty.ends_with("Dense") && !rel.is_empty() {
                    dense_dirs.push(dir.join(rel));
                }
            }
        }
    }
    if pool_cfg_path.exists() {
        let bytes = std::fs::read(&pool_cfg_path).map_err(|e| Error::Io(format!("{}: {e}", pool_cfg_path.display())))?;
        let pj = json::parse_bytes(&bytes)?;
        if pj.get("pooling_mode_mean_tokens").and_then(Json::as_bool) == Some(true)
            || pj.get("pooling_mode").and_then(Json::as_str) == Some("mean")
        {
            *default_pooling = Pooling::Mean;
        } else if pj.get("pooling_mode_cls_token").and_then(Json::as_bool) == Some(true)
            || pj.get("pooling_mode").and_then(Json::as_str) == Some("cls")
        {
            *default_pooling = Pooling::Cls;
        } else if pj.get("pooling_mode_lasttoken").and_then(Json::as_bool) == Some(true)
            || pj.get("pooling_mode").and_then(Json::as_str) == Some("lasttoken")
        {
            *default_pooling = Pooling::Last;
        }
    }
    let mut dense_layers = Vec::with_capacity(dense_dirs.len());
    for dd in dense_dirs {
        let st_path = dd.join("model.safetensors");
        if st_path.exists() {
            let dc_path = dd.join("config.json");
            if dc_path.exists() {
                let bytes = std::fs::read(&dc_path).map_err(|e| Error::Io(format!("{}: {e}", dc_path.display())))?;
                let dj = json::parse_bytes(&bytes)?;
                if let Some(act) = dj.get("activation_function").and_then(Json::as_str)
                    && !act.is_empty()
                    && !act.ends_with("Identity")
                {
                    return Err(Error::Unsupported(format!("Dense activation_function {act:?}")));
                }
            }
            let st = SafeTensors::open(&st_path, device)?;
            let w = st.get("linear.weight")?;
            let bias = if st.names().any(|n| n == "linear.bias") {
                Some(st.get("linear.bias")?)
            } else {
                None
            };
            dense_layers.push(Linear::Dense { w, bias });
        }
    }
    Ok(dense_layers)
}
