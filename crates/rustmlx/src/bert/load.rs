//! SafeTensors (`config.json` + SentenceTransformers `modules.json` / `1_Pooling`) and GGUF
//! (`general.architecture = "bert"` / `"nomic-bert"`) loaders for [`BertModel`].

use super::{
    BertArch, BertConfig, BertFfn, BertLayer, BertModel, GeluKind, LayerNorm, Pooling,
};
use crate::gguf::{Gguf, SUPPORTED_QUANT, Value};
use crate::json::{self, Json};
use crate::nn::{Embedding, Linear, Projections, Quantization, Weights};
use crate::safetensors::SafeTensors;
use crate::{Array, Device, Dtype, Error, GgufFormat, GgufWeight, MatmulImpl, Result};
use std::collections::HashMap;
use std::path::Path;

fn cfg_err(m: impl std::fmt::Display) -> Error {
    Error::Format(format!("BERT config.json: {m}"))
}

fn md_err(m: impl std::fmt::Display) -> Error {
    Error::Format(format!("GGUF BERT metadata: {m}"))
}

impl BertConfig {
    /// Parse a Hugging Face `bert` or `nomic_bert` `config.json`.
    pub fn from_json(root: &Json) -> Result<BertConfig> {
        let mt = root
            .get("model_type")
            .and_then(Json::as_str)
            .ok_or_else(|| cfg_err("missing string model_type"))?;
        let arch = match mt {
            "bert" => BertArch::Bert,
            "nomic_bert" | "nomic-bert" => BertArch::NomicBert,
            other => {
                return Err(Error::Unsupported(format!(
                    "BERT loader does not support model_type {other:?} (supported: \"bert\", \"nomic_bert\")"
                )));
            }
        };
        let int = |k: &str| root.get(k).and_then(Json::as_u64).and_then(|v| usize::try_from(v).ok());
        let int2 = |a: &str, b: &str| int(a).or_else(|| int(b));
        let hidden_size = int2("hidden_size", "n_embd").filter(|&x| x > 0).ok_or_else(|| cfg_err("missing hidden_size / n_embd"))?;
        let num_layers = int2("num_hidden_layers", "n_layer").filter(|&x| x > 0).ok_or_else(|| cfg_err("missing num_hidden_layers / n_layer"))?;
        let num_heads = int2("num_attention_heads", "n_head").filter(|&x| x > 0).ok_or_else(|| cfg_err("missing num_attention_heads / n_head"))?;
        if !hidden_size.is_multiple_of(num_heads) {
            return Err(cfg_err(format!("hidden_size {hidden_size} is not divisible by num_attention_heads {num_heads}")));
        }
        let head_dim = int("head_dim").unwrap_or(hidden_size / num_heads);
        let num_kv_heads = int("num_key_value_heads").unwrap_or(num_heads);
        if num_kv_heads == 0 || !num_heads.is_multiple_of(num_kv_heads) {
            return Err(cfg_err(format!("num_key_value_heads {num_kv_heads} must divide num_attention_heads {num_heads}")));
        }
        let intermediate_size = int2("intermediate_size", "n_inner")
            .unwrap_or(4 * hidden_size);
        if intermediate_size == 0 {
            return Err(cfg_err("intermediate_size must be > 0"));
        }
        let vocab_size = int("vocab_size").filter(|&x| x > 0).ok_or_else(|| cfg_err("missing vocab_size"))?;
        let max_position_embeddings = int2("max_position_embeddings", "n_positions").unwrap_or(512);
        let type_vocab_size = int("type_vocab_size").unwrap_or(2);
        let layer_norm_eps = root
            .get("layer_norm_eps")
            .or_else(|| root.get("layer_norm_epsilon"))
            .and_then(Json::as_f64)
            .unwrap_or(1e-12) as f32;

        if let Some(pet) = root.get("position_embedding_type").and_then(Json::as_str)
            && pet != "absolute"
            && arch == BertArch::Bert
        {
            return Err(Error::Unsupported(format!("BERT position_embedding_type {pet:?}")));
        }
        if root.get("prenorm").and_then(Json::as_bool) == Some(true) {
            return Err(Error::Unsupported("nomic_bert prenorm = true is not supported".into()));
        }
        if root.get("parallel_block").and_then(Json::as_bool) == Some(true) {
            return Err(Error::Unsupported("nomic_bert parallel_block = true is not supported".into()));
        }
        if root.get("causal").and_then(Json::as_bool) == Some(true)
            || root.get("is_decoder").and_then(Json::as_bool) == Some(true)
        {
            return Err(Error::Unsupported("causal / decoder BERT is not supported".into()));
        }
        if root.get("rotary_emb_scale_base").is_some_and(|v| !v.is_null()) {
            return Err(Error::Unsupported("nomic_bert XPos rotary_emb_scale_base is not supported".into()));
        }

        let gelu = match arch {
            BertArch::Bert => match root.get("hidden_act").and_then(Json::as_str) {
                None | Some("gelu") => GeluKind::Erf,
                Some("gelu_new" | "gelu_pytorch_tanh" | "gelu_fast") => GeluKind::Tanh,
                Some(other) => return Err(Error::Unsupported(format!("BERT hidden_act {other:?}"))),
            },
            BertArch::NomicBert => {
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
        };

        let (rotary_dim, rope_theta, rope_scaling, rope_interleaved) = if arch == BertArch::NomicBert {
            let frac = root.get("rotary_emb_fraction").and_then(Json::as_f64).unwrap_or(1.0);
            let rd = if frac == 0.0 { 0 } else { crate::rope::rotary_dim(head_dim, frac)? };
            let theta = root
                .get("rotary_emb_base")
                .or_else(|| root.get("rope_theta"))
                .and_then(Json::as_f64)
                .unwrap_or(10_000.0);
            let interleaved = root.get("rotary_emb_interleaved").and_then(Json::as_bool).unwrap_or(false);
            let scaling = if let Some(f) = root.get("rotary_scaling_factor").filter(|v| !v.is_null()) {
                let factor = f.as_f64().filter(|&x| x.is_finite() && x > 0.0).ok_or_else(|| cfg_err("rotary_scaling_factor must be > 0"))?;
                let trained = int("max_trained_positions").unwrap_or(2048) as f64;
                crate::rope::Scaling::Dynamic { factor, max_position_embeddings: trained }
            } else {
                crate::rope::scaling_from_config(root)?
            };
            if rd > 0 {
                crate::rope::check_dims(&scaling, rd)?;
            }
            (rd, theta, scaling, interleaved)
        } else {
            (0, 10_000.0, crate::rope::Scaling::None, false)
        };

        let quantization = parse_quantization(root)?;
        let default_pooling = match arch {
            BertArch::Bert => Pooling::Cls,
            BertArch::NomicBert => Pooling::Mean,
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
            layer_norm_eps,
            gelu,
            rotary_dim,
            rope_theta,
            rope_scaling,
            rope_interleaved,
            default_pooling,
            normalize_by_default: arch == BertArch::NomicBert,
            quantization,
        })
    }
}

fn parse_quantization(root: &Json) -> Result<Option<Quantization>> {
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

/// Read SentenceTransformers `modules.json` / `1_Pooling/config.json` / `2_Dense` if present.
fn discover_sentence_transformers(dir: &Path, cfg: &mut BertConfig, device: Device) -> Result<Option<Linear>> {
    let mut pool_cfg_path = dir.join("1_Pooling").join("config.json");
    let mut dense_dir: Option<std::path::PathBuf> = None;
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
                    cfg.normalize_by_default = true;
                } else if ty.ends_with("Dense") && !rel.is_empty() {
                    dense_dir = Some(dir.join(rel));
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
            cfg.default_pooling = Pooling::Mean;
        } else if pj.get("pooling_mode_cls_token").and_then(Json::as_bool) == Some(true)
            || pj.get("pooling_mode").and_then(Json::as_str) == Some("cls")
        {
            cfg.default_pooling = Pooling::Cls;
        } else if pj.get("pooling_mode_lasttoken").and_then(Json::as_bool) == Some(true)
            || pj.get("pooling_mode").and_then(Json::as_str) == Some("lasttoken")
        {
            cfg.default_pooling = Pooling::Last;
        }
    }
    if let Some(dd) = dense_dir {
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
                    return Err(Error::Unsupported(format!("2_Dense activation_function {act:?}")));
                }
            }
            let st = SafeTensors::open(&st_path, device)?;
            let w = st.get("linear.weight")?;
            let bias = if st.names().any(|n| n == "linear.bias") { Some(st.get("linear.bias")?) } else { None };
            return Ok(Some(Linear::Dense { w, bias }));
        }
    }
    Ok(None)
}

impl BertModel {
    /// Load a Hugging Face / SentenceTransformers / MLX `bert` or `nomic_bert` directory.
    pub fn load(dir: impl AsRef<Path>, device: Device) -> Result<BertModel> {
        let dir = dir.as_ref();
        let cfg_path = dir.join("config.json");
        let text = std::fs::read(&cfg_path).map_err(|e| Error::Io(format!("{}: {e}", cfg_path.display())))?;
        let mut config = BertConfig::from_json(&json::parse_bytes(&text)?)?;
        let dense_out = discover_sentence_transformers(dir, &mut config, device)?;
        let w = Weights::open_dir(dir, device)?;
        let mut model = Self::from_weights(config, &w, device)?;
        if model.dense_out.is_none() {
            model.dense_out = dense_out;
        }
        Ok(model)
    }

    /// Build a [`BertModel`] from pre-opened [`Weights`] (SafeTensors or GGUF-mapped names).
    pub fn from_weights(config: BertConfig, w: &Weights, device: Device) -> Result<BertModel> {
        let g = config.quantization.as_ref();
        let p = if w.contains("bert.embeddings.word_embeddings.weight") { "bert." } else { "" };
        let load_ln = |base: &str| -> Result<LayerNorm> {
            let wn = format!("{base}.weight");
            let bn = format!("{base}.bias");
            let (weight, bias) = if w.contains(&wn) {
                (w.get(&wn)?, w.get(&bn)?)
            } else {
                (w.get(&format!("{base}.gamma"))?, w.get(&format!("{base}.beta"))?)
            };
            if weight.shape() != [config.hidden_size] || bias.shape() != [config.hidden_size] {
                return Err(Error::Format(format!(
                    "{base} has shapes {:?}/{:?}, expected [{}]",
                    weight.shape(),
                    bias.shape(),
                    config.hidden_size
                )));
            }
            Ok(LayerNorm { weight, bias, eps: config.layer_norm_eps })
        };
        let lin = |name: &str| Linear::load(w, name, g);

        let word_embeddings = Embedding(lin(&format!("{p}embeddings.word_embeddings"))?, false);
        if word_embeddings.linear().out_features() != config.vocab_size
            || word_embeddings.linear().in_features() != config.hidden_size
        {
            return Err(Error::Format(format!(
                "word_embeddings is [{}, {}], expected [{}, {}]",
                word_embeddings.linear().out_features(),
                word_embeddings.linear().in_features(),
                config.vocab_size,
                config.hidden_size
            )));
        }

        let position_embeddings = match config.arch {
            BertArch::Bert => {
                let pe = w.get(&format!("{p}embeddings.position_embeddings.weight"))?;
                if pe.shape() != [config.max_position_embeddings, config.hidden_size] {
                    return Err(Error::Format(format!(
                        "position_embeddings is {:?}, expected [{}, {}]",
                        pe.shape(),
                        config.max_position_embeddings,
                        config.hidden_size
                    )));
                }
                Some(pe)
            }
            BertArch::NomicBert => None,
        };

        let tt_name = format!("{p}embeddings.token_type_embeddings.weight");
        let token_type_embeddings = if config.type_vocab_size > 0 && w.contains(&tt_name) {
            let tt = w.get(&tt_name)?;
            if tt.shape() != [config.type_vocab_size, config.hidden_size] {
                return Err(Error::Format(format!(
                    "token_type_embeddings is {:?}, expected [{}, {}]",
                    tt.shape(),
                    config.type_vocab_size,
                    config.hidden_size
                )));
            }
            Some(tt)
        } else {
            None
        };

        let embed_norm = match config.arch {
            BertArch::Bert => load_ln(&format!("{p}embeddings.LayerNorm"))?,
            BertArch::NomicBert => {
                if w.contains(&format!("{p}emb_ln.weight")) || w.contains(&format!("{p}emb_ln.gamma")) {
                    load_ln(&format!("{p}emb_ln"))?
                } else {
                    load_ln(&format!("{p}embeddings.LayerNorm"))?
                }
            }
        };

        let q_dim = config.num_heads * config.head_dim;
        let kv_dim = config.num_kv_heads * config.head_dim;
        let mut layers = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            let layer = match config.arch {
                BertArch::Bert => {
                    let lp = format!("{p}encoder.layer.{i}");
                    let qkv_fused = format!("{lp}.attention.self.qkv");
                    let qkv = if w.contains(&format!("{qkv_fused}.weight")) {
                        let l_qkv = lin(&qkv_fused)?;
                        if l_qkv.in_features() != config.hidden_size || l_qkv.out_features() != q_dim + 2 * kv_dim {
                            return Err(Error::Format(format!("{qkv_fused} has invalid shape")));
                        }
                        Projections::Fused { layer: l_qkv, sizes: vec![q_dim, kv_dim, kv_dim] }
                    } else {
                        Projections::new(vec![
                            lin(&format!("{lp}.attention.self.query"))?,
                            lin(&format!("{lp}.attention.self.key"))?,
                            lin(&format!("{lp}.attention.self.value"))?,
                        ])?
                    };
                    BertLayer {
                        qkv,
                        o: lin(&format!("{lp}.attention.output.dense"))?,
                        attn_norm: load_ln(&format!("{lp}.attention.output.LayerNorm"))?,
                        ffn: BertFfn::Gelu {
                            up: lin(&format!("{lp}.intermediate.dense"))?,
                            down: lin(&format!("{lp}.output.dense"))?,
                            kind: config.gelu,
                        },
                        ffn_norm: load_ln(&format!("{lp}.output.LayerNorm"))?,
                    }
                }
                BertArch::NomicBert => {
                    let lp = format!("{p}encoder.layers.{i}");
                    let wqkv_name = format!("{lp}.attn.Wqkv");
                    let qkv = if w.contains(&format!("{wqkv_name}.weight")) {
                        let l_qkv = lin(&wqkv_name)?;
                        if l_qkv.in_features() != config.hidden_size || l_qkv.out_features() != q_dim + 2 * kv_dim {
                            return Err(Error::Format(format!("{wqkv_name} has invalid shape")));
                        }
                        Projections::Fused { layer: l_qkv, sizes: vec![q_dim, kv_dim, kv_dim] }
                    } else {
                        Projections::new(vec![
                            lin(&format!("{lp}.attn.q_proj"))?,
                            lin(&format!("{lp}.attn.k_proj"))?,
                            lin(&format!("{lp}.attn.v_proj"))?,
                        ])?
                    };
                    // nomic-bert: fc11 = FFN_UP, fc12 = FFN_GATE (receives silu!), fc2 = FFN_DOWN
                    BertLayer {
                        qkv,
                        o: lin(&format!("{lp}.attn.out_proj"))?,
                        attn_norm: load_ln(&format!("{lp}.norm1"))?,
                        ffn: BertFfn::SwiGlu {
                            gate: lin(&format!("{lp}.mlp.fc12"))?,
                            up: lin(&format!("{lp}.mlp.fc11"))?,
                            down: lin(&format!("{lp}.mlp.fc2"))?,
                        },
                        ffn_norm: load_ln(&format!("{lp}.norm2"))?,
                    }
                }
            };
            layers.push(layer);
        }

        let dense_out = if w.contains("dense_2.weight") { Some(lin("dense_2")?) } else { None };
        Ok(BertModel {
            config,
            word_embeddings,
            position_embeddings,
            token_type_embeddings,
            embed_norm,
            layers,
            dense_out,
            device,
            matmul_impl: MatmulImpl::Exact,
            exec_mode: crate::ExecMode::Exact,
        })
    }

    /// Load a `bert` or `nomic-bert` encoder from an opened [`Gguf`] file.
    pub fn from_gguf(g: &Gguf) -> Result<BertModel> {
        let arch_name = g
            .get("general.architecture")
            .and_then(Value::as_str)
            .ok_or_else(|| md_err("missing general.architecture"))?;
        let arch = match arch_name {
            "bert" => BertArch::Bert,
            "nomic-bert" => BertArch::NomicBert,
            other => {
                return Err(Error::Unsupported(format!(
                    "BertModel::from_gguf does not support architecture {other:?} (supported: \"bert\", \"nomic-bert\")"
                )));
            }
        };
        let usize_k = |s: &str| -> Result<Option<usize>> {
            let key = format!("{arch_name}.{s}");
            match g.get(&key) {
                None => Ok(None),
                Some(v) => v
                    .as_u64()
                    .and_then(|x| usize::try_from(x).ok())
                    .map(Some)
                    .ok_or_else(|| md_err(format!("{key} must be a non-negative integer"))),
            }
        };
        let need_k = |s: &str| usize_k(s)?.filter(|&x| x > 0).ok_or_else(|| md_err(format!("missing {arch_name}.{s}")));
        let hidden_size = need_k("embedding_length")?;
        let num_layers = need_k("block_count")?;
        let num_heads = need_k("attention.head_count")?;
        let num_kv_heads = usize_k("attention.head_count_kv")?.unwrap_or(num_heads);
        if !hidden_size.is_multiple_of(num_heads) || num_kv_heads == 0 || !num_heads.is_multiple_of(num_kv_heads) {
            return Err(md_err("invalid head_count / head_count_kv / embedding_length"));
        }
        let head_dim = usize_k("attention.key_length")?.unwrap_or(hidden_size / num_heads);
        let intermediate_size = need_k("feed_forward_length")?;
        let max_position_embeddings = need_k("context_length")?;
        let eps_key = format!("{arch_name}.attention.layer_norm_epsilon");
        let layer_norm_eps = g
            .get(&eps_key)
            .and_then(Value::as_f64)
            .ok_or_else(|| md_err(format!("missing {eps_key}")))? as f32;
        if g.get(&format!("{arch_name}.attention.causal")).and_then(Value::as_bool) == Some(true) {
            return Err(Error::Unsupported(format!("{arch_name}.attention.causal = true")));
        }

        let emb_info = g
            .info("token_embd.weight")
            .ok_or_else(|| Error::Format("GGUF BERT: missing token_embd.weight".into()))?;
        let vocab_size = usize_k("vocab_size")?
            .or_else(|| emb_info.dims.get(1).copied())
            .ok_or_else(|| md_err("cannot determine vocab_size"))?;
        let type_vocab_size = g
            .get("tokenizer.ggml.token_type_count")
            .and_then(Value::as_u64)
            .and_then(|x| usize::try_from(x).ok())
            .or_else(|| g.info("token_types.weight").and_then(|t| t.shape().first().copied()))
            .unwrap_or(0);

        let default_pooling = match g.get(&format!("{arch_name}.pooling_type")).and_then(Value::as_u64) {
            Some(0) => Pooling::None,
            Some(1) => Pooling::Mean,
            Some(2) => Pooling::Cls,
            Some(3) => Pooling::Last,
            Some(other) => return Err(Error::Unsupported(format!("{arch_name}.pooling_type = {other}"))),
            None => match arch {
                BertArch::Bert => Pooling::Cls,
                BertArch::NomicBert => Pooling::Mean,
            },
        };

        let (rotary_dim, rope_theta) = if arch == BertArch::NomicBert {
            let rd = usize_k("rope.dimension_count")?.unwrap_or(head_dim);
            if rd == 0 || !rd.is_multiple_of(2) || rd > head_dim {
                return Err(md_err(format!("invalid rope.dimension_count {rd} for head_dim {head_dim}")));
            }
            let theta = g
                .get(&format!("{arch_name}.rope.freq_base"))
                .and_then(Value::as_f64)
                .unwrap_or(10_000.0);
            if let Some(st) = g.get(&format!("{arch_name}.rope.scaling.type")).and_then(Value::as_str)
                && st != "none"
            {
                return Err(Error::Unsupported(format!("GGUF {arch_name} rope.scaling.type = {st:?}")));
            }
            (rd, theta)
        } else {
            (0, 10_000.0)
        };

        let act = emb_info.ty.dtype().unwrap_or(Dtype::F32);
        let mut arrays: HashMap<String, Array> = HashMap::new();
        let mut quantised: HashMap<String, GgufWeight> = HashMap::new();
        for t in g.tensors() {
            // Skip optional classification/reranker heads in BERT GGUFs.
            if t.name.starts_with("cls.") {
                continue;
            }
            let Some(hf) = gguf_bert_hf_name(arch, &t.name, num_layers) else {
                return Err(Error::Unsupported(format!(
                    "GGUF {arch_name} tensor {:?} has no counterpart in BertModel",
                    t.name
                )));
            };
            if t.ty.dtype().is_none() {
                let fmt = GgufFormat::from_ggml_type(t.ty.id()).ok_or_else(|| {
                    Error::Unsupported(format!(
                        "GGUF tensor {:?} is {}: supported quantised types are {SUPPORTED_QUANT}",
                        t.name,
                        t.ty.name()
                    ))
                })?;
                let shape = t.shape();
                if shape.len() != 2 {
                    return Err(Error::Unsupported(format!("GGUF quantised tensor {:?} of shape {shape:?}", t.name)));
                }
                let raw = g.raw_bytes(&t.name)?;
                quantised.insert(hf, GgufWeight::from_blocks(&raw, fmt, &shape, g.device())?);
            } else {
                arrays.insert(hf, g.array(&t.name)?.try_astype(act)?);
            }
        }
        if !quantised.is_empty() && !arrays.is_empty() {
            for a in arrays.values_mut() {
                *a = a.try_copy()?;
            }
            let refs: Vec<&Array> = arrays.values().collect();
            crate::eval(&refs)?;
        }
        let config = BertConfig {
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
            layer_norm_eps,
            // llama.cpp `bert.cpp` executes `LLM_FFN_GELU` (`tanh`-approximated GELU).
            gelu: GeluKind::Tanh,
            rotary_dim,
            rope_theta,
            rope_scaling: crate::rope::Scaling::None,
            rope_interleaved: false,
            default_pooling,
            normalize_by_default: true,
            quantization: None,
        };
        Self::from_weights(config, &Weights::from_parts(arrays, quantised), g.device())
    }
}

fn gguf_bert_hf_name(arch: BertArch, gguf: &str, layers: usize) -> Option<String> {
    let (base, suffix) = gguf.rsplit_once('.')?;
    if suffix != "weight" && suffix != "bias" {
        return None;
    }
    match base {
        "token_embd" => return Some(format!("embeddings.word_embeddings.{suffix}")),
        "position_embd" if arch == BertArch::Bert => return Some(format!("embeddings.position_embeddings.{suffix}")),
        "token_types" => return Some(format!("embeddings.token_type_embeddings.{suffix}")),
        "token_embd_norm" => {
            return Some(match arch {
                BertArch::Bert => format!("embeddings.LayerNorm.{suffix}"),
                BertArch::NomicBert => format!("emb_ln.{suffix}"),
            });
        }
        "dense_2" => return Some(format!("dense_2.{suffix}")),
        _ => {}
    }
    let rest = base.strip_prefix("blk.")?;
    let (l_str, part) = rest.split_once('.')?;
    let i = l_str.parse::<usize>().ok().filter(|&i| i < layers && l_str == i.to_string())?;
    match arch {
        BertArch::Bert => {
            let m = match part {
                "attn_qkv" => "attention.self.qkv",
                "attn_q" => "attention.self.query",
                "attn_k" => "attention.self.key",
                "attn_v" => "attention.self.value",
                "attn_output" => "attention.output.dense",
                "attn_output_norm" => "attention.output.LayerNorm",
                "ffn_up" => "intermediate.dense",
                "ffn_down" => "output.dense",
                "layer_output_norm" => "output.LayerNorm",
                _ => return None,
            };
            Some(format!("encoder.layer.{i}.{m}.{suffix}"))
        }
        BertArch::NomicBert => {
            let m = match part {
                "attn_qkv" => "attn.Wqkv",
                "attn_q" => "attn.q_proj",
                "attn_k" => "attn.k_proj",
                "attn_v" => "attn.v_proj",
                "attn_output" => "attn.out_proj",
                "attn_output_norm" => "norm1",
                "ffn_up" => "mlp.fc11",
                "ffn_gate" => "mlp.fc12",
                "ffn_down" => "mlp.fc2",
                "layer_output_norm" => "norm2",
                _ => return None,
            };
            Some(format!("encoder.layers.{i}.{m}.{suffix}"))
        }
    }
}
