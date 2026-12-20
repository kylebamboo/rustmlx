//! Pre-load memory estimation (no weight mapping/allocation) and model bundle loading for the
//! multi-model router.

use super::chat::ChatRenderConfig;
use super::engine::SharedScheduler;
use super::lora_set::load_bank_entries;
use super::router::{LoadedBundle, ModelEntryConfig};
use super::spec::check_draft_arch;
use crate::kvcache::{KvCacheConfig, KvUse};
use crate::nn::{Config, LlamaModel};
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};
use std::path::Path;
use std::sync::Arc;

/// Estimate total resident unified memory (`weights + slots * kv`) **without** mapping or
/// allocating model weights, so loads that exceed `memory_budget_bytes` are refused before
/// macOS starts swapping.
pub(crate) fn estimate_model_bytes(cfg: &ModelEntryConfig) -> Result<u64> {
    if let Some(ov) = cfg.estimated_bytes_override {
        return Ok(ov);
    }
    let Some(path) = cfg.path.as_deref() else {
        return Err(Error::InvalidArgument(format!(
            "model {:?} has no path configured for dynamic loading",
            cfg.alias
        )));
    };
    let mut weight_bytes = estimate_path_weight_bytes(path)?;
    if let Some(draft) = cfg.draft_path.as_deref() {
        weight_bytes = weight_bytes.saturating_add(estimate_path_weight_bytes(draft)?);
    }
    weight_bytes = weight_bytes.saturating_add(vision_bytes(cfg.mmproj.is_some(), cfg.mmproj.as_deref())?);
    let kv_bytes = estimate_path_kv_bytes(path, cfg.serve.ctx_size, cfg.serve.slots, &cfg.serve.kv_config);
    Ok(weight_bytes.saturating_add(kv_bytes))
}

fn estimate_path_weight_bytes(path: &Path) -> Result<u64> {
    if path.is_file() {
        // Multi-shard GGUF (`*-00001-of-0000N.gguf`): sum all shards if present.
        if let Some(total) = sum_gguf_shards(path) {
            return Ok(total);
        }
        let meta = std::fs::metadata(path)
            .map_err(|e| Error::Io(format!("stat {}: {e}", path.display())))?;
        return Ok(meta.len());
    }
    if path.is_dir() {
        let mut total = 0u64;
        let rd = std::fs::read_dir(path)
            .map_err(|e| Error::Io(format!("read_dir {}: {e}", path.display())))?;
        for entry in rd.flatten() {
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) == Some("safetensors")
                && let Ok(m) = entry.metadata()
            {
                total = total.saturating_add(m.len());
            }
        }
        if total == 0 {
            return Err(Error::Format(format!(
                "no .safetensors weight files found in {}",
                path.display()
            )));
        }
        return Ok(total);
    }
    Err(Error::Io(format!("model path does not exist: {}", path.display())))
}

/// Size of `cfg.mmproj` (all shards; 0 without one); a missing file is an error.
pub(crate) fn mmproj_file_bytes(cfg: &ModelEntryConfig) -> Result<u64> {
    cfg.mmproj.as_deref().map_or(Ok(0), estimate_path_weight_bytes)
}

/// Bytes a vision projector adds: all shards of its file plus the media store budget (the projector
/// rows the store may keep, counted in full); 0 for a model without image input.
fn vision_bytes(has_media: bool, mmproj: Option<&Path>) -> Result<u64> {
    if !has_media {
        return Ok(0);
    }
    let file = mmproj.map_or(Ok(0), estimate_path_weight_bytes)?;
    Ok(file.saturating_add(crate::vision::DEFAULT_MEDIA_BUDGET as u64))
}

fn sum_gguf_shards(first: &Path) -> Option<u64> {
    let name = first.file_name()?.to_str()?;
    let idx = name.find("-00001-of-")?;
    let rest = &name[idx + "-00001-of-".len()..];
    let n_str = rest.strip_suffix(".gguf")?;
    let total_shards: usize = n_str.parse().ok()?;
    if total_shards <= 1 || total_shards > 256 {
        return None;
    }
    let dir = first.parent()?;
    let prefix = &name[..idx];
    let mut sum = 0u64;
    for i in 1..=total_shards {
        let shard = dir.join(format!("{prefix}-{i:05}-of-{total_shards:05}.gguf"));
        sum = sum.saturating_add(std::fs::metadata(&shard).ok()?.len());
    }
    Some(sum)
}

fn estimate_path_kv_bytes(path: &Path, ctx_size: usize, slots: usize, kv_cfg: &KvCacheConfig) -> u64 {
    let elem_bytes: u64 = match (kv_cfg.quant, kv_cfg.store_dtype) {
        (Some(_), _) => 1,
        (None, Some(crate::Dtype::F32)) => 4,
        (None, _) => 2,
    };
    let eff_ctx = kv_cfg
        .window
        .map_or(ctx_size, |w| w.saturating_add(kv_cfg.sinks).min(ctx_size)) as u64;
    // Safetensors directory: read `config.json` for exact layer / KV-head geometry.
    if path.is_dir()
        && let Ok(bytes) = std::fs::read(path.join("config.json"))
        && let Ok(j) = crate::json::parse_bytes(&bytes)
        && let Ok(c) = Config::from_json(&j)
    {
        let per_tok = (c.num_layers as u64)
            .saturating_mul(c.num_kv_heads as u64)
            .saturating_mul(c.head_dim as u64)
            .saturating_mul(2)
            .saturating_mul(elem_bytes);
        return per_tok.saturating_mul(eff_ctx).saturating_mul(slots as u64);
    }
    // GGUF: the KV geometry from the header (the file is mapped, never read into memory). The
    // fixed fallback only applies when the header lacks it.
    let per_tok = gguf_kv_elems_per_token(path).map_or(32 * 1024 * (elem_bytes / 2).max(1), |e| e.saturating_mul(elem_bytes));
    per_tok.saturating_mul(eff_ctx).saturating_mul(slots as u64)
}

/// K plus V elements one token adds to the cache, summed over layers, from a GGUF header:
/// MLA models (`attention.kv_lora_rank`) cache `kv_lora_rank + rope dims` per layer; others
/// `kv_heads * (key_length + value_length)` per layer, with per-layer `head_count_kv` arrays
/// summed. `None` when the header lacks the geometry.
fn gguf_kv_elems_per_token(path: &Path) -> Option<u64> {
    let g = crate::gguf::Gguf::open_header_only(path, crate::Device::Cpu).ok()?;
    let arch = g.get("general.architecture")?.as_str()?.to_string();
    let get = |k: &str| g.get(&format!("{arch}.{k}"));
    let int = |k: &str| get(k).and_then(crate::gguf::Value::as_u64);
    // Nanbeige runs its `block_count` blocks `num_loops` times, each pass with its own KV slots
    let loops = if arch == "nanbeige" { int("num_loops").unwrap_or(1).max(1) } else { 1 };
    let layers = int("block_count")?.saturating_mul(loops);
    if let Some(rank) = int("attention.kv_lora_rank") {
        let rope = int("rope.dimension_count").unwrap_or(64);
        // a per-layer `head_count_kv` array marks the layers that cache (Kimi-Linear: 0 is a KDA layer, whose state does not grow)
        let cached = match get("attention.head_count_kv").and_then(crate::gguf::Value::as_array).and_then(|a| a.to_u64s()) {
            Some(per_layer) => per_layer.iter().filter(|&&n| n > 0).count() as u64,
            None => layers,
        };
        return Some(cached.saturating_mul(rank.saturating_add(rope)));
    }
    let heads = int("attention.head_count")?;
    let key_len = int("attention.key_length").or_else(|| int("embedding_length").map(|d| d / heads.max(1)))?;
    let value_len = int("attention.value_length").unwrap_or(key_len);
    let kv_heads_total = match get("attention.head_count_kv") {
        None => heads.saturating_mul(layers),
        Some(v) => match (v.as_u64(), v.as_array()) {
            (Some(n), _) => n.saturating_mul(layers),
            (None, Some(a)) => array_sum(a)?,
            (None, None) => return None,
        },
    };
    Some(kv_heads_total.saturating_mul(key_len.saturating_add(value_len)))
}

/// Sum of an integer GGUF array (negative entries count as 0).
fn array_sum(a: &crate::gguf::ArrayValue) -> Option<u64> {
    use crate::gguf::ArrayValue as A;
    let s: u64 = match a {
        A::U8(v) => v.iter().map(|&x| u64::from(x)).sum(),
        A::U16(v) => v.iter().map(|&x| u64::from(x)).sum(),
        A::U32(v) => v.iter().map(|&x| u64::from(x)).sum(),
        A::U64(v) => v.iter().sum(),
        A::I8(v) => v.iter().map(|&x| u64::try_from(x).unwrap_or(0)).sum(),
        A::I16(v) => v.iter().map(|&x| u64::try_from(x).unwrap_or(0)).sum(),
        A::I32(v) => v.iter().map(|&x| u64::try_from(x).unwrap_or(0)).sum(),
        A::I64(v) => v.iter().map(|&x| u64::try_from(x).unwrap_or(0)).sum(),
        _ => return None,
    };
    Some(s)
}

/// Load a model + tokenizer (+ optional draft model) from disk and construct its [`LoadedBundle`].
pub(crate) fn load_model_bundle(
    cfg: &ModelEntryConfig,
    api_key: Option<String>,
    metrics_enabled: bool,
    wake_hook: Arc<dyn Fn() + Send + Sync>,
) -> Result<LoadedBundle> {
    let path = cfg.path.as_deref().ok_or_else(|| {
        Error::InvalidArgument(format!("model {:?} has no path configured", cfg.alias))
    })?;
    // MTP blocks are only loaded when MTP can run (not with `--mtp 0` or a draft model).
    let skip_mtp = cfg.serve.mtp_draft_k == Some(0) || cfg.draft_path.is_some();
    let (tok, mut model) = load_one(path, cfg.device, cfg.f32_residual, skip_mtp)?;
    model.attn_impl = cfg.attn_impl;
    model.matmul_impl = cfg.matmul_impl;
    model.exec_mode = cfg.exec_mode;
    let mmproj_bytes = mmproj_file_bytes(cfg)?;
    if let Some(mm) = cfg.mmproj.as_deref() {
        crate::vision::attach(&mut model, &tok, mm, cfg.exec_mode, cfg.image_tokens)?;
    }
    let draft = match cfg.draft_path.as_deref() {
        Some(dp) => {
            let (dtok, mut dm) = load_one(dp, cfg.device, cfg.f32_residual, true)?;
            dm.attn_impl = cfg.attn_impl;
            dm.matmul_impl = cfg.matmul_impl;
            dm.exec_mode = cfg.exec_mode;
            super::spec::check_draft_model(&model, &tok, &dm, Some(&dtok), cfg.serve.kv_config)?;
            Some(dm)
        }
        None => None,
    };
    build_loaded_bundle(cfg, model, draft, (tok, mmproj_bytes), api_key, metrics_enabled, wake_hook)
}

fn load_one(path: &Path, device: crate::Device, f32_residual: bool, skip_mtp: bool) -> Result<(Tokenizer, LlamaModel)> {
    let is_gguf = path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    if is_gguf {
        let g = crate::gguf::Gguf::open(path, device)?;
        g.check_arch()?;
        let tok = Tokenizer::from_gguf(&g)?;
        let m = g.load_model_with(crate::gguf::GgufLoadOptions { f32_residual, skip_mtp })?;
        Ok((tok, m))
    } else {
        let tok = Tokenizer::from_file(path.join("tokenizer.json"))?;
        let m = LlamaModel::load(path, device)?;
        Ok((tok, m))
    }
}

/// The entry's persistence config with `model_id` filled in when unset: persisted KV (slot files,
/// the disk prompt cache) is only valid for the same weights, so the identity covers the model
/// file and every startup adapter (with its scale); an in-memory model is identified by alias.
fn persist_for(cfg: &ModelEntryConfig) -> super::PersistConfig {
    let mut persist = cfg.serve.persist.clone();
    if persist.model_id.is_empty() {
        persist.model_id = match cfg.path.as_deref() {
            Some(p) => {
                let mut id = super::slot_store::file_identity(p);
                for l in &cfg.serve.lora {
                    id.push_str(&format!("+lora:{}@{}", super::slot_store::file_identity(Path::new(&l.path)), l.scale));
                }
                id
            }
            None => format!("in-memory:{}", cfg.alias),
        };
    }
    persist
}

/// Build a [`LoadedBundle`] from an already-loaded [`LlamaModel`] + [`Tokenizer`].
pub(crate) fn build_loaded_bundle(
    cfg: &ModelEntryConfig,
    model: LlamaModel,
    draft: Option<LlamaModel>,
    // the tokenizer and the size of the mmproj file(s), measured once by the caller (0 without one)
    (tok, mmproj_bytes): (Tokenizer, u64),
    api_key: Option<String>,
    metrics_enabled: bool,
    wake_hook: Arc<dyn Fn() + Send + Sync>,
) -> Result<LoadedBundle> {
    cfg.serve.validate()?;
    if let Some(dm) = draft.as_ref() {
        check_draft_arch(&model, dm, cfg.serve.kv_config)?;
    }
    if cfg.serve.persist.context_shift
        && let Some(why) = crate::kvcache::context_shift_unsupported(&model, &cfg.serve.kv_config)
    {
        return Err(Error::Unsupported(format!("--context-shift: {why}")));
    }
    if let Some(dir) = &cfg.serve.persist.slot_save_path {
        std::fs::create_dir_all(dir)
            .map_err(|e| Error::Io(format!("--slot-save-path {}: {e}", dir.display())))?;
    }
    let is_qwen4 = model.qwen4.is_some();
    let chat_render = Arc::new(ChatRenderConfig::build(
        &tok,
        is_qwen4,
        cfg.serve.jinja,
        cfg.serve.chat_template.as_deref(),
        cfg.serve.chat_template_kwargs.as_deref(),
    )?);
    let sched = SharedScheduler::new(
        cfg.alias.clone(),
        cfg.serve.ctx_size,
        cfg.serve.slots,
        cfg.serve.default_max_tokens,
        cfg.serve.reasoning_split,
        api_key,
        is_qwen4,
        model.exec_mode,
        chat_render,
    );
    sched.metrics.set_enabled(metrics_enabled);
    sched.set_max_queue_depth(cfg.max_queue_depth);
    sched.set_wake_hook(wake_hook);
    sched.set_persist(persist_for(cfg));
    super::media::attach_front(&sched, &model, &tok)?;
    if !cfg.serve.lora.is_empty() {
        if let Some(arch) = model.adapter_unsupported_arch() {
            return Err(Error::Unsupported(format!("--lora: LoRA adapters are not yet supported on {arch} models")));
        }
        if model.adapter.is_some() {
            return Err(Error::InvalidArgument(
                "serve: use either model.adapter or ServeConfig::lora (--lora), not both".into(),
            ));
        }
        let (entries, scales) =
            load_bank_entries(&model, &cfg.serve.lora, cfg.serve.lora_init_without_apply)?;
        sched.lora.install(entries, scales)?;
    }
    // a vision projector adds its file(s) (`mmproj_bytes`, sized once by the caller) and room for the
    // projector rows of recent images (the media store budget, counted in full). `media` is set
    // exactly when a projector was attached (`load_model_bundle` attaches whenever `mmproj` is set).
    let vision_bytes = if model.media.is_some() { mmproj_bytes.saturating_add(crate::vision::DEFAULT_MEDIA_BUDGET as u64) } else { 0 };
    let weight_bytes = ((model.weight_bytes() + draft.as_ref().map_or(0, LlamaModel::weight_bytes)) as u64).saturating_add(vision_bytes);
    let kv_per_slot = model
        .kv_estimate(
            cfg.serve.ctx_size,
            cfg.serve.ctx_size,
            &cfg.serve.kv_config,
            KvUse::MultiTurn,
        )
        .bytes as u64;
    let computed_bytes = weight_bytes.saturating_add(kv_per_slot.saturating_mul(cfg.serve.slots as u64));
    let memory_bytes = cfg.estimated_bytes_override.unwrap_or(computed_bytes);

    Ok(LoadedBundle {
        model,
        draft,
        tok: Arc::new(tok),
        sched,
        memory_bytes,
        norm_fixes: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A split mmproj is charged all its shards, a missing one is an error (not a silent 0), and
    /// the media store budget is the only other term.
    #[test]
    fn vision_bytes_sums_split_projectors_and_refuses_missing_ones() {
        let dir = std::env::temp_dir().join(format!("rustmlx-vision-bytes-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{e}"));
        let shard = |i: usize, n: usize| dir.join(format!("mm-{i:05}-of-{n:05}.gguf"));
        std::fs::write(shard(1, 2), vec![0u8; 1000]).unwrap_or_else(|e| panic!("{e}"));
        std::fs::write(shard(2, 2), vec![0u8; 500]).unwrap_or_else(|e| panic!("{e}"));
        let budget = crate::vision::DEFAULT_MEDIA_BUDGET as u64;
        assert_eq!(vision_bytes(true, Some(&shard(1, 2))).ok(), Some(1500 + budget));
        assert_eq!(vision_bytes(true, None).ok(), Some(budget));
        assert_eq!(vision_bytes(false, Some(&shard(1, 2))).ok(), Some(0));
        assert!(vision_bytes(true, Some(&dir.join("absent.gguf"))).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Kimi-Linear caches latent K/V on its MLA layers only: the tiny fixture has 2 of 8
    /// (`kv_lora_rank` 12 + 4 rope dimensions each).
    #[test]
    fn mla_kv_budget_counts_only_the_layers_that_cache() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/kimi_linear_tiny/model.gguf");
        assert_eq!(gguf_kv_elems_per_token(&path), Some(2 * (12 + 4)));
    }

    /// Nanbeige runs its 3 blocks twice with 6 KV slots (2 KV heads, key + value 16 + 16): the header estimate and
    /// the loaded model's estimate both count 6 layers.
    #[test]
    fn looped_model_kv_budget_counts_every_loop() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/nanbeige_tiny/model.gguf");
        assert_eq!(gguf_kv_elems_per_token(&path), Some(6 * 2 * 32));
        let m = crate::gguf::Gguf::open(&path, crate::Device::Cpu).and_then(|g| g.load_model()).unwrap_or_else(|e| panic!("{e}"));
        let est = m.kv_estimate(8, 64, &KvCacheConfig::default(), crate::kvcache::KvUse::PromptThenDecode);
        assert_eq!(est.bytes_per_token, 6 * 2 * 32 * 2);
    }
}
