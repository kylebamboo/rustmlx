//! Zero-crate JSON configuration loader (`--models-config models.json`) for the multi-model router.

use super::batch_prefill::ServeProfile;
use super::router::{ModelEntryConfig, RouterConfig};
use super::{LoraSpec, ServeConfig};
use crate::json::{self, Json};
use crate::{AttnImpl, Device, Error, ExecMode, MatmulImpl, Result};
use std::path::{Path, PathBuf};

/// Parsed multi-model router configuration file.
#[derive(Clone, Debug)]
pub struct LoadedRouterFile {
    pub router: RouterConfig,
    pub models: Vec<ModelEntryConfig>,
}

/// Parse a binary byte size string (`123`, `64K`, `512M`, `48G`, `1T`).
pub fn parse_byte_size(s: &str) -> Option<u64> {
    let s = s.trim();
    let (num, mul) = match s.char_indices().last()? {
        (i, 'k' | 'K') => (&s[..i], 1u64 << 10),
        (i, 'm' | 'M') => (&s[..i], 1 << 20),
        (i, 'g' | 'G') => (&s[..i], 1 << 30),
        (i, 't' | 'T') => (&s[..i], 1 << 40),
        _ => (s, 1),
    };
    num.trim().parse::<u64>().ok()?.checked_mul(mul)
}

/// Read and parse a `--models-config` JSON file.
pub fn load_router_config_file(path: &Path) -> Result<LoadedRouterFile> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| Error::Io(format!("read --models-config {}: {e}", path.display())))?;
    parse_router_config_json(&text)
}

/// Parse a router JSON configuration string.
pub fn parse_router_config_json(text: &str) -> Result<LoadedRouterFile> {
    let root = json::parse(text).map_err(|e| Error::Format(format!("invalid models config JSON: {e:?}")))?;
    let mut router = RouterConfig::default();
    if let Some(h) = opt_str(&root, "host")? {
        router.host = h;
    }
    if let Some(p) = opt_usize(&root, "port")? {
        router.port = u16::try_from(p).map_err(|_| Error::InvalidArgument(format!("invalid port {p}")))?;
    }
    if let Some(k) = opt_str(&root, "api_key")? {
        router.api_key = Some(k);
    }
    if let Some(m) = opt_bool(&root, "metrics")? {
        router.metrics = m;
    }
    if let Some(d) = opt_str(&root, "default_model")? {
        router.default_model = Some(d);
    }
    if let Some(al) = opt_bool(&root, "auto_load")? {
        router.auto_load = al;
    }
    if let Some(mb) = root.get("memory_budget").filter(|v| !v.is_null()) {
        router.memory_budget_bytes = Some(parse_bytes_json(mb, "memory_budget")?);
    }

    let mut base = ModelEntryConfig::from_serve("", None, ServeConfig::default());
    if let Some(defs) = root.get("defaults").filter(|v| !v.is_null()) {
        if defs.get("mmproj").is_some_and(|v| !v.is_null()) {
            return Err(Error::InvalidArgument("\"mmproj\" is a per-model field: set it on each model, not under \"defaults\"".into()));
        }
        apply_model_fields(&mut base, defs)?;
    }

    let arr = root
        .get("models")
        .and_then(Json::as_array)
        .ok_or_else(|| Error::InvalidArgument("models config requires a \"models\" array".into()))?;
    if arr.is_empty() {
        return Err(Error::InvalidArgument("\"models\" array must not be empty".into()));
    }

    let mut models = Vec::with_capacity(arr.len());
    let mut seen = std::collections::HashSet::new();
    for (idx, item) in arr.iter().enumerate() {
        let mut entry = base.clone();
        apply_model_fields(&mut entry, item)?;
        let own_limits = ["image_min_tokens", "image_max_tokens"].iter().any(|k| item.get(k).is_some_and(|v| !v.is_null()));
        let path_str = opt_str(item, "path")?.ok_or_else(|| {
            Error::InvalidArgument(format!("models[{idx}] is missing required string \"path\""))
        })?;
        let p = PathBuf::from(&path_str);
        let alias = opt_str(item, "alias")?.unwrap_or_else(|| default_alias_from_path(&p));
        if alias.is_empty() {
            return Err(Error::InvalidArgument(format!("models[{idx}] alias must not be empty")));
        }
        if !seen.insert(alias.clone()) {
            return Err(Error::InvalidArgument(format!("duplicate model alias {alias:?}")));
        }
        entry.alias = alias.clone();
        entry.serve.alias = alias;
        entry.path = Some(p);
        if entry.mmproj.is_none() {
            if own_limits {
                return Err(Error::InvalidArgument(format!("models[{idx}]: image_min_tokens / image_max_tokens need \"mmproj\"")));
            }
            // limits inherited from "defaults" only apply to models that have a projector
            entry.image_tokens = (None, None);
        }
        entry.serve.validate()?;
        models.push(entry);
    }
    Ok(LoadedRouterFile { router, models })
}

/// Command-line flags that `rustmlx serve --models-config` applies on top of the file.
const MODELS_CONFIG_CLI_FLAGS: &[&str] =
    &["--models-config", "--host", "-p", "--port", "--api-key", "--metrics", "--memory-budget", "--prefetch", "--no-mmap"];

/// The `--models-config` model field a `rustmlx serve` flag corresponds to, if the file has one.
fn models_config_field(flag: &str) -> Option<&'static str> {
    Some(match flag {
        "-m" | "--model" => "models[].path",
        "--alias" => "models[].alias",
        "-np" | "--slots" | "--parallel" => "slots",
        "-c" | "--ctx-size" => "ctx_size",
        "--prefill-chunk" => "prefill_chunk",
        "--coop-prefill-chunk" => "coop_prefill_chunk",
        "-n" | "--max-tokens" => "max_tokens",
        "--profile" => "profile",
        "--jinja" | "--no-jinja" => "jinja",
        "--chat-template" | "--chat-template-file" => "chat_template",
        "--chat-template-kwargs" => "chat_template_kwargs",
        "--reasoning-format" => "reasoning_format",
        "-md" | "--model-draft" | "--draft-model" => "draft_model",
        "-mm" | "--mmproj" => "mmproj",
        "--image-min-tokens" => "image_min_tokens",
        "--image-max-tokens" => "image_max_tokens",
        "--kv-dtype" => "kv_dtype",
        "--kv-quant" => "kv_quant",
        "--kv-window" => "kv_window",
        "--kv-sinks" => "kv_sinks",
        "--attn" => "attn",
        "--matmul" => "matmul",
        "--exact" | "--t2" => "exact",
        "--cpu" => "cpu",
        "--f32-residual" => "f32_residual",
        "--mtp" | "--no-mtp" => "mtp_draft_k",
        "--lora" | "--adapter" | "--lora-scaled" => "lora",
        _ => return None,
    })
}

/// Refuse `rustmlx serve` command-line `flags` (names as typed, without `=value`) that
/// `--models-config` mode would not apply: only `--host`, `--port`, `--api-key`, `--metrics` and
/// `--memory-budget` override the file. The error names each flag and its file field, if any.
pub fn check_models_config_cli_flags<'a>(flags: impl IntoIterator<Item = &'a str>) -> Result<()> {
    let (mut seen, mut bad) = (Vec::new(), Vec::new());
    for flag in flags {
        if MODELS_CONFIG_CLI_FLAGS.contains(&flag) || seen.contains(&flag) {
            continue;
        }
        seen.push(flag);
        bad.push(match models_config_field(flag) {
            Some(field) if field.starts_with("models[]") => format!("{flag} (set \"{field}\" in the file)"),
            Some(field) => format!("{flag} (set \"{field}\" in the file, per model or under \"defaults\")"),
            None => format!("{flag} (no --models-config equivalent)"),
        });
    }
    if bad.is_empty() {
        return Ok(());
    }
    Err(Error::InvalidArgument(format!(
        "with --models-config only --host, --port, --api-key, --metrics, --memory-budget, --prefetch and --no-mmap apply on the command line; \
         refusing {}",
        bad.join(", ")
    )))
}

/// A `-m` model spec: `[ALIAS=]PATH[,mmproj=PATH]` as `(alias, path, mmproj)`. The `,mmproj=`
/// suffix gives the model image input (a vision projector GGUF).
pub fn parse_model_spec(spec: &str) -> (Option<String>, String, Option<String>) {
    let (rest, mmproj) = match spec.split_once(",mmproj=") {
        Some((r, m)) => (r, Some(m.to_string()).filter(|m| !m.is_empty())),
        None => (spec, None),
    };
    match rest.split_once('=') {
        Some((a, p)) if !a.is_empty() && !p.is_empty() => (Some(a.to_string()), p.to_string(), mmproj),
        _ => (None, rest.to_string(), mmproj),
    }
}

fn default_alias_from_path(path: &Path) -> String {
    let raw = path
        .file_stem()
        .or_else(|| path.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("rustmlx");
    if let Some(pos) = raw.find("-00001-of-") {
        raw[..pos].to_string()
    } else {
        raw.to_string()
    }
}

fn apply_model_fields(entry: &mut ModelEntryConfig, obj: &Json) -> Result<()> {
    if let Some(v) = opt_usize(obj, "slots")? {
        entry.serve.slots = v;
    }
    if let Some(v) = opt_usize(obj, "ctx_size")? {
        entry.serve.ctx_size = v;
    }
    if let Some(v) = opt_usize(obj, "prefill_chunk")? {
        entry.serve.prefill_chunk = v;
    }
    if let Some(v) = opt_usize(obj, "coop_prefill_chunk")? {
        entry.serve.coop_prefill_chunk = Some(v);
    }
    if let Some(v) = opt_usize(obj, "max_tokens")? {
        entry.serve.default_max_tokens = v;
    }
    if let Some(v) = opt_usize(obj, "max_queue_depth")? {
        entry.max_queue_depth = v;
    }
    if let Some(v) = opt_usize(obj, "weight")? {
        entry.weight = u32::try_from(v.max(1)).unwrap_or(u32::MAX);
    }
    if let Some(v) = opt_bool(obj, "pinned")? {
        entry.pinned = v;
    }
    if let Some(v) = opt_bool(obj, "preload")? {
        entry.preload = v;
    }
    if let Some(v) = opt_bool(obj, "auto_load")? {
        entry.auto_load = Some(v);
    }
    if let Some(v) = opt_bool(obj, "jinja")? {
        entry.serve.jinja = v;
    }
    if let Some(v) = opt_str(obj, "chat_template")? {
        entry.serve.chat_template = Some(v);
    }
    if let Some(v) = opt_str(obj, "chat_template_kwargs")? {
        entry.serve.chat_template_kwargs = Some(v);
    }
    if let Some(v) = opt_str(obj, "draft_model")? {
        entry.draft_path = Some(PathBuf::from(v));
    }
    if let Some(v) = opt_str(obj, "mmproj")? {
        entry.mmproj = Some(PathBuf::from(v));
    }
    if let Some(v) = opt_usize(obj, "image_min_tokens")? {
        entry.image_tokens.0 = Some(v);
    }
    if let Some(v) = opt_usize(obj, "image_max_tokens")? {
        entry.image_tokens.1 = Some(v);
    }
    if let Some(v) = opt_str(obj, "profile")? {
        entry.serve.profile = ServeProfile::parse(&v)?;
    }
    if let Some(v) = opt_str(obj, "reasoning_format")? {
        entry.serve.reasoning_split = match v.as_str() {
            "deepseek" | "auto" => true,
            "none" => false,
            _ => return Err(Error::InvalidArgument(format!("invalid reasoning_format {v:?}"))),
        };
    }
    if let Some(v) = opt_str(obj, "kv_dtype")? {
        entry.serve.kv_config.store_dtype = crate::kvcache::parse_kv_dtype(&v)?;
    }
    if let Some(v) = opt_str(obj, "kv_quant")? {
        entry.serve.kv_config.quant = crate::kvcache::parse_kv_quant(&v)?;
    }
    if let Some(v) = opt_usize(obj, "kv_window")? {
        entry.serve.kv_config.window = Some(v);
    }
    if let Some(v) = opt_usize(obj, "kv_sinks")? {
        entry.serve.kv_config.sinks = v;
    }
    if let Some(v) = opt_str(obj, "attn")? {
        entry.attn_impl = match v.as_str() {
            "exact" => AttnImpl::Exact,
            "flash" => AttnImpl::Flash,
            _ => return Err(Error::InvalidArgument(format!("invalid attn {v:?}"))),
        };
    }
    if let Some(v) = opt_str(obj, "matmul")? {
        entry.matmul_impl = match v.as_str() {
            "exact" => MatmulImpl::Exact,
            "split-k" => MatmulImpl::SplitK,
            _ => return Err(Error::InvalidArgument(format!("invalid matmul {v:?}"))),
        };
    }
    if let Some(v) = opt_bool(obj, "exact")? {
        entry.exec_mode = if v { ExecMode::Exact } else { ExecMode::Fast };
    }
    if let Some(v) = opt_bool(obj, "cpu")?
        && v
    {
        entry.device = Device::Cpu;
        entry.exec_mode = ExecMode::Exact;
    }
    if let Some(v) = opt_bool(obj, "f32_residual")? {
        entry.f32_residual = v;
    }
    if let Some(v) = opt_usize(obj, "mtp_draft_k")? {
        entry.serve.mtp_draft_k = Some(v);
    }
    if let Some(arr) = obj.get("lora").and_then(Json::as_array) {
        entry.serve.lora.clear();
        for item in arr {
            if let Some(s) = item.as_str() {
                entry.serve.lora.push(LoraSpec { path: s.to_string(), scale: 1.0 });
            } else if let Some(p) = opt_str(item, "path")? {
                let scale = item
                    .get("scale")
                    .and_then(Json::as_f64)
                    .map_or(1.0, |f| f as f32);
                entry.serve.lora.push(LoraSpec { path: p, scale });
            }
        }
    }
    Ok(())
}

fn opt_str(obj: &Json, key: &str) -> Result<Option<String>> {
    match obj.get(key).filter(|v| !v.is_null()) {
        None => Ok(None),
        Some(v) => v
            .as_str()
            .map(|s| Some(s.to_string()))
            .ok_or_else(|| Error::InvalidArgument(format!("\"{key}\" must be a string"))),
    }
}

fn opt_bool(obj: &Json, key: &str) -> Result<Option<bool>> {
    match obj.get(key).filter(|v| !v.is_null()) {
        None => Ok(None),
        Some(v) => v
            .as_bool()
            .map(Some)
            .ok_or_else(|| Error::InvalidArgument(format!("\"{key}\" must be a boolean"))),
    }
}

fn opt_usize(obj: &Json, key: &str) -> Result<Option<usize>> {
    match obj.get(key).filter(|v| !v.is_null()) {
        None => Ok(None),
        Some(v) => v
            .as_u64()
            .and_then(|u| usize::try_from(u).ok())
            .map(Some)
            .ok_or_else(|| Error::InvalidArgument(format!("\"{key}\" must be a non-negative integer"))),
    }
}

fn parse_bytes_json(v: &Json, key: &str) -> Result<u64> {
    if let Some(u) = v.as_u64() {
        return Ok(u);
    }
    if let Some(s) = v.as_str() {
        return parse_byte_size(s)
            .ok_or_else(|| Error::InvalidArgument(format!("\"{key}\": invalid byte size {s:?}")));
    }
    Err(Error::InvalidArgument(format!("\"{key}\" must be a byte count or string like \"48G\"")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn models_config_refuses_cli_flags_it_would_not_apply() {
        assert!(check_models_config_cli_flags(["--models-config", "--host", "-p", "--metrics", "--memory-budget", "--api-key"]).is_ok());
        let err = check_models_config_cli_flags(["--port", "--ctx-size", "--low-mem", "--ctx-size", "-m"]).unwrap_err().to_string();
        assert!(err.contains("--ctx-size (set \"ctx_size\""), "{err}");
        assert!(err.contains("--low-mem (no --models-config equivalent)"), "{err}");
        assert!(err.contains("-m (set \"models[].path\" in the file)"), "{err}");
        assert_eq!(err.matches("--ctx-size").count(), 1, "{err}");
        assert!(!err.contains("--port ("), "{err}");
    }

    #[test]
    fn model_specs_take_an_alias_and_an_mmproj() {
        let spec = |s: &str| parse_model_spec(s);
        assert_eq!(spec("a.gguf"), (None, "a.gguf".into(), None));
        assert_eq!(spec("vl=/m/a.gguf"), (Some("vl".into()), "/m/a.gguf".into(), None));
        assert_eq!(spec("vl=/m/a.gguf,mmproj=/m/p.gguf"), (Some("vl".into()), "/m/a.gguf".into(), Some("/m/p.gguf".into())));
        assert_eq!(spec("/m/a.gguf,mmproj=/m/p.gguf"), (None, "/m/a.gguf".into(), Some("/m/p.gguf".into())));
        assert_eq!(spec("vl=/m/a.gguf,mmproj="), (Some("vl".into()), "/m/a.gguf".into(), None), "an empty suffix is dropped");
    }

    #[test]
    fn mmproj_is_a_per_model_config_key_with_defaults() {
        let cfg = parse_router_config_json(
            r#"{ "defaults": { "image_max_tokens": 256 },
                 "models": [ { "alias": "vl", "path": "/m/a.gguf", "mmproj": "/m/p.gguf", "image_min_tokens": 8 },
                             { "alias": "txt", "path": "/m/b.gguf" } ] }"#,
        );
        // limits inherited from defaults reach models with a projector and are ignored by the rest
        let cfg = cfg.unwrap();
        assert_eq!(cfg.models[0].image_tokens, (Some(8), Some(256)));
        assert_eq!(cfg.models[1].image_tokens, (None, None));
        // limits set on a model without a projector, and a projector under defaults, are refused
        let bad = r#"{ "models": [ { "alias": "t", "path": "/m/b.gguf", "image_max_tokens": 64 } ] }"#;
        assert!(parse_router_config_json(bad).unwrap_err().to_string().contains("need \"mmproj\""));
        let bad = r#"{ "defaults": { "mmproj": "/m/p.gguf" }, "models": [ { "path": "/m/b.gguf" } ] }"#;
        assert!(parse_router_config_json(bad).unwrap_err().to_string().contains("per-model"));
        let cfg = parse_router_config_json(
            r#"{ "models": [ { "alias": "vl", "path": "/m/a.gguf", "mmproj": "/m/p.gguf", "image_min_tokens": 8, "image_max_tokens": 64 },
                             { "alias": "txt", "path": "/m/b.gguf" } ] }"#,
        )
        .unwrap();
        assert_eq!(cfg.models[0].mmproj.as_deref(), Some(Path::new("/m/p.gguf")));
        assert_eq!(cfg.models[0].image_tokens, (Some(8), Some(64)));
        assert!(cfg.models[1].mmproj.is_none() && cfg.models[1].image_tokens == (None, None));
        let err = check_models_config_cli_flags(["--mmproj", "--image-max-tokens"]).unwrap_err().to_string();
        assert!(err.contains("--mmproj (set \"mmproj\""), "{err}");
    }

    #[test]
    fn parses_router_config_with_defaults_and_overrides() {
        let cfg = parse_router_config_json(
            r#"{
                "host": "0.0.0.0",
                "port": 9090,
                "metrics": true,
                "memory_budget": "48G",
                "default_model": "chat",
                "defaults": { "ctx_size": 8192, "prefill_chunk": 512, "max_queue_depth": 32 },
                "models": [
                    { "alias": "chat", "path": "/tmp/a.gguf", "slots": 4, "weight": 3, "pinned": true },
                    { "alias": "embed", "path": "/tmp/b.gguf", "slots": 1, "preload": false }
                ]
            }"#,
        )
        .unwrap();
        assert_eq!(cfg.router.host, "0.0.0.0");
        assert_eq!(cfg.router.port, 9090);
        assert!(cfg.router.metrics);
        assert!(!cfg.router.auto_load);
        assert_eq!(cfg.router.memory_budget_bytes, Some(48u64 << 30));
        assert_eq!(cfg.models.len(), 2);
        assert_eq!(cfg.models[0].serve.ctx_size, 8192);
        assert_eq!(cfg.models[0].serve.prefill_chunk, 512);
        assert_eq!(cfg.models[0].weight, 3);
        assert!(cfg.models[0].pinned);
        assert!(cfg.models[0].preload);
        assert!(!cfg.models[1].preload);
        assert_eq!(cfg.models[1].max_queue_depth, 32);
    }
}
