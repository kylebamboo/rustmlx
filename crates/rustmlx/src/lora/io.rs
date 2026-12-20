//! PEFT-layout save and load (`adapter_model.safetensors` + `adapter_config.json`) for
//! [`LoraAdapter`], including both packed 3-D `switch_mlp.*` and standard Hugging Face PEFT 2-D
//! per-expert `mlp.experts.{0..E}.*` MoE adapter layouts (docs/LORA_INTEROP.md,
//! docs/FP_CONTRACT_LORA_MERGE.md §4.3).

use super::adapter::{DropoutSlot, LoraAdapter, LoraLayer, next_adapter_id};
use super::config::{Targets, canonical_path};
use super::dora::{self, DoraBase, DoraState};
use super::saved::{self, SavedKind, SavedModule};
use super::{CONFIG_FILE, LoraConfig, Module, PEFT_PREFIX, WEIGHTS_FILE};
use crate::json;
use crate::nn::LlamaModel;
use crate::safetensors::SafeTensors;
use crate::{Array, Dtype, Error, Result};
use std::collections::HashMap;
use std::path::Path;

impl LoraAdapter {
    /// Write `dir/adapter_model.safetensors` (f32 tensors named
    /// `base_model.model.model.layers.{i}.{self_attn|mlp|mlp.switch_mlp|linear_attn}.{name}.lora_{A|B}.weight`,
    /// or `model.language_model.layers` for a `*ForConditionalGeneration` model (Qwen3-VL, Qwen3.5):
    /// the prefix follows the architecture, not the weight names; metadata `format: pt`) and
    /// `dir/adapter_config.json`, as PEFT's `save_pretrained`.
    pub fn save(&self, dir: impl AsRef<Path>) -> Result<()> {
        self.save_with_layout(dir.as_ref(), false)
    }

    /// Write a Hugging Face PEFT / Unsloth-interoperable adapter directory: on dense and hybrid
    /// models this is identical to [`LoraAdapter::save`]; on MoE models with packed 3-D expert
    /// adapters (`[E, r, in]` / `[E, out, r]`), unstacks them into standard 2-D per-expert tensors
    /// `base_model.model.{prefix}layers.{i}.mlp.experts.{0..E}.{gate,up,down}_proj.lora_{A,B}.weight`
    /// and rewrites any `switch_mlp.*` config entries to `mlp.experts.{0..E}.*`
    /// (docs/FP_CONTRACT_LORA_MERGE.md §4.3).
    pub fn save_peft(&self, dir: impl AsRef<Path>) -> Result<()> {
        self.save_with_layout(dir.as_ref(), true)
    }

    fn save_with_layout(&self, dir: &Path, unstack_peft_experts: bool) -> Result<()> {
        if let Some(ia3_cfg) = &self.ia3_cfg {
            return super::ia3::save_ia3(self, ia3_cfg, dir, unstack_peft_experts);
        }
        std::fs::create_dir_all(dir).map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?;
        let mut owned: Vec<(String, Array)> = vec![];
        let mut num_experts_seen = None;
        for (i, l) in self.layers.iter().enumerate() {
            for m in Module::ALL {
                if let Some(x) = &l[m.index()] {
                    if let Some(ne) = x.num_experts()
                        && unstack_peft_experts
                    {
                        num_experts_seen = Some(ne);
                        let (r, fin) = (x.a.shape()[1], x.a.shape()[2]);
                        let fout = x.b.shape()[1];
                        for e in 0..ne {
                            let path = format!("{}layers.{i}.mlp.experts.{e}.{}", self.prefix, m.name());
                            let ae = x.a.try_slice(0, e, e + 1)?.try_reshape(&[r, fin])?.try_contiguous()?;
                            let be = x.b.try_slice(0, e, e + 1)?.try_reshape(&[fout, r])?.try_contiguous()?;
                            owned.push((format!("{PEFT_PREFIX}{path}.lora_A.weight"), ae));
                            owned.push((format!("{PEFT_PREFIX}{path}.lora_B.weight"), be));
                            if let Some(d) = &x.dora {
                                let me = d.m.try_slice(0, e, e + 1)?.try_reshape(&[fout])?.try_contiguous()?;
                                owned.push((format!("{PEFT_PREFIX}{path}.lora_magnitude_vector"), me));
                            }
                        }
                    } else {
                        let path = if x.num_experts().is_some() {
                            format!("{}layers.{i}.mlp.switch_mlp.{}", self.prefix, m.name())
                        } else {
                            m.path_in(&self.prefix, i)
                        };
                        owned.push((format!("{PEFT_PREFIX}{path}.lora_A.weight"), x.a.clone()));
                        owned.push((format!("{PEFT_PREFIX}{path}.lora_B.weight"), x.b.clone()));
                        if let Some(d) = &x.dora {
                            owned.push((format!("{PEFT_PREFIX}{path}.lora_magnitude_vector"), d.m.clone()));
                        }
                    }
                }
            }
        }
        for s in &self.saved {
            owned.push((s.kind.peft_name(&self.prefix), s.master.clone()));
        }
        let cfg_text = if unstack_peft_experts {
            self.peft_json_for_adapter(num_experts_seen)?
        } else {
            self.config.to_json_in(&self.prefix)?
        };
        if num_experts_seen.is_some() {
            let eval_refs: Vec<&Array> = owned.iter().map(|(_, a)| a).collect();
            crate::eval(&eval_refs)?;
        }
        let refs: Vec<(&str, &Array)> = owned.iter().map(|(n, a)| (n.as_str(), a)).collect();
        crate::safetensors::save(dir.join(WEIGHTS_FILE), &refs, &[("format", "pt")])?;
        write_atomic_text(&dir.join(CONFIG_FILE), &cfg_text)
    }

    fn peft_json_for_adapter(&self, num_experts_seen: Option<usize>) -> Result<String> {
        let Some(ne) = num_experts_seen.filter(|&e| e > 0) else {
            return self.config.to_json_in(&self.prefix);
        };
        let expand_key = |raw: &str| -> Vec<String> {
            let (caret, body) = raw.strip_prefix('^').map_or(("", raw), |b| ("^", b));
            let c = canonical_path(body);
            if let Some(proj) = c.strip_prefix("mlp.switch_mlp.").or_else(|| c.strip_prefix("switch_mlp.")) {
                return (0..ne).map(|e| format!("{caret}mlp.experts.{e}.{proj}")).collect();
            }
            if let Some(after) = c.strip_prefix("model.layers.").or_else(|| c.strip_prefix("layers."))
                && let Some((ls, proj)) = after.split_once(".mlp.switch_mlp.")
            {
                let pre = if c.starts_with("model.") { "model.layers." } else { "layers." };
                return (0..ne).map(|e| format!("{caret}{pre}{ls}.mlp.experts.{e}.{proj}")).collect();
            }
            vec![raw.to_string()]
        };
        let mut peft_cfg = self.config.clone();
        let needs_explicit_paths = match &self.config.target_modules {
            Targets::AllLinear => true,
            Targets::Modules(list) => list.iter().any(|t| matches!(canonical_path(t).as_str(), "gate_proj" | "up_proj" | "down_proj")),
        };
        if needs_explicit_paths {
            // In Python PEFT, `"all-linear"` or bare `"gate_proj"`/`"up_proj"`/`"down_proj"` on
            // Qwen2-MoE / Qwen3-MoE also hits `mlp.gate` (router) or `mlp.shared_expert.*`. Emit
            // the exact adapted full module paths (as PEFT 0.22 itself saves `"all-linear"`).
            let mut explicit = vec![];
            for (i, l) in self.layers.iter().enumerate() {
                for m in Module::ALL {
                    if let Some(x) = &l[m.index()] {
                        if let Some(e_cnt) = x.num_experts() {
                            for e in 0..e_cnt {
                                explicit.push(format!("{}layers.{i}.mlp.experts.{e}.{}", self.prefix, m.name()));
                            }
                        } else {
                            explicit.push(m.path_in(&self.prefix, i));
                        }
                    }
                }
            }
            peft_cfg.target_modules = Targets::Modules(explicit);
            peft_cfg.layers_to_transform = None;
        } else if let Targets::Modules(list) = &self.config.target_modules {
            let mut expanded = vec![];
            let mut seen_canon = vec![];
            for item in list {
                for k in expand_key(item) {
                    let ck = canonical_path(&k);
                    if !seen_canon.contains(&ck) {
                        seen_canon.push(ck);
                        expanded.push(k);
                    }
                }
            }
            peft_cfg.target_modules = Targets::Modules(expanded);
        }
        fn dedup_pat<V>(entries: Vec<(String, V)>) -> Vec<(String, V)> {
            let mut out = vec![];
            let mut seen = vec![];
            for (k, v) in entries {
                let ck = canonical_path(&k);
                if !seen.contains(&ck) {
                    seen.push(ck);
                    out.push((k, v));
                }
            }
            out
        }
        peft_cfg.rank_pattern = dedup_pat(
            self.config.rank_pattern.iter().flat_map(|(k, v)| expand_key(k).into_iter().map(move |ek| (ek, *v))).collect(),
        );
        peft_cfg.alpha_pattern = dedup_pat(
            self.config.alpha_pattern.iter().flat_map(|(k, v)| expand_key(k).into_iter().map(move |ek| (ek, *v))).collect(),
        );
        peft_cfg.to_json_in(&self.prefix)
    }

    /// Load a PEFT adapter directory (`adapter_config.json` + `adapter_model.safetensors`)
    /// for `model`, on the model's device. Tensors may be f32, f16 or bf16 (widened exactly
    /// to f32), and MoE expert adapters may be either packed 3-D `mlp.switch_mlp.*` or standard
    /// 2-D per-expert `mlp.experts.{0..E}.*`. Refuses adapters with `modules_to_save` before
    /// opening the weights file (use [`LoraAdapter::load_into`] so saved module weights are
    /// installed into `model`).
    pub fn load(dir: impl AsRef<Path>, model: &LlamaModel) -> Result<LoraAdapter> {
        Self::load_inner(dir.as_ref(), model, false)
    }

    /// Load a PEFT adapter directory, restoring any previously attached adapter's
    /// `modules_to_save` base weights first, then install any new `modules_to_save` weights
    /// (`R_dt(master)`) into `model` and attach `model.adapter`. Works for both plain LoRA and
    /// `modules_to_save`; on error `model` is left unchanged.
    pub fn load_into(dir: impl AsRef<Path>, model: &mut LlamaModel) -> Result<()> {
        Self::load_inner(dir.as_ref(), model, true)?.install_into(model)
    }

    fn load_inner(dir: &Path, model: &LlamaModel, allow_saved: bool) -> Result<LoraAdapter> {
        model.check_adapters_supported()?;
        if model.is_f32_residual() {
            return Err(Error::Unsupported("LoRA adapters are not supported with --f32-residual".into()));
        }
        let cfg_path = dir.join(CONFIG_FILE);
        let text = std::fs::read(&cfg_path).map_err(|e| Error::Io(format!("{}: {e}", cfg_path.display())))?;
        let parsed_json = json::parse_bytes(&text)?;
        if parsed_json.get("peft_type").and_then(json::Json::as_str) == Some("IA3") {
            return super::ia3::load_ia3(dir, &parsed_json, model, allow_saved);
        }
        let config = LoraConfig::from_json(&parsed_json)?;
        let c = &model.config;
        super::config::refuse_gemma4_expert_targets(model, &config.target_modules)?;
        config.validate(c)?;
        let saved_kinds = saved::resolve(&config.modules_to_save, model)?;
        if !allow_saved && !saved_kinds.is_empty() {
            return Err(Error::InvalidArgument("this adapter has modules_to_save: use LoraAdapter::load_into(dir, &mut model) to install them".into()));
        }
        let st = SafeTensors::open(dir.join(WEIGHTS_FILE), model.device)?;
        let fmt = |m: String| Error::Format(format!("{WEIGHTS_FILE}: {m}"));
        let num_experts = c.moe.as_ref().map_or(0, |mc| mc.num_experts);
        let mut a_b: Vec<[[Option<Array>; 3]; Module::COUNT]> = (0..c.num_layers).map(|_| Default::default()).collect();
        let mut per_exp: HashMap<(usize, Module, usize), Vec<Option<Array>>> = HashMap::new();
        let mut saved_loaded: HashMap<SavedKind, Array> = HashMap::new();

        for name in st.names() {
            if let Some(kind) = saved::parse_saved_name(name, c.num_layers) {
                if !saved_kinds.contains(&kind) {
                    return Err(fmt(format!("tensor {name:?} is for a module not in modules_to_save")));
                }
                let want = kind.model_weight(model)?;
                let t = st.get(name)?;
                if t.shape() != want.shape() {
                    return Err(fmt(format!("tensor {name:?} has shape {:?}, expected {:?}", t.shape(), want.shape())));
                }
                if !t.dtype().is_float() {
                    return Err(fmt(format!("tensor {name:?} has dtype {:?}", t.dtype())));
                }
                if saved_loaded.insert(kind, t.try_astype(Dtype::F32)?.try_contiguous()?).is_some() {
                    return Err(fmt(format!("tensor {name:?}: duplicate saved module under another decoder prefix")));
                }
                continue;
            }
            if let Some((layer, exp_idx, m, which)) = parse_peft_expert_tensor(name, c.num_layers) {
                if which == 2 && !config.use_dora {
                    return Err(fmt(format!("tensor {name:?} present, but use_dora is false")));
                }
                if !m.is_moe_expert(c, layer) || num_experts == 0 {
                    return Err(Error::Unsupported(format!("{WEIGHTS_FILE}: per-expert tensor {name:?} on non-MoE layer {layer}")));
                }
                if exp_idx >= num_experts {
                    return Err(fmt(format!("tensor {name:?}: expert {exp_idx} >= num_experts {num_experts}")));
                }
                if !config.targets_at(c, layer, m) {
                    return Err(Error::Unsupported(format!(
                        "{WEIGHTS_FILE}: per-expert tensor {name:?} is not targeted by target_modules (or mixed with switch_mlp)"
                    )));
                }
                if a_b[layer][m.index()].iter().any(Option::is_some) {
                    return Err(Error::Unsupported(format!(
                        "{WEIGHTS_FILE}: tensor {name:?} mixes packed switch_mlp and per-expert experts.N tensors"
                    )));
                }
                let (r, _) = config.rank_alpha_at(c, layer, m);
                let (fin, fout) = m.dims_at(c, layer);
                let want: Vec<usize> = match which {
                    0 => vec![r, fin],
                    1 => vec![fout, r],
                    _ => vec![fout],
                };
                let t = st.get(name)?;
                if t.shape() != want.as_slice() {
                    return Err(fmt(format!("tensor {name:?} has shape {:?}, expected {want:?} (r = {r})", t.shape())));
                }
                if !t.dtype().is_float() {
                    return Err(fmt(format!("tensor {name:?} has dtype {:?}", t.dtype())));
                }
                let vec_e = per_exp.entry((layer, m, which)).or_insert_with(|| vec![None; num_experts]);
                if vec_e[exp_idx].is_some() {
                    return Err(fmt(format!("tensor {name:?}: duplicate expert {exp_idx} tensor")));
                }
                let plane_shape: Vec<usize> = std::iter::once(1).chain(want).collect();
                vec_e[exp_idx] = Some(t.try_astype(Dtype::F32)?.try_reshape(&plane_shape)?);
                continue;
            }
            let (layer, m, which, is_expert) = parse_name(name, c.num_layers).ok_or_else(|| {
                if ["embed", "lm_head", "magnitude", "modules_to_save", "lora_embedding", "visual.", "mtp.", "conv1d", "shared_expert_gate", ".experts.", ".mlp.gate."].iter().any(|s| name.contains(s)) {
                    Error::Unsupported(format!("{WEIGHTS_FILE}: tensor {name:?} (only dense, shared_expert, switch_mlp, or uniform per-expert experts.0..E lora_A/lora_B/lora_magnitude_vector and supported modules_to_save tensors are supported)"))
                } else {
                    fmt(format!("unknown tensor {name:?}"))
                }
            })?;
            if which == 2 && !config.use_dora {
                return Err(fmt(format!("tensor {name:?} present, but use_dora is false")));
            }
            if is_expert != m.is_moe_expert(c, layer) {
                return Err(fmt(format!("tensor {name:?} does not match layer {layer}'s {} MLP layout", if m.is_moe_expert(c, layer) { "sparse MoE" } else { "dense" })));
            }
            if is_expert && (0..3).any(|w| per_exp.contains_key(&(layer, m, w))) {
                return Err(Error::Unsupported(format!(
                    "{WEIGHTS_FILE}: tensor {name:?} mixes packed switch_mlp and per-expert experts.N tensors"
                )));
            }
            if !config.targets_at(c, layer, m) {
                return Err(fmt(format!("tensor {name:?} is for a module not in target_modules")));
            }
            if !m.exists(c, layer) {
                return Err(Error::Unsupported(format!("{WEIGHTS_FILE}: tensor {name:?}: layer {layer} has no {}.{}", m.parent(), m.name())));
            }
            let (r, _) = config.rank_alpha_at(c, layer, m);
            let (fin, fout) = m.dims_at(c, layer);
            let want: Vec<usize> = match (is_expert, which) {
                (true, 0) => vec![num_experts, r, fin],
                (true, 1) => vec![num_experts, fout, r],
                (true, _) => vec![num_experts, fout],
                (false, 0) => vec![r, fin],
                (false, 1) => vec![fout, r],
                (false, _) => vec![fout],
            };
            let t = st.get(name)?;
            if t.shape() != want.as_slice() {
                return Err(fmt(format!("tensor {name:?} has shape {:?}, expected {want:?} (r = {r})", t.shape())));
            }
            if !t.dtype().is_float() {
                return Err(fmt(format!("tensor {name:?} has dtype {:?}", t.dtype())));
            }
            let slot = &mut a_b[layer][m.index()][which];
            if slot.is_some() {
                return Err(fmt(format!("tensor {name:?}: duplicate tensor for module")));
            }
            *slot = Some(t.try_astype(Dtype::F32)?.try_contiguous()?);
        }

        for ((layer, m, which), planes) in per_exp {
            if let Some(miss) = planes.iter().position(Option::is_none) {
                let kind_name = match which {
                    0 => "lora_A",
                    1 => "lora_B",
                    _ => "lora_magnitude_vector",
                };
                return Err(Error::Unsupported(format!(
                    "{WEIGHTS_FILE}: layer {layer} mlp.experts.{} has partial per-expert LoRA tensors (missing expert {miss} of {num_experts} for {kind_name})",
                    m.name(),
                )));
            }
            let unwrapped: Vec<Array> = planes.into_iter().flatten().collect();
            let refs: Vec<&Array> = unwrapped.iter().collect();
            a_b[layer][m.index()][which] = Some(Array::try_concatenate(&refs, 0)?.try_contiguous()?);
        }

        let prefix = peft_prefix(model);
        let id = next_adapter_id();
        let mut layers = vec![];
        let mut pending_mag: Vec<[Option<Array>; Module::COUNT]> = (0..c.num_layers).map(|_| Default::default()).collect();
        for (i, slots) in a_b.into_iter().enumerate() {
            let li = u32::try_from(i).map_err(|_| Error::Unsupported("more than 2^32 layers".into()))?;
            let mut out: [Option<LoraLayer>; Module::COUNT] = Default::default();
            for (m, [a, b, mag]) in Module::ALL.into_iter().zip(slots) {
                if !config.targets_at(c, i, m) || !m.exists(c, i) {
                    continue;
                }
                let (r, alpha) = config.rank_alpha_at(c, i, m);
                let scale = LoraConfig::scale(r, alpha, config.use_rslora)?;
                let slot = Some(DropoutSlot { adapter_id: id, layer: li, module: m.index() as u32 });
                match (a, b) {
                    (Some(a), Some(b)) => {
                        if config.use_dora {
                            let Some(mv) = mag else {
                                return Err(fmt(format!("missing {PEFT_PREFIX}{}.lora_magnitude_vector", m.path_in_at(c, &prefix, i))));
                            };
                            pending_mag[i][m.index()] = Some(mv);
                        }
                        out[m.index()] = Some(LoraLayer::build(a, b, scale, slot, None, None));
                    }
                    (a, _) => return Err(fmt(format!("missing {PEFT_PREFIX}{}.lora_{}.weight", m.path_in_at(c, &prefix, i), if a.is_none() { "A" } else { "B" }))),
                }
            }
            layers.push(out);
        }
        let mut saved = Vec::with_capacity(saved_kinds.len());
        for kind in saved_kinds {
            let master = saved_loaded.remove(&kind).ok_or_else(|| fmt(format!("missing {}", kind.peft_name(&prefix))))?;
            let w = kind.model_weight(model)?;
            saved.push(SavedModule { kind, master, target_dtype: w.dtype(), original: w.clone(), installed: None, inherited: None });
        }
        let all_eval: Vec<&Array> = layers
            .iter()
            .flatten()
            .flatten()
            .flat_map(|l| [&l.a, &l.b])
            .chain(pending_mag.iter().flatten().flatten())
            .chain(saved.iter().map(|s| &s.master))
            .collect();
        crate::eval(&all_eval)?;
        if config.use_dora {
            for ((i, slots), mags) in layers.iter_mut().enumerate().zip(pending_mag) {
                for (m, mv_opt) in Module::ALL.into_iter().zip(mags) {
                    if let (Some(l), Some(mv)) = (&mut slots[m.index()], mv_opt) {
                        let (base, bias) = DoraBase::extract(model, i, m)?;
                        let norm = dora::compute_dora_norm(&base, &l.a, &l.b, l.scale)?;
                        l.dora = Some(DoraState { m: mv, norm, base, bias });
                    }
                }
            }
        }
        Ok(LoraAdapter { config, ia3_cfg: None, layers, saved, prefix, id })
    }
}

fn parse_uint(s: &str) -> Option<usize> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) || (s.len() > 1 && s.starts_with('0')) {
        return None;
    }
    s.parse().ok()
}

fn strip_lora_kind(rest: &str) -> Option<(&str, usize)> {
    if let Some(p) = rest.strip_suffix(".lora_A.weight") {
        Some((p, 0))
    } else if let Some(p) = rest.strip_suffix(".lora_B.weight") {
        Some((p, 1))
    } else if let Some(p) = rest
        .strip_suffix(".lora_magnitude_vector.weight")
        .or_else(|| rest.strip_suffix(".lora_magnitude_vector"))
    {
        Some((p, 2))
    } else {
        None
    }
}

/// `base_model.model.{model.|model.language_model.}layers.{i}.mlp.experts.{e}.{gate,up,down}_proj.{lora_A.weight|lora_B.weight|lora_magnitude_vector[.weight]}`
/// -> `(layer, expert_idx, module, 0 for A / 1 for B / 2 for magnitude)`.
fn parse_peft_expert_tensor(name: &str, num_layers: usize) -> Option<(usize, usize, Module, usize)> {
    let rest = name.strip_prefix(PEFT_PREFIX)?;
    let rest = rest.strip_prefix("model.layers.").or_else(|| rest.strip_prefix("model.language_model.layers."))?;
    let (ls, rest) = rest.split_once(".mlp.experts.")?;
    let layer = parse_uint(ls).filter(|&l| l < num_layers)?;
    let (module_path, which) = strip_lora_kind(rest)?;
    let (es, proj) = module_path.split_once('.')?;
    let exp_idx = parse_uint(es)?;
    let m = [Module::Gate, Module::Up, Module::Down].into_iter().find(|m| m.name() == proj)?;
    Some((layer, exp_idx, m, which))
}

/// `base_model.model.model.layers.{i}.{parent}.{name}.{lora_A.weight|lora_B.weight|lora_magnitude_vector[.weight]}`
/// -> `(i, module, 0 for A / 1 for B / 2 for magnitude, is_moe_expert)`.
fn parse_name(name: &str, num_layers: usize) -> Option<(usize, Module, usize, bool)> {
    let rest = name.strip_prefix(PEFT_PREFIX)?;
    let rest = rest.strip_prefix("model.layers.").or_else(|| rest.strip_prefix("model.language_model.layers."))?;
    let (i, rest) = rest.split_once('.')?;
    let layer = parse_uint(i).filter(|&l| l < num_layers)?;
    let (module_path, which) = strip_lora_kind(rest)?;
    if let Some(ex) = module_path.strip_prefix("mlp.switch_mlp.") {
        let m = [Module::Gate, Module::Up, Module::Down].into_iter().find(|m| m.name() == ex)?;
        return Some((layer, m, which, true));
    }
    let norm_mod = module_path
        .replace("feed_forward.shared_expert.", "mlp.shared_expert.")
        .replace("feed_forward.shared_experts.", "mlp.shared_expert.")
        .replace("mlp.shared_experts.", "mlp.shared_expert.");
    let m = Module::ALL.into_iter().find(|m| format!("{}.{}", m.parent(), m.name()) == norm_mod)?;
    Some((layer, m, which, false))
}

/// The decoder prefix of PEFT's module paths for `model`, from its architecture (never from the
/// weight file's names, [`crate::nn::Config::language_model_prefix`]): `model.language_model.`
/// for a `*ForConditionalGeneration` (Qwen3-VL, every published Qwen3.5 checkpoint, also as an
/// MLX conversion or GGUF file); `model.` for causal LMs (Llama, Qwen2, Qwen3, their MoE, a
/// text-only `Qwen3_5ForCausalLM`).
pub(super) fn peft_prefix(model: &LlamaModel) -> String {
    if model.config.language_model_prefix { "model.language_model.".into() } else { "model.".into() }
}

pub(super) fn write_atomic_text(path: &Path, text: &str) -> Result<()> {
    let name = path.file_name().ok_or_else(|| Error::InvalidArgument(format!("{} is not a file path", path.display())))?;
    let mut tmp_name = std::ffi::OsString::from(".");
    tmp_name.push(name);
    tmp_name.push(format!(".tmp-{}", std::process::id()));
    let tmp = path.with_file_name(tmp_name);
    let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
    std::fs::write(&tmp, text).map_err(io)?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        io(e)
    })
}
