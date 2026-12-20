//! llama.cpp GGUF LoRA adapters (`convert_lora_to_gguf.py` output: `general.type = adapter`,
//! `adapter.type = lora`, `adapter.lora.alpha`; tensors `blk.N.<module>.weight.lora_a` ggml
//! `[in, r]` and `.lora_b` ggml `[r, out]`, i.e. PEFT's `A [r, in]` and `B [out, r]`).
//!
//! Dense attention / MLP projections (`attn_q`, `attn_k`, `attn_v`, `attn_output`, `ffn_gate`,
//! `ffn_up`, `ffn_down`) and a sparse MoE layer's shared expert (`ffn_gate_shexp`, `ffn_up_shexp`,
//! `ffn_down_shexp`, the converter's names for `mlp.shared_expert.{gate,up,down}_proj`); packed
//! routed experts (`ffn_*_exps`) and the shared-expert gate (`ffn_gate_inp_shexp`) are refused.
//! F32 / F16 / BF16 tensors; modules of different ranks keep their own rank (`rank_pattern` / `alpha_pattern`, so `save_peft` round-trips). The scale is llama.cpp's
//! `alpha / r` (`1` when alpha is 0). For `general.architecture = llama` the converter permutes
//! the rows of the Q/K `B` matrices like the base weights; they are un-permuted here.

use super::adapter::next_adapter_id;
use super::io::peft_prefix;
use super::{LoraAdapter, LoraConfig, LoraLayer, Module, Targets};
use crate::gguf::{Gguf, unpermute_rows};
use crate::nn::LlamaModel;
use crate::{Array, Dtype, Error, Result};
use std::path::Path;

fn module_of(part: &str) -> Option<Module> {
    Some(match part {
        "attn_q" => Module::Q,
        "attn_k" => Module::K,
        "attn_v" => Module::V,
        "attn_output" => Module::O,
        "ffn_gate" => Module::Gate,
        "ffn_up" => Module::Up,
        "ffn_down" => Module::Down,
        "ffn_gate_shexp" => Module::SharedGate,
        "ffn_up_shexp" => Module::SharedUp,
        "ffn_down_shexp" => Module::SharedDown,
        _ => return None,
    })
}

/// `(layer, module)` of `blk.N.<part>.weight`.
fn parse_base(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("blk.")?.strip_suffix(".weight")?;
    let (l, part) = rest.split_once('.')?;
    let i = l.parse::<usize>().ok().filter(|i| *l == i.to_string())?;
    Some((i, part))
}

impl LoraAdapter {
    /// Load a llama.cpp GGUF LoRA adapter file for `model` (see the module docs).
    pub fn load_gguf(path: impl AsRef<Path>, model: &LlamaModel) -> Result<LoraAdapter> {
        let path = path.as_ref();
        model.check_adapters_supported()?;
        if model.is_f32_residual() {
            return Err(Error::Unsupported("LoRA adapters are not supported with --f32-residual".into()));
        }
        let g = Gguf::open(path, model.device)?;
        let ctx = |m: String| Error::Format(format!("{}: {m}", path.display()));
        let meta_str = |k: &str| g.get(k).and_then(|v| v.as_str()).map(str::to_string);
        if meta_str("general.type").as_deref() != Some("adapter") || meta_str("adapter.type").as_deref() != Some("lora") {
            return Err(ctx("not a GGUF LoRA adapter (general.type = adapter, adapter.type = lora)".into()));
        }
        let alpha = g.get("adapter.lora.alpha").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let permuted = meta_str("general.architecture").as_deref() == Some("llama");
        let c = &model.config;
        let mut pairs: Vec<[[Option<Array>; 2]; Module::COUNT]> = (0..c.num_layers).map(|_| Default::default()).collect();
        for t in g.tensors() {
            let (base, which) = if let Some(b) = t.name.strip_suffix(".lora_a") {
                (b, 0)
            } else if let Some(b) = t.name.strip_suffix(".lora_b") {
                (b, 1)
            } else {
                return Err(ctx(format!("unexpected tensor {:?}", t.name)));
            };
            let (i, part) = parse_base(base).ok_or_else(|| ctx(format!("unsupported LoRA tensor {:?}", t.name)))?;
            let m = module_of(part).ok_or_else(|| Error::Unsupported(format!("{}: LoRA on {part:?} is not supported", path.display())))?;
            if i >= c.num_layers || !m.exists(c, i) || m.is_moe_expert(c, i) {
                return Err(ctx(format!("tensor {:?} does not match a dense projection of the model", t.name)));
            }
            let mut a = g.array(&t.name)?.try_astype(Dtype::F32)?;
            if which == 0 && a.ndim() == 1 {
                // rank 1 in a padded (llama.cpp 1.2.0) file: lora_a [in, 1, 1, 1] reads as [in]
                a = a.try_reshape(&[1, a.size()])?;
            }
            if which == 1 && permuted && matches!(m, Module::Q | Module::K) {
                let heads = if matches!(m, Module::Q) { c.num_heads } else { c.num_kv_heads };
                a = unpermute_rows(&a, heads, c.head_dim)?;
            }
            let slot = &mut pairs[i][m.index()][which];
            if slot.replace(a.try_contiguous()?).is_some() {
                return Err(ctx(format!("duplicate tensor {:?}", t.name)));
            }
        }
        let mut layers = Vec::with_capacity(c.num_layers);
        let mut ranks: Vec<(String, usize)> = Vec::new();
        for (i, mods) in pairs.into_iter().enumerate() {
            let mut slots: [Option<LoraLayer>; Module::COUNT] = Default::default();
            for m in Module::ALL {
                match mods[m.index()].clone() {
                    [None, None] => {}
                    [Some(a), Some(b)] => {
                        let (fin, fout) = m.dims_at(c, i);
                        let r = a.shape().first().copied().unwrap_or(0);
                        if r == 0 || a.shape() != [r, fin].as_slice() || b.shape() != [fout, r].as_slice() {
                            return Err(ctx(format!(
                                "{}: lora_a {:?} / lora_b {:?} do not fit [r, {fin}] / [{fout}, r]",
                                m.path(i),
                                a.shape(),
                                b.shape()
                            )));
                        }
                        ranks.push((m.path_at(c, i), r));
                        let scale = if alpha == 0.0 { 1.0 } else { (alpha / r as f64) as f32 };
                        slots[m.index()] = Some(LoraLayer::new(a, b, scale));
                    }
                    _ => return Err(ctx(format!("{}: lora_a and lora_b must both be present", m.path(i)))),
                }
            }
            layers.push(slots);
        }
        let r = ranks.first().map(|p| p.1).ok_or_else(|| ctx("no LoRA tensors".into()))?;
        // One `r` / `alpha` describes the first module; every module with another rank (and so
        // another scale, alpha / r or 1) gets a `rank_pattern` / `alpha_pattern` entry on its full
        // module path, so `save_peft` writes a PEFT adapter that reloads with the same scales.
        let alpha_for = |r: usize| if alpha == 0.0 { r as f64 } else { alpha };
        let rank_pattern: Vec<(String, usize)> = ranks.iter().filter(|p| p.1 != r).cloned().collect();
        let alpha_pattern: Vec<(String, f64)> = if alpha == 0.0 { rank_pattern.iter().map(|p| (p.0.clone(), alpha_for(p.1))).collect() } else { Vec::new() };
        let all: Vec<&Array> = layers.iter().flatten().flatten().flat_map(|l| [&l.a, &l.b]).collect();
        crate::eval(&all)?;
        // Name exactly the projections the file adapts, as full module paths (an exact path
        // matches only itself): a leaf name such as `q_proj` would match every block, and
        // `gate_proj` / `up_proj` / `down_proj` also name shared-expert and attention-gate
        // projections, so `save_peft` of an adapter on some blocks would not reload.
        let targets: Vec<String> = layers
            .iter()
            .enumerate()
            .flat_map(|(i, l)| Module::ALL.into_iter().filter(move |m| l[m.index()].is_some()).map(move |m| m.path_at(c, i)))
            .collect();
        let config = LoraConfig {
            r,
            alpha: alpha_for(r),
            rank_pattern,
            alpha_pattern,
            target_modules: Targets::Modules(targets),
            ..LoraConfig::default()
        };
        Ok(LoraAdapter { config, ia3_cfg: None, layers, saved: Vec::new(), prefix: peft_prefix(model), id: next_adapter_id() })
    }
}
