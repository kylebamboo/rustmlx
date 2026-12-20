//! Runtime multi-adapter LoRA for `rustmlx serve` (llama.cpp `--lora` / `/lora-adapters`
//! parity).
//!
//! - [`LoraBank`] holds the adapters loaded at startup (each identified by its index), their
//!   global default scales (`GET`/`POST /lora-adapters`) and a small cache of resolved
//!   per-request adapter sets.
//! - A request selects its set with `lora: [{"id": 0, "scale": 0.5}, ...]` (unlisted adapters
//!   get scale 0); without the field it uses the global scales. The set is canonicalised into an
//!   [`AdapterSetKey`] (non-zero `(id, scale)` pairs), which also namespaces the prefix caches:
//!   KV computed under one set is never reused under another.
//! - The engine runs every forward of a slot under its set (`crate::lora::override_adapter`);
//!   a batched decode step whose slots use different sets runs one batched forward per distinct
//!   set ([`forward_batch_by_adapter`]) and reassembles the logits rows in slot order, so each
//!   slot gets exactly the bits of its single-slot forward.
//! - DoRA / IA³ adapters are not additive: they may only be active alone, at scale 1.

use super::engine::SharedScheduler;
use super::http::{HttpRequest, write_error, write_json};
use crate::json::{self, Json};
use crate::kvcache::KvCache;
use crate::lora::{LoraAdapter, override_adapter};
use crate::nn::LlamaModel;
use crate::{Array, Error, Result};
use std::net::TcpStream;
use std::sync::{Arc, Mutex, OnceLock};

/// Resolved adapter sets kept alive (combined `A`/`B` arrays) for reuse across requests.
const MAX_RESOLVED_SETS: usize = 8;

/// One adapter to load at startup (`--lora PATH`, `--lora-scaled PATH:SCALE`).
#[derive(Clone, Debug, PartialEq)]
pub struct LoraSpec {
    /// PEFT / rustmlx adapter directory, or a llama.cpp GGUF LoRA file.
    pub path: String,
    /// Global default scale (`--lora-init-without-apply` forces 0).
    pub scale: f32,
}

/// Canonical adapter set: `(id, scale bits)` for every adapter with a non-zero scale, by id.
/// Empty: the base model.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct AdapterSetKey(Vec<(u32, u32)>);

impl AdapterSetKey {
    /// Key of per-adapter `scales` (index = id).
    fn from_scales(scales: &[f32]) -> Self {
        AdapterSetKey(
            scales
                .iter()
                .enumerate()
                .filter(|(_, s)| **s != 0.0)
                .map(|(i, s)| (i as u32, s.to_bits()))
                .collect(),
        )
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn entries(&self) -> impl Iterator<Item = (usize, f32)> + '_ {
        self.0.iter().map(|&(i, b)| (i as usize, f32::from_bits(b)))
    }
}

/// A loaded adapter of the bank.
pub(crate) struct LoadedLora {
    pub path: String,
    pub adapter: Arc<LoraAdapter>,
}

/// The server's runtime adapters (empty unless started with `--lora`).
#[derive(Default)]
pub(crate) struct LoraBank {
    entries: OnceLock<Vec<LoadedLora>>,
    scales: Mutex<Vec<f32>>,
    resolved: Mutex<Vec<(AdapterSetKey, Arc<LoraAdapter>)>>,
}

type HttpErr = (u16, &'static str, String);

fn bad(m: String) -> HttpErr {
    (400, "invalid_request_error", m)
}

impl LoraBank {
    /// Install the startup adapters and their global scales (once).
    pub fn install(&self, entries: Vec<LoadedLora>, scales: Vec<f32>) -> Result<()> {
        if entries.len() != scales.len() {
            return Err(Error::Internal("LoRA bank: one scale per adapter".into()));
        }
        let key = AdapterSetKey::from_scales(&scales);
        let ads: Vec<&LoraAdapter> = entries.iter().map(|e| &*e.adapter).collect();
        validate_set(&ads, &key).map_err(Error::InvalidArgument)?;
        self.entries.set(entries).map_err(|_| Error::Internal("LoRA bank installed twice".into()))?;
        *self.scales.lock().map_err(|_| Error::Internal("LoRA scales poisoned".into()))? = scales;
        Ok(())
    }

    fn entries(&self) -> &[LoadedLora] {
        self.entries.get().map(Vec::as_slice).unwrap_or(&[])
    }

    fn global_scales(&self) -> Vec<f32> {
        self.scales.lock().map_or_else(|p| p.into_inner().clone(), |g| g.clone())
    }

    /// Per-adapter scales from a llama.cpp-shaped `[{"id": i, "scale": s}, ...]` (unlisted: 0).
    fn parse_scales(&self, v: &Json, what: &str) -> std::result::Result<Vec<f32>, String> {
        let items = v.as_array().ok_or_else(|| format!("{what:?} must be an array of {{\"id\", \"scale\"}} objects"))?;
        let n = self.entries().len();
        let mut scales = vec![0.0f32; n];
        for it in items {
            let id = it.get("id").and_then(Json::as_u64).ok_or_else(|| format!("{what}: every entry needs an integer \"id\""))?;
            let id = usize::try_from(id).ok().filter(|&i| i < n).ok_or_else(|| format!("{what}: unknown LoRA adapter id {id} ({n} loaded)"))?;
            let scale = match it.get("scale").filter(|s| !s.is_null()) {
                Some(s) => s.as_f64().ok_or_else(|| format!("{what}: \"scale\" must be a finite number"))? as f32,
                None => 1.0,
            };
            if !scale.is_finite() {
                return Err(format!("{what}: \"scale\" must be a finite number"));
            }
            scales[id] = scale;
        }
        Ok(scales)
    }

    fn key_for(&self, scales: &[f32]) -> std::result::Result<AdapterSetKey, String> {
        let key = AdapterSetKey::from_scales(scales);
        let ads: Vec<&LoraAdapter> = self.entries().iter().map(|e| &*e.adapter).collect();
        validate_set(&ads, &key)?;
        Ok(key)
    }

    /// The adapter set of a request body: its `lora` field, else the global scales.
    pub(crate) fn request_key(&self, root: &Json) -> std::result::Result<AdapterSetKey, HttpErr> {
        match root.get("lora").filter(|v| !v.is_null()) {
            Some(v) => {
                let scales = self.parse_scales(v, "lora").map_err(bad)?;
                self.key_for(&scales).map_err(bad)
            }
            None => self.key_for(&self.global_scales()).map_err(bad),
        }
    }

    /// `GET /lora-adapters` body.
    pub fn list_json(&self) -> String {
        let scales = self.global_scales();
        let items: Vec<String> = self
            .entries()
            .iter()
            .enumerate()
            .map(|(i, e)| {
                let s = scales.get(i).copied().unwrap_or(0.0);
                format!("{{\"id\":{i},\"path\":{},\"scale\":{}}}", super::chat::json_quote(&e.path), json_f32(s))
            })
            .collect();
        format!("[{}]", items.join(","))
    }

    /// `POST /lora-adapters`: replace the global scales (unlisted adapters: 0).
    pub fn set_global(&self, body: &Json) -> std::result::Result<(), String> {
        let scales = self.parse_scales(body, "lora-adapters")?;
        self.key_for(&scales)?;
        let mut g = self.scales.lock().map_err(|_| "LoRA scales poisoned".to_string())?;
        *g = scales;
        Ok(())
    }

    /// The adapter of set `key` (engine thread; `None` for the base set). Builds and caches the
    /// combined adapter on first use.
    pub(crate) fn resolve(&self, key: &AdapterSetKey) -> Result<Option<Arc<LoraAdapter>>> {
        if key.is_empty() {
            return Ok(None);
        }
        let mut cache = self.resolved.lock().map_err(|_| Error::Internal("LoRA set cache poisoned".into()))?;
        if let Some(pos) = cache.iter().position(|(k, _)| k == key) {
            let hit = cache.remove(pos);
            let ad = Arc::clone(&hit.1);
            cache.push(hit);
            return Ok(Some(ad));
        }
        let entries = self.entries();
        let parts: Vec<(&LoraAdapter, f32)> = key
            .entries()
            .map(|(i, s)| entries.get(i).map(|e| (&*e.adapter, s)).ok_or_else(|| Error::InvalidArgument(format!("unknown LoRA adapter id {i}"))))
            .collect::<Result<_>>()?;
        let ad = Arc::new(LoraAdapter::scaled_sum(&parts)?);
        if cache.len() >= MAX_RESOLVED_SETS {
            cache.remove(0);
        }
        cache.push((key.clone(), Arc::clone(&ad)));
        Ok(Some(ad))
    }
}

fn json_f32(s: f32) -> String {
    if s.fract() == 0.0 && s.abs() < 1e9 { format!("{s:.1}") } else { format!("{s}") }
}

/// DoRA / IA³ (non-additive) adapters may only be active alone at scale 1.
fn validate_set(ads: &[&LoraAdapter], key: &AdapterSetKey) -> std::result::Result<(), String> {
    let active: Vec<(usize, f32)> = key.entries().collect();
    for &(i, s) in &active {
        let Some(ad) = ads.get(i) else { return Err(format!("unknown LoRA adapter id {i}")) };
        if !ad.is_additive() && (s != 1.0 || active.len() > 1) {
            return Err(format!(
                "LoRA adapter {i} is DoRA/IA3 (not additive): it can only be active alone at scale 1"
            ));
        }
    }
    Ok(())
}

/// Load the startup adapters of `specs` for `model` (`init_without_apply`: all global scales 0).
pub(crate) fn load_bank_entries(model: &LlamaModel, specs: &[LoraSpec], init_without_apply: bool) -> Result<(Vec<LoadedLora>, Vec<f32>)> {
    let mut entries = Vec::with_capacity(specs.len());
    let mut scales = Vec::with_capacity(specs.len());
    for spec in specs {
        if !spec.scale.is_finite() {
            return Err(Error::InvalidArgument(format!("LoRA {}: scale must be finite", spec.path)));
        }
        let path = std::path::Path::new(&spec.path);
        let adapter = if path.is_file() {
            crate::lora::LoraAdapter::load_gguf(path, model)?
        } else {
            LoraAdapter::load(path, model)?
        };
        adapter.check_model(model)?;
        eprintln!("rustmlx serve: LoRA adapter {} = {} (scale {})", entries.len(), spec.path, spec.scale);
        entries.push(LoadedLora { path: spec.path.clone(), adapter: Arc::new(adapter) });
        scales.push(if init_without_apply { 0.0 } else { spec.scale });
    }
    Ok((entries, scales))
}

/// `GET /lora-adapters` and `POST /lora-adapters`.
pub(super) fn handle_lora_adapters(stream: &mut TcpStream, req: &HttpRequest, sched: &SharedScheduler) {
    if req.method == "GET" {
        let _ = write_json(stream, 200, &sched.lora.list_json());
        return;
    }
    let parsed = std::str::from_utf8(&req.body)
        .map_err(|_| "request body is not valid UTF-8".to_string())
        .and_then(|t| json::parse(t).map_err(|e| format!("invalid JSON: {e:?}")));
    match parsed.and_then(|body| sched.lora.set_global(&body)) {
        Ok(()) => {
            let _ = write_json(stream, 200, "{\"success\":true}");
        }
        Err(m) => {
            let _ = write_error(stream, 400, "invalid_request_error", &m);
        }
    }
}

/// A slot's adapter set: the KV namespace of its cache and the adapter its forwards run with.
#[derive(Clone, Default)]
pub(crate) struct SlotLora {
    pub(crate) key: AdapterSetKey,
    pub(crate) adapter: Option<Arc<LoraAdapter>>,
}

fn same_adapter(a: &Option<Arc<LoraAdapter>>, b: &Option<Arc<LoraAdapter>>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => Arc::ptr_eq(x, y),
        _ => false,
    }
}

/// [`LlamaModel::forward_batch_tokens_selected`] where slot `s` runs under `adapters[s]`: one
/// batched forward per distinct adapter (the base group keeps the native batched path), logits
/// rows reassembled in slot order (`all_rows[s]`: all `m_s` rows, else the last one).
pub(super) fn forward_batch_by_adapter(
    model: &LlamaModel,
    adapters: &[Option<Arc<LoraAdapter>>],
    slot_tokens: &[&[u32]],
    caches: &mut [&mut KvCache],
    capture_spec_steps: bool,
    all_rows: &[bool],
) -> Result<Array> {
    let n = slot_tokens.len();
    if adapters.len() != n || all_rows.len() != n || caches.len() != n {
        return Err(Error::Internal("forward_batch_by_adapter: mismatched lengths".into()));
    }
    let first = adapters.first().cloned().flatten();
    if adapters.iter().all(|a| same_adapter(a, &first)) {
        let _g = override_adapter(first);
        return model.forward_batch_tokens_selected(slot_tokens, caches, capture_spec_steps, all_rows);
    }
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for i in 0..n {
        match groups.iter_mut().find(|g| same_adapter(&adapters[g[0]], &adapters[i])) {
            Some(g) => g.push(i),
            None => groups.push(vec![i]),
        }
    }
    let undos: Vec<_> = caches.iter().map(|c| c.graph_undo()).collect();
    let mut rows: Vec<Option<Array>> = vec![None; n];
    let mut failed = None;
    {
        let mut free: Vec<Option<&mut KvCache>> = caches.iter_mut().map(|c| Some(&mut **c)).collect();
        let batch = GroupBatch { model, slot_tokens, capture_spec_steps, all_rows };
        for g in &groups {
            if let Err(e) = batch.run(g, adapters[g[0]].clone(), &mut free, &mut rows) {
                failed = Some(e);
                break;
            }
        }
    }
    if let Some(e) = failed {
        for (c, u) in caches.iter_mut().zip(undos) {
            c.restore_graph_undo(u);
        }
        return Err(e);
    }
    let parts: Vec<Array> = rows.into_iter().map(|r| r.ok_or_else(|| Error::Internal("missing adapter group rows".into()))).collect::<Result<_>>()?;
    let refs: Vec<&Array> = parts.iter().collect();
    Array::try_concatenate(&refs, 0)
}

/// The shared inputs of [`forward_batch_by_adapter`]'s per-adapter group forwards.
struct GroupBatch<'a> {
    model: &'a LlamaModel,
    slot_tokens: &'a [&'a [u32]],
    capture_spec_steps: bool,
    all_rows: &'a [bool],
}

impl GroupBatch<'_> {
    /// Forward the slots `g` under `adapter`, taking their caches from `free` and storing each
    /// slot's logits rows in `rows`.
    fn run(&self, g: &[usize], adapter: Option<Arc<LoraAdapter>>, free: &mut [Option<&mut KvCache>], rows: &mut [Option<Array>]) -> Result<()> {
        let toks: Vec<&[u32]> = g.iter().map(|&i| self.slot_tokens[i]).collect();
        let flags: Vec<bool> = g.iter().map(|&i| self.all_rows[i]).collect();
        let mut sub: Vec<&mut KvCache> = Vec::with_capacity(g.len());
        for &i in g {
            sub.push(free[i].take().ok_or_else(|| Error::Internal("slot in two adapter groups".into()))?);
        }
        let out = {
            let _g = override_adapter(adapter);
            self.model.forward_batch_tokens_selected(&toks, &mut sub, self.capture_spec_steps, &flags)?
        };
        let mut off = 0usize;
        for &i in g {
            let r = if self.all_rows[i] { self.slot_tokens[i].len() } else { 1 };
            rows[i] = Some(out.try_slice(0, off, off + r)?);
            off += r;
        }
        Ok(())
    }
}
