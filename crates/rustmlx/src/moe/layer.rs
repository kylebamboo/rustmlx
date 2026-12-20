//! Sparse MoE layer, packed expert weights, and Hugging Face / `mlx-lm` weight loading.

use super::{MAX_EXPERTS, check_packed, combine, route, sigmoid};
use crate::GgufWeight;
use crate::alloc::Storage;
use crate::array::Array;
use crate::nn::{Linear, Mlp, Quantization, Weights};
use crate::{BinaryOp, Dtype, Error, Result};
use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock, Weak};

struct FusedRouterGate {
    r_st: Weak<Storage>,
    g_st: Weak<Storage>,
    fused: Linear,
}

/// (node id, element offset) of a weight's first array.
type WeightKey = (usize, usize);

static ROUTER_GATE_CACHE: OnceLock<RwLock<HashMap<(WeightKey, WeightKey), FusedRouterGate>>> = OnceLock::new();

/// `((node id, element offset), storage, solo)`: the offset keeps two tensors of one mapped weight file (one storage
/// for the whole file) apart, and a node id reused after its array was freed names the same bytes only at the same offset.
fn linear_handle(l: &Linear) -> Option<((usize, usize), Arc<Storage>, bool)> {
    match l {
        Linear::Dense { w, bias } => {
            let solo = w.ref_count() == 1 && bias.as_ref().is_none_or(|b| b.ref_count() == 1);
            Some(((w.ptr_id() as usize, w.offset()), w.storage()?, solo))
        }
        Linear::Quantized { wq, scales, biases, bias, .. } => {
            let solo = wq.ref_count() == 1
                && scales.ref_count() == 1
                && biases.ref_count() == 1
                && bias.as_ref().is_none_or(|b| b.ref_count() == 1);
            Some(((wq.ptr_id() as usize, wq.offset()), wq.storage()?, solo))
        }
        Linear::Gguf { w, bias } => {
            let (qs, meta) = w.planes();
            let solo = bias.as_ref().is_none_or(|b| b.ref_count() == 1) && meta.storage().is_some();
            Some(((qs.ptr_id() as usize, qs.offset()), qs.storage()?, solo))
        }
    }
}

fn lookup_router_shared_gate(router: &Linear, gate: &Linear) -> Option<Linear> {
    let ((rk, rst, r_solo), (gk, gst, g_solo)) = (linear_handle(router)?, linear_handle(gate)?);
    if !r_solo || !g_solo {
        return None;
    }
    let guard = ROUTER_GATE_CACHE.get()?.read().ok()?;
    let entry = guard.get(&(rk, gk))?;
    if !entry.r_st.upgrade().is_some_and(|s| Arc::ptr_eq(&s, &rst))
        || !entry.g_st.upgrade().is_some_and(|s| Arc::ptr_eq(&s, &gst))
    {
        return None;
    }
    entry.fused.try_slice_rows(0, entry.fused.out_features()).ok()
}

/// One projection of every expert, packed: dense [E, N, K], MLX-quantised, or GGUF
/// block-quantised (an `ffn_*_exps` tensor).
pub enum Experts {
    Dense { w: Array },
    Quantized { wq: Array, scales: Array, biases: Array, group: usize, bits: u32 },
    Gguf { w: GgufWeight },
}

impl Experts {
    /// `{name}.weight` [E, N, K] (+ `.scales` / `.biases` if quantised; group and bits from
    /// the config's quantisation for `name`).
    pub fn load(w: &Weights, name: &str, quant: Option<&Quantization>) -> Result<Experts> {
        if let Some(g) = w.gguf(&format!("{name}.weight")) {
            if g.shape().len() != 3 {
                return Err(Error::Format(format!("{name}: GGUF packed experts of shape {:?}", g.shape())));
            }
            return Ok(Experts::Gguf { w: g.clone() });
        }
        let weight = w.get(&format!("{name}.weight"))?;
        if !w.contains(&format!("{name}.scales")) {
            if weight.ndim() != 3 {
                return Err(Error::Format(format!("{name}: packed experts of shape {:?}", weight.shape())));
            }
            return Ok(Experts::Dense { w: weight });
        }
        let q = quant.ok_or_else(|| Error::Format(format!("{name} is quantised but config.json has no quantization")))?;
        let (group, bits) = q.for_module(name).ok_or_else(|| Error::Format(format!("{name} is quantised but configured unquantised")))?;
        let (scales, biases) = (w.get(&format!("{name}.scales"))?, w.get(&format!("{name}.biases"))?);
        check_packed(&weight, &scales, &biases, group, bits).map_err(|e| Error::Format(format!("{name}: {e}")))?;
        Ok(Experts::Quantized { wq: weight, scales, biases, group, bits })
    }

    /// Standard Hugging Face per-expert 2-D dense float tensors
    /// `{prefix}.{0..num_experts}.{proj}.weight` (`[N, K]`), stacked once in ascending expert
    /// order into `Experts::Dense { w: [E, N, K] }` (docs/FP_CONTRACT_LORA_MERGE.md §4.1).
    pub fn load_hf_per_expert(w: &Weights, prefix: &str, proj: &str, num_experts: usize) -> Result<Experts> {
        if num_experts == 0 {
            return Err(Error::Format(format!("{prefix}: num_experts must be > 0")));
        }
        if w.contains(&format!("{prefix}.{num_experts}.{proj}.weight")) {
            return Err(Error::Format(format!("{prefix}: found extra expert {num_experts} beyond num_experts {num_experts}")));
        }
        let mut planes = Vec::with_capacity(num_experts);
        let mut want_shape: Option<(usize, usize, Dtype)> = None;
        for e in 0..num_experts {
            let base = format!("{prefix}.{e}.{proj}");
            if w.contains(&format!("{base}.scales")) || w.gguf(&format!("{base}.weight")).is_some() {
                return Err(Error::Unsupported(format!("{base}: quantised per-expert MoE tensors are not supported (expected dense float or packed switch_mlp)")));
            }
            if w.contains(&format!("{base}.bias")) {
                return Err(Error::Unsupported(format!("{base}: MoE expert bias is not supported")));
            }
            let t = w.get(&format!("{base}.weight"))?;
            let &[n, k] = t.shape() else {
                return Err(Error::Format(format!("{base}.weight: expected 2-D [N, K], got {:?}", t.shape())));
            };
            if !t.dtype().is_float() {
                return Err(Error::Unsupported(format!("{base}.weight: expected float dtype, got {:?}", t.dtype())));
            }
            match want_shape {
                None => want_shape = Some((n, k, t.dtype())),
                Some((wn, wk, wdt)) if (n, k, t.dtype()) != (wn, wk, wdt) => {
                    return Err(Error::Format(format!("{base}.weight is [{n}, {k}] {:?}, expected [{wn}, {wk}] {wdt:?}", t.dtype())));
                }
                Some(_) => {}
            }
            planes.push(t.try_reshape(&[1, n, k])?);
        }
        let refs: Vec<&Array> = planes.iter().collect();
        let stacked = Array::try_concatenate(&refs, 0)?.try_contiguous()?;
        crate::eval(&[&stacked])?;
        Ok(Experts::Dense { w: stacked })
    }

    /// Hugging Face `transformers >= 5.0` fused 3-D dense float expert layout:
    /// `{prefix}.gate_up_proj[.weight]` (`[E, 2 * I_moe, D]`) and `{prefix}.down_proj[.weight]`
    /// (`[E, D, I_moe]`), split once along axis 1 into `(gate, up, down)` `Experts::Dense`.
    pub fn load_hf_fused_v5(w: &Weights, prefix: &str, cfg: &MoeConfig) -> Result<(Experts, Experts, Experts)> {
        let get_one = |stem: &str| -> Result<Array> {
            let (bare, wt) = (format!("{prefix}.{stem}"), format!("{prefix}.{stem}.weight"));
            match (w.contains(&bare), w.contains(&wt)) {
                (true, true) => Err(Error::Format(format!("{prefix}: ambiguous {bare} and {wt}"))),
                (true, false) => w.get(&bare),
                (false, true) => w.get(&wt),
                (false, false) => Err(Error::Format(format!("{prefix}: missing {bare}"))),
            }
        };
        let gu = get_one("gate_up_proj")?;
        let dn = get_one("down_proj")?;
        if !gu.dtype().is_float() || gu.dtype() != dn.dtype() {
            return Err(Error::Unsupported(format!(
                "{prefix}: fused experts must be matching float tensors, got {:?} and {:?}",
                gu.dtype(),
                dn.dtype()
            )));
        }
        let (&[ge, gi2, gd], &[de, dd, di]) = (gu.shape(), dn.shape()) else {
            return Err(Error::Format(format!(
                "{prefix}: fused experts must be 3-D, got gate_up {:?} and down {:?}",
                gu.shape(),
                dn.shape()
            )));
        };
        let (e, im) = (cfg.num_experts, cfg.moe_intermediate_size);
        if ge != e || de != e || gi2 != 2 * im || di != im || gd != dd {
            return Err(Error::Format(format!(
                "{prefix}: fused experts gate_up {:?} / down {:?} do not match E={e}, I_moe={im}",
                gu.shape(),
                dn.shape()
            )));
        }
        let gate = gu.try_slice(1, 0, im)?.try_contiguous()?;
        let up = gu.try_slice(1, im, gi2)?.try_contiguous()?;
        let down = dn.try_contiguous()?;
        crate::eval(&[&gate, &up, &down])?;
        Ok((Experts::Dense { w: gate }, Experts::Dense { w: up }, Experts::Dense { w: down }))
    }

    /// The arrays holding the experts (weights, or quantised planes).
    pub fn arrays(&self) -> Vec<Array> {
        match self {
            Experts::Dense { w } => vec![w.clone()],
            Experts::Quantized { wq, scales, biases, .. } => vec![wq.clone(), scales.clone(), biases.clone()],
            Experts::Gguf { w } => {
                w.distinct_planes().into_iter().cloned().collect()
            }
        }
    }

    /// Experts E.
    pub fn num_experts(&self) -> usize {
        match self {
            Experts::Dense { w } => w.shape()[0],
            Experts::Quantized { wq, .. } => wq.shape()[0],
            Experts::Gguf { w } => w.shape()[0],
        }
    }

    /// (N, K): outputs and inputs per expert.
    pub fn dims(&self) -> (usize, usize) {
        match self {
            Experts::Dense { w } => (w.shape()[1], w.shape()[2]),
            Experts::Quantized { wq, scales, group, .. } => (wq.shape()[1], scales.shape()[2] * group),
            Experts::Gguf { w } => (w.shape()[1], w.shape()[2]),
        }
    }

    /// `y[t, j] = x[t, j] @ W[idx[t, j]]^T`.
    pub fn forward(&self, x: &Array, idx: &Array) -> Result<Array> {
        self.forward_with(x, idx, crate::MatmulImpl::Exact)
    }

    pub fn forward_with(&self, x: &Array, idx: &Array, mm: crate::MatmulImpl) -> Result<Array> {
        match self {
            Experts::Dense { w } => {
                if x.dtype() == Dtype::F32 && matches!(w.dtype(), Dtype::F16 | Dtype::BF16) {
                    mm.gather_matmul_f32(&x.try_astype(w.dtype())?, idx, w)
                } else {
                    mm.gather_matmul(x, idx, w)
                }
            }
            Experts::Quantized { wq, scales, biases, group, bits } => x.try_gather_qmatmul(idx, wq, scales, biases, *group, *bits),
            Experts::Gguf { w } => mm.gather_gguf_matmul(x, idx, w),
        }
    }
}

/// Shared expert added once after the routed combine: `sigmoid(gate(x)) * mlp(x)` on Qwen2-MoE
/// / Qwen3.5-MoE / Qwen4, or ungated `mlp(x)` when `gate` is `None` (Llama 4).
pub struct SharedExpert {
    pub mlp: Mlp,
    /// Optional `shared_expert_gate`, `[1, D]`.
    pub gate: Option<Linear>,
}

/// DeepSeek-V3 / GLM-5 / Kimi K2 routing extensions (post-expert sigmoid, `exp_probs_b` bias,
/// grouped top-k `n_group`/`topk_group`, and `routed_scaling_factor`).
#[derive(Clone, Debug, PartialEq)]
pub struct V3RoutingConfig {
    pub sigmoid_routing: bool,
    pub routed_scaling_factor: f32,
    pub n_group: usize,
    pub topk_group: usize,
}

impl Default for V3RoutingConfig {
    fn default() -> Self {
        V3RoutingConfig {
            sigmoid_routing: false,
            routed_scaling_factor: 1.0,
            n_group: 1,
            topk_group: 1,
        }
    }
}

impl V3RoutingConfig {
    pub fn is_active(&self) -> bool {
        self.sigmoid_routing || self.n_group > 1 || self.routed_scaling_factor != 1.0
    }
}

/// MoE hyper-parameters (`config.json`, or its `text_config`).
#[derive(Clone, Debug, PartialEq)]
pub struct MoeConfig {
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    /// Shared expert FFN intermediate width (`Some(I_shared)` on Qwen2-MoE / Qwen3.5-MoE / Qwen4 / Llama 4).
    pub shared_intermediate_size: Option<usize>,
    pub norm_topk_prob: bool,
    /// Layer i is sparse iff i is not in `mlp_only_layers` and (i + 1) % step == 0 (HF).
    pub decoder_sparse_step: usize,
    pub mlp_only_layers: Vec<usize>,
    /// Llama 4 routing: `top_k` on raw logits, `sigmoid` weight applied to the expert input before
    /// `gate_proj`/`up_proj` rather than after `down_proj` (docs/FP_CONTRACT_LLAMA4.md §2).
    pub sigmoid_pre_input: bool,
    /// DeepSeek-V3 / GLM-5 / Kimi K2 routing options (defaults to standard softmax routing).
    pub v3_routing: V3RoutingConfig,
}

impl MoeConfig {
    /// `None` if the config has no `num_experts` (or 0): a dense model.
    pub fn from_json(t: &crate::json::Json) -> Result<Option<MoeConfig>> {
        use crate::json::Json;
        let int = |k: &str| t.get(k).and_then(Json::as_u64).and_then(|v| usize::try_from(v).ok());
        let Some(num_experts) = int("num_experts").or_else(|| int("n_routed_experts")).filter(|&e| e > 0) else {
            return Ok(None);
        };
        if num_experts > MAX_EXPERTS {
            return Err(Error::Unsupported(format!("config.json: {num_experts} experts (at most {MAX_EXPERTS})")));
        }
        let need = |k: &str| int(k).ok_or_else(|| Error::Format(format!("config.json: MoE model without integer {k}")));
        let k = need("num_experts_per_tok")?;
        if k == 0 || k > num_experts {
            return Err(Error::Format(format!("config.json: num_experts_per_tok {k} with {num_experts} experts")));
        }
        let mut only: Vec<usize> = match t.get("mlp_only_layers") {
            Some(Json::Array(v)) => v.iter().map(|x| x.as_u64().and_then(|v| usize::try_from(v).ok()).ok_or_else(|| Error::Format("config.json: mlp_only_layers".into()))).collect::<Result<_>>()?,
            _ => vec![],
        };
        if let Some(first_k) = int("first_k_dense_replace") {
            for i in 0..first_k {
                if !only.contains(&i) {
                    only.push(i);
                }
            }
        }
        let n_group = int("n_group").unwrap_or(1);
        let topk_group = int("topk_group").unwrap_or(1);
        if n_group == 0 || topk_group == 0 || topk_group > n_group {
            return Err(Error::Format(format!(
                "config.json: invalid grouped routing n_group={n_group}, topk_group={topk_group}"
            )));
        }
        let v3_routing = V3RoutingConfig {
            sigmoid_routing: t.get("scoring_func").and_then(Json::as_str) == Some("sigmoid"),
            routed_scaling_factor: t.get("routed_scaling_factor").and_then(Json::as_f64).map_or(1.0, |v| v as f32),
            n_group,
            topk_group,
        };
        Ok(Some(MoeConfig {
            num_experts,
            num_experts_per_tok: k,
            moe_intermediate_size: need("moe_intermediate_size")?,
            shared_intermediate_size: int("shared_expert_intermediate_size").filter(|&w| w > 0),
            // HF's defaults when the key is absent: Qwen3-VL-MoE and Qwen3.5-MoE always
            // renormalise; Qwen3-MoE and Qwen2-MoE configs default to false
            norm_topk_prob: match t.get("norm_topk_prob") {
                Some(v) => v.as_bool().ok_or_else(|| Error::Format("config.json: norm_topk_prob must be a boolean".into()))?,
                None => t.get("model_type").and_then(Json::as_str).is_some_and(|m| m.starts_with("qwen3_vl_moe") || m.starts_with("qwen3_5_moe")),
            },
            decoder_sparse_step: int("decoder_sparse_step").unwrap_or(1).max(1),
            mlp_only_layers: only,
            sigmoid_pre_input: false,
            v3_routing,
        }))
    }

    /// Whether layer `i` is a sparse MoE layer.
    pub fn is_sparse(&self, i: usize) -> bool {
        !self.mlp_only_layers.contains(&i) && (i + 1).is_multiple_of(self.decoder_sparse_step)
    }
}

/// A sparse MoE feed-forward layer (Qwen3-MoE; Qwen2-MoE with its shared expert).
pub struct SparseMoe {
    /// Router `gate`: [E, D].
    pub router: Linear,
    pub gate: Experts,
    pub up: Experts,
    pub down: Experts,
    pub top_k: usize,
    pub norm_topk_prob: bool,
    pub sigmoid_pre_input: bool,
    pub v3_routing: V3RoutingConfig,
    /// Optional DeepSeek-V3 / GLM-5 / Kimi K2 router bias (`[E]` in `F32`, `e_score_correction_bias`
    /// / `exp_probs_b`): added only for expert selection, while output weights come from un-biased probs.
    pub exp_probs_b: Option<Array>,
    pub shared: Option<SharedExpert>,
}

/// The intermediate arrays of one MoE forward (tests, diagnostics).
pub struct MoeTrace {
    pub idx: Array,
    pub weights: Array,
    pub out: Array,
}

impl SparseMoe {
    /// `mlx-lm` / `mlx-vlm` packed layout (`{p}.switch_mlp.{gate,up,down}_proj`) or standard
    /// Hugging Face dense per-expert 2-D layout (`{p}.experts.{0..E}.{gate,up,down}_proj`),
    /// with `{p}.gate` (router) and optional `{p}.shared_expert.*` + `{p}.shared_expert_gate`.
    pub fn load(w: &Weights, p: &str, cfg: &MoeConfig, quant: Option<&Quantization>) -> Result<SparseMoe> {
        let switch_prefix = format!("{p}.switch_mlp.");
        let hf_prefix = format!("{p}.experts.");
        let (v5_gu, v5_gu_w) = (format!("{p}.experts.gate_up_proj"), format!("{p}.experts.gate_up_proj.weight"));
        let (v5_dn, v5_dn_w) = (format!("{p}.experts.down_proj"), format!("{p}.experts.down_proj.weight"));
        let is_v5 = |n: &str| n == v5_gu || n == v5_gu_w || n == v5_dn || n == v5_dn_w;
        let has_switch = w.names().any(|n| n.starts_with(&switch_prefix));
        let has_v5 = w.names().any(is_v5);
        let has_hf = w.names().any(|n| n.starts_with(&hf_prefix) && !is_v5(n));
        if usize::from(has_switch) + usize::from(has_hf) + usize::from(has_v5) > 1 {
            return Err(Error::Format(format!("{p}: ambiguous MoE weights (mixed switch_mlp.*, per-expert experts.*, or fused experts.gate_up_proj)")));
        }
        if !has_switch && !has_hf && !has_v5 {
            return Err(Error::Unsupported(format!(
                "{p}: MoE experts must use packed {p}.switch_mlp.*, dense per-expert {p}.experts.{{0..{}}}.*, or fused {p}.experts.gate_up_proj",
                cfg.num_experts
            )));
        }
        let lin = |n: &str| Linear::load(w, n, quant);
        let (gate, up, down) = if has_switch {
            let ex = |n: &str| Experts::load(w, &format!("{p}.switch_mlp.{n}"), quant);
            (ex("gate_proj")?, ex("up_proj")?, ex("down_proj")?)
        } else if has_v5 {
            Experts::load_hf_fused_v5(w, &format!("{p}.experts"), cfg)?
        } else {
            let ep = format!("{p}.experts");
            (
                Experts::load_hf_per_expert(w, &ep, "gate_proj", cfg.num_experts)?,
                Experts::load_hf_per_expert(w, &ep, "up_proj", cfg.num_experts)?,
                Experts::load_hf_per_expert(w, &ep, "down_proj", cfg.num_experts)?,
            )
        };
        let shared = if w.contains(&format!("{p}.shared_expert.gate_proj.weight")) {
            let (gp, up, dn) = (lin(&format!("{p}.shared_expert.gate_proj"))?, lin(&format!("{p}.shared_expert.up_proj"))?, lin(&format!("{p}.shared_expert.down_proj"))?);
            let g = if w.contains(&format!("{p}.shared_expert_gate.weight")) {
                Some(lin(&format!("{p}.shared_expert_gate"))?)
            } else {
                None
            };
            // shapes against the router's input width D, checked here rather than at the
            // first forward
            let d = lin(&format!("{p}.gate"))?.in_features();
            let si = gp.out_features();
            let g_ok = g.as_ref().is_none_or(|gl| gl.in_features() == d && gl.out_features() == 1);
            if gp.in_features() != d || up.in_features() != d || up.out_features() != si || dn.in_features() != si || dn.out_features() != d || !g_ok {
                return Err(Error::Format(format!("{p}: shared expert shapes do not match hidden size {d}")));
            }
            if let Some(want_si) = cfg.shared_intermediate_size
                && si != want_si
            {
                return Err(Error::Format(format!("{p}: shared expert intermediate size {si} != config {want_si}")));
            }
            Some(SharedExpert { mlp: Mlp { gate_up: crate::nn::Projections::new(vec![gp, up])?, down: dn }, gate: g })
        } else {
            let shared_pfx = format!("{p}.shared_expert.");
            let sh_gate = format!("{p}.shared_expert_gate.weight");
            if w.names().any(|n| n.starts_with(&shared_pfx)) || w.contains(&sh_gate) {
                return Err(Error::Format(format!("{p}: incomplete shared_expert weights")));
            }
            if let Some(want_si) = cfg.shared_intermediate_size {
                return Err(Error::Format(format!(
                    "{p}: config sets shared_expert_intermediate_size = {want_si}, but {p}.shared_expert.gate_proj.weight is missing"
                )));
            }
            None
        };
        let bias_key_hf = format!("{p}.gate.e_score_correction_bias");
        let bias_key_gg = format!("{p}.exp_probs_b.bias");
        let exp_probs_b = if w.contains(&bias_key_hf) {
            Some(w.get(&bias_key_hf)?)
        } else if w.contains(&bias_key_gg) {
            Some(w.get(&bias_key_gg)?)
        } else {
            None
        };
        if let Some(ref b) = exp_probs_b
            && b.shape() != [cfg.num_experts]
        {
            return Err(Error::Format(format!(
                "{p}: exp_probs_b shape {:?} != [{}]",
                b.shape(),
                cfg.num_experts
            )));
        }
        let m = SparseMoe {
            router: lin(&format!("{p}.gate"))?,
            gate,
            up,
            down,
            top_k: cfg.num_experts_per_tok,
            norm_topk_prob: cfg.norm_topk_prob,
            sigmoid_pre_input: cfg.sigmoid_pre_input,
            v3_routing: cfg.v3_routing.clone(),
            exp_probs_b,
            shared,
        };
        let e = m.router.out_features();
        let (i, d) = m.gate.dims();
        let ok = e == cfg.num_experts
            && [&m.gate, &m.up, &m.down].iter().all(|x| x.num_experts() == e)
            && m.up.dims() == (i, d)
            && m.down.dims() == (d, i)
            && i == cfg.moe_intermediate_size
            && m.router.in_features() == d;
        if !ok {
            return Err(Error::Format(format!("{p}: router [{e}, {}] and experts gate {:?} up {:?} down {:?} do not match num_experts {} / moe_intermediate_size {}", m.router.in_features(), m.gate.dims(), m.up.dims(), m.down.dims(), cfg.num_experts, cfg.moe_intermediate_size)));
        }
        m.cache_router_shared_gate()?;
        Ok(m)
    }

    /// Pre-fuse `[router; shared.gate]` (`[E + 1, D]`) for `T = 1` decode (`0-ULP` identical).
    pub(crate) fn cache_router_shared_gate(&self) -> Result<()> {
        let Some(sh) = &self.shared else { return Ok(()) };
        let Some(g) = &sh.gate else { return Ok(()) };
        let (Some((rk, rst, _)), Some((gk, gst, _))) = (linear_handle(&self.router), linear_handle(g)) else {
            return Ok(());
        };
        let Some(fused) = Linear::fuse(&[&self.router, g])? else { return Ok(()) };
        let lock = ROUTER_GATE_CACHE.get_or_init(|| RwLock::new(HashMap::new()));
        if let Ok(mut map) = lock.write() {
            map.retain(|_, v| v.r_st.strong_count() > 0 && v.g_st.strong_count() > 0);
            map.insert(
                (rk, gk),
                FusedRouterGate {
                    r_st: Arc::downgrade(&rst),
                    g_st: Arc::downgrade(&gst),
                    fused,
                },
            );
        }
        Ok(())
    }

    /// The layer on `x` [.., D] (same shape out).
    pub fn forward(&self, x: &Array) -> Result<Array> {
        self.forward_with(x, crate::MatmulImpl::Exact)
    }

    pub fn forward_with(&self, x: &Array, mm: crate::MatmulImpl) -> Result<Array> {
        Ok(self.forward_traced_with(x, mm)?.out)
    }

    /// As [`SparseMoe::forward`], also returning the routing.
    pub fn forward_traced(&self, x: &Array) -> Result<MoeTrace> {
        self.forward_traced_with(x, crate::MatmulImpl::Exact)
    }

    /// Compute only the top-k expert routing `(idx [T, top_k], weights [T, top_k])` for `x`
    /// without running any expert MLPs (used by MoE diagnostics and expert-granular abliteration).
    pub fn route_tokens(&self, x: &Array) -> Result<(Array, Array)> {
        let d = x.shape().last().copied().unwrap_or(0);
        let t = x.size().checked_div(d).unwrap_or(0);
        if t == 0 || d == 0 {
            return Err(Error::InvalidArgument(format!("route_tokens requires non-empty input, got {:?}", x.shape())));
        }
        let h = x.try_reshape(&[t, d])?;
        let dt = h.dtype();
        let logits = self.router.forward(&h)?;
        if self.sigmoid_pre_input {
            let l32 = logits.try_astype(Dtype::F32)?;
            let idx = l32.try_top_k(self.top_k)?;
            let w = sigmoid(&l32.try_gather_last(&idx)?, dt)?;
            Ok((idx, w))
        } else if self.v3_routing.is_active() || self.exp_probs_b.is_some() {
            route_v3(&logits, self.top_k, self.norm_topk_prob, &self.v3_routing, self.exp_probs_b.as_ref(), dt)
        } else {
            route(&logits, self.top_k, self.norm_topk_prob, dt)
        }
    }

    /// The routed forward with every projection under `mm`: it does not apply Mistral Small 4's exact down
    /// projection (use [`SparseMoe::forward_down_with`], which the decoder does).
    pub fn forward_traced_with(&self, x: &Array, mm: crate::MatmulImpl) -> Result<MoeTrace> {
        self.forward_traced_down(x, mm, mm)
    }

    /// [`SparseMoe::forward_with`] with the down projection under `mm_down` (the rest under `mm`).
    /// Mistral Small 4's SwiGLU outputs exceed the half range the T1 tile kernels stage their input
    /// in, so its down projection takes the f32 `Exact` schedule.
    pub fn forward_down_with(&self, x: &Array, mm: crate::MatmulImpl, mm_down: crate::MatmulImpl) -> Result<Array> {
        Ok(self.forward_traced_down(x, mm, mm_down)?.out)
    }

    fn forward_traced_down(&self, x: &Array, mm: crate::MatmulImpl, mm_down: crate::MatmulImpl) -> Result<MoeTrace> {
        let d = x.shape().last().copied().unwrap_or(0);
        let t = x.size().checked_div(d).unwrap_or(0);
        let h = x.try_reshape(&[t, d])?;
        let dt = h.dtype();
        let (logits, sh_gate_raw) = if t <= 64
            && let Some(s) = &self.shared
            && let Some(g) = &s.gate
            && let Some(fused) = lookup_router_shared_gate(&self.router, g)
        {
            let e = self.router.out_features();
            let both = fused.forward_with(&h, mm)?;
            (both.try_slice(1, 0, e)?, Some(both.try_slice(1, e, e + 1)?))
        } else {
            (self.router.forward_with(&h, mm)?, None)
        };
        // Emit shared-expert MLP before routed experts so the concurrent scheduler overlaps it
        // with `RouteTopK`, `RouteWeights`, and `moe_bucket` barriers (`0-ULP` identical).
        let sh_mlp_out = match &self.shared {
            Some(s) => Some(s.mlp.forward_down_with(&h, mm, mm_down)?),
            None => None,
        };
        let (idx, w, hb) = if self.sigmoid_pre_input {
            let l32 = logits.try_astype(Dtype::F32)?;
            let idx = l32.try_top_k(self.top_k)?;
            let w = sigmoid(&l32.try_gather_last(&idx)?, dt)?;
            let hb = h.try_reshape(&[t, 1, d])?.try_broadcast_to(&[t, self.top_k, d])?.try_binary(&w.try_reshape(&[t, self.top_k, 1])?, BinaryOp::Mul)?;
            (idx, w, hb)
        } else if self.v3_routing.is_active() || self.exp_probs_b.is_some() {
            let (idx, w) = route_v3(
                &logits,
                self.top_k,
                self.norm_topk_prob,
                &self.v3_routing,
                self.exp_probs_b.as_ref(),
                dt,
            )?;
            let hb = h.try_reshape(&[t, 1, d])?.try_broadcast_to(&[t, self.top_k, d])?;
            (idx, w, hb)
        } else {
            let (idx, w) = route(&logits, self.top_k, self.norm_topk_prob, dt)?;
            let hb = h.try_reshape(&[t, 1, d])?.try_broadcast_to(&[t, self.top_k, d])?;
            (idx, w, hb)
        };
        let a = match (&self.gate, &self.up) {
            (Experts::Gguf { w: g }, Experts::Gguf { w: u }) => mm.gather_gguf_swiglu(&hb, &idx, g, u)?,
            (
                Experts::Quantized { wq: gw, scales: gs, biases: gb, group: gg, bits: gbits },
                Experts::Quantized { wq: uw, scales: us, biases: ub, group: ug, bits: ubits },
            ) => hb.try_gather_q_swiglu(&idx, (gw, gs, gb, *gg, *gbits), (uw, us, ub, *ug, *ubits))?,
            _ => Array::try_swiglu(&self.gate.forward_with(&hb, &idx, mm)?, &self.up.forward_with(&hb, &idx, mm)?)?,
        };
        let y = self.down.forward_with(&a, &idx, mm_down)?;
        let mut out = if self.sigmoid_pre_input {
            let mut acc = y.try_slice(1, 0, 1)?.try_reshape(&[t, d])?;
            for s in 1..self.top_k {
                acc = acc.try_binary(&y.try_slice(1, s, s + 1)?.try_reshape(&[t, d])?, BinaryOp::Add)?;
            }
            acc
        } else {
            combine(&w, &y)?
        };
        if let (Some(s), Some(mut sh)) = (&self.shared, sh_mlp_out) {
            if let Some(g) = &s.gate {
                let g_out = match sh_gate_raw {
                    Some(raw) => raw.try_broadcast_to(&[t, d])?,
                    None => g.forward_with(&h, mm)?,
                };
                sh = sigmoid(&g_out, dt)?.try_binary(&sh, BinaryOp::Mul)?;
            }
            out = out.try_binary(&sh, BinaryOp::Add)?;
        }
        Ok(MoeTrace { idx, weights: w, out: out.try_reshape(x.shape())? })
    }
}

/// DeepSeek-V3 / GLM-5 / Kimi K2 MoE routing (`0-ULP` GPU == CPU over contracted `Array` ops):
/// post-expert sigmoid (or softmax), optional `exp_probs_b` selection bias, optional grouped
/// top-k (`n_group`, `topk_group`), optional renormalization (`+ 1e-20`), and `routed_scaling_factor`.
pub fn route_v3(
    logits: &Array,
    top_k: usize,
    norm_topk_prob: bool,
    cfg: &V3RoutingConfig,
    exp_probs_b: Option<&Array>,
    dt: Dtype,
) -> Result<(Array, Array)> {
    let &[t, e] = logits.shape() else {
        return Err(Error::InvalidArgument(format!("route_v3: expected [T, E], got {:?}", logits.shape())));
    };
    let dev = logits.device();
    let l32 = logits.try_astype(Dtype::F32)?;
    let probs = if cfg.sigmoid_routing {
        sigmoid(&l32, Dtype::F32)?
    } else {
        l32.try_softmax(-1)?
    };
    let mut sel = if let Some(bias) = exp_probs_b {
        if bias.shape() != [e] && bias.shape() != [1, e] {
            return Err(Error::InvalidArgument(format!(
                "route_v3: exp_probs_b shape {:?} incompatible with num_experts {e}",
                bias.shape()
            )));
        }
        let b32 = bias.try_astype(Dtype::F32)?.try_reshape(&[1, e])?;
        probs.try_binary(&b32, BinaryOp::Add)?
    } else {
        probs.clone()
    };
    if cfg.n_group > 1 {
        if cfg.topk_group == 0 || cfg.topk_group > cfg.n_group {
            return Err(Error::InvalidArgument(format!(
                "route_v3: invalid topk_group ({}) for n_group ({})",
                cfg.topk_group, cfg.n_group
            )));
        }
        if !e.is_multiple_of(cfg.n_group) {
            return Err(Error::InvalidArgument(format!(
                "route_v3: num_experts ({e}) not divisible by n_group ({})",
                cfg.n_group
            )));
        }
        let g_sz = e / cfg.n_group;
        if top_k > cfg.topk_group * g_sz {
            return Err(Error::InvalidArgument(format!(
                "route_v3: top_k ({top_k}) exceeds selected group capacity ({} * {g_sz})",
                cfg.topk_group
            )));
        }
        if cfg.topk_group < cfg.n_group {
            let sel_g = sel.try_reshape(&[t, cfg.n_group, g_sz])?;
            let g_scores = if exp_probs_b.is_some() && g_sz >= 2 {
                let top2 = sel_g.try_top_k(2)?;
                sel_g.try_gather_last(&top2)?.try_sum_axes(&[-1], false)?
            } else {
                let top1 = sel_g.try_top_k(1)?;
                sel_g.try_gather_last(&top1)?.try_reshape(&[t, cfg.n_group])?
            };
            let g_idx = g_scores.try_top_k(cfg.topk_group)?;
            let ones = Array::from_slice(&[1.0f32], &[1], dev)?.try_broadcast_to(&[t, cfg.topk_group])?.try_contiguous()?;
            let g_mask = Array::try_scatter_along_last(&ones, &g_idx, cfg.n_group)?.try_sum_axes(&[-2], false)?;
            let zero = Array::from_slice(&[0.0f32], &[1], dev)?;
            let neg_inf = Array::from_slice(&[f32::NEG_INFINITY], &[1], dev)?.try_broadcast_to(&[t, cfg.n_group, g_sz])?;
            let keep = g_mask
                .try_reshape(&[t, cfg.n_group, 1])?
                .try_broadcast_to(&[t, cfg.n_group, g_sz])?
                .try_compare(&zero, crate::CompareOp::Gt)?;
            sel = Array::try_where(&keep, &sel_g, &neg_inf)?.try_reshape(&[t, e])?;
        }
    }
    let idx = sel.try_top_k(top_k)?;
    let mut w = probs.try_gather_last(&idx)?;
    if norm_topk_prob {
        let eps = Array::from_slice(&[1e-20f32], &[1], dev)?;
        let denom = w.try_sum_axes(&[-1], true)?.try_binary(&eps, BinaryOp::Add)?;
        w = w.try_binary(&denom, BinaryOp::Div)?;
    }
    if cfg.routed_scaling_factor != 1.0 {
        let sc = Array::from_slice(&[cfg.routed_scaling_factor], &[1], dev)?;
        w = w.try_binary(&sc, BinaryOp::Mul)?;
    }
    Ok((idx, w.try_astype(dt)?))
}
