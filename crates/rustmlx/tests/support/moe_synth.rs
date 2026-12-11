//! Synthetic Qwen3-MoE / Qwen2-MoE-style checkpoints and an independent per-token forward
//! (shared by the MoE model and training tests).
#![allow(dead_code, clippy::unwrap_used, clippy::expect_used)]

use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::nn::Weights;
use rustmlx::{Array, AttnMask, Device, quantize, safetensors};
use std::path::{Path, PathBuf};

pub const D: usize = 64;
pub const H: usize = 4;
pub const HKV: usize = 2;
pub const HD: usize = 16;
pub const E: usize = 8;
pub const KSEL: usize = 2;
pub const I: usize = 64; // moe_intermediate_size
pub const SI: usize = 64; // shared expert intermediate size
pub const V: usize = 96;
pub const L: usize = 2;
pub const THETA: f64 = 1_000_000.0;
pub const EPS: f32 = 1e-6;
pub const GROUP: usize = 32;

#[derive(Copy, Clone, Debug)]
pub struct Spec {
    /// experts and router MLX-quantised (4-bit, group 32)
    pub quant_experts: bool,
    /// attention projections MLX-quantised
    pub quant_attn: bool,
    /// Qwen2-MoE shared expert (+ gate)
    pub shared: bool,
    pub norm_topk: bool,
    pub experts: usize,
    pub k: usize,
    /// weights' and activations' dtype (bf16 as the real checkpoint; f32 makes every
    /// accumulation order visible in the logits)
    pub dtype: Dtype,
}

impl Spec {
    pub fn qwen3(quant: bool) -> Spec {
        Spec { quant_experts: quant, quant_attn: quant, shared: false, norm_topk: true, experts: E, k: KSEL, dtype: Dtype::BF16 }
    }
    pub fn qwen2(quant: bool) -> Spec {
        Spec { quant_experts: quant, quant_attn: quant, shared: true, norm_topk: false, experts: E, k: KSEL, dtype: Dtype::BF16 }
    }
}

pub struct Synth {
    pub t: Vec<(String, Vec<f32>, Vec<usize>)>,
    pub spec: Spec,
}

pub fn synth(spec: Spec, seed: u64) -> Synth {
    let mut r = Rng::new(seed);
    let mut t = vec![];
    let e = spec.experts;
    let mut add = |name: String, shape: Vec<usize>, scale: f32, center: f32| {
        let n = shape.iter().product();
        t.push((name, (0..n).map(|_| center + r.uniform(-scale, scale)).collect::<Vec<f32>>(), shape));
    };
    add("model.embed_tokens.weight".into(), vec![V, D], 1.0, 0.0);
    for i in 0..L {
        let p = format!("model.layers.{i}");
        for (n, o, k) in [("q_proj", H * HD, D), ("k_proj", HKV * HD, D), ("v_proj", HKV * HD, D), ("o_proj", D, H * HD)] {
            add(format!("{p}.self_attn.{n}.weight"), vec![o, k], 1.0 / (k as f32).sqrt(), 0.0);
        }
        add(format!("{p}.self_attn.q_norm.weight"), vec![HD], 0.3, 1.0);
        add(format!("{p}.self_attn.k_norm.weight"), vec![HD], 0.3, 1.0);
        add(format!("{p}.mlp.gate.weight"), vec![e, D], 2.0 / (D as f32).sqrt(), 0.0);
        add(format!("{p}.mlp.switch_mlp.gate_proj.weight"), vec![e, I, D], 1.0 / (D as f32).sqrt(), 0.0);
        add(format!("{p}.mlp.switch_mlp.up_proj.weight"), vec![e, I, D], 1.0 / (D as f32).sqrt(), 0.0);
        add(format!("{p}.mlp.switch_mlp.down_proj.weight"), vec![e, D, I], 1.0 / (I as f32).sqrt(), 0.0);
        if spec.shared {
            add(format!("{p}.mlp.shared_expert.gate_proj.weight"), vec![SI, D], 1.0 / (D as f32).sqrt(), 0.0);
            add(format!("{p}.mlp.shared_expert.up_proj.weight"), vec![SI, D], 1.0 / (D as f32).sqrt(), 0.0);
            add(format!("{p}.mlp.shared_expert.down_proj.weight"), vec![D, SI], 1.0 / (SI as f32).sqrt(), 0.0);
            add(format!("{p}.mlp.shared_expert_gate.weight"), vec![1, D], 1.0 / (D as f32).sqrt(), 0.0);
        }
        add(format!("{p}.input_layernorm.weight"), vec![D], 0.3, 1.0);
        add(format!("{p}.post_attention_layernorm.weight"), vec![D], 0.3, 1.0);
    }
    add("model.norm.weight".into(), vec![D], 0.3, 1.0);
    // a router tie: the last two experts' router rows are identical in every layer, so
    // their logits and probabilities are equal and the lower index must win
    if e >= 2 {
        for (n, v, _) in t.iter_mut() {
            if n.ends_with(".mlp.gate.weight") {
                let (a, b) = v.split_at_mut((e - 1) * D);
                b.copy_from_slice(&a[(e - 2) * D..]);
            }
        }
    }
    Synth { t, spec }
}

pub fn config(s: &Spec) -> String {
    let q = if s.quant_experts || s.quant_attn { format!(r#","quantization":{{"group_size":{GROUP},"bits":4,"mode":"affine"}}"#) } else { String::new() };
    format!(
        r#"{{"model_type":"qwen3_moe","hidden_size":{D},"num_hidden_layers":{L},"num_attention_heads":{H},"num_key_value_heads":{HKV},"head_dim":{HD},
        "intermediate_size":128,"vocab_size":{V},"rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":true,
        "num_experts":{},"num_experts_per_tok":{},"moe_intermediate_size":{I},"norm_topk_prob":{},"decoder_sparse_step":1,"mlp_only_layers":[]{q}}}"#,
        s.experts, s.k, s.norm_topk
    )
}

fn quantised(name: &str, s: &Spec) -> bool {
    if name.contains("embed_tokens") || name.contains("shared_expert_gate") {
        return false; // the embedding and the [1, D] shared-expert gate stay dense
    }
    if name.contains("self_attn") {
        return s.quant_attn && !name.contains("norm");
    }
    s.quant_experts && name.contains(".mlp.")
}

pub fn write(s: &Synth, name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("rustmlx-moe-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join("config.json"), config(&s.spec)).unwrap();
    let mut arrays: Vec<(String, Array)> = vec![];
    for (n, v, shape) in &s.t {
        let a = Array::from_slice(v, shape, Device::Gpu).unwrap().astype(s.spec.dtype);
        let base = n.trim_end_matches(".weight").to_string();
        if shape.len() >= 2 && quantised(n, &s.spec) {
            let rows: usize = shape[..shape.len() - 1].iter().product();
            let (wq, sc, bi) = quantize(&a.reshape(&[rows, shape[shape.len() - 1]]), GROUP, 4).unwrap();
            let back = |x: Array| {
                let mut sh = shape[..shape.len() - 1].to_vec();
                sh.push(x.shape()[1]);
                x.reshape(&sh)
            };
            arrays.push((n.clone(), back(wq)));
            arrays.push((format!("{base}.scales"), back(sc)));
            arrays.push((format!("{base}.biases"), back(bi)));
        } else {
            arrays.push((n.clone(), a));
        }
    }
    let refs: Vec<(&str, &Array)> = arrays.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(d.join("model.safetensors"), &refs, &[("format", "mlx")]).unwrap();
    d
}

/// Independent oracle of the routing selection order (larger first, subnormal and -0 as
/// +0, ties to the lower index, NaN last), ascending ids.
pub fn oracle_top_k(row: &[f32], k: usize) -> Vec<u32> {
    let norm = |v: f32| if v.is_nan() { None } else if v.abs() < f32::MIN_POSITIVE { Some(0.0f32) } else { Some(v) };
    let mut ix: Vec<usize> = (0..row.len()).collect();
    ix.sort_by(|&a, &b| match (norm(row[a]), norm(row[b])) {
        (None, None) => a.cmp(&b),
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (Some(_), None) => std::cmp::Ordering::Less,
        (Some(x), Some(y)) => y.partial_cmp(&x).unwrap().then(a.cmp(&b)),
    });
    let mut sel: Vec<u32> = ix[..k].iter().map(|&i| i as u32).collect();
    sel.sort_unstable();
    sel
}

/// The checkpoint's tensors, read back from the file (so quantised tensors are exactly the
/// stored planes).
pub struct HandW {
    w: Weights,
}

impl HandW {
    pub fn open(dir: &Path, d: Device) -> HandW {
        HandW { w: Weights::open_dir(dir, d).unwrap() }
    }
    pub fn get(&self, n: &str) -> Array {
        self.w.get(n).unwrap()
    }
    fn quant(&self, n: &str) -> bool {
        self.w.contains(&format!("{n}.scales"))
    }
    /// x @ W^T for a 2-D layer `n` (dense or quantised).
    pub fn lin(&self, n: &str, x: &Array) -> Array {
        if self.quant(n) {
            x.quantized_matmul(&self.get(&format!("{n}.weight")), &self.get(&format!("{n}.scales")), &self.get(&format!("{n}.biases")), GROUP, 4)
        } else {
            x.matmul(&self.get(&format!("{n}.weight")).t())
        }
    }
    /// x @ W[e]^T for packed experts `n`.
    pub fn expert(&self, n: &str, e: usize, x: &Array) -> Array {
        let slab = |p: &str| {
            let a = self.get(&format!("{n}.{p}"));
            a.slice(0, e, e + 1).reshape(&a.shape()[1..])
        };
        if self.quant(n) { x.quantized_matmul(&slab("weight"), &slab("scales"), &slab("biases"), GROUP, 4) } else { x.matmul(&slab("weight").t()) }
    }
}

/// One MoE layer for `h` [T, D] written per token: router, f32 softmax, the selection (from
/// `sel`, or by the host oracle on the evaluated probabilities), weights from slices of p,
/// each selected expert as its own matmuls in ascending id, the combine as [1, k] @ [k, D],
/// then the shared expert. Returns the output and the selections.
pub fn hand_moe(w: &HandW, spec: &Spec, p: &str, h: &Array, sel: Option<&[Vec<u32>]>) -> (Array, Vec<Vec<u32>>) {
    let t = h.shape()[0];
    let dev = h.device();
    let mut outs = vec![];
    let mut sels = vec![];
    for tt in 0..t {
        let ht = h.slice(0, tt, tt + 1); // [1, D]
        let probs = w.lin(&format!("{p}.gate"), &ht).astype(Dtype::F32).softmax(-1); // [1, E]
        let s = match sel {
            Some(s) => s[tt].clone(),
            None => oracle_top_k(&probs.to_vec().unwrap(), spec.k),
        };
        let parts: Vec<Array> = s.iter().map(|&e| probs.slice(1, e as usize, e as usize + 1)).collect();
        let mut wv = Array::concatenate(&parts.iter().collect::<Vec<_>>(), 1); // [1, k] f32
        if spec.norm_topk {
            wv = &wv / &wv.try_sum_axes(&[-1], true).unwrap();
        }
        let wv = wv.astype(spec.dtype);
        let ys: Vec<Array> = s
            .iter()
            .map(|&e| {
                let e = e as usize;
                let g = w.expert(&format!("{p}.switch_mlp.gate_proj"), e, &ht);
                let u = w.expert(&format!("{p}.switch_mlp.up_proj"), e, &ht);
                w.expert(&format!("{p}.switch_mlp.down_proj"), e, &Array::swiglu(&g, &u))
            })
            .collect();
        let y = Array::concatenate(&ys.iter().collect::<Vec<_>>(), 0); // [k, D]
        let mut o = wv.matmul(&y); // one chain per output over the slots, ascending id
        if spec.shared {
            let sp = format!("{p}.shared_expert");
            let se = w.lin(&format!("{sp}.down_proj"), &Array::swiglu(&w.lin(&format!("{sp}.gate_proj"), &ht), &w.lin(&format!("{sp}.up_proj"), &ht)));
            let z = w.lin(&format!("{p}.shared_expert_gate"), &ht).astype(Dtype::F32);
            let one = Array::scalar(1.0, dev).unwrap();
            let sg = (&one / &(&one + &z.neg().exp())).astype(spec.dtype);
            o = &o + &(&sg * &se);
        }
        outs.push(o);
        sels.push(s);
    }
    (Array::concatenate(&outs.iter().collect::<Vec<_>>(), 0), sels)
}

trait Neg {
    fn neg(&self) -> Array;
}
impl Neg for Array {
    fn neg(&self) -> Array {
        self.try_neg().unwrap()
    }
}

/// The whole decoder by hand (tied head), with [`hand_moe`] layers. Returns logits [T, V]
/// and every layer's selections.
pub fn hand_forward(dir: &Path, spec: &Spec, tokens: &[u32], dev: Device) -> (Array, Vec<Vec<Vec<u32>>>) {
    let w = HandW::open(dir, dev);
    let t = tokens.len();
    let emb = w.get("model.embed_tokens.weight");
    let mut x = emb.take_rows(&Array::from_indices(tokens, &[t], dev).unwrap()); // [T, D]
    let (cos, sin) = rustmlx::rope_tables(0, t, HD, THETA, 1.0, dev).unwrap();
    let mut all = vec![];
    for i in 0..L {
        let p = format!("model.layers.{i}");
        let h = x.rms_norm(&w.get(&format!("{p}.input_layernorm.weight")), EPS);
        let proj = |n: &str, heads: usize| w.lin(&format!("{p}.self_attn.{n}"), &h).reshape(&[1, t, heads, HD]);
        let q = proj("q_proj", H).rms_norm(&w.get(&format!("{p}.self_attn.q_norm.weight")), EPS).transpose(&[0, 2, 1, 3]).rope(&cos, &sin, false);
        let k = proj("k_proj", HKV).rms_norm(&w.get(&format!("{p}.self_attn.k_norm.weight")), EPS).transpose(&[0, 2, 1, 3]).rope(&cos, &sin, false);
        let v = proj("v_proj", HKV).transpose(&[0, 2, 1, 3]);
        let o = Array::attention(&q, &k, &v, 1.0 / (HD as f32).sqrt(), AttnMask::Causal { offset: 0, window: 0 });
        let o = o.transpose(&[0, 2, 1, 3]).reshape(&[t, H * HD]);
        x = &x + &w.lin(&format!("{p}.self_attn.o_proj"), &o);
        let h = x.rms_norm(&w.get(&format!("{p}.post_attention_layernorm.weight")), EPS);
        let (m, sel) = hand_moe(&w, spec, &format!("{p}.mlp"), &h, None);
        all.push(sel);
        x = &x + &m;
    }
    let x = x.rms_norm(&w.get("model.norm.weight"), EPS);
    (x.matmul(&emb.t()), all)
}
