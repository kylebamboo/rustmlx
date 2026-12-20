//! LoRA on hybrid (Qwen3.5: Gated DeltaNet + gated attention) models
//! (docs/FP_CONTRACT_LINEAR_ATTENTION_GRAD.md, "LoRA on hybrid models"): the B = 0 identity on
//! f32, bf16 and MLX 4-bit hybrids, adapter gradients against a hand-written graph and finite
//! differences, deterministic fine-tunes, batches and accumulation, PEFT files with the
//! checkpoint's `model.language_model.` prefix, refusals, finite gradients at extreme gates.

use super::*;
use rustmlx::nn::Mixer;

pub(crate) const HD: usize = 64; // full-attention head dim (D = SMALL.d = 64)
pub(crate) const HH: usize = 2; // full-attention heads
pub(crate) const HKV_: usize = 1;
pub(crate) const HK: usize = 2; // linear-attention key heads
pub(crate) const HV: usize = 4; // value heads (2 per key head)
pub(crate) const DK: usize = 32;
pub(crate) const DV: usize = 8;
pub(crate) const KC: usize = 4;
pub(crate) const FF: usize = 64;
pub(crate) const KINDS_H: [bool; 3] = [true, false, true]; // linear, full, linear
const ROT: usize = HD / 2; // partial_rotary_factor 0.5

#[derive(Copy, Clone, Debug, PartialEq)]
pub(super) enum HKind {
    F32,
    Bf16,
    Mlx4,
}

/// `causal`: a text-only `Qwen3_5ForCausalLM` config (root `model_type` `qwen3_5_text`) instead of
/// the published `Qwen3_5ForConditionalGeneration` form (`text_config` inside).
fn hconfig(k: HKind, layout: &[bool], causal: bool) -> Config {
    let d = SMALL.d;
    let kinds: Vec<&str> = layout.iter().map(|&l| if l { "\"linear_attention\"" } else { "\"full_attention\"" }).collect();
    let q = if k == HKind::Mlx4 { r#","quantization":{"group_size":32,"bits":4,"mode":"affine"}"# } else { "" };
    let text = format!(
        r#"{{"architectures":["Qwen3_5ForConditionalGeneration"],"model_type":"qwen3_5","tie_word_embeddings":true{q},
        "text_config":{{"model_type":"qwen3_5_text","hidden_size":{d},"num_hidden_layers":{},"num_attention_heads":{HH},
        "num_key_value_heads":{HKV_},"head_dim":{HD},"intermediate_size":{FF},"vocab_size":{V},"rms_norm_eps":1e-06,
        "attn_output_gate":true,"layer_types":[{}],"linear_conv_kernel_dim":{KC},
        "linear_key_head_dim":{DK},"linear_num_key_heads":{HK},"linear_num_value_heads":{HV},"linear_value_head_dim":{DV},
        "tie_word_embeddings":true,"rope_parameters":{{"rope_type":"default","rope_theta":{THETA},"partial_rotary_factor":0.5}}}}}}"#,
        layout.len(),
        kinds.join(",")
    );
    let text = if causal {
        // the text config at the root, as transformers saves a Qwen3_5ForCausalLM
        let inner = &text[text.find("\"text_config\":").unwrap() + "\"text_config\":".len()..text.len() - 1];
        inner.replacen('{', &format!(r#"{{"architectures":["Qwen3_5ForCausalLM"]{q},"#), 1)
    } else {
        text
    };
    let c = Config::from_json(&json::parse(&text).unwrap()).unwrap();
    assert_eq!(c.language_model_prefix, !causal);
    c
}

/// Checkpoint tensors (Qwen3.5 names under `model.language_model.`); `big` scales the gate
/// projections (z, b, a, the attention gate rows) to push SiLU / sigmoid / softplus far out.
fn hsynth(seed: u64, big: f32, p: &str, layout: &[bool]) -> Vec<(String, Vec<f32>, Vec<usize>)> {
    let d = SMALL.d;
    let c = 2 * HK * DK + HV * DV;
    let mut r = Rng::new(seed);
    let mut t = vec![];
    let mut add = |name: String, shape: Vec<usize>, scale: f32, center: f32| {
        let n = shape.iter().product();
        t.push((name, (0..n).map(|_| center + r.uniform(-scale, scale)).collect(), shape));
    };
    let s = 1.0 / (d as f32).sqrt();
    add(format!("{p}.embed_tokens.weight"), vec![V, d], 1.0, 0.0);
    for (i, &lin) in layout.iter().enumerate() {
        let l = format!("{p}.layers.{i}");
        if lin {
            let la = format!("{l}.linear_attn");
            add(format!("{la}.in_proj_qkv.weight"), vec![c, d], s, 0.0);
            add(format!("{la}.in_proj_z.weight"), vec![HV * DV, d], s * big, 0.0);
            add(format!("{la}.in_proj_b.weight"), vec![HV, d], 2.0 * s * big, 0.0);
            add(format!("{la}.in_proj_a.weight"), vec![HV, d], 4.0 * s * big, 0.0);
            add(format!("{la}.conv1d.weight"), vec![c, 1, KC], 0.8, 0.0);
            add(format!("{la}.dt_bias"), vec![HV], 1.0, 0.0);
            add(format!("{la}.A_log"), vec![HV], 2.0, 0.25);
            add(format!("{la}.norm.weight"), vec![DV], 0.5, 1.0);
            add(format!("{la}.out_proj.weight"), vec![d, HV * DV], 0.3, 0.0);
        } else {
            add(format!("{l}.self_attn.q_proj.weight"), vec![HH * HD * 2, d], s * big.sqrt(), 0.0);
            add(format!("{l}.self_attn.k_proj.weight"), vec![HKV_ * HD, d], s, 0.0);
            add(format!("{l}.self_attn.v_proj.weight"), vec![HKV_ * HD, d], s, 0.0);
            add(format!("{l}.self_attn.o_proj.weight"), vec![d, HH * HD], 1.0 / ((HH * HD) as f32).sqrt(), 0.0);
            add(format!("{l}.self_attn.q_norm.weight"), vec![HD], 0.3, 0.0);
            add(format!("{l}.self_attn.k_norm.weight"), vec![HD], 0.3, 0.0);
        }
        add(format!("{l}.mlp.gate_proj.weight"), vec![FF, d], s, 0.0);
        add(format!("{l}.mlp.up_proj.weight"), vec![FF, d], s, 0.0);
        add(format!("{l}.mlp.down_proj.weight"), vec![d, FF], 1.0 / (FF as f32).sqrt(), 0.0);
        add(format!("{l}.input_layernorm.weight"), vec![d], 0.3, 0.0);
        add(format!("{l}.post_attention_layernorm.weight"), vec![d], 0.3, 0.0);
    }
    add(format!("{p}.norm.weight"), vec![d], 0.3, 0.0);
    t
}

/// A synthetic hybrid: weights named under the decoder prefix `p` (`model.language_model` as Hugging
/// Face's Qwen3.5, `language_model.model` as an MLX conversion, `model` as a GGUF-derived one),
/// with layer kinds `layout` (true = linear attention).
pub(crate) fn hbuild_with(k: HKind, dev: Device, big: f32, p: &str, layout: &[bool]) -> LlamaModel {
    hbuild_arch(k, dev, big, p, layout, false)
}

/// [`hbuild_with`] with the architecture's config form (`causal`: text-only CausalLM).
pub(crate) fn hbuild_arch(k: HKind, dev: Device, big: f32, p: &str, layout: &[bool], causal: bool) -> LlamaModel {
    let mut arrays = HashMap::new();
    for (n, v, shape) in hsynth(900, big, p, layout) {
        let a = Array::from_slice(&v, &shape, dev).unwrap();
        let base = n.trim_end_matches(".weight").to_string();
        let linear = shape.len() == 2 && n.ends_with(".weight") && !n.contains("norm");
        match k {
            HKind::F32 => {
                arrays.insert(n, a);
            }
            HKind::Bf16 => {
                arrays.insert(n.clone(), a.astype(if n.ends_with("A_log") { Dtype::F32 } else { Dtype::BF16 }));
            }
            HKind::Mlx4 if linear => {
                let (wq, sc, bi) = quantize(&a.astype(Dtype::BF16), 32, 4).unwrap();
                arrays.insert(n, wq);
                arrays.insert(format!("{base}.scales"), sc);
                arrays.insert(format!("{base}.biases"), bi);
            }
            HKind::Mlx4 => {
                arrays.insert(n.clone(), a.astype(if n.ends_with("A_log") { Dtype::F32 } else { Dtype::BF16 }));
            }
        }
    }
    LlamaModel::from_weights(hconfig(k, layout, causal), &Weights::from_arrays(arrays), dev).unwrap()
}

pub(crate) fn hbuild_big(k: HKind, dev: Device, big: f32) -> LlamaModel {
    hbuild_with(k, dev, big, "model.language_model", &KINDS_H)
}

pub(super) fn hbuild(k: HKind, dev: Device) -> LlamaModel {
    hbuild_big(k, dev, 1.0)
}

pub(super) fn hbuild_f32(dev: Device) -> LlamaModel {
    hbuild(HKind::F32, dev)
}

/// A GGUF-style `out_proj` whose input columns are in the GGUF reference's tiled value-head order: the
/// base reads the tiled copy of the gated output, an adapter the Hugging Face order.
pub(super) fn tile_out_proj(m: &mut LlamaModel) {
    for b in &mut m.layers {
        if let Mixer::Linear(la) = &mut b.mixer {
            la.out_tiled = Some(HK);
        }
    }
}

/// Every module of every layer (PEFT "all-linear"), rank 4, linear-attention ranks 2, scales 1.5 / 3.
pub(crate) fn hall() -> LoraConfig {
    LoraConfig { r: 4, alpha: 6.0, target_modules: Targets::AllLinear, rank_pattern: vec![("linear_attn.in_proj_b".into(), 2), ("in_proj_a".into(), 2)], seed: 3, ..LoraConfig::default() }
}

pub(crate) const HTOK: [u32; 12] = [3, 17, 95, 0, 42, 42, 7, 60, 1, 88, 5, 31];

#[test]
fn hybrid_zero_b_adapters_give_the_base_logits_bit_for_bit() {
    for (k, tiled) in [(HKind::F32, false), (HKind::Bf16, false), (HKind::Mlx4, false), (HKind::F32, true), (HKind::Mlx4, true)] {
        let mut per_dev = vec![];
        for dev in [Device::Gpu, Device::Cpu] {
            let mut m = hbuild(k, dev);
            if tiled {
                tile_out_proj(&mut m);
            }
            let base = logits(&m, &HTOK);
            m.adapter = Some(LoraAdapter::new(&m, hall()).unwrap());
            let ad = m.adapter.as_ref().unwrap();
            // linear layers carry the five linear-attention adapters and the MLP's; full layers q/k/v/o and the MLP's
            for (i, &lin) in KINDS_H.iter().enumerate() {
                for mo in Module::ALL {
                    let want = !Module::SHARED_EXPERT.contains(&mo)
                        && mo != Module::AttnGate
                        && if lin { !matches!(mo, Module::Q | Module::K | Module::V | Module::O) } else { !Module::LINEAR_ATTN.contains(&mo) };
                    assert_eq!(ad.get(i, mo).is_some(), want, "{k:?} layer {i} {mo:?}");
                }
            }
            assert_eq!(ad.get(1, Module::Q).unwrap().b.shape(), &[2 * HH * HD, 4], "q_proj's adapter covers query and gate");
            assert_eq!(logits(&m, &HTOK), base, "{k:?} {dev:?}: B = 0 adapters changed the logits");
            let h = m.hidden_states(&HTOK).unwrap();
            assert_eq!(bits(&m.logits_from_hidden(&h).unwrap()), base, "{k:?} {dev:?}: no-cache path differs");
            per_dev.push(base);
        }
        assert_eq!(per_dev[0], per_dev[1], "{k:?} tiled {tiled}: GPU != CPU");
    }
}

/// Non-equivalent changes of the hybrid's adapted graph for [`hand_loss`].
#[derive(Copy, Clone, Debug, PartialEq)]
enum Hand {
    Exact,
    /// beta evaluated first (a constant): no gradient through the gate
    CutBeta,
    /// out_proj's adapter reads the tiled (GGUF) column order instead of Hugging Face's
    AdapterTiled,
}

fn dense_rows(l: &Linear) -> Array {
    match l {
        Linear::Dense { w, .. } => w.clone(),
        _ => panic!("dense model expected"),
    }
}

/// An independent forward + loss of the f32 hybrid from primitive ops and the model's arrays
/// (docs/FP_CONTRACT_LINEAR_ATTENTION.md; adapters as FP_CONTRACT_LINEAR_ATTENTION_GRAD.md), with
/// the mutant `h`.
fn hand_loss(m: &LlamaModel, tokens: &[u32], mask: &[bool], h: Hand) -> rustmlx::Result<Array> {
    let cut_beta = h == Hand::CutBeta;
    let d = SMALL.d;
    let dev = m.device;
    let ad = m.adapter.as_ref().unwrap();
    let t = tokens.len() - 1;
    let s = |v: f32| Array::scalar(v, dev).unwrap();
    let adapt = |y: Array, x: &Array, i: usize, mo: Module| -> Array {
        match ad.get(i, mo) {
            None => y,
            Some(l) => &y - &(&x.matmul(&l.a.t()).matmul(&l.b.try_neg().unwrap().t()) * &s(l.scale)),
        }
    };
    let emb = dense_rows(m.embed.linear());
    let mut x = emb.take_rows(&Array::from_indices(&tokens[..t], &[t], dev)?).reshape(&[1, t, d]);
    let (cos, sin) = rustmlx::rope_tables(0, t, ROT, THETA, 1.0, dev)?;
    for (i, b) in m.layers.iter().enumerate() {
        let x1 = x.rms_norm(&b.input_norm.weight, EPS);
        let y = match &b.mixer {
            Mixer::Linear(la) => {
                let Projections::Fused { layer, .. } = &la.proj else { panic!("stacked") };
                let yall = x1.matmul(&dense_rows(layer).t());
                let (c, nv) = (2 * HK * DK, HV * DV);
                let c = c + nv;
                let qkv = adapt(yall.slice(-1, 0, c), &x1, i, Module::InProjQkv);
                let z = adapt(yall.slice(-1, c, c + nv), &x1, i, Module::InProjZ);
                let bl = adapt(yall.slice(-1, c + nv, c + nv + HV), &x1, i, Module::InProjB);
                let al = adapt(yall.slice(-1, c + nv + HV, c + nv + 2 * HV), &x1, i, Module::InProjA);
                let xp = Array::concatenate(&[&Array::scalar(0.0, dev)?.try_broadcast_to(&[1, KC - 1, c])?, &qkv], 1);
                let u = rustmlx::linear::silu_f32(&rustmlx::linear::causal_conv(&xp, la.conv_w())?)?;
                let nk = HK * DK;
                let q = rustmlx::linear::l2_normalize_f32(&u.slice(-1, 0, nk).reshape(&[1, t, HK, DK]), 1e-6)?;
                let q = &q * &s(reference::ops::rsqrt(DK as f32));
                let k = rustmlx::linear::l2_normalize_f32(&u.slice(-1, nk, 2 * nk).reshape(&[1, t, HK, DK]), 1e-6)?;
                let v = u.slice(-1, 2 * nk, c).reshape(&[1, t, HV, DV]);
                let mut beta = rustmlx::linear::sigmoid_f32(&bl)?;
                if cut_beta {
                    rustmlx::eval(&[&beta])?;
                    beta = Array::from_slice(&beta.to_vec()?, beta.shape(), dev)?;
                }
                let alpha = (&la.neg_a * &rustmlx::linear::softplus_f32(&(&al + &la.dt_bias))?).try_exp()?;
                let s0 = Array::scalar(0.0, dev)?.try_broadcast_to(&[1, HV, DV, DK])?;
                let (_, yr) = Array::try_gated_delta_rule(&q, &k, &v, &alpha, &beta, &s0)?;
                let n = yr.rms_norm(&la.ones, la.eps);
                let g = &(&n * &la.norm_w) * &rustmlx::linear::silu_f32(&z.reshape(&[1, t, HV, DV]))?;
                // a tiled out_proj (GGUF): the base reads value head (group gi, r) at r * Hk + gi
                let gt = match la.out_tiled {
                    Some(hk) => g.reshape(&[1, t, hk, HV / hk, DV]).transpose(&[0, 1, 3, 2, 4]).reshape(&[1, t, nv]),
                    None => g.reshape(&[1, t, nv]),
                };
                let g = g.reshape(&[1, t, nv]);
                let ga = if h == Hand::AdapterTiled { &gt } else { &g };
                adapt(gt.matmul(&dense_rows(&la.out).t()), ga, i, Module::OutProj)
            }
            Mixer::Attention(a) => {
                let Projections::Fused { layer, .. } = &a.qkv else { panic!("stacked") };
                let yall = x1.matmul(&dense_rows(layer).t());
                let (nq, nk) = (2 * HH * HD, HKV_ * HD);
                let yq = adapt(yall.slice(-1, 0, nq), &x1, i, Module::Q).reshape(&[1, t, HH, 2 * HD]);
                let yk = adapt(yall.slice(-1, nq, nq + nk), &x1, i, Module::K);
                let yv = adapt(yall.slice(-1, nq + nk, nq + 2 * nk), &x1, i, Module::V);
                let q = yq.slice(-1, 0, HD).rms_norm(&a.q_norm.as_ref().unwrap().weight, EPS).transpose(&[0, 2, 1, 3]).rope(&cos, &sin, false);
                let gate = yq.slice(-1, HD, 2 * HD).reshape(&[1, t, HH * HD]);
                let k = yk.reshape(&[1, t, HKV_, HD]).rms_norm(&a.k_norm.as_ref().unwrap().weight, EPS).transpose(&[0, 2, 1, 3]).rope(&cos, &sin, false);
                let v = yv.reshape(&[1, t, HKV_, HD]).transpose(&[0, 2, 1, 3]);
                let o = Array::attention(&q, &k, &v, 1.0 / (HD as f32).sqrt(), AttnMask::Causal { offset: 0, window: 0 }).transpose(&[0, 2, 1, 3]).reshape(&[1, t, HH * HD]);
                let o = &o * &rustmlx::linear::sigmoid_f32(&gate)?;
                adapt(o.matmul(&dense_rows(&a.o).t()), &o, i, Module::O)
            }
        };
        x = &x + &y;
        let x2 = x.rms_norm(&b.post_attn_norm.weight, EPS);
        let FeedForward::Dense(mlp) = &b.mlp else { panic!("dense MLP") };
        let Projections::Fused { layer, .. } = &mlp.gate_up else { panic!("stacked") };
        let gu = x2.matmul(&dense_rows(layer).t());
        let g = adapt(gu.slice(-1, 0, FF), &x2, i, Module::Gate);
        let u = adapt(gu.slice(-1, FF, 2 * FF), &x2, i, Module::Up);
        let sw = Array::swiglu(&g, &u);
        x = &x + &adapt(sw.matmul(&dense_rows(&mlp.down).t()), &sw, i, Module::Down);
    }
    let rows: Vec<u32> = (1..tokens.len()).filter(|&i| mask[i]).map(|i| (i - 1) as u32).collect();
    let ids: Vec<u32> = (1..tokens.len()).filter(|&i| mask[i]).map(|i| tokens[i]).collect();
    let n = rows.len();
    let xr = x.reshape(&[t, d]).take_rows(&Array::from_indices(&rows, &[n], dev)?);
    let logits = xr.rms_norm(&m.norm.weight, EPS).matmul(&emb.t());
    let lp = logits.try_log_softmax(-1)?.try_take_along_last(&Array::from_indices(&ids, &[n], dev)?)?;
    Ok(&lp.try_neg()?.sum(-1) / &s(n as f32))
}

#[test]
fn hybrid_gradients_match_hand_graph_and_finite_differences() {
    let mask = lora::completion_mask(3, HTOK.len());
    for tiled in [false, true] {
        let mut per_dev = vec![];
        for dev in [Device::Gpu, Device::Cpu] {
            let mut m = hbuild(HKind::F32, dev);
            if tiled {
                tile_out_proj(&mut m);
            }
            m.adapter = Some(LoraAdapter::new(&m, hall()).unwrap());
            randomise_b(&mut m, 6, 0.1);
            let params = m.adapter.as_ref().unwrap().params();
            let (l, g) = value_and_grad(|_| lora::loss(&m, &HTOK, &mask), &params).unwrap();
            let (lh, gh) = value_and_grad(|_| hand_loss(&m, &HTOK, &mask, Hand::Exact), &params).unwrap();
            assert_eq!(bits(&l), bits(&lh), "{dev:?}: loss != hand graph");
            let gb: Vec<Vec<u32>> = g.iter().map(bits).collect();
            assert_eq!(gb, gh.iter().map(bits).collect::<Vec<_>>(), "{dev:?}: gradients != hand graph");
            assert!(g.iter().all(|x| x.to_vec().unwrap().iter().any(|v| *v != 0.0)), "every adapter tensor gets a gradient");
            // the mutant: no gradient through the beta gate
            let gc = value_and_grad(|_| hand_loss(&m, &HTOK, &mask, Hand::CutBeta), &params).unwrap().1;
            assert_ne!(gb, gc.iter().map(bits).collect::<Vec<_>>(), "{dev:?}: a dropped gate gradient is not detected");
            if tiled {
                // the adapter on the file's (tiled) column order instead of Hugging Face's
                let (lt, gt) = value_and_grad(|_| hand_loss(&m, &HTOK, &mask, Hand::AdapterTiled), &params).unwrap();
                assert!(bits(&lt) != bits(&l) && gb != gt.iter().map(bits).collect::<Vec<_>>(), "{dev:?}: a tiled out_proj adapter input is not detected");
            }
            per_dev.push(gb);
        }
        assert_eq!(per_dev[0], per_dev[1], "tiled {tiled}: GPU != CPU gradients");
    }
    // T3: central finite differences on entries of every adapter of layer 0 (linear) and layer 1's q
    let dev = Device::Gpu;
    let mut m = hbuild(HKind::F32, dev);
    m.adapter = Some(LoraAdapter::new(&m, hall()).unwrap());
    randomise_b(&mut m, 6, 0.1);
    let params = m.adapter.as_ref().unwrap().params();
    let host: Vec<Vec<f32>> = params.iter().map(|p| p.to_vec().unwrap()).collect();
    let gv: Vec<Vec<f32>> = value_and_grad(|_| lora::loss(&m, &HTOK, &mask), &params).unwrap().1.iter().map(|x| x.to_vec().unwrap()).collect();
    // layer 0: gate, up, down, in_proj_qkv, z, b, a, out_proj = 16 tensors; then layer 1's q A, B
    let hstep = 1e-2f32;
    let mut checked = 0;
    for p in 0..18 {
        for e in [0, host[p].len() / 3, host[p].len() - 1] {
            let mut at = |delta: f32| {
                let mut ps = params.clone();
                let mut v = host[p].clone();
                v[e] += delta;
                ps[p] = Array::from_slice(&v, params[p].shape(), dev).unwrap();
                m.adapter.as_mut().unwrap().set_params(ps).unwrap();
                lora::loss(&m, &HTOK, &mask).unwrap().to_vec().unwrap()[0]
            };
            let fd = (at(hstep) - at(-hstep)) / (2.0 * hstep);
            let ad = gv[p][e];
            assert!((ad - fd).abs() <= 2e-2 * (1.0 + fd.abs()), "param {p}[{e}]: autodiff {ad} vs finite difference {fd}");
            checked += 1;
        }
    }
    assert_eq!(checked, 54);
}

/// Fresh adapters on a quantised hybrid: dA exactly +0, dB nonzero, the frozen weights get no
/// gradient.
#[test]
fn hybrid_zero_b_gradients() {
    let mask = lora::completion_mask(3, HTOK.len());
    let mut m = hbuild(HKind::Mlx4, Device::Gpu);
    m.adapter = Some(LoraAdapter::new(&m, hall()).unwrap());
    let params = m.adapter.as_ref().unwrap().params();
    let g = value_and_grad(|_| lora::loss(&m, &HTOK, &mask), &params).unwrap().1;
    for (i, x) in g.iter().enumerate() {
        if i % 2 == 0 {
            assert!(bits(x).iter().all(|&b| b == 0), "dA {i} is not exactly +0");
        } else {
            assert!(x.to_vec().unwrap().iter().any(|v| *v != 0.0), "dB {i} is 0");
        }
    }
}

struct HRun {
    losses: Vec<u32>,
    norms: Vec<u32>,
    params: Vec<Vec<u32>>,
}

fn seq(start: u32, len: usize) -> Vec<u32> {
    (0..len).scan(start, |x, _| Some(std::mem::replace(x, (5 * *x + 3) % V as u32))).collect()
}

/// `update_base`: the mutant trainer that also takes a gradient step on a frozen base weight.
fn hfine_tune(k: HKind, dev: Device, steps: usize, update_base: bool) -> HRun {
    let mut m = hbuild(k, dev);
    let before: Vec<Vec<u32>> = lora::base_arrays(&m).iter().map(bits).collect();
    m.adapter = Some(LoraAdapter::new(&m, LoraConfig { seed: 11, ..hall() }).unwrap());
    let data = [(seq(7, 14), 4), (seq(30, 9), 3)];
    let mut tr = LoraTrainer::new(&m, 1e-2, 0.0).unwrap();
    let (mut losses, mut norms) = (vec![], vec![]);
    for s in 0..steps {
        let (toks, p) = &data[s % 2];
        let mask = lora::completion_mask(*p, toks.len());
        if update_base {
            // gradient w.r.t. layer 0's in_proj_qkv (stacked dense base) as well
            let Mixer::Linear(la) = &m.layers[0].mixer else { panic!() };
            let Projections::Fused { layer: Linear::Dense { w, .. }, .. } = &la.proj else { panic!("dense base") };
            let g = value_and_grad(|_| lora::loss(&m, toks, &mask), std::slice::from_ref(w)).unwrap().1;
            let nw = (w - &(&g[0] * &Array::scalar(1e-2, dev).unwrap().astype(w.dtype()))).try_contiguous().unwrap();
            rustmlx::eval(&[&nw]).unwrap();
            let Mixer::Linear(la) = &mut m.layers[0].mixer else { panic!() };
            if let Projections::Fused { layer: Linear::Dense { w, .. }, .. } = &mut la.proj {
                *w = nw;
            }
        }
        let st = tr.step(&mut m, toks, &mask).unwrap();
        losses.push(st.loss.to_bits());
        norms.push(st.grad_norm.to_bits());
    }
    let after: Vec<Vec<u32>> = lora::base_arrays(&m).iter().map(bits).collect();
    if update_base {
        assert_ne!(before, after, "the base-updating mutant is not detected by the frozen-weights check");
    } else {
        assert_eq!(before, after, "{k:?}: a frozen base weight changed");
    }
    HRun { losses, norms, params: m.adapter.as_ref().unwrap().params().iter().map(bits).collect() }
}

#[test]
fn hybrid_fine_tuning_is_bit_identical_on_gpu_cpu_and_across_runs() {
    let steps = 14;
    for k in [HKind::Mlx4, HKind::Bf16] {
        let g = hfine_tune(k, Device::Gpu, steps, false);
        let loss = |r: &HRun, i: usize| f32::from_bits(r.losses[i]);
        assert!(loss(&g, steps - 2) < 0.7 * loss(&g, 0) && loss(&g, steps - 1) < 0.7 * loss(&g, 1), "{k:?}: loss should fall: {:?}", g.losses.iter().map(|&b| f32::from_bits(b)).collect::<Vec<_>>());
        assert!(g.norms.iter().all(|&b| f32::from_bits(b).is_finite() && f32::from_bits(b) > 0.0));
        let g2 = hfine_tune(k, Device::Gpu, steps, false);
        assert_eq!((&g.losses, &g.norms, &g.params), (&g2.losses, &g2.norms, &g2.params), "{k:?}: two GPU runs differ");
        let c = hfine_tune(k, Device::Cpu, steps, false);
        assert_eq!((&g.losses, &g.norms, &g.params), (&c.losses, &c.norms, &c.params), "{k:?}: GPU != CPU");
        println!("{k:?} hybrid: loss {:.4} -> {:.4} over {steps} steps; GPU == CPU == rerun", loss(&g, 0), loss(&g, steps - 2));
    }
}

#[test]
fn hybrid_trainer_updating_a_base_weight_is_detected() {
    hfine_tune(HKind::F32, Device::Gpu, 2, true);
}

/// Right-padded batches on a hybrid: each sequence's logits equal its single forward; a batch of
/// one equals `step`; an appended untargeted sequence changes no loss or gradient bit;
/// accumulation is identical on GPU and CPU.
#[test]
fn hybrid_batches_and_accumulation() {
    let seqs: Vec<(Vec<u32>, Vec<bool>)> = [12usize, 4, 9, 2].iter().enumerate().map(|(i, &n)| (seq(3 + 11 * i as u32, n), lora::completion_mask((n / 3).max(1), n))).collect();
    let mut accs = vec![];
    for dev in [Device::Gpu, Device::Cpu] {
        let mut m = hbuild(HKind::Bf16, dev);
        m.adapter = Some(LoraAdapter::new(&m, hall()).unwrap());
        randomise_b(&mut m, 9, 0.05);
        let batch = lora::Batch::new(seqs.clone(), 5).unwrap();
        let (b, w) = (batch.len(), batch.width());
        let got = bits(&m.logits_from_hidden(&m.hidden_states_batch(&batch.input_ids(), b).unwrap().reshape(&[b * w, SMALL.d])).unwrap());
        for (i, (t, _)) in seqs.iter().enumerate() {
            let n = t.len() - 1;
            assert_eq!(&got[i * w * V..(i * w + n) * V], &logits(&m, &t[..n])[..], "{dev:?}: sequence {i} differs in the batch");
        }
        // an untargeted extra sequence (wider batch, more pads) changes nothing
        let params = m.adapter.as_ref().unwrap().params();
        let (l1, g1) = value_and_grad(|_| lora::batch_loss(&m, &lora::Batch::new(seqs[1..].to_vec(), 5).unwrap()), &params).unwrap();
        let mut more = seqs[1..].to_vec();
        more.push((seq(50, 15), vec![false; 15]));
        let (l2, g2) = value_and_grad(|_| lora::batch_loss(&m, &lora::Batch::new(more, 5).unwrap()), &params).unwrap();
        assert_eq!(bits(&l1), bits(&l2), "{dev:?}: an untargeted sequence changed the loss");
        assert_eq!(g1.iter().map(bits).collect::<Vec<_>>(), g2.iter().map(bits).collect::<Vec<_>>(), "{dev:?}: an untargeted sequence changed a gradient");
        // a batch of one == step
        let mut m1 = hbuild(HKind::Bf16, dev);
        m1.adapter = Some(LoraAdapter::new(&m1, hall()).unwrap());
        let mut m2 = hbuild(HKind::Bf16, dev);
        m2.adapter = Some(LoraAdapter::new(&m2, hall()).unwrap());
        let (mut t1, mut t2) = (LoraTrainer::new(&m1, 1e-2, 0.0).unwrap(), LoraTrainer::new(&m2, 1e-2, 0.0).unwrap());
        for s in 0..3 {
            let (t, mk) = &seqs[s % 2];
            let a = t1.step(&mut m1, t, mk).unwrap();
            let bb = t2.step_batch(&mut m2, &lora::Batch::single(t, mk).unwrap()).unwrap();
            assert_eq!((a.loss.to_bits(), a.grad_norm.to_bits()), (bb.loss.to_bits(), bb.grad_norm.to_bits()), "{dev:?}: batch of one != step");
        }
        // accumulation over two micro-batches
        let mb = [lora::Batch::new(seqs[..2].to_vec(), 0).unwrap(), lora::Batch::new(seqs[2..].to_vec(), 0).unwrap()];
        let st = t1.step_accum(&mut m1, &mb).unwrap();
        accs.push((st.loss.to_bits(), st.grad_norm.to_bits(), m1.adapter.as_ref().unwrap().params().iter().map(bits).collect::<Vec<_>>()));
    }
    assert_eq!(accs[0], accs[1], "accumulated step: GPU != CPU");
}

mod peft_and_prefixes;
