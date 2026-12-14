//! LoRA on hybrid (Qwen3.5: Gated DeltaNet + gated attention) models
//! (docs/FP_CONTRACT_LINEAR_ATTENTION_GRAD.md, "LoRA on hybrid models"): the B = 0 identity on
//! f32, bf16 and MLX 4-bit hybrids, adapter gradients against a hand-written graph and finite
//! differences, deterministic fine-tunes, batches and accumulation, PEFT files with the
//! checkpoint's `model.language_model.` prefix, refusals, finite gradients at extreme gates.

use super::*;
use rustmlx::nn::Mixer;

const HD: usize = 64; // full-attention head dim (D = SMALL.d = 64)
const HH: usize = 2; // full-attention heads
const HKV_: usize = 1;
const HK: usize = 2; // linear-attention key heads
const HV: usize = 4; // value heads (2 per key head)
const DK: usize = 32;
const DV: usize = 8;
const KC: usize = 4;
const FF: usize = 64;
const KINDS_H: [bool; 3] = [true, false, true]; // linear, full, linear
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
fn hbuild_with(k: HKind, dev: Device, big: f32, p: &str, layout: &[bool]) -> LlamaModel {
    hbuild_arch(k, dev, big, p, layout, false)
}

/// [`hbuild_with`] with the architecture's config form (`causal`: text-only CausalLM).
fn hbuild_arch(k: HKind, dev: Device, big: f32, p: &str, layout: &[bool], causal: bool) -> LlamaModel {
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

fn hbuild_big(k: HKind, dev: Device, big: f32) -> LlamaModel {
    hbuild_with(k, dev, big, "model.language_model", &KINDS_H)
}

pub(super) fn hbuild(k: HKind, dev: Device) -> LlamaModel {
    hbuild_big(k, dev, 1.0)
}

pub(super) fn hbuild_f32(dev: Device) -> LlamaModel {
    hbuild(HKind::F32, dev)
}

/// A GGUF-style `out_proj` whose input columns are in llama.cpp's tiled value-head order: the
/// base reads the tiled copy of the gated output, an adapter the Hugging Face order.
pub(super) fn tile_out_proj(m: &mut LlamaModel) {
    for b in &mut m.layers {
        if let Mixer::Linear(la) = &mut b.mixer {
            la.out_tiled = Some(HK);
        }
    }
}

/// Every module of every layer (PEFT "all-linear"), rank 4, linear-attention ranks 2, scales 1.5 / 3.
fn hall() -> LoraConfig {
    LoraConfig { r: 4, alpha: 6.0, target_modules: Targets::AllLinear, rank_pattern: vec![("linear_attn.in_proj_b".into(), 2), ("in_proj_a".into(), 2)], seed: 3, ..LoraConfig::default() }
}

const HTOK: [u32; 12] = [3, 17, 95, 0, 42, 42, 7, 60, 1, 88, 5, 31];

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

/// PEFT files: tensor names and full-path targets under the checkpoint's
/// `model.language_model.` prefix; reload is bit-identical; the text-only `model.layers.` form of
/// the same adapter loads to the same logits.
#[test]
fn hybrid_peft_files_round_trip_with_both_prefixes() {
    for k in [HKind::Mlx4, HKind::F32] {
        let dev = Device::Gpu;
        let mut m = hbuild(k, dev);
        let cfg = LoraConfig {
            target_modules: Targets::Modules(vec!["in_proj_qkv".into(), "out_proj".into(), "model.layers.2.linear_attn.in_proj_z".into(), "q_proj".into(), "down_proj".into()]),
            rank_pattern: vec![("^model.layers.0.linear_attn.out_proj".into(), 3)],
            ..LoraConfig::default()
        };
        m.adapter = Some(LoraAdapter::new(&m, cfg.clone()).unwrap());
        randomise_b(&mut m, 8, 0.05);
        let want = logits(&m, &HTOK);
        let dir = files::tmp_dir(&format!("hybrid-{k:?}"));
        m.adapter.as_ref().unwrap().save(&dir).unwrap();
        let st = safetensors::SafeTensors::open(dir.join("adapter_model.safetensors"), Device::Cpu).unwrap();
        let names: Vec<String> = st.names().map(str::to_string).collect();
        assert!(names.iter().all(|n| n.starts_with("base_model.model.model.language_model.layers.")), "{names:?}");
        for n in ["0.linear_attn.in_proj_qkv", "2.linear_attn.in_proj_z", "1.self_attn.q_proj", "1.mlp.down_proj", "0.linear_attn.out_proj"] {
            assert!(names.contains(&format!("base_model.model.model.language_model.layers.{n}.lora_A.weight")), "missing {n}");
        }
        assert!(!names.iter().any(|n| n.contains("layers.0.linear_attn.in_proj_z")), "layer 0's in_proj_z is not targeted");
        assert_eq!(st.info("base_model.model.model.language_model.layers.0.linear_attn.out_proj.lora_A.weight").unwrap().shape, vec![3, HV * DV]);
        let text = std::fs::read_to_string(dir.join("adapter_config.json")).unwrap();
        assert!(text.contains("\"model.language_model.layers.2.linear_attn.in_proj_z\"") && text.contains("\"^model.language_model.layers.0.linear_attn.out_proj\""), "{text}");
        let mut m2 = hbuild(k, dev);
        m2.adapter = Some(LoraAdapter::load(&dir, &m2).unwrap());
        assert_eq!(logits(&m2, &HTOK), want, "{k:?}: round trip changed the logits");
        assert_eq!(m2.adapter.as_ref().unwrap().config, cfg);
        // the same adapter as a text-only (Qwen3_5ForCausalLM) PEFT model writes it
        let dir2 = files::tmp_dir(&format!("hybrid-text-{k:?}"));
        let arrays: Vec<(String, Array)> = names.iter().map(|n| (n.replace("model.language_model.layers.", "model.layers."), st.get(n).unwrap())).collect();
        let refs: Vec<(&str, &Array)> = arrays.iter().map(|(n, a)| (n.as_str(), a)).collect();
        safetensors::save(dir2.join("adapter_model.safetensors"), &refs, &[("format", "pt")]).unwrap();
        std::fs::write(dir2.join("adapter_config.json"), text.replace("model.language_model.layers.", "model.layers.")).unwrap();
        let mut m3 = hbuild(k, dev);
        m3.adapter = Some(LoraAdapter::load(&dir2, &m3).unwrap());
        assert_eq!(logits(&m3, &HTOK), want, "{k:?}: the model.layers. form loads differently");
    }
}

#[test]
fn hybrid_refusals() {
    let m = hbuild(HKind::F32, Device::Cpu);
    let with = |t: &[&str]| LoraAdapter::new(&m, LoraConfig { target_modules: Targets::Modules(t.iter().map(|s| s.to_string()).collect()), ..LoraConfig::default() });
    let unsupported = |t: &[&str]| assert!(matches!(with(t), Err(Error::Unsupported(_))), "{t:?} should be Unsupported");
    unsupported(&["conv1d"]);
    unsupported(&["linear_attn.conv1d"]);
    unsupported(&["model.layers.1.linear_attn.in_proj_qkv"]); // layer 1 is full attention
    unsupported(&["model.layers.0.self_attn.q_proj"]); // layer 0 is linear
    unsupported(&["model.visual.blocks.0.attn.qkv"]);
    unsupported(&["mtp.layers.0.self_attn.q_proj"]);
    unsupported(&["lm_head"]);
    unsupported(&["model.language_model.embed_tokens"]);
    unsupported(&["language_model.embed_tokens"]);
    assert!(matches!(with(&["in_proj_qkvz"]), Err(Error::InvalidArgument(_))), "a Qwen3-Next name matches nothing");
    // linear-attention names on a model without linear layers match nothing
    let dense = build(Kind::DenseF32, Device::Cpu);
    let r = LoraAdapter::new(&dense, LoraConfig { target_modules: Targets::Modules(vec!["in_proj_qkv".into()]), ..LoraConfig::default() });
    assert!(matches!(r, Err(Error::InvalidArgument(_))));
    // a file with a conv1d adapter, and a regex target_modules (Unsloth's VLM form)
    let mut m = m;
    m.adapter = Some(LoraAdapter::new(&m, LoraConfig::default().with_linear_attn()).unwrap());
    let dir = files::tmp_dir("hybrid-refuse");
    m.adapter.as_ref().unwrap().save(&dir).unwrap();
    let st = safetensors::SafeTensors::open(dir.join("adapter_model.safetensors"), Device::Cpu).unwrap();
    let mut arrays: Vec<(String, Array)> = st.names().map(|n| (n.to_string(), st.get(n).unwrap())).collect();
    arrays.push(("base_model.model.model.language_model.layers.0.linear_attn.conv1d.lora_A.weight".into(), Array::from_slice(&[0.0f32; 8], &[2, 4], Device::Cpu).unwrap()));
    let refs: Vec<(&str, &Array)> = arrays.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("adapter_model.safetensors"), &refs, &[("format", "pt")]).unwrap();
    assert!(matches!(LoraAdapter::load(&dir, &m), Err(Error::Unsupported(_))), "a conv1d tensor should be Unsupported");
    let text = std::fs::read_to_string(dir.join("adapter_config.json")).unwrap();
    let start = text.find("\"target_modules\"").unwrap();
    let end = start + text[start..].find(']').unwrap() + 1;
    let regex = format!("{}\"target_modules\": \"(?:.*?(?:language|text).*?(?:self_attn|attention|attn|mlp).*?\\\\.(?:in_proj_qkv|out_proj))\"{}", &text[..start], &text[end..]);
    std::fs::write(dir.join("adapter_config.json"), regex).unwrap();
    assert!(matches!(LoraAdapter::load(&dir, &m), Err(Error::Unsupported(_))), "a regex target_modules should be Unsupported");
}

/// Gate projections scaled so that SiLU(z), sigmoid(b), softplus(a + dt_bias) and the attention
/// gate see inputs far beyond exp's range: every adapter gradient is finite and GPU == CPU.
#[test]
fn hybrid_gradients_are_finite_at_extreme_gates() {
    let mask = lora::completion_mask(3, HTOK.len());
    let mut per_dev = vec![];
    for dev in [Device::Gpu, Device::Cpu] {
        let mut m = hbuild_big(HKind::F32, dev, 400.0);
        m.adapter = Some(LoraAdapter::new(&m, hall()).unwrap());
        randomise_b(&mut m, 6, 0.1);
        // the gates really are extreme: |b|, |a| and |z| exceed 100 somewhere
        let Mixer::Linear(la) = &m.layers[0].mixer else { panic!() };
        let h = m.embed.forward(&HTOK, dev).unwrap().reshape(&[1, HTOK.len(), SMALL.d]);
        let ys = la.proj.forward(&m.layers[0].input_norm.forward(&h).unwrap()).unwrap();
        for (n, y) in ["z", "b", "a"].iter().zip(&ys[1..]) {
            assert!(y.to_vec().unwrap().iter().any(|v| v.abs() > 100.0), "{n} is not extreme");
        }
        let params = m.adapter.as_ref().unwrap().params();
        let (l, g) = value_and_grad(|_| lora::loss(&m, &HTOK, &mask), &params).unwrap();
        assert!(l.to_vec().unwrap()[0].is_finite());
        let gb: Vec<Vec<u32>> = g.iter().map(bits).collect();
        for (i, x) in g.iter().enumerate() {
            assert!(x.to_vec().unwrap().iter().all(|v| v.is_finite()), "{dev:?}: gradient {i} is not finite");
        }
        per_dev.push(gb);
    }
    assert_eq!(per_dev[0], per_dev[1], "GPU != CPU");
}

/// The saved prefix follows the architecture, not the weight file's naming (review): a
/// `Qwen3_5ForConditionalGeneration` saves PEFT's `model.language_model.layers.` names and a
/// text-only `Qwen3_5ForCausalLM` `model.layers.`, whether the weights are named as Hugging Face
/// (`model.language_model.` / `model.`), MLX (`language_model.model.`) or GGUF-style (`model.`)
/// files name them; each reloads.
#[test]
fn hybrid_adapters_use_the_architecture_prefix_whatever_the_weight_names() {
    for causal in [false, true] {
        let want_prefix = if causal { "base_model.model.model.layers." } else { "base_model.model.model.language_model.layers." };
        for p in ["model.language_model", "language_model.model", "model"] {
            let dev = Device::Gpu;
            let mut m = hbuild_arch(HKind::F32, dev, 1.0, p, &KINDS_H, causal);
            m.adapter = Some(LoraAdapter::new(&m, LoraConfig::default().with_linear_attn()).unwrap());
            randomise_b(&mut m, 4, 0.05);
            let want = logits(&m, &HTOK);
            let dir = files::tmp_dir(&format!("hybrid-prefix-{causal}-{}", p.replace('.', "_")));
            m.adapter.as_ref().unwrap().save(&dir).unwrap();
            let st = safetensors::SafeTensors::open(dir.join("adapter_model.safetensors"), Device::Cpu).unwrap();
            assert!(st.names().all(|n| n.starts_with(want_prefix)), "causal {causal}, {p}: {:?}", st.names().collect::<Vec<_>>());
            let mut m2 = hbuild_arch(HKind::F32, dev, 1.0, p, &KINDS_H, causal);
            m2.adapter = Some(LoraAdapter::load(&dir, &m2).unwrap());
            assert_eq!(logits(&m2, &HTOK), want, "causal {causal}, {p}: reload changed the logits");
        }
    }
    // a dense (non-hybrid) model keeps `model.layers.`
    let mut d = build(Kind::DenseF32, Device::Cpu);
    d.adapter = Some(LoraAdapter::new(&d, LoraConfig::default()).unwrap());
    let dir = files::tmp_dir("dense-prefix");
    d.adapter.as_ref().unwrap().save(&dir).unwrap();
    let st = safetensors::SafeTensors::open(dir.join("adapter_model.safetensors"), Device::Cpu).unwrap();
    assert!(st.names().all(|n| n.starts_with("base_model.model.model.layers.")));
}

/// Targets and rank/alpha keys set in code with the Qwen3.5 prefix take effect (review: they were
/// canonicalised only when read from a file), and the saved adapter reloads with the same ranks.
#[test]
fn hybrid_prefixed_keys_set_in_code_round_trip() {
    let dev = Device::Gpu;
    let cfg = LoraConfig {
        target_modules: Targets::Modules(vec!["model.language_model.layers.2.linear_attn.in_proj_z".into(), "out_proj".into(), "language_model.layers.1.self_attn.v_proj".into()]),
        rank_pattern: vec![("model.language_model.layers.0.linear_attn.out_proj".into(), 3), ("^model.language_model.layers.1.self_attn.v_proj".into(), 5)],
        alpha_pattern: vec![("model.language_model.layers.2.linear_attn.out_proj".into(), 2.0)],
        ..LoraConfig::default()
    };
    let mut m = hbuild(HKind::F32, dev);
    m.adapter = Some(LoraAdapter::new(&m, cfg).unwrap());
    let ad = m.adapter.as_ref().unwrap();
    assert_eq!(ad.get(0, Module::OutProj).unwrap().rank(), 3);
    assert_eq!(ad.get(2, Module::OutProj).unwrap().rank(), 8);
    assert_eq!(ad.get(2, Module::OutProj).unwrap().scale, 0.25);
    assert_eq!(ad.get(1, Module::V).unwrap().rank(), 5);
    assert!(ad.get(2, Module::InProjZ).is_some() && ad.get(0, Module::InProjZ).is_none());
    randomise_b(&mut m, 5, 0.05);
    let want = logits(&m, &HTOK);
    let shapes = |m: &LlamaModel| m.adapter.as_ref().unwrap().params().iter().map(|p| p.shape().to_vec()).collect::<Vec<_>>();
    let dir = files::tmp_dir("hybrid-incode");
    m.adapter.as_ref().unwrap().save(&dir).unwrap();
    let mut m2 = hbuild(HKind::F32, dev);
    m2.adapter = Some(LoraAdapter::load(&dir, &m2).unwrap());
    assert_eq!(shapes(&m2), shapes(&m), "reloaded ranks differ");
    assert_eq!(m2.adapter.as_ref().unwrap().get(2, Module::OutProj).unwrap().scale, 0.25);
    assert_eq!(logits(&m2, &HTOK), want);
    // both prefixes of one key would be one JSON key once saved: refused
    let dup = LoraConfig { rank_pattern: vec![("model.layers.0.linear_attn.out_proj".into(), 3), ("model.language_model.layers.0.linear_attn.out_proj".into(), 4)], ..LoraConfig::default().with_linear_attn() };
    assert!(matches!(LoraAdapter::new(&m, dup), Err(Error::InvalidArgument(_))));
}

/// An adapter attached to a model with another layer layout is an error, not a silent skip
/// (review). Mutant (the `exists` check in `check_model` removed): the forward succeeds.
#[test]
fn hybrid_adapter_on_another_layer_layout_is_refused() {
    let dev = Device::Cpu;
    let m = hbuild(HKind::F32, dev);
    let ad = LoraAdapter::new(&m, LoraConfig::default().with_linear_attn()).unwrap();
    // the same shapes, layers 0 and 1 swapped: full, linear, linear
    let mut other = hbuild_with(HKind::F32, dev, 1.0, "model.language_model", &[false, true, true]);
    other.adapter = Some(ad);
    let r = other.forward(&HTOK, &mut other.new_cache(), false);
    assert!(matches!(r, Err(Error::InvalidArgument(_))), "an adapter for another layer layout was accepted");
}

/// The same module stored under both decoder prefixes is a format error, not an overwrite.
#[test]
fn hybrid_module_under_both_prefixes_is_refused() {
    let mut m = hbuild(HKind::F32, Device::Cpu);
    m.adapter = Some(LoraAdapter::new(&m, LoraConfig::default().with_linear_attn()).unwrap());
    let dir = files::tmp_dir("hybrid-dup");
    m.adapter.as_ref().unwrap().save(&dir).unwrap();
    let st = safetensors::SafeTensors::open(dir.join("adapter_model.safetensors"), Device::Cpu).unwrap();
    let mut arrays: Vec<(String, Array)> = st.names().map(|n| (n.to_string(), st.get(n).unwrap())).collect();
    let n = "base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv.lora_A.weight";
    arrays.push((n.replace("model.language_model.layers.", "model.layers."), st.get(n).unwrap()));
    let refs: Vec<(&str, &Array)> = arrays.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("adapter_model.safetensors"), &refs, &[("format", "pt")]).unwrap();
    assert!(matches!(LoraAdapter::load(&dir, &m), Err(Error::Format(_))));
}

/// `with_mlp` and `with_linear_attn` add to each other in either order.
#[test]
fn target_builders_compose() {
    let names = |c: LoraConfig| match c.target_modules {
        Targets::Modules(mut l) => {
            l.sort();
            l
        }
        Targets::AllLinear => panic!(),
    };
    let mut all: Vec<String> = Module::ALL.iter().map(|m| m.name().to_string()).collect();
    all.sort();
    all.dedup();
    assert_eq!(names(LoraConfig::default().with_linear_attn().with_mlp()), all);
    assert_eq!(names(LoraConfig::default().with_mlp().with_linear_attn()), all);
}

/// Which architecture a config names (config only): each CausalLM detection on its own, the
/// ConditionalGeneration forms, and the default of a hybrid that says neither.
#[test]
fn config_language_model_prefix_detection() {
    let d = SMALL.d;
    let hyb = |root: &str| -> String {
        format!(
            r#"{{{root}"hidden_size":{d},"num_hidden_layers":3,"num_attention_heads":{HH},"num_key_value_heads":{HKV_},"head_dim":{HD},
            "intermediate_size":{FF},"vocab_size":{V},"rms_norm_eps":1e-06,"attn_output_gate":true,
            "layer_types":["linear_attention","full_attention","linear_attention"],"linear_conv_kernel_dim":{KC},
            "linear_key_head_dim":{DK},"linear_num_key_heads":{HK},"linear_num_value_heads":{HV},"linear_value_head_dim":{DV},
            "rope_parameters":{{"rope_type":"default","rope_theta":{THETA},"partial_rotary_factor":0.5}}}}"#
        )
    };
    let lm = |text: &str| Config::from_json(&json::parse(text).unwrap()).unwrap().language_model_prefix;
    // CausalLM by architecture only (root model_type qwen3_5), by model_type only, by both
    assert!(!lm(&hyb(r#""architectures":["Qwen3_5ForCausalLM"],"model_type":"qwen3_5","#)));
    assert!(!lm(&hyb(r#""model_type":"qwen3_5_text","#)));
    assert!(!lm(&hyb(r#""architectures":["Qwen3_5ForCausalLM"],"model_type":"qwen3_5_text","#)));
    // a hybrid that names neither: the published (ConditionalGeneration) form
    assert!(lm(&hyb(r#""model_type":"qwen3_5","#)));
    assert!(lm(&hyb(r#""architectures":["Qwen3_5ForConditionalGeneration"],"model_type":"qwen3_5","#)));
    // dense: a causal LM, unless ConditionalGeneration (nested text_config, or the architecture)
    let dense = |root: &str, nested: bool| -> String {
        let text = format!(
            r#""model_type":"qwen3","hidden_size":{d},"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,
            "intermediate_size":128,"vocab_size":{V},"rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":true"#
        );
        if nested { format!(r#"{{{root}"text_config":{{{text}}}}}"#) } else { format!("{{{root}{text}}}") }
    };
    assert!(!lm(&dense("", false)));
    assert!(!lm(&dense(r#""architectures":["Qwen3ForCausalLM"],"#, false)));
    assert!(lm(&dense(r#""architectures":["Qwen3VLForConditionalGeneration"],"#, false)), "the architecture alone");
    assert!(lm(&dense(r#""model_type":"qwen3_vl","#, true)), "a nested text_config alone");
}

/// Non-hybrid ConditionalGeneration models (Qwen3-VL: a nested text_config, decoder under
/// `model.language_model.`, or `language_model.model.` in an MLX conversion) save PEFT's
/// `model.language_model.layers.` names (ROADMAP: the VL prefix gap) and reload.
#[test]
fn vl_models_save_under_the_language_model_prefix() {
    let dev = Device::Cpu;
    let Dims { d, h, hkv, hd, f } = SMALL;
    let text = format!(
        r#"{{"architectures":["Qwen3VLForConditionalGeneration"],"model_type":"qwen3_vl","text_config":{{"model_type":"qwen3","hidden_size":{d},
        "num_hidden_layers":{L},"num_attention_heads":{h},"num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{f},"vocab_size":{V},
        "rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":true}}}}"#
    );
    for p in ["model.language_model.", "language_model.model."] {
        let arrays: HashMap<String, Array> = synth(Kind::DenseF32, 400).into_iter().map(|(n, v, s)| (n.replacen("model.", p, 1), Array::from_slice(&v, &s, dev).unwrap())).collect();
        let w = Weights::from_arrays(arrays);
        let cfg = Config::from_json(&json::parse(&text).unwrap()).unwrap();
        assert!(cfg.language_model_prefix);
        let mut m = LlamaModel::from_weights(cfg.clone(), &w, dev).unwrap();
        m.adapter = Some(LoraAdapter::new(&m, all_modules()).unwrap());
        randomise_b(&mut m, 3, 0.05);
        let want = logits(&m, &TOKENS);
        let dir = files::tmp_dir(&format!("vl-{}", p.replace('.', "_")));
        m.adapter.as_ref().unwrap().save(&dir).unwrap();
        let st = safetensors::SafeTensors::open(dir.join("adapter_model.safetensors"), Device::Cpu).unwrap();
        assert!(st.names().all(|n| n.starts_with("base_model.model.model.language_model.layers.")), "{p}: {:?}", st.names().collect::<Vec<_>>());
        let mut m2 = LlamaModel::from_weights(cfg, &w, dev).unwrap();
        m2.adapter = Some(LoraAdapter::load(&dir, &m2).unwrap());
        assert_eq!(logits(&m2, &TOKENS), want, "{p}: reload changed the logits");
    }
}
