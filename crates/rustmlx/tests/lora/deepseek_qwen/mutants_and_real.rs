use super::*;
use kernels::Context;
use rustmlx::tokenizer::Tokenizer;
use std::path::Path;

// ---- order, rounding, and config mutation tests ---------------------------------------------

#[derive(Copy, Clone, Debug, PartialEq)]
enum DsMutant {
    Exact,
    /// Reverse K-axis FMA order in `x32 @ A^T`.
    ReversedAdapterK,
    /// Sum target NLLs with a sequential left fold instead of the contract's fixed 256-lane tree.
    SequentialLossSum,
    /// Round `h = x32 @ A^T` to bf16 before `@ neg(B)^T`.
    Bf16IntermediateH,
    /// Round delta `d` to bf16 before subtracting from `base`.
    Bf16DeltaBeforeSub,
    /// Widen `x` to f32 separately per q/k/v adapter instead of sharing `x32` (changes backward bf16 cotangent rounding).
    UnsharedCastX32,
    /// Use base Qwen2.5-7B `rope_theta` (1_000_000) instead of DeepSeek-7B's 10_000.
    WrongRopeTheta,
    /// Drop Qwen2 `q/k/v` attention biases.
    DropQkvBias,
    /// Tie `lm_head` to `embed_tokens` instead of using the separate output head.
    TieLmHead,
}

fn dense_parts(l: &Linear) -> (Array, Option<Array>) {
    match l {
        Linear::Dense { w, bias } => (w.clone(), bias.clone()),
        _ => panic!("dense model expected"),
    }
}

/// Independent DeepSeek-R1-Distill-Qwen2 forward + LoRA loss (`bf16` base, `f32` adapters)
/// supporting order, rounding, and architecture mutants.
fn ds_hand_loss(m: &LlamaModel, tokens: &[u32], mask: &[bool], mut_: DsMutant) -> rustmlx::Result<Array> {
    let Dims { d, h, hkv, hd, f } = SMALL;
    let dev = m.device;
    let ad = m.adapter.as_ref().unwrap();
    let t = tokens.len() - 1;
    let s = |v: f32| Array::scalar(v, dev).unwrap();
    let rev_idx = |n: usize| Array::from_indices(&(0..n).rev().map(|i| i as u32).collect::<Vec<_>>(), &[n], dev).unwrap();
    let adapt = |y: Array, x32: &Array, i: usize, mo: Module| -> Array {
        match ad.get(i, mo) {
            None => y,
            Some(l) => {
                let mut h_ = if mut_ == DsMutant::ReversedAdapterK {
                    let k = x32.shape()[2];
                    let idx = rev_idx(k);
                    let xr = x32.reshape(&[t, k]).transpose(&[1, 0]).take_rows(&idx).transpose(&[1, 0]).reshape(&[1, t, k]);
                    let ar = l.a.transpose(&[1, 0]).take_rows(&idx).transpose(&[1, 0]);
                    xr.matmul(&ar.t())
                } else {
                    x32.matmul(&l.a.t())
                };
                if mut_ == DsMutant::Bf16IntermediateH {
                    h_ = h_.astype(Dtype::BF16).astype(Dtype::F32);
                }
                let u = h_.matmul(&l.b.try_neg().unwrap().t());
                let mut delta = &u * &s(l.scale);
                if mut_ == DsMutant::Bf16DeltaBeforeSub {
                    delta = delta.astype(Dtype::BF16).astype(Dtype::F32);
                }
                (&y.astype(Dtype::F32) - &delta).astype(y.dtype())
            }
        }
    };
    let (emb, _) = dense_parts(m.embed.linear());
    let (head, _) = dense_parts(m.lm_head.as_ref().unwrap());
    let mut x = emb.take_rows(&Array::from_indices(&tokens[..t], &[t], dev)?).reshape(&[1, t, d]);
    let theta = if mut_ == DsMutant::WrongRopeTheta { 1_000_000.0 } else { DS_THETA };
    let (cos, sin) = rustmlx::rope_tables(0, t, hd, theta, 1.0, dev)?;
    for (i, b) in m.layers.iter().enumerate() {
        let x1 = x.rms_norm(&b.input_norm.weight, EPS);
        let Projections::Fused { layer, .. } = &b.attn().unwrap().qkv else { panic!("stacked") };
        let (wqkv, bqkv) = dense_parts(layer);
        let mut y = x1.matmul(&wqkv.t());
        if mut_ != DsMutant::DropQkvBias {
            y = &y + bqkv.as_ref().unwrap();
        }
        let (nq, nk) = (h * hd, hkv * hd);
        let (yq, yk, yv) = if mut_ == DsMutant::UnsharedCastX32 {
            (
                adapt(y.slice(-1, 0, nq), &x1.astype(Dtype::F32), i, Module::Q),
                adapt(y.slice(-1, nq, nq + nk), &x1.astype(Dtype::F32), i, Module::K),
                adapt(y.slice(-1, nq + nk, nq + 2 * nk), &x1.astype(Dtype::F32), i, Module::V),
            )
        } else {
            let x1_32 = x1.astype(Dtype::F32);
            (
                adapt(y.slice(-1, 0, nq), &x1_32, i, Module::Q),
                adapt(y.slice(-1, nq, nq + nk), &x1_32, i, Module::K),
                adapt(y.slice(-1, nq + nk, nq + 2 * nk), &x1_32, i, Module::V),
            )
        };
        let q = yq.reshape(&[1, t, h, hd]).transpose(&[0, 2, 1, 3]).rope(&cos, &sin, false);
        let k = yk.reshape(&[1, t, hkv, hd]).transpose(&[0, 2, 1, 3]).rope(&cos, &sin, false);
        let v = yv.reshape(&[1, t, hkv, hd]).transpose(&[0, 2, 1, 3]);
        let o = Array::attention(&q, &k, &v, 1.0 / (hd as f32).sqrt(), AttnMask::Causal { offset: 0, window: 0 }).transpose(&[0, 2, 1, 3]).reshape(&[1, t, h * hd]);
        let (wo, _) = dense_parts(&b.attn().unwrap().o);
        let o32 = o.astype(Dtype::F32);
        x = &x + &adapt(o.matmul(&wo.t()), &o32, i, Module::O);
        let x2 = x.rms_norm(&b.post_attn_norm.weight, EPS);
        let FeedForward::Dense(mlp) = &b.mlp else { panic!("dense MLP") };
        let Projections::Fused { layer, .. } = &mlp.gate_up else { panic!("stacked") };
        let (wgu, _) = dense_parts(layer);
        let gu = x2.matmul(&wgu.t());
        let x2_32 = x2.astype(Dtype::F32);
        let g = adapt(gu.slice(-1, 0, f), &x2_32, i, Module::Gate);
        let u = adapt(gu.slice(-1, f, 2 * f), &x2_32, i, Module::Up);
        let sw = Array::swiglu(&g, &u);
        let (wd, _) = dense_parts(&mlp.down);
        let sw32 = sw.astype(Dtype::F32);
        x = &x + &adapt(sw.matmul(&wd.t()), &sw32, i, Module::Down);
    }
    let rows: Vec<u32> = (1..tokens.len()).filter(|&i| mask[i]).map(|i| (i - 1) as u32).collect();
    let ids: Vec<u32> = (1..tokens.len()).filter(|&i| mask[i]).map(|i| tokens[i]).collect();
    let n = rows.len();
    let xr = x.reshape(&[t, d]).take_rows(&Array::from_indices(&rows, &[n], dev)?);
    let out_w = if mut_ == DsMutant::TieLmHead { &emb } else { &head };
    let logits = xr.rms_norm(&m.norm.weight, EPS).matmul(&out_w.t()).astype(Dtype::F32);
    let lp = logits.try_log_softmax(-1)?.try_take_along_last(&Array::from_indices(&ids, &[n], dev)?)?;
    let nll = lp.try_neg()?;
    let total = if mut_ == DsMutant::SequentialLossSum {
        let mut acc = nll.slice(0, 0, 1).reshape(&[]);
        for j in 1..n {
            acc = &acc + &nll.slice(0, j, j + 1).reshape(&[]);
        }
        acc
    } else {
        nll.sum(-1)
    };
    Ok(&total / &s(n as f32))
}

#[test]
fn deepseek_qwen_order_rounding_and_config_mutations_fail() {
    let toks: Vec<u32> = (0..24).map(|i| ((i * 17 + 3) % V) as u32).collect();
    let mask = lora::completion_mask(3, toks.len());
    let mut per_dev = vec![];
    for dev in [Device::Gpu, Device::Cpu] {
        let mut m = ds_build(DsKind::Bf16, dev);
        m.adapter = Some(LoraAdapter::new(&m, all_modules()).unwrap());
        randomise_b(&mut m, 13, 0.08);
        let params = m.adapter.as_ref().unwrap().params();
        let (l, g) = value_and_grad(|_| lora::loss(&m, &toks, &mask), &params).unwrap();
        let (lh, gh) = value_and_grad(|_| ds_hand_loss(&m, &toks, &mask, DsMutant::Exact), &params).unwrap();
        let lb = bits(&l);
        let gb: Vec<Vec<u32>> = g.iter().map(bits).collect();
        assert_eq!(lb, bits(&lh), "{dev:?}: loss != exact hand graph");
        assert_eq!(gb, gh.iter().map(bits).collect::<Vec<_>>(), "{dev:?}: grads != exact hand graph");
        // Every non-equivalent FMA-order, reduction-order, rounding, and config mutant must change bits
        for mut_ in [
            DsMutant::ReversedAdapterK,
            DsMutant::SequentialLossSum,
            DsMutant::Bf16IntermediateH,
            DsMutant::Bf16DeltaBeforeSub,
            DsMutant::UnsharedCastX32,
            DsMutant::WrongRopeTheta,
            DsMutant::DropQkvBias,
            DsMutant::TieLmHead,
        ] {
            let (lm, gm) = value_and_grad(|_| ds_hand_loss(&m, &toks, &mask, mut_), &params).unwrap();
            let gmb: Vec<Vec<u32>> = gm.iter().map(bits).collect();
            assert!(bits(&lm) != lb || gmb != gb, "{dev:?}: mutant {mut_:?} was not detected");
        }
        per_dev.push((lb, gb));
    }
    assert_eq!(per_dev[0], per_dev[1], "GPU != CPU on DeepSeek-Qwen2 bf16 loss & grads");

    // 4-bit MLX affine QLoRA fold mutants (M1–M6) on an order-sensitive DeepSeek-Qwen2 projection
    // (K=3072 = 12 segments = 3 complete 4-segment cancelling blocks, > 8 so M6 is live on decode;
    // bf16 + bias + f32 adapter)
    let (k, n_out, r) = (3072usize, 32usize, 4usize);
    let mut rng = Rng::new(31);
    let mut w_host = vec![0.0f32; n_out * k];
    for row in 0..n_out {
        for s in 0..12 {
            // Zero-mean weights with segment magnitudes 2^20, 1, exact negation of s-2, 2^-8
            // (so x stays O(1) for the LoRA branch while the 4-bit base fold is order-sensitive)
            let scale = [1_048_576.0f32, 1.0, 1_048_576.0, 1.0 / 256.0][s % 4];
            for j in 0..256 {
                w_host[row * k + s * 256 + j] = if s % 4 == 2 { w_host[row * k + (s - 2) * 256 + j] } else { rng.uniform(-1.0, 1.0) * scale };
            }
        }
    }
    let build_x = |rows: usize| -> Vec<f32> {
        let mut r_x = Rng::new(32 + rows as u64);
        let mut x = vec![0.0f32; rows * k];
        for r_ in 0..rows {
            for s in 0..12 {
                for j in 0..256 {
                    x[r_ * k + s * 256 + j] = if s % 4 == 2 { -x[r_ * k + (s - 2) * 256 + j] } else { r_x.uniform(-1.0, 1.0) };
                }
            }
        }
        x
    };
    let bias_v: Vec<f32> = (0..n_out).map(|i| 0.01 * (i as f32 + 1.0)).collect();
    let a_v: Vec<f32> = (0..r * k).map(|_| rng.uniform(-0.02, 0.02)).collect();
    let b_v: Vec<f32> = (0..n_out * r).map(|_| rng.uniform(-0.02, 0.02)).collect();
    // Compile each fold-mutant Metal library once instead of recompiling M2..=M6 per row-count.
    let mutant_ctxs: Vec<(u32, Context)> = (1u32..=6).map(|m| (m, Context::new_fold_mutant(m).unwrap())).collect();
    for (rows, live_mutants) in [
        (2usize, &[1u32, 2, 3, 4, 5, 6][..]),
        (16usize, &[1u32, 2, 3, 4, 5, 6][..]),
        (20usize, &[2u32, 3, 4, 5, 6][..]),
    ] {
        let x_v = build_x(rows);
        let run_def = |dev: Device| {
            let w = Array::from_slice(&w_host, &[n_out, k], dev).unwrap().astype(Dtype::BF16);
            let (wq, sc, bi) = quantize(&w, 64, 4).unwrap();
            let bias = Array::from_slice(&bias_v, &[n_out], dev).unwrap().astype(Dtype::BF16);
            let x = Array::from_slice(&x_v, &[1, rows, k], dev).unwrap().astype(Dtype::BF16);
            let base = (&x.try_quantized_matmul(&wq, &sc, &bi, 64, 4).unwrap() + &bias).try_contiguous().unwrap();
            let layer = LoraLayer::new(Array::from_slice(&a_v, &[r, k], dev).unwrap(), Array::from_slice(&b_v, &[n_out, r], dev).unwrap(), 2.0);
            bits(&layer.apply(&x.astype(Dtype::F32), &base).unwrap())
        };
        let gpu_def = run_def(Device::Gpu);
        assert_eq!(gpu_def, run_def(Device::Cpu), "4-bit adapted q_proj rows={rows}: GPU != CPU");
        for &m in live_mutants {
            let ctx = &mutant_ctxs.iter().find(|(id, _)| *id == m).unwrap().1;
            let w = Array::from_slice(&w_host, &[n_out, k], Device::Gpu).unwrap().astype(Dtype::BF16);
            let (wq, sc, bi) = quantize(&w, 64, 4).unwrap();
            let bias = Array::from_slice(&bias_v, &[n_out], Device::Gpu).unwrap().astype(Dtype::BF16);
            let x = Array::from_slice(&x_v, &[1, rows, k], Device::Gpu).unwrap().astype(Dtype::BF16);
            let qmm = x.try_quantized_matmul(&wq, &sc, &bi, 64, 4).unwrap();
            rustmlx::eval_with_fold_mutant(ctx, &[&qmm]).unwrap();
            let base = &qmm + &bias;
            let layer = LoraLayer::new(Array::from_slice(&a_v, &[r, k], Device::Gpu).unwrap(), Array::from_slice(&b_v, &[n_out, r], Device::Gpu).unwrap(), 2.0);
            let got = bits(&layer.apply(&x.astype(Dtype::F32), &base).unwrap());
            assert_ne!(got, gpu_def, "fold mutant M{m} (rows={rows}) was not caught on 4-bit QLoRA projection");
        }
    }
}

/// Bitwise `-0` preservation through a bf16 Qwen2 projection (with bias), a `B = 0` adapter
/// delta, and the residual add; the naive `base + s * (h @ B^T)` mutant flips `-0` to `+0`.
#[test]
fn deepseek_qwen_zero_b_preserves_negative_zero() {
    let (n_out, n_in, r) = (8usize, 16usize, 4usize);
    let mut rng = Rng::new(41);
    let mut w_v: Vec<f32> = (0..n_out * n_in).map(|_| rng.uniform(-1.0, 1.0)).collect();
    // row 0 flushes tiny negative products to -0 in bf16
    w_v[..n_in].fill(-1e-20);
    let mut x_v: Vec<f32> = (0..2 * n_in).map(|_| rng.uniform(-1.0, 1.0)).collect();
    x_v[..n_in].fill(1e-20);
    let mut bias_v = vec![0.0f32; n_out];
    bias_v[0] = -0.0;
    let mut res_v = vec![0.0f32; 2 * n_out];
    res_v[0] = -0.0;
    let a_v: Vec<f32> = (0..r * n_in).map(|_| rng.uniform(-1.0, 1.0)).collect();
    let mut per_dev = vec![];
    for dev in [Device::Gpu, Device::Cpu] {
        let x = Array::from_slice(&x_v, &[1, 2, n_in], dev).unwrap().astype(Dtype::BF16);
        let lin = Linear::Dense {
            w: Array::from_slice(&w_v, &[n_out, n_in], dev).unwrap().astype(Dtype::BF16),
            bias: Some(Array::from_slice(&bias_v, &[n_out], dev).unwrap().astype(Dtype::BF16)),
        };
        let base = lin.forward(&x).unwrap();
        let base_bits = bits(&base);
        assert_eq!(base_bits[0], 0x8000, "{dev:?}: expected -0 in bf16 base output");
        let layer = LoraLayer::new(
            Array::from_slice(&a_v, &[r, n_in], dev).unwrap(),
            Array::scalar(0.0, dev).unwrap().broadcast_to(&[n_out, r]).contiguous(),
            2.0,
        );
        let y = layer.apply(&x.astype(Dtype::F32), &base).unwrap();
        let y_bits = bits(&y);
        assert_eq!(y_bits, base_bits, "{dev:?}: B = 0 adapter broke -0 preservation");
        let res = Array::from_slice(&res_v, &[1, 2, n_out], dev).unwrap().astype(Dtype::BF16);
        let out_bits = bits(&(&res + &y));
        assert_eq!(out_bits[0], 0x8000, "{dev:?}: residual add lost -0");
        // Mutant: naive `base + ((x32 @ A^T) @ B^T) * s` flips -0 to +0
        let naive = (&base.astype(Dtype::F32) + &(&x.astype(Dtype::F32).matmul(&layer.a.t()).matmul(&layer.b.t()) * &Array::scalar(layer.scale, dev).unwrap())).astype(Dtype::BF16);
        assert_eq!(bits(&naive)[0], 0x0000, "{dev:?}: naive add mutant should flip -0 to +0");
        assert_ne!(bits(&naive), base_bits);
        per_dev.push((y_bits, out_bits));
    }
    assert_eq!(per_dev[0], per_dev[1], "GPU != CPU on -0 preservation");
}

// ---- real DeepSeek-R1-Distill-Qwen 7B / 14B tests (opt-in) ----------------------------------

fn env_model_dir(var: &str) -> Option<PathBuf> {
    std::env::var(var).ok().map(PathBuf::from)
}

/// Load a `n_layers`-layer prefix of a real DeepSeek-R1-Distill-Qwen checkpoint (real shapes &
/// weights, `embed_tokens`, layers `0..n_layers`, `norm`, and `lm_head` when untied). When
/// `quant_4bit` is true, transformer layer projections are quantised to MLX 4-bit affine
/// (`group_size = 64, bits = 4`) while `embed_tokens`, `lm_head`, norms, and biases stay dense.
fn load_real_prefix(dir: &Path, n_layers: usize, quant_4bit: bool, dev: Device) -> LlamaModel {
    let text = std::fs::read(dir.join("config.json")).unwrap();
    let mut cfg = Config::from_json(&json::parse_bytes(&text).unwrap()).unwrap();
    assert!(n_layers <= cfg.num_layers, "n_layers {n_layers} > {}", cfg.num_layers);
    cfg.num_layers = n_layers;
    if quant_4bit {
        cfg.quantization = Some(rustmlx::nn::Quantization { group_size: 64, bits: 4, overrides: HashMap::new() });
    }
    let w = Weights::open_dir(dir, dev).unwrap();
    let mut arrays = HashMap::new();
    let mut copy_or_quant = |name: &str, can_quant: bool| {
        let a = w.get(name).unwrap();
        if quant_4bit && can_quant {
            let (wq, sc, bi) = quantize(&a, 64, 4).unwrap();
            let base = name.trim_end_matches(".weight");
            arrays.insert(name.to_string(), wq);
            arrays.insert(format!("{base}.scales"), sc);
            arrays.insert(format!("{base}.biases"), bi);
        } else {
            arrays.insert(name.to_string(), a);
        }
    };
    copy_or_quant("model.embed_tokens.weight", false);
    for i in 0..n_layers {
        let p = format!("model.layers.{i}");
        for proj in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"] {
            copy_or_quant(&format!("{p}.{proj}.weight"), true);
        }
        for bias in ["self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias"] {
            copy_or_quant(&format!("{p}.{bias}"), false);
        }
        copy_or_quant(&format!("{p}.input_layernorm.weight"), false);
        copy_or_quant(&format!("{p}.post_attention_layernorm.weight"), false);
    }
    copy_or_quant("model.norm.weight", false);
    if cfg.tie_word_embeddings != Some(true) && w.contains("lm_head.weight") {
        copy_or_quant("lm_head.weight", false);
    }
    LlamaModel::from_weights(cfg, &Weights::from_arrays(arrays), dev).unwrap()
}

/// Real DeepSeek-R1-Distill-Qwen-7B (or 14B via `RUSTMLX_DEEPSEEK_R1_QWEN_14B`): load + greedy
/// generate + B = 0 identity + 5 GPU LoRA steps (determinism across runs, loss drop, frozen base,
/// PEFT reload bit-exact).
#[test]
#[ignore]
fn real_deepseek_r1_qwen_inference_and_lora_gpu() {
    let Some(dir) = env_model_dir("RUSTMLX_DEEPSEEK_R1_QWEN_7B").or_else(|| env_model_dir("RUSTMLX_DEEPSEEK_R1_QWEN_14B")) else {
        eprintln!("RUSTMLX_DEEPSEEK_R1_QWEN_7B / _14B not set; skipped");
        return;
    };
    let tok = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    let mut m = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let prompt = "<｜begin▁of▁sentence｜><｜User｜>What is 2 + 2?<｜Assistant｜><think>\n";
    let ids = tok.encode(prompt, false).unwrap();
    let stop: Vec<u32> = ["<｜end▁of▁sentence｜>"].iter().filter_map(|s| tok.token_to_id(s)).collect();
    assert!(!stop.is_empty(), "missing DeepSeek EOS stop token");
    let out = m.generate_greedy(&ids, 24, &stop, |_| {}).unwrap();
    println!("generated ({} tokens): {:?}", out.len(), tok.decode(&out, false).unwrap());
    assert!(!out.is_empty());

    // B = 0 identity on real model
    let base_last = bits(&m.forward(&ids, &mut m.new_cache(), true).unwrap());
    let base_sample = |m: &LlamaModel| -> Vec<Vec<u32>> {
        // Snapshot representative frozen base weights (norms + first/last layer qkv + embed/head rows)
        let first_row = |l: &Linear| -> Vec<u32> {
            match l {
                Linear::Dense { w, .. } => bits(&w.slice(0, 0, 1)),
                Linear::Quantized { wq, .. } => bits(&wq.slice(0, 0, 1)),
                Linear::Gguf { w, .. } => bits(&w.planes().0.slice(0, 0, 1)),
            }
        };
        let qkv_row = |i: usize| -> Vec<u32> {
            match &m.layers[i].attn().unwrap().qkv {
                Projections::Fused { layer, .. } => first_row(layer),
                Projections::Grouped { groups, .. } => first_row(&groups[0].0),
                Projections::Separate(ls) => first_row(&ls[0]),
            }
        };
        let last = m.layers.len() - 1;
        let mut out = vec![
            bits(&m.layers[0].input_norm.weight),
            bits(&m.layers[last].post_attn_norm.weight),
            bits(&m.norm.weight),
            qkv_row(0),
            qkv_row(last),
            first_row(m.embed.linear()),
        ];
        if let Some(h) = &m.lm_head {
            out.push(first_row(h));
        }
        out
    };
    let frozen_before = base_sample(&m);
    let lcfg = LoraConfig { r: 8, alpha: 16.0, seed: 7, ..LoraConfig::default() };
    m.adapter = Some(LoraAdapter::new(&m, lcfg.clone()).unwrap());
    assert_eq!(bits(&m.forward(&ids, &mut m.new_cache(), true).unwrap()), base_last, "B = 0 changed real logits");

    // 5 GPU LoRA steps (same `<think>\n` prefix as generate), repeated for bit-exact determinism
    let train_p = tok.encode("<｜begin▁of▁sentence｜><｜User｜>What is the capital of Artemis?<｜Assistant｜><think>\n", false).unwrap();
    let train_full = tok.encode("<｜begin▁of▁sentence｜><｜User｜>What is the capital of Artemis?<｜Assistant｜><think>\nShackleton Station.<｜end▁of▁sentence｜>", false).unwrap();
    assert_eq!(&train_full[..train_p.len()], &train_p[..]);
    let mask = lora::completion_mask(train_p.len(), train_full.len());
    let run_once = |m: &mut LlamaModel| -> (Vec<u32>, Vec<u32>, Vec<Vec<u32>>) {
        m.adapter = Some(LoraAdapter::new(m, lcfg.clone()).unwrap());
        let mut tr = LoraTrainer::new(m, 5e-4, 0.0).unwrap();
        let (mut ls, mut ns) = (vec![], vec![]);
        for s in 0..5 {
            let st = tr.step(m, &train_full, &mask).unwrap();
            println!("step {s} loss {:.4} grad_norm {:.4}", st.loss, st.grad_norm);
            assert!(st.loss.is_finite() && st.grad_norm.is_finite() && st.grad_norm > 0.0);
            ls.push(st.loss.to_bits());
            ns.push(st.grad_norm.to_bits());
        }
        let ps = m.adapter.as_ref().unwrap().params().iter().map(bits).collect();
        (ls, ns, ps)
    };
    let r1 = run_once(&mut m);
    assert!(f32::from_bits(*r1.0.last().unwrap()) < f32::from_bits(r1.0[0]), "loss did not drop");
    assert_eq!(base_sample(&m), frozen_before, "frozen base values changed");
    let out_dir = files::tmp_dir("deepseek-real-peft");
    m.adapter.as_ref().unwrap().save(&out_dir).unwrap();
    let trained_logits = bits(&m.forward(&ids, &mut m.new_cache(), true).unwrap());
    assert_ne!(trained_logits, base_last, "trained adapter did not change logits");
    let r2 = run_once(&mut m);
    assert_eq!(r1, r2, "two GPU training runs differ");
    m.adapter = None;
    assert_eq!(bits(&m.forward(&ids, &mut m.new_cache(), true).unwrap()), base_last, "clearing adapter did not restore base logits");
    m.adapter = Some(LoraAdapter::load(&out_dir, &m).unwrap());
    assert_eq!(bits(&m.forward(&ids, &mut m.new_cache(), true).unwrap()), trained_logits, "PEFT reload changed logits");
}

/// Real 7B weights (2-layer slice at full 3584 / 18944 / 28 / 4 / 128 dims): GPU == CPU bit-exact
/// forward logits and 2-step AdamW LoRA training (both dense bf16 and MLX 4-bit QLoRA).
#[test]
#[ignore]
fn real_deepseek_r1_qwen_2layer_gpu_vs_cpu_training_parity() {
    let Some(dir) = env_model_dir("RUSTMLX_DEEPSEEK_R1_QWEN_7B") else {
        eprintln!("RUSTMLX_DEEPSEEK_R1_QWEN_7B not set; skipped");
        return;
    };
    let tok = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    let p = tok.encode("<｜begin▁of▁sentence｜><｜User｜>Hi<｜Assistant｜><think>\n", false).unwrap();
    let full = tok.encode("<｜begin▁of▁sentence｜><｜User｜>Hi<｜Assistant｜><think>\nHello<｜end▁of▁sentence｜>", false).unwrap();
    assert_eq!(&full[..p.len()], &p[..]);
    let mask = lora::completion_mask(p.len(), full.len());
    let lcfg = LoraConfig { r: 4, alpha: 8.0, seed: 3, ..LoraConfig::default() }.with_mlp();
    for quant_4bit in [false, true] {
        let mut results = vec![];
        for dev in [Device::Gpu, Device::Cpu] {
            let mut m = load_real_prefix(&dir, 2, quant_4bit, dev);
            let fwd = bits(&m.forward(&p, &mut m.new_cache(), true).unwrap());
            m.adapter = Some(LoraAdapter::new(&m, lcfg.clone()).unwrap());
            let mut tr = LoraTrainer::new(&m, 1e-3, 0.0).unwrap();
            let (mut ls, mut ns) = (vec![], vec![]);
            for _ in 0..2 {
                let st = tr.step(&mut m, &full, &mask).unwrap();
                ls.push(st.loss.to_bits());
                ns.push(st.grad_norm.to_bits());
            }
            let ps: Vec<Vec<u32>> = m.adapter.as_ref().unwrap().params().iter().map(bits).collect();
            println!("2-layer quant_4bit={quant_4bit} {dev:?}: losses {:?} norms {:?}", ls.iter().map(|&b| f32::from_bits(b)).collect::<Vec<_>>(), ns.iter().map(|&b| f32::from_bits(b)).collect::<Vec<_>>());
            results.push((fwd, ls, ns, ps));
        }
        assert_eq!(results[0], results[1], "2-layer real 7B quant_4bit={quant_4bit}: GPU != CPU");
    }
}

/// Full 28-layer real 7B forward pass: GPU == CPU bit-exact logits (~15-20 min on scalar CPU).
#[test]
#[ignore]
fn real_deepseek_r1_qwen_full_forward_gpu_vs_cpu() {
    let Some(dir) = env_model_dir("RUSTMLX_DEEPSEEK_R1_QWEN_7B") else {
        eprintln!("RUSTMLX_DEEPSEEK_R1_QWEN_7B not set; skipped");
        return;
    };
    let tok = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    let ids = tok.encode("<｜begin▁of▁sentence｜><｜User｜>Hi<｜Assistant｜><think>\n", false).unwrap();
    let g = {
        let m = LlamaModel::load(&dir, Device::Gpu).unwrap();
        bits(&m.forward(&ids, &mut m.new_cache(), true).unwrap())
    };
    let c = {
        let m = LlamaModel::load(&dir, Device::Cpu).unwrap();
        bits(&m.forward(&ids, &mut m.new_cache(), true).unwrap())
    };
    assert_eq!(g, c, "full 28-layer DeepSeek-R1-Distill-Qwen-7B: GPU != CPU");
}

/// Opt-in smoke check: parse a colon-separated list of real `config.json` / `.gguf` paths
/// (`RUSTMLX_CONFIG_PATHS=a:b:...`) to confirm config validation accepts existing checkpoints.
#[test]
#[ignore]
fn real_configs_parse_without_error() {
    let Ok(raw) = std::env::var("RUSTMLX_CONFIG_PATHS") else {
        eprintln!("RUSTMLX_CONFIG_PATHS not set; skipped");
        return;
    };
    for p in raw.split(':').filter(|s| !s.is_empty()) {
        let path = Path::new(p);
        if path.extension().is_some_and(|e| e == "gguf") {
            let g = rustmlx::gguf::Gguf::open(path, Device::Cpu).unwrap();
            let mc = g.model_config().unwrap();
            println!("GGUF OK: {p} -> {:?} {} layers", mc.arch, mc.config.num_layers);
        } else {
            let bytes = std::fs::read(path).unwrap();
            let cfg = Config::from_json(&json::parse_bytes(&bytes).unwrap()).unwrap();
            println!("JSON OK: {p} -> {} layers, hidden {}, rope_theta {}", cfg.num_layers, cfg.hidden_size, cfg.rope_theta);
        }
    }
}
