//! Stage 1 (default attention + FFN, target/rank/alpha/layer presets) and Stage 2 (bit-exact
//! Philox-4x32-10 LoRA dropout, docs/FP_CONTRACT_LORA_DROPOUT.md) tests and mutants.

use super::*;
use rustmlx::CompareOp;
use rustmlx::random::Key;

const DROPOUT_SEED_MASK: u64 = 0x4452_4F50_4F55_5400;

// ---- Stage 1: targets & model defaults ------------------------------------------------------

#[test]
fn target_presets_and_model_defaults() {
    assert_eq!(LoraConfig::all_linear().target_modules, Targets::AllLinear);
    assert_eq!(LoraConfig::parse_targets("all-linear").unwrap(), Targets::AllLinear);
    assert_eq!(LoraConfig::parse_targets("ALL-LINEAR").unwrap(), Targets::AllLinear);
    assert_eq!(LoraConfig::parse_targets("ATTN").unwrap(), Targets::Modules(["q_proj", "k_proj", "v_proj", "o_proj"].map(String::from).to_vec()));
    assert_eq!(LoraConfig::parse_targets("mlp").unwrap(), Targets::Modules(["gate_proj", "up_proj", "down_proj"].map(String::from).to_vec()));
    assert_eq!(
        LoraConfig::parse_targets("attn+mlp").unwrap(),
        Targets::Modules(["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"].map(String::from).to_vec())
    );
    assert_eq!(
        LoraConfig::parse_targets("experts").unwrap(),
        Targets::Modules(["switch_mlp.gate_proj", "switch_mlp.up_proj", "switch_mlp.down_proj"].map(String::from).to_vec())
    );
    assert_eq!(
        LoraConfig::parse_targets("attn+experts").unwrap(),
        Targets::Modules(["q_proj", "k_proj", "v_proj", "o_proj", "switch_mlp.gate_proj", "switch_mlp.up_proj", "switch_mlp.down_proj"].map(String::from).to_vec())
    );
    assert_eq!(LoraConfig::parse_targets("linear-attn").unwrap(), Targets::Modules(Module::LINEAR_ATTN.map(|m| m.name().to_string()).to_vec()));
    assert_eq!(LoraConfig::parse_targets("q_proj, v_proj, q_proj").unwrap(), Targets::Modules(vec!["q_proj".into(), "v_proj".into()]));
    assert!(LoraConfig::parse_targets("").is_err());
    assert!(LoraConfig::parse_targets("q_proj,").is_err());
    assert!(LoraConfig::parse_targets("all-linear,q_proj").is_err());

    // Dense model default adapts attention + FFN (all 7 projections per block)
    let m = build(Kind::Qwen2Bf16, Device::Cpu);
    let cfg = LoraConfig::for_model(&m.config);
    assert_eq!(cfg.target_modules, Targets::AllLinear);
    let ad = LoraAdapter::new(&m, cfg).unwrap();
    for i in 0..L {
        for mo in &Module::ALL[..7] {
            assert!(ad.get(i, *mo).is_some(), "layer {i} {mo:?} missing");
        }
    }

    // MoE config default stays attention-only (PEFT-interoperable); experts are opt-in via all_linear / attn+experts
    let moe_cfg = Config::from_json(
        &json::parse(
            r#"{"model_type":"qwen3_moe","hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,
            "num_key_value_heads":2,"head_dim":32,"intermediate_size":128,"moe_intermediate_size":64,
            "num_experts":4,"num_experts_per_tok":2,"vocab_size":96,"rms_norm_eps":1e-6,"rope_theta":1000000.0}"#,
        )
        .unwrap(),
    )
    .unwrap();
    assert!(moe_cfg.moe.is_some());
    assert_eq!(LoraConfig::for_model(&moe_cfg).target_modules, LoraConfig::default().target_modules);
}

// ---- Stage 2: bit-exact LoRA dropout --------------------------------------------------------

#[test]
fn dropout_validation_and_peft_round_trip() {
    let m = build(Kind::DenseBf16, Device::Cpu);
    for bad in [-0.1, 0.99999999, 1.0, 1.5, f64::NAN, f64::INFINITY] {
        let cfg = LoraConfig { dropout: bad, ..LoraConfig::default() };
        assert!(matches!(LoraAdapter::new(&m, cfg), Err(Error::InvalidArgument(_))), "bad dropout {bad} accepted");
    }
    // 0.0 and f32-subnormal dropout are exact no-dropout identities even with B != 0
    for tiny in [0.0, 1e-40] {
        let mut m = build(Kind::DenseF32, Device::Gpu);
        m.adapter = Some(LoraAdapter::new(&m, LoraConfig { dropout: tiny, seed: 3, ..LoraConfig::default() }).unwrap());
        randomise_b(&mut m, 4, 0.05);
        let mask = lora::completion_mask(3, TOKENS.len());
        assert_eq!(bits(&lora::loss_with_dropout(&m, &TOKENS, &mask, 0, 0).unwrap()), bits(&lora::loss(&m, &TOKENS, &mask).unwrap()), "dropout {tiny} changed bits");
    }
    // Round-trip lora_dropout = 0.15 through PEFT files; inference logits stay identical,
    // and resumed training after load is bit-exact GPU == CPU
    let mut m = build(Kind::DenseBf16, Device::Gpu);
    let cfg = LoraConfig { dropout: 0.15, seed: 5, ..LoraConfig::all_linear() };
    m.adapter = Some(LoraAdapter::new(&m, cfg).unwrap());
    randomise_b(&mut m, 7, 0.05);
    let want = logits(&m, &TOKENS);
    let dir = files::tmp_dir("dropout-rt");
    m.adapter.as_ref().unwrap().save(&dir).unwrap();
    let j = json::parse_bytes(&std::fs::read(dir.join("adapter_config.json")).unwrap()).unwrap();
    assert_eq!(j.get("lora_dropout").and_then(|v| v.as_f64()), Some(0.15));
    let mask = lora::completion_mask(3, TOKENS.len());
    let mut resumed = vec![];
    for dev in [Device::Gpu, Device::Cpu] {
        let mut m2 = build(Kind::DenseBf16, dev);
        m2.adapter = Some(LoraAdapter::load(&dir, &m2).unwrap());
        assert_eq!(m2.adapter.as_ref().unwrap().config.dropout, 0.15);
        assert_eq!(logits(&m2, &TOKENS), want, "{dev:?}: reloaded dropout adapter changed inference logits");
        let mut tr = LoraTrainer::new(&m2, 1e-2, 0.0).unwrap();
        let st = tr.step(&mut m2, &TOKENS, &mask).unwrap();
        resumed.push((st.loss.to_bits(), st.grad_norm.to_bits(), m2.adapter.as_ref().unwrap().params().iter().map(bits).collect::<Vec<_>>()));
    }
    assert_eq!(resumed[0], resumed[1], "resumed training after load: GPU != CPU");
}

#[derive(Copy, Clone, Debug, PartialEq)]
enum DropMutant {
    Exact,
    /// Omit `1 / (1 - p)` scaling.
    NoScale,
    /// Advance step key by 1.
    WrongStep,
    /// Invert keep mask (`u < p` instead of `u >= p`).
    InvertedMask,
    /// Skip domain-separation XOR on the seed.
    WrongSeed,
}

fn dense_w_only(l: &Linear) -> Array {
    match l {
        Linear::Dense { w, .. } => w.clone(),
        _ => panic!("dense model expected"),
    }
}

/// Independent hand-written forward + loss with LoRA dropout (docs/FP_CONTRACT_LORA_DROPOUT.md).
fn hand_dropout_loss(m: &LlamaModel, tokens: &[u32], mask: &[bool], step: u32, mb: u32, mut_: DropMutant) -> rustmlx::Result<Array> {
    let Dims { d, h, hkv, hd, f } = SMALL;
    let dev = m.device;
    let ad = m.adapter.as_ref().unwrap();
    let (p, inv_keep) = ad.config.dropout_params()?.unwrap();
    let seed = if mut_ == DropMutant::WrongSeed { ad.config.seed } else { ad.config.seed ^ DROPOUT_SEED_MASK };
    let eff_step = if mut_ == DropMutant::WrongStep { step + 1 } else { step };
    let t = tokens.len() - 1;
    let s = |v: f32| Array::scalar(v, dev).unwrap();
    let adapt = |y: Array, x32: &Array, i: usize, mo: Module| -> Array {
        match ad.get(i, mo) {
            None => y,
            Some(l) => {
                let key = Key::new(seed).fold_in(i as u32).fold_in(mo.index() as u32).fold_in(eff_step).fold_in(mb);
                let u = rustmlx::random::uniform(key, x32.shape(), dev).unwrap();
                let cmp = if mut_ == DropMutant::InvertedMask { CompareOp::Lt } else { CompareOp::Ge };
                let keep = u.try_compare(&s(p), cmp).unwrap();
                let scaled = if mut_ == DropMutant::NoScale { x32.clone() } else { x32 * &s(inv_keep) };
                let x_in = Array::try_where(&keep, &scaled, &s(0.0)).unwrap();
                let u_b = x_in.matmul(&l.a.t()).matmul(&l.b.try_neg().unwrap().t());
                (&y.astype(Dtype::F32) - &(&u_b * &s(l.scale))).astype(y.dtype())
            }
        }
    };
    let emb = dense_w_only(m.embed.linear());
    let mut x = emb.take_rows(&Array::from_indices(&tokens[..t], &[t], dev)?).reshape(&[1, t, d]);
    let (cos, sin) = rustmlx::rope_tables(0, t, hd, THETA, 1.0, dev)?;
    for (i, b) in m.layers.iter().enumerate() {
        let x1 = x.rms_norm(&b.input_norm.weight, EPS);
        let Projections::Fused { layer, .. } = &b.attn().unwrap().qkv else { panic!("stacked") };
        let y = x1.matmul(&dense_w_only(layer).t());
        let (nq, nk) = (h * hd, hkv * hd);
        let x1_32 = x1.astype(Dtype::F32);
        let yq = adapt(y.slice(-1, 0, nq), &x1_32, i, Module::Q);
        let yk = adapt(y.slice(-1, nq, nq + nk), &x1_32, i, Module::K);
        let yv = adapt(y.slice(-1, nq + nk, nq + 2 * nk), &x1_32, i, Module::V);
        let heads = |y: &Array, n: usize, w: Option<&Array>| {
            let y = y.reshape(&[1, t, n, hd]);
            let y = match w {
                Some(w) => y.rms_norm(w, EPS),
                None => y,
            };
            y.transpose(&[0, 2, 1, 3])
        };
        let q = heads(&yq, h, b.attn().unwrap().q_norm.as_ref().map(|n| &n.weight)).rope(&cos, &sin, false);
        let k = heads(&yk, hkv, b.attn().unwrap().k_norm.as_ref().map(|n| &n.weight)).rope(&cos, &sin, false);
        let v = heads(&yv, hkv, None);
        let o = Array::attention(&q, &k, &v, 1.0 / (hd as f32).sqrt(), AttnMask::Causal { offset: 0, window: 0 }).transpose(&[0, 2, 1, 3]).reshape(&[1, t, h * hd]);
        let o32 = o.astype(Dtype::F32);
        x = &x + &adapt(o.matmul(&dense_w_only(&b.attn().unwrap().o).t()), &o32, i, Module::O);
        let x2 = x.rms_norm(&b.post_attn_norm.weight, EPS);
        let FeedForward::Dense(mlp) = &b.mlp else { panic!("dense MLP") };
        let Projections::Fused { layer, .. } = &mlp.gate_up else { panic!("stacked") };
        let gu = x2.matmul(&dense_w_only(layer).t());
        let x2_32 = x2.astype(Dtype::F32);
        let g = adapt(gu.slice(-1, 0, f), &x2_32, i, Module::Gate);
        let u = adapt(gu.slice(-1, f, 2 * f), &x2_32, i, Module::Up);
        let sw = Array::swiglu(&g, &u);
        let sw32 = sw.astype(Dtype::F32);
        x = &x + &adapt(sw.matmul(&dense_w_only(&mlp.down).t()), &sw32, i, Module::Down);
    }
    let rows: Vec<u32> = (1..tokens.len()).filter(|&i| mask[i]).map(|i| (i - 1) as u32).collect();
    let ids: Vec<u32> = (1..tokens.len()).filter(|&i| mask[i]).map(|i| tokens[i]).collect();
    let n = rows.len();
    let xr = x.reshape(&[t, d]).take_rows(&Array::from_indices(&rows, &[n], dev)?);
    let logits = xr.rms_norm(&m.norm.weight, EPS).matmul(&emb.t()).astype(Dtype::F32);
    let lp = logits.try_log_softmax(-1)?.try_take_along_last(&Array::from_indices(&ids, &[n], dev)?)?;
    Ok(&lp.try_neg()?.sum(-1) / &s(n as f32))
}

#[test]
fn dropout_matches_hand_graph_mutants_and_finite_differences() {
    let mask = lora::completion_mask(3, TOKENS.len());
    let mut per_dev = vec![];
    for dev in [Device::Gpu, Device::Cpu] {
        let mut m = build(Kind::DenseF32, dev);
        let base_loss = bits(&lora::loss(&m, &TOKENS, &mask).unwrap());
        let cfg = LoraConfig { dropout: 0.3, seed: 17, ..all_modules() };
        m.adapter = Some(LoraAdapter::new(&m, cfg).unwrap());
        // B = 0 identity holds even with active dropout
        assert_eq!(bits(&lora::loss_with_dropout(&m, &TOKENS, &mask, 2, 1).unwrap()), base_loss, "{dev:?}: B = 0 dropout changed loss");
        randomise_b(&mut m, 9, 0.1);
        let params = m.adapter.as_ref().unwrap().params();
        let (l, g) = value_and_grad(|_| lora::loss_with_dropout(&m, &TOKENS, &mask, 2, 1), &params).unwrap();
        let (lh, gh) = value_and_grad(|_| hand_dropout_loss(&m, &TOKENS, &mask, 2, 1, DropMutant::Exact), &params).unwrap();
        let lb = bits(&l);
        let gb: Vec<Vec<u32>> = g.iter().map(bits).collect();
        assert_eq!(lb, bits(&lh), "{dev:?}: dropout loss != hand graph");
        assert_eq!(gb, gh.iter().map(bits).collect::<Vec<_>>(), "{dev:?}: dropout grads != hand graph");
        // Inference loss (no dropout) differs once B != 0
        let nodrop = bits(&lora::loss(&m, &TOKENS, &mask).unwrap());
        assert_ne!(nodrop, lb, "{dev:?}: dropout had no effect");
        // Sentinel-collision regression: (u32::MAX, u32::MAX) still activates dropout
        let max_step = bits(&lora::loss_with_dropout(&m, &TOKENS, &mask, u32::MAX, u32::MAX).unwrap());
        assert_ne!(max_step, nodrop, "{dev:?}: (u32::MAX, u32::MAX) silently disabled dropout");
        assert_eq!(max_step, bits(&hand_dropout_loss(&m, &TOKENS, &mask, u32::MAX, u32::MAX, DropMutant::Exact).unwrap()));
        // Every mutant must change bits
        for mut_ in [DropMutant::NoScale, DropMutant::WrongStep, DropMutant::InvertedMask, DropMutant::WrongSeed] {
            let (lm, gm) = value_and_grad(|_| hand_dropout_loss(&m, &TOKENS, &mask, 2, 1, mut_), &params).unwrap();
            assert!(bits(&lm) != lb || gm.iter().map(bits).collect::<Vec<_>>() != gb, "{dev:?}: mutant {mut_:?} not caught");
        }
        per_dev.push((lb, gb));
    }
    assert_eq!(per_dev[0], per_dev[1], "GPU != CPU on dropout loss & grads");

    // T3 central finite differences on a sample of parameters with dropout active (fixed step/mb mask)
    let dev = Device::Gpu;
    let mut m = build(Kind::DenseF32, dev);
    m.adapter = Some(LoraAdapter::new(&m, LoraConfig { dropout: 0.3, seed: 17, ..all_modules() }).unwrap());
    randomise_b(&mut m, 9, 0.1);
    let params = m.adapter.as_ref().unwrap().params();
    let host: Vec<Vec<f32>> = params.iter().map(|p| p.to_vec().unwrap()).collect();
    let gv: Vec<Vec<f32>> = value_and_grad(|_| lora::loss_with_dropout(&m, &TOKENS, &mask, 2, 1), &params).unwrap().1.iter().map(|x| x.to_vec().unwrap()).collect();
    let hstep = 1e-2f32;
    for p in [0, 1, 8, 9, params.len() - 2, params.len() - 1] {
        for e in [0, host[p].len() / 2, host[p].len() - 1] {
            let mut eval_at = |delta: f32| {
                let mut ps = params.clone();
                let mut v = host[p].clone();
                v[e] += delta;
                ps[p] = Array::from_slice(&v, params[p].shape(), dev).unwrap();
                m.adapter.as_mut().unwrap().set_params(ps).unwrap();
                lora::loss_with_dropout(&m, &TOKENS, &mask, 2, 1).unwrap().to_vec().unwrap()[0]
            };
            let fd = (eval_at(hstep) - eval_at(-hstep)) / (2.0 * hstep);
            let ad = gv[p][e];
            assert!((ad - fd).abs() <= 2e-2 * (1.0 + fd.abs()), "param {p}[{e}]: ad {ad} vs fd {fd}");
        }
    }
}

#[test]
fn dropout_training_is_bit_identical_gpu_cpu_rerun_and_isolated_on_error() {
    let seq = |start: u32, len: usize| -> Vec<u32> { (0..len).scan(start, |x, _| Some(std::mem::replace(x, (5 * *x + 3) % V as u32))).collect() };
    let data = [(seq(7, 13), 4), (seq(30, 9), 3)];
    let cfg = LoraConfig { dropout: 0.2, seed: 23, ..LoraConfig::all_linear() };
    for k in [Kind::DenseBf16, Kind::Mlx4] {
        let run = |dev: Device, inject_err: bool| {
            let mut m = build(k, dev);
            m.adapter = Some(LoraAdapter::new(&m, cfg.clone()).unwrap());
            let mut tr = LoraTrainer::new(&m, 1e-2, 0.0).unwrap();
            let (mut ls, mut ns) = (vec![], vec![]);
            for s in 0..8 {
                if inject_err && s == 3 {
                    // Failed step must not advance dropout_step or leave dropout active
                    let bad = tr.step(&mut m, &[V as u32, 1, 2], &[false, true, true]);
                    assert!(bad.is_err());
                }
                let (toks, p) = &data[s % 2];
                let st = tr.step(&mut m, toks, &lora::completion_mask(*p, toks.len())).unwrap();
                ls.push(st.loss.to_bits());
                ns.push(st.grad_norm.to_bits());
            }
            // Accumulate two micro-batches with dropout (mb 0 and mb 1 get distinct masks)
            let b0 = lora::Batch::single(&data[0].0, &lora::completion_mask(data[0].1, data[0].0.len())).unwrap();
            let b1 = lora::Batch::single(&data[1].0, &lora::completion_mask(data[1].1, data[1].0.len())).unwrap();
            let st = tr.step_accum(&mut m, &[b0, b1]).unwrap();
            ls.push(st.loss.to_bits());
            ns.push(st.grad_norm.to_bits());
            // Inference after training has dropout turned off: matches a dropout=0 clone of the weights
            let inf = logits(&m, &TOKENS);
            let mut m_nodrop = build(k, dev);
            m_nodrop.adapter = Some(LoraAdapter::new(&m_nodrop, LoraConfig { dropout: 0.0, ..cfg.clone() }).unwrap());
            m_nodrop.adapter.as_mut().unwrap().set_params(m.adapter.as_ref().unwrap().params()).unwrap();
            assert_eq!(inf, logits(&m_nodrop, &TOKENS), "{k:?} {dev:?}: dropout leaked into inference");
            // Cloned adapter has independent dropout slot
            let cloned = m.adapter.as_ref().unwrap().clone();
            let mut m_clone = build(k, dev);
            m_clone.adapter = Some(cloned);
            assert_eq!(logits(&m_clone, &TOKENS), inf);
            (ls, ns, m.adapter.as_ref().unwrap().params().iter().map(bits).collect::<Vec<_>>(), inf)
        };
        let g = run(Device::Gpu, false);
        let g_err = run(Device::Gpu, true);
        let c = run(Device::Cpu, false);
        assert_eq!(g, g_err, "{k:?}: failed step changed dropout_step or leaked state");
        assert_eq!(g, c, "{k:?}: GPU != CPU with dropout");
    }
}

#[test]
fn dropout_padded_batch_discard_and_negative_zero() {
    let seq = |start: u32, len: usize| -> Vec<u32> { (0..len).scan(start, |x, _| Some(std::mem::replace(x, (5 * *x + 3) % V as u32))).collect() };
    // Multi-sequence variable-length padded batch (B = 3) with dropout: GPU == CPU == rerun
    let seqs = vec![(seq(3, 12), lora::completion_mask(4, 12)), (seq(19, 6), lora::completion_mask(2, 6)), (seq(41, 9), lora::completion_mask(3, 9))];
    let batch = lora::Batch::new(seqs.clone(), 0).unwrap();
    let cfg = LoraConfig { dropout: 0.25, seed: 29, ..LoraConfig::all_linear() };
    let mut batch_res = vec![];
    for dev in [Device::Gpu, Device::Cpu] {
        let mut m = build(Kind::DenseBf16, dev);
        m.adapter = Some(LoraAdapter::new(&m, cfg.clone()).unwrap());
        let mut tr = LoraTrainer::new(&m, 1e-2, 0.0).unwrap();
        let st1 = tr.step_batch(&mut m, &batch).unwrap();
        let st2 = tr.step_batch(&mut m, &batch).unwrap();
        batch_res.push((st1.loss.to_bits(), st2.loss.to_bits(), st2.grad_norm.to_bits(), m.adapter.as_ref().unwrap().params().iter().map(bits).collect::<Vec<_>>()));
    }
    assert_eq!(batch_res[0], batch_res[1], "B=3 padded batch with dropout: GPU != CPU");

    // accumulate -> discard -> accumulate -> apply equals clean step_accum (mb and step reset cleanly)
    let b0 = lora::Batch::new(seqs[..2].to_vec(), 0).unwrap();
    let b1 = lora::Batch::new(seqs[2..].to_vec(), 0).unwrap();
    let run_accum = |with_discard: bool| {
        let mut m = build(Kind::DenseBf16, Device::Gpu);
        m.adapter = Some(LoraAdapter::new(&m, cfg.clone()).unwrap());
        let mut tr = LoraTrainer::new(&m, 1e-2, 0.0).unwrap();
        if with_discard {
            tr.accumulate(&m, &b0).unwrap();
            tr.discard();
        }
        let st = tr.step_accum(&mut m, &[b0.clone(), b1.clone()]).unwrap();
        (st.loss.to_bits(), st.grad_norm.to_bits(), m.adapter.as_ref().unwrap().params().iter().map(bits).collect::<Vec<_>>())
    };
    assert_eq!(run_accum(true), run_accum(false), "discard() shifted dropout_step or micro-batch index");

    // Active dropout preserves -0 with B = 0 on a bf16 layer while actually applying dropout
    // (verified by running inside `with_active_dropout` and confirming B != 0 output changes!)
    let mut m = build(Kind::DenseBf16, Device::Gpu);
    let base_zero = Array::from_slice(&[-0.0f32; 128], &[1, 1, 128], Device::Gpu).unwrap().astype(Dtype::BF16);
    assert_eq!(bits(&base_zero)[0], 0x8000);
    m.adapter = Some(LoraAdapter::new(&m, cfg).unwrap());
    let ad = m.adapter.as_ref().unwrap();
    let l0 = ad.get(0, Module::Q).unwrap();
    let x32 = Array::from_slice(&[0.25f32; 64], &[1, 1, 64], Device::Gpu).unwrap();
    let out_active_b0 = ad.with_active_dropout(0, 0, || l0.apply(&x32, &base_zero)).unwrap();
    assert_eq!(bits(&out_active_b0)[0], 0x8000, "active dropout with B=0 lost -0");
    // Prove dropout was genuinely active during the guard by moving B != 0
    randomise_b(&mut m, 99, 0.2);
    let ad = m.adapter.as_ref().unwrap();
    let l0 = ad.get(0, Module::Q).unwrap();
    let out_no_drop = l0.apply(&x32, &base_zero).unwrap();
    let out_with_drop = ad.with_active_dropout(0, 0, || l0.apply(&x32, &base_zero)).unwrap();
    assert_ne!(bits(&out_with_drop), bits(&out_no_drop), "dropout was not actually active inside guard");

    // Mutating adapter.config.dropout after construction takes effect immediately (and invalid
    // values fail closed instead of silently using stale cached DropoutState)
    let mask = lora::completion_mask(3, TOKENS.len());
    let mut m_mut = build(Kind::DenseBf16, Device::Gpu);
    m_mut.adapter = Some(LoraAdapter::new(&m_mut, LoraConfig { dropout: 0.0, seed: 11, ..LoraConfig::default() }).unwrap());
    randomise_b(&mut m_mut, 4, 0.05);
    let l_zero = bits(&lora::loss_with_dropout(&m_mut, &TOKENS, &mask, 0, 0).unwrap());
    m_mut.adapter.as_mut().unwrap().config.dropout = 0.4;
    let l_live = bits(&lora::loss_with_dropout(&m_mut, &TOKENS, &mask, 0, 0).unwrap());
    assert_ne!(l_live, l_zero, "mutating adapter.config.dropout had no effect");
    m_mut.adapter.as_mut().unwrap().config.dropout = 1.5;
    assert!(matches!(lora::loss_with_dropout(&m_mut, &TOKENS, &mask, 0, 0), Err(Error::InvalidArgument(_))));
}
