//! Stage 4a (`modules_to_save`: decoder RMSNorms and untied dense `lm_head` trained full-rank
//! with f32 master weights alongside LoRA, docs/FP_CONTRACT_MODULES_TO_SAVE.md).

use super::*;
use rustmlx::lora::SavedKind;

fn dense_w_m(l: &Linear) -> Array {
    match l {
        Linear::Dense { w, .. } => w.clone(),
        _ => panic!("dense model expected"),
    }
}

fn dense_b_m(l: &Linear) -> Option<Array> {
    match l {
        Linear::Dense { bias, .. } => bias.clone(),
        _ => panic!("dense model expected"),
    }
}

fn add_bias_m(y: Array, b: Option<&Array>) -> Array {
    match b {
        Some(b) => &y + b,
        None => y,
    }
}


// ---- identity, parameter order, and fail-closed refusals ------------------------------------

#[test]
fn modules_to_save_identity_and_refusals() {
    // 1. Freshly attaching B = 0 + modules_to_save leaves logits bit-identical on GPU & CPU
    for (kind, with_head) in [(Kind::Qwen2Bf16, true), (Kind::DenseF32, false), (Kind::DenseBf16, false), (Kind::Mlx4, false)] {
        for dev in [Device::Gpu, Device::Cpu] {
            let mut m = build(kind, dev);
            let base = logits(&m, &TOKENS);
            let mut cfg = LoraConfig::for_model(&m.config).with_all_norms(&m);
            if with_head {
                cfg = cfg.with_lm_head();
            }
            let ad = LoraAdapter::new(&m, cfg).unwrap();
            let want_kinds = if kind == Kind::Qwen2Bf16 {
                vec![
                    SavedKind::InputNorm(0),
                    SavedKind::PostAttnNorm(0),
                    SavedKind::InputNorm(1),
                    SavedKind::PostAttnNorm(1),
                    SavedKind::FinalNorm,
                    SavedKind::LmHead,
                ]
            } else {
                vec![
                    SavedKind::InputNorm(0),
                    SavedKind::PostAttnNorm(0),
                    SavedKind::QNorm(0),
                    SavedKind::KNorm(0),
                    SavedKind::InputNorm(1),
                    SavedKind::PostAttnNorm(1),
                    SavedKind::QNorm(1),
                    SavedKind::KNorm(1),
                    SavedKind::FinalNorm,
                ]
            };
            assert_eq!(ad.saved_kinds(), want_kinds, "{kind:?} {dev:?}: wrong saved order");
            m.adapter = Some(ad);
            assert_eq!(logits(&m, &TOKENS), base, "{kind:?} {dev:?}: B=0 + modules_to_save changed logits");
        }
    }

    // 2. Duplicate/synonym entries deduplicate in fixed parameter order
    let m_q2 = build(Kind::Qwen2Bf16, Device::Cpu);
    let dup_cfg = LoraConfig {
        modules_to_save: vec!["lm_head".into(), "model.norm".into(), "norm".into(), "model.layers.1.input_layernorm".into(), "input_layernorm".into()],
        ..LoraConfig::default()
    };
    let ad_dup = LoraAdapter::new(&m_q2, dup_cfg).unwrap();
    assert_eq!(ad_dup.saved_kinds(), vec![SavedKind::InputNorm(0), SavedKind::InputNorm(1), SavedKind::FinalNorm, SavedKind::LmHead]);

    // 3. Refusals: embed_tokens, tied lm_head, unknown module, empty entry
    for bad in ["embed_tokens", "model.embed_tokens", "foo_norm", "self_attn.q_proj", "q_norm"] {
        let cfg = LoraConfig { modules_to_save: vec![bad.into()], ..LoraConfig::default() };
        let err = LoraAdapter::new(&m_q2, cfg).err().expect("should fail");
        assert!(matches!(err, Error::Unsupported(_)), "{bad}: expected Unsupported, got {err:?}");
    }
    let empty_cfg = LoraConfig { modules_to_save: vec!["".into()], ..LoraConfig::default() };
    assert!(matches!(LoraAdapter::new(&m_q2, empty_cfg), Err(Error::InvalidArgument(_))));

    // Tied lm_head on DenseBf16 and Mlx4 refused
    for kind in [Kind::DenseBf16, Kind::Mlx4, Kind::GgufQ8] {
        let m = build(kind, Device::Cpu);
        let cfg = LoraConfig::default().with_lm_head();
        assert!(matches!(LoraAdapter::new(&m, cfg), Err(Error::Unsupported(_))), "{kind:?}: tied lm_head should be refused");
    }

    // Norm modules_to_save on any hybrid model refused (both zero-centred HF and 1+w GGUF/MLX)
    let hyb = hybrid::hbuild_f32(Device::Cpu);
    let hyb_cfg = LoraConfig::default().with_norms();
    assert!(matches!(LoraAdapter::new(&hyb, hyb_cfg.clone()), Err(Error::Unsupported(_))), "zero-centred hybrid norms should be refused");
    let mut hyb_gguf = hybrid::hbuild_f32(Device::Cpu);
    hyb_gguf.config.hybrid.as_mut().unwrap().zero_centred_norms = false;
    assert!(matches!(LoraAdapter::new(&hyb_gguf, hyb_cfg), Err(Error::Unsupported(_))), "1+w GGUF/MLX hybrid norms should also be refused");

    // 4. set_params refuses modules_to_save adapter; detach_from / load_into restore base weights
    let mut m1 = build(Kind::Qwen2Bf16, Device::Gpu);
    let base_logits = logits(&m1, &TOKENS);
    let cfg = LoraConfig::default().with_norms().with_lm_head();
    let mut ad = LoraAdapter::new(&m1, cfg).unwrap();
    let p = ad.params();
    assert!(matches!(ad.set_params(p), Err(Error::InvalidArgument(_))));
    m1.adapter = Some(ad);
    let mut tr = LoraTrainer::new(&m1, 1e-2, 0.0).unwrap();
    tr.step(&mut m1, &TOKENS, &lora::completion_mask(3, TOKENS.len())).unwrap();
    let trained_logits = logits(&m1, &TOKENS);
    assert_ne!(trained_logits, base_logits);

    // detach_from restores original base weights bit-for-bit
    let detached = LoraAdapter::detach_from(&mut m1).unwrap().unwrap();
    assert!(m1.adapter.is_none());
    assert_eq!(logits(&m1, &TOKENS), base_logits, "detach_from did not restore base model logits");

    // Re-install trained adapter, then load_into a plain LoRA adapter (no modules_to_save):
    // must restore base norms/lm_head so logits match fresh model + plain LoRA bit-for-bit!
    let mut m_plain_ref = build(Kind::Qwen2Bf16, Device::Gpu);
    m_plain_ref.adapter = Some(LoraAdapter::new(&m_plain_ref, LoraConfig::default()).unwrap());
    randomise_b(&mut m_plain_ref, 21, 0.05);
    let plain_logits = logits(&m_plain_ref, &TOKENS);
    let plain_dir = files::tmp_dir("plain-restore");
    m_plain_ref.adapter.as_ref().unwrap().save(&plain_dir).unwrap();

    detached.clone().install_into(&mut m1).unwrap();
    assert!(m1.adapter.is_some(), "install_into attaches");
    assert_eq!(logits(&m1, &TOKENS), trained_logits);
    LoraAdapter::load_into(&plain_dir, &mut m1).unwrap();
    assert_eq!(logits(&m1, &TOKENS), plain_logits, "load_into(plain) leaked previous modules_to_save weights");

    // Cloned trained adapter placed onto a fresh model without install_into -> check_model rejects
    let mut m2 = build(Kind::Qwen2Bf16, Device::Gpu);
    let cloned = detached;
    m2.adapter = Some(cloned.clone());
    assert!(matches!(m2.forward(&TOKENS, &mut m2.new_cache(), false), Err(Error::InvalidArgument(_))));
    assert!(matches!(LoraTrainer::new(&m2, 1e-2, 0.0), Err(Error::InvalidArgument(_))));

    // Installing (which replaces the stale attached clone) makes it valid and bit-identical to m1
    cloned.install_into(&mut m2).unwrap();
    assert_eq!(logits(&m2, &TOKENS), trained_logits, "install_into did not reproduce trained logits");
    let saved_dir = files::tmp_dir("m2s-trained-reinstall");
    m2.adapter.as_ref().unwrap().save(&saved_dir).unwrap();

    // A stale clone attached without install_into (installed in m2, not m3) must not lock
    // load_into out: it is dropped without touching m3's base weights
    let mut m3 = build(Kind::Qwen2Bf16, Device::Gpu);
    m3.adapter = Some(m2.adapter.as_ref().unwrap().clone());
    LoraAdapter::load_into(&plain_dir, &mut m3).unwrap();
    assert_eq!(logits(&m3, &TOKENS), plain_logits, "replacing a stale adapter changed base weights");

    // Re-installing an already installed adapter (taken out of model.adapter) keeps the recorded
    // base original
    let mut m4 = build(Kind::Qwen2Bf16, Device::Gpu);
    m2.adapter.as_ref().unwrap().clone().install_into(&mut m4).unwrap();
    let ad4 = m4.adapter.take().unwrap();
    ad4.install_into(&mut m4).unwrap();
    assert_eq!(logits(&m4, &TOKENS), trained_logits);
    LoraAdapter::detach_from(&mut m4).unwrap().unwrap();
    assert_eq!(logits(&m4, &TOKENS), base_logits, "re-install captured trained weights as the original");

    // While model.adapter has installed modules_to_save weights, new modules_to_save adapters
    // refuse (they would capture trained weights as base); plain LoRA stays allowed
    let mut m5 = build(Kind::Qwen2Bf16, Device::Gpu);
    LoraAdapter::load_into(&saved_dir, &mut m5).unwrap();
    assert_eq!(logits(&m5, &TOKENS), trained_logits);
    assert!(matches!(LoraAdapter::new(&m5, LoraConfig::default().with_norms()), Err(Error::InvalidArgument(_))));
    assert!(LoraAdapter::new(&m5, LoraConfig::default()).is_ok());
    // install_into replaces the attached adapter, restoring its base weights first, so a fresh
    // norms adapter (B = 0, masters = base norms) reproduces the base model and detaches to it
    let other = LoraAdapter::new(&build(Kind::Qwen2Bf16, Device::Gpu), LoraConfig::default().with_norms()).unwrap();
    other.install_into(&mut m5).unwrap();
    assert_eq!(logits(&m5, &TOKENS), base_logits, "install_into kept the previous adapter's weights");
    LoraAdapter::detach_from(&mut m5).unwrap().unwrap();
    assert_eq!(logits(&m5, &TOKENS), base_logits, "install_into captured trained weights as the original");
    // An adapter whose saved weights are not installed in a model cannot set them there
    let mut stray = m2.adapter.as_ref().unwrap().clone();
    let p = stray.params();
    assert!(matches!(stray.set_params_into(p, &mut m5), Err(Error::InvalidArgument(_))));
    assert_eq!(logits(&m5, &TOKENS), base_logits, "refused set_params_into changed the model");
    LoraAdapter::load_into(&saved_dir, &mut m5).unwrap();
    // A clone of the attached adapter is installed nowhere, not even in the same model (it shares
    // the installed weight array, but not the installation)
    let mut twin = m5.adapter.as_ref().unwrap().clone();
    assert!(matches!(twin.check_model(&m5), Err(Error::InvalidArgument(_))));
    let p = twin.params();
    assert!(matches!(twin.set_params_into(p, &mut m5), Err(Error::InvalidArgument(_))));
    assert_eq!(logits(&m5, &TOKENS), trained_logits, "refused clone set_params_into changed the model");

    // A failed load_into leaves the previous adapter attached and installed
    let bad_dir = files::tmp_dir("m2s-bad-reinstall");
    std::fs::copy(saved_dir.join("adapter_config.json"), bad_dir.join("adapter_config.json")).unwrap();
    let st = safetensors::SafeTensors::open(saved_dir.join("adapter_model.safetensors"), Device::Cpu).unwrap();
    let kept: Vec<(String, Array)> = st.names().filter(|n| *n != "base_model.model.model.norm.weight").map(|n| (n.to_string(), st.get(n).unwrap())).collect();
    let refs: Vec<(&str, &Array)> = kept.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(bad_dir.join("adapter_model.safetensors"), &refs, &[]).unwrap();
    assert!(LoraAdapter::load_into(&bad_dir, &mut m5).is_err());
    assert!(m5.adapter.is_some());
    assert_eq!(logits(&m5, &TOKENS), trained_logits, "failed load_into changed the model");
    LoraAdapter::detach_from(&mut m5).unwrap().unwrap();
    assert_eq!(logits(&m5, &TOKENS), base_logits);

    // A clone installed over its (dropped) source's trained weights keeps the source's base
    // originals, so detaching it restores the base model
    let mut m6 = build(Kind::Qwen2Bf16, Device::Gpu);
    LoraAdapter::load_into(&saved_dir, &mut m6).unwrap();
    let a = m6.adapter.take().unwrap();
    let b = a.clone();
    drop(a);
    b.install_into(&mut m6).unwrap();
    assert_eq!(logits(&m6, &TOKENS), trained_logits);
    LoraAdapter::detach_from(&mut m6).unwrap().unwrap();
    assert_eq!(logits(&m6, &TOKENS), base_logits, "clone install recorded trained weights as the base");
}

// ---- exact gradient match against explicit Cast(F32 -> dt) master graph & finite differences -

/// Independent forward + loss on `Qwen2Bf16` taking explicit f32 master weights for every saved
/// norm and `lm_head` and casting `R_bf16(master)` inside the graph. Proves `value_and_grad` w.r.t.
/// the model's bf16 weights + exact widening `f32(g_w)` is bit-identical to differentiating through
/// `Cast(F32 -> BF16)`.
fn hand_qwen2_bf16_loss(m: &LlamaModel, tokens: &[u32], mask: &[bool], masters: &[Array]) -> rustmlx::Result<Array> {
    let Dims { d, h, hkv, hd, f } = SMALL;
    let dev = m.device;
    let ad = m.adapter.as_ref().unwrap();
    let t = tokens.len() - 1;
    let emb = dense_w_m(m.embed.linear());
    let s = |v: f32| Array::scalar(v, dev).unwrap();
    let cast = |a: &Array| a.try_astype(Dtype::BF16).unwrap();
    let adapt = |y: Array, x32: &Array, i: usize, mo: Module| -> Array {
        match ad.get(i, mo) {
            None => y,
            Some(l) => {
                let u = x32.matmul(&l.a.t()).matmul(&l.b.try_neg().unwrap().t());
                (&y.astype(Dtype::F32) - &(&u * &s(l.scale))).astype(Dtype::BF16)
            }
        }
    };
    let mut x = emb.take_rows(&Array::from_indices(&tokens[..t], &[t], dev)?).reshape(&[1, t, d]);
    let (cos, sin) = rustmlx::rope_tables(0, t, hd, THETA, 1.0, dev)?;
    for (i, b) in m.layers.iter().enumerate() {
        let in_w = cast(&masters[2 * i]);
        let post_w = cast(&masters[2 * i + 1]);
        let x1 = x.rms_norm(&in_w, EPS);
        let x1_32 = x1.astype(Dtype::F32);
        let Projections::Fused { layer, .. } = &b.attn().unwrap().qkv else { panic!("stacked") };
        let y = add_bias_m(x1.matmul(&dense_w_m(layer).t()), dense_b_m(layer).as_ref());
        let (nq, nk) = (h * hd, hkv * hd);
        let yq = adapt(y.slice(-1, 0, nq), &x1_32, i, Module::Q);
        let yk = adapt(y.slice(-1, nq, nq + nk), &x1_32, i, Module::K);
        let yv = adapt(y.slice(-1, nq + nk, nq + 2 * nk), &x1_32, i, Module::V);
        let q = yq.reshape(&[1, t, h, hd]).transpose(&[0, 2, 1, 3]).rope(&cos, &sin, false);
        let k = yk.reshape(&[1, t, hkv, hd]).transpose(&[0, 2, 1, 3]).rope(&cos, &sin, false);
        let v = yv.reshape(&[1, t, hkv, hd]).transpose(&[0, 2, 1, 3]);
        let o = Array::attention(&q, &k, &v, 1.0 / (hd as f32).sqrt(), AttnMask::Causal { offset: 0, window: 0 });
        let o = o.transpose(&[0, 2, 1, 3]).reshape(&[1, t, h * hd]);
        let o_32 = o.astype(Dtype::F32);
        let yo = adapt(o.matmul(&dense_w_m(&b.attn().unwrap().o).t()), &o_32, i, Module::O);
        x = &x + &yo;
        let x2 = x.rms_norm(&post_w, EPS);
        let x2_32 = x2.astype(Dtype::F32);
        let FeedForward::Dense(mlp) = &b.mlp else { panic!("dense mlp") };
        let Projections::Fused { layer, .. } = &mlp.gate_up else { panic!("stacked") };
        let gu = x2.matmul(&dense_w_m(layer).t());
        let g = adapt(gu.slice(-1, 0, f), &x2_32, i, Module::Gate);
        let u = adapt(gu.slice(-1, f, 2 * f), &x2_32, i, Module::Up);
        let sw = Array::swiglu(&g, &u);
        let sw_32 = sw.astype(Dtype::F32);
        let yd = adapt(sw.matmul(&dense_w_m(&mlp.down).t()), &sw_32, i, Module::Down);
        x = &x + &yd;
    }
    let rows: Vec<u32> = (1..tokens.len()).filter(|&i| mask[i]).map(|i| (i - 1) as u32).collect();
    let ids: Vec<u32> = (1..tokens.len()).filter(|&i| mask[i]).map(|i| tokens[i]).collect();
    let n = rows.len();
    let xr = x.reshape(&[t, d]).take_rows(&Array::from_indices(&rows, &[n], dev)?);
    let final_w = cast(&masters[2 * L]);
    let head_w = cast(&masters[2 * L + 1]);
    let logits = xr.rms_norm(&final_w, EPS).matmul(&head_w.t()).astype(Dtype::F32);
    let lp = logits.try_log_softmax(-1)?.try_take_along_last(&Array::from_indices(&ids, &[n], dev)?)?;
    Ok(&lp.try_neg()?.sum(-1) / &s(n as f32))
}

#[test]
fn modules_to_save_gradients_match_cast_master_graph_and_fd() {
    let mask = lora::completion_mask(3, TOKENS.len());
    let mut per_dev = vec![];
    for dev in [Device::Gpu, Device::Cpu] {
        let mut m = build(Kind::Qwen2Bf16, dev);
        let cfg = LoraConfig { r: 2, alpha: 4.0, seed: 5, ..LoraConfig::all_linear() }.with_all_norms(&m).with_lm_head();
        let ad = LoraAdapter::new(&m, cfg).unwrap();
        let saved = ad.saved_kinds();
        m.adapter = Some(ad);
        // Move B slightly so LoRA + saved gradients are both live
        let mut tr = LoraTrainer::new(&m, 1e-2, 0.0).unwrap();
        tr.step(&mut m, &TOKENS, &mask).unwrap();

        // 1. Hand graph with explicit Cast(F32 -> BF16) master leaves
        let all_masters = m.adapter.as_ref().unwrap().params();
        let n_saved = saved.len();
        let n_lora = all_masters.len() - n_saved;
        let saved_masters = all_masters[n_lora..].to_vec();
        let (l_hand, g_hand) = value_and_grad(|_| hand_qwen2_bf16_loss(&m, &TOKENS, &mask, &saved_masters), &all_masters).unwrap();

        // 2. Trainer's exact path: differentiate w.r.t. model's bf16 weights + exact widen to f32
        let mut leaves = all_masters[..n_lora].to_vec();
        for &k in &saved {
            leaves.push(k.model_weight(&m).unwrap().clone());
        }
        let (l_got, mut g_got) = value_and_grad(|_| lora::loss(&m, &TOKENS, &mask), &leaves).unwrap();
        for g in &mut g_got[n_lora..] {
            *g = g.astype(Dtype::F32);
        }

        assert_eq!(bits(&l_got), bits(&l_hand), "{dev:?}: loss != Cast-master hand graph");
        for (i, (a, b)) in g_got.iter().zip(&g_hand).enumerate() {
            assert_eq!(bits(a), bits(b), "{dev:?}: grad[{i}] != Cast-master hand graph");
        }
        let mut snap = vec![bits(&l_got)];
        snap.extend(g_got.iter().map(bits));
        per_dev.push(snap);
    }
    assert_eq!(per_dev[0], per_dev[1], "modules_to_save grads: GPU != CPU");

    // 3. T3 central finite differences on DenseF32 (including q_norm and k_norm)
    let mut mf = build(Kind::DenseF32, Device::Gpu);
    let cfg_f = LoraConfig { r: 2, alpha: 4.0, seed: 3, ..LoraConfig::default() }.with_all_norms(&mf);
    let ad_f = LoraAdapter::new(&mf, cfg_f).unwrap();
    let saved_f = ad_f.saved_kinds();
    mf.adapter = Some(ad_f);
    let mut tr_f = LoraTrainer::new(&mf, 1e-2, 0.0).unwrap();
    tr_f.step(&mut mf, &TOKENS, &mask).unwrap();

    let all_p = mf.adapter.as_ref().unwrap().params();
    let n_lora = all_p.len() - saved_f.len();
    let mut leaves = all_p[..n_lora].to_vec();
    for &k in &saved_f {
        leaves.push(k.model_weight(&mf).unwrap().clone());
    }
    let (_, grads_f) = value_and_grad(|_| lora::loss(&mf, &TOKENS, &mask), &leaves).unwrap();
    let h = 1e-3f32;
    let base_params = mf.adapter.as_ref().unwrap().params();
    for (si, &k) in saved_f.iter().enumerate() {
        let g = grads_f[n_lora + si].to_vec().unwrap();
        let w0 = base_params[n_lora + si].to_vec().unwrap();
        let idx = (si * 7) % w0.len();
        let mut eval_at = |delta: f32| -> f32 {
            let mut p = base_params.clone();
            let mut w = w0.clone();
            w[idx] += delta;
            p[n_lora + si] = Array::from_slice(&w, base_params[n_lora + si].shape(), Device::Gpu).unwrap();
            let mut ad = mf.adapter.take().unwrap();
            ad.set_params_into(p, &mut mf).unwrap();
            mf.adapter = Some(ad);
            lora::loss(&mf, &TOKENS, &mask).unwrap().to_vec().unwrap()[0]
        };
        let fd = (eval_at(h) - eval_at(-h)) / (2.0 * h);
        let analytic = g[idx];
        let diff = (fd - analytic).abs();
        let tol = 5e-3 * analytic.abs().max(1.0);
        assert!(diff <= tol, "{k:?}[{idx}]: analytic {analytic} vs fd {fd} (diff {diff} > {tol})");
    }
}

mod io_and_training;
