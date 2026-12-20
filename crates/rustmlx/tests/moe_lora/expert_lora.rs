use super::*;

#[test]
fn moe_expert_lora_identity_negative_zero_and_refusals() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());

    // 1. B = 0 on all_linear (attention + packed experts) leaves logits bit-identical on GPU & CPU
    for dt in [Dtype::BF16, Dtype::F32] {
        let dir = model_dir(dt);
        let mut per_dev = vec![];
        for dev in [Device::Gpu, Device::Cpu] {
            let mut m = LlamaModel::load(&dir, dev).unwrap();
            let base = logits(&m);
            let cfg = LoraConfig::all_linear();
            let ad = LoraAdapter::new(&m, cfg).unwrap();
            for mo in [Module::Gate, Module::Up, Module::Down] {
                let l = ad.get(0, mo).expect("expert adapter missing");
                assert_eq!(l.num_experts(), Some(E));
                assert_eq!(l.rank(), 8);
            }
            m.adapter = Some(ad);
            assert_eq!(logits(&m), base, "{dt:?} {dev:?}: all-linear B=0 changed MoE logits");
            per_dev.push(base);
        }
        assert_eq!(per_dev[0], per_dev[1], "{dt:?}: GPU != CPU");
    }

    // 2. -0 preservation through LoraLayer::apply_gathered when B = +0 (plus naive `+` mutant)
    for dev in [Device::Gpu, Device::Cpu] {
        let base = Array::from_slice(&[-0.0f32, 0.0, -0.0, 1.5, -0.0, -2.0, 0.0, -0.0], &[2, 2, 2], dev).unwrap().astype(Dtype::BF16);
        let x32 = Array::from_slice(&[1.0f32, -2.0, 3.0, 4.0, -5.0, 6.0, 7.0, -8.0, 1.0, 2.0, -3.0, 4.0], &[2, 2, 3], dev).unwrap();
        let idx = Array::from_indices(&[0u32, 1, 2, 0], &[2, 2], dev).unwrap();
        let a = Array::from_slice(&[0.25f32; 3 * 2 * 3], &[3, 2, 3], dev).unwrap();
        let b = Array::from_slice(&[0.0f32; 3 * 2 * 2], &[3, 2, 2], dev).unwrap();
        let layer = LoraLayer::new(a.clone(), b.clone(), 2.0);
        let out = layer.apply_gathered(&x32, &idx, &base).unwrap();
        assert_eq!(bits(&out), bits(&base), "{dev:?}: apply_gathered broke -0 preservation");
        // Mutant: naive `base + ((x @ A) @ B) * s` flips -0 to +0!
        let naive = (&base.astype(Dtype::F32) + &(&x32.try_gather_matmul(&idx, &a).unwrap().try_gather_matmul(&idx, &b).unwrap() * &Array::scalar(2.0, dev).unwrap())).astype(Dtype::BF16);
        assert_ne!(bits(&naive), bits(&base), "naive + mutant did not break -0");
    }

    // 3. Refusals: router gate and shared_expert_gate always refused; shared_expert refused when absent
    let m = LlamaModel::load(model_dir(Dtype::F32), Device::Cpu).unwrap();
    for bad in ["shared_expert_gate", "mlp.gate", "gate"] {
        let cfg = LoraConfig { target_modules: rustmlx::lora::Targets::Modules(vec![bad.into()]), ..LoraConfig::default() };
        assert!(matches!(LoraAdapter::new(&m, cfg), Err(Error::Unsupported(_))), "{bad} should be refused");
    }
    let no_shared_dir = write(
        &synth(Spec { quant_experts: true, quant_attn: false, shared: false, norm_topk: true, experts: E, k: KSEL, dtype: Dtype::F32 }, 42),
        "lora-no-shared",
    );
    let m_no_shared = LlamaModel::load(no_shared_dir, Device::Cpu).unwrap();
    let cfg_sh = LoraConfig { target_modules: LoraConfig::parse_targets("shared-expert").unwrap(), ..LoraConfig::default() };
    assert!(matches!(LoraAdapter::new(&m_no_shared, cfg_sh), Err(Error::Unsupported(_))), "shared-expert on non-shared MoE must be refused");
}

#[test]
fn moe_expert_lora_training_dropout_peft_and_gguf_bit_exact() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mask = lora::completion_mask(4, SEQ.len());
    let batch = lora::Batch::new(
        vec![
            (SEQ.to_vec(), lora::completion_mask(4, SEQ.len())),
            (SEQ[..10].to_vec(), lora::completion_mask(3, 10)),
        ],
        0,
    )
    .unwrap();
    let mb2 = lora::Batch::single(&SEQ[2..14], &lora::completion_mask(3, 12)).unwrap();

    // 1. Multi-step training with attention + packed experts + dropout + rank_pattern + norms
    //    on MLX 4-bit quantised MoE (BF16) and dense MoE (F32): GPU == CPU == rerun bit-exact!
    for (dt, quant_ex) in [(Dtype::BF16, true), (Dtype::F32, false)] {
        let spec = Spec { quant_experts: quant_ex, quant_attn: false, shared: true, norm_topk: true, experts: E, k: KSEL, dtype: dt };
        let dir = write(&synth(spec, 55 + quant_ex as u64), &format!("expert-lora-{dt:?}-{quant_ex}"));
        let run = |dev: Device| {
            let mut m = LlamaModel::load(&dir, dev).unwrap();
            let frozen_experts: Vec<Vec<u32>> = m.layers.iter().flat_map(|b| match &b.mlp {
                rustmlx::nn::FeedForward::Moe(moe) => moe.gate.arrays().into_iter().chain(moe.up.arrays()).chain(moe.down.arrays()).collect::<Vec<_>>(),
                _ => vec![],
            }).map(|a| bits(&a)).collect();
            let cfg = LoraConfig {
                r: 4,
                alpha: 8.0,
                dropout: 0.1,
                rank_pattern: vec![("switch_mlp.down_proj".into(), 2)],
                seed: 13,
                ..LoraConfig::all_linear()
            }
            .with_norms();
            m.adapter = Some(LoraAdapter::new(&m, cfg).unwrap());
            let before_p: Vec<Vec<u32>> = m.adapter.as_ref().unwrap().params().iter().map(bits).collect();
            let mut tr = LoraTrainer::new(&m, 2e-2, 0.01).unwrap();
            let s1 = tr.step(&mut m, &SEQ, &mask).unwrap();
            let s2 = tr.step_batch(&mut m, &batch).unwrap();
            let s3 = tr.step_accum(&mut m, &[batch.clone(), mb2.clone()]).unwrap();
            let after_p: Vec<Vec<u32>> = m.adapter.as_ref().unwrap().params().iter().map(bits).collect();
            // Frozen base experts stayed bit-identical; expert LoRA weights moved!
            let cur_experts: Vec<Vec<u32>> = m.layers.iter().flat_map(|b| match &b.mlp {
                rustmlx::nn::FeedForward::Moe(moe) => moe.gate.arrays().into_iter().chain(moe.up.arrays()).chain(moe.down.arrays()).collect::<Vec<_>>(),
                _ => vec![],
            }).map(|a| bits(&a)).collect();
            assert_eq!(cur_experts, frozen_experts, "frozen base experts changed");
            assert_ne!(after_p, before_p, "adapter params did not move");
            // Check expert down_proj has rank 2 and moved
            let dl = m.adapter.as_ref().unwrap().get(0, Module::Down).unwrap();
            assert_eq!(dl.a.shape(), &[E, 2, I]);
            assert_eq!(dl.b.shape(), &[E, D, 2]);
            assert!(bits(&dl.b).iter().any(|&x| x != 0), "expert down_proj B stayed zero");
            ([s1, s2, s3].map(|s| (s.loss.to_bits(), s.grad_norm.to_bits(), s.targets)), after_p, logits(&m), m)
        };
        let (st_g1, p_g1, log_g1, m_gpu) = run(Device::Gpu);
        let (st_g2, p_g2, log_g2, _) = run(Device::Gpu);
        let (st_c, p_c, log_c, _) = run(Device::Cpu);
        assert_eq!((&st_g1, &p_g1, &log_g1), (&st_g2, &p_g2, &log_g2), "{dt:?}: GPU rerun diverged");
        assert_eq!((&st_g1, &p_g1, &log_g1), (&st_c, &p_c, &log_c), "{dt:?}: GPU != CPU");

        // PEFT save / load_into round-trip: verify exact switch_mlp tensor names & 3-D shapes
        let ad_dir = TmpDir::named(&format!("rustmlx-moe-ad-{dt:?}-{quant_ex}-{}", std::process::id()));
        m_gpu.adapter.as_ref().unwrap().save(&ad_dir).unwrap();
        let st = safetensors::SafeTensors::open(ad_dir.join("adapter_model.safetensors"), Device::Cpu).unwrap();
        let names: Vec<String> = st.names().map(str::to_string).collect();
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            let na = format!("base_model.model.model.layers.0.mlp.switch_mlp.{proj}.lora_A.weight");
            let nb = format!("base_model.model.model.layers.0.mlp.switch_mlp.{proj}.lora_B.weight");
            assert!(names.contains(&na), "missing {na}");
            assert!(names.contains(&nb), "missing {nb}");
            assert_eq!(st.get(&na).unwrap().ndim(), 3);
            assert_eq!(st.get(&nb).unwrap().ndim(), 3);
        }
        let mut resumed = vec![];
        for dev in [Device::Gpu, Device::Cpu] {
            let mut m2 = LlamaModel::load(&dir, dev).unwrap();
            LoraAdapter::load_into(&ad_dir, &mut m2).unwrap();
            assert_eq!(logits(&m2), log_g1, "{dt:?} {dev:?}: reloaded MoE expert adapter logits differ");
            let mut tr2 = LoraTrainer::new(&m2, 1e-2, 0.0).unwrap();
            let s = tr2.step(&mut m2, &SEQ, &mask).unwrap();
            resumed.push((s.loss.to_bits(), s.grad_norm.to_bits(), logits(&m2)));
        }
        assert_eq!(resumed[0], resumed[1], "{dt:?}: resumed MoE expert training GPU != CPU");

        // Fail-closed: replacing switch_mlp tensor name with dense mlp.gate_proj fails with Format
        let bad_dir = TmpDir::named(&format!("rustmlx-moe-ad-bad-{dt:?}-{quant_ex}-{}", std::process::id()));
        std::fs::create_dir_all(&bad_dir).unwrap();
        std::fs::copy(ad_dir.join("adapter_config.json"), bad_dir.join("adapter_config.json")).unwrap();
        let bad_ts: Vec<(String, Array)> = st
            .names()
            .map(|n| {
                let renamed = n.replace("mlp.switch_mlp.gate_proj", "mlp.gate_proj");
                (renamed, st.get(n).unwrap())
            })
            .collect();
        let refs: Vec<(&str, &Array)> = bad_ts.iter().map(|(n, a)| (n.as_str(), a)).collect();
        safetensors::save(bad_dir.join("adapter_model.safetensors"), &refs, &[]).unwrap();
        let mut mf = LlamaModel::load(&dir, Device::Cpu).unwrap();
        assert!(matches!(LoraAdapter::load_into(&bad_dir, &mut mf), Err(Error::Format(_))));
    }

    // 2. GGUF Q8_0 packed experts + expert LoRA: GPU == CPU bit-exact
    let dir_f32 = write(&Spec { quant_experts: false, quant_attn: false, shared: false, norm_topk: true, experts: E, k: KSEL, dtype: Dtype::F32 }.into_synth(99), "gguf-moe-lora");
    let run_gguf = |dev: Device| {
        let mut m = LlamaModel::load(&dir_f32, dev).unwrap();
        // Replace layer 0's dense experts with Q8_0 GgufWeight packed experts
        let mut r = Rng::new(321);
        let mk_q8 = |rows: usize, cols: usize, r: &mut Rng| -> GgufWeight {
            let mut raw = vec![];
            for _ in 0..E * rows * cols / 32 {
                raw.extend((Dtype::F16.store(r.uniform(1.0 / 512.0, 1.0 / 64.0)) as u16).to_le_bytes());
                raw.extend((0..32).map(|_| (r.next_u32() & 0xff) as u8));
            }
            GgufWeight::from_blocks(&raw, GgufFormat::Q8_0, &[E, rows, cols], dev).unwrap()
        };
        if let rustmlx::nn::FeedForward::Moe(moe) = &mut m.layers[0].mlp {
            moe.gate = rustmlx::moe::Experts::Gguf { w: mk_q8(I, D, &mut r) };
            moe.up = rustmlx::moe::Experts::Gguf { w: mk_q8(I, D, &mut r) };
            moe.down = rustmlx::moe::Experts::Gguf { w: mk_q8(D, I, &mut r) };
        }
        let base = logits(&m);
        let cfg = LoraConfig { r: 2, alpha: 4.0, seed: 5, target_modules: LoraConfig::parse_targets("attn+experts").unwrap(), ..LoraConfig::default() };
        m.adapter = Some(LoraAdapter::new(&m, cfg).unwrap());
        assert_eq!(logits(&m), base, "{dev:?}: GGUF MoE expert LoRA B=0 changed logits");
        let mut tr = LoraTrainer::new(&m, 1e-2, 0.0).unwrap();
        let s1 = tr.step(&mut m, &SEQ, &mask).unwrap();
        let s2 = tr.step(&mut m, &SEQ, &mask).unwrap();
        (s1.loss.to_bits(), s2.loss.to_bits(), s2.grad_norm.to_bits(), logits(&m))
    };
    assert_eq!(run_gguf(Device::Gpu), run_gguf(Device::Cpu), "GGUF MoE expert LoRA: GPU != CPU");
}
