use super::*;


/// Batched LoRA training on MoE models: each sequence's hidden states in a right-padded batch
/// equal its single-sequence forward bit for bit (routing is per row), and batched steps are
/// identical on GPU and CPU.
#[test]
fn batched_forward_and_training_on_moe() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let seqs: [&[u32]; 3] = [&SEQ, &SEQ[..9], &SEQ[3..14]];
    let mut per_dev = vec![];
    for dev in [Device::Gpu, Device::Cpu] {
        let mut m = LlamaModel::load(model_dir(Dtype::F32), dev).unwrap();
        m.adapter = Some(LoraAdapter::new(&m, LoraConfig { seed: 3, ..LoraConfig::default() }).unwrap());
        // batched == single, per real row
        let w = seqs.iter().map(|s| s.len()).max().unwrap();
        let mut toks = vec![];
        for s in &seqs {
            toks.extend_from_slice(s);
            toks.extend(std::iter::repeat_n(0u32, w - s.len()));
        }
        let hb = bits(&m.hidden_states_batch(&toks, seqs.len()).unwrap());
        let d = hb.len() / (seqs.len() * w);
        for (i, s) in seqs.iter().enumerate() {
            let hs = bits(&m.hidden_states(s).unwrap());
            assert_eq!(&hb[i * w * d..(i * w + s.len()) * d], &hs[..], "{dev:?}: sequence {i} differs in the batch");
        }
        // batched training steps
        let batch = lora::Batch::new(seqs.iter().map(|s| (s.to_vec(), lora::completion_mask(2, s.len()))).collect(), 0).unwrap();
        let mut tr = LoraTrainer::new(&m, 5e-3, 0.0).unwrap();
        let stats: Vec<(u32, u32)> = (0..5).map(|_| tr.step_batch(&mut m, &batch).unwrap()).map(|s| (s.loss.to_bits(), s.grad_norm.to_bits())).collect();
        per_dev.push((stats, m.adapter.as_ref().unwrap().params().iter().map(bits).collect::<Vec<_>>()));
    }
    assert_eq!(per_dev[0], per_dev[1], "batched MoE LoRA: GPU != CPU");
}

#[test]
fn shared_expert_lora_training_peft_aliases_and_merge_bit_exact() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mask = lora::completion_mask(4, SEQ.len());
    let dense_dir = write(
        &synth(Spec { quant_experts: false, quant_attn: false, shared: true, norm_topk: true, experts: E, k: KSEL, dtype: Dtype::F32 }, 88),
        "lora-shared-dense-f32",
    );

    // 1. Train attn+shared-expert on GPU & CPU: B=0 identity, 2-D dense shapes, loss decrease, 0-ULP GPU == CPU
    let mut trained_gpu = None;
    let mut run_bits = vec![];
    for dev in [Device::Gpu, Device::Cpu] {
        let mut m = LlamaModel::load(&dense_dir, dev).unwrap();
        let base = logits(&m);
        let cfg = LoraConfig {
            r: 4,
            alpha: 8.0,
            seed: 19,
            target_modules: LoraConfig::parse_targets("attn+shared-expert").unwrap(),
            ..LoraConfig::default()
        };
        let ad = LoraAdapter::new(&m, cfg).unwrap();
        for sm in Module::SHARED_EXPERT {
            let l = ad.get(0, sm).expect("shared_expert adapter missing");
            assert_eq!(l.num_experts(), None, "shared_expert must be 2-D dense LoRA");
            assert_eq!(l.rank(), 4);
        }
        assert!(ad.get(0, Module::Gate).is_none(), "routed experts must stay unadapted under attn+shared-expert");
        m.adapter = Some(ad);
        assert_eq!(logits(&m), base, "{dev:?}: B=0 changed shared_expert MoE logits");

        let mut tr = LoraTrainer::new(&m, 1e-2, 0.0).unwrap();
        let mut losses = vec![];
        for _ in 0..5 {
            losses.push(tr.step(&mut m, &SEQ, &mask).unwrap().loss);
        }
        assert!(losses[4] < losses[0], "{dev:?}: loss did not decrease: {} -> {}", losses[0], losses[4]);
        let after = logits(&m);
        assert_ne!(after, base);
        let pbits: Vec<Vec<u32>> = m.adapter.as_ref().unwrap().params().iter().map(bits).collect();
        run_bits.push((losses.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), after, pbits));
        if dev == Device::Gpu {
            trained_gpu = Some(m);
        }
    }
    assert_eq!(run_bits[0], run_bits[1], "shared_expert LoRA: GPU != CPU");

    // 2. PEFT save / load round-trip + Llama 4 (`feed_forward.shared_expert.*`) and plural (`mlp.shared_experts.*`) aliases
    let mut m_gpu = trained_gpu.unwrap();
    let adapted_logits = logits(&m_gpu);
    let ad_dir = TmpDir::named(&format!("rustmlx-shared-exp-ad-{}", std::process::id()));
    m_gpu.adapter.as_ref().unwrap().save_peft(&ad_dir).unwrap();

    let mut m_reload = LlamaModel::load(&dense_dir, Device::Gpu).unwrap();
    m_reload.adapter = Some(LoraAdapter::load(&ad_dir, &m_reload).unwrap());
    assert_eq!(logits(&m_reload), adapted_logits, "save_peft -> load changed shared_expert logits");

    for alias in ["feed_forward.shared_expert.gate_proj", "mlp.shared_experts.up_proj", "model.layers.0.feed_forward.shared_expert.down_proj"] {
        let alias_cfg = LoraConfig { target_modules: lora::Targets::Modules(vec![alias.into()]), ..LoraConfig::default() };
        let alias_ad = LoraAdapter::new(&m_reload, alias_cfg).unwrap();
        assert!(
            Module::SHARED_EXPERT.iter().any(|&sm| alias_ad.get(0, sm).is_some()),
            "alias {alias} did not target shared_expert"
        );
    }

    // 3. merge_into + save_merged_checkpoint: 0-ULP GPU == CPU == reloaded HF checkpoint, and
    // within f32 associativity (< 1e-4) of unmerged adapted forward (docs/FP_CONTRACT_LORA_MERGE.md)
    let adapted_f32 = m_gpu.forward(&SEQ, &mut m_gpu.new_cache(), false).unwrap().to_vec().unwrap();
    let ad = LoraAdapter::detach_from(&mut m_gpu).unwrap().unwrap();
    let mut m_cpu_merge = LlamaModel::load(&dense_dir, Device::Cpu).unwrap();
    let ad_cpu = LoraAdapter::load(&ad_dir, &m_cpu_merge).unwrap();
    ad_cpu.merge_into(&mut m_cpu_merge, None).unwrap();

    let merged_dir = TmpDir::named(&format!("rustmlx-shared-exp-merged-{}", std::process::id()));
    lora::save_merged_checkpoint(&mut m_gpu, &ad, &dense_dir, &merged_dir, None).unwrap();
    let merged_bits = logits(&m_gpu);
    assert_eq!(merged_bits, logits(&m_cpu_merge), "shared_expert merge_into: GPU != CPU");
    let m_exported = LlamaModel::load(&merged_dir, Device::Gpu).unwrap();
    assert_eq!(logits(&m_exported), merged_bits, "exported merged HF checkpoint != in-place merge_into");
    let merged_f32 = m_gpu.forward(&SEQ, &mut m_gpu.new_cache(), false).unwrap().to_vec().unwrap();
    let max_diff = adapted_f32.iter().zip(&merged_f32).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_diff < 1e-4, "merged vs unmerged f32 max diff {max_diff} >= 1e-4");
}
