use super::*;

#[test]
fn inkling2_loop_qlora_qdora_and_ia3_gpu_eq_cpu() {
    use rustmlx::lora::{Ia3Config, LoraTrainer, Module, completion_mask};

    let tmp = TmpPath::dir("rustmlx_inkling2", "lora");
    let gguf_q8 = tmp.join("loop_q8.gguf");
    write_synth_inkling_gguf(&gguf_q8, &SynthInklingOpts { quant_q8: true, loop_passes: 3, ..Default::default() });

    let tokens = [2u32, 11, 19, 7, 25, 30, 14, 5];
    let mask = completion_mask(3, tokens.len());

    let mut mg = Gguf::open(&gguf_q8, Device::Gpu).unwrap().load_model().unwrap();
    let mut mc = Gguf::open(&gguf_q8, Device::Cpu).unwrap().load_model().unwrap();
    let base_g = bits(&mg.forward(&tokens, &mut mg.new_cache(), false).unwrap().to_vec().unwrap());
    let base_c = bits(&mc.forward(&tokens, &mut mc.new_cache(), false).unwrap().to_vec().unwrap());
    assert_eq!(base_g, base_c);

    // 1. IA³ unit-init 0-ULP identity & GPU == CPU step on looped Inkling 2.
    let icfg = Ia3Config::for_model(&mg.config);
    LoraAdapter::new_ia3(&mg, icfg.clone()).unwrap().install_into(&mut mg).unwrap();
    LoraAdapter::new_ia3(&mc, icfg).unwrap().install_into(&mut mc).unwrap();
    assert_eq!(bits(&mg.forward(&tokens, &mut mg.new_cache(), false).unwrap().to_vec().unwrap()), base_g);
    let mut tr_ig = LoraTrainer::new(&mg, 1e-2, 0.0).unwrap();
    let mut tr_ic = LoraTrainer::new(&mc, 1e-2, 0.0).unwrap();
    let sig = tr_ig.step(&mut mg, &tokens, &mask).unwrap();
    let sic = tr_ic.step(&mut mc, &tokens, &mask).unwrap();
    assert_eq!(sig.loss.to_bits(), sic.loss.to_bits(), "Inkling 2 IA3 GPU != CPU");
    LoraAdapter::detach_from(&mut mg).unwrap();
    LoraAdapter::detach_from(&mut mc).unwrap();

    // 2. All-linear QDoRA (including AttnGate + fused [E, 2*IM, D] SiTU MoE experts across 3 loop passes!):
    //    B = 0 0-ULP identity, 5-step GPU == CPU 0-ULP training, loss drop, and PEFT 2-D round-trip.
    let lcfg = LoraConfig { r: 2, alpha: 4.0, use_dora: true, seed: 83, ..LoraConfig::all_linear() };
    LoraAdapter::new(&mg, lcfg.clone()).unwrap().install_into(&mut mg).unwrap();
    LoraAdapter::new(&mc, lcfg).unwrap().install_into(&mut mc).unwrap();
    assert!(mg.adapter.as_ref().unwrap().get(0, Module::AttnGate).is_some());
    assert!(mg.adapter.as_ref().unwrap().get(2, Module::Gate).is_some());
    assert_eq!(bits(&mg.forward(&tokens, &mut mg.new_cache(), false).unwrap().to_vec().unwrap()), base_g, "Inkling 2 QDoRA B=0 identity");

    let mut trg = LoraTrainer::new(&mg, 5e-3, 0.0).unwrap().with_loraplus(&mg, 4.0).unwrap();
    let mut trc = LoraTrainer::new(&mc, 5e-3, 0.0).unwrap().with_loraplus(&mc, 4.0).unwrap();
    let mut losses = Vec::new();
    for _ in 0..5 {
        let sg = trg.step(&mut mg, &tokens, &mask).unwrap();
        let sc = trc.step(&mut mc, &tokens, &mask).unwrap();
        assert_eq!(sg.loss.to_bits(), sc.loss.to_bits(), "Inkling 2 looped QDoRA GPU != CPU");
        assert_eq!(sg.grad_norm.to_bits(), sc.grad_norm.to_bits());
        losses.push(sg.loss);
    }
    assert!(losses[4] < losses[0], "Inkling 2 looped QDoRA loss did not drop: {losses:?}");

    let trained_bits = bits(&mg.forward(&tokens, &mut mg.new_cache(), false).unwrap().to_vec().unwrap());
    let ad_dir = tmp.join("peft_ad");
    mg.adapter.as_ref().unwrap().save_peft(&ad_dir).unwrap();
    let mut m_reload = Gguf::open(&gguf_q8, Device::Gpu).unwrap().load_model().unwrap();
    LoraAdapter::load_into(&ad_dir, &mut m_reload).unwrap();
    assert_eq!(bits(&m_reload.forward(&tokens, &mut m_reload.new_cache(), false).unwrap().to_vec().unwrap()), trained_bits);

    // 3. Padded token IDs in `vocab_size_unpadded..vocab_size` (`60..64`) must fail closed with
    //    `Error::InvalidArgument` (never silent `NaN` loss) both as input tokens and as final targets.
    assert!(matches!(mg.forward(&[1, 60, 2], &mut mg.new_cache(), false), Err(Error::InvalidArgument(_))));
    assert!(matches!(rustmlx::lora::loss(&mg, &[1, 3, 60], &[false, false, true]), Err(Error::InvalidArgument(_))));
    let bad_batch = rustmlx::lora::Batch::single(&[1, 3, 60], &[false, false, true]).unwrap();
    assert!(matches!(rustmlx::lora::batch_loss(&mg, &bad_batch), Err(Error::InvalidArgument(_))));
    let bad_pair = rustmlx::dpo::PreferencePair::new(2, vec![1, 3, 60], vec![1, 3, 4]).unwrap();
    let bad_pbatch = rustmlx::dpo::PreferenceBatch::new(vec![bad_pair], 0).unwrap();
    let mut dpo_tr = rustmlx::dpo::DpoTrainer::new(&mg, rustmlx::dpo::DpoConfig::dpo(0.1), 1e-3, 0.0).unwrap();
    assert!(matches!(dpo_tr.step_batch(&mut mg, &bad_pbatch), Err(Error::InvalidArgument(_))));

    // 4. Residual tapping fails closed with Error::Unsupported on Inkling 2 (never InvalidArgument or Ok([]))
    assert!(matches!(mg.forward_tapped(&[1, 2], &mut mg.new_cache(), false, 0), Err(Error::Unsupported(_))));
    assert!(matches!(mg.hidden_states_at(&[1, 2], &[]), Err(Error::Unsupported(_))));
    assert!(matches!(mg.hidden_states_at(&[1, 2], &[0]), Err(Error::Unsupported(_))));
}

#[test]
fn rel_sink_pv_wide_and_scores_k32_gpu_eq_cpu() {
    use rustmlx::inkling2::try_rel_sink_attention;
    let (b, h, hkv, d, tk, ext) = (1usize, 16usize, 4usize, 256usize, 96usize, 32usize);
    let mk = |n: usize, seed: usize| -> Vec<f32> {
        (0..n).map(|i| (((i.wrapping_mul(37) + seed) % 101) as f32 - 50.0) * 0.03).collect()
    };
    let k = Array::from_slice(&mk(b * hkv * tk * d, 3), &[b, hkv, tk, d], Device::Gpu).unwrap();
    let v = Array::from_slice(&mk(b * hkv * tk * d, 7), &[b, hkv, tk, d], Device::Gpu).unwrap();
    for &(tq, off) in &[(1usize, 95u32), (64usize, 32u32)] {
        let q = Array::from_slice(&mk(b * h * tq * d, 11), &[b, h, tq, d], Device::Gpu).unwrap();
        let rt = Array::from_slice(&mk(b * h * tq * (ext + 1), 19), &[b, h, tq, ext + 1], Device::Gpu).unwrap();
        let yg = try_rel_sink_attention(&q, &k, &v, &rt, tk, off, 64, ext).unwrap();
        let yc = try_rel_sink_attention(
            &q.on(Device::Cpu), &k.on(Device::Cpu), &v.on(Device::Cpu), &rt.on(Device::Cpu), tk, off, 64, ext,
        ).unwrap();
        assert_eq!(yg.to_bits().unwrap(), yc.to_bits().unwrap(), "tq={tq} off={off}");
    }
}
