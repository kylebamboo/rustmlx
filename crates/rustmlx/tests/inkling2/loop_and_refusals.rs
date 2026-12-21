use super::*;

#[test]
fn synthetic_inkling2_loop_gpu_eq_cpu_and_cache_modes() {
    let tmp = TmpPath::dir("rustmlx_inkling2", "test");
    let gguf_q8 = tmp.join("synth_q8.gguf");
    write_synth_inkling_gguf(&gguf_q8, &SynthInklingOpts::default());

    let tokens = [3u32, 11, 27, 5, 19, 41, 8];

    let g_gpu = Gguf::open(&gguf_q8, Device::Gpu).unwrap();
    let g_cpu = Gguf::open(&gguf_q8, Device::Cpu).unwrap();
    let m_gpu = g_gpu.load_model().unwrap();
    let m_cpu = g_cpu.load_model().unwrap();
    assert_eq!(m_gpu.config.num_layers, 6);
    assert_eq!(m_gpu.inkling2.as_ref().unwrap().config.cache_slots(), 10);

    // 1. Default BF16 KV cache & F32 KV cache: GPU == CPU bit-exact (0 ULP).
    for store_dtype in [None, Some(Dtype::F32), Some(Dtype::F16)] {
        let kv_cfg = KvCacheConfig { store_dtype, ..Default::default() };
        let mut c_gpu = m_gpu.new_cache_with(kv_cfg).unwrap();
        let mut c_cpu = m_cpu.new_cache_with(kv_cfg).unwrap();
        let y_gpu = m_gpu.forward(&tokens, &mut c_gpu, false).unwrap();
        let y_cpu = m_cpu.forward(&tokens, &mut c_cpu, false).unwrap();
        assert_eq!(y_gpu.shape(), &[tokens.len(), 50]);
        assert_eq!(
            bits(&y_gpu.to_vec().unwrap()),
            bits(&y_cpu.to_vec().unwrap()),
            "GPU != CPU for store_dtype={store_dtype:?}"
        );

        let est = m_gpu.kv_estimate(tokens.len(), tokens.len() + 4, &kv_cfg, KvUse::MultiTurn);
        assert!(
            est.bytes >= c_gpu.bytes(),
            "kv_estimate bytes ({}) < measured cache bytes ({})",
            est.bytes,
            c_gpu.bytes()
        );
    }

    // 2. Under F32 KV store: one-shot prefill == chunked prefill == token-by-token decode == cacheless hidden_states.
    let f32_kv = KvCacheConfig { store_dtype: Some(Dtype::F32), ..Default::default() };
    let mut c_full = m_gpu.new_cache_with(f32_kv).unwrap();
    let full_logits = m_gpu.forward(&tokens, &mut c_full, false).unwrap().to_vec().unwrap();

    let chunk_kv = KvCacheConfig { store_dtype: Some(Dtype::F32), prefill_chunk: Some(2), ..Default::default() };
    let mut c_chunk = m_gpu.new_cache_with(chunk_kv).unwrap();
    let chunk_logits = m_gpu.forward(&tokens, &mut c_chunk, false).unwrap().to_vec().unwrap();
    assert_eq!(bits(&full_logits), bits(&chunk_logits), "chunked prefill != one-shot prefill");

    let mut c_step = m_gpu.new_cache_with(f32_kv).unwrap();
    let mut step_logits = Vec::new();
    for &tok in &tokens {
        let row = m_gpu.forward(&[tok], &mut c_step, true).unwrap().to_vec().unwrap();
        step_logits.extend_from_slice(&row);
    }
    assert_eq!(bits(&full_logits), bits(&step_logits), "step-by-step decode != one-shot prefill");

    let h_cacheless = m_gpu.hidden_states(&tokens).unwrap();
    let cacheless_logits = m_gpu.logits_from_hidden(&h_cacheless).unwrap().to_vec().unwrap();
    assert_eq!(bits(&full_logits), bits(&cacheless_logits), "cacheless hidden_states != F32 cached forward");

    // 3. BF16 float GGUF + --f32-residual: GPU == CPU bit-exact (0 ULP).
    let gguf_bf16 = tmp.join("synth_bf16.gguf");
    write_synth_inkling_gguf(&gguf_bf16, &SynthInklingOpts { quant_q8: false, weight_bf16: true, ..Default::default() });
    for f32_res in [false, true] {
        let opts = GgufLoadOptions { f32_residual: f32_res, ..Default::default() };
        let mg = Gguf::open(&gguf_bf16, Device::Gpu).unwrap().load_model_with(opts).unwrap();
        let mc = Gguf::open(&gguf_bf16, Device::Cpu).unwrap().load_model_with(opts).unwrap();
        let mut cg = mg.new_cache();
        let mut cc = mc.new_cache();
        let yg = mg.forward(&tokens[..4], &mut cg, true).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
        let yc = mc.forward(&tokens[..4], &mut cc, true).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
        assert_eq!(bits(&yg), bits(&yc), "BF16 GGUF (f32_residual={f32_res}) GPU != CPU");
    }

    // 4. Non-looped `inkling2` architecture also runs GPU == CPU bit-exact.
    let gguf_noloop = tmp.join("synth_noloop.gguf");
    write_synth_inkling_gguf(&gguf_noloop, &SynthInklingOpts { arch: "inkling2", ..Default::default() });
    let mg_nl = Gguf::open(&gguf_noloop, Device::Gpu).unwrap().load_model().unwrap();
    let mc_nl = Gguf::open(&gguf_noloop, Device::Cpu).unwrap().load_model().unwrap();
    assert_eq!(mg_nl.inkling2.as_ref().unwrap().config.cache_slots(), 6);
    let mut cg_nl = mg_nl.new_cache();
    let mut cc_nl = mc_nl.new_cache();
    let yg_nl = mg_nl.forward(&tokens, &mut cg_nl, true).unwrap().to_vec().unwrap();
    let yc_nl = mc_nl.forward(&tokens, &mut cc_nl, true).unwrap().to_vec().unwrap();
    assert_eq!(bits(&yg_nl), bits(&yc_nl), "non-looped inkling2 GPU != CPU");
}

/// Inkling 2 `ExecMode::Fast` decode (`t = 1` and `t = 2..=4`) routes to `FastRelSinkAttention`
/// (taking the split-K `t1_attn_rel_sink_decode_d64` kernel) and matches `ExecMode::Exact`.
#[test]
fn inkling2_fast_decode_uses_rel_sink_decode_and_matches_exact() {
    let tmp = TmpPath::dir("rustmlx_inkling2", "fast_dec");
    let path = tmp.join("synth_d64.gguf");
    write_synth_inkling_gguf(
        &path,
        &SynthInklingOpts {
            dims_override: Some((64, 2, 1, 64)),
            ..Default::default()
        },
    );

    let me = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
    let mut mf = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
    mf.exec_mode = rustmlx::ExecMode::Fast;
    let slots = me.inkling2.as_ref().unwrap().config.cache_slots();

    let count_op = |a: &Array, name: &str| -> usize {
        rustmlx::graph_stats(&[a]).into_iter().find(|(n, _)| n == name).map_or(0, |(_, c)| c)
    };

    // Graph wiring check: Fast emits FastRelSinkAttention for t <= 4 and t >= 16, exact prim for t = 5..15.
    for (t, want_fast) in [(1usize, slots), (2, slots), (4, slots), (5, 0), (16, slots)] {
        let toks: Vec<u32> = (0..t as u32).map(|i| (i * 3 + 1) % 45).collect();
        let hf = mf.hidden_states(&toks).unwrap();
        assert_eq!(
            count_op(&hf, "FastRelSinkAttention"),
            want_fast,
            "Fast Inkling 2 t={t}: expected {want_fast} FastRelSinkAttention nodes"
        );
        let he = me.hidden_states(&toks).unwrap();
        assert_eq!(count_op(&he, "FastRelSinkAttention"), 0, "Exact must never emit FastRelSinkAttention");
    }

    // 1. Exact-prefilled KV/conv cache -> Fast vs Exact decode (`t = 1`, `t = 2..=4`): isolates the
    //    split-K `t1_attn_rel_sink_decode_d64` decode path from half8x8 prefill drift.
    let f32_kv = KvCacheConfig { store_dtype: Some(Dtype::F32), ..Default::default() };
    let prompt: Vec<u32> = (0..18u32).map(|i| (i * 5 + 2) % 45).collect();
    let mut ce = me.new_cache_with(f32_kv).unwrap();
    let mut cf = me.new_cache_with(f32_kv).unwrap();
    let _ = me.forward(&prompt, &mut ce, true).unwrap().to_vec().unwrap();
    let _ = me.forward(&prompt, &mut cf, true).unwrap().to_vec().unwrap();

    for step in [&[7u32][..], &[13], &[4, 21], &[9, 15, 29], &[2, 11, 24, 38]] {
        let le = me.forward(step, &mut ce, false).unwrap().to_vec().unwrap();
        let lf = mf.forward(step, &mut cf, false).unwrap().to_vec().unwrap();
        assert_eq!(le.len(), lf.len());
        let scale = le.iter().fold(1.0f32, |m, &v| m.max(v.abs()));
        let max_err = le
            .iter()
            .zip(&lf)
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs() / scale));
        assert!(max_err < 1e-3, "Inkling 2 Fast decode (identical prefill) t={} max_rel_err={max_err}", step.len());
    }

    // 2. End-to-end Fast prefill (18 tokens -> T1 Flash prefill) + Fast decode (`t = 1..=4`) vs Exact.
    let mut ce2 = me.new_cache_with(f32_kv).unwrap();
    let mut cf2 = mf.new_cache_with(f32_kv).unwrap();
    let _ = me.forward(&prompt, &mut ce2, true).unwrap().to_vec().unwrap();
    let _ = mf.forward(&prompt, &mut cf2, true).unwrap().to_vec().unwrap();
    for step in [&[7u32][..], &[4, 21], &[2, 11, 24, 38]] {
        let le = me.forward(step, &mut ce2, false).unwrap().to_vec().unwrap();
        let lf = mf.forward(step, &mut cf2, false).unwrap().to_vec().unwrap();
        let scale = le.iter().fold(1.0f32, |m, &v| m.max(v.abs()));
        let max_err = le
            .iter()
            .zip(&lf)
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs() / scale));
        assert!(max_err < 5e-2, "Inkling 2 Fast prefill+decode t={} max_rel_err={max_err}", step.len());
    }
}

#[test]
fn non_equivalent_mutations_change_logits() {
    let tmp = TmpPath::dir("rustmlx_inkling2", "mut");
    let tokens = [2u32, 14, 9, 31, 6];

    let run = |name: &str, opts: SynthInklingOpts| -> Vec<u32> {
        let p = tmp.join(name);
        write_synth_inkling_gguf(&p, &opts);
        let g = Gguf::open(&p, Device::Gpu).unwrap();
        let m = g.load_model().unwrap();
        let mut c = m.new_cache();
        bits(&m.forward(&tokens, &mut c, true).unwrap().to_vec().unwrap())
    };

    let base = run("base.gguf", SynthInklingOpts::default());
    assert_ne!(base, run("passes2.gguf", SynthInklingOpts { loop_passes: 2, ..Default::default() }), "loop.count 3->2 must change logits");
    assert_ne!(base, run("no_gain.gguf", SynthInklingOpts { zero_ctrl_gain: true, ..Default::default() }), "cross-pass loop_ctrl_gain must affect passes 2..3");
    assert_ne!(base, run("no_sink.gguf", SynthInklingOpts { sink_scale: 0.0, ..Default::default() }), "attn_sink_proj must affect attention denominator");
    assert_ne!(base, run("no_rel.gguf", SynthInklingOpts { rel_bias_scale: 0.0, ..Default::default() }), "attn_rel_bias must affect attention scores");
    assert_ne!(base, run("no_dync.gguf", SynthInklingOpts { dyn_conv_scale: 0.0, ..Default::default() }), "global dynamic conv taps must affect K/V");
    assert_ne!(base, run("cap2.gguf", SynthInklingOpts { final_softcap: 1.5, ..Default::default() }), "final_logit_softcapping must affect output logits");
}

#[test]
fn tokenizer_and_fail_closed_refusals() {
    // 1. `"inkling2"` GGUF pre-tokenizer: Pattern::Gpt4o + ignore_merges = true + no default BOS.
    let bc_a = "Hello";
    let h = Header {
        version: 3,
        alignment: 32,
        metadata: vec![
            ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Value::String("inkling2".into())),
            (
                "tokenizer.ggml.tokens".into(),
                Value::Array(ArrayValue::String(vec![
                    "H".into(),
                    "e".into(),
                    "l".into(),
                    "o".into(),
                    "ll".into(),
                    bc_a.into(),
                    "<|message_user|>".into(),
                    "<|end_message|>".into(),
                    "<|content_model_end_sampling|>".into(),
                ])),
            ),
            (
                "tokenizer.ggml.token_type".into(),
                Value::Array(ArrayValue::I32(vec![1, 1, 1, 1, 1, 1, 3, 3, 3])),
            ),
            ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec!["l l".into()]))),
            ("tokenizer.ggml.eos_token_id".into(), Value::U32(8)),
        ],
        tensors: vec![],
        data_start: 32,
    };
    assert_eq!(Tokenizer::gguf_bos(&h).unwrap(), None);
    let tok = Tokenizer::from_gguf_header(&h).unwrap();
    // `ignore_merges = true` matches whole-word `"Hello"` (id 5) directly without needing merges,
    // and partitions special control tokens cleanly.
    let ids = tok.encode("<|message_user|>Hello<|end_message|>", true).unwrap();
    assert_eq!(ids, vec![6, 5, 7]);
    assert_eq!(tok.decode(&[6, 5, 7, 8], true).unwrap(), "Hello");

    // 2. Fail-closed loader & unsupported subsystem refusals.
    let tmp = TmpPath::dir("rustmlx_inkling2", "refuse");

    // loop.varying = true -> Error::Unsupported
    let p_var = tmp.join("var.gguf");
    write_synth_inkling_gguf(&p_var, &SynthInklingOpts { varying: true, ..Default::default() });
    assert!(matches!(Gguf::open(&p_var, Device::Cpu).unwrap().load_model(), Err(Error::Unsupported(_))));

    // NVFP4 tensor -> Error::Unsupported naming NVFP4
    let p_nv = tmp.join("nvfp4.gguf");
    write_synth_inkling_gguf(
        &p_nv,
        &SynthInklingOpts {
            extra_tensor: Some(("blk.0.nvfp4_extra.weight", GgmlType::NVFP4, vec![64, 4])),
            ..Default::default()
        },
    );
    match Gguf::open(&p_nv, Device::Cpu).unwrap().load_model() {
        Err(Error::Unsupported(msg)) => assert!(msg.contains("NVFP4"), "expected NVFP4 in error, got {msg}"),
        other => panic!("expected Unsupported(NVFP4), got {:?}", other.err()),
    }

    // Unknown extra F32 tensor -> Error::Unsupported
    let p_unk = tmp.join("unk.gguf");
    write_synth_inkling_gguf(
        &p_unk,
        &SynthInklingOpts {
            extra_tensor: Some(("vision_tower.patch_embd.weight", GgmlType::F32, vec![32, 32])),
            ..Default::default()
        },
    );
    assert!(matches!(Gguf::open(&p_unk, Device::Cpu).unwrap().load_model(), Err(Error::Unsupported(_))));

    // vocab_size_unpadded != tokenizer.ggml.tokens.len() -> Error::Format
    let p_voc = tmp.join("voc.gguf");
    write_synth_inkling_gguf(&p_voc, &SynthInklingOpts { vocab_unpadded_override: Some(48), ..Default::default() });
    assert!(matches!(Gguf::open(&p_voc, Device::Cpu).unwrap().load_model(), Err(Error::Format(_))));

    // Unsupported downstream imatrix / full_train / modules_to_save / external window+quant cache modes -> Error::Unsupported
    let p_ok = tmp.join("ok.gguf");
    write_synth_inkling_gguf(&p_ok, &SynthInklingOpts::default());
    let m = Gguf::open(&p_ok, Device::Cpu).unwrap().load_model().unwrap();
    assert!(matches!(m.new_cache_with(KvCacheConfig { window: Some(16), ..Default::default() }), Err(Error::Unsupported(_))));
    assert!(matches!(m.new_cache_with(KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() }), Err(Error::Unsupported(_))));
    assert!(matches!(
        LoraAdapter::new(&m, LoraConfig { modules_to_save: vec!["input_layernorm".into()], ..LoraConfig::default() }),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(ImatrixCollector::new(&m, &CollectOptions::default()), Err(Error::Unsupported(_))));
    assert!(matches!(FullTrainer::new(&m, FullTrainConfig::default()), Err(Error::Unsupported(_))));

    // Single canonical unsupported-architecture error for any non-contracted GGUF architecture tag.
    for bad_arch in ["gemma3", "falcon", "rwkv7", "mamba"] {
        let p_bad = tmp.join(format!("arch_{bad_arch}.gguf"));
        write_synth_inkling_gguf(&p_bad, &SynthInklingOpts { arch: bad_arch, ..Default::default() });
        let g = Gguf::open(&p_bad, Device::Cpu).unwrap();
        for res in [g.check_arch().map(|_| ()), g.load_model().map(|_| ())] {
            match res {
                Err(Error::Unsupported(msg)) => {
                    assert!(
                        msg.starts_with("unsupported GGUF architecture") && msg.contains(bad_arch),
                        "unexpected message for {bad_arch}: {msg}"
                    );
                }
                other => panic!("expected canonical Unsupported for {bad_arch}, got {other:?}"),
            }
        }
    }
}
