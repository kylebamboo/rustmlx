use super::*;

// ---- multi-step training (step, step_batch, step_accum, freeze_embed, rollback) -------------

#[test]
fn full_finetune_training_batch_accum_freeze_embed_and_rollback_bit_exact() {
    let seqs: [(&[u32], usize); 3] = [
        (&[3, 17, 63, 0, 42, 7, 51, 1], 3),
        (&[10, 22, 5, 60, 12, 33], 2),
        (&[7, 4, 19, 55, 2, 48, 9, 14, 27], 4),
    ];
    let mk = |i: usize| (seqs[i].0.to_vec(), lora::completion_mask(seqs[i].1, seqs[i].0.len()));
    let b_pair = Batch::new(vec![mk(0), mk(1)], 0).unwrap();
    let b_single = Batch::new(vec![mk(2)], 0).unwrap();

    for kind in [DenseKind::TiedF32, DenseKind::TiedBf16, DenseKind::UntiedBf16, DenseKind::UntiedF16] {
        let run = |dev: Device| {
            let mut m = build_dense(kind, dev);
            let mut tr = FullTrainer::new(&m, FullTrainConfig { lr: 2e-2, weight_decay: 0.01, freeze_embed: false, memory_budget_bytes: None }).unwrap();
            let before_params: Vec<Vec<u32>> = tr.params().iter().map(bits).collect();
            let (t0, m0) = mk(0);
            let s1 = tr.step(&mut m, &t0, &m0).unwrap();
            let s2 = tr.step_batch(&mut m, &b_pair).unwrap();
            let s3 = tr.step_accum(&mut m, &[b_pair.clone(), b_single.clone()]).unwrap();
            let after_params: Vec<Vec<u32>> = tr.params().iter().map(bits).collect();
            for (i, (a, b)) in before_params.iter().zip(&after_params).enumerate() {
                assert_ne!(a, b, "{kind:?} {dev:?}: param[{i}] did not move");
            }

            // Failed step_accum rolls back cleanly
            let snap_logits = logits(&m, &TOKENS);
            let bad = Batch::new(vec![(vec![3, 17, 9999], vec![false, false, true])], 0).unwrap();
            assert!(tr.step_accum(&mut m, &[b_single.clone(), bad]).is_err());
            assert_eq!(tr.pending(), (0, 0));
            assert_eq!(tr.params().iter().map(bits).collect::<Vec<_>>(), after_params);
            assert_eq!(logits(&m, &TOKENS), snap_logits);

            // Accumulate + discard leaves everything unchanged
            tr.accumulate(&m, &b_single).unwrap();
            assert_eq!(tr.pending(), (1, b_single.targets()));
            tr.discard();
            assert_eq!(tr.pending(), (0, 0));
            assert_eq!(logits(&m, &TOKENS), snap_logits);

            (
                [s1, s2, s3].map(|s| (s.loss.to_bits(), s.grad_norm.to_bits(), s.targets)),
                after_params,
                snap_logits,
            )
        };
        let g1 = run(Device::Gpu);
        let g2 = run(Device::Gpu);
        let cpu = run(Device::Cpu);
        assert_eq!(g1, g2, "{kind:?}: GPU rerun diverged");
        assert_eq!(g1, cpu, "{kind:?}: GPU != CPU");
    }

    // freeze_embed leaves embed_tokens bit-identical on both untied and tied models (GPU == CPU)
    for kind in [DenseKind::UntiedBf16, DenseKind::TiedBf16] {
        let run_freeze = |dev: Device| {
            let mut m = build_dense(kind, dev);
            let emb_before = match m.embed.linear() {
                Linear::Dense { w, .. } => bits(w),
                _ => panic!("dense"),
            };
            let norm_before = bits(&m.norm.weight);
            let mut tr = FullTrainer::new(&m, FullTrainConfig { lr: 2e-2, weight_decay: 0.0, freeze_embed: true, memory_budget_bytes: None }).unwrap();
            let (t0, m0) = mk(0);
            tr.step(&mut m, &t0, &m0).unwrap();
            let emb_after = match m.embed.linear() {
                Linear::Dense { w, .. } => bits(w),
                _ => panic!("dense"),
            };
            assert_eq!(emb_after, emb_before, "{kind:?}: freeze_embed modified embed_tokens");
            assert_ne!(bits(&m.norm.weight), norm_before, "{kind:?}: freeze_embed froze decoder weights");
            logits(&m, &TOKENS)
        };
        assert_eq!(run_freeze(Device::Gpu), run_freeze(Device::Cpu), "{kind:?} freeze_embed: GPU != CPU");
    }

    // Projections::Separate (mixed bias: q_proj has bias, k/v do not, plus separate gate/up)
    // trains bit-identically GPU == CPU and round-trips through save_safetensors
    let build_separate = |dev: Device| {
        let mut m = build_dense(DenseKind::TiedBf16, dev);
        let qkv_bias = Array::scalar(0.05, dev).unwrap().broadcast_to(&[H * HD]).contiguous().astype(Dtype::BF16);
        let mut r = Rng::new(733);
        let mut mk_w = |rows: usize, cols: usize| {
            let v: Vec<f32> = (0..rows * cols).map(|_| r.uniform(-0.1, 0.1)).collect();
            Array::from_slice(&v, &[rows, cols], dev).unwrap().astype(Dtype::BF16)
        };
        for b in &mut m.layers {
            b.attn_mut().unwrap().qkv = Projections::Separate(vec![
                Linear::Dense { w: mk_w(H * HD, D), bias: Some(qkv_bias.clone()) },
                Linear::Dense { w: mk_w(HKV * HD, D), bias: None },
                Linear::Dense { w: mk_w(HKV * HD, D), bias: None },
            ]);
            if let FeedForward::Dense(mlp) = &mut b.mlp {
                mlp.gate_up = Projections::Separate(vec![
                    Linear::Dense { w: mk_w(F, D), bias: None },
                    Linear::Dense { w: mk_w(F, D), bias: None },
                ]);
            }
        }
        m
    };
    let run_sep = |dev: Device| {
        let mut m = build_separate(dev);
        let mut tr = FullTrainer::new(&m, FullTrainConfig { lr: 2e-2, weight_decay: 0.0, freeze_embed: false, memory_budget_bytes: None }).unwrap();
        let (t0, m0) = mk(0);
        let st = tr.step(&mut m, &t0, &m0).unwrap();
        (st.loss.to_bits(), st.grad_norm.to_bits(), logits(&m, &TOKENS), m)
    };
    let (lg, gg, log_g, m_sep) = run_sep(Device::Gpu);
    let (lc, gc, log_c, _) = run_sep(Device::Cpu);
    assert_eq!((lg, gg, &log_g), (lc, gc, &log_c), "Projections::Separate: GPU != CPU");
    let sep_dir = tmp_dir("sep-export");
    std::fs::write(sep_dir.join("config.json"), cfg_json(DenseKind::TiedBf16)).unwrap();
    save_safetensors(&m_sep, &sep_dir).unwrap();
    let sep_reloaded = LlamaModel::load(&sep_dir, Device::Cpu).unwrap();
    assert_eq!(logits(&sep_reloaded, &TOKENS), log_g, "Projections::Separate checkpoint reload mismatch");
}

// ---- checkpoint export (single-file + sharded) + reload + f32-master mutation ---------------

#[test]
fn full_finetune_checkpoint_round_trip_and_master_mutation() {
    let mask = lora::completion_mask(3, TOKENS.len());

    // 1. Untouched save reproduces the exact source name -> (dtype, shape, bits) map
    let src_arrays = build_dense_arrays(DenseKind::UntiedBf16, Device::Cpu);
    let m_untouched = LlamaModel::from_weights(
        Config::from_json(&json::parse(&cfg_json(DenseKind::UntiedBf16)).unwrap()).unwrap(),
        &Weights::from_arrays(src_arrays.clone()),
        Device::Cpu,
    )
    .unwrap();
    let untouched_dir = tmp_dir("untouched-exact");
    save_safetensors(&m_untouched, &untouched_dir).unwrap();
    let st_u = safetensors::SafeTensors::open(untouched_dir.join("model.safetensors"), Device::Cpu).unwrap();
    let exported_names: std::collections::HashSet<String> = st_u.names().map(str::to_string).collect();
    let source_names: std::collections::HashSet<String> = src_arrays.keys().cloned().collect();
    assert_eq!(exported_names, source_names, "untouched export tensor names differ from source");
    for (name, src_a) in &src_arrays {
        let got_a = st_u.get(name).unwrap();
        assert_eq!((got_a.dtype(), got_a.shape(), bits(&got_a)), (src_a.dtype(), src_a.shape(), bits(src_a)), "untouched tensor {name} diverged");
    }

    // 2. Single-file save_checkpoint & sharded save_safetensors_sharded round-trip on GPU & CPU,
    //    verifying parsed index weight_map / total_size and un-exported tensor protection
    for kind in [DenseKind::TiedBf16, DenseKind::UntiedBf16] {
        let mut m = build_dense(kind, Device::Gpu);
        let mut tr = FullTrainer::new(&m, FullTrainConfig { lr: 5e-2, weight_decay: 0.0, freeze_embed: false, memory_budget_bytes: None }).unwrap();
        for _ in 0..3 {
            tr.step(&mut m, &TOKENS, &mask).unwrap();
        }
        let want = logits(&m, &TOKENS);

        // Prepare a source dir with config.json so save_checkpoint copies metadata
        let src = tmp_dir(&format!("src-{kind:?}"));
        std::fs::write(src.join("config.json"), cfg_json(kind)).unwrap();

        // Single-file checkpoint
        let out_single = tmp_dir(&format!("single-{kind:?}"));
        let files_single = save_checkpoint(&m, &src, &out_single).unwrap();
        assert_eq!(files_single.len(), 1);
        assert!(out_single.join("model.safetensors").exists());
        assert!(out_single.join("config.json").exists());
        for dev in [Device::Gpu, Device::Cpu] {
            let reloaded = LlamaModel::load(&out_single, dev).unwrap();
            assert_eq!(logits(&reloaded, &TOKENS), want, "{kind:?} single {dev:?}: reloaded logits differ");
        }

        // Sharded checkpoint (tiny 8 KB cap forces multiple shards + model.safetensors.index.json)
        let out_sharded = tmp_dir(&format!("sharded-{kind:?}"));
        std::fs::copy(src.join("config.json"), out_sharded.join("config.json")).unwrap();
        let files_sharded = save_safetensors_sharded(&m, &out_sharded, 8 * 1024).unwrap();
        assert!(files_sharded.len() > 1, "{kind:?}: expected multiple shards");
        let idx_j = json::parse_bytes(&std::fs::read(out_sharded.join("model.safetensors.index.json")).unwrap()).unwrap();
        let wmap = idx_j.get("weight_map").and_then(|v| v.as_object()).expect("weight_map object");
        let total_size = idx_j.get("metadata").and_then(|m| m.get("total_size")).and_then(|v| v.as_u64()).expect("total_size");
        let mut measured_size = 0u64;
        for f in &files_sharded {
            let fname = f.file_name().unwrap().to_str().unwrap();
            let st = safetensors::SafeTensors::open(f, Device::Cpu).unwrap();
            for t in st.tensors() {
                assert_eq!(wmap.iter().find(|(k, _)| k == &t.name).and_then(|(_, v)| v.as_str()), Some(fname), "weight_map mismatch for {}", t.name);
                measured_size += (t.end - t.begin) as u64;
            }
        }
        assert_eq!(measured_size, total_size, "index metadata.total_size mismatch");
        for dev in [Device::Gpu, Device::Cpu] {
            let reloaded = LlamaModel::load(&out_sharded, dev).unwrap();
            assert_eq!(logits(&reloaded, &TOKENS), want, "{kind:?} sharded {dev:?}: reloaded logits differ");
        }

        // Refuses to overwrite a directory containing un-exported tensors (e.g. vision weights)
        if kind == DenseKind::UntiedBf16 {
            let extra_dir = tmp_dir("extra-non-decoder");
            let dummy = Array::scalar(1.0, Device::Cpu).unwrap().broadcast_to(&[4]).contiguous();
            safetensors::save(extra_dir.join("model-00001-of-00001.safetensors"), &[("visual.patch_embed.weight", &dummy)], &[]).unwrap();
            assert!(matches!(save_safetensors(&m, &extra_dir), Err(Error::Unsupported(_))));
            assert!(extra_dir.join("model-00001-of-00001.safetensors").exists(), "refused save deleted existing shard!");
            // save_checkpoint stages metadata copies: a refused save leaves no new metadata and no
            // temporary files beside the old weights
            std::fs::write(src.join("tokenizer.json"), b"{}").unwrap();
            assert!(matches!(save_checkpoint(&m, &src, &extra_dir), Err(Error::Unsupported(_))));
            let left: Vec<String> = std::fs::read_dir(&extra_dir).unwrap().map(|e| e.unwrap().file_name().to_str().unwrap().to_string()).collect();
            assert_eq!(left, ["model-00001-of-00001.safetensors"], "refused save_checkpoint left metadata or temporaries");
            let ok_dir = tmp_dir("staged-meta");
            save_checkpoint(&m, &src, &ok_dir).unwrap();
            let mut got: Vec<String> = std::fs::read_dir(&ok_dir).unwrap().map(|e| e.unwrap().file_name().to_str().unwrap().to_string()).collect();
            got.sort();
            assert_eq!(got, ["config.json", "model.safetensors", "tokenizer.json"]);
            std::fs::remove_file(src.join("tokenizer.json")).unwrap();

            // P1 regression: overwriting a sharded dir in-place with a single-file save_checkpoint
            // must remove the stale index and old shards so LlamaModel::load reads the new weights!
            tr.step(&mut m, &TOKENS, &mask).unwrap();
            let want_new = logits(&m, &TOKENS);
            assert_ne!(want_new, want);
            save_checkpoint(&m, &out_sharded, &out_sharded).unwrap();
            assert!(out_sharded.join("model.safetensors").is_file());
            assert!(!out_sharded.join("model.safetensors.index.json").exists(), "stale index survived single-file overwrite");
            for old in &files_sharded {
                assert!(!old.exists(), "stale shard {} survived single-file overwrite", old.display());
            }
            let reloaded_new = LlamaModel::load(&out_sharded, Device::Gpu).unwrap();
            assert_eq!(logits(&reloaded_new, &TOKENS), want_new, "in-place overwrite loaded stale shards!");

            // And overwriting single-file back with sharded must remove stale model.safetensors
            let files_sharded2 = save_safetensors_sharded(&m, &out_sharded, 8 * 1024).unwrap();
            assert!(files_sharded2.len() > 1);
            assert!(!out_sharded.join("model.safetensors").exists(), "stale model.safetensors survived sharded overwrite");
            let reloaded_sh2 = LlamaModel::load(&out_sharded, Device::Cpu).unwrap();
            assert_eq!(logits(&reloaded_sh2, &TOKENS), want_new);

            // Sharded over sharded: the new shards must never reuse an existing file name (so a
            // crash before the index rename leaves the old index + old shards intact), the index
            // must name only the new shards, and the old shards are gone after the commit.
            for f in &files_sharded2 {
                assert!(!f.file_name().unwrap().to_str().unwrap().contains("-g"), "fresh dir should get standard names: {}", f.display());
            }
            tr.step(&mut m, &TOKENS, &mask).unwrap();
            let want_new3 = logits(&m, &TOKENS);
            let files_sharded3 = save_safetensors_sharded(&m, &out_sharded, 8 * 1024).unwrap();
            for f in &files_sharded3 {
                assert!(!files_sharded2.contains(f), "new shard {} overwrote an old shard name", f.display());
                assert!(f.is_file());
            }
            for old in &files_sharded2 {
                assert!(!old.exists(), "old shard {} survived the commit", old.display());
            }
            let idx3 = json::parse_bytes(&std::fs::read(out_sharded.join("model.safetensors.index.json")).unwrap()).unwrap();
            let named: std::collections::HashSet<String> =
                idx3.get("weight_map").and_then(|v| v.as_object()).unwrap().iter().map(|(_, v)| v.as_str().unwrap().to_string()).collect();
            let new_names: std::collections::HashSet<String> = files_sharded3.iter().map(|f| f.file_name().unwrap().to_str().unwrap().to_string()).collect();
            assert_eq!(named, new_names, "index must name exactly the new shards");
            let reloaded_sh3 = LlamaModel::load(&out_sharded, Device::Cpu).unwrap();
            assert_eq!(logits(&reloaded_sh3, &TOKENS), want_new3);
        }
    }

    // 3. Mutation test: dropping f32 masters (truncating master weights to bf16 after each small-lr
    //    step while keeping AdamW moments/step count intact) stalls updates and diverges!
    let mut m_master = build_dense(DenseKind::UntiedBf16, Device::Gpu);
    let mut m_no_master = build_dense(DenseKind::UntiedBf16, Device::Gpu);
    let cfg = FullTrainConfig { lr: 5e-4, weight_decay: 0.0, freeze_embed: false, memory_budget_bytes: None };
    let mut tr_master = FullTrainer::new(&m_master, cfg).unwrap();
    let mut opt_trunc = FullTrainer::new(&m_no_master, cfg).unwrap().opt;
    for _ in 0..6 {
        tr_master.step(&mut m_master, &TOKENS, &mask).unwrap();
        let mut tr_trunc = FullTrainer::new(&m_no_master, cfg).unwrap();
        tr_trunc.opt = opt_trunc;
        tr_trunc.step(&mut m_no_master, &TOKENS, &mask).unwrap();
        opt_trunc = tr_trunc.opt;
    }
    assert_ne!(logits(&m_master, &TOKENS), logits(&m_no_master, &TOKENS), "bf16 truncation mutant was not caught");
}

/// From an Empty directory, staged shards are renamed last to first before the index: a crash
/// leaves a partial set without shard 1, which holds `embed_tokens`, so the loader's glob fails
/// instead of loading a model with missing weights (e.g. an `lm_head` silently tied).
#[test]
fn partial_shard_set_from_empty_dir_fails_to_load() {
    let m = build_dense(DenseKind::UntiedBf16, Device::Cpu);
    let d = tmp_dir("partial-shards");
    std::fs::write(d.join("config.json"), cfg_json(DenseKind::UntiedBf16)).unwrap();
    let files = save_safetensors_sharded(&m, &d, 8 * 1024).unwrap();
    assert!(files.len() > 2);
    let first = safetensors::SafeTensors::open(&files[0], Device::Cpu).unwrap();
    assert!(first.names().any(|n| n == "model.embed_tokens.weight"), "shard 1 must hold embed_tokens");
    let last = safetensors::SafeTensors::open(files.last().unwrap(), Device::Cpu).unwrap();
    assert!(last.names().any(|n| n == "lm_head.weight"));
    // every crash point before the index rename: shards k..n renamed, 1..k still staged
    std::fs::remove_file(d.join("model.safetensors.index.json")).unwrap();
    for f in &files[..files.len() - 1] {
        std::fs::remove_file(f).unwrap();
        assert!(LlamaModel::load(&d, Device::Cpu).is_err(), "a partial shard set loaded");
    }
}
