//! Integration tests for Plan E refcounted [`PagedKvPool`] (CoW prefix sharing, `0-ULP` GPU == CPU)
//! and ragged `B > 1` [`LlamaModel::forward_batch_decode`] (`0-ULP` equivalence with independent
//! single-sequence `forward` under `ExecMode::Exact`, plus `ExecMode::Fast` parity).

#[path = "support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

use reference::rng::Rng;
use rustmlx::kvcache::{BlockAllocator, PagedKvPool, SeqBlocks};
use rustmlx::nn::LlamaModel;
use rustmlx::{Array, Device, Dtype, ExecMode, Result};
use std::collections::HashMap;

#[path = "support/tiny_qwen4.rs"]
mod tiny_qwen4;

fn det_vec(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut x = seed ^ 0x9e37_79b9_7f4a_7c15;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x as f32 / u64::MAX as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

fn tiny_gqa_model(dev: Device) -> Result<LlamaModel> {
    let (d, h, hkv, hd, f, vocab, layers) = (64usize, 4usize, 2usize, 32usize, 96usize, 80usize, 2usize);
    let cfg = format!(
        r#"{{"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":{layers},"num_attention_heads":{h},"num_key_value_heads":{hkv},"head_dim":{hd},
        "intermediate_size":{f},"vocab_size":{vocab},"rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":false}}"#
    );
    let config = rustmlx::nn::Config::from_json(&rustmlx::json::parse(&cfg)?)?;
    let mut r = Rng::new(42);
    let mut wts = HashMap::new();
    let mut add = |name: String, shape: Vec<usize>, scale: f32, center: f32| -> Result<()> {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        wts.insert(name, Array::from_slice(&v, &shape, dev)?.try_astype(Dtype::BF16)?);
        Ok(())
    };
    add("model.embed_tokens.weight".into(), vec![vocab, d], 1.0, 0.0)?;
    for i in 0..layers {
        let p = format!("model.layers.{i}");
        for (n, o, k) in [
            ("q_proj", h * hd, d),
            ("k_proj", hkv * hd, d),
            ("v_proj", hkv * hd, d),
            ("o_proj", d, h * hd),
        ] {
            add(format!("{p}.self_attn.{n}.weight"), vec![o, k], 1.0 / (k as f32).sqrt(), 0.0)?;
        }
        add(format!("{p}.self_attn.q_norm.weight"), vec![hd], 0.3, 1.0)?;
        add(format!("{p}.self_attn.k_norm.weight"), vec![hd], 0.3, 1.0)?;
        add(format!("{p}.mlp.gate_proj.weight"), vec![f, d], 1.0 / (d as f32).sqrt(), 0.0)?;
        add(format!("{p}.mlp.up_proj.weight"), vec![f, d], 1.0 / (d as f32).sqrt(), 0.0)?;
        add(format!("{p}.mlp.down_proj.weight"), vec![d, f], 1.0 / (f as f32).sqrt(), 0.0)?;
        add(format!("{p}.input_layernorm.weight"), vec![d], 0.3, 1.0)?;
        add(format!("{p}.post_attention_layernorm.weight"), vec![d], 0.3, 1.0)?;
    }
    add("model.norm.weight".into(), vec![d], 0.3, 1.0)?;
    add("lm_head.weight".into(), vec![vocab, d], 1.0 / (d as f32).sqrt(), 0.0)?;
    LlamaModel::from_weights(config, &rustmlx::nn::Weights::from_arrays(wts), dev)
}

#[test]
fn paged_kv_pool_cow_fork_and_0ulp_gpu_cpu() -> Result<()> {
    // Unit-check BlockAllocator refcounts & CoW fork
    let mut alloc = BlockAllocator::new(4)?;
    let b0 = alloc.alloc()?;
    let b1 = alloc.alloc()?;
    assert_eq!(alloc.num_free(), 2);
    alloc.retain(b0)?;
    assert_eq!(alloc.refcount(b0), 2);
    let forked = alloc.cow_fork(b0)?;
    assert!(forked.is_some());
    assert_eq!(alloc.refcount(b0), 1);
    assert_eq!(alloc.cow_fork(b1)?, None);

    // End-to-end PagedKvPool CoW prefix sharing on GPU & CPU (0-ULP parity)
    let (layers, num_blocks, hkv, bs, hd) = (2usize, 16, 2, 4, 8);
    let k_pref = det_vec(11, hkv * 6 * hd, 0.5); // 6 tokens = 1 full block + 2 in partial tail block
    let v_pref = det_vec(12, hkv * 6 * hd, 0.5);
    let k_a = det_vec(13, hkv * 3 * hd, 0.5);
    let v_a = det_vec(14, hkv * 3 * hd, 0.5);
    let k_b = det_vec(15, hkv * 2 * hd, 0.5);
    let v_b = det_vec(16, hkv * 2 * hd, 0.5);

    type PoolBits = (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>);
    let run = |dev: Device| -> Result<PoolBits> {
        let mut pool = PagedKvPool::new(layers, num_blocks, hkv, bs, hd, Dtype::F32, dev)?;
        let mut s_pref = SeqBlocks::new();
        pool.prepare_append(&mut s_pref, 6)?;
        let kp = Array::from_slice(&k_pref, &[1, hkv, 6, hd], dev)?;
        let vp = Array::from_slice(&v_pref, &[1, hkv, 6, hd], dev)?;
        for l in 0..layers {
            pool.write_layer(l, &s_pref, &kp, &vp)?;
        }
        s_pref.len += 6;
        pool.eval()?;

        // Fork prefix into two independent sequences A and B
        let mut seq_a = s_pref.fork(&mut pool.alloc)?;
        let mut seq_b = s_pref.fork(&mut pool.alloc)?;
        s_pref.release(&mut pool.alloc)?;
        // Both share block 0 and tail block 1 (refcount == 2)
        assert_eq!(pool.alloc.refcount(seq_a.blocks[1]), 2);

        // Appending to A must CoW-fork tail block 1 without corrupting B!
        pool.prepare_append(&mut seq_a, 3)?;
        assert_ne!(seq_a.blocks[1], seq_b.blocks[1], "CoW fork must allocate fresh tail block");
        let ka = Array::from_slice(&k_a, &[1, hkv, 3, hd], dev)?;
        let va = Array::from_slice(&v_a, &[1, hkv, 3, hd], dev)?;
        for l in 0..layers {
            pool.write_layer(l, &seq_a, &ka, &va)?;
        }
        seq_a.len += 3;

        pool.prepare_append(&mut seq_b, 2)?;
        let kb = Array::from_slice(&k_b, &[1, hkv, 2, hd], dev)?;
        let vb = Array::from_slice(&v_b, &[1, hkv, 2, hd], dev)?;
        for l in 0..layers {
            pool.write_layer(l, &seq_b, &kb, &vb)?;
        }
        seq_b.len += 2;
        pool.eval()?;

        let (ga_k, ga_v) = pool.gather_layer(1, &seq_a)?;
        let (gb_k, gb_v) = pool.gather_layer(1, &seq_b)?;

        // Verify B's first 6 tokens still equal the original prefix 0-ULP!
        assert_eq!(gb_k.try_slice(2, 0, 6)?.to_bits()?, kp.to_bits()?);
        assert_eq!(gb_v.try_slice(2, 0, 6)?.to_bits()?, vp.to_bits()?);
        // Verify A's last 3 tokens equal ka/va 0-ULP!
        assert_eq!(ga_k.try_slice(2, 6, 9)?.to_bits()?, ka.to_bits()?);
        assert_eq!(ga_v.try_slice(2, 6, 9)?.to_bits()?, va.to_bits()?);

        let res = (ga_k.to_bits()?, ga_v.to_bits()?, gb_k.to_bits()?, gb_v.to_bits()?);
        seq_a.release(&mut pool.alloc)?;
        seq_b.release(&mut pool.alloc)?;
        assert_eq!(pool.alloc.num_free(), num_blocks, "all blocks must return to free list");
        Ok(res)
    };

    assert_eq!(run(Device::Gpu)?, run(Device::Cpu)?, "PagedKvPool GPU != CPU");
    Ok(())
}

#[test]
fn ragged_batch_decode_matches_single_sequence_0ulp_and_fast_parity() -> Result<()> {
    let prompts: [&[u32]; 4] = [&[1, 5, 9], &[2, 4, 6, 8, 10, 12, 14], &[3], &[7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43]];
    let step1 = [15u32, 21, 33, 45];
    let step2 = [16u32, 22, 34, 46];

    for dev in [Device::Gpu, Device::Cpu] {
        let model = tiny_gqa_model(dev)?;
        let mut caches_single: Vec<_> = (0..4).map(|_| model.new_cache()).collect();
        let mut caches_batch: Vec<_> = (0..4).map(|_| model.new_cache()).collect();

        // Prefill each slot to a different ragged offset (3, 7, 1, 11)
        for s in 0..4 {
            let _ = model.forward(prompts[s], &mut caches_single[s], true)?.to_bits()?;
            let _ = model.forward(prompts[s], &mut caches_batch[s], true)?.to_bits()?;
        }

        // Run 2 ragged B=4 decode steps and assert 0-ULP identity with 4 independent forwards
        for step_toks in [step1, step2] {
            let mut single_rows = Vec::with_capacity(4);
            for s in 0..4 {
                single_rows.push(model.forward(&[step_toks[s]], &mut caches_single[s], true)?);
            }
            let s_refs: Vec<&Array> = single_rows.iter().collect();
            let single_bits = Array::try_concatenate(&s_refs, 0)?.to_bits()?;

            let mut c_refs: Vec<_> = caches_batch.iter_mut().collect();
            let batch_bits = model.forward_batch_decode(&step_toks, &mut c_refs)?.to_bits()?;
            assert_eq!(batch_bits, single_bits, "B=4 ragged decode != single-seq on {dev:?}");
        }
    }

    // Verify ExecMode::Fast B=4 ragged decode matches Exact within tight tolerance
    let mut m_fast = tiny_gqa_model(Device::Gpu)?;
    m_fast.exec_mode = ExecMode::Fast;
    let m_exact = tiny_gqa_model(Device::Gpu)?;
    let mut cf: Vec<_> = (0..4).map(|_| m_fast.new_cache()).collect();
    let mut ce: Vec<_> = (0..4).map(|_| m_exact.new_cache()).collect();
    for s in 0..4 {
        let _ = m_fast.forward(prompts[s], &mut cf[s], true)?.to_bits()?;
        let _ = m_exact.forward(prompts[s], &mut ce[s], true)?.to_bits()?;
    }
    let mut cf_refs: Vec<_> = cf.iter_mut().collect();
    let mut ce_refs: Vec<_> = ce.iter_mut().collect();
    let lf = m_fast.forward_batch_decode(&step1, &mut cf_refs)?.to_vec()?;
    let le = m_exact.forward_batch_decode(&step1, &mut ce_refs)?.to_vec()?;
    let max_d = lf.iter().zip(le.iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_d < 1e-3, "Fast vs Exact B=4 ragged decode max_d={max_d}");
    Ok(())
}

fn write_tiny_qwen4_gguf(path: &std::path::Path) -> Result<()> {
    tiny_qwen4::write(path, &[])
}

#[test]
fn qwen4_hybrid_ragged_batch_decode_0ulp_and_fast_parity() -> Result<()> {
    let path = TmpPath::new("rustmlx-qwen4", "batch-decode.gguf");
    write_tiny_qwen4_gguf(&path)?;

    // 3 slots at ragged offsets (2, 5 with EOS=3, 9): exercises AllCausal + Gathered QSA in the same batch!
    let prompts: [&[u32]; 3] = [&[1, 5], &[2, 3, 7, 11, 13], &[4, 6, 8, 10, 12, 14, 16, 18, 20]];
    let steps: [[u32; 3]; 3] = [[9, 15, 21], [17, 3, 25], [27, 29, 31]];
    let capture_flags = [true, false, true];

    let run_res = (|| -> Result<()> {
        for dev in [Device::Gpu, Device::Cpu] {
            let model = rustmlx::gguf::Gguf::open(&path, dev)?.load_model()?;
            let mut caches_single: Vec<_> = (0..3).map(|_| model.new_cache()).collect();
            let mut caches_batch: Vec<_> = (0..3).map(|_| model.new_cache()).collect();
            for s in 0..3 {
                let _ = model.forward(prompts[s], &mut caches_single[s], true)?.to_bits()?;
                let _ = model.forward(prompts[s], &mut caches_batch[s], true)?.to_bits()?;
                rustmlx::qwen4::set_capture_res_hc_for_tests(&mut caches_single[s], capture_flags[s]);
                rustmlx::qwen4::set_capture_res_hc_for_tests(&mut caches_batch[s], capture_flags[s]);
            }

            for step_toks in steps {
                let mut single_rows = Vec::with_capacity(3);
                let mut single_hcs = Vec::with_capacity(3);
                for s in 0..3 {
                    single_rows.push(model.forward(&[step_toks[s]], &mut caches_single[s], true)?);
                    single_hcs.push(rustmlx::qwen4::take_last_res_hc_for_tests(&mut caches_single[s]));
                }
                let s_refs: Vec<&Array> = single_rows.iter().collect();
                let single_bits = Array::try_concatenate(&s_refs, 0)?.to_bits()?;

                let mut c_refs: Vec<_> = caches_batch.iter_mut().collect();
                let batch_bits = model.forward_batch_decode(&step_toks, &mut c_refs)?.to_bits()?;
                assert_eq!(batch_bits, single_bits, "Qwen4 B=3 ragged decode != single-seq on {dev:?}");

                for (s, single_hc) in single_hcs.into_iter().enumerate() {
                    let batch_hc = rustmlx::qwen4::take_last_res_hc_for_tests(&mut caches_batch[s]);
                    match (batch_hc, single_hc) {
                        (Some(bh), Some(sh)) => {
                            assert_eq!(bh.shape(), sh.shape());
                            assert_eq!(bh.to_bits()?, sh.to_bits()?, "Qwen4 captured res_hc mismatch slot {s} on {dev:?}");
                        }
                        (None, None) => assert!(!capture_flags[s]),
                        _ => panic!("Qwen4 captured res_hc presence mismatch on slot {s}"),
                    }
                }
            }
        }

        // Verify ExecMode::Fast B=3 ragged decode matches Exact within tight tolerance on GPU
        let mut m_fast = rustmlx::gguf::Gguf::open(&path, Device::Gpu)?.load_model()?;
        m_fast.exec_mode = ExecMode::Fast;
        let m_exact = rustmlx::gguf::Gguf::open(&path, Device::Gpu)?.load_model()?;
        let mut cf: Vec<_> = (0..3).map(|_| m_fast.new_cache()).collect();
        let mut ce: Vec<_> = (0..3).map(|_| m_exact.new_cache()).collect();
        for s in 0..3 {
            let _ = m_fast.forward(prompts[s], &mut cf[s], true)?.to_bits()?;
            let _ = m_exact.forward(prompts[s], &mut ce[s], true)?.to_bits()?;
        }
        let mut cf_refs: Vec<_> = cf.iter_mut().collect();
        let mut ce_refs: Vec<_> = ce.iter_mut().collect();
        let lf = m_fast.forward_batch_decode(&steps[0], &mut cf_refs)?.to_vec()?;
        let le = m_exact.forward_batch_decode(&steps[0], &mut ce_refs)?.to_vec()?;
        let max_d = lf.iter().zip(le.iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_d < 1e-2, "Qwen4 Fast vs Exact B=3 ragged decode max_d={max_d}");
        Ok(())
    })();

    let _ = std::fs::remove_file(&path);
    run_res
}

/// Ragged multi-token Qwen4 `forward_batch_tokens` (`[1, 4, 2, 3]`, `M_tot = 10`) with
/// `capture_spec_steps = true` + `truncate_speculative` rollback + MoE expert disagreement across
/// slots: asserts `0-ULP` bit-identity vs 4 independent `forward_speculative` calls on GPU & CPU,
/// plus tight `ExecMode::Fast` parity.
#[test]
fn qwen4_ragged_multi_token_spec_and_truncate_0ulp() -> Result<()> {
    let path = TmpPath::new("rustmlx-qwen4", "ragged-spec.gguf");
    write_tiny_qwen4_gguf(&path)?;

    // 4 slots at ragged offsets (2, 5 with EOS=3, 9, 12) exercising AllCausal + Gathered QSA
    // and distinct token sets so MoE router picks different experts across slots.
    let prompts: [&[u32]; 4] = [
        &[1, 5],
        &[2, 3, 7, 11, 13],
        &[4, 6, 8, 10, 12, 14, 16, 18, 20],
        &[31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11, 9],
    ];
    // Step 1 ragged lengths [1, 4, 2, 3] (M_tot = 10); Step 2 after rollback [2, 3, 1, 2] (M_tot = 8).
    let step1: [&[u32]; 4] = [&[9], &[15, 21, 3, 27], &[14, 18], &[25, 11, 6]];
    let step2: [&[u32]; 4] = [&[10, 12], &[22, 24, 26], &[19], &[7, 8]];

    let run_res = (|| -> Result<()> {
        for dev in [Device::Gpu, Device::Cpu] {
            let model = rustmlx::gguf::Gguf::open(&path, dev)?.load_model()?;
            let mut caches_single: Vec<_> = (0..4).map(|_| model.new_cache()).collect();
            let mut caches_batch: Vec<_> = (0..4).map(|_| model.new_cache()).collect();
            for s in 0..4 {
                let _ = model.forward(prompts[s], &mut caches_single[s], true)?.to_bits()?;
                let _ = model.forward(prompts[s], &mut caches_batch[s], true)?.to_bits()?;
                rustmlx::qwen4::set_capture_res_hc_for_tests(&mut caches_single[s], true);
                rustmlx::qwen4::set_capture_res_hc_for_tests(&mut caches_batch[s], true);
            }

            let base_lens: Vec<usize> = caches_batch.iter().map(|c| c.len()).collect();

            // Step 1: ragged [1, 4, 2, 3] with capture_spec_steps = true.
            let mut single_rows = Vec::with_capacity(4);
            let mut single_hcs = Vec::with_capacity(4);
            for s in 0..4 {
                single_rows.push(caches_single[s].forward_speculative(&model, step1[s])?);
                single_hcs.push(rustmlx::qwen4::take_last_res_hc_for_tests(&mut caches_single[s]));
            }
            let s_refs: Vec<&Array> = single_rows.iter().collect();
            let single_bits = Array::try_concatenate(&s_refs, 0)?.to_bits()?;

            let mut c_refs: Vec<_> = caches_batch.iter_mut().collect();
            let batch_bits = model.forward_batch_tokens(&step1, &mut c_refs, true)?.to_bits()?;
            assert_eq!(batch_bits, single_bits, "Qwen4 ragged step1 != single-seq on {dev:?}");

            for (s, sh) in single_hcs.into_iter().enumerate() {
                let bh = rustmlx::qwen4::take_last_res_hc_for_tests(&mut caches_batch[s]).unwrap();
                let sh = sh.unwrap();
                assert_eq!(bh.shape(), sh.shape());
                assert_eq!(bh.to_bits()?, sh.to_bits()?, "Qwen4 ragged step1 res_hc slot {s} on {dev:?}");
            }

            // Rewind slot 1 (keep base+2 of 4), slot 3 (keep base+1 of 3); accept all on slots 0 & 2.
            caches_single[1].truncate_speculative(base_lens[1] + 2)?;
            caches_batch[1].truncate_speculative(base_lens[1] + 2)?;
            caches_single[3].truncate_speculative(base_lens[3] + 1)?;
            caches_batch[3].truncate_speculative(base_lens[3] + 1)?;
            caches_single[2].clear_speculative();
            caches_batch[2].clear_speculative();

            // Step 2: verify post-rollback caches stay 0-ULP bit-identical!
            let mut single_rows2 = Vec::with_capacity(4);
            for s in 0..4 {
                single_rows2.push(caches_single[s].forward_speculative(&model, step2[s])?);
            }
            let s_refs2: Vec<&Array> = single_rows2.iter().collect();
            let single_bits2 = Array::try_concatenate(&s_refs2, 0)?.to_bits()?;
            let mut c_refs2: Vec<_> = caches_batch.iter_mut().collect();
            let batch_bits2 = model.forward_batch_tokens(&step2, &mut c_refs2, true)?.to_bits()?;
            assert_eq!(batch_bits2, single_bits2, "Qwen4 post-truncate step2 != single-seq on {dev:?}");
        }

        // Verify ExecMode::Fast ragged [1, 4, 2, 3] matches Exact within tight tolerance on GPU.
        let mut m_fast = rustmlx::gguf::Gguf::open(&path, Device::Gpu)?.load_model()?;
        m_fast.exec_mode = ExecMode::Fast;
        let m_exact = rustmlx::gguf::Gguf::open(&path, Device::Gpu)?.load_model()?;
        let mut cf: Vec<_> = (0..4).map(|_| m_fast.new_cache()).collect();
        let mut ce: Vec<_> = (0..4).map(|_| m_exact.new_cache()).collect();
        for s in 0..4 {
            let _ = m_fast.forward(prompts[s], &mut cf[s], true)?.to_bits()?;
            let _ = m_exact.forward(prompts[s], &mut ce[s], true)?.to_bits()?;
        }
        let mut cf_refs: Vec<_> = cf.iter_mut().collect();
        let mut ce_refs: Vec<_> = ce.iter_mut().collect();
        let lf = m_fast.forward_batch_tokens(&step1, &mut cf_refs, true)?.to_vec()?;
        let le = m_exact.forward_batch_tokens(&step1, &mut ce_refs, true)?.to_vec()?;
        let max_d = lf.iter().zip(le.iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_d < 1e-2, "Qwen4 Fast vs Exact ragged [1,4,2,3] max_d={max_d}");
        Ok(())
    })();

    let _ = std::fs::remove_file(&path);
    run_res
}

/// A rank-4 LoRA adapter on every adaptable projection of `model` (attention q/k/v/o, the Gated
/// DeltaNet `in_proj_*`/`out_proj`, MoE experts and shared expert) with random non-zero `B`.
fn random_full_adapter(model: &LlamaModel, seed: u64) -> Result<rustmlx::lora::LoraAdapter> {
    let names = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];
    let gdn = ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"];
    let cfg = rustmlx::lora::LoraConfig {
        r: 4,
        alpha: 8.0,
        target_modules: rustmlx::lora::Targets::Modules(names.iter().chain(&gdn).map(|s| s.to_string()).collect()),
        seed,
        ..rustmlx::lora::LoraConfig::default()
    };
    let mut ad = rustmlx::lora::LoraAdapter::new(model, cfg)?;
    let params = ad
        .params()
        .iter()
        .enumerate()
        .map(|(k, p)| if k % 2 == 1 { Array::from_slice(&det_vec(seed + k as u64, p.size(), 0.4), p.shape(), p.device()) } else { Ok(p.clone()) })
        .collect::<Result<Vec<_>>>()?;
    ad.set_params(params)?;
    Ok(ad)
}

/// Qwen4 hybrid (Gated DeltaNet + QSA attention + MoE + PLE) batched decode under one shared
/// LoRA adapter on every projection: the native batched path (fused GDN batch kernels) stays on,
/// and B=3 single-token steps plus a ragged `[1, 4, 2, 3]` speculative step are `0-ULP` equal to
/// the single-slot forwards on GPU and CPU, and GPU == CPU.
#[test]
fn qwen4_hybrid_adapted_batch_decode_0ulp() -> Result<()> {
    let path = std::env::temp_dir().join(format!("rustmlx-qwen4-lora-batch-{}.gguf", std::process::id()));
    write_tiny_qwen4_gguf(&path)?;
    let prompts: [&[u32]; 4] = [&[1, 5], &[2, 3, 7, 11, 13], &[4, 6, 8, 10, 12, 14, 16, 18, 20], &[31, 29, 27, 25, 23, 21]];
    let steps: [[u32; 4]; 2] = [[9, 15, 21, 22], [17, 3, 25, 26]];
    let spec: [&[u32]; 4] = [&[9], &[15, 21, 3, 27], &[14, 18], &[25, 11, 6]];
    let run = |dev: Device| -> Result<Vec<u32>> {
        let model = rustmlx::gguf::Gguf::open(&path, dev)?.load_model()?;
        let ad = random_full_adapter(&model, 77)?;
        let mut base_cache = model.new_cache();
        let base = model.forward(prompts[1], &mut base_cache, true)?.to_bits()?;
        let _g = rustmlx::lora::override_adapter(Some(std::sync::Arc::new(ad)));
        assert!(model.supports_batch_decode(), "an active adapter keeps Qwen4's native batched decode");
        let mut single: Vec<_> = (0..4).map(|_| model.new_cache()).collect();
        let mut batch: Vec<_> = (0..4).map(|_| model.new_cache()).collect();
        for s in 0..4 {
            let lg = model.forward(prompts[s], &mut single[s], true)?.to_bits()?;
            if s == 1 {
                assert_ne!(lg, base, "the adapter must change the logits");
            }
            model.forward(prompts[s], &mut batch[s], true)?.to_bits()?;
        }
        let mut out = Vec::new();
        for (k, st) in steps.iter().enumerate() {
            let b = 3 + k; // B = 3, then B = 4
            let rows: Vec<Array> = (0..b).map(|s| model.forward(&[st[s]], &mut single[s], true)).collect::<Result<_>>()?;
            let want = Array::try_concatenate(&rows.iter().collect::<Vec<_>>(), 0)?.to_bits()?;
            let mut refs: Vec<_> = batch.iter_mut().take(b).collect();
            let got = model.forward_batch_decode(&st[..b], &mut refs)?.to_bits()?;
            assert_eq!(got, want, "Qwen4 adapted B={b} decode != single-slot on {dev:?}");
            out.extend(got);
        }
        // slot 3 skipped step 0: catch it up so all four caches are in step again
        model.forward(&[steps[0][3]], &mut single[3], true)?.to_bits()?;
        let mut one: Vec<_> = batch.iter_mut().skip(3).collect();
        model.forward_batch_decode(&steps[0][3..], &mut one)?.to_bits()?;
        let rows: Vec<Array> = (0..4).map(|s| single[s].forward_speculative(&model, spec[s])).collect::<Result<_>>()?;
        let want = Array::try_concatenate(&rows.iter().collect::<Vec<_>>(), 0)?.to_bits()?;
        let mut refs: Vec<_> = batch.iter_mut().collect();
        let got = model.forward_batch_tokens(&spec, &mut refs, true)?.to_bits()?;
        assert_eq!(got, want, "Qwen4 adapted ragged speculative step != single-slot on {dev:?}");
        out.extend(got);
        Ok(out)
    };
    let res = (|| -> Result<()> {
        let gpu = run(Device::Gpu)?;
        assert_eq!(gpu, run(Device::Cpu)?, "Qwen4 adapted batched decode GPU != CPU");
        Ok(())
    })();
    let _ = std::fs::remove_file(&path);
    res
}
