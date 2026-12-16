//! Integration tests for Plan E refcounted [`PagedKvPool`] (CoW prefix sharing, `0-ULP` GPU == CPU)
//! and ragged `B > 1` [`LlamaModel::forward_batch_decode`] (`0-ULP` equivalence with independent
//! single-sequence `forward` under `ExecMode::Exact`, plus `ExecMode::Fast` parity).

use reference::rng::Rng;
use rustmlx::kvcache::{BlockAllocator, PagedKvPool, SeqBlocks};
use rustmlx::nn::LlamaModel;
use rustmlx::{Array, Device, Dtype, ExecMode, Result};
use std::collections::HashMap;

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
    use rustmlx::gguf::{ArrayValue, GgmlType, Value};
    use rustmlx::gguf_write::{GgufWriter, TensorSpec};

    struct GT {
        name: String,
        ty: GgmlType,
        dims: Vec<usize>,
        data: Vec<u8>,
    }
    let gt = |name: &str, v: &[f32], shape: &[usize], ty: GgmlType| -> Result<GT> {
        let last = shape.last().copied().unwrap_or(1);
        let data = match ty {
            GgmlType::F32 => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            GgmlType::F16 => v.iter().flat_map(|&x| (reference::dtype::Dtype::F16.store(x) as u16).to_le_bytes()).collect(),
            GgmlType::BF16 => v.iter().flat_map(|&x| (reference::dtype::Dtype::BF16.store(x) as u16).to_le_bytes()).collect(),
            t => rustmlx::gguf_quantize::encode(t, v, last, 1, None)?,
        };
        Ok(GT { name: name.into(), ty, dims: shape.iter().rev().copied().collect(), data })
    };

    let (d, v, layers) = (64usize, 64usize, 4usize);
    let (h, hkv, hd, rotary) = (4usize, 2usize, 32usize, 16usize);
    let (hk, hv, dk, dv, kc) = (2usize, 4usize, 32usize, 32usize, 4usize);
    let conv_dim = 2 * hk * dk + hv * dv;
    let (hc, lr) = (4usize, 32usize);
    let hc_dim = hc * d;
    let (ne, top_e, exp_ff) = (4usize, 2usize, 32usize);
    let (idx_h, idx_d, idx_topk, kpool) = (2usize, 32usize, 4usize, 2usize);
    let (ple_layer, ngram, h_per, ple_hd, ple_k, eos) = (1usize, 3usize, 1usize, 32usize, 4usize, 3u32);

    let seed = std::cell::Cell::new(0x5157_454e_3401u64);
    let rvec = |n: usize, scale: f32| -> Vec<f32> {
        let s = seed.get().wrapping_add(1);
        seed.set(s);
        det_vec(s, n, scale)
    };
    let nvec = |n: usize| -> Vec<f32> {
        rvec(n, 0.2).into_iter().map(|x| 1.0 + x).collect()
    };

    let mut ts = vec![
        gt("token_embd.weight", &rvec(v * d, 0.5), &[v, d], GgmlType::Q8_0)?,
        gt("output.weight", &rvec(v * d, 0.4), &[v, d], GgmlType::Q8_0)?,
        gt("output_hc_norm.weight", &nvec(hc_dim), &[hc_dim], GgmlType::F32)?,
        gt("output_hc_down.weight", &rvec(lr * hc_dim, 0.3), &[lr, hc_dim], GgmlType::Q6_K)?,
        gt("output_hc_up.weight", &rvec(hc_dim * lr, 0.3), &[hc_dim, lr], GgmlType::Q8_0)?,
        gt("per_layer_token_embd.weight", &rvec(128 * ple_hd, 0.5), &[128, ple_hd], GgmlType::Q8_0)?,
    ];
    for i in 0..layers {
        let is_lin = i != 3;
        ts.push(gt(&format!("blk.{i}.hc_attn_norm.weight"), &nvec(hc_dim), &[hc_dim], GgmlType::F32)?);
        ts.push(gt(&format!("blk.{i}.hc_attn_down_inject.weight"), &rvec((lr + hc) * hc_dim, 0.25), &[lr + hc, hc_dim], GgmlType::Q6_K)?);
        ts.push(gt(&format!("blk.{i}.hc_attn_up.weight"), &rvec(hc_dim * lr, 0.25), &[hc_dim, lr], GgmlType::Q8_0)?);
        ts.push(gt(&format!("blk.{i}.hc_ffn_norm.weight"), &nvec(hc_dim), &[hc_dim], GgmlType::F32)?);
        ts.push(gt(&format!("blk.{i}.hc_ffn_down_inject.weight"), &rvec((lr + hc) * hc_dim, 0.25), &[lr + hc, hc_dim], GgmlType::Q6_K)?);
        ts.push(gt(&format!("blk.{i}.hc_ffn_up.weight"), &rvec(hc_dim * lr, 0.25), &[hc_dim, lr], GgmlType::Q8_0)?);
        if is_lin {
            ts.push(gt(&format!("blk.{i}.attn_qkv_gate.weight"), &rvec((conv_dim + hv * dv) * d, 0.25), &[conv_dim + hv * dv, d], GgmlType::Q8_0)?);
            ts.push(gt(&format!("blk.{i}.ssm_beta_alpha.weight"), &rvec(2 * hv * d, 0.25), &[2 * hv, d], GgmlType::Q8_0)?);
            ts.push(gt(&format!("blk.{i}.ssm_conv1d.weight"), &rvec(conv_dim * kc, 0.3), &[conv_dim, kc], GgmlType::F32)?);
            ts.push(gt(&format!("blk.{i}.ssm_dt.bias"), &rvec(hv, 0.2), &[hv], GgmlType::F32)?);
            let neg_a: Vec<f32> = (0..hv).map(|j| -0.5 - 0.1 * j as f32).collect();
            ts.push(gt(&format!("blk.{i}.ssm_a"), &neg_a, &[hv], GgmlType::F32)?);
            ts.push(gt(&format!("blk.{i}.ssm_norm.weight"), &nvec(dv), &[dv], GgmlType::F32)?);
            ts.push(gt(&format!("blk.{i}.ssm_out.weight"), &rvec(d * hv * dv, 0.25), &[d, hv * dv], GgmlType::Q8_0)?);
        } else {
            ts.push(gt(&format!("blk.{i}.attn_q.weight"), &rvec(h * hd * 2 * d, 0.25), &[h * hd * 2, d], GgmlType::Q8_0)?);
            ts.push(gt(&format!("blk.{i}.attn_k.weight"), &rvec(hkv * hd * d, 0.25), &[hkv * hd, d], GgmlType::Q8_0)?);
            ts.push(gt(&format!("blk.{i}.attn_v.weight"), &rvec(hkv * hd * d, 0.25), &[hkv * hd, d], GgmlType::Q8_0)?);
            ts.push(gt(&format!("blk.{i}.attn_output.weight"), &rvec(d * h * hd, 0.25), &[d, h * hd], GgmlType::Q8_0)?);
            ts.push(gt(&format!("blk.{i}.attn_q_norm.weight"), &nvec(hd), &[hd], GgmlType::F32)?);
            ts.push(gt(&format!("blk.{i}.attn_k_norm.weight"), &nvec(hd), &[hd], GgmlType::F32)?);
            ts.push(gt(&format!("blk.{i}.indexer.q_proj.weight"), &rvec(idx_h * idx_d * d, 0.3), &[idx_h * idx_d, d], GgmlType::BF16)?);
            ts.push(gt(&format!("blk.{i}.indexer.k_proj.weight"), &rvec(idx_d * d, 0.3), &[idx_d, d], GgmlType::BF16)?);
            ts.push(gt(&format!("blk.{i}.indexer.q_norm.weight"), &nvec(idx_d), &[idx_d], GgmlType::F32)?);
            ts.push(gt(&format!("blk.{i}.indexer.k_norm.weight"), &nvec(idx_d), &[idx_d], GgmlType::F32)?);
        }
        if i == ple_layer {
            ts.push(gt(&format!("blk.{i}.ple_key.weight"), &rvec(hc_dim * d, 0.3), &[hc_dim, d], GgmlType::BF16)?);
            ts.push(gt(&format!("blk.{i}.ple_value.weight"), &rvec(d * d, 0.3), &[d, d], GgmlType::BF16)?);
            ts.push(gt(&format!("blk.{i}.ple_norm_key.weight"), &nvec(hc_dim), &[hc_dim], GgmlType::F32)?);
            ts.push(gt(&format!("blk.{i}.ple_norm_query.weight"), &nvec(hc_dim), &[hc_dim], GgmlType::F32)?);
            ts.push(gt(&format!("blk.{i}.ple_norm_conv.weight"), &nvec(hc_dim), &[hc_dim], GgmlType::F32)?);
            ts.push(gt(&format!("blk.{i}.ple_conv1d.weight"), &rvec(hc_dim * ple_k, 0.3), &[hc_dim, ple_k], GgmlType::F16)?);
        }
        ts.push(gt(&format!("blk.{i}.ffn_gate_inp.weight"), &rvec(ne * d, 0.3), &[ne, d], GgmlType::F32)?);
        ts.push(gt(&format!("blk.{i}.ffn_gate_exps.weight"), &rvec(ne * exp_ff * d, 0.25), &[ne, exp_ff, d], GgmlType::Q8_0)?);
        ts.push(gt(&format!("blk.{i}.ffn_up_exps.weight"), &rvec(ne * exp_ff * d, 0.25), &[ne, exp_ff, d], GgmlType::Q8_0)?);
        ts.push(gt(&format!("blk.{i}.ffn_down_exps.weight"), &rvec(ne * d * exp_ff, 0.25), &[ne, d, exp_ff], GgmlType::Q8_0)?);
        ts.push(gt(&format!("blk.{i}.ffn_gate_inp_shexp.weight"), &rvec(d, 0.3), &[d], GgmlType::F32)?);
        ts.push(gt(&format!("blk.{i}.ffn_gate_shexp.weight"), &rvec(exp_ff * d, 0.25), &[exp_ff, d], GgmlType::Q8_0)?);
        ts.push(gt(&format!("blk.{i}.ffn_up_shexp.weight"), &rvec(exp_ff * d, 0.25), &[exp_ff, d], GgmlType::Q8_0)?);
        ts.push(gt(&format!("blk.{i}.ffn_down_shexp.weight"), &rvec(d * exp_ff, 0.25), &[d, exp_ff], GgmlType::Q8_0)?);
    }

    let u = |x: usize| Value::U32(x as u32);
    let md = vec![
        ("general.architecture".into(), Value::String("qwen4exp".into())),
        ("qwen4exp.block_count".into(), u(layers)),
        ("qwen4exp.embedding_length".into(), u(d)),
        ("qwen4exp.vocab_size".into(), u(v)),
        ("qwen4exp.attention.head_count".into(), u(h)),
        ("qwen4exp.attention.head_count_kv".into(), u(hkv)),
        ("qwen4exp.attention.key_length".into(), u(hd)),
        ("qwen4exp.attention.value_length".into(), u(hd)),
        ("qwen4exp.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("qwen4exp.rope.dimension_count".into(), u(rotary)),
        ("qwen4exp.rope.freq_base".into(), Value::F32(10_000_000.0)),
        ("qwen4exp.attention.recurrent_layers".into(), Value::Array(ArrayValue::Bool(vec![true, true, true, false]))),
        ("qwen4exp.ssm.conv_kernel".into(), u(kc)),
        ("qwen4exp.ssm.state_size".into(), u(dk)),
        ("qwen4exp.ssm.group_count".into(), u(hk)),
        ("qwen4exp.ssm.time_step_rank".into(), u(hv)),
        ("qwen4exp.ssm.inner_size".into(), u(hv * dv)),
        ("qwen4exp.expert_count".into(), u(ne)),
        ("qwen4exp.expert_used_count".into(), u(top_e)),
        ("qwen4exp.expert_feed_forward_length".into(), u(exp_ff)),
        ("qwen4exp.expert_shared_feed_forward_length".into(), u(exp_ff)),
        ("qwen4exp.expert_weights_norm".into(), Value::Bool(true)),
        ("qwen4exp.hyper_connection.count".into(), u(hc)),
        ("qwen4exp.hyper_connection.low_rank".into(), u(lr)),
        ("qwen4exp.attention.indexer.head_count".into(), u(idx_h)),
        ("qwen4exp.attention.indexer.key_length".into(), u(idx_d)),
        ("qwen4exp.attention.indexer.top_k".into(), u(idx_topk)),
        ("qwen4exp.attention.compress_ratios".into(), Value::Array(ArrayValue::U32(vec![0, 0, 0, kpool as u32]))),
        ("qwen4exp.ple.layers".into(), Value::Array(ArrayValue::U32(vec![ple_layer as u32]))),
        ("qwen4exp.ple.ngram_size".into(), u(ngram)),
        ("qwen4exp.ple.heads_per_ngram".into(), u(h_per)),
        ("qwen4exp.ple.conv_kernel".into(), u(ple_k)),
        ("qwen4exp.ple.eos_token_id".into(), u(eos as usize)),
        ("qwen4exp.embedding_length_per_layer_input".into(), u(ple_hd)),
        ("qwen4exp.ple.layer_multipliers".into(), Value::Array(ArrayValue::U64(vec![4354685564936845355, 1609587929392839161, 10847521540075878493]))),
        ("qwen4exp.ple.head_offsets".into(), Value::Array(ArrayValue::U64(vec![0, 64]))),
        ("qwen4exp.ple.head_vocab_sizes".into(), Value::Array(ArrayValue::U64(vec![64, 64]))),
    ];
    let specs: Vec<_> = ts.iter().map(|t| TensorSpec { name: t.name.clone(), ty: t.ty, dims: t.dims.clone() }).collect();
    let f = std::io::BufWriter::new(
        std::fs::File::create(path).map_err(|e| rustmlx::Error::Io(e.to_string()))?,
    );
    let mut w = GgufWriter::new(f, &md, specs)?;
    for t in &ts {
        w.write_tensor(&t.data)?;
    }
    w.finish()?;
    Ok(())
}

#[test]
fn qwen4_hybrid_ragged_batch_decode_0ulp_and_fast_parity() -> Result<()> {
    let path = std::env::temp_dir().join(format!("rustmlx-qwen4-batch-decode-{}.gguf", std::process::id()));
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
    let path = std::env::temp_dir().join(format!("rustmlx-qwen4-ragged-spec-{}.gguf", std::process::id()));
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
