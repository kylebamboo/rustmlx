use super::*;
use rustmlx::finetune::{FullTrainConfig, FullTrainer};
use rustmlx::gguf::{Arch, ArrayValue, Gguf, Value};
use rustmlx::gguf_write::{GgufWriter, TensorSpec};
use rustmlx::kvcache::KvQuant;
use rustmlx::lora::{Batch, LoraAdapter, LoraConfig, LoraTrainer, completion_mask};
use rustmlx::{AttnImpl, Error};
use std::path::{Path, PathBuf};

#[derive(Clone)]
struct GTensor {
    name: String,
    ty: GgmlType,
    dims: Vec<usize>,
    data: Vec<u8>,
}

fn gt(name: &str, v: &[f32], shape: &[usize], ty: GgmlType) -> GTensor {
    let data = match ty {
        GgmlType::F32 => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        GgmlType::F16 => v.iter().flat_map(|&x| (reference::dtype::Dtype::F16.store(x) as u16).to_le_bytes()).collect(),
        GgmlType::BF16 => v.iter().flat_map(|&x| (reference::dtype::Dtype::BF16.store(x) as u16).to_le_bytes()).collect(),
        t => rustmlx::gguf_quantize::encode(t, v, *shape.last().unwrap(), 1, None).unwrap(),
    };
    GTensor { name: name.into(), ty, dims: shape.iter().rev().copied().collect(), data }
}

fn write_gguf_at(path: &Path, md: &[(String, Value)], ts: &[GTensor]) {
    let specs = ts.iter().map(|t| TensorSpec { name: t.name.clone(), ty: t.ty, dims: t.dims.clone() }).collect();
    let f = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    let mut w = GgufWriter::new(f, md, specs).unwrap();
    for t in ts {
        w.write_tensor(&t.data).unwrap();
    }
    w.finish().unwrap();
}

struct SynthSplit {
    p1: PathBuf,
    md1: Vec<(String, Value)>,
    s1_ts: Vec<GTensor>,
    s2_ts: Vec<GTensor>,
}

/// Build a synthetic 2-shard split `qwen4exp` GGUF in `dir` (`stem-00001-of-00002.gguf` + shard 2
/// holding `Q8_0` `per_layer_token_embd.weight`). Dimensions are multiples of 256 where `Q6_K` is
/// used and multiples of 32 everywhere else.
fn write_synth_qwen4_split(dir: &Path, stem: &str) -> SynthSplit {
    let (d, v, layers, mtp) = (64usize, 64usize, 4usize, 1usize);
    let (h, hkv, hd, rotary) = (4usize, 2usize, 32usize, 16usize);
    let (hk, hv, dk, dv, kc) = (2usize, 4usize, 32usize, 32usize, 4usize);
    let conv_dim = 2 * hk * dk + hv * dv; // 256
    let (hc, lr) = (4usize, 32usize);
    let hc_dim = hc * d; // 256
    let (ne, top_e, exp_ff) = (4usize, 2usize, 32usize);
    let (idx_h, idx_d, idx_topk, kpool) = (2usize, 32usize, 4usize, 2usize);
    let (ple_layer, ngram, h_per, ple_hd, ple_k, eos) = (1usize, 3usize, 1usize, 32usize, 4usize, 3u32);
    // n_heads = (3 - 1) * 1 = 2; 2 * 32 = 64 == d

    let mut rng = Rng(0x5157_454e_3400);
    let norm_vec = |r: &mut Rng, n: usize| -> Vec<f32> { r.vec(n, 0.2).into_iter().map(|x| 1.0 + x).collect() };

    let mut s1_ts = vec![
        gt("token_embd.weight", &rng.vec(v * d, 0.5), &[v, d], GgmlType::Q8_0),
        gt("output.weight", &rng.vec(v * d, 0.4), &[v, d], GgmlType::Q8_0),
        gt("output_hc_norm.weight", &norm_vec(&mut rng, hc_dim), &[hc_dim], GgmlType::F32),
        gt("output_hc_down.weight", &rng.vec(lr * hc_dim, 0.3), &[lr, hc_dim], GgmlType::Q6_K),
        gt("output_hc_up.weight", &rng.vec(hc_dim * lr, 0.3), &[hc_dim, lr], GgmlType::Q8_0),
    ];

    for i in 0..(layers + mtp) {
        let is_mtp = i >= layers;
        let is_lin = !is_mtp && i != 3;
        s1_ts.push(gt(&format!("blk.{i}.hc_attn_norm.weight"), &norm_vec(&mut rng, hc_dim), &[hc_dim], GgmlType::F32));
        s1_ts.push(gt(&format!("blk.{i}.hc_attn_down_inject.weight"), &rng.vec((lr + hc) * hc_dim, 0.25), &[lr + hc, hc_dim], GgmlType::Q6_K));
        s1_ts.push(gt(&format!("blk.{i}.hc_attn_up.weight"), &rng.vec(hc_dim * lr, 0.25), &[hc_dim, lr], GgmlType::Q8_0));
        s1_ts.push(gt(&format!("blk.{i}.hc_ffn_norm.weight"), &norm_vec(&mut rng, hc_dim), &[hc_dim], GgmlType::F32));
        s1_ts.push(gt(&format!("blk.{i}.hc_ffn_down_inject.weight"), &rng.vec((lr + hc) * hc_dim, 0.25), &[lr + hc, hc_dim], GgmlType::Q6_K));
        s1_ts.push(gt(&format!("blk.{i}.hc_ffn_up.weight"), &rng.vec(hc_dim * lr, 0.25), &[hc_dim, lr], GgmlType::Q8_0));

        if is_lin {
            s1_ts.push(gt(&format!("blk.{i}.attn_qkv_gate.weight"), &rng.vec((conv_dim + hv * dv) * d, 0.25), &[conv_dim + hv * dv, d], GgmlType::Q8_0));
            s1_ts.push(gt(&format!("blk.{i}.ssm_beta_alpha.weight"), &rng.vec(2 * hv * d, 0.25), &[2 * hv, d], GgmlType::Q8_0));
            s1_ts.push(gt(&format!("blk.{i}.ssm_conv1d.weight"), &rng.vec(conv_dim * kc, 0.3), &[conv_dim, kc], GgmlType::F32));
            s1_ts.push(gt(&format!("blk.{i}.ssm_dt.bias"), &rng.vec(hv, 0.2), &[hv], GgmlType::F32));
            let neg_a: Vec<f32> = (0..hv).map(|h| -0.5 - 0.1 * h as f32).collect();
            s1_ts.push(gt(&format!("blk.{i}.ssm_a"), &neg_a, &[hv], GgmlType::F32));
            s1_ts.push(gt(&format!("blk.{i}.ssm_norm.weight"), &norm_vec(&mut rng, dv), &[dv], GgmlType::F32));
            s1_ts.push(gt(&format!("blk.{i}.ssm_out.weight"), &rng.vec(d * hv * dv, 0.25), &[d, hv * dv], GgmlType::Q8_0));
        } else {
            s1_ts.push(gt(&format!("blk.{i}.attn_q.weight"), &rng.vec(h * hd * 2 * d, 0.25), &[h * hd * 2, d], GgmlType::Q8_0));
            s1_ts.push(gt(&format!("blk.{i}.attn_k.weight"), &rng.vec(hkv * hd * d, 0.25), &[hkv * hd, d], GgmlType::Q8_0));
            s1_ts.push(gt(&format!("blk.{i}.attn_v.weight"), &rng.vec(hkv * hd * d, 0.25), &[hkv * hd, d], GgmlType::Q8_0));
            s1_ts.push(gt(&format!("blk.{i}.attn_output.weight"), &rng.vec(d * h * hd, 0.25), &[d, h * hd], GgmlType::Q8_0));
            s1_ts.push(gt(&format!("blk.{i}.attn_q_norm.weight"), &norm_vec(&mut rng, hd), &[hd], GgmlType::F32));
            s1_ts.push(gt(&format!("blk.{i}.attn_k_norm.weight"), &norm_vec(&mut rng, hd), &[hd], GgmlType::F32));
            s1_ts.push(gt(&format!("blk.{i}.indexer.q_proj.weight"), &rng.vec(idx_h * idx_d * d, 0.3), &[idx_h * idx_d, d], GgmlType::BF16));
            s1_ts.push(gt(&format!("blk.{i}.indexer.k_proj.weight"), &rng.vec(idx_d * d, 0.3), &[idx_d, d], GgmlType::BF16));
            s1_ts.push(gt(&format!("blk.{i}.indexer.q_norm.weight"), &norm_vec(&mut rng, idx_d), &[idx_d], GgmlType::F32));
            s1_ts.push(gt(&format!("blk.{i}.indexer.k_norm.weight"), &norm_vec(&mut rng, idx_d), &[idx_d], GgmlType::F32));
        }

        if !is_mtp && i == ple_layer {
            s1_ts.push(gt(&format!("blk.{i}.ple_key.weight"), &rng.vec(hc_dim * d, 0.3), &[hc_dim, d], GgmlType::BF16));
            s1_ts.push(gt(&format!("blk.{i}.ple_value.weight"), &rng.vec(d * d, 0.3), &[d, d], GgmlType::BF16));
            s1_ts.push(gt(&format!("blk.{i}.ple_norm_key.weight"), &norm_vec(&mut rng, hc_dim), &[hc_dim], GgmlType::F32));
            s1_ts.push(gt(&format!("blk.{i}.ple_norm_query.weight"), &norm_vec(&mut rng, hc_dim), &[hc_dim], GgmlType::F32));
            s1_ts.push(gt(&format!("blk.{i}.ple_norm_conv.weight"), &norm_vec(&mut rng, hc_dim), &[hc_dim], GgmlType::F32));
            s1_ts.push(gt(&format!("blk.{i}.ple_conv1d.weight"), &rng.vec(hc_dim * ple_k, 0.3), &[hc_dim, ple_k], GgmlType::F16));
        }

        s1_ts.push(gt(&format!("blk.{i}.ffn_gate_inp.weight"), &rng.vec(ne * d, 0.3), &[ne, d], GgmlType::F32));
        s1_ts.push(gt(&format!("blk.{i}.ffn_gate_exps.weight"), &rng.vec(ne * exp_ff * d, 0.25), &[ne, exp_ff, d], GgmlType::Q8_0));
        s1_ts.push(gt(&format!("blk.{i}.ffn_up_exps.weight"), &rng.vec(ne * exp_ff * d, 0.25), &[ne, exp_ff, d], GgmlType::Q8_0));
        s1_ts.push(gt(&format!("blk.{i}.ffn_down_exps.weight"), &rng.vec(ne * d * exp_ff, 0.25), &[ne, d, exp_ff], GgmlType::Q8_0));
        s1_ts.push(gt(&format!("blk.{i}.ffn_gate_inp_shexp.weight"), &rng.vec(d, 0.3), &[d], GgmlType::F32));
        s1_ts.push(gt(&format!("blk.{i}.ffn_gate_shexp.weight"), &rng.vec(exp_ff * d, 0.25), &[exp_ff, d], GgmlType::Q8_0));
        s1_ts.push(gt(&format!("blk.{i}.ffn_up_shexp.weight"), &rng.vec(exp_ff * d, 0.25), &[exp_ff, d], GgmlType::Q8_0));
        s1_ts.push(gt(&format!("blk.{i}.ffn_down_shexp.weight"), &rng.vec(d * exp_ff, 0.25), &[d, exp_ff], GgmlType::Q8_0));

        if is_mtp {
            s1_ts.push(gt(&format!("blk.{i}.nextn.eh_proj.weight"), &rng.vec(d * 2 * d, 0.2), &[d, 2 * d], GgmlType::Q8_0));
        }
    }

    let s2_ts = vec![gt("per_layer_token_embd.weight", &rng.vec(128 * ple_hd, 0.5), &[128, ple_hd], GgmlType::Q8_0)];
    let total_tensors = s1_ts.len() + s2_ts.len();
    let u = |x: usize| Value::U32(x as u32);
    let md1 = vec![
        ("general.architecture".into(), Value::String("qwen4exp".into())),
        ("split.no".into(), u(0)),
        ("split.count".into(), u(2)),
        ("split.tensors.count".into(), u(total_tensors)),
        ("qwen4exp.block_count".into(), u(layers + mtp)),
        ("qwen4exp.nextn_predict_layers".into(), u(mtp)),
        ("qwen4exp.embedding_length".into(), u(d)),
        ("qwen4exp.vocab_size".into(), u(v)),
        ("qwen4exp.attention.head_count".into(), u(h)),
        ("qwen4exp.attention.head_count_kv".into(), u(hkv)),
        ("qwen4exp.attention.key_length".into(), u(hd)),
        ("qwen4exp.attention.value_length".into(), u(hd)),
        ("qwen4exp.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("qwen4exp.rope.dimension_count".into(), u(rotary)),
        ("qwen4exp.rope.freq_base".into(), Value::F32(10_000_000.0)),
        ("qwen4exp.attention.recurrent_layers".into(), Value::Array(ArrayValue::Bool(vec![true, true, true, false, false]))),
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
        ("qwen4exp.attention.compress_ratios".into(), Value::Array(ArrayValue::U32(vec![0, 0, 0, kpool as u32, kpool as u32]))),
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
    let md2 = vec![
        ("split.no".into(), u(1)),
        ("split.count".into(), u(2)),
        ("split.tensors.count".into(), u(total_tensors)),
    ];
    let p1 = dir.join(format!("{stem}-00001-of-00002.gguf"));
    let p2 = dir.join(format!("{stem}-00002-of-00002.gguf"));
    write_gguf_at(&p1, &md1, &s1_ts);
    write_gguf_at(&p2, &md2, &s2_ts);
    SynthSplit { p1, md1, s1_ts, s2_ts }
}

#[test]
fn qwen4exp_split_gguf_inference_chunked_prefill_and_expert_qlora_gpu_eq_cpu() {
    let dir = std::env::temp_dir().join(format!("rustmlx-qwen4-e2e-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let SynthSplit { p1, .. } = write_synth_qwen4_split(&dir, "q4");

    let g_gpu = Gguf::open(&p1, Device::Gpu).unwrap();
    let g_cpu = Gguf::open(&p1, Device::Cpu).unwrap();
    assert_eq!(g_gpu.model_config().unwrap().arch, Arch::Qwen4Exp);
    let mut m_gpu = g_gpu.load_model().unwrap();
    let mut m_cpu = g_cpu.load_model().unwrap();
    drop((g_gpu, g_cpu)); // model retains only its own weights + demand-paged PleTable mapping

    // 9-token prompt (> indexer_top_k = 4, crossing EOS token 3) + 4 decode steps
    let seq = [2u32, 7, 11, 3, 19, 5, 13, 23, 29, 31, 17, 41, 43];
    let prompt = &seq[..9];
    let decode = &seq[9..];

    // 1. Default bf16 KV cache: GPU == CPU bit-exact across prefill + decode
    let mut c_gpu_bf16 = m_gpu.new_cache();
    let mut c_cpu_bf16 = m_cpu.new_cache();
    assert_eq!(bits(&m_gpu.forward(prompt, &mut c_gpu_bf16, false).unwrap()), bits(&m_cpu.forward(prompt, &mut c_cpu_bf16, false).unwrap()));
    for &tok in decode {
        assert_eq!(bits(&m_gpu.forward(&[tok], &mut c_gpu_bf16, true).unwrap()), bits(&m_cpu.forward(&[tok], &mut c_cpu_bf16, true).unwrap()));
    }

    // 2. f32 KV cache: uncached hidden_states == cached prefill+decode == chunked prefill (chunk=3) bit-for-bit!
    let uncached = bits(&m_gpu.logits_from_hidden(&m_gpu.hidden_states(&seq).unwrap()).unwrap());
    let uncached_cpu = bits(&m_cpu.logits_from_hidden(&m_cpu.hidden_states(&seq).unwrap()).unwrap());
    assert_eq!(uncached, uncached_cpu, "uncached Qwen4 GPU != CPU");

    let f32_cfg = KvCacheConfig { store_dtype: Some(Dtype::F32), ..Default::default() };
    let mut c_f32 = m_gpu.new_cache_with(f32_cfg).unwrap();
    let mut step_logits = bits(&m_gpu.forward(prompt, &mut c_f32, false).unwrap());
    for &tok in decode {
        step_logits.extend(bits(&m_gpu.forward(&[tok], &mut c_f32, true).unwrap()));
    }
    assert_eq!(step_logits, uncached, "Qwen4 f32 KV prefill+decode != uncached full forward");

    let chunk_cfg = KvCacheConfig { store_dtype: Some(Dtype::F32), prefill_chunk: Some(3), ..Default::default() };
    let mut c_chunk = m_gpu.new_cache_with(chunk_cfg).unwrap();
    let chunk_logits = bits(&m_gpu.forward(&seq, &mut c_chunk, false).unwrap());
    assert_eq!(chunk_logits, uncached, "Qwen4 chunked prefill (chunk=3) != uncached full forward");

    // 3. QLoRA (`attn+experts` + `linear-attn` = `all-linear`): loss drops, GPU == CPU == rerun bit-for-bit!
    let mut cfg = LoraConfig {
        r: 4,
        alpha: 8.0,
        target_modules: LoraConfig::parse_targets("attn+experts,linear-attn").unwrap(),
        seed: 42,
        ..LoraConfig::default()
    };
    cfg.base_model_name_or_path = Some("synth-qwen4exp".into());
    let ad_gpu = LoraAdapter::new(&m_gpu, cfg.clone()).unwrap();
    assert!(ad_gpu.has_moe_experts());
    m_gpu.adapter = Some(ad_gpu);
    m_cpu.adapter = Some(LoraAdapter::new(&m_cpu, cfg.clone()).unwrap());

    // B = 0 at init -> forward bits strictly unchanged
    assert_eq!(bits(&m_gpu.logits_from_hidden(&m_gpu.hidden_states(prompt).unwrap()).unwrap()), &uncached[..prompt.len() * 64]);

    let mask = completion_mask(4, seq.len());
    let batch = Batch::new(vec![(seq.to_vec(), mask.clone()), (seq[..10].to_vec(), completion_mask(3, 10))], 3).unwrap();
    let mut tr_gpu = LoraTrainer::new(&m_gpu, 3e-3, 0.01).unwrap();
    let mut tr_cpu = LoraTrainer::new(&m_cpu, 3e-3, 0.01).unwrap();
    let mut losses = Vec::new();
    for step in 0..5 {
        let sg = tr_gpu.step_batch(&mut m_gpu, &batch).unwrap();
        let sc = tr_cpu.step_batch(&mut m_cpu, &batch).unwrap();
        assert_eq!(sg.loss.to_bits(), sc.loss.to_bits(), "step {step} loss GPU != CPU");
        assert_eq!(sg.grad_norm.to_bits(), sc.grad_norm.to_bits(), "step {step} grad_norm GPU != CPU");
        losses.push(sg.loss);
    }
    assert!(losses[4] < losses[0], "Qwen4 QLoRA loss did not decrease: {losses:?}");
    let gpu_params: Vec<Vec<u32>> = m_gpu.adapter.as_ref().unwrap().params().iter().map(bits).collect();
    let cpu_params: Vec<Vec<u32>> = m_cpu.adapter.as_ref().unwrap().params().iter().map(bits).collect();
    assert_eq!(gpu_params, cpu_params, "trained Qwen4 adapter weights GPU != CPU");

    // Adapter save/load round-trip preserves post-training logits bit-for-bit
    let ad_dir = dir.join("adapter");
    m_gpu.adapter.as_ref().unwrap().save(&ad_dir).unwrap();
    let trained_logits = bits(&m_gpu.logits_from_hidden(&m_gpu.hidden_states(prompt).unwrap()).unwrap());
    m_gpu.adapter = Some(LoraAdapter::load(&ad_dir, &m_gpu).unwrap());
    assert_eq!(bits(&m_gpu.logits_from_hidden(&m_gpu.hidden_states(prompt).unwrap()).unwrap()), trained_logits);

    // Unsupported modes fail closed with clear messages
    assert!(matches!(m_gpu.new_cache_with(KvCacheConfig { window: Some(8), ..Default::default() }), Err(Error::Unsupported(_))));
    assert!(matches!(m_gpu.new_cache_with(KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() }), Err(Error::Unsupported(_))));
    m_gpu.attn_impl = AttnImpl::Flash;
    let mut cf = m_gpu.new_cache();
    assert!(matches!(m_gpu.forward(prompt, &mut cf, true), Err(Error::Unsupported(_))));
    m_gpu.attn_impl = AttnImpl::Exact;
    m_gpu.adapter = None;
    assert!(matches!(LoraAdapter::new(&m_gpu, LoraConfig::default().with_norms()), Err(Error::Unsupported(_))));
    assert!(matches!(FullTrainer::new(&m_gpu, FullTrainConfig::default()), Err(Error::Unsupported(_))));
    // Review regressions: forward_tapped / hidden_states_at fail-closed on Qwen4 without touching KvCache,
    // base_arrays includes Qwen4Extra weights, and kv_estimate counts QSA indexer + PLE conv checkpoint bytes.
    let mut c_tap = m_gpu.new_cache();
    assert!(matches!(m_gpu.hidden_states_at(prompt, &[0]), Err(Error::Unsupported(_))));
    assert!(matches!(m_gpu.forward_tapped(prompt, &mut c_tap, true, 0), Err(Error::Unsupported(_))));
    assert_eq!(c_tap.len(), 0);
    let ba = rustmlx::lora::base_arrays(&m_gpu);
    let head_w = &m_gpu.qwen4.as_ref().unwrap().head_hc.norm_w;
    let head_bits = bits(head_w);
    assert!(
        ba.iter().any(|a| a.shape() == head_w.shape() && bits(a) == head_bits),
        "base_arrays omitted Qwen4Extra weights"
    );
    let est = m_gpu.kv_estimate(16, 64, &KvCacheConfig::default(), rustmlx::kvcache::KvUse::MultiTurn);
    assert!(est.checkpoint_bytes > 0, "kv_estimate omitted Qwen4 PLE conv MultiTurn checkpoint");

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn qwen4exp_fail_closed_when_any_subsystem_is_missing() {
    let dir = std::env::temp_dir().join(format!("rustmlx-qwen4-err-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let SynthSplit { md1, s1_ts, s2_ts, .. } = write_synth_qwen4_split(&dir, "base");

    // Missing any required hc_*, indexer.*, or ple_* tensor in shard 1 is refused naming the missing tensor
    for missing in [
        "output_hc_norm.weight",
        "blk.0.hc_attn_up.weight",
        "blk.3.indexer.q_proj.weight",
        "blk.1.ple_conv1d.weight",
    ] {
        let kept: Vec<GTensor> = s1_ts
            .iter()
            .filter(|t| t.name != missing)
            .map(|t| GTensor { name: t.name.clone(), ty: t.ty, dims: t.dims.clone(), data: t.data.clone() })
            .collect();
        let mut m1 = md1.clone();
        for (k, v) in &mut m1 {
            if k == "split.tensors.count" {
                *v = Value::U32((kept.len() + s2_ts.len()) as u32);
            }
        }
        let m2 = vec![
            ("split.no".into(), Value::U32(1)),
            ("split.count".into(), Value::U32(2)),
            ("split.tensors.count".into(), Value::U32((kept.len() + s2_ts.len()) as u32)),
        ];
        let tag = missing.replace('.', "_");
        let p1 = dir.join(format!("{tag}-00001-of-00002.gguf"));
        let p2 = dir.join(format!("{tag}-00002-of-00002.gguf"));
        write_gguf_at(&p1, &m1, &kept);
        write_gguf_at(&p2, &m2, &s2_ts);
        match Gguf::open(&p1, Device::Cpu).unwrap().load_model() {
            Err(Error::Format(msg)) => assert!(msg.contains(missing), "expected {missing} in {msg}"),
            Err(other) => panic!("expected Format error for {missing}, got {other:?}"),
            Ok(_) => panic!("loaded despite missing {missing}"),
        }
    }

    // Missing per_layer_token_embd.weight when ple.layers is configured -> clear Format error naming it
    let mut single_md: Vec<(String, Value)> = md1.into_iter().filter(|(k, _)| !k.starts_with("split.")).collect();
    let single_p = dir.join("no_ple_table.gguf");
    write_gguf_at(&single_p, &single_md, &s1_ts);
    match Gguf::open(&single_p, Device::Cpu).unwrap().load_model() {
        Err(Error::Format(msg)) => assert!(msg.contains("per_layer_token_embd.weight"), "unexpected error: {msg}"),
        Err(other) => panic!("expected Format error for missing per_layer_token_embd.weight, got {other:?}"),
        Ok(_) => panic!("loaded without per_layer_token_embd.weight"),
    }

    // Missing hyper_connection.count metadata -> clear Format error naming it
    single_md.retain(|(k, _)| k != "qwen4exp.hyper_connection.count");
    let no_hc_p = dir.join("no_hc_md.gguf");
    write_gguf_at(&no_hc_p, &single_md, &s1_ts);
    match Gguf::open(&no_hc_p, Device::Cpu).unwrap().load_model() {
        Err(Error::Format(msg)) => assert!(msg.contains("qwen4exp.hyper_connection.count"), "unexpected error: {msg}"),
        Err(other) => panic!("expected Format error, got {other:?}"),
        Ok(_) => panic!("loaded without hyper_connection.count"),
    }

    // Public-API guard regressions: PleTable::gather(b=0), PleTable::from_mapped_file bad block_size,
    // sparse_gqa_attention bad shapes & SPARSE_Q_TILE tiling bit-exactness, and split GGUF sibling missing split.no.
    let tbl = PleTable::from_f32(vec![0.0; 64 * 8], 64, 8).unwrap();
    let bad_pc = PleConfig {
        layer: 0,
        ngram_size: 3,
        heads_per_ngram: 2,
        head_dim: 8,
        conv_kernel: 2,
        eos_token_id: 0,
        layer_multipliers: vec![1, 2, 3],
        head_offsets: vec![0, 16, 32, 48],
        head_vocab_sizes: vec![16, 16, 16, 16],
    };
    assert!(matches!(tbl.gather(&[], &[1, 2], 0, &bad_pc, Dtype::F32, Device::Cpu), Err(Error::InvalidArgument(_))));
    assert!(matches!(PleTable::from_mapped_file(&single_p, 0, 16, 7, GgmlType::Q8_0, None), Err(Error::Format(_))));
    let q_bad = Array::from_slice(&[1.0f32; 4], &[2, 2], Device::Cpu).unwrap();
    assert!(matches!(rustmlx::qwen4::sparse_gqa_attention(&q_bad, &q_bad, &q_bad, 1.0, &q_bad), Err(Error::InvalidArgument(_))));
    let tq_big = rustmlx::qwen4::SPARSE_Q_TILE + 5;
    let q_big = Array::from_slice(&vec![0.25f32; 2 * tq_big * 4], &[1, 2, tq_big, 4], Device::Gpu).unwrap();
    let kv_big = Array::from_slice(&[0.5f32; 8 * 4], &[1, 1, 8, 4], Device::Gpu).unwrap();
    let m_big = Array::from_slice(&vec![0.0f32; tq_big * 8], &[1, tq_big, 8], Device::Gpu).unwrap();
    let o_gpu = rustmlx::qwen4::sparse_gqa_attention(&q_big, &kv_big, &kv_big, 0.5, &m_big).unwrap();
    let o_cpu = rustmlx::qwen4::sparse_gqa_attention(
        &Array::from_slice(&vec![0.25f32; 2 * tq_big * 4], &[1, 2, tq_big, 4], Device::Cpu).unwrap(),
        &Array::from_slice(&[0.5f32; 8 * 4], &[1, 1, 8, 4], Device::Cpu).unwrap(),
        &Array::from_slice(&[0.5f32; 8 * 4], &[1, 1, 8, 4], Device::Cpu).unwrap(),
        0.5,
        &Array::from_slice(&vec![0.0f32; tq_big * 8], &[1, tq_big, 8], Device::Cpu).unwrap(),
    )
    .unwrap();
    assert_eq!(bits(&o_gpu), bits(&o_cpu));

    let bad_s1 = dir.join("badsplit-00001-of-00002.gguf");
    let bad_s2 = dir.join("badsplit-00002-of-00002.gguf");
    write_gguf_at(&bad_s1, &[("split.no".into(), Value::U32(0)), ("split.count".into(), Value::U32(2))], &s1_ts[..1]);
    write_gguf_at(&bad_s2, &[], &s2_ts[..1]);
    assert!(matches!(Gguf::open(&bad_s1, Device::Cpu), Err(Error::Format(_))));

    // Full `blk.4.nextn.*` MTP head: static rule lock (`QWEN4_MTP_DEFAULT_K == 3`), fail-closed
    // partial-MTP tensor validation, `Device::Gpu == Device::Cpu` 0-ULP forward parity, and
    // lossless `generate_with_sampler_in` parity against non-speculative decoding!
    assert_eq!(rustmlx::qwen4::QWEN4_MTP_DEFAULT_K, 3);
    let mut rng_mtp = super::Rng(0x51a7_4242);
    let (d, hc, lr) = (64usize, 4usize, 32usize);
    let hc_dim = hc * d;
    let norm_v = |r: &mut super::Rng, len: usize| -> Vec<f32> {
        r.vec(len, 0.15).into_iter().map(|x| 1.0 + x).collect()
    };
    let mut partial_ts = s1_ts.clone();
    partial_ts.push(gt("blk.4.nextn.enorm.weight", &norm_v(&mut rng_mtp, d), &[d], GgmlType::F32));
    let mut full_md = write_synth_qwen4_split(&dir, "q4_mtp_base").md1;
    full_md.retain(|(k, _)| !k.starts_with("split."));
    let mut single_full_ts = partial_ts.clone();
    single_full_ts.extend(s2_ts.iter().cloned());
    let part_p = dir.join("partial_mtp.gguf");
    write_gguf_at(&part_p, &full_md, &single_full_ts);
    // Only `enorm` + `eh_proj` without `hnorm` / `hc_head_*` -> fail-closed Format error!
    assert!(matches!(Gguf::open(&part_p, Device::Cpu).unwrap().load_model(), Err(Error::Format(_))));

    single_full_ts.push(gt("blk.4.nextn.hnorm.weight", &norm_v(&mut rng_mtp, hc_dim), &[hc_dim], GgmlType::F32));
    single_full_ts.push(gt("blk.4.nextn.hc_head_norm.weight", &norm_v(&mut rng_mtp, hc_dim), &[hc_dim], GgmlType::F32));
    single_full_ts.push(gt("blk.4.nextn.hc_head_down.weight", &rng_mtp.vec(lr * hc_dim, 0.25), &[lr, hc_dim], GgmlType::Q8_0));
    single_full_ts.push(gt("blk.4.nextn.hc_head_up.weight", &rng_mtp.vec(hc_dim * lr, 0.25), &[hc_dim, lr], GgmlType::Q8_0));
    let mtp_p = dir.join("full_mtp.gguf");
    write_gguf_at(&mtp_p, &full_md, &single_full_ts);

    let mg = Gguf::open(&mtp_p, Device::Gpu).unwrap().load_model().unwrap();
    let mc = Gguf::open(&mtp_p, Device::Cpu).unwrap().load_model().unwrap();
    let mtp_g = mg.qwen4.as_ref().unwrap().mtp.as_ref().expect("expected loaded Qwen4MtpHead");
    let mtp_c = mc.qwen4.as_ref().unwrap().mtp.as_ref().unwrap();

    // 1. `Qwen4MtpHead::forward_step` GPU == CPU 0-ULP bit-exact
    let hc_prev_vals = rng_mtp.vec(2 * hc * d, 0.4);
    let hc_g = Array::from_slice(&hc_prev_vals, &[1, 2, hc, d], Device::Gpu).unwrap();
    let hc_c = Array::from_slice(&hc_prev_vals, &[1, 2, hc, d], Device::Cpu).unwrap();
    let mut st_g = rustmlx::qwen4::Qwen4MtpState::new(KvCacheConfig::default());
    let mut st_c = rustmlx::qwen4::Qwen4MtpState::new(KvCacheConfig::default());
    let (rg, lg) = mtp_g.forward_step(&mg, &hc_g, &[5, 9], Some(&mut st_g), true).unwrap();
    let (rc, lc) = mtp_c.forward_step(&mc, &hc_c, &[5, 9], Some(&mut st_c), true).unwrap();
    assert_eq!(bits(&rg), bits(&rc), "Qwen4MtpHead res_mtp GPU != CPU 0-ULP");
    assert_eq!(bits(&lg.unwrap()), bits(&lc.unwrap()), "Qwen4MtpHead draft logits GPU != CPU 0-ULP");

    // 1b. `Qwen4MtpHead::populate_state_only` 0-ULP cache parity with `forward_step(..., false)` (GPU == CPU)
    let mut st_full = rustmlx::qwen4::Qwen4MtpState::new(KvCacheConfig::default());
    let mut st_fast_g = rustmlx::qwen4::Qwen4MtpState::new(KvCacheConfig::default());
    let mut st_fast_c = rustmlx::qwen4::Qwen4MtpState::new(KvCacheConfig::default());
    let hc_p2_vals = rng_mtp.vec(3 * hc * d, 0.35);
    let hc_p2_g = Array::from_slice(&hc_p2_vals, &[1, 3, hc, d], Device::Gpu).unwrap();
    let hc_p2_c = Array::from_slice(&hc_p2_vals, &[1, 3, hc, d], Device::Cpu).unwrap();
    let _ = mtp_g.forward_step(&mg, &hc_g, &[5, 9], Some(&mut st_full), false).unwrap();
    let _ = mtp_g.forward_step(&mg, &hc_p2_g, &[11, 4, 7], Some(&mut st_full), false).unwrap();
    mtp_g.populate_state_only(&mg, &hc_g, &[5, 9], &mut st_fast_g).unwrap();
    mtp_g.populate_state_only(&mg, &hc_p2_g, &[11, 4, 7], &mut st_fast_g).unwrap();
    mtp_c.populate_state_only(&mc, &hc_c, &[5, 9], &mut st_fast_c).unwrap();
    mtp_c.populate_state_only(&mc, &hc_p2_c, &[11, 4, 7], &mut st_fast_c).unwrap();
    assert_eq!(st_fast_g.len(), st_full.len());
    assert_eq!(st_fast_c.len(), st_full.len());
    let full_arrs = st_full.arrays();
    let fast_g_arrs = st_fast_g.arrays();
    let fast_c_arrs = st_fast_c.arrays();
    assert_eq!(fast_g_arrs.len(), full_arrs.len());
    for ((af, ag), ac) in full_arrs.iter().zip(&fast_g_arrs).zip(&fast_c_arrs) {
        assert_eq!(bits(ag), bits(af), "populate_state_only GPU != forward_step 0-ULP");
        assert_eq!(bits(ac), bits(af), "populate_state_only CPU != forward_step 0-ULP");
    }

    // 2. Lossless `generate_with_sampler_in` (MTP K=3) == non-speculative `LlamaModel::generate_with_sampler_in`
    let prompt = [2u32, 7, 11, 19, 5, 13];
    let sp = rustmlx::random::SamplerChainParams {
        temperature: 0.7,
        top_p: 0.9,
        ..Default::default()
    };
    let mut ss_base = rustmlx::random::SamplerState::new(&sp, Default::default(), &prompt);
    let mut ss_mtp = rustmlx::random::SamplerState::new(&sp, Default::default(), &prompt);
    let mut c_base = mg.new_cache();
    let mut c_mtp = mg.new_cache();
    let mut ms_mtp = rustmlx::qwen4::Qwen4MtpState::new(KvCacheConfig::default());
    let base_toks = mg
        .generate_with_sampler_in(&mut c_base, &prompt, 10, &[3], &sp, &mut ss_base, rustmlx::random::Key::new(77), |_| {})
        .unwrap();
    let (mtp_toks, _acc, prop) = mtp_g
        .generate_with_sampler_in(&mg, &mut c_mtp, &mut ms_mtp, &prompt, 10, &[3], &sp, &mut ss_mtp, rustmlx::random::Key::new(77), rustmlx::qwen4::QWEN4_MTP_DEFAULT_K, |_| {})
        .unwrap();
    assert!(prop > 0);
    assert_eq!(mtp_toks, base_toks, "MTP speculative decoding must be 100% lossless vs non-speculative sampling");

    // 3. Multi-turn non-empty `c_mtp` fallback & `base_arrays` coverage of `q4.mtp`
    let follow = [14u32, 8];
    let fb_base = mg
        .generate_with_sampler_in(&mut c_base, &follow, 4, &[3], &sp, &mut ss_base, rustmlx::random::Key::new(78), |_| {})
        .unwrap();
    let (fb_mtp, fb_acc, fb_prop) = mtp_g
        .generate_with_sampler_in(&mg, &mut c_mtp, &mut ms_mtp, &follow, 4, &[3], &sp, &mut ss_mtp, rustmlx::random::Key::new(78), rustmlx::qwen4::QWEN4_MTP_DEFAULT_K, |_| {})
        .unwrap();
    assert_eq!((fb_acc, fb_prop), (0, 0));
    assert_eq!(fb_mtp, fb_base);
    let mtp_ba = rustmlx::lora::base_arrays(&mg);
    let hnorm_bits = bits(&mtp_g.hnorm_w);
    assert!(
        mtp_ba.iter().any(|a| a.shape() == mtp_g.hnorm_w.shape() && bits(a) == hnorm_bits),
        "base_arrays omitted Qwen4MtpHead weights"
    );

    // 4. `GrammarDraftProbe` + `Qwen4MtpHead::propose_draft_with_grammar` (`K = 3`, GPU == CPU 0-ULP):
    //    - Constrains non-forced MTP choice (`"1" | "2"`, tokens 8 and 9) while forbidding illegal tokens;
    //    - Auto-appends deterministic grammar-forced suffix (`"}"`, token 10, or prefix `"{\"k\":"`, tokens 4..8)
    //      without mutating the parent `GrammarSession`, leaving `state.len() == verified_mtp_len`.
    {
        use rustmlx::gguf::Header;
        use rustmlx::grammar::{GrammarActivation, GrammarSession, VocabByteTrie, compile_gbnf};
        use rustmlx::tokenizer::Tokenizer;

        let mut toks = vec![
            "<unk>".into(),
            "<s>".into(),
            "</s>".into(),
            "<eos>".into(),
            "{".into(),
            "\"".into(),
            "k".into(),
            ":".into(),
            "1".into(),
            "2".into(),
            "}".into(),
        ];
        while toks.len() < 64 {
            toks.push(format!("x{}", toks.len()));
        }
        let mut ttypes = vec![1i32; 64];
        ttypes[0] = 2;
        ttypes[1] = 3;
        ttypes[2] = 3;
        ttypes[3] = 3;
        let hdr = Header {
            version: 3,
            alignment: 32,
            metadata: vec![
                ("tokenizer.ggml.model".into(), Value::String("llama".into())),
                ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(toks))),
                ("tokenizer.ggml.scores".into(), Value::Array(ArrayValue::F32(vec![0.0; 64]))),
                ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(ttypes))),
            ],
            tensors: vec![],
            data_start: 32,
        };
        let tok64 = Tokenizer::from_gguf_header(&hdr).unwrap();
        let trie = VocabByteTrie::build(&tok64, &[3], 64).unwrap();
        // Grammar forces `{`, `"`, `k`, `"`, `:` (tokens 4, 5, 6, 5, 7), then allows `"1" | "2"` (8 | 9), then forces `}` (10).
        let g = compile_gbnf("root ::= \"{\\\"k\\\":\" (\"1\" | \"2\") \"}\"").unwrap();
        let mut gs = GrammarSession::new(&g, GrammarActivation::OnAnswerStart, true, 64).unwrap();

        // Case A: All 3 draft tokens forced (`"{"`, `"\""`, `"k"` -> `[4, 5, 6]`), parent `gs` untouched!
        let hc1_g = hc_g.try_slice(1, 0, 1).unwrap();
        let hc1_c = hc_c.try_slice(1, 0, 1).unwrap();
        let mut st_dg = rustmlx::qwen4::Qwen4MtpState::new(KvCacheConfig::default());
        let mut st_dc = rustmlx::qwen4::Qwen4MtpState::new(KvCacheConfig::default());
        let d_forced_g = {
            let mut pr = gs.draft_probe();
            mtp_g.propose_draft_with_grammar(&mg, &hc1_g, 5, &mut st_dg, &[3], 3, Some((&mut pr, &trie))).unwrap()
        };
        let d_forced_c = {
            let mut pr = gs.draft_probe();
            mtp_c.propose_draft_with_grammar(&mc, &hc1_c, 5, &mut st_dc, &[3], 3, Some((&mut pr, &trie))).unwrap()
        };
        assert_eq!(d_forced_g, vec![4, 5, 6]);
        assert_eq!(d_forced_c, vec![4, 5, 6]);
        assert_eq!(st_dg.len(), 1);
        assert_eq!(st_dc.len(), 1);
        // Parent `gs` was not mutated by `draft_probe`: its next forced run still begins at `4` (`"{"`).
        assert_eq!(gs.peek_forced_run(&trie, 5).unwrap(), vec![4, 5, 6, 5, 7]);

        // Case B: Advance `gs` across `[4, 5, 6, 5]` (`"{\"k\""`), leaving 1 forced token `7` (`":"`),
        // 1 grammar-masked MTP choice (`8` or `9`), and 1 trailing forced token `10` (`"}"`) -> `K = 3`!
        for &t in &[4u32, 5, 6, 5] {
            gs.accept_token(&trie, t).unwrap();
        }
        let d_mix_g = {
            let mut pr = gs.draft_probe();
            mtp_g.propose_draft_with_grammar(&mg, &hc1_g, 5, &mut st_dg, &[3], 3, Some((&mut pr, &trie))).unwrap()
        };
        let d_mix_c = {
            let mut pr = gs.draft_probe();
            mtp_c.propose_draft_with_grammar(&mc, &hc1_c, 5, &mut st_dc, &[3], 3, Some((&mut pr, &trie))).unwrap()
        };
        assert_eq!(d_mix_g, d_mix_c, "propose_draft_with_grammar GPU != CPU 0-ULP");
        assert_eq!(d_mix_g.len(), 3);
        assert_eq!(d_mix_g[0], 7);
        assert!(d_mix_g[1] == 8 || d_mix_g[1] == 9, "expected grammar-legal choice 8 or 9, got {}", d_mix_g[1]);
        assert_eq!(d_mix_g[2], 10);
        assert_eq!(st_dg.len(), 2);
        assert_eq!(st_dc.len(), 2);
        for (ag, ac) in st_dg.arrays().iter().zip(&st_dc.arrays()) {
            assert_eq!(bits(ag), bits(ac));
        }

        // Case C: Batched `propose_draft_batch` + `populate_state_only_batch` across 3 slots at
        // ragged offsets/depths (`K = [3, 2, 3]`, mixed grammar + unconstrained) matches sequential
        // `propose_draft_with_grammar` + `populate_state_only` 0-ULP on GPU!
        let mut st_seq: Vec<_> = (0..3)
            .map(|_| rustmlx::qwen4::Qwen4MtpState::new(KvCacheConfig::default()))
            .collect();
        let mut st_bat: Vec<_> = (0..3)
            .map(|_| rustmlx::qwen4::Qwen4MtpState::new(KvCacheConfig::default()))
            .collect();
        // Pre-seed ragged offsets (1, 2, 3) via populate_state_only vs populate_state_only_batch.
        let hc3_g = Array::try_concatenate(&[&hc_g, &hc_g.try_slice(1, 0, 1).unwrap()], 1).unwrap();
        let seed_hcs = [
            hc3_g.try_slice(1, 0, 1).unwrap(),
            hc3_g.try_slice(1, 0, 2).unwrap(),
            hc3_g.clone(),
        ];
        let seed_toks: [&[u32]; 3] = [&[5], &[5, 6], &[5, 6, 7]];
        for s in 0..3 {
            mtp_g.populate_state_only(&mg, &seed_hcs[s], seed_toks[s], &mut st_seq[s]).unwrap();
        }
        let seed_hc_refs: Vec<&Array> = seed_hcs.iter().collect();
        let mut st_bat_refs: Vec<_> = st_bat.iter_mut().collect();
        mtp_g.populate_state_only_batch(&mg, &seed_hc_refs, &seed_toks, &mut st_bat_refs).unwrap();
        for s in 0..3 {
            assert_eq!(st_bat[s].len(), st_seq[s].len());
            for (ab, asq) in st_bat[s].arrays().iter().zip(&st_seq[s].arrays()) {
                assert_eq!(bits(ab), bits(asq), "populate_state_only_batch slot {s} != seq");
            }
        }
        let anchors = [8u32, 9, 10];
        let ks = [3usize, 2, 3];
        let prev_hcs = [
            hc3_g.try_slice(1, 0, 1).unwrap(),
            hc3_g.try_slice(1, 1, 2).unwrap(),
            hc3_g.try_slice(1, 2, 3).unwrap(),
        ];
        let mut d_seq = Vec::with_capacity(3);
        for s in 0..3 {
            let mut pr = (s == 1).then(|| gs.draft_probe());
            let g_arg = pr.as_mut().map(|p| (p, &trie));
            d_seq.push(
                mtp_g.propose_draft_with_grammar(&mg, &prev_hcs[s], anchors[s], &mut st_seq[s], &[3], ks[s], g_arg).unwrap(),
            );
        }
        let prev_refs: Vec<&Array> = prev_hcs.iter().collect();
        let mut pr1 = gs.draft_probe();
        let mut st_bat_refs2: Vec<_> = st_bat.iter_mut().collect();
        let d_bat = mtp_g
            .propose_draft_batch(
                &mg,
                &prev_refs,
                &anchors,
                &mut st_bat_refs2,
                &[3],
                &ks,
                vec![None, Some((&mut pr1, &trie)), None],
            )
            .unwrap();
        assert_eq!(d_bat, d_seq, "propose_draft_batch != sequential propose_draft_with_grammar");
        for s in 0..3 {
            assert_eq!(st_bat[s].len(), st_seq[s].len(), "propose_draft_batch state len slot {s}");
        }
    }

    std::fs::remove_dir_all(&dir).ok();
}
