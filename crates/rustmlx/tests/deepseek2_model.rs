//! End-to-end Tier T2 `0-ULP` GPU == CPU tests for DeepSeek-V2 / V3 / R1 & Kimi K2 MLA models
//! loaded through `Gguf::from_bytes` -> `load_model()`:
//! 1. DeepSeek-V3 style (`deepseek2`): low-rank `q_a`/`q_b`, pre-split `attn_k_b`/`attn_v_b`, YaRN
//!    RoPE scaling, 1 dense leading layer + 1 V3-routed MoE layer (`sigmoid` + `exp_probs_b` +
//!    grouped top-k `n_group=4, topk_group=2` + `routed_scaling_factor=2.5` + shared expert).
//! 2. DeepSeek-V2-Lite / Kimi-K2 alias (`kimi_k2`): direct `attn_q`, legacy unified `attn_kv_b`.

use reference::rng::Rng;
use rustmlx::gguf::{GgmlType, Gguf, Value};
use rustmlx::gguf_write::{GgufWriter, TensorSpec};
use rustmlx::kvcache::KvCacheConfig;
use rustmlx::{Device, Result};

fn f32_bytes(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn rand_f32(r: &mut Rng, n: usize, scale: f32, center: f32) -> Vec<f32> {
    (0..n).map(|_| center + r.uniform(-scale, scale)).collect()
}

fn build_synthetic_mla_gguf(arch_name: &str, v3_low_rank: bool, presplit_kvb: bool) -> Result<Vec<u8>> {
    let mut r = Rng::new(if v3_low_rank { 77 } else { 88 });
    let (vocab, d, h, d_c, d_nope, d_r, d_v) = (64usize, 64usize, 4usize, 32usize, 16usize, 16usize, 16usize);
    let q_rank = 32usize;
    let (ff_dense, e, k_used, ff_moe, ff_sh) = (96usize, 8usize, 2usize, 48usize, 48usize);
    let n_layers = 2usize;

    let mut md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String(arch_name.into())),
        (format!("{arch_name}.block_count"), Value::U32(n_layers as u32)),
        (format!("{arch_name}.embedding_length"), Value::U32(d as u32)),
        (format!("{arch_name}.attention.head_count"), Value::U32(h as u32)),
        (format!("{arch_name}.attention.head_count_kv"), Value::U32(1)),
        (format!("{arch_name}.attention.key_length"), Value::U32((d_nope + d_r) as u32)),
        (format!("{arch_name}.attention.value_length"), Value::U32(d_v as u32)),
        (format!("{arch_name}.attention.kv_lora_rank"), Value::U32(d_c as u32)),
        (format!("{arch_name}.rope.dimension_count"), Value::U32(d_r as u32)),
        (format!("{arch_name}.rope.freq_base"), Value::F32(10000.0)),
        (format!("{arch_name}.attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        (format!("{arch_name}.feed_forward_length"), Value::U32(ff_dense as u32)),
        (format!("{arch_name}.expert_count"), Value::U32(e as u32)),
        (format!("{arch_name}.expert_used_count"), Value::U32(k_used as u32)),
        (format!("{arch_name}.expert_feed_forward_length"), Value::U32(ff_moe as u32)),
        (format!("{arch_name}.expert_shared_feed_forward_length"), Value::U32(ff_sh as u32)),
        (format!("{arch_name}.expert_weights_norm"), Value::Bool(true)),
    ];
    if v3_low_rank {
        md.push((format!("{arch_name}.attention.q_lora_rank"), Value::U32(q_rank as u32)));
        md.push((format!("{arch_name}.expert_gating_func"), Value::U32(2))); // sigmoid
        md.push((format!("{arch_name}.expert_weights_scale"), Value::F32(2.5)));
        md.push((format!("{arch_name}.expert_group_count"), Value::U32(4)));
        md.push((format!("{arch_name}.expert_group_used_count"), Value::U32(2)));
        md.push((format!("{arch_name}.rope.scaling.type"), Value::String("yarn".into())));
        md.push((format!("{arch_name}.rope.scaling.factor"), Value::F32(4.0)));
        md.push((format!("{arch_name}.rope.scaling.original_context_length"), Value::U32(4096)));
        md.push((format!("{arch_name}.rope.scaling.attn_factor"), Value::F32(1.0)));
    }

    let mut specs: Vec<TensorSpec> = Vec::new();
    let mut blobs: Vec<Vec<u8>> = Vec::new();
    // Helper: `shape` is row-major (outermost first); GGUF `dims` is innermost first.
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let data = rand_f32(&mut r, n, scale, center);
        let mut dims = shape.to_vec();
        dims.reverse();
        specs.push(TensorSpec { name, ty: GgmlType::F32, dims });
        blobs.push(f32_bytes(&data));
    };

    add("token_embd.weight".into(), &[vocab, d], 0.5, 0.0);
    add("output_norm.weight".into(), &[d], 0.2, 1.0);
    add("output.weight".into(), &[vocab, d], 1.0 / (d as f32).sqrt(), 0.0);

    for i in 0..n_layers {
        let p = format!("blk.{i}");
        add(format!("{p}.attn_norm.weight"), &[d], 0.2, 1.0);
        if v3_low_rank {
            add(format!("{p}.attn_q_a.weight"), &[q_rank, d], 0.2, 0.0);
            add(format!("{p}.attn_q_a_norm.weight"), &[q_rank], 0.2, 1.0);
            add(format!("{p}.attn_q_b.weight"), &[h * (d_nope + d_r), q_rank], 0.2, 0.0);
        } else {
            add(format!("{p}.attn_q.weight"), &[h * (d_nope + d_r), d], 0.2, 0.0);
        }
        add(format!("{p}.attn_kv_a_mqa.weight"), &[d_c + d_r, d], 0.2, 0.0);
        add(format!("{p}.attn_kv_a_norm.weight"), &[d_c], 0.2, 1.0);
        if presplit_kvb {
            add(format!("{p}.attn_k_b.weight"), &[h, d_c, d_nope], 0.2, 0.0);
            add(format!("{p}.attn_v_b.weight"), &[h, d_v, d_c], 0.2, 0.0);
        } else {
            add(format!("{p}.attn_kv_b.weight"), &[h * (d_nope + d_v), d_c], 0.2, 0.0);
        }
        add(format!("{p}.attn_output.weight"), &[d, h * d_v], 0.2, 0.0);
        add(format!("{p}.ffn_norm.weight"), &[d], 0.2, 1.0);

        if i == 0 {
            // Layer 0: dense leading layer
            add(format!("{p}.ffn_gate.weight"), &[ff_dense, d], 0.2, 0.0);
            add(format!("{p}.ffn_up.weight"), &[ff_dense, d], 0.2, 0.0);
            add(format!("{p}.ffn_down.weight"), &[d, ff_dense], 0.2, 0.0);
        } else {
            // Layer 1: sparse MoE + shared expert
            add(format!("{p}.ffn_gate_inp.weight"), &[e, d], 0.3, 0.0);
            if v3_low_rank {
                add(format!("{p}.exp_probs_b.bias"), &[e], 0.1, 0.0);
            }
            add(format!("{p}.ffn_gate_exps.weight"), &[e, ff_moe, d], 0.2, 0.0);
            add(format!("{p}.ffn_up_exps.weight"), &[e, ff_moe, d], 0.2, 0.0);
            add(format!("{p}.ffn_down_exps.weight"), &[e, d, ff_moe], 0.2, 0.0);
            add(format!("{p}.ffn_gate_shexp.weight"), &[ff_sh, d], 0.2, 0.0);
            add(format!("{p}.ffn_up_shexp.weight"), &[ff_sh, d], 0.2, 0.0);
            add(format!("{p}.ffn_down_shexp.weight"), &[d, ff_sh], 0.2, 0.0);
        }
    }

    let mut buf = Vec::new();
    let mut w = GgufWriter::new(&mut buf, &md, specs)?;
    for b in &blobs {
        w.write_tensor(b)?;
    }
    w.finish()?;
    Ok(buf)
}

fn write_temp_gguf(tag: &str, bytes: &[u8]) -> Result<std::path::PathBuf> {
    let p = std::env::temp_dir().join(format!("rustmlx_test_{tag}_{}.gguf", std::process::id()));
    std::fs::write(&p, bytes).map_err(|e| rustmlx::Error::Io(format!("write temp gguf: {e}")))?;
    Ok(p)
}

#[test]
fn deepseek_v3_gguf_0ulp_gpu_cpu_and_chunked_parity() -> Result<()> {
    let bytes = build_synthetic_mla_gguf("deepseek2", true, true)?;
    let path = write_temp_gguf("deepseek_v3", &bytes)?;
    let g_gpu = Gguf::open(&path, Device::Gpu)?;
    let g_cpu = Gguf::open(&path, Device::Cpu)?;
    let m_gpu = g_gpu.load_model()?;
    let m_cpu = g_cpu.load_model()?;
    let _ = std::fs::remove_file(&path);

    let prompt = [3u32, 11, 27, 5, 42, 19, 8, 51];
    let mut c_gpu = m_gpu.new_cache_with(KvCacheConfig::default())?;
    let mut c_cpu = m_cpu.new_cache_with(KvCacheConfig::default())?;

    // Full prefill + 2 decode steps: 0-ULP GPU == CPU
    let l0_gpu = m_gpu.forward(&prompt, &mut c_gpu, false)?;
    let l0_cpu = m_cpu.forward(&prompt, &mut c_cpu, false)?;
    assert_eq!(l0_gpu.to_bits()?, l0_cpu.to_bits()?, "DeepSeek-V3 prefill GPU != CPU");

    let l1_gpu = m_gpu.forward(&[14], &mut c_gpu, true)?;
    let l1_cpu = m_cpu.forward(&[14], &mut c_cpu, true)?;
    assert_eq!(l1_gpu.to_bits()?, l1_cpu.to_bits()?, "DeepSeek-V3 decode GPU != CPU");

    // Chunked prefill (4 + 4 + 1) == single-shot (8 + 1) bit-for-bit
    let mut c_ch = m_gpu.new_cache_with(KvCacheConfig::default())?;
    let _ = m_gpu.forward(&prompt[..4], &mut c_ch, true)?.to_bits()?;
    let _ = m_gpu.forward(&prompt[4..], &mut c_ch, true)?.to_bits()?;
    let l1_ch = m_gpu.forward(&[14], &mut c_ch, true)?;
    assert_eq!(l1_ch.to_bits()?, l1_gpu.to_bits()?, "DeepSeek-V3 chunked != single");

    // Speculative rollback via truncate_stateless
    c_ch.truncate_stateless(prompt.len())?;
    let l1_rep = m_gpu.forward(&[14], &mut c_ch, true)?;
    assert_eq!(l1_rep.to_bits()?, l1_gpu.to_bits()?, "DeepSeek-V3 truncate replay != original");
    Ok(())
}

#[test]
fn kimi_k2_legacy_kvb_gguf_0ulp_gpu_cpu() -> Result<()> {
    let bytes = build_synthetic_mla_gguf("kimi_k2", false, false)?;
    let path = write_temp_gguf("kimi_k2", &bytes)?;
    let g_gpu = Gguf::open(&path, Device::Gpu)?;
    let g_cpu = Gguf::open(&path, Device::Cpu)?;
    let m_gpu = g_gpu.load_model()?;
    let m_cpu = g_cpu.load_model()?;
    let _ = std::fs::remove_file(&path);

    let prompt = [1u32, 9, 17, 33, 4];
    let mut c_gpu = m_gpu.new_cache();
    let mut c_cpu = m_cpu.new_cache();
    let y_gpu = m_gpu.forward(&prompt, &mut c_gpu, true)?;
    let y_cpu = m_cpu.forward(&prompt, &mut c_cpu, true)?;
    assert_eq!(y_gpu.to_bits()?, y_cpu.to_bits()?, "Kimi-K2/V2-Lite legacy attn_kv_b GPU != CPU");
    Ok(())
}

#[test]
fn t1_fast_mla_matches_t2_exact_across_dims_and_dtypes() -> Result<()> {
    let mut r = Rng::new(505);
    for &(b, h, tq, tk, dk, dv, offset, causal, q_dt, kv_dt, tol) in &[
        (1usize, 8usize, 1usize, 257usize, 576usize, 512usize, 256usize, true, rustmlx::Dtype::F32, rustmlx::Dtype::F32, 1e-4f32),
        (1, 8, 1, 257, 576, 512, 256, true, rustmlx::Dtype::F32, rustmlx::Dtype::BF16, 1e-4),
        (1, 4, 16, 144, 576, 512, 128, true, rustmlx::Dtype::BF16, rustmlx::Dtype::BF16, 2e-2),
        (1, 4, 37, 101, 576, 512, 64, true, rustmlx::Dtype::F32, rustmlx::Dtype::F32, 5e-3),
        (1, 4, 37, 101, 576, 512, 64, true, rustmlx::Dtype::F32, rustmlx::Dtype::BF16, 5e-3),
        (2, 4, 33, 64, 96, 64, 0, false, rustmlx::Dtype::F16, rustmlx::Dtype::F16, 5e-3),
        (2, 4, 5, 80, 96, 64, 0, false, rustmlx::Dtype::F16, rustmlx::Dtype::F16, 5e-3),
    ] {
        let qv = rand_f32(&mut r, b * h * tq * dk, 0.35, 0.0);
        let kv = rand_f32(&mut r, b * tk * dk, 0.35, 0.0);
        let scale = 1.0 / (dk as f32).sqrt();
        let q = rustmlx::Array::from_slice(&qv, &[b, h, tq, dk], Device::Gpu)?.try_astype(q_dt)?;
        let z = rustmlx::Array::from_slice(&kv, &[b, 1, tk, dk], Device::Gpu)?.try_astype(kv_dt)?;

        let fast = q.try_fast_mla_attention(&z, dv, scale, offset, causal)?.try_astype(rustmlx::Dtype::F32)?.to_vec()?;
        let exact = q.try_mla_attention(&z, dv, scale, offset, causal)?.try_astype(rustmlx::Dtype::F32)?.to_vec()?;
        let mut max_d = 0.0f32;
        for (&a, &b_v) in fast.iter().zip(exact.iter()) {
            assert!(a.is_finite(), "T1 MLA produced non-finite value {a}");
            max_d = max_d.max((a - b_v).abs());
        }
        assert!(max_d <= tol, "T1 MLA vs T2 ({q_dt:?}/{kv_dt:?} dk={dk} dv={dv} tq={tq} tk={tk}): max_d={max_d} > {tol}");
    }

    // End-to-end DeepSeek-V3 ExecMode::Fast vs ExecMode::Exact logits parity
    let bytes = build_synthetic_mla_gguf("deepseek2", true, true)?;
    let path = write_temp_gguf("deepseek_v3_t1", &bytes)?;
    let mut m_fast = Gguf::open(&path, Device::Gpu)?.load_model()?;
    let m_exact = Gguf::open(&path, Device::Gpu)?.load_model()?;
    let _ = std::fs::remove_file(&path);
    m_fast.exec_mode = rustmlx::ExecMode::Fast;

    let prompt = [3u32, 11, 27, 5, 42, 19, 8, 51];
    let mut cf = m_fast.new_cache();
    let mut ce = m_exact.new_cache();
    let lf = m_fast.forward(&prompt, &mut cf, true)?.to_vec()?;
    let le = m_exact.forward(&prompt, &mut ce, true)?.to_vec()?;
    let max_d = lf.iter().zip(le.iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_d < 1e-2, "DeepSeek-V3 Fast vs Exact logits max_d={max_d}");
    Ok(())
}
