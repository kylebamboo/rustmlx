//! End-to-end tests for GLM-5.3 / `Glm5Next` (`general.architecture = "glm5next"` / `"glm5-next"`)
//! loaded through `Gguf::from_bytes` -> `load_model()`:
//! - 4-layer 3:1 hybrid schedule (3 KDA layers + 1 DSA layer with `index_kpool=4`)
//! - 4-stream mHC (dynamic projection + 20-iter Sinkhorn-Knopp)
//! - V3-routed MoE on layer 3 + dense MLP on layers 0..2
//! - `0-ULP` GPU == CPU in `ExecMode::Exact`
//! - Hybrid `KvCache` prefill + incremental decode across a `kpool=4` boundary
//! - Atomic chunked prefill equivalence (`prefill_chunk: Some(3)`)
//! - `ExecMode::Fast` (T1 fused mHC + T1 KDA + T1 matmuls) parity vs `ExecMode::Exact`.

#[path = "support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

use reference::rng::Rng;
use rustmlx::gguf::{GgmlType, Gguf, Value};
use rustmlx::gguf_write::{GgufWriter, TensorSpec};
use rustmlx::glm5::Glm5LayerKind;
use rustmlx::kvcache::KvCacheConfig;
use rustmlx::{Device, ExecMode, Result};

/// `alloc::live_bytes` is process-wide: tests in this binary run one at a time.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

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

fn build_synthetic_glm5next_gguf(arch_name: &str) -> Result<Vec<u8>> {
    let mut r = Rng::new(2026);
    let (vocab, d, h) = (64usize, 64usize, 4usize);
    let (d_c, d_nope, d_r, d_v, q_rank) = (32usize, 16usize, 16usize, 16usize, 32usize);
    let (hk, hv, dk, dv, conv_k, f_rank, g_rank) = (2usize, 4usize, 32usize, 16usize, 4usize, 16usize, 16usize);
    let (idx_h, idx_d, idx_topk, idx_kpool) = (2usize, 16usize, 8usize, 4usize);
    let (hc_mult, n_layers) = (4usize, 4usize); // 3:1 schedule -> layers 0,1,2 = KDA, layer 3 = DSA
    let (ff_dense, e, k_used, ff_moe, ff_sh) = (96usize, 4usize, 2usize, 48usize, 48usize);

    let md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String(arch_name.into())),
        (format!("{arch_name}.block_count"), Value::U32(n_layers as u32)),
        (format!("{arch_name}.embedding_length"), Value::U32(d as u32)),
        (format!("{arch_name}.attention.head_count"), Value::U32(h as u32)),
        (format!("{arch_name}.attention.head_count_kv"), Value::U32(1)),
        (format!("{arch_name}.attention.key_length"), Value::U32((d_nope + d_r) as u32)),
        (format!("{arch_name}.attention.value_length"), Value::U32(d_v as u32)),
        (format!("{arch_name}.attention.kv_lora_rank"), Value::U32(d_c as u32)),
        (format!("{arch_name}.attention.q_lora_rank"), Value::U32(q_rank as u32)),
        (format!("{arch_name}.rope.dimension_count"), Value::U32(d_r as u32)),
        (format!("{arch_name}.rope.freq_base"), Value::F32(10000.0)),
        (format!("{arch_name}.attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        (format!("{arch_name}.full_attention_interval"), Value::U32(4)),
        (format!("{arch_name}.hc_mult"), Value::U32(hc_mult as u32)),
        (format!("{arch_name}.mhc.sinkhorn_iters"), Value::U32(20)),
        (format!("{arch_name}.attention.index_head_count"), Value::U32(idx_h as u32)),
        (format!("{arch_name}.attention.index_head_dim"), Value::U32(idx_d as u32)),
        (format!("{arch_name}.attention.index_topk"), Value::U32(idx_topk as u32)),
        (format!("{arch_name}.attention.index_kpool"), Value::U32(idx_kpool as u32)),
        (format!("{arch_name}.attention.index_kpool_always_select_tail"), Value::Bool(true)),
        (format!("{arch_name}.attention.index_share_for_mtp_iteration"), Value::Bool(true)),
        (format!("{arch_name}.kda.num_k_heads"), Value::U32(hk as u32)),
        (format!("{arch_name}.kda.num_v_heads"), Value::U32(hv as u32)),
        (format!("{arch_name}.kda.head_k_dim"), Value::U32(dk as u32)),
        (format!("{arch_name}.kda.head_v_dim"), Value::U32(dv as u32)),
        (format!("{arch_name}.kda.conv_kernel"), Value::U32(conv_k as u32)),
        (format!("{arch_name}.feed_forward_length"), Value::U32(ff_dense as u32)),
        (format!("{arch_name}.leading_dense_block_count"), Value::U32(3)),
        (format!("{arch_name}.expert_count"), Value::U32(e as u32)),
        (format!("{arch_name}.expert_used_count"), Value::U32(k_used as u32)),
        (format!("{arch_name}.expert_feed_forward_length"), Value::U32(ff_moe as u32)),
        (format!("{arch_name}.expert_shared_feed_forward_length"), Value::U32(ff_sh as u32)),
        (format!("{arch_name}.expert_weights_norm"), Value::Bool(true)),
        (format!("{arch_name}.expert_gating_func"), Value::U32(2)), // sigmoid
        (format!("{arch_name}.expert_weights_scale"), Value::F32(1.5)),
    ];

    let mut specs: Vec<TensorSpec> = Vec::new();
    let mut blobs: Vec<Vec<u8>> = Vec::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let data = rand_f32(&mut r, n, scale, center);
        let mut dims = shape.to_vec();
        dims.reverse();
        specs.push(TensorSpec { name, ty: GgmlType::F32, dims });
        blobs.push(f32_bytes(&data));
    };

    add("token_embd.weight".into(), &[vocab, d], 0.3, 0.0);
    add("output_norm.weight".into(), &[d], 0.1, 1.0);
    add("output.weight".into(), &[vocab, d], 0.2, 0.0);

    let mhc_dim = 2 * hc_mult + hc_mult * hc_mult;
    let c_tot = 2 * hk * dk + hv * dv;
    for i in 0..n_layers {
        let p = format!("blk.{i}");
        add(format!("{p}.attn_norm.weight"), &[d], 0.1, 1.0);
        add(format!("{p}.ffn_norm.weight"), &[d], 0.1, 1.0);
        // 4-stream mHC for both attention/KDA and FFN sublayers
        for sub in ["attn_mhc", "ffn_mhc"] {
            add(format!("{p}.{sub}_proj.weight"), &[mhc_dim, d], 0.05, 0.0);
            add(format!("{p}.{sub}_pre.bias"), &[hc_mult], 0.1, 0.0);
            add(format!("{p}.{sub}_post.bias"), &[hc_mult], 0.1, 0.0);
            add(format!("{p}.{sub}_res.bias"), &[hc_mult, hc_mult], 0.2, 0.0);
        }

        if i < 3 {
            // KDA layer
            add(format!("{p}.kda_qkv.weight"), &[c_tot, d], 0.15, 0.0);
            add(format!("{p}.kda_conv1d.weight"), &[c_tot, conv_k], 0.15, 0.0);
            add(format!("{p}.kda_f_a.weight"), &[f_rank, d], 0.15, 0.0);
            add(format!("{p}.kda_f_b.weight"), &[hv * dk, f_rank], 0.15, 0.0);
            add(format!("{p}.kda_a_log"), &[hv], 0.2, -0.5);
            add(format!("{p}.kda_dt_bias"), &[hv * dk], 0.1, 0.0);
            add(format!("{p}.kda_beta.weight"), &[hv, d], 0.15, 0.0);
            add(format!("{p}.kda_g_a.weight"), &[g_rank, d], 0.15, 0.0);
            add(format!("{p}.kda_g_b.weight"), &[hv * dv, g_rank], 0.15, 0.0);
            add(format!("{p}.kda_norm.weight"), &[dv], 0.1, 1.0);
            add(format!("{p}.kda_out.weight"), &[d, hv * dv], 0.15, 0.0);
        } else {
            // DSA layer (MLA + KPool indexer)
            add(format!("{p}.attn_q_a.weight"), &[q_rank, d], 0.15, 0.0);
            add(format!("{p}.attn_q_a_norm.weight"), &[q_rank], 0.1, 1.0);
            add(format!("{p}.attn_q_b.weight"), &[h * (d_nope + d_r), q_rank], 0.15, 0.0);
            add(format!("{p}.attn_kv_a_mqa.weight"), &[d_c + d_r, d], 0.15, 0.0);
            add(format!("{p}.attn_kv_a_norm.weight"), &[d_c], 0.1, 1.0);
            // Pre-split GGUF layout: attn_k_b [H, d_c, d_nope], attn_v_b [H, d_v, d_c]
            add(format!("{p}.attn_k_b.weight"), &[h, d_c, d_nope], 0.15, 0.0);
            add(format!("{p}.attn_v_b.weight"), &[h, d_v, d_c], 0.15, 0.0);
            add(format!("{p}.attn_output.weight"), &[d, h * d_v], 0.15, 0.0);
            add(format!("{p}.indexer_q.weight"), &[idx_h * idx_d, d], 0.15, 0.0);
            add(format!("{p}.indexer_k.weight"), &[idx_d, d], 0.15, 0.0);
            add(format!("{p}.indexer_k_norm.weight"), &[idx_d], 0.1, 1.0);
            add(format!("{p}.indexer_weights.weight"), &[idx_h, d], 0.15, 0.0);
        }

        if i < 3 {
            add(format!("{p}.ffn_gate.weight"), &[ff_dense, d], 0.15, 0.0);
            add(format!("{p}.ffn_up.weight"), &[ff_dense, d], 0.15, 0.0);
            add(format!("{p}.ffn_down.weight"), &[d, ff_dense], 0.15, 0.0);
        } else {
            add(format!("{p}.ffn_gate_inp.weight"), &[e, d], 0.15, 0.0);
            add(format!("{p}.exp_probs_b.bias"), &[e], 0.1, 0.0);
            add(format!("{p}.ffn_gate_exps.weight"), &[e, ff_moe, d], 0.15, 0.0);
            add(format!("{p}.ffn_up_exps.weight"), &[e, ff_moe, d], 0.15, 0.0);
            add(format!("{p}.ffn_down_exps.weight"), &[e, d, ff_moe], 0.15, 0.0);
            add(format!("{p}.ffn_gate_shexp.weight"), &[ff_sh, d], 0.15, 0.0);
            add(format!("{p}.ffn_up_shexp.weight"), &[ff_sh, d], 0.15, 0.0);
            add(format!("{p}.ffn_down_shexp.weight"), &[d, ff_sh], 0.15, 0.0);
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

fn write_temp_gguf(tag: &str, bytes: &[u8]) -> Result<TmpPath> {
    let p = TmpPath::new("rustmlx_test", &format!("{tag}.gguf"));
    std::fs::write(&p, bytes).map_err(|e| rustmlx::Error::Io(format!("write temp gguf: {e}")))?;
    Ok(p)
}

#[test]
fn glm5next_gguf_hybrid_3to1_kda_dsa_mhc_end_to_end() -> Result<()> {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let bytes = build_synthetic_glm5next_gguf("glm5next")?;
    let path = write_temp_gguf("glm5next", &bytes)?;
    let tokens: [u32; 9] = [3, 17, 5, 42, 11, 28, 7, 19, 31];

    // 1. Load on GPU & CPU, verify 3:1 schedule and 0-ULP GPU == CPU in ExecMode::Exact
    let m_gpu = Gguf::open(&path, Device::Gpu)?.load_model()?;
    let m_cpu = Gguf::open(&path, Device::Cpu)?.load_model()?;
    let g5 = m_gpu.glm5.as_ref().expect("glm5 extra loaded");
    assert_eq!(
        g5.config.layer_types,
        vec![Glm5LayerKind::Kda, Glm5LayerKind::Kda, Glm5LayerKind::Kda, Glm5LayerKind::Dsa]
    );
    assert_eq!(g5.config.hc_mult, 4);
    assert_eq!(g5.config.index_kpool, 4);
    assert!(g5.config.index_kpool_always_select_tail);
    assert!(g5.config.index_share_for_mtp_iteration);

    let full_gpu = m_gpu.forward(&tokens, &mut m_gpu.new_cache(), false)?;
    let full_cpu = m_cpu.forward(&tokens, &mut m_cpu.new_cache(), false)?;
    assert_eq!(full_gpu.shape(), &[9, 64]);
    assert_eq!(full_gpu.to_bits()?, full_cpu.to_bits()?, "Glm5Next full forward GPU != CPU");

    // 2. Hybrid KvCache prefill (5 tokens, testing nv < b_sel tail-dedup) + incremental decode (tokens 5..9)
    let mut cache = m_gpu.new_cache();
    let p5 = m_gpu.forward(&tokens[..5], &mut cache, true)?;
    let full_p4 = full_gpu.try_slice(0, 4, 5)?.to_vec()?;
    let max_p4 = full_p4.iter().zip(p5.to_vec()?).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_p4 < 1e-4, "Glm5Next prefill token 4 (nv < b_sel) max diff {max_p4}");
    let d5 = m_gpu.forward(&tokens[5..6], &mut cache, true)?;
    let full_p5 = full_gpu.try_slice(0, 5, 6)?.to_vec()?;
    let max_p5 = full_p5.iter().zip(d5.to_vec()?).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_p5 < 1e-4, "Glm5Next decode token 5 (nv=1 < b_sel=2) vs full forward max diff {max_p5}");
    let _d6 = m_gpu.forward(&tokens[6..7], &mut cache, true)?;
    let _d7 = m_gpu.forward(&tokens[7..8], &mut cache, true)?;
    let d8 = m_gpu.forward(&tokens[8..9], &mut cache, true)?;
    assert_eq!(cache.len(), 9);
    let full_last = full_gpu.try_slice(0, 8, 9)?.to_vec()?;
    let inc_last = d8.to_vec()?;
    let max_inc = full_last.iter().zip(&inc_last).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_inc < 1e-4, "Glm5Next incremental decode vs full forward max diff {max_inc}");

    // 3. Atomic chunked prefill (chunk=3) matches unchunked full forward
    let mut chunk_cache = m_gpu.new_cache_with(KvCacheConfig {
        prefill_chunk: Some(3),
        ..Default::default()
    })?;
    let chunked = m_gpu.forward(&tokens, &mut chunk_cache, true)?;
    let max_chunk = full_last
        .iter()
        .zip(chunked.to_vec()?)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_chunk < 1e-4, "Glm5Next chunked prefill max diff {max_chunk}");

    // 4. ExecMode::Fast (fused T1 mHC Sinkhorn-Knopp + T1 KDA vec4 + T1 matmuls) parity vs Exact
    let mut m_fast = Gguf::open(&path, Device::Gpu)?.load_model()?;
    m_fast.exec_mode = ExecMode::Fast;
    let fast_out = m_fast.forward(&tokens, &mut m_fast.new_cache(), true)?;
    let max_fast = full_last
        .iter()
        .zip(fast_out.to_vec()?)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_fast < 1e-3, "Glm5Next ExecMode::Fast vs Exact max diff {max_fast}");
    let _ = std::fs::remove_file(&path);

    // 5. Verify dash-separated upstream alias `glm5-next` also loads cleanly
    let alias_bytes = build_synthetic_glm5next_gguf("glm5-next")?;
    let alias_path = write_temp_gguf("glm5_dash_next", &alias_bytes)?;
    let m_alias = Gguf::open(&alias_path, Device::Gpu)?.load_model()?;
    let _ = std::fs::remove_file(&alias_path);
    let alias_out = m_alias.forward(&tokens, &mut m_alias.new_cache(), true)?;
    assert_eq!(alias_out.to_bits()?, full_gpu.try_slice(0, 8, 9)?.to_bits()?);
    Ok(())
}

/// GLM-5 keeps its blocks outside `model.layers`: taps, the contrastive probe, excision and the
/// rank-k LoRA export are refused with an explicit `Unsupported` naming GLM-5.
#[test]
fn glm5_taps_and_abliteration_edits_are_refused() -> Result<()> {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    use rustmlx::abliterate::{DirectionBundle, DirectionConfig, ExciseConfig, Rank1LoraConfig, excise_model, probe_contrastive, to_rank1_lora};
    let bytes = build_synthetic_glm5next_gguf("glm5next")?;
    let path = write_temp_gguf("glm5next_taps", &bytes)?;
    let mut m = Gguf::open(&path, Device::Cpu)?.load_model()?;
    let _ = std::fs::remove_file(&path);
    let tokens = [3u32, 17, 5, 42];
    let unsupported = |r: Result<()>, what: &str| {
        let e = r.err().map(|e| e.to_string()).unwrap_or_default();
        assert!(e.contains("not supported on") && e.contains("GLM-5"), "{what}: {e:?}");
    };
    unsupported(m.hidden_states_at(&tokens, &[0]).map(drop), "hidden_states_at");
    unsupported(m.forward_tapped(&tokens, &mut m.new_cache(), false, 0).map(drop), "forward_tapped");
    let sets = vec![tokens.to_vec()];
    unsupported(probe_contrastive(&m, &sets, &sets, &[0], &DirectionConfig::default(), 1).map(drop), "probe_contrastive");
    let bundle = DirectionBundle { hidden_size: m.config.hidden_size, layers: vec![] };
    unsupported(excise_model(&mut m, &bundle, &ExciseConfig::dense_default(4)).map(drop), "excise_model");
    unsupported(to_rank1_lora(&m, &bundle, &Rank1LoraConfig::default_for(4)).map(drop), "to_rank1_lora");
    let cfg = rustmlx::abliterate::AutoSelectConfig::default();
    unsupported(rustmlx::abliterate::auto_select(&mut m, &bundle, &sets, &sets, &cfg).map(drop), "auto_select");
    unsupported(rustmlx::abliterate::SteerLayers::broadcast_all(&m).map(drop), "broadcast_all");
    Ok(())
}

/// GLM-5 refuses steering: a control vector is refused when it is loaded (not at the first
/// forward), naming GLM-5.
#[test]
fn glm5_control_vectors_are_refused_at_load() -> Result<()> {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner()); // loads move the allocator counters
    let bytes = build_synthetic_glm5next_gguf("glm5next")?;
    let path = write_temp_gguf("glm5next_cvec", &bytes)?;
    let m = Gguf::open(&path, Device::Cpu)?.load_model()?;
    let _ = std::fs::remove_file(&path);
    let d = m.config.hidden_size;
    let cvec = std::env::temp_dir().join(format!("rustmlx_test_glm5_cvec_{}.gguf", std::process::id()));
    let md = vec![("general.architecture".to_string(), Value::String("glm5next".into()))];
    let spec = TensorSpec { name: "direction.1".into(), ty: GgmlType::F32, dims: vec![d] };
    let mut w = GgufWriter::new(std::fs::File::create(&cvec).map_err(|e| rustmlx::Error::Io(e.to_string()))?, &md, vec![spec])?;
    w.write_tensor(&vec![0u8; d * 4])?;
    w.finish()?;
    let r = rustmlx::steer::load_control_vectors(&[(cvec.display().to_string(), 1.0)], None, &m);
    let _ = std::fs::remove_file(&cvec);
    let e = r.err().map(|e| e.to_string()).unwrap_or_default();
    assert!(e.contains("steering is not supported on GLM-5"), "{e:?}");
    Ok(())
}

/// GLM-5's forward does not apply adapters: LoRA and DPO trainers are refused when they are
/// built, naming GLM-5.
#[test]
fn glm5_training_is_refused_at_construction() -> Result<()> {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner()); // loads move the allocator counters
    let bytes = build_synthetic_glm5next_gguf("glm5next")?;
    let path = write_temp_gguf("glm5next_train", &bytes)?;
    let mut m = Gguf::open(&path, Device::Cpu)?.load_model()?;
    let _ = std::fs::remove_file(&path);
    assert_eq!(m.adapter_unsupported_arch(), Some("GLM-5"));
    m.adapter = Some(rustmlx::lora::LoraAdapter::new(&m, rustmlx::lora::LoraConfig::default())?);
    let lora = rustmlx::lora::LoraTrainer::new(&m, 1e-3, 0.0).err().map(|e| e.to_string()).unwrap_or_default();
    let dpo = rustmlx::dpo::DpoTrainer::new(&m, rustmlx::dpo::DpoConfig::orpo(0.1), 1e-3, 0.0).err().map(|e| e.to_string()).unwrap_or_default();
    for e in [lora, dpo] {
        assert!(e.contains("training is not supported on GLM-5"), "{e:?}");
    }
    Ok(())
}

/// `weight_bytes()` covers the GLM-5 trunk (KDA / DSA mixers, mHC weights, norms, MLP / MoE live
/// in `Glm5Extra`, not `LlamaModel::layers`): it holds at least every GGUF tensor's bytes and
/// equals the bytes the loaded model keeps resident once the file is closed (router memory
/// estimates and `/v1/models` read it).
#[test]
fn glm5_weight_bytes_counts_the_trunk() -> Result<()> {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let bytes = build_synthetic_glm5next_gguf("glm5next")?;
    let path = write_temp_gguf("glm5next_weight_bytes", &bytes)?;
    for dev in [Device::Gpu, Device::Cpu] {
        let before = rustmlx::alloc::live_bytes();
        let gguf = Gguf::open(&path, dev)?;
        // every tensor of the fixture is F32
        let tensor_bytes: usize = gguf.tensors().iter().map(|t| 4 * t.dims.iter().product::<usize>()).sum();
        let model = gguf.load_model()?;
        drop(gguf);
        let resident = (rustmlx::alloc::live_bytes() - before).max(0) as usize;
        let wb = model.weight_bytes();
        assert!(wb >= tensor_bytes, "{dev:?}: weight_bytes {wb} < the GGUF's {tensor_bytes} tensor bytes");
        assert_eq!(wb, resident, "{dev:?}: weight_bytes must equal the resident weight bytes");
        assert_eq!(model.base_weight_bytes(), wb);
    }
    let _ = std::fs::remove_file(&path);
    Ok(())
}
