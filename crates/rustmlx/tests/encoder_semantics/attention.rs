//! `AttnMask::BidirectionalWindow` through the flash attentions and encoder `ExecMode::Fast`
//! routing:
//! - T2 opt-in `Array::try_flash_attention` remains fail-closed on `BidirectionalWindow` on both
//!   GPU and CPU.
//! - T1 `Array::try_fast_flash_attention` accepts `BidirectionalWindow` on both devices (falling
//!   back bit-exact to T2 attention for `Tq < 16` and using T1 `simdgroup_matrix` flash prefill
//!   for `Tq >= 16`, `D in {64, 128, 256, 512}`).
//! - ModernBERT (`D = 64`, local SWA + global) and EmbeddingGemma (`D = 256`, 5:1 SWA) route
//!   `ExecMode::Fast` attention through `FastFlashAttention` while keeping `ExecMode::Exact`
//!   bit-identical `GPU == CPU`.

use crate::host::{Tensors, det_f32, temp_dir};
use rustmlx::bert::Pooling;
use rustmlx::encoder::EncoderModel;
use rustmlx::{Array, AttnMask, Device, Dtype, ExecMode};

fn assert_vec_close(got: &[f32], want: &[f32], abs_tol: f32, rel_tol: f32, ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: len mismatch");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(g.is_finite() && w.is_finite(), "{ctx}[{i}]: non-finite got={g} want={w}");
        let diff = (g - w).abs();
        assert!(
            diff <= abs_tol + rel_tol * w.abs(),
            "{ctx}[{i}]: got={g} want={w} diff={diff} (abs_tol={abs_tol} rel_tol={rel_tol})"
        );
    }
}

fn count_prim(a: &Array, prim: &str) -> usize {
    rustmlx::graph_stats(&[a]).into_iter().find(|(n, _)| n == prim).map_or(0, |(_, c)| c)
}

#[test]
fn t2_flash_refuses_and_t1_fast_flash_supports_bidirectional_window() {
    for &dt in &[Dtype::F32, Dtype::F16, Dtype::BF16] {
        for &(tq, tk, d) in &[(2usize, 600usize, 64usize), (24, 24, 64), (40, 40, 128)] {
            let (b, h, hkv) = (1, 4, 2);
            let mask = AttnMask::BidirectionalWindow { half_window: 3 };
            let scale = 1.0 / (d as f32).sqrt();
            let mk_qkv = |dev: Device| {
                let mk = |n: usize, seed: u64, s: &[usize]| {
                    Array::from_slice(&det_f32(n, seed, 0.5), s, dev).unwrap().try_astype(dt).unwrap()
                };
                (
                    mk(b * h * tq * d, 1, &[b, h, tq, d]),
                    mk(b * hkv * tk * d, 2, &[b, hkv, tk, d]),
                    mk(b * hkv * tk * d, 3, &[b, hkv, tk, d]),
                )
            };

            // 1. T2 opt-in `try_flash_attention` stays fail-closed on both devices.
            for dev in [Device::Gpu, Device::Cpu] {
                let (q, k, v) = mk_qkv(dev);
                assert!(
                    Array::try_flash_attention(&q, &k, &v, scale, mask).is_err(),
                    "T2 flash must refuse BidirectionalWindow on {dev:?} {dt:?} tq={tq} d={d}"
                );
            }

            // 2. T1 `try_fast_flash_attention` succeeds on both devices and matches T2 exact.
            let (qg, kg, vg) = mk_qkv(Device::Gpu);
            let (qc, kc, vc) = mk_qkv(Device::Cpu);
            let fast_gpu = Array::try_fast_flash_attention(&qg, &kg, &vg, scale, mask).unwrap();
            let exact_gpu = Array::try_attention(&qg, &kg, &vg, scale, mask).unwrap();
            let fast_cpu = Array::try_fast_flash_attention(&qc, &kc, &vc, scale, mask).unwrap();

            if tq < 16 {
                // Below T1_FLASH_MIN_TQ, GPU falls back to T2 exact attention (0-ULP).
                assert_eq!(
                    fast_gpu.to_bits().unwrap(),
                    exact_gpu.to_bits().unwrap(),
                    "fast flash fallback {dt:?} tq={tq} d={d} must be bit-exact"
                );
            }
            let tol = match dt {
                Dtype::F32 => 3e-3,
                Dtype::F16 => 5e-3,
                _ => 2e-2,
            };
            let fg = fast_gpu.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let eg = exact_gpu.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let fc = fast_cpu.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            assert_vec_close(&fg, &eg, tol, tol, &format!("fast_gpu vs exact {dt:?} tq={tq} d={d}"));
            assert_vec_close(&fc, &eg, tol, tol, &format!("fast_cpu vs exact {dt:?} tq={tq} d={d}"));
        }
    }
}

#[test]
fn modernbert_d64_fast_vs_exact_parity() {
    let dir = temp_dir("modernbert-fast");
    let (v, h, hd, inter) = (32usize, 2usize, 64usize, 192usize);
    let d = h * hd;
    std::fs::write(
        dir.join("config.json"),
        format!(
            r#"{{
              "model_type": "modernbert",
              "hidden_size": {d},
              "num_hidden_layers": 4,
              "num_attention_heads": {h},
              "intermediate_size": {inter},
              "vocab_size": {v},
              "max_position_embeddings": 128,
              "norm_eps": 1e-5,
              "norm_bias": false,
              "global_attn_every_n_layers": 3,
              "local_attention": 16,
              "local_rope_theta": 10000.0,
              "global_rope_theta": 160000.0,
              "hidden_activation": "gelu"
            }}"#
        ),
    )
    .unwrap();
    let mut t = Tensors::default();
    t.push("embeddings.tok_embeddings.weight", &[v, d], 1, 0.15);
    t.push("embeddings.norm.weight", &[d], 2, 1.0);
    t.push("final_norm.weight", &[d], 3, 1.0);
    for l in 0..4 {
        let b = 200 + (l as u64) * 10;
        let lp = format!("layers.{l}");
        if l > 0 {
            t.push(&format!("{lp}.attn_norm.weight"), &[d], b, 1.0);
        }
        t.push(&format!("{lp}.attn.Wqkv.weight"), &[3 * d, d], b + 1, 0.08);
        t.push(&format!("{lp}.attn.Wo.weight"), &[d, d], b + 2, 0.08);
        t.push(&format!("{lp}.mlp_norm.weight"), &[d], b + 3, 1.0);
        t.push(&format!("{lp}.mlp.Wi.weight"), &[2 * inter, d], b + 4, 0.08);
        t.push(&format!("{lp}.mlp.Wo.weight"), &[d, inter], b + 5, 0.08);
    }
    t.save(&dir);

    let mut mg = EncoderModel::load(&dir, Device::Gpu).unwrap();
    let mc = EncoderModel::load(&dir, Device::Cpu).unwrap();
    let toks: Vec<u32> = (0..40).map(|i| ((i * 7 + 3) % v) as u32).collect();

    // ExecMode::Exact: 0-ULP GPU == CPU and strictly T2 Attention (no FastFlashAttention).
    let exact_gpu_h = mg.forward(&toks).unwrap();
    assert_eq!(count_prim(&exact_gpu_h, "Attention"), 4);
    assert_eq!(count_prim(&exact_gpu_h, "FastFlashAttention"), 0);
    let exact_cpu_h = mc.forward(&toks).unwrap();
    assert_eq!(exact_gpu_h.to_bits().unwrap(), exact_cpu_h.to_bits().unwrap(), "ModernBERT Exact GPU != CPU");
    let exact_emb = mg.embed(&toks, Some(Pooling::Mean), None, Some(true)).unwrap().to_vec().unwrap();

    // ExecMode::Fast: routes all 4 layers (2 global + 2 local SWA) to FastFlashAttention.
    mg.set_exec_mode(ExecMode::Fast);
    let fast_gpu_h = mg.forward(&toks).unwrap();
    assert_eq!(count_prim(&fast_gpu_h, "FastFlashAttention"), 4);
    assert_eq!(count_prim(&fast_gpu_h, "Attention"), 0);
    assert_vec_close(
        &fast_gpu_h.to_vec().unwrap(),
        &exact_gpu_h.to_vec().unwrap(),
        2e-2,
        2e-2,
        "ModernBERT D=64 forward Fast vs Exact",
    );
    let fast_emb = mg.embed(&toks, Some(Pooling::Mean), None, Some(true)).unwrap().to_vec().unwrap();
    assert_vec_close(&fast_emb, &exact_emb, 1e-2, 1e-2, "ModernBERT D=64 embed Fast vs Exact");

    // Equal-length batch uses FastFlashAttention; ragged batch falls back cleanly to masked path.
    let toks2: Vec<u32> = (0..40).map(|i| ((i * 5 + 1) % v) as u32).collect();
    let (eq_h, _) = mg.forward_batch(&[&toks, &toks2], 0).unwrap();
    assert_eq!(count_prim(&eq_h, "FastFlashAttention"), 4);
    let (rag_h, _) = mg.forward_batch(&[&toks, &toks2[..34]], 0).unwrap();
    assert_eq!(count_prim(&rag_h, "FastFlashAttention"), 0);
    let rag_fast_emb = mg.embed_batch(&[&toks, &toks2[..34]], Some(Pooling::Mean), None, Some(true)).unwrap().to_vec().unwrap();
    mg.set_exec_mode(ExecMode::Exact);
    let (rag_exact, _) = mg.forward_batch(&[&toks, &toks2[..34]], 0).unwrap();
    assert_vec_close(&rag_h.to_vec().unwrap(), &rag_exact.to_vec().unwrap(), 2e-2, 2e-2, "ModernBERT ragged Fast vs Exact");
    let rag_exact_emb = mg.embed_batch(&[&toks, &toks2[..34]], Some(Pooling::Mean), None, Some(true)).unwrap().to_vec().unwrap();
    assert_vec_close(&rag_fast_emb, &rag_exact_emb, 1e-2, 1e-2, "ModernBERT ragged embed Fast vs Exact");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn gemma_embedding_d256_fast_vs_exact_parity() {
    let dir = temp_dir("gemma-embed-fast");
    let (v, h, hkv, hd, inter) = (32usize, 2usize, 1usize, 256usize, 256usize);
    let d = 256usize;
    std::fs::write(
        dir.join("config.json"),
        format!(
            r#"{{
              "model_type": "gemma3_text",
              "use_bidirectional_attention": true,
              "hidden_size": {d},
              "num_hidden_layers": 6,
              "num_attention_heads": {h},
              "num_key_value_heads": {hkv},
              "head_dim": {hd},
              "intermediate_size": {inter},
              "vocab_size": {v},
              "max_position_embeddings": 128,
              "sliding_window": 16,
              "sliding_window_pattern": 6,
              "rope_theta": 1000000.0,
              "rope_local_base_freq": 10000.0,
              "rms_norm_eps": 1e-6
            }}"#
        ),
    )
    .unwrap();
    let mut t = Tensors::default();
    t.push("embed_tokens.weight", &[v, d], 1, 0.08);
    t.push("norm.weight", &[d], 2, 0.05);
    t.push("dense_2.weight", &[d, d], 3, 0.05);
    t.push("dense_3.weight", &[d, d], 4, 0.05);
    for l in 0..6 {
        let b = 400 + (l as u64) * 20;
        let lp = format!("layers.{l}");
        t.push(&format!("{lp}.input_layernorm.weight"), &[d], b, 0.05);
        t.push(&format!("{lp}.self_attn.q_proj.weight"), &[h * hd, d], b + 1, 0.04);
        t.push(&format!("{lp}.self_attn.k_proj.weight"), &[hkv * hd, d], b + 2, 0.04);
        t.push(&format!("{lp}.self_attn.v_proj.weight"), &[hkv * hd, d], b + 3, 0.04);
        t.push(&format!("{lp}.self_attn.q_norm.weight"), &[hd], b + 4, 0.05);
        t.push(&format!("{lp}.self_attn.k_norm.weight"), &[hd], b + 5, 0.05);
        t.push(&format!("{lp}.self_attn.o_proj.weight"), &[d, h * hd], b + 6, 0.04);
        t.push(&format!("{lp}.post_attention_layernorm.weight"), &[d], b + 7, 0.05);
        t.push(&format!("{lp}.pre_feedforward_layernorm.weight"), &[d], b + 8, 0.05);
        t.push(&format!("{lp}.mlp.gate_proj.weight"), &[inter, d], b + 9, 0.04);
        t.push(&format!("{lp}.mlp.up_proj.weight"), &[inter, d], b + 10, 0.04);
        t.push(&format!("{lp}.mlp.down_proj.weight"), &[d, inter], b + 11, 0.04);
        t.push(&format!("{lp}.post_feedforward_layernorm.weight"), &[d], b + 12, 0.05);
    }
    t.save(&dir);

    let mut mg = EncoderModel::load(&dir, Device::Gpu).unwrap();
    let mc = EncoderModel::load(&dir, Device::Cpu).unwrap();
    let toks: Vec<u32> = (0..40).map(|i| ((i * 11 + 2) % v) as u32).collect();

    // ExecMode::Exact: 0-ULP GPU == CPU and strictly T2 Attention.
    let exact_gpu_h = mg.forward(&toks).unwrap();
    assert_eq!(count_prim(&exact_gpu_h, "Attention"), 6);
    assert_eq!(count_prim(&exact_gpu_h, "FastFlashAttention"), 0);
    let exact_cpu_h = mc.forward(&toks).unwrap();
    assert_eq!(exact_gpu_h.to_bits().unwrap(), exact_cpu_h.to_bits().unwrap(), "EmbeddingGemma Exact GPU != CPU");
    let exact_emb = mg.embed(&toks, Some(Pooling::Mean), Some(128), Some(true)).unwrap().to_vec().unwrap();

    // ExecMode::Fast: routes all 6 layers (5 SWA + 1 global, D=256 wide kernel) to FastFlashAttention.
    mg.set_exec_mode(ExecMode::Fast);
    let fast_gpu_h = mg.forward(&toks).unwrap();
    assert_eq!(count_prim(&fast_gpu_h, "FastFlashAttention"), 6);
    assert_eq!(count_prim(&fast_gpu_h, "Attention"), 0);
    assert_vec_close(
        &fast_gpu_h.to_vec().unwrap(),
        &exact_gpu_h.to_vec().unwrap(),
        2e-2,
        2e-2,
        "EmbeddingGemma D=256 forward Fast vs Exact",
    );
    let fast_emb = mg.embed(&toks, Some(Pooling::Mean), Some(128), Some(true)).unwrap().to_vec().unwrap();
    assert_vec_close(&fast_emb, &exact_emb, 1e-2, 1e-2, "EmbeddingGemma D=256 embed Fast vs Exact");

    // Equal-length batch routes through FastFlashAttention; ragged batch stays on masked fallback.
    let toks2: Vec<u32> = (0..40).map(|i| ((i * 7 + 5) % v) as u32).collect();
    let (eq_h, _) = mg.forward_batch(&[&toks, &toks2], 0).unwrap();
    assert_eq!(count_prim(&eq_h, "FastFlashAttention"), 6);
    let (rag_h, _) = mg.forward_batch(&[&toks, &toks2[..34]], 0).unwrap();
    assert_eq!(count_prim(&rag_h, "FastFlashAttention"), 0);
    mg.set_exec_mode(ExecMode::Exact);
    let (rag_exact, _) = mg.forward_batch(&[&toks, &toks2[..34]], 0).unwrap();
    assert_vec_close(&rag_h.to_vec().unwrap(), &rag_exact.to_vec().unwrap(), 2e-2, 2e-2, "EmbeddingGemma ragged Fast vs Exact");

    let _ = std::fs::remove_dir_all(&dir);
}
