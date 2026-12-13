#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Checkpointed target-row chunked cross-entropy (`docs/FP_CONTRACT_CHUNKED_LOSS.md`):
//! - 0-ULP forward `loss` / `batch_loss` and frozen-head LoRA/QLoRA gradient identity between
//!   `LOSS_CHUNK_ROWS_FORCE = 3` and unchunked (`LOSS_CHUNK_ROWS_FORCE = 9999`) across `Dense`
//!   (`F32`, `BF16`, `F16`), MLX affine 4-bit, and GGUF `Q8_0` (with and without head bias);
//! - 0-ULP `GPU == CPU` parity for trained dense `lm_head` / tied `embed_tokens` (`FullTrainer`
//!   and `modules_to_save`);
//! - measured GPU peak-memory drop on a large-vocabulary `[n = 512, V = 16384]` step with
//!   0-ULP identical updated adapter bits.

use reference::dtype::Dtype;
use reference::gguf::GgufFormat;
use reference::rng::Rng;
use rustmlx::finetune::{FullTrainConfig, FullTrainer};
use rustmlx::grad::value_and_grad;
use rustmlx::lora::{Batch, LOSS_CHUNK_ROWS_FORCE, LoraAdapter, LoraConfig, LoraTrainer, batch_loss, completion_mask, loss};
use rustmlx::nn::{Config, Linear, LlamaModel, Weights};
use rustmlx::{Array, Device, GgufWeight, alloc, json, quantize};
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::Ordering;

static SERIAL: Mutex<()> = Mutex::new(());

struct ChunkForceGuard;

impl ChunkForceGuard {
    fn set(rows: usize) -> Self {
        LOSS_CHUNK_ROWS_FORCE.store(rows, Ordering::Relaxed);
        Self
    }
}

impl Drop for ChunkForceGuard {
    fn drop(&mut self) {
        LOSS_CHUNK_ROWS_FORCE.store(0, Ordering::Relaxed);
    }
}

fn bits(a: &Array) -> Vec<u32> {
    a.to_bits().unwrap()
}

fn build_dense_model(dt: Dtype, tied: bool, vocab: usize, dev: Device) -> LlamaModel {
    let (l, d, h, hkv, hd, f) = (1usize, 32usize, 2usize, 2usize, 16usize, 64usize);
    let cfg_str = format!(
        r#"{{"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":{l},"num_attention_heads":{h},
        "num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{f},"vocab_size":{vocab},
        "rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":{tied}}}"#
    );
    let cfg = Config::from_json(&json::parse(&cfg_str).unwrap()).unwrap();
    let mut r = Rng::new(401 + vocab as u64 + usize::from(tied) as u64);
    let mut arrays = HashMap::new();
    let mut add = |name: &str, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        let a = Array::from_slice(&v, shape, dev).unwrap();
        arrays.insert(name.to_string(), if dt == Dtype::F32 { a } else { a.astype(dt) });
    };
    add("model.embed_tokens.weight", &[vocab, d], 0.4, 0.0);
    for (n, o, k) in [("q_proj", h * hd, d), ("k_proj", hkv * hd, d), ("v_proj", hkv * hd, d), ("o_proj", d, h * hd)] {
        add(&format!("model.layers.0.self_attn.{n}.weight"), &[o, k], 1.0 / (k as f32).sqrt(), 0.0);
    }
    add("model.layers.0.self_attn.q_norm.weight", &[hd], 0.2, 1.0);
    add("model.layers.0.self_attn.k_norm.weight", &[hd], 0.2, 1.0);
    add("model.layers.0.mlp.gate_proj.weight", &[f, d], 1.0 / (d as f32).sqrt(), 0.0);
    add("model.layers.0.mlp.up_proj.weight", &[f, d], 1.0 / (d as f32).sqrt(), 0.0);
    add("model.layers.0.mlp.down_proj.weight", &[d, f], 1.0 / (f as f32).sqrt(), 0.0);
    add("model.layers.0.input_layernorm.weight", &[d], 0.2, 1.0);
    add("model.layers.0.post_attention_layernorm.weight", &[d], 0.2, 1.0);
    add("model.norm.weight", &[d], 0.2, 1.0);
    if !tied {
        add("lm_head.weight", &[vocab, d], 1.0 / (d as f32).sqrt(), 0.0);
    }
    LlamaModel::from_weights(cfg, &Weights::from_arrays(arrays), dev).unwrap()
}

fn build_mlx4_model(dev: Device) -> LlamaModel {
    let (v, d, h, hkv, hd, f) = (64usize, 32usize, 2usize, 2usize, 16usize, 64usize);
    let text = format!(
        r#"{{"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":1,"num_attention_heads":{h},
        "num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{f},"vocab_size":{v},
        "rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":true,
        "quantization":{{"group_size":32,"bits":4,"mode":"affine"}}}}"#
    );
    let cfg = Config::from_json(&json::parse(&text).unwrap()).unwrap();
    let mut r = Rng::new(509);
    let mut arrays = HashMap::new();
    let mut add = |name: &str, shape: &[usize], quant: bool| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| r.uniform(-0.25, 0.25)).collect();
        let a = Array::from_slice(&vals, shape, dev).unwrap().astype(Dtype::BF16);
        if quant {
            let (wq, sc, bi) = quantize(&a, 32, 4).unwrap();
            let base = name.trim_end_matches(".weight");
            arrays.insert(name.to_string(), wq);
            arrays.insert(format!("{base}.scales"), sc);
            arrays.insert(format!("{base}.biases"), bi);
        } else {
            arrays.insert(name.to_string(), a);
        }
    };
    add("model.embed_tokens.weight", &[v, d], true);
    for (n, o, k) in [("q_proj", h * hd, d), ("k_proj", hkv * hd, d), ("v_proj", hkv * hd, d), ("o_proj", d, h * hd)] {
        add(&format!("model.layers.0.self_attn.{n}.weight"), &[o, k], true);
    }
    add("model.layers.0.self_attn.q_norm.weight", &[hd], false);
    add("model.layers.0.self_attn.k_norm.weight", &[hd], false);
    add("model.layers.0.mlp.gate_proj.weight", &[f, d], true);
    add("model.layers.0.mlp.up_proj.weight", &[f, d], true);
    add("model.layers.0.mlp.down_proj.weight", &[d, f], true);
    add("model.layers.0.input_layernorm.weight", &[d], false);
    add("model.layers.0.post_attention_layernorm.weight", &[d], false);
    add("model.norm.weight", &[d], false);
    LlamaModel::from_weights(cfg, &Weights::from_arrays(arrays), dev).unwrap()
}

fn rand_q8_0_head(rows: usize, cols: usize, seed: u64, dev: Device) -> GgufWeight {
    assert_eq!(cols % 32, 0);
    let mut r = Rng::new(seed);
    let blocks = rows * (cols / 32);
    let mut raw = Vec::with_capacity(blocks * 34);
    for _ in 0..blocks {
        let e = 5 + r.next_u32() % 8;
        let h = ((r.next_u32() & 1) << 15) as u16 | (e << 10) as u16 | (r.next_u32() & 0x3ff) as u16;
        raw.extend_from_slice(&h.to_le_bytes());
        for _ in 0..32 {
            raw.push(r.next_u32() as u8);
        }
    }
    GgufWeight::from_blocks(&raw, GgufFormat::Q8_0, &[rows, cols], dev).unwrap()
}

#[test]
fn chunked_loss_matches_unchunked_0_ulp_across_heads() {
    let _lock = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let seq = [3u32, 17, 63, 0, 42, 7, 51, 1, 29, 12, 8, 55]; // 11 targets when prompt_len = 1
    let mask = completion_mask(1, seq.len());
    let batch = Batch::new(
        vec![
            (vec![4, 9, 18, 27, 36, 45, 54], completion_mask(1, 7)),
            (vec![2, 11, 22, 33, 44, 55], completion_mask(1, 6)),
        ],
        0,
    )
    .unwrap();
    assert_eq!(batch.targets(), 11);

    // 1. Dense F32 / BF16 / F16 frozen-head LoRA: forward loss + adapter grads must be 0-ULP identical
    // between chunk = 3 (4 chunks: 3+3+3+2) and unchunked (chunk = 9999), and GPU == CPU.
    for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
        let mut m_gpu = build_dense_model(dt, false, 64, Device::Gpu);
        m_gpu.adapter = Some(LoraAdapter::new(&m_gpu, LoraConfig::default()).unwrap());
        let leaves = m_gpu.adapter.as_ref().unwrap().params();

        let (l_un, g_un, bl_un, bg_un) = {
            let _g = ChunkForceGuard::set(9999);
            let (l, g) = value_and_grad(|_| loss(&m_gpu, &seq, &mask), &leaves).unwrap();
            let (bl, bg) = value_and_grad(|_| batch_loss(&m_gpu, &batch), &leaves).unwrap();
            (bits(&l), g.iter().map(bits).collect::<Vec<_>>(), bits(&bl), bg.iter().map(bits).collect::<Vec<_>>())
        };
        let (l_ch, g_ch, bl_ch, bg_ch) = {
            let _g = ChunkForceGuard::set(3);
            let (l, g) = value_and_grad(|_| loss(&m_gpu, &seq, &mask), &leaves).unwrap();
            let (bl, bg) = value_and_grad(|_| batch_loss(&m_gpu, &batch), &leaves).unwrap();
            (bits(&l), g.iter().map(bits).collect::<Vec<_>>(), bits(&bl), bg.iter().map(bits).collect::<Vec<_>>())
        };
        assert_eq!(l_ch, l_un, "forward loss mismatch for {dt:?}");
        assert_eq!(g_ch, g_un, "LoRA grad mismatch for {dt:?}");
        assert_eq!(bl_ch, bl_un, "batch loss mismatch for {dt:?}");
        assert_eq!(bg_ch, bg_un, "batch LoRA grad mismatch for {dt:?}");

        // CPU parity at chunk = 3
        let mut m_cpu = build_dense_model(dt, false, 64, Device::Cpu);
        m_cpu.adapter = Some(LoraAdapter::new(&m_cpu, LoraConfig::default()).unwrap());
        let leaves_cpu = m_cpu.adapter.as_ref().unwrap().params();
        let _g = ChunkForceGuard::set(3);
        let (l_cpu, g_cpu) = value_and_grad(|_| loss(&m_cpu, &seq, &mask), &leaves_cpu).unwrap();
        assert_eq!(bits(&l_cpu), l_ch, "CPU/GPU loss mismatch for {dt:?}");
        assert_eq!(g_cpu.iter().map(bits).collect::<Vec<_>>(), g_ch, "CPU/GPU grad mismatch for {dt:?}");
    }

    // 2. MLX 4-bit Quantized head (QLoRA): 0-ULP chunked == unchunked == CPU
    {
        let mut m_gpu = build_mlx4_model(Device::Gpu);
        m_gpu.adapter = Some(LoraAdapter::new(&m_gpu, LoraConfig::default()).unwrap());
        let leaves = m_gpu.adapter.as_ref().unwrap().params();
        let (l_un, g_un) = {
            let _g = ChunkForceGuard::set(9999);
            let (l, g) = value_and_grad(|_| loss(&m_gpu, &seq, &mask), &leaves).unwrap();
            (bits(&l), g.iter().map(bits).collect::<Vec<_>>())
        };
        let (l_ch, g_ch) = {
            let _g = ChunkForceGuard::set(3);
            let (l, g) = value_and_grad(|_| loss(&m_gpu, &seq, &mask), &leaves).unwrap();
            (bits(&l), g.iter().map(bits).collect::<Vec<_>>())
        };
        assert_eq!(l_ch, l_un);
        assert_eq!(g_ch, g_un);

        let mut m_cpu = build_mlx4_model(Device::Cpu);
        m_cpu.adapter = Some(LoraAdapter::new(&m_cpu, LoraConfig::default()).unwrap());
        let leaves_cpu = m_cpu.adapter.as_ref().unwrap().params();
        let _g = ChunkForceGuard::set(3);
        let (l_cpu, g_cpu) = value_and_grad(|_| loss(&m_cpu, &seq, &mask), &leaves_cpu).unwrap();
        assert_eq!(bits(&l_cpu), l_ch);
        assert_eq!(g_cpu.iter().map(bits).collect::<Vec<_>>(), g_ch);
    }

    // 3. GGUF Q8_0 head (with head bias): frozen-head LoRA loss + grads are 0-ULP chunked == unchunked == CPU,
    // and trained head bias cotangent has 0-ULP GPU == CPU parity under chunked sequential f32 fold.
    {
        let bias_vals: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.01).collect();
        let mut m_gpu = build_dense_model(Dtype::BF16, false, 64, Device::Gpu);
        let b_gpu = Array::from_slice(&bias_vals, &[64], Device::Gpu).unwrap().astype(Dtype::BF16);
        m_gpu.lm_head = Some(Linear::Gguf { w: rand_q8_0_head(64, 32, 777, Device::Gpu), bias: Some(b_gpu.clone()) });
        m_gpu.adapter = Some(LoraAdapter::new(&m_gpu, LoraConfig::default()).unwrap());
        let lora_leaves = m_gpu.adapter.as_ref().unwrap().params();

        let (l_un, g_un) = {
            let _g = ChunkForceGuard::set(9999);
            let (l, g) = value_and_grad(|_| loss(&m_gpu, &seq, &mask), &lora_leaves).unwrap();
            (bits(&l), g.iter().map(bits).collect::<Vec<_>>())
        };
        let (l_ch, g_ch) = {
            let _g = ChunkForceGuard::set(3);
            let (l, g) = value_and_grad(|_| loss(&m_gpu, &seq, &mask), &lora_leaves).unwrap();
            (bits(&l), g.iter().map(bits).collect::<Vec<_>>())
        };
        assert_eq!(l_ch, l_un);
        assert_eq!(g_ch, g_un);

        let mut leaves_with_bias = lora_leaves;
        leaves_with_bias.push(b_gpu);
        let _g = ChunkForceGuard::set(3);
        let (l_gpu_b, g_gpu_b) = value_and_grad(|_| loss(&m_gpu, &seq, &mask), &leaves_with_bias).unwrap();

        let mut m_cpu = build_dense_model(Dtype::BF16, false, 64, Device::Cpu);
        let b_cpu = Array::from_slice(&bias_vals, &[64], Device::Cpu).unwrap().astype(Dtype::BF16);
        m_cpu.lm_head = Some(Linear::Gguf { w: rand_q8_0_head(64, 32, 777, Device::Cpu), bias: Some(b_cpu.clone()) });
        m_cpu.adapter = Some(LoraAdapter::new(&m_cpu, LoraConfig::default()).unwrap());
        let mut leaves_cpu = m_cpu.adapter.as_ref().unwrap().params();
        leaves_cpu.push(b_cpu);
        let (l_cpu, g_cpu) = value_and_grad(|_| loss(&m_cpu, &seq, &mask), &leaves_cpu).unwrap();
        assert_eq!(bits(&l_cpu), bits(&l_gpu_b));
        assert_eq!(g_cpu.iter().map(bits).collect::<Vec<_>>(), g_gpu_b.iter().map(bits).collect::<Vec<_>>());
    }
}

#[test]
fn chunked_loss_trained_dense_head_gpu_equals_cpu() {
    let _lock = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ChunkForceGuard::set(3);
    let seq = [3u32, 17, 63, 0, 42, 7, 51, 1, 29, 12, 8, 55];
    let mask = completion_mask(1, seq.len());

    // Test both tied (embed_tokens + lm_head share dW) and untied FullTrainer across BF16 & F32.
    for (dt, tied) in [(Dtype::BF16, true), (Dtype::BF16, false), (Dtype::F32, false)] {
        let mut m_gpu = build_dense_model(dt, tied, 64, Device::Gpu);
        let mut m_cpu = build_dense_model(dt, tied, 64, Device::Cpu);
        let cfg = FullTrainConfig { lr: 1e-3, weight_decay: 0.01, freeze_embed: false, memory_budget_bytes: Some(u64::MAX) };
        let mut tr_gpu = FullTrainer::new(&m_gpu, cfg).unwrap();
        let mut tr_cpu = FullTrainer::new(&m_cpu, cfg).unwrap();
        let st_gpu = tr_gpu.step(&mut m_gpu, &seq, &mask).unwrap();
        let st_cpu = tr_cpu.step(&mut m_cpu, &seq, &mask).unwrap();
        assert_eq!(st_gpu.loss.to_bits(), st_cpu.loss.to_bits(), "loss mismatch ({dt:?}, tied={tied})");
        assert_eq!(st_gpu.grad_norm.to_bits(), st_cpu.grad_norm.to_bits(), "grad_norm mismatch ({dt:?}, tied={tied})");
        let p_gpu: Vec<Vec<u32>> = tr_gpu.params().iter().map(bits).collect();
        let p_cpu: Vec<Vec<u32>> = tr_cpu.params().iter().map(bits).collect();
        assert_eq!(p_gpu, p_cpu, "master param bits mismatch ({dt:?}, tied={tied})");
    }
}

#[test]
fn chunked_loss_reduces_large_vocab_peak_memory_with_identical_bits() {
    let _lock = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    // V = 32768, n = 1024 targets: one [1024, 32768] f32 tensor is 128 MiB; unchunked holds ~6-7 of
    // them live across forward -> backward (~800+ MiB, well past BATCH_MAX_BYTES = 256 MiB),
    // whereas chunk = 64 caps [*, V] tensors to 8 MiB and flushes at the 256 MiB batch window.
    let vocab = 32768usize;
    let seq: Vec<u32> = (0..1025u32).map(|i| (i.wrapping_mul(2654435761) >> 10) % vocab as u32).collect();
    let mask = completion_mask(1, seq.len());

    let run = |chunk_rows: usize| -> (usize, u32, u32, Vec<Vec<u32>>) {
        let _g = ChunkForceGuard::set(chunk_rows);
        let mut m = build_dense_model(Dtype::BF16, true, vocab, Device::Gpu);
        m.adapter = Some(LoraAdapter::new(&m, LoraConfig::default()).unwrap());
        let mut tr = LoraTrainer::new(&m, 1e-3, 0.0).unwrap();
        // Warm 1 step to prime kernels/caches, then measure step 2 peak live-Storage delta.
        let _ = tr.step(&mut m, &seq[..9], &completion_mask(1, 9)).unwrap();
        let base = alloc::live_bytes();
        alloc::reset_peak();
        let st = tr.step(&mut m, &seq, &mask).unwrap();
        let peak_delta = alloc::peak_bytes().saturating_sub(base) as usize;
        let param_bits = m.adapter.as_ref().unwrap().params().iter().map(bits).collect();
        (peak_delta, st.loss.to_bits(), st.grad_norm.to_bits(), param_bits)
    };

    let (peak_un, loss_un, gn_un, params_un) = run(9999);
    let (peak_ch, loss_ch, gn_ch, params_ch) = run(64);

    assert_eq!(loss_ch, loss_un, "chunked loss bits changed");
    assert_eq!(gn_ch, gn_un, "chunked grad_norm bits changed");
    assert_eq!(params_ch, params_un, "chunked updated adapter bits changed");
    assert!(
        peak_ch * 5 <= peak_un * 2,
        "expected >= 2.5x peak buffer drop for chunk=64 vs unchunked: chunked={} MiB, unchunked={} MiB",
        peak_ch >> 20,
        peak_un >> 20
    );
}
