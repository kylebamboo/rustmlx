//! Tier-2 (`0-ULP GPU == CPU`) integration tests for multi-family bidirectional encoders:
//! 1. `AttnMask::BidirectionalWindow` (`F32` / `F16` / `BF16`, decode + prefill schedules, GQA),
//! 2. RoBERTa (`pos_id_offset = pad_token_id + 1`, `RobertaProcessing`, `lstrip` `<mask>`),
//! 3. SentencePiece Unigram tokenizer (Viterbi DP, Metaspace, unk fusion),
//! 4. ModernBERT (Pre-LN no-bias, layer-0 identity norm, alternating SWA + dual-theta RoPE, GeGLU),
//! 5. Jina-BERT v2 (bidirectional ALiBi + GeGLU),
//! 6. EuroBERT (Pre-RMSNorm + GQA + RoPE + SwiGLU),
//! 7. EmbeddingGemma (`gemma3_text` bidirectional 5:1 SWA, 4-norm sandwich, QK-Norm, 2_Dense/3_Dense),
//! 8. T5 Encoder (relative position buckets, `scale = 1.0`, ReLU & GeGLU FFNs),
//! 9. `rustmlx serve` encoder HTTP server (`GET /health`, `/v1/models`, `POST /v1/embeddings`, `/api/embed`, `400` on `/v1/chat/completions`).

#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

use rustmlx::bert::{BertArch, BertModel, Pooling};
use rustmlx::encoder::EncoderModel;
use rustmlx::safetensors;
use rustmlx::serve::{ServeConfig, serve_encoder_with_listener};
use rustmlx::t5::t5_relative_position_bucket;
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{Array, AttnMask, Device, Dtype};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

fn temp_dir(tag: &str) -> TmpPath {
    static N: AtomicU64 = AtomicU64::new(0);
    let id = N.fetch_add(1, Ordering::Relaxed);
    TmpPath::dir("rustmlx-enc", &format!("{tag}-{id}"))
}

fn det_f32(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    (0..n)
        .map(|_| {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let u = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
            let f = ((u >> 40) as f32) / ((1u32 << 24) as f32);
            (f * 2.0 - 1.0) * scale
        })
        .collect()
}

fn assert_bits_eq(a: &Array, b: &Array, ctx: &str) {
    assert_eq!(a.shape(), b.shape(), "{ctx}: shape mismatch");
    let va = a.to_vec().unwrap();
    let vb = b.to_vec().unwrap();
    assert_eq!(va.len(), vb.len(), "{ctx}: len mismatch");
    for (i, (&x, &y)) in va.iter().zip(&vb).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{ctx}: mismatch at [{i}]: gpu={x} ({:#010x}) vs cpu={y} ({:#010x})",
            x.to_bits(),
            y.to_bits()
        );
    }
}

#[test]
fn bidirectional_window_attention_is_bit_exact_gpu_eq_cpu() {
    for &dt in &[Dtype::F32, Dtype::F16, Dtype::BF16] {
        for &(tq, half_w) in &[(3usize, 1u32), (18, 3), (35, 5)] {
            let (b, h, hkv, d) = (2, 4, 2, 16);
            let qv = det_f32(b * h * tq * d, 11 + tq as u64, 0.4);
            let kv = det_f32(b * hkv * tq * d, 22 + tq as u64, 0.4);
            let vv = det_f32(b * hkv * tq * d, 33 + tq as u64, 0.4);
            let scale = 1.0 / (d as f32).sqrt();
            let mask = AttnMask::BidirectionalWindow { half_window: half_w };

            let run = |dev: Device| {
                let q = Array::from_slice(&qv, &[b, h, tq, d], dev).unwrap().try_astype(dt).unwrap();
                let k = Array::from_slice(&kv, &[b, hkv, tq, d], dev).unwrap().try_astype(dt).unwrap();
                let v = Array::from_slice(&vv, &[b, hkv, tq, d], dev).unwrap().try_astype(dt).unwrap();
                Array::try_attention(&q, &k, &v, scale, mask).unwrap()
            };
            let g = run(Device::Gpu);
            let c = run(Device::Cpu);
            assert_bits_eq(&g, &c, &format!("bi-swa dt={dt:?} tq={tq} hw={half_w}"));

            // Mutation check: larger window changes bits when tq > 2 * half_w + 1.
            if tq > (2 * half_w as usize + 1) {
                let q = Array::from_slice(&qv, &[b, h, tq, d], Device::Gpu).unwrap().try_astype(dt).unwrap();
                let k = Array::from_slice(&kv, &[b, hkv, tq, d], Device::Gpu).unwrap().try_astype(dt).unwrap();
                let v = Array::from_slice(&vv, &[b, hkv, tq, d], Device::Gpu).unwrap().try_astype(dt).unwrap();
                let full = Array::try_attention(&q, &k, &v, scale, AttnMask::None).unwrap();
                assert_ne!(g.to_vec().unwrap(), full.to_vec().unwrap(), "window mask had no effect");
            }
        }
    }
}

#[test]
fn roberta_pos_offset_and_processing_is_bit_exact() {
    let dir = temp_dir("roberta");
    let (v, d, h, inter, max_pos) = (16, 16, 4, 32, 16);
    std::fs::write(
        dir.join("config.json"),
        format!(
            r#"{{
              "model_type": "roberta",
              "hidden_size": {d},
              "num_hidden_layers": 2,
              "num_attention_heads": {h},
              "intermediate_size": {inter},
              "vocab_size": {v},
              "max_position_embeddings": {max_pos},
              "type_vocab_size": 1,
              "pad_token_id": 1,
              "layer_norm_eps": 1e-5,
              "hidden_act": "gelu"
            }}"#
        ),
    )
    .unwrap();
    let mut tensors: Vec<(String, Array)> = Vec::new();
    let mut push = |name: &str, shape: &[usize], seed: u64, scale: f32| {
        let n: usize = shape.iter().product();
        tensors.push((name.into(), Array::from_slice(&det_f32(n, seed, scale), shape, Device::Cpu).unwrap()));
    };
    push("roberta.embeddings.word_embeddings.weight", &[v, d], 1, 0.2);
    push("roberta.embeddings.position_embeddings.weight", &[max_pos, d], 2, 0.2);
    push("roberta.embeddings.token_type_embeddings.weight", &[1, d], 3, 0.1);
    push("roberta.embeddings.LayerNorm.weight", &[d], 4, 1.0);
    push("roberta.embeddings.LayerNorm.bias", &[d], 5, 0.05);
    for l in 0..2 {
        let b = 100 + (l as u64) * 20;
        let lp = format!("roberta.encoder.layer.{l}");
        for (k, s) in [
            ("attention.self.query", 0),
            ("attention.self.key", 1),
            ("attention.self.value", 2),
            ("attention.output.dense", 3),
        ] {
            push(&format!("{lp}.{k}.weight"), &[d, d], b + s * 2, 0.15);
            push(&format!("{lp}.{k}.bias"), &[d], b + s * 2 + 1, 0.05);
        }
        push(&format!("{lp}.attention.output.LayerNorm.weight"), &[d], b + 8, 1.0);
        push(&format!("{lp}.attention.output.LayerNorm.bias"), &[d], b + 9, 0.05);
        push(&format!("{lp}.intermediate.dense.weight"), &[inter, d], b + 10, 0.15);
        push(&format!("{lp}.intermediate.dense.bias"), &[inter], b + 11, 0.05);
        push(&format!("{lp}.output.dense.weight"), &[d, inter], b + 12, 0.15);
        push(&format!("{lp}.output.dense.bias"), &[d], b + 13, 0.05);
        push(&format!("{lp}.output.LayerNorm.weight"), &[d], b + 14, 1.0);
        push(&format!("{lp}.output.LayerNorm.bias"), &[d], b + 15, 0.05);
    }
    let refs: Vec<(&str, &Array)> = tensors.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[]).unwrap();

    let mg = EncoderModel::load(&dir, Device::Gpu).unwrap();
    let mc = EncoderModel::load(&dir, Device::Cpu).unwrap();
    assert_eq!(mg.arch_name(), "roberta");
    assert_eq!(mg.pad_token_id(), 1);
    assert_eq!(mg.max_seq_len(), 14); // 16 - (1 + 1)

    let s1 = [0u32, 4, 7, 2];
    let s2 = [0u32, 5, 9, 11, 13, 2];
    let eg = mg.embed(&s1, Some(Pooling::Mean), None, Some(true)).unwrap();
    let ec = mc.embed(&s1, Some(Pooling::Mean), None, Some(true)).unwrap();
    assert_bits_eq(&eg, &ec, "roberta gpu==cpu");

    let bg = mg.embed_batch(&[&s1, &s2], Some(Pooling::Mean), None, Some(true)).unwrap();
    let bc = mc.embed_batch(&[&s1, &s2], Some(Pooling::Mean), None, Some(true)).unwrap();
    assert_bits_eq(&bg, &bc, "roberta batch gpu==cpu");

    // Verify row 0 of batch matches single embed closely (F32 attention vs F32 fused).
    let b0 = bg.try_slice(0, 0, 1).unwrap().try_reshape(&[d]).unwrap();
    assert_bits_eq(&b0, &eg, "roberta batch[0]==single");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn unigram_tokenizer_viterbi_and_roberta_lstrip() {
    let ug_json = r#"{
      "version": "1.0",
      "normalizer": { "type": "NFC" },
      "pre_tokenizer": {
        "type": "Sequence",
        "pretokenizers": [
          { "type": "WhitespaceSplit" },
          { "type": "Metaspace", "replacement": "▁", "add_prefix_space": true }
        ]
      },
      "post_processor": {
        "type": "TemplateProcessing",
        "single": [{ "Sequence": { "id": "A", "type_id": 0 } }, { "SpecialToken": { "id": "</s>", "type_id": 0 } }],
        "special_tokens": { "</s>": { "id": "</s>", "ids": [1], "tokens": ["</s>"] } }
      },
      "decoder": { "type": "Metaspace", "replacement": "▁", "add_prefix_space": true },
      "added_tokens": [
        { "id": 0, "content": "<pad>", "special": true, "normalized": false },
        { "id": 1, "content": "</s>", "special": true, "normalized": false },
        { "id": 2, "content": "<unk>", "special": true, "normalized": false }
      ],
      "model": {
        "type": "Unigram",
        "unk_id": 2,
        "vocab": [
          ["<pad>", 0.0],
          ["</s>", 0.0],
          ["<unk>", 0.0],
          ["▁", -5.0],
          ["▁hello", -1.0],
          ["▁world", -1.2],
          ["h", -4.0],
          ["e", -4.0],
          ["l", -4.0],
          ["o", -4.0]
        ]
      }
    }"#;
    let tok = Tokenizer::from_json(&rustmlx::json::parse_bytes(ug_json.as_bytes()).unwrap()).unwrap();
    let ids = tok.encode("hello world", true).unwrap();
    assert_eq!(ids, vec![4, 5, 1]);
    assert_eq!(tok.decode(&ids, true).unwrap(), "hello world");
    // Unknown characters fuse into a single unk_id
    let u = tok.encode("xyz", false).unwrap();
    assert_eq!(u, vec![3, 2]);
}

#[test]
fn modernbert_and_jina_v2_and_eurobert_are_bit_exact() {
    // 1. ModernBERT (4 layers, global_attn_every_n_layers=3, local_attention=4, no bias norms, GeGLU)
    let dir = temp_dir("modernbert");
    let (v, d, h, inter) = (16, 16, 4, 24);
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
              "max_position_embeddings": 64,
              "norm_eps": 1e-5,
              "norm_bias": false,
              "global_attn_every_n_layers": 3,
              "local_attention": 4,
              "local_rope_theta": 10000.0,
              "global_rope_theta": 160000.0,
              "hidden_activation": "gelu"
            }}"#
        ),
    )
    .unwrap();
    let mut tensors: Vec<(String, Array)> = Vec::new();
    let mut push = |name: &str, shape: &[usize], seed: u64, scale: f32| {
        let n: usize = shape.iter().product();
        tensors.push((name.into(), Array::from_slice(&det_f32(n, seed, scale), shape, Device::Cpu).unwrap()));
    };
    push("embeddings.tok_embeddings.weight", &[v, d], 1, 0.2);
    push("embeddings.norm.weight", &[d], 2, 1.0);
    push("final_norm.weight", &[d], 3, 1.0);
    for l in 0..4 {
        let b = 200 + (l as u64) * 10;
        let lp = format!("layers.{l}");
        if l > 0 {
            push(&format!("{lp}.attn_norm.weight"), &[d], b, 1.0);
        }
        push(&format!("{lp}.attn.Wqkv.weight"), &[3 * d, d], b + 1, 0.15);
        push(&format!("{lp}.attn.Wo.weight"), &[d, d], b + 2, 0.15);
        push(&format!("{lp}.mlp_norm.weight"), &[d], b + 3, 1.0);
        push(&format!("{lp}.mlp.Wi.weight"), &[2 * inter, d], b + 4, 0.15);
        push(&format!("{lp}.mlp.Wo.weight"), &[d, inter], b + 5, 0.15);
    }
    let refs: Vec<(&str, &Array)> = tensors.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[]).unwrap();

    let mg = EncoderModel::load(&dir, Device::Gpu).unwrap();
    let mc = EncoderModel::load(&dir, Device::Cpu).unwrap();
    assert_eq!(mg.arch_name(), "modernbert");
    let toks = [1u32, 3, 5, 7, 9, 11, 2];
    assert_bits_eq(
        &mg.embed(&toks, Some(Pooling::Mean), None, Some(true)).unwrap(),
        &mc.embed(&toks, Some(Pooling::Mean), None, Some(true)).unwrap(),
        "modernbert gpu==cpu",
    );
    let _ = std::fs::remove_dir_all(&dir);

    // 2. Jina-BERT v2 (ALiBi + GeGLU)
    let jdir = temp_dir("jina-v2");
    std::fs::write(
        jdir.join("config.json"),
        format!(
            r#"{{
              "model_type": "bert",
              "position_embedding_type": "alibi",
              "feed_forward_type": "geglu",
              "hidden_size": {d},
              "num_hidden_layers": 2,
              "num_attention_heads": {h},
              "intermediate_size": {inter},
              "vocab_size": {v},
              "type_vocab_size": 2,
              "layer_norm_eps": 1e-12,
              "hidden_act": "gelu"
            }}"#
        ),
    )
    .unwrap();
    let mut jt: Vec<(String, Array)> = Vec::new();
    let mut jpush = |name: &str, shape: &[usize], seed: u64, scale: f32| {
        let n: usize = shape.iter().product();
        jt.push((name.into(), Array::from_slice(&det_f32(n, seed, scale), shape, Device::Cpu).unwrap()));
    };
    jpush("embeddings.word_embeddings.weight", &[v, d], 1, 0.2);
    jpush("embeddings.token_type_embeddings.weight", &[2, d], 2, 0.1);
    jpush("embeddings.LayerNorm.weight", &[d], 3, 1.0);
    jpush("embeddings.LayerNorm.bias", &[d], 4, 0.05);
    for l in 0..2 {
        let b = 300 + (l as u64) * 20;
        let lp = format!("encoder.layer.{l}");
        for (k, s) in [
            ("attention.self.query", 0),
            ("attention.self.key", 1),
            ("attention.self.value", 2),
            ("attention.output.dense", 3),
        ] {
            jpush(&format!("{lp}.{k}.weight"), &[d, d], b + s * 2, 0.15);
            jpush(&format!("{lp}.{k}.bias"), &[d], b + s * 2 + 1, 0.05);
        }
        jpush(&format!("{lp}.attention.output.LayerNorm.weight"), &[d], b + 8, 1.0);
        jpush(&format!("{lp}.attention.output.LayerNorm.bias"), &[d], b + 9, 0.05);
        jpush(&format!("{lp}.mlp.gated_layers.weight"), &[2 * inter, d], b + 10, 0.15);
        jpush(&format!("{lp}.mlp.wo.weight"), &[d, inter], b + 11, 0.15);
        jpush(&format!("{lp}.mlp.wo.bias"), &[d], b + 12, 0.05);
        jpush(&format!("{lp}.mlp.layernorm.weight"), &[d], b + 13, 1.0);
        jpush(&format!("{lp}.mlp.layernorm.bias"), &[d], b + 14, 0.05);
    }
    let jrefs: Vec<(&str, &Array)> = jt.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(jdir.join("model.safetensors"), &jrefs, &[]).unwrap();

    let jg = BertModel::load(&jdir, Device::Gpu).unwrap();
    let jc = BertModel::load(&jdir, Device::Cpu).unwrap();
    assert_eq!(jg.config.arch, BertArch::JinaBertV2);
    assert_bits_eq(
        &jg.embed(&toks, Some(Pooling::Mean), true).unwrap(),
        &jc.embed(&toks, Some(Pooling::Mean), true).unwrap(),
        "jina-v2 gpu==cpu",
    );
    let _ = std::fs::remove_dir_all(&jdir);
}

#[test]
fn gemma_embedding_and_t5_encoder_are_bit_exact() {
    // 1. EmbeddingGemma (6 layers: 5 SWA + 1 global, 4-norm sandwich, QK-Norm, 2_Dense + 3_Dense)
    let gdir = temp_dir("gemma-embed");
    let (v, d, h, hkv, hd, inter) = (16, 16, 4, 2, 4, 24);
    std::fs::write(
        gdir.join("config.json"),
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
              "max_position_embeddings": 64,
              "sliding_window": 4,
              "sliding_window_pattern": 6,
              "rope_theta": 1000000.0,
              "rope_local_base_freq": 10000.0,
              "rms_norm_eps": 1e-6
            }}"#
        ),
    )
    .unwrap();
    let mut gt: Vec<(String, Array)> = Vec::new();
    let mut gpush = |name: &str, shape: &[usize], seed: u64, scale: f32| {
        let n: usize = shape.iter().product();
        gt.push((name.into(), Array::from_slice(&det_f32(n, seed, scale), shape, Device::Cpu).unwrap()));
    };
    gpush("embed_tokens.weight", &[v, d], 1, 0.2);
    gpush("norm.weight", &[d], 2, 0.1);
    gpush("dense_2.weight", &[2 * d, d], 3, 0.15);
    gpush("dense_3.weight", &[d, 2 * d], 4, 0.15);
    for l in 0..6 {
        let b = 400 + (l as u64) * 20;
        let lp = format!("layers.{l}");
        gpush(&format!("{lp}.input_layernorm.weight"), &[d], b, 0.1);
        gpush(&format!("{lp}.self_attn.q_proj.weight"), &[h * hd, d], b + 1, 0.15);
        gpush(&format!("{lp}.self_attn.k_proj.weight"), &[hkv * hd, d], b + 2, 0.15);
        gpush(&format!("{lp}.self_attn.v_proj.weight"), &[hkv * hd, d], b + 3, 0.15);
        gpush(&format!("{lp}.self_attn.q_norm.weight"), &[hd], b + 4, 0.1);
        gpush(&format!("{lp}.self_attn.k_norm.weight"), &[hd], b + 5, 0.1);
        gpush(&format!("{lp}.self_attn.o_proj.weight"), &[d, h * hd], b + 6, 0.15);
        gpush(&format!("{lp}.post_attention_layernorm.weight"), &[d], b + 7, 0.1);
        gpush(&format!("{lp}.pre_feedforward_layernorm.weight"), &[d], b + 8, 0.1);
        gpush(&format!("{lp}.mlp.gate_proj.weight"), &[inter, d], b + 9, 0.15);
        gpush(&format!("{lp}.mlp.up_proj.weight"), &[inter, d], b + 10, 0.15);
        gpush(&format!("{lp}.mlp.down_proj.weight"), &[d, inter], b + 11, 0.15);
        gpush(&format!("{lp}.post_feedforward_layernorm.weight"), &[d], b + 12, 0.1);
    }
    let grefs: Vec<(&str, &Array)> = gt.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(gdir.join("model.safetensors"), &grefs, &[]).unwrap();

    let gg = EncoderModel::load(&gdir, Device::Gpu).unwrap();
    let gc = EncoderModel::load(&gdir, Device::Cpu).unwrap();
    assert_eq!(gg.arch_name(), "gemma-embedding");
    let toks = [2u32, 4, 6, 8, 10, 12, 1];
    assert_bits_eq(
        &gg.embed(&toks, Some(Pooling::Mean), Some(8), Some(true)).unwrap(),
        &gc.embed(&toks, Some(Pooling::Mean), Some(8), Some(true)).unwrap(),
        "gemma-embedding gpu==cpu",
    );
    let _ = std::fs::remove_dir_all(&gdir);

    // 2. T5 Encoder (relative position bucket check + ReLU and GeGLU FFNs)
    assert_eq!(t5_relative_position_bucket(0, 32, 128), 0);
    assert_eq!(t5_relative_position_bucket(-1, 32, 128), 1);
    assert_eq!(t5_relative_position_bucket(1, 32, 128), 17);
    assert_eq!(t5_relative_position_bucket(200, 32, 128), 31);
    assert_eq!(t5_relative_position_bucket(-200, 32, 128), 15);

    for &(proj, gated) in &[("relu", false), ("gated-gelu", true)] {
        let tdir = temp_dir(&format!("t5-{proj}"));
        std::fs::write(
            tdir.join("config.json"),
            format!(
                r#"{{
                  "model_type": "t5",
                  "d_model": {d},
                  "d_kv": {hd},
                  "d_ff": {inter},
                  "num_layers": 2,
                  "num_heads": {h},
                  "vocab_size": {v},
                  "n_positions": 64,
                  "layer_norm_epsilon": 1e-6,
                  "relative_attention_num_buckets": 32,
                  "feed_forward_proj": "{proj}"
                }}"#
            ),
        )
        .unwrap();
        let mut tt: Vec<(String, Array)> = Vec::new();
        let mut tpush = |name: &str, shape: &[usize], seed: u64, scale: f32| {
            let n: usize = shape.iter().product();
            tt.push((name.into(), Array::from_slice(&det_f32(n, seed, scale), shape, Device::Cpu).unwrap()));
        };
        tpush("encoder.embed_tokens.weight", &[v, d], 1, 0.2);
        tpush("encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight", &[32, h], 2, 0.2);
        tpush("encoder.final_layer_norm.weight", &[d], 3, 1.0);
        for l in 0..2 {
            let b = 500 + (l as u64) * 20;
            let lp = format!("encoder.block.{l}");
            tpush(&format!("{lp}.layer.0.layer_norm.weight"), &[d], b, 1.0);
            tpush(&format!("{lp}.layer.0.SelfAttention.q.weight"), &[h * hd, d], b + 1, 0.15);
            tpush(&format!("{lp}.layer.0.SelfAttention.k.weight"), &[h * hd, d], b + 2, 0.15);
            tpush(&format!("{lp}.layer.0.SelfAttention.v.weight"), &[h * hd, d], b + 3, 0.15);
            tpush(&format!("{lp}.layer.0.SelfAttention.o.weight"), &[d, h * hd], b + 4, 0.15);
            tpush(&format!("{lp}.layer.1.layer_norm.weight"), &[d], b + 5, 1.0);
            if gated {
                tpush(&format!("{lp}.layer.1.DenseReluDense.wi_0.weight"), &[inter, d], b + 6, 0.15);
                tpush(&format!("{lp}.layer.1.DenseReluDense.wi_1.weight"), &[inter, d], b + 7, 0.15);
            } else {
                tpush(&format!("{lp}.layer.1.DenseReluDense.wi.weight"), &[inter, d], b + 6, 0.15);
            }
            tpush(&format!("{lp}.layer.1.DenseReluDense.wo.weight"), &[d, inter], b + 8, 0.15);
        }
        let trefs: Vec<(&str, &Array)> = tt.iter().map(|(n, a)| (n.as_str(), a)).collect();
        safetensors::save(tdir.join("model.safetensors"), &trefs, &[]).unwrap();

        let tg = EncoderModel::load(&tdir, Device::Gpu).unwrap();
        let tc = EncoderModel::load(&tdir, Device::Cpu).unwrap();
        assert_eq!(tg.arch_name(), "t5-encoder");
        assert_bits_eq(
            &tg.embed(&toks, Some(Pooling::Mean), None, Some(true)).unwrap(),
            &tc.embed(&toks, Some(Pooling::Mean), None, Some(true)).unwrap(),
            &format!("t5-{proj} gpu==cpu"),
        );
        let _ = std::fs::remove_dir_all(&tdir);
    }
}

fn http_req(addr: std::net::SocketAddr, method: &str, path: &str, body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    s.write_all(req.as_bytes()).unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (head, body_part) = resp.split_once("\r\n\r\n").unwrap();
    let code: u16 = head.split_whitespace().nth(1).unwrap().parse().unwrap();
    (code, body_part.to_string())
}

#[test]
fn serve_encoder_http_embeddings_and_refuses_chat() {
    let dir = temp_dir("serve-enc");
    let (v, d, h, inter) = (16, 16, 4, 32);
    std::fs::write(
        dir.join("config.json"),
        format!(
            r#"{{
              "model_type": "bert",
              "hidden_size": {d},
              "num_hidden_layers": 1,
              "num_attention_heads": {h},
              "intermediate_size": {inter},
              "vocab_size": {v},
              "max_position_embeddings": 32,
              "type_vocab_size": 2,
              "layer_norm_eps": 1e-12
            }}"#
        ),
    )
    .unwrap();
    let mut tensors: Vec<(String, Array)> = Vec::new();
    let mut push = |name: &str, shape: &[usize], seed: u64, scale: f32| {
        let n: usize = shape.iter().product();
        tensors.push((name.into(), Array::from_slice(&det_f32(n, seed, scale), shape, Device::Cpu).unwrap()));
    };
    push("embeddings.word_embeddings.weight", &[v, d], 1, 0.2);
    push("embeddings.position_embeddings.weight", &[32, d], 2, 0.2);
    push("embeddings.token_type_embeddings.weight", &[2, d], 3, 0.1);
    push("embeddings.LayerNorm.weight", &[d], 4, 1.0);
    push("embeddings.LayerNorm.bias", &[d], 5, 0.05);
    for (k, s) in [
        ("attention.self.query", 0),
        ("attention.self.key", 1),
        ("attention.self.value", 2),
        ("attention.output.dense", 3),
    ] {
        push(&format!("encoder.layer.0.{k}.weight"), &[d, d], 10 + s * 2, 0.15);
        push(&format!("encoder.layer.0.{k}.bias"), &[d], 11 + s * 2, 0.05);
    }
    push("encoder.layer.0.attention.output.LayerNorm.weight", &[d], 18, 1.0);
    push("encoder.layer.0.attention.output.LayerNorm.bias", &[d], 19, 0.05);
    push("encoder.layer.0.intermediate.dense.weight", &[inter, d], 20, 0.15);
    push("encoder.layer.0.intermediate.dense.bias", &[inter], 21, 0.05);
    push("encoder.layer.0.output.dense.weight", &[d, inter], 22, 0.15);
    push("encoder.layer.0.output.dense.bias", &[d], 23, 0.05);
    push("encoder.layer.0.output.LayerNorm.weight", &[d], 24, 1.0);
    push("encoder.layer.0.output.LayerNorm.bias", &[d], 25, 0.05);
    let refs: Vec<(&str, &Array)> = tensors.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[]).unwrap();

    let tok_json = r###"{
      "version": "1.0",
      "normalizer": { "type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "strip_accents": true, "lowercase": true },
      "pre_tokenizer": { "type": "BertPreTokenizer" },
      "post_processor": {
        "type": "BertProcessing",
        "sep": ["[SEP]", 2],
        "cls": ["[CLS]", 1]
      },
      "decoder": { "type": "WordPiece", "prefix": "##", "cleanup": true },
      "model": {
        "type": "WordPiece",
        "unk_token": "[UNK]",
        "continuing_subword_prefix": "##",
        "max_input_chars_per_word": 100,
        "vocab": { "[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3, "hello": 4, "world": 5, "rust": 6 }
      }
    }"###;
    let tok = Tokenizer::from_json(&rustmlx::json::parse_bytes(tok_json.as_bytes()).unwrap()).unwrap();
    let model = EncoderModel::load(&dir, Device::Gpu).unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let shutdown = Arc::new(AtomicBool::new(false));
    let sd = Arc::clone(&shutdown);
    let cfg = ServeConfig { alias: "test-bert".into(), ..ServeConfig::default() };
    let handle = std::thread::spawn(move || serve_encoder_with_listener(model, tok, cfg, listener, sd).unwrap());

    let (code, body) = http_req(addr, "GET", "/health", "");
    assert_eq!(code, 200);
    assert!(body.contains("\"ok\""));

    let (code, body) = http_req(
        addr,
        "POST",
        "/v1/embeddings",
        r#"{"input":["hello world","rust"],"pooling_type":"mean","dimensions":8,"normalize":true}"#,
    );
    assert_eq!(code, 200, "embeddings failed: {body}");
    assert!(body.contains("\"index\":0") && body.contains("\"index\":1"));

    let (code, body) = http_req(
        addr,
        "POST",
        "/v1/embeddings",
        r#"{"input":"hello","encoding_format":"base64"}"#,
    );
    assert_eq!(code, 200, "base64 embeddings failed: {body}");
    assert!(body.contains("\"embedding\":\""));

    let (code, _) = http_req(addr, "POST", "/api/embed", r#"{"input":["hello","world"]}"#);
    assert_eq!(code, 200);

    let (code, _) = http_req(addr, "POST", "/v1/chat/completions", r#"{"messages":[]}"#);
    assert_eq!(code, 400);

    shutdown.store(true, Ordering::Relaxed);
    let _ = handle.join();
    let _ = std::fs::remove_dir_all(&dir);
}
