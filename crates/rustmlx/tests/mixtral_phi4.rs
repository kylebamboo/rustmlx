#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Mixtral (`model_type = "mixtral"`, GGUF `llama` with `expert_count > 0`) and Phi-4
//! (`model_type = "phi3"`, GGUF `phi3` fused `attn_qkv` / `ffn_up`) integration tests:
//! - 0-ULP `GPU == CPU` bit-exactness across SafeTensors (dense + MLX 4-bit) and GGUF (`F32`,
//!   `IQ3_XXS`, `IQ3_S`),
//! - 0-ULP cross-format parity: HF per-expert `w1/w2/w3` == `mlx-lm` `switch_mlp` == HF v5 fused
//!   `experts.gate_up_proj` == GGUF packed `_exps` == GGUF legacy split `ffn_{gate,up,down}.N`,
//! - 0-ULP Phi-4 fused `qkv_proj` + `gate_up_proj` SafeTensors == unfused twin == GGUF `phi3`,
//! - QLoRA training step over `IQ3_S` / `IQ3_XXS` fused `qkv_proj` + `gate_up_proj`,
//! - Fail-closed validation of malformed or unsupported configs and weight layouts.

use rustmlx::gguf::{Arch, GgmlType, Gguf, Value};
use rustmlx::gguf_write::{GgufWriter, TensorSpec};
use rustmlx::kvcache::KvCacheConfig;
use rustmlx::lora::{Batch, LoraAdapter, LoraConfig, LoraTrainer, completion_mask};
use rustmlx::nn::LlamaModel;
use rustmlx::{Array, Device, Dtype, Error, json, quantize, safetensors};
use std::path::{Path, PathBuf};

struct Rng(u64);
impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                let u = ((self.next_u32() >> 8) as f32) / ((1u32 << 24) as f32);
                (2.0 * u - 1.0) * scale
            })
            .collect()
    }
}

fn bits(a: &Array) -> Vec<u32> {
    a.to_bits().unwrap()
}

fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("rustmlx-mixtral-phi4-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Permute HF split-half Q/K rows `[heads * hd, cols]` into llama.cpp's interleaved `llama` GGUF order.
fn permute_llama_qk(v: &[f32], heads: usize, hd: usize, cols: usize) -> Vec<f32> {
    let half = hd / 2;
    let mut out = vec![0.0f32; v.len()];
    for h in 0..heads {
        for i in 0..half {
            for j in 0..2 {
                let src = h * hd + j * half + i;
                let dst = h * hd + 2 * i + j;
                out[dst * cols..(dst + 1) * cols].copy_from_slice(&v[src * cols..(src + 1) * cols]);
            }
        }
    }
    out
}

/// Deterministic `IQ3_XXS` block generator (98 B / 256 elems) for `rows * k` weights (`k % 256 == 0`).
fn synth_iq3_xxs(r: &mut Rng, blocks: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(blocks * 98);
    let d = (reference::dtype::Dtype::F16.store(0.002) as u16).to_le_bytes();
    for _ in 0..blocks {
        out.extend_from_slice(&d);
        out.extend((0..96).map(|_| r.next_u32() as u8));
    }
    out
}

/// Deterministic `IQ3_S` block generator (110 B / 256 elems) for `rows * k` weights (`k % 256 == 0`).
fn synth_iq3_s(r: &mut Rng, blocks: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(blocks * 110);
    let d = (reference::dtype::Dtype::F16.store(0.002) as u16).to_le_bytes();
    for _ in 0..blocks {
        out.extend_from_slice(&d);
        out.extend((0..108).map(|_| r.next_u32() as u8));
    }
    out
}

struct GTensor {
    name: String,
    ty: GgmlType,
    dims: Vec<usize>,
    data: Vec<u8>,
}

fn gt_f32(name: &str, v: &[f32], shape: &[usize]) -> GTensor {
    assert_eq!(v.len(), shape.iter().product::<usize>(), "{name}");
    GTensor {
        name: name.into(),
        ty: GgmlType::F32,
        dims: shape.iter().rev().copied().collect(),
        data: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    }
}

fn write_gguf(path: &Path, md: &[(String, Value)], ts: &[GTensor]) {
    let specs = ts.iter().map(|t| TensorSpec { name: t.name.clone(), ty: t.ty, dims: t.dims.clone() }).collect();
    let f = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    let mut w = GgufWriter::new(f, md, specs).unwrap();
    for t in ts {
        w.write_tensor(&t.data).unwrap();
    }
    w.finish().unwrap();
}

#[test]
fn mixtral_safetensors_layouts_and_gguf_variants_are_bit_exact() {
    const V: usize = 32;
    const D: usize = 32;
    const L: usize = 2;
    const H: usize = 4;
    const KV: usize = 2;
    const HD: usize = 8;
    const I: usize = 48;
    const E: usize = 4;
    const K: usize = 2;

    let mut r = Rng(0x4d49_5854_5241_4c01);
    let emb = r.vec(V * D, 0.1);
    let norm = r.vec(D, 0.2).into_iter().map(|x| 1.0 + x).collect::<Vec<_>>();
    let lm_head = r.vec(V * D, 0.1);

    let cfg_json = format!(
        r#"{{
            "architectures": ["MixtralForCausalLM"],
            "model_type": "mixtral",
            "hidden_size": {D},
            "intermediate_size": {I},
            "num_hidden_layers": {L},
            "num_attention_heads": {H},
            "num_key_value_heads": {KV},
            "num_local_experts": {E},
            "num_experts_per_tok": {K},
            "vocab_size": {V},
            "rms_norm_eps": 1e-5,
            "rope_theta": 1000000.0,
            "sliding_window": null,
            "max_position_embeddings": 32768,
            "tie_word_embeddings": false,
            "hidden_act": "silu"
        }}"#
    );

    let mut st_pe: Vec<(String, Array)> = vec![
        ("model.embed_tokens.weight".into(), Array::from_slice(&emb, &[V, D], Device::Cpu).unwrap()),
        ("model.norm.weight".into(), Array::from_slice(&norm, &[D], Device::Cpu).unwrap()),
        ("lm_head.weight".into(), Array::from_slice(&lm_head, &[V, D], Device::Cpu).unwrap()),
    ];
    let mut st_sw = st_pe.clone();
    let mut st_v5 = st_pe.clone();
    let mut gg_packed = vec![
        gt_f32("token_embd.weight", &emb, &[V, D]),
        gt_f32("output_norm.weight", &norm, &[D]),
        gt_f32("output.weight", &lm_head, &[V, D]),
    ];
    let mut gg_split = vec![
        gt_f32("token_embd.weight", &emb, &[V, D]),
        gt_f32("output_norm.weight", &norm, &[D]),
        gt_f32("output.weight", &lm_head, &[V, D]),
    ];

    for i in 0..L {
        let in_ln = r.vec(D, 0.1).into_iter().map(|x| 1.0 + x).collect::<Vec<_>>();
        let post_ln = r.vec(D, 0.1).into_iter().map(|x| 1.0 + x).collect::<Vec<_>>();
        let wq = r.vec(H * HD * D, 0.1);
        let wk = r.vec(KV * HD * D, 0.1);
        let wv = r.vec(KV * HD * D, 0.1);
        let wo = r.vec(D * H * HD, 0.1);
        let gate_inp = r.vec(E * D, 0.2);
        let w1s: Vec<Vec<f32>> = (0..E).map(|_| r.vec(I * D, 0.1)).collect();
        let w3s: Vec<Vec<f32>> = (0..E).map(|_| r.vec(I * D, 0.1)).collect();
        let w2s: Vec<Vec<f32>> = (0..E).map(|_| r.vec(D * I, 0.1)).collect();

        for dst in [&mut st_pe, &mut st_sw, &mut st_v5] {
            dst.push((format!("model.layers.{i}.input_layernorm.weight"), Array::from_slice(&in_ln, &[D], Device::Cpu).unwrap()));
            dst.push((format!("model.layers.{i}.post_attention_layernorm.weight"), Array::from_slice(&post_ln, &[D], Device::Cpu).unwrap()));
            dst.push((format!("model.layers.{i}.self_attn.q_proj.weight"), Array::from_slice(&wq, &[H * HD, D], Device::Cpu).unwrap()));
            dst.push((format!("model.layers.{i}.self_attn.k_proj.weight"), Array::from_slice(&wk, &[KV * HD, D], Device::Cpu).unwrap()));
            dst.push((format!("model.layers.{i}.self_attn.v_proj.weight"), Array::from_slice(&wv, &[KV * HD, D], Device::Cpu).unwrap()));
            dst.push((format!("model.layers.{i}.self_attn.o_proj.weight"), Array::from_slice(&wo, &[D, H * HD], Device::Cpu).unwrap()));
            dst.push((format!("model.layers.{i}.block_sparse_moe.gate.weight"), Array::from_slice(&gate_inp, &[E, D], Device::Cpu).unwrap()));
        }
        for e in 0..E {
            st_pe.push((format!("model.layers.{i}.block_sparse_moe.experts.{e}.w1.weight"), Array::from_slice(&w1s[e], &[I, D], Device::Cpu).unwrap()));
            st_pe.push((format!("model.layers.{i}.block_sparse_moe.experts.{e}.w3.weight"), Array::from_slice(&w3s[e], &[I, D], Device::Cpu).unwrap()));
            st_pe.push((format!("model.layers.{i}.block_sparse_moe.experts.{e}.w2.weight"), Array::from_slice(&w2s[e], &[D, I], Device::Cpu).unwrap()));
        }
        let w1_3d: Vec<f32> = w1s.iter().flatten().copied().collect();
        let w3_3d: Vec<f32> = w3s.iter().flatten().copied().collect();
        let w2_3d: Vec<f32> = w2s.iter().flatten().copied().collect();
        st_sw.push((format!("model.layers.{i}.block_sparse_moe.switch_mlp.gate_proj.weight"), Array::from_slice(&w1_3d, &[E, I, D], Device::Cpu).unwrap()));
        st_sw.push((format!("model.layers.{i}.block_sparse_moe.switch_mlp.up_proj.weight"), Array::from_slice(&w3_3d, &[E, I, D], Device::Cpu).unwrap()));
        st_sw.push((format!("model.layers.{i}.block_sparse_moe.switch_mlp.down_proj.weight"), Array::from_slice(&w2_3d, &[E, D, I], Device::Cpu).unwrap()));

        let mut gu_v5 = Vec::with_capacity(E * 2 * I * D);
        for e in 0..E {
            gu_v5.extend_from_slice(&w1s[e]);
            gu_v5.extend_from_slice(&w3s[e]);
        }
        st_v5.push((format!("model.layers.{i}.block_sparse_moe.experts.gate_up_proj"), Array::from_slice(&gu_v5, &[E, 2 * I, D], Device::Cpu).unwrap()));
        st_v5.push((format!("model.layers.{i}.block_sparse_moe.experts.down_proj"), Array::from_slice(&w2_3d, &[E, D, I], Device::Cpu).unwrap()));

        let wq_gg = permute_llama_qk(&wq, H, HD, D);
        let wk_gg = permute_llama_qk(&wk, KV, HD, D);
        for gg in [&mut gg_packed, &mut gg_split] {
            gg.push(gt_f32(&format!("blk.{i}.attn_norm.weight"), &in_ln, &[D]));
            gg.push(gt_f32(&format!("blk.{i}.ffn_norm.weight"), &post_ln, &[D]));
            gg.push(gt_f32(&format!("blk.{i}.attn_q.weight"), &wq_gg, &[H * HD, D]));
            gg.push(gt_f32(&format!("blk.{i}.attn_k.weight"), &wk_gg, &[KV * HD, D]));
            gg.push(gt_f32(&format!("blk.{i}.attn_v.weight"), &wv, &[KV * HD, D]));
            gg.push(gt_f32(&format!("blk.{i}.attn_output.weight"), &wo, &[D, H * HD]));
            gg.push(gt_f32(&format!("blk.{i}.ffn_gate_inp.weight"), &gate_inp, &[E, D]));
        }
        gg_packed.push(gt_f32(&format!("blk.{i}.ffn_gate_exps.weight"), &w1_3d, &[E, I, D]));
        gg_packed.push(gt_f32(&format!("blk.{i}.ffn_up_exps.weight"), &w3_3d, &[E, I, D]));
        gg_packed.push(gt_f32(&format!("blk.{i}.ffn_down_exps.weight"), &w2_3d, &[E, D, I]));
        for e in 0..E {
            gg_split.push(gt_f32(&format!("blk.{i}.ffn_gate.{e}.weight"), &w1s[e], &[I, D]));
            gg_split.push(gt_f32(&format!("blk.{i}.ffn_up.{e}.weight"), &w3s[e], &[I, D]));
            gg_split.push(gt_f32(&format!("blk.{i}.ffn_down.{e}.weight"), &w2s[e], &[D, I]));
        }
    }

    let save_st = |tag: &str, entries: &[(String, Array)], cfg: &str| -> PathBuf {
        let dir = temp_dir(tag);
        std::fs::write(dir.join("config.json"), cfg).unwrap();
        let refs: Vec<(&str, &Array)> = entries.iter().map(|(k, v)| (k.as_str(), v)).collect();
        safetensors::save(dir.join("model.safetensors"), &refs, &[]).unwrap();
        dir
    };
    let dir_pe = save_st("mix-pe", &st_pe, &cfg_json);
    let dir_sw = save_st("mix-sw", &st_sw, &cfg_json);
    let dir_v5 = save_st("mix-v5", &st_v5, &cfg_json);

    let md = vec![
        ("general.architecture".into(), Value::String("llama".into())),
        ("llama.embedding_length".into(), Value::U32(D as u32)),
        ("llama.block_count".into(), Value::U32(L as u32)),
        ("llama.attention.head_count".into(), Value::U32(H as u32)),
        ("llama.attention.head_count_kv".into(), Value::U32(KV as u32)),
        ("llama.feed_forward_length".into(), Value::U32(I as u32)),
        ("llama.expert_count".into(), Value::U32(E as u32)),
        ("llama.expert_used_count".into(), Value::U32(K as u32)),
        ("llama.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
        ("llama.rope.freq_base".into(), Value::F32(1_000_000.0)),
        ("llama.vocab_size".into(), Value::U32(V as u32)),
    ];
    let gg_dir = temp_dir("mix-gguf");
    let p_packed = gg_dir.join("packed.gguf");
    let p_split = gg_dir.join("split.gguf");
    write_gguf(&p_packed, &md, &gg_packed);
    write_gguf(&p_split, &md, &gg_split);

    let prompt = [1u32, 7, 13, 21, 5];
    let m_pe_gpu = LlamaModel::load(&dir_pe, Device::Gpu).unwrap();
    let m_pe_cpu = LlamaModel::load(&dir_pe, Device::Cpu).unwrap();
    let ref_bits = bits(&m_pe_gpu.forward(&prompt, &mut m_pe_gpu.new_cache(), false).unwrap());
    assert_eq!(ref_bits, bits(&m_pe_cpu.forward(&prompt, &mut m_pe_cpu.new_cache(), false).unwrap()), "Mixtral GPU == CPU");

    // Cached step-by-step decode == full prefill (same KV store dtype; F32 KV == uncached hidden_states)
    let mut step_cache = m_pe_gpu.new_cache();
    let _ = m_pe_gpu.forward(&prompt[..4], &mut step_cache, true).unwrap();
    let last_step = bits(&m_pe_gpu.forward(&prompt[4..], &mut step_cache, true).unwrap());
    assert_eq!(&last_step[..], &ref_bits[4 * V..], "Mixtral decode == prefill");
    let kv_f32 = KvCacheConfig { store_dtype: Some(Dtype::F32), ..Default::default() };
    assert_eq!(
        bits(&m_pe_gpu.forward(&prompt, &mut m_pe_gpu.new_cache_with(kv_f32).unwrap(), false).unwrap()),
        bits(&m_pe_gpu.logits_from_hidden(&m_pe_gpu.hidden_states(&prompt).unwrap()).unwrap()),
        "Mixtral F32 KV == uncached hidden_states"
    );

    for (label, dir) in [("switch_mlp", &dir_sw), ("hf_v5_fused", &dir_v5)] {
        for dev in [Device::Gpu, Device::Cpu] {
            let m = LlamaModel::load(dir, dev).unwrap();
            assert_eq!(ref_bits, bits(&m.forward(&prompt, &mut m.new_cache(), false).unwrap()), "Mixtral {label} {dev:?}");
        }
    }
    for (label, p) in [("gguf_packed", &p_packed), ("gguf_split", &p_split)] {
        for dev in [Device::Gpu, Device::Cpu] {
            let g = Gguf::open(p, dev).unwrap();
            assert_eq!(g.model_config().unwrap().arch, Arch::Llama);
            let m = g.load_model().unwrap();
            assert_eq!(ref_bits, bits(&m.forward(&prompt, &mut m.new_cache(), false).unwrap()), "Mixtral {label} {dev:?}");
        }
    }

    // MLX 4-bit quantised per-expert Mixtral (`experts.{e}.{w1,w2,w3}.{weight,scales,biases}`)
    let q_cfg = cfg_json.replacen(
        "\"hidden_act\": \"silu\"",
        "\"hidden_act\": \"silu\", \"quantization\": {\"group_size\": 32, \"bits\": 4, \"model.embed_tokens\": false, \"lm_head\": false, \"model.layers.0.block_sparse_moe.gate\": false}",
        1,
    );
    let q1_cfg = q_cfg.replacen(
        "\"model.layers.0.block_sparse_moe.gate\": false",
        "\"model.layers.0.block_sparse_moe.gate\": false, \"model.layers.1.block_sparse_moe.gate\": false",
        1,
    );
    // Need K >= 32 for group_size 32: D = 32, I = 64 (let's quantise only w1/w3 which have K = D = 32, and leave w2 unquantised via override!)
    let mut q_entries = Vec::new();
    let mut overrides = Vec::new();
    for (name, arr) in &st_pe {
        if name.ends_with(".w1.weight") || name.ends_with(".w3.weight") {
            let base = name.trim_end_matches(".weight");
            let (wq, sc, bi) = quantize(arr, 32, 4).unwrap();
            q_entries.push((name.clone(), wq));
            q_entries.push((format!("{base}.scales"), sc));
            q_entries.push((format!("{base}.biases"), bi));
        } else {
            if name.ends_with(".weight") && !name.contains("layernorm") && name != "model.norm.weight" {
                overrides.push(format!("\"{}\": false", name.trim_end_matches(".weight")));
            }
            q_entries.push((name.clone(), arr.clone()));
        }
    }
    let q_json = cfg_json.replacen(
        "\"hidden_act\": \"silu\"",
        &format!("\"hidden_act\": \"silu\", \"quantization\": {{\"group_size\": 32, \"bits\": 4, {}}}", overrides.join(", ")),
        1,
    );
    let _ = q1_cfg;
    let dir_q = save_st("mix-q4", &q_entries, &q_json);
    let mq_gpu = LlamaModel::load(&dir_q, Device::Gpu).unwrap();
    let mq_cpu = LlamaModel::load(&dir_q, Device::Cpu).unwrap();
    assert_eq!(
        bits(&mq_gpu.forward(&prompt, &mut mq_gpu.new_cache(), false).unwrap()),
        bits(&mq_cpu.forward(&prompt, &mut mq_cpu.new_cache(), false).unwrap()),
        "Quantised per-expert Mixtral GPU == CPU"
    );
}

#[test]
fn phi4_safetensors_gguf_iq3_and_qlora_are_bit_exact() {
    // Use D = 256, I = 256 so IQ3_XXS and IQ3_S (256-element super-blocks) run on every 2-D projection!
    const V: usize = 32;
    const D: usize = 256;
    const L: usize = 2;
    const H: usize = 4;
    const KV: usize = 2;
    const HD: usize = 64; // H * HD = 256 = D, KV * HD = 128
    const I: usize = 256;
    const QKV: usize = H * HD + 2 * KV * HD; // 512

    let mut r = Rng(0x5048_4934_3134_4201);
    let emb = r.vec(V * D, 0.05);
    let norm = r.vec(D, 0.1).into_iter().map(|x| 1.0 + x).collect::<Vec<_>>();
    let lm_head = r.vec(V * D, 0.05);

    let phi_cfg = format!(
        r#"{{
            "architectures": ["Phi3ForCausalLM"],
            "model_type": "phi3",
            "hidden_size": {D},
            "intermediate_size": {I},
            "num_hidden_layers": {L},
            "num_attention_heads": {H},
            "num_key_value_heads": {KV},
            "vocab_size": {V},
            "rms_norm_eps": 1e-5,
            "rope_theta": 250000.0,
            "max_position_embeddings": 16384,
            "tie_word_embeddings": false,
            "hidden_act": "silu"
        }}"#
    );
    let llama_cfg = phi_cfg.replacen("\"Phi3ForCausalLM\"", "\"LlamaForCausalLM\"", 1).replacen("\"phi3\"", "\"llama\"", 1);

    let mut st_fused: Vec<(String, Array)> = vec![
        ("model.embed_tokens.weight".into(), Array::from_slice(&emb, &[V, D], Device::Cpu).unwrap()),
        ("model.norm.weight".into(), Array::from_slice(&norm, &[D], Device::Cpu).unwrap()),
        ("lm_head.weight".into(), Array::from_slice(&lm_head, &[V, D], Device::Cpu).unwrap()),
    ];
    let mut st_sep = st_fused.clone();
    let mut gg_f32 = vec![
        gt_f32("token_embd.weight", &emb, &[V, D]),
        gt_f32("output_norm.weight", &norm, &[D]),
        gt_f32("output.weight", &lm_head, &[V, D]),
    ];
    let mut gg_iq3 = vec![
        gt_f32("token_embd.weight", &emb, &[V, D]),
        gt_f32("output_norm.weight", &norm, &[D]),
        GTensor { name: "output.weight".into(), ty: GgmlType::IQ3_S, dims: vec![D, V], data: synth_iq3_s(&mut r, V * (D / 256)) },
    ];

    for i in 0..L {
        let in_ln = r.vec(D, 0.05).into_iter().map(|x| 1.0 + x).collect::<Vec<_>>();
        let post_ln = r.vec(D, 0.05).into_iter().map(|x| 1.0 + x).collect::<Vec<_>>();
        let wq = r.vec(H * HD * D, 0.05);
        let wk = r.vec(KV * HD * D, 0.05);
        let wv = r.vec(KV * HD * D, 0.05);
        let wo = r.vec(D * H * HD, 0.05);
        let wg = r.vec(I * D, 0.05);
        let wu = r.vec(I * D, 0.05);
        let wd = r.vec(D * I, 0.05);

        let mut wqkv = Vec::with_capacity(QKV * D);
        wqkv.extend_from_slice(&wq);
        wqkv.extend_from_slice(&wk);
        wqkv.extend_from_slice(&wv);
        let mut wgu = Vec::with_capacity(2 * I * D);
        wgu.extend_from_slice(&wg);
        wgu.extend_from_slice(&wu);

        st_fused.push((format!("model.layers.{i}.input_layernorm.weight"), Array::from_slice(&in_ln, &[D], Device::Cpu).unwrap()));
        st_fused.push((format!("model.layers.{i}.post_attention_layernorm.weight"), Array::from_slice(&post_ln, &[D], Device::Cpu).unwrap()));
        st_fused.push((format!("model.layers.{i}.self_attn.qkv_proj.weight"), Array::from_slice(&wqkv, &[QKV, D], Device::Cpu).unwrap()));
        st_fused.push((format!("model.layers.{i}.self_attn.o_proj.weight"), Array::from_slice(&wo, &[D, H * HD], Device::Cpu).unwrap()));
        st_fused.push((format!("model.layers.{i}.mlp.gate_up_proj.weight"), Array::from_slice(&wgu, &[2 * I, D], Device::Cpu).unwrap()));
        st_fused.push((format!("model.layers.{i}.mlp.down_proj.weight"), Array::from_slice(&wd, &[D, I], Device::Cpu).unwrap()));

        st_sep.push((format!("model.layers.{i}.input_layernorm.weight"), Array::from_slice(&in_ln, &[D], Device::Cpu).unwrap()));
        st_sep.push((format!("model.layers.{i}.post_attention_layernorm.weight"), Array::from_slice(&post_ln, &[D], Device::Cpu).unwrap()));
        st_sep.push((format!("model.layers.{i}.self_attn.q_proj.weight"), Array::from_slice(&wq, &[H * HD, D], Device::Cpu).unwrap()));
        st_sep.push((format!("model.layers.{i}.self_attn.k_proj.weight"), Array::from_slice(&wk, &[KV * HD, D], Device::Cpu).unwrap()));
        st_sep.push((format!("model.layers.{i}.self_attn.v_proj.weight"), Array::from_slice(&wv, &[KV * HD, D], Device::Cpu).unwrap()));
        st_sep.push((format!("model.layers.{i}.self_attn.o_proj.weight"), Array::from_slice(&wo, &[D, H * HD], Device::Cpu).unwrap()));
        st_sep.push((format!("model.layers.{i}.mlp.gate_proj.weight"), Array::from_slice(&wg, &[I, D], Device::Cpu).unwrap()));
        st_sep.push((format!("model.layers.{i}.mlp.up_proj.weight"), Array::from_slice(&wu, &[I, D], Device::Cpu).unwrap()));
        st_sep.push((format!("model.layers.{i}.mlp.down_proj.weight"), Array::from_slice(&wd, &[D, I], Device::Cpu).unwrap()));

        gg_f32.push(gt_f32(&format!("blk.{i}.attn_norm.weight"), &in_ln, &[D]));
        gg_f32.push(gt_f32(&format!("blk.{i}.ffn_norm.weight"), &post_ln, &[D]));
        gg_f32.push(gt_f32(&format!("blk.{i}.attn_qkv.weight"), &wqkv, &[QKV, D]));
        gg_f32.push(gt_f32(&format!("blk.{i}.attn_output.weight"), &wo, &[D, H * HD]));
        gg_f32.push(gt_f32(&format!("blk.{i}.ffn_up.weight"), &wgu, &[2 * I, D]));
        gg_f32.push(gt_f32(&format!("blk.{i}.ffn_down.weight"), &wd, &[D, I]));

        type SynthFn = fn(&mut Rng, usize) -> Vec<u8>;
        let (ty_a, fn_a): (GgmlType, SynthFn) =
            if i % 2 == 0 { (GgmlType::IQ3_XXS, synth_iq3_xxs) } else { (GgmlType::IQ3_S, synth_iq3_s) };
        let (ty_b, fn_b): (GgmlType, SynthFn) =
            if i % 2 == 0 { (GgmlType::IQ3_S, synth_iq3_s) } else { (GgmlType::IQ3_XXS, synth_iq3_xxs) };
        gg_iq3.push(gt_f32(&format!("blk.{i}.attn_norm.weight"), &in_ln, &[D]));
        gg_iq3.push(gt_f32(&format!("blk.{i}.ffn_norm.weight"), &post_ln, &[D]));
        gg_iq3.push(GTensor { name: format!("blk.{i}.attn_qkv.weight"), ty: ty_a, dims: vec![D, QKV], data: fn_a(&mut r, QKV * (D / 256)) });
        gg_iq3.push(GTensor { name: format!("blk.{i}.attn_output.weight"), ty: ty_b, dims: vec![H * HD, D], data: fn_b(&mut r, D * (H * HD / 256)) });
        gg_iq3.push(GTensor { name: format!("blk.{i}.ffn_up.weight"), ty: ty_a, dims: vec![D, 2 * I], data: fn_a(&mut r, 2 * I * (D / 256)) });
        gg_iq3.push(GTensor { name: format!("blk.{i}.ffn_down.weight"), ty: ty_b, dims: vec![I, D], data: fn_b(&mut r, D * (I / 256)) });
    }

    let save_st = |tag: &str, entries: &[(String, Array)], cfg: &str| -> PathBuf {
        let dir = temp_dir(tag);
        std::fs::write(dir.join("config.json"), cfg).unwrap();
        let refs: Vec<(&str, &Array)> = entries.iter().map(|(k, v)| (k.as_str(), v)).collect();
        safetensors::save(dir.join("model.safetensors"), &refs, &[]).unwrap();
        dir
    };
    let dir_fused = save_st("phi4-fused", &st_fused, &phi_cfg);
    let dir_sep = save_st("phi4-sep", &st_sep, &llama_cfg);

    let md = vec![
        ("general.architecture".into(), Value::String("phi3".into())),
        ("phi3.context_length".into(), Value::U32(16384)),
        ("phi3.rope.scaling.original_context_length".into(), Value::U32(16384)),
        ("phi3.embedding_length".into(), Value::U32(D as u32)),
        ("phi3.feed_forward_length".into(), Value::U32(I as u32)),
        ("phi3.block_count".into(), Value::U32(L as u32)),
        ("phi3.attention.head_count".into(), Value::U32(H as u32)),
        ("phi3.attention.head_count_kv".into(), Value::U32(KV as u32)),
        ("phi3.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
        ("phi3.rope.dimension_count".into(), Value::U32(HD as u32)),
        ("phi3.rope.freq_base".into(), Value::F32(250_000.0)),
        ("phi3.vocab_size".into(), Value::U32(V as u32)),
    ];
    let gg_dir = temp_dir("phi4-gguf");
    let p_f32 = gg_dir.join("phi4-f32.gguf");
    let p_iq3 = gg_dir.join("phi4-iq3.gguf");
    write_gguf(&p_f32, &md, &gg_f32);
    write_gguf(&p_iq3, &md, &gg_iq3);

    let prompt = [2u32, 9, 14, 27, 3];
    let mf_gpu = LlamaModel::load(&dir_fused, Device::Gpu).unwrap();
    let mf_cpu = LlamaModel::load(&dir_fused, Device::Cpu).unwrap();
    let ms_gpu = LlamaModel::load(&dir_sep, Device::Gpu).unwrap();
    let ref_bits = bits(&mf_gpu.forward(&prompt, &mut mf_gpu.new_cache(), false).unwrap());
    assert_eq!(ref_bits, bits(&mf_cpu.forward(&prompt, &mut mf_cpu.new_cache(), false).unwrap()), "Phi-4 SafeTensors GPU == CPU");
    assert_eq!(ref_bits, bits(&ms_gpu.forward(&prompt, &mut ms_gpu.new_cache(), false).unwrap()), "Phi-4 fused == unfused twin");

    for dev in [Device::Gpu, Device::Cpu] {
        let g = Gguf::open(&p_f32, dev).unwrap();
        assert_eq!(g.model_config().unwrap().arch, Arch::Phi3);
        let m = g.load_model().unwrap();
        assert_eq!(ref_bits, bits(&m.forward(&prompt, &mut m.new_cache(), false).unwrap()), "Phi-4 GGUF F32 {dev:?}");
    }

    // IQ3_XXS + IQ3_S Phi-4 GGUF: GPU == CPU forward AND QLoRA training step!
    let mut mg_iq3 = Gguf::open(&p_iq3, Device::Gpu).unwrap().load_model().unwrap();
    let mut mc_iq3 = Gguf::open(&p_iq3, Device::Cpu).unwrap().load_model().unwrap();
    assert_eq!(
        bits(&mg_iq3.forward(&prompt, &mut mg_iq3.new_cache(), false).unwrap()),
        bits(&mc_iq3.forward(&prompt, &mut mc_iq3.new_cache(), false).unwrap()),
        "Phi-4 IQ3_XXS/IQ3_S GGUF GPU == CPU"
    );
    let lcfg = LoraConfig { r: 4, alpha: 8.0, seed: 42, ..LoraConfig::default() }.with_mlp();
    mg_iq3.adapter = Some(LoraAdapter::new(&mg_iq3, lcfg.clone()).unwrap());
    mc_iq3.adapter = Some(LoraAdapter::new(&mc_iq3, lcfg).unwrap());
    let batch = Batch::new(vec![(vec![2, 9, 14, 27, 3, 8], completion_mask(2, 6))], 0).unwrap();
    let mut tr_g = LoraTrainer::new(&mg_iq3, 3e-3, 0.0).unwrap();
    let mut tr_c = LoraTrainer::new(&mc_iq3, 3e-3, 0.0).unwrap();
    let sg = tr_g.step_batch(&mut mg_iq3, &batch).unwrap();
    let sc = tr_c.step_batch(&mut mc_iq3, &batch).unwrap();
    assert_eq!(sg.loss.to_bits(), sc.loss.to_bits(), "Phi-4 IQ3 QLoRA loss GPU == CPU");
    assert_eq!(sg.grad_norm.to_bits(), sc.grad_norm.to_bits(), "Phi-4 IQ3 QLoRA grad_norm GPU == CPU");
}

#[test]
fn mixtral_and_phi4_fail_closed_checks() {
    // Mixtral without num_local_experts is refused
    let bad_mix = json::parse(r#"{"model_type":"mixtral","hidden_size":32,"num_hidden_layers":1,"num_attention_heads":4,"intermediate_size":64,"vocab_size":16,"rms_norm_eps":1e-5,"rope_theta":10000.0}"#).unwrap();
    assert!(matches!(rustmlx::nn::Config::from_json(&bad_mix), Err(Error::Format(_))));

    // Phi-4 GGUF with stray ffn_gate or LongRoPE rope_factors_long.weight is refused fail-closed
    let md = vec![
        ("general.architecture".into(), Value::String("phi3".into())),
        ("phi3.embedding_length".into(), Value::U32(32)),
        ("phi3.feed_forward_length".into(), Value::U32(64)),
        ("phi3.block_count".into(), Value::U32(1)),
        ("phi3.attention.head_count".into(), Value::U32(4)),
        ("phi3.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
        ("phi3.vocab_size".into(), Value::U32(16)),
    ];
    let mut ts = vec![
        gt_f32("token_embd.weight", &[0.0; 16 * 32], &[16, 32]),
        gt_f32("output_norm.weight", &[1.0; 32], &[32]),
        gt_f32("blk.0.attn_norm.weight", &[1.0; 32], &[32]),
        gt_f32("blk.0.ffn_norm.weight", &[1.0; 32], &[32]),
        gt_f32("blk.0.attn_qkv.weight", &[0.0; 96 * 32], &[96, 32]),
        gt_f32("blk.0.attn_output.weight", &[0.0; 32 * 32], &[32, 32]),
        gt_f32("blk.0.ffn_up.weight", &[0.0; 128 * 32], &[128, 32]),
        gt_f32("blk.0.ffn_down.weight", &[0.0; 32 * 64], &[32, 64]),
        gt_f32("rope_factors_long.weight", &[1.0; 4], &[4]),
    ];
    let dir = temp_dir("phi4-err");
    let p_lr = dir.join("longrope.gguf");
    write_gguf(&p_lr, &md, &ts);
    assert!(matches!(Gguf::open(&p_lr, Device::Cpu).unwrap().load_model(), Err(Error::Unsupported(_))));

    ts.pop();
    ts.push(gt_f32("blk.0.ffn_gate.weight", &vec![0.0; 64 * 32], &[64, 32]));
    let p_fg = dir.join("ffn_gate.gguf");
    write_gguf(&p_fg, &md, &ts);
    assert!(matches!(Gguf::open(&p_fg, Device::Cpu).unwrap().load_model(), Err(Error::Unsupported(_))));
}
