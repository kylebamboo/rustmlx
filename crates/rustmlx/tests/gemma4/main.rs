#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Gemma 4 (`gemma4`) T2 bit-exactness (`GPU == CPU == reference`), heterogeneous SWA (`d <= 256`)
//! and global `k_eq_v` (`d > 256`) attention, proportional RoPE, parallel Dense + MoE GeGLU,
//! `"gemma4"` SPM-BPE tokenizer + `<0xXX>` fallback, native QLoRA (`GPU == CPU`, chunked == unchunked
//! loss, PEFT round-trip), mutation checks, and fail-closed refusals (`docs/FP_CONTRACT_GEMMA4.md`).

#[path = "../support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

mod batch_decode;

use rustmlx::finetune::{FullTrainConfig, FullTrainer};
use rustmlx::gemma4::{geglu, gelu_tanh_f32};
use rustmlx::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustmlx::gguf_write::{GgufWriter, TensorSpec};
use rustmlx::imatrix::{CollectOptions, ImatrixCollector};
use rustmlx::kvcache::{KvCacheConfig, KvQuant};
use rustmlx::lora::{
    LOSS_CHUNK_ROWS_FORCE, LoraAdapter, LoraConfig, LoraTrainer, Module, base_arrays,
    completion_mask, loss as lora_loss,
};
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{Array, Device, Dtype, Error};
use std::path::Path;
use std::sync::atomic::Ordering;

pub(crate) fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

pub(crate) fn synth_vals(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..n)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s = s.wrapping_add((i as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
            let u = ((s >> 40) as i32 - (1 << 23)) as f32 / (1 << 23) as f32;
            u * scale
        })
        .collect()
}

pub(crate) fn encode_tensor_bytes(vals: &[f32], ty: GgmlType) -> Vec<u8> {
    match ty {
        GgmlType::F32 => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        GgmlType::BF16 => vals
            .iter()
            .flat_map(|&v| (reference::dtype::Dtype::BF16.store(v) as u16).to_le_bytes())
            .collect(),
        GgmlType::Q8_0 => {
            let mut out = Vec::with_capacity((vals.len() / 32) * 34);
            for block in vals.as_chunks::<32>().0 {
                let amax = block.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                let d = amax / 127.0;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                let d_f16 = reference::dtype::Dtype::F16.store(d) as u16;
                out.extend_from_slice(&d_f16.to_le_bytes());
                for &v in block {
                    let q = (v * id).round().clamp(-127.0, 127.0) as i8;
                    out.push(q as u8);
                }
            }
            out
        }
        other => vec![0u8; (vals.len() / other.block_size()) * other.type_size()],
    }
}

#[test]
fn gelu_tanh_and_geglu_gpu_eq_cpu_eq_reference() {
    let mut xs = vec![0.0_f32, -0.0, 1e-20, -1e-20, 0.25, -0.25, 1.0, -1.0, 3.5, -4.5, 20.0, -20.0];
    xs.extend(synth_vals(256, 17, 8.0));
    let us = synth_vals(xs.len(), 29, 5.0);

    let xg = Array::from_slice(&xs, &[xs.len()], Device::Gpu).unwrap();
    let xc = Array::from_slice(&xs, &[xs.len()], Device::Cpu).unwrap();
    let yg = gelu_tanh_f32(&xg).unwrap().to_vec().unwrap();
    let yc = gelu_tanh_f32(&xc).unwrap().to_vec().unwrap();
    let yr: Vec<f32> = xs.iter().map(|&v| reference::gemma4::gelu_tanh_f32(v)).collect();
    assert_eq!(bits(&yg), bits(&yc), "gelu_tanh_f32 GPU != CPU");
    assert_eq!(bits(&yg), bits(&yr), "gelu_tanh_f32 != reference");

    let ug = Array::from_slice(&us, &[us.len()], Device::Gpu).unwrap();
    let uc = Array::from_slice(&us, &[us.len()], Device::Cpu).unwrap();
    let gg = geglu(&xg, &ug).unwrap().to_vec().unwrap();
    let gc = geglu(&xc, &uc).unwrap().to_vec().unwrap();
    let gr: Vec<f32> = xs
        .iter()
        .zip(&us)
        .map(|(&g, &u)| reference::gemma4::geglu_f32(g, u, reference::dtype::Dtype::F32))
        .collect();
    assert_eq!(bits(&gg), bits(&gc), "geglu GPU != CPU");
    assert_eq!(bits(&gg), bits(&gr), "geglu != reference");
}

#[test]
fn gemma4_spm_bpe_tokenizer_merges_newlines_and_byte_fallback() {
    let tmp = TmpPath::dir("rustmlx_g4", "tok");
    let path = tmp.join("tok.gguf");

    let mut toks = vec![
        "<pad>".to_string(),
        "<eos>".into(),
        "<bos>".into(),
        "<unk>".into(),
        "<|turn>".into(),
        "<turn|>".into(),
        "<|tool_response>".into(),
        "</s>".into(),
        "\n".into(),
        "\n\n".into(),
        "\u{2581}".into(),
        "H".into(),
        "e".into(),
        "l".into(),
        "o".into(),
        "He".into(),
        "ll".into(),
        "llo".into(),
        "Hello".into(),
        "\u{2581}w".into(),
        "or".into(),
        "ld".into(),
        "\u{2581}world".into(),
    ];
    let mut types = vec![3, 3, 3, 2, 3, 3, 4, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1];
    for b in 0..=255u8 {
        toks.push(format!("<0x{b:02X}>"));
        types.push(6);
    }
    let merges = vec![
        "H e".to_string(),
        "l l".into(),
        "ll o".into(),
        "He llo".into(),
        "\u{2581} w".into(),
        "o r".into(),
        "l d".into(),
        "\u{2581}w or".into(),
        "\u{2581}wor ld".into(), // intermediate not in vocab, tests raw string merge chain!
        "< /".into(),
        "</ s".into(),
        "</s >".into(),
    ];
    // Add "\u{2581}wor" to vocab so "\u{2581}wor ld" -> "\u{2581}world" merges cleanly
    toks.push("\u{2581}wor".into());
    types.push(1);

    let md = vec![
        ("general.architecture".into(), Value::String("gemma4".into())),
        ("tokenizer.ggml.model".into(), Value::String("gemma4".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(toks))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(merges))),
        ("tokenizer.ggml.bos_token_id".into(), Value::U32(2)),
        ("tokenizer.ggml.eos_token_id".into(), Value::U32(1)),
        ("tokenizer.ggml.add_bos_token".into(), Value::Bool(true)),
        ("tokenizer.ggml.add_space_prefix".into(), Value::Bool(false)),
    ];
    let f = std::fs::File::create(&path).unwrap();
    let w = GgufWriter::new(f, &md, vec![]).unwrap();
    w.finish().unwrap();

    let g = Gguf::open(&path, Device::Cpu).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    assert_eq!(tok.adds_bos(), Some(2));

    // `Hello world\n\n🦀` -> Hello (18), ▁world (22), \n\n (9, shortcut!), 4 UTF-8 bytes of 🦀, plus `</s>` normal!
    let ids = tok.encode("<|turn>Hello world\n\n🦀</s><turn|>", true).unwrap();
    assert_eq!(ids[0], 2); // <bos>
    assert_eq!(ids[1], 4); // <|turn>
    assert_eq!(ids[2], 18); // Hello
    assert_eq!(ids[3], 22); // ▁world
    assert_eq!(ids[4], 9); // \n\n shortcut
    assert_eq!(&ids[5..9], &[23 + 0xF0, 23 + 0x9F, 23 + 0xA6, 23 + 0x80]); // <0xF0>..<0x80>
    assert_eq!(ids[9], 7); // </s> demoted to normal!
    assert_eq!(ids[10], 5); // <turn|>

    let decoded = tok.decode(&ids, true).unwrap();
    assert_eq!(decoded, "Hello world\n\n🦀</s>");
}

#[derive(Clone)]
pub(crate) struct SynthGemma4Opts {
    pub(crate) quant_q8: bool,
    pub(crate) weight_bf16: bool,
    pub(crate) has_moe: bool,
    pub(crate) shared_kv_layers: u32,
    pub(crate) ple_dim: u32,
    pub(crate) fused_qkv: bool,
    /// `ffn_down_exps` an NVFP4 tensor (zeros; the loader must refuse it before reading it)
    pub(crate) nvfp4_down_exps: bool,
}

impl Default for SynthGemma4Opts {
    fn default() -> Self {
        Self {
            quant_q8: true,
            weight_bf16: false,
            has_moe: true,
            shared_kv_layers: 0,
            ple_dim: 0,
            fused_qkv: false,
            nvfp4_down_exps: false,
        }
    }
}

/// Write a synthetic 3-layer Gemma 4 GGUF:
/// - Layers 0, 1: SWA (`is_swa = true`, `sliding_window = 3`, `head_dim_swa = 8 <= 256`, `hkv = 2`, `attn_v` present)
/// - Layer 2: Global (`is_swa = false`, `head_dim_global = 264 > 256`, `hkv = 1`, `k_eq_v` without `attn_v`,
///   proportional `rope_freqs.weight` `[132]` with `1.0`, `1e30`, and `+inf` entries)
pub(crate) fn write_synth_gemma4_gguf(path: &Path, o: &SynthGemma4Opts) {
    let arch = "gemma4";
    let (d, im, h, hd_swa, hd_glo, swa_w, n_layers, vocab) = (32usize, 64usize, 2usize, 8usize, 264usize, 3usize, 3usize, 64usize);
    let is_swa = vec![true, true, false];
    let hkv_per_layer = vec![2u32, 2, 1];
    let (n_exp, top_k, eff) = (4usize, 2usize, 32usize);

    let tok_strs: Vec<String> = (0..vocab)
        .map(|i| match i {
            0 => "<pad>".into(),
            1 => "<eos>".into(),
            2 => "<bos>".into(),
            3 => "<unk>".into(),
            60 => "<|turn>".into(),
            61 => "<turn|>".into(),
            62 => "<|channel>".into(),
            63 => "<channel|>".into(),
            _ => format!("t{i}"),
        })
        .collect();
    let tok_types: Vec<i32> = (0..vocab).map(|i| if i <= 3 || i >= 60 { 3 } else { 1 }).collect();

    let k = |s: &str| format!("{arch}.{s}");
    let mut md = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        ("general.name".into(), Value::String("synth-gemma4".into())),
        (k("block_count"), Value::U32(n_layers as u32)),
        (k("context_length"), Value::U32(256)),
        (k("embedding_length"), Value::U32(d as u32)),
        (k("feed_forward_length"), Value::U32(im as u32)),
        (k("attention.head_count"), Value::U32(h as u32)),
        (k("attention.head_count_kv"), Value::Array(ArrayValue::U32(hkv_per_layer.clone()))),
        (k("attention.key_length"), Value::U32(hd_glo as u32)),
        (k("attention.value_length"), Value::U32(hd_glo as u32)),
        (k("attention.key_length_swa"), Value::U32(hd_swa as u32)),
        (k("attention.value_length_swa"), Value::U32(hd_swa as u32)),
        (k("rope.dimension_count"), Value::U32(hd_glo as u32)),
        (k("rope.dimension_count_swa"), Value::U32(hd_swa as u32)),
        (k("rope.freq_base"), Value::F32(1_000_000.0)),
        (k("rope.freq_base_swa"), Value::F32(10_000.0)),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        (k("attention.sliding_window"), Value::U32(swa_w as u32)),
        (k("attention.sliding_window_pattern"), Value::Array(ArrayValue::Bool(is_swa.clone()))),
        (k("attention.shared_kv_layers"), Value::U32(o.shared_kv_layers)),
        (k("embedding_length_per_layer_input"), Value::U32(o.ple_dim)),
        (k("final_logit_softcapping"), Value::F32(30.0)),
        (k("vocab_size"), Value::U32(vocab as u32)),
        ("tokenizer.ggml.model".into(), Value::String("gemma4".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tok_strs))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(tok_types))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
        ("tokenizer.ggml.bos_token_id".into(), Value::U32(2)),
        ("tokenizer.ggml.eos_token_id".into(), Value::U32(1)),
        ("tokenizer.ggml.add_bos_token".into(), Value::Bool(true)),
    ];
    if o.has_moe {
        md.extend([
            (k("expert_count"), Value::U32(n_exp as u32)),
            (k("expert_used_count"), Value::U32(top_k as u32)),
            (k("expert_feed_forward_length"), Value::U32(eff as u32)),
        ]);
    }

    let w_ty = if o.quant_q8 {
        GgmlType::Q8_0
    } else if o.weight_bf16 {
        GgmlType::BF16
    } else {
        GgmlType::F32
    };

    let mut entries: Vec<(TensorSpec, Vec<u8>)> = Vec::new();
    let mut seed = 900u64;
    fn push_vals(entries: &mut Vec<(TensorSpec, Vec<u8>)>, name: String, ty: GgmlType, dims: Vec<usize>, vals: Vec<f32>) {
        let bytes = encode_tensor_bytes(&vals, ty);
        entries.push((TensorSpec { name, ty, dims }, bytes));
    }
    let mut add = |entries: &mut Vec<(TensorSpec, Vec<u8>)>, name: String, ty: GgmlType, dims: Vec<usize>, scale: f32| {
        seed += 1;
        let n_el: usize = dims.iter().product();
        let vals = if name.ends_with("norm.weight") || name.ends_with("norm_1.weight") || name.ends_with("norm_2.weight") {
            synth_vals(n_el, seed, 0.25).into_iter().map(|v| 1.0 + v).collect()
        } else {
            synth_vals(n_el, seed, scale)
        };
        push_vals(entries, name, ty, dims, vals);
    };

    // Tied token_embd.weight (no output.weight, matching gemma-4-26B-A4B-it and gemma-4-31B-it)
    add(&mut entries, "token_embd.weight".into(), w_ty, vec![d, vocab], 0.35);
    add(&mut entries, "output_norm.weight".into(), GgmlType::F32, vec![d], 1.0);

    let rf: Vec<f32> = (0..hd_glo / 2)
        .map(|j| if j < 32 { 1.0 } else if j < 96 { 1.0e30 } else { f32::INFINITY })
        .collect();
    push_vals(&mut entries, "rope_freqs.weight".into(), GgmlType::F32, vec![hd_glo / 2], rf);

    for i in 0..n_layers {
        let p = |s: &str| format!("blk.{i}.{s}");
        let swa = is_swa[i];
        let hd = if swa { hd_swa } else { hd_glo };
        let hkv = hkv_per_layer[i] as usize;
        add(&mut entries, p("attn_norm.weight"), GgmlType::F32, vec![d], 1.0);
        if o.fused_qkv && i == 0 {
            add(&mut entries, p("attn_qkv.weight"), w_ty, vec![d, (h + 2 * hkv) * hd], 0.4);
        }
        add(&mut entries, p("attn_q.weight"), w_ty, vec![d, h * hd], 0.4);
        add(&mut entries, p("attn_k.weight"), w_ty, vec![d, hkv * hd], 0.4);
        if swa {
            add(&mut entries, p("attn_v.weight"), w_ty, vec![d, hkv * hd], 0.4);
        }
        // note: attn_output in_dim is h * hd (16 on SWA -> use F32 when not multiple of 32 for Q8_0)
        let o_ty = if (h * hd) % 32 == 0 {
            w_ty
        } else if o.weight_bf16 {
            GgmlType::BF16
        } else {
            GgmlType::F32
        };
        add(&mut entries, p("attn_output.weight"), o_ty, vec![h * hd, d], 0.4);
        add(&mut entries, p("attn_q_norm.weight"), GgmlType::F32, vec![hd], 1.0);
        add(&mut entries, p("attn_k_norm.weight"), GgmlType::F32, vec![hd], 1.0);
        add(&mut entries, p("post_attention_norm.weight"), GgmlType::F32, vec![d], 1.0);
        add(&mut entries, p("ffn_norm.weight"), GgmlType::F32, vec![d], 1.0);
        add(&mut entries, p("ffn_gate.weight"), w_ty, vec![d, im], 0.4);
        add(&mut entries, p("ffn_up.weight"), w_ty, vec![d, im], 0.4);
        add(&mut entries, p("ffn_down.weight"), w_ty, vec![im, d], 0.4);
        add(&mut entries, p("post_ffw_norm.weight"), GgmlType::F32, vec![d], 1.0);
        push_vals(&mut entries, p("layer_output_scale.weight"), GgmlType::F32, vec![1], vec![0.85 + 0.05 * i as f32]);

        if o.has_moe {
            add(&mut entries, p("ffn_gate_inp.weight"), GgmlType::F32, vec![d, n_exp], 0.6);
            push_vals(
                &mut entries,
                p("ffn_gate_inp.scale"),
                GgmlType::F32,
                vec![d],
                synth_vals(d, 1200 + i as u64, 0.3).into_iter().map(|v| 1.1 + v).collect(),
            );
            add(&mut entries, p("ffn_gate_up_exps.weight"), w_ty, vec![d, 2 * eff, n_exp], 0.45);
            if o.nvfp4_down_exps {
                add(&mut entries, p("ffn_down_exps.weight"), GgmlType::NVFP4, vec![64, d, n_exp], 0.45);
            } else {
                add(&mut entries, p("ffn_down_exps.weight"), w_ty, vec![eff, d, n_exp], 0.45);
            }
            push_vals(
                &mut entries,
                p("ffn_down_exps.scale"),
                GgmlType::F32,
                vec![n_exp],
                vec![0.75, 1.15, 0.9, 1.3],
            );
            add(&mut entries, p("pre_ffw_norm_2.weight"), GgmlType::F32, vec![d], 1.0);
            add(&mut entries, p("post_ffw_norm_1.weight"), GgmlType::F32, vec![d], 1.0);
            add(&mut entries, p("post_ffw_norm_2.weight"), GgmlType::F32, vec![d], 1.0);
        }
    }

    let specs: Vec<TensorSpec> = entries.iter().map(|(s, _)| s.clone()).collect();
    let file = std::fs::File::create(path).unwrap();
    let mut w = GgufWriter::new(file, &md, specs).unwrap();
    for (_, bytes) in &entries {
        w.write_tensor(bytes).unwrap();
    }
    w.finish().unwrap();
}

mod flash;
mod fusion;
mod growth;
mod imatrix;
mod parity;
mod vision;

/// The Gemma 4 loader releases each block-quantised tensor's file pages once it is repacked.
#[test]
fn gemma4_load_releases_quantised_file_pages() {
    let tmp = TmpPath::dir("rustmlx_gemma4", "release");
    let path = tmp.join("g4_q8.gguf");
    write_synth_gemma4_gguf(&path, &SynthGemma4Opts::default());
    for dev in [Device::Cpu, Device::Gpu] {
        let g = Gguf::open(&path, dev).unwrap();
        assert_eq!(g.released_bytes(), 0);
        let _m = g.load_model().unwrap();
        let quantised: usize = g.tensors().iter().filter(|t| t.ty.dtype().is_none()).map(|t| t.nbytes).sum();
        assert!(quantised > 0);
        assert_eq!(g.released_bytes(), quantised, "{dev:?}");
    }
}

#[test]
fn gemma4_qlora_gpu_eq_cpu_chunked_loss_and_peft_roundtrip() {
    let tmp = TmpPath::dir("rustmlx_gemma4", "lora");
    let q8_path = tmp.join("g4_q8.gguf");
    write_synth_gemma4_gguf(&q8_path, &SynthGemma4Opts::default());

    let mut mg = Gguf::open(&q8_path, Device::Gpu).unwrap().load_model().unwrap();
    let mut mc = Gguf::open(&q8_path, Device::Cpu).unwrap().load_model().unwrap();

    let tokens = [2u32, 60, 11, 14, 61, 60, 62, 63, 25, 38, 61];
    let mask = completion_mask(8, tokens.len());
    let base_log = mg.logits_from_hidden(&mg.hidden_states(&tokens).unwrap()).unwrap().to_vec().unwrap();
    let frozen_before: Vec<Vec<u32>> = base_arrays(&mg).iter().map(|a| a.to_bits().unwrap()).collect();

    let lcfg = LoraConfig { r: 4, alpha: 8.0, seed: 91, ..LoraConfig::all_linear() };
    let ad_g = LoraAdapter::new(&mg, lcfg.clone()).unwrap();
    let ad_c = LoraAdapter::new(&mc, lcfg).unwrap();
    // Layers 0, 1 (SWA): 7 modules (Q, K, V, O, Gate, Up, Down); Layer 2 (global k_eq_v): 6 modules (no V!)
    // Total = (7 + 7 + 6) * 2 = 40 tensors!
    assert_eq!(ad_g.params().len(), (7 + 7 + 6) * 2);
    assert!(ad_g.get(0, Module::V).is_some());
    assert!(ad_g.get(2, Module::V).is_none());
    assert_eq!(ad_g.get(0, Module::Q).unwrap().b.shape(), &[2 * 8, 4]);
    assert_eq!(ad_g.get(2, Module::Q).unwrap().b.shape(), &[2 * 264, 4]);

    mg.adapter = Some(ad_g);
    mc.adapter = Some(ad_c);

    let zero_log = mg.logits_from_hidden(&mg.hidden_states(&tokens).unwrap()).unwrap().to_vec().unwrap();
    assert_eq!(bits(&zero_log), bits(&base_log), "B=0 adapter changed Gemma 4 logits");

    LOSS_CHUNK_ROWS_FORCE.store(0, Ordering::Relaxed);
    let l_full = lora_loss(&mg, &tokens, &mask).unwrap().to_vec().unwrap();
    LOSS_CHUNK_ROWS_FORCE.store(1, Ordering::Relaxed);
    let l_chunk = lora_loss(&mg, &tokens, &mask).unwrap().to_vec().unwrap();
    LOSS_CHUNK_ROWS_FORCE.store(0, Ordering::Relaxed);
    assert_eq!(bits(&l_chunk), bits(&l_full), "Gemma 4 chunked != unchunked softcapped loss");

    let mut tr_g = LoraTrainer::new(&mg, 3e-3, 0.01).unwrap();
    let mut tr_c = LoraTrainer::new(&mc, 3e-3, 0.01).unwrap();
    let mut losses = Vec::new();
    for step in 0..5 {
        LOSS_CHUNK_ROWS_FORCE.store(if step % 2 == 1 { 2 } else { 0 }, Ordering::Relaxed);
        let sg = tr_g.step(&mut mg, &tokens, &mask).unwrap();
        let sc = tr_c.step(&mut mc, &tokens, &mask).unwrap();
        LOSS_CHUNK_ROWS_FORCE.store(0, Ordering::Relaxed);
        assert_eq!(sg.loss.to_bits(), sc.loss.to_bits(), "step {step} loss GPU != CPU");
        assert_eq!(sg.grad_norm.to_bits(), sc.grad_norm.to_bits(), "step {step} grad_norm GPU != CPU");
        losses.push(sg.loss);
    }
    assert!(losses[4] < losses[0], "Gemma 4 QLoRA loss did not decrease: {losses:?}");

    let frozen_after: Vec<Vec<u32>> = base_arrays(&mg).iter().map(|a| a.to_bits().unwrap()).collect();
    assert_eq!(frozen_before, frozen_after, "frozen base weights mutated");

    let trained_log = mg.logits_from_hidden(&mg.hidden_states(&tokens).unwrap()).unwrap().to_vec().unwrap();
    let ad_dir = tmp.join("peft_g4");
    mg.adapter.as_ref().unwrap().save(&ad_dir).unwrap();
    let mut m_reload = Gguf::open(&q8_path, Device::Gpu).unwrap().load_model().unwrap();
    LoraAdapter::load_into(&ad_dir, &mut m_reload).unwrap();
    let reload_log = m_reload.logits_from_hidden(&m_reload.hidden_states(&tokens).unwrap()).unwrap().to_vec().unwrap();
    assert_eq!(bits(&reload_log), bits(&trained_log), "PEFT reload logits != trained logits");
}

#[test]
fn gemma4_fail_closed_and_residual_tapping() {
    let tmp = TmpPath::dir("rustmlx_gemma4", "fc");

    for (tag, bad) in [
        ("skv", SynthGemma4Opts { shared_kv_layers: 2, ..Default::default() }),
        ("ple", SynthGemma4Opts { ple_dim: 64, ..Default::default() }),
        ("fqkv", SynthGemma4Opts { fused_qkv: true, ..Default::default() }),
        // the model's own `ffn_down_exps.scale` would be applied on top of an NVFP4 weight scale of the same name
        ("nvfp4down", SynthGemma4Opts { nvfp4_down_exps: true, ..Default::default() }),
    ] {
        let p = tmp.join(format!("bad_{tag}.gguf"));
        write_synth_gemma4_gguf(&p, &bad);
        assert!(matches!(Gguf::open(&p, Device::Cpu).unwrap().load_model(), Err(Error::Unsupported(_))), "{tag} did not fail closed");
    }

    let ok_path = tmp.join("ok.gguf");
    write_synth_gemma4_gguf(&ok_path, &SynthGemma4Opts::default());
    let mut mg = Gguf::open(&ok_path, Device::Gpu).unwrap().load_model().unwrap();
    let mc = Gguf::open(&ok_path, Device::Cpu).unwrap().load_model().unwrap();

    assert!(matches!(mg.new_cache_with(KvCacheConfig { window: Some(4), ..Default::default() }), Err(Error::Unsupported(_))));
    assert!(matches!(mg.new_cache_with(KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() }), Err(Error::Unsupported(_))));

    let ad = LoraAdapter::new(&mg, LoraConfig::default()).unwrap();
    assert!(matches!(ad.merge_into(&mut mg, None), Err(Error::Unsupported(_))));
    assert!(matches!(LoraAdapter::new(&mg, LoraConfig { modules_to_save: vec!["input_layernorm".into()], ..LoraConfig::default() }), Err(Error::Unsupported(_))));
    // MoE expert / shared-expert targets get a Gemma 4-specific refusal (not "matches no projection")
    for spec in ["experts", "attn+experts", "shared-expert", "attn+shared-expert", "experts+shared-expert", "switch_mlp.down_proj", "mlp.experts.0.down_proj"] {
        let cfg = LoraConfig { target_modules: LoraConfig::parse_targets(spec).unwrap(), ..LoraConfig::default() };
        match LoraAdapter::new(&mg, cfg) {
            Err(Error::Unsupported(msg)) => assert!(msg.contains("Gemma 4"), "{spec}: {msg}"),
            Err(e) => panic!("{spec}: expected Unsupported, got {e}"),
            Ok(_) => panic!("{spec}: expert targets were accepted on Gemma 4"),
        }
    }
    let ia3 = rustmlx::lora::Ia3Config { target_modules: LoraConfig::parse_targets("attn+experts").unwrap(), feedforward_modules: vec![], ..Default::default() };
    assert!(matches!(LoraAdapter::new_ia3(&mg, ia3), Err(Error::Unsupported(m)) if m.contains("Gemma 4")));
    assert!(matches!(FullTrainer::new(&mg, FullTrainConfig::default()), Err(Error::Unsupported(_))));
    assert!(ImatrixCollector::new(&mg, &CollectOptions::default()).is_ok(), "Gemma 4 imatrix collection (gemma4/imatrix.rs)");

    let toks = [3u32, 11, 24, 37];
    let tg = mg.hidden_states_at(&toks, &[0, 2]).unwrap();
    let tc = mc.hidden_states_at(&toks, &[0, 2]).unwrap();
    for (ag, ac) in tg.iter().zip(&tc) {
        assert_eq!(bits(&ag.to_vec().unwrap()), bits(&ac.to_vec().unwrap()));
    }
}
