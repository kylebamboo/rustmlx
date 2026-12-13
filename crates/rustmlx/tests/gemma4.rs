#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Gemma 4 (`gemma4`) T2 bit-exactness (`GPU == CPU == reference`), heterogeneous SWA (`d <= 256`)
//! and global `k_eq_v` (`d > 256`) attention, proportional RoPE, parallel Dense + MoE GeGLU,
//! `"gemma4"` SPM-BPE tokenizer + `<0xXX>` fallback, native QLoRA (`GPU == CPU`, chunked == unchunked
//! loss, PEFT round-trip), mutation checks, and fail-closed refusals (`docs/FP_CONTRACT_GEMMA4.md`).

use rustmlx::finetune::{FullTrainConfig, FullTrainer};
use rustmlx::gemma4::{geglu, gelu_tanh_f32};
use rustmlx::gguf::{ArrayValue, GgmlType, Gguf, GgufLoadOptions, Value};
use rustmlx::gguf_write::{GgufWriter, TensorSpec};
use rustmlx::imatrix::{CollectOptions, ImatrixCollector};
use rustmlx::kvcache::{KvCacheConfig, KvQuant};
use rustmlx::lora::{
    LOSS_CHUNK_ROWS_FORCE, LoraAdapter, LoraConfig, LoraTrainer, Module, base_arrays,
    completion_mask, loss as lora_loss,
};
use rustmlx::moe::Experts;
use rustmlx::nn::{FeedForward, Linear, LlamaModel, Mixer, Projections};
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{Array, Device, Dtype, Error};
use std::path::Path;
use std::sync::atomic::Ordering;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn synth_vals(n: usize, seed: u64, scale: f32) -> Vec<f32> {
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

fn encode_tensor_bytes(vals: &[f32], ty: GgmlType) -> Vec<u8> {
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
    let tmp = std::env::temp_dir().join(format!("rustmlx_g4_tok_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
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

    let _ = std::fs::remove_dir_all(&tmp);
}

#[derive(Clone)]
struct SynthGemma4Opts {
    quant_q8: bool,
    weight_bf16: bool,
    has_moe: bool,
    shared_kv_layers: u32,
    ple_dim: u32,
    fused_qkv: bool,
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
        }
    }
}

/// Write a synthetic 3-layer Gemma 4 GGUF:
/// - Layers 0, 1: SWA (`is_swa = true`, `sliding_window = 3`, `head_dim_swa = 8 <= 256`, `hkv = 2`, `attn_v` present)
/// - Layer 2: Global (`is_swa = false`, `head_dim_global = 264 > 256`, `hkv = 1`, `k_eq_v` without `attn_v`,
///   proportional `rope_freqs.weight` `[132]` with `1.0`, `1e30`, and `+inf` entries)
fn write_synth_gemma4_gguf(path: &Path, o: &SynthGemma4Opts) {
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
            add(&mut entries, p("ffn_down_exps.weight"), w_ty, vec![eff, d, n_exp], 0.45);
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

#[derive(Copy, Clone, Default)]
struct Gemma4Mutation {
    skip_embed_scale: bool,
    inv_sqrt_attn_scale: bool,
    skip_v_norm: bool,
    traditional_rope: bool,
    ignore_rope_freqs: bool,
    wrong_router_input: bool,
    skip_layer_or_logit_post: bool,
}

fn linear_rows_f32(lin: &Linear) -> (Vec<f32>, usize, usize) {
    let (out, inp) = (lin.out_features(), lin.in_features());
    let w = match lin {
        Linear::Dense { w, .. } => w.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
        Linear::Gguf { w, .. } => w.try_dequantize(Dtype::F32).unwrap().to_vec().unwrap(),
        Linear::Quantized { .. } => panic!("unexpected MLX quantized linear"),
    };
    (w, out, inp)
}

fn proj_parts_f32(p: &Projections) -> Vec<(Vec<f32>, usize, usize)> {
    match p {
        Projections::Separate(ls) => ls.iter().map(linear_rows_f32).collect(),
        Projections::Fused { layer, sizes } => {
            let (all, _, inp) = linear_rows_f32(layer);
            let mut off = 0usize;
            sizes
                .iter()
                .map(|&sz| {
                    let sub = all[off * inp..(off + sz) * inp].to_vec();
                    off += sz;
                    (sub, sz, inp)
                })
                .collect()
        }
    }
}

fn experts_3d_f32(ex: &Experts) -> (Vec<f32>, usize, usize, usize) {
    match ex {
        Experts::Dense { w } => {
            let s = w.shape();
            (w.try_astype(Dtype::F32).unwrap().to_vec().unwrap(), s[0], s[1], s[2])
        }
        _ => panic!("expected dense experts in F32 reference test"),
    }
}

fn matmul_lin_ref(x: &[f32], t: usize, w_out_in: &[f32], out: usize, inp: usize) -> Vec<f32> {
    let mut wt = vec![0.0f32; inp * out];
    for r in 0..out {
        for c in 0..inp {
            wt[c * out + r] = w_out_in[r * inp + c];
        }
    }
    reference::linalg::matmul(x, &wt, t, inp, out)
}

fn rms_rows_ref(x: &[f32], t: usize, d: usize, w: &[f32], eps: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(t * d);
    for r in 0..t {
        out.extend(reference::norm::rms_norm_row(&x[r * d..(r + 1) * d], w, eps));
    }
    out
}

fn run_gemma4_scalar_reference(m: &LlamaModel, tokens: &[u32], mc: Gemma4Mutation) -> Vec<f32> {
    let c = &m.config;
    let g4 = m.gemma4.as_ref().unwrap();
    let t = tokens.len();
    let (d, h, v) = (c.hidden_size, c.num_heads, c.vocab_size);
    let dt = reference::dtype::Dtype::F32;

    let (emb_w, _, _) = linear_rows_f32(m.embed.linear());
    let mut x = Vec::with_capacity(t * d);
    for &tok in tokens {
        let row = &emb_w[tok as usize * d..(tok as usize + 1) * d];
        if mc.skip_embed_scale {
            x.extend_from_slice(row);
        } else {
            x.extend(reference::gemma4::embed_scale_row(row, dt));
        }
    }

    let (cos_swa, sin_swa) = reference::rope::scaled_tables(0, t, g4.config.head_dim_swa, g4.config.rope_freq_base_swa, &c.rope_scaling, t as u64);
    let mut inv_glo = reference::rope::inv_freq(g4.config.head_dim_global, g4.config.rope_freq_base_global, &c.rope_scaling, t as u64);
    if !mc.ignore_rope_freqs
        && let Some(ff) = &g4.rope_freqs_global
    {
        for (iv, &f) in inv_glo.iter_mut().zip(ff) {
            let fd = f64::from(f);
            if fd.is_infinite() {
                *iv = 0.0;
            } else {
                *iv /= fd;
            }
        }
    }
    let (cos_glo, sin_glo) = reference::rope::tables_from_inv_freq(0, t, &inv_glo, 1.0, 1.0);

    for (i, (blk, gl)) in m.layers.iter().zip(&g4.layers).enumerate() {
        let (hd, hkv, swa) = (gl.head_dim, gl.num_kv_heads, g4.config.is_swa[i]);
        let (qd, kvd) = (h * hd, hkv * hd);
        let h_in = rms_rows_ref(&x, t, d, &blk.input_norm.weight.to_vec().unwrap(), c.rms_norm_eps);

        let Mixer::Attention(a) = &blk.mixer else { panic!("expected attention") };
        let qkv_ws = proj_parts_f32(&a.qkv);
        let mut q = matmul_lin_ref(&h_in, t, &qkv_ws[0].0, qd, d);
        let mut k = matmul_lin_ref(&h_in, t, &qkv_ws[1].0, kvd, d);
        let mut v_proj = if gl.has_v_proj { matmul_lin_ref(&h_in, t, &qkv_ws[2].0, kvd, d) } else { k.clone() };

        q = rms_rows_ref(&q, t * h, hd, &a.q_norm.as_ref().unwrap().weight.to_vec().unwrap(), c.rms_norm_eps);
        k = rms_rows_ref(&k, t * hkv, hd, &a.k_norm.as_ref().unwrap().weight.to_vec().unwrap(), c.rms_norm_eps);
        if !mc.skip_v_norm {
            v_proj = rms_rows_ref(&v_proj, t * hkv, hd, &vec![1.0f32; hd], c.rms_norm_eps);
        }

        let (cos_tab, sin_tab) = if swa { (&cos_swa, &sin_swa) } else { (&cos_glo, &sin_glo) };
        let half = hd / 2;
        for pos in 0..t {
            let cs = &cos_tab[pos * half..(pos + 1) * half];
            let sn = &sin_tab[pos * half..(pos + 1) * half];
            for hh in 0..h {
                let base = (pos * h + hh) * hd;
                let rot = reference::rope::rotate(&q[base..base + hd], cs, sn, hd, mc.traditional_rope);
                q[base..base + hd].copy_from_slice(&rot);
            }
            for hh in 0..hkv {
                let base = (pos * hkv + hh) * hd;
                let rot = reference::rope::rotate(&k[base..base + hd], cs, sn, hd, mc.traditional_rope);
                k[base..base + hd].copy_from_slice(&rot);
            }
        }

        let window = if swa { g4.config.sliding_window as u32 } else { 0 };
        let scale = if mc.inv_sqrt_attn_scale { 1.0 / (hd as f32).sqrt() } else { 1.0 };
        let gq = h / hkv;
        let mut attn_out = vec![0.0f32; t * qd];
        for hh in 0..h {
            let h_kv = hh / gq;
            let mut k_head = Vec::with_capacity(t * hd);
            let mut v_head = Vec::with_capacity(t * hd);
            for pos in 0..t {
                let kb = (pos * hkv + h_kv) * hd;
                k_head.extend_from_slice(&k[kb..kb + hd]);
                v_head.extend_from_slice(&v_proj[kb..kb + hd]);
            }
            let spec = reference::attention::AttnSpec {
                tk: t,
                d: hd,
                scale_t: scale,
                mask: reference::attention::Mask::Causal { offset: 0, window },
                dt,
            };
            for pos in 0..t {
                let qb = (pos * h + hh) * hd;
                let row = reference::attention::attention_row(&spec, &q[qb..qb + hd], &k_head, &v_head, pos);
                attn_out[qb..qb + hd].copy_from_slice(&row);
            }
        }

        let (ow, _, _) = linear_rows_f32(&a.o);
        let yo = matmul_lin_ref(&attn_out, t, &ow, d, qd);
        let yo_n = rms_rows_ref(&yo, t, d, &gl.post_attn_norm.weight.to_vec().unwrap(), c.rms_norm_eps);
        let u: Vec<f32> = x.iter().zip(&yo_n).map(|(&xi, &dy)| reference::ops::add(xi, dy)).collect();

        let FeedForward::Dense(mlp) = &blk.mlp else { panic!("expected dense FFN") };
        let h_mlp = rms_rows_ref(&u, t, d, &blk.post_attn_norm.weight.to_vec().unwrap(), c.rms_norm_eps);
        let gu_ws = proj_parts_f32(&mlp.gate_up);
        let im = gu_ws[0].1;
        let gf = matmul_lin_ref(&h_mlp, t, &gu_ws[0].0, im, d);
        let uf = matmul_lin_ref(&h_mlp, t, &gu_ws[1].0, im, d);
        let act_mlp: Vec<f32> = gf.iter().zip(&uf).map(|(&g, &up)| reference::gemma4::geglu_f32(g, up, dt)).collect();
        let (dw, _, _) = linear_rows_f32(&mlp.down);
        let yd_mlp = matmul_lin_ref(&act_mlp, t, &dw, d, im);

        let y_ffn = match &gl.moe {
            None => rms_rows_ref(&yd_mlp, t, d, &gl.post_ffn_norm.weight.to_vec().unwrap(), c.rms_norm_eps),
            Some(moe) => {
                let y1 = rms_rows_ref(&yd_mlp, t, d, &moe.post_ffw_norm_1.weight.to_vec().unwrap(), c.rms_norm_eps);
                let h2 = rms_rows_ref(&u, t, d, &moe.pre_ffw_norm_2.weight.to_vec().unwrap(), c.rms_norm_eps);
                let rs = moe.router_scale.to_vec().unwrap();
                let mut r_in = Vec::with_capacity(t * d);
                for pos in 0..t {
                    if mc.wrong_router_input {
                        r_in.extend_from_slice(&h2[pos * d..(pos + 1) * d]);
                    } else {
                        r_in.extend(reference::gemma4::router_input_row(&u[pos * d..(pos + 1) * d], &rs, c.rms_norm_eps, dt));
                    }
                }
                let (rw, n_exp, _) = linear_rows_f32(&moe.router);
                let r_logits = matmul_lin_ref(&r_in, t, &rw, n_exp, d);
                let (gw, _, eff, _) = experts_3d_f32(&moe.gate_exps);
                let (uw, _, _, _) = experts_3d_f32(&moe.up_exps);
                let (dnw, _, _, _) = experts_3d_f32(&moe.down_exps);
                let ds = moe.down_exps_scale.as_ref().map(|a| a.to_vec().unwrap());
                let top_k = g4.config.num_experts_per_tok;

                let mut moe_rows = Vec::with_capacity(t * d);
                for pos in 0..t {
                    let probs = reference::norm::softmax_row(&r_logits[pos * n_exp..(pos + 1) * n_exp]);
                    let idx = reference::moe::top_k_row(&probs, top_k);
                    let picked: Vec<f32> = idx.iter().map(|&e| probs[e as usize]).collect();
                    let w_sum = reference::reduce::tree(&picked, 0.0, reference::ops::add);
                    let w_slot: Vec<f32> = picked.into_iter().map(|p| reference::ops::div(p, w_sum)).collect();
                    let x2 = &h2[pos * d..(pos + 1) * d];
                    let mut slot_outs = Vec::with_capacity(top_k * d);
                    for &eid in &idx {
                        let e = eid as usize;
                        let ge = matmul_lin_ref(x2, 1, &gw[e * eff * d..(e + 1) * eff * d], eff, d);
                        let ue = matmul_lin_ref(x2, 1, &uw[e * eff * d..(e + 1) * eff * d], eff, d);
                        let ae: Vec<f32> = ge.iter().zip(&ue).map(|(&g, &up)| reference::gemma4::geglu_f32(g, up, dt)).collect();
                        let mut de = matmul_lin_ref(&ae, 1, &dnw[e * d * eff..(e + 1) * d * eff], d, eff);
                        if let Some(ref dsv) = ds {
                            for v in &mut de {
                                *v = reference::ops::mul(*v, dsv[e]);
                            }
                        }
                        slot_outs.extend(de);
                    }
                    moe_rows.extend(reference::linalg::matmul(&w_slot, &slot_outs, 1, top_k, d));
                }
                let y2 = rms_rows_ref(&moe_rows, t, d, &moe.post_ffw_norm_2.weight.to_vec().unwrap(), c.rms_norm_eps);
                let y12: Vec<f32> = y1.iter().zip(&y2).map(|(&a, &b)| reference::ops::add(a, b)).collect();
                rms_rows_ref(&y12, t, d, &gl.post_ffn_norm.weight.to_vec().unwrap(), c.rms_norm_eps)
            }
        };

        x = u.iter().zip(&y_ffn).map(|(&ui, &dy)| reference::ops::add(ui, dy)).collect();
        if !mc.skip_layer_or_logit_post
            && let Some(ls) = &gl.layer_output_scale
        {
            let sv = ls.to_vec().unwrap()[0];
            for xi in &mut x {
                *xi = reference::ops::mul(*xi, sv);
            }
        }
    }

    let h_out = rms_rows_ref(&x, t, d, &m.norm.weight.to_vec().unwrap(), c.rms_norm_eps);
    let (hw, _, _) = linear_rows_f32(m.embed.linear());
    let raw = matmul_lin_ref(&h_out, t, &hw, v, d);
    if mc.skip_layer_or_logit_post {
        raw
    } else {
        reference::muse::post_logits_row(&raw, None, g4.config.final_logit_softcapping, dt)
    }
}

#[test]
fn gemma4_dense_and_moe_gpu_eq_cpu_eq_reference_and_mutations() {
    let tmp = std::env::temp_dir().join(format!("rustmlx_gemma4_test_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let tokens = [5u32, 18, 31, 9, 44, 22]; // 6 > sliding_window (3)

    for has_moe in [true, false] {
        let f32_path = tmp.join(format!("g4_f32_moe_{has_moe}.gguf"));
        write_synth_gemma4_gguf(&f32_path, &SynthGemma4Opts { quant_q8: false, has_moe, ..Default::default() });
        let mf_g = Gguf::open(&f32_path, Device::Gpu).unwrap().load_model().unwrap();
        let mf_c = Gguf::open(&f32_path, Device::Cpu).unwrap().load_model().unwrap();
        let lf_g = mf_g.logits_from_hidden(&mf_g.hidden_states(&tokens).unwrap()).unwrap().to_vec().unwrap();
        let lf_c = mf_c.logits_from_hidden(&mf_c.hidden_states(&tokens).unwrap()).unwrap().to_vec().unwrap();
        let lf_r = run_gemma4_scalar_reference(&mf_c, &tokens, Gemma4Mutation::default());
        assert_eq!(bits(&lf_g), bits(&lf_c), "Gemma 4 F32 (moe={has_moe}) GPU != CPU");
        assert_eq!(bits(&lf_g), bits(&lf_r), "Gemma 4 F32 (moe={has_moe}) != pure scalar reference");

        if has_moe {
            let mutations = [
                ("skip_embed_scale", Gemma4Mutation { skip_embed_scale: true, ..Default::default() }),
                ("inv_sqrt_attn_scale", Gemma4Mutation { inv_sqrt_attn_scale: true, ..Default::default() }),
                ("skip_v_norm", Gemma4Mutation { skip_v_norm: true, ..Default::default() }),
                ("traditional_rope", Gemma4Mutation { traditional_rope: true, ..Default::default() }),
                ("ignore_rope_freqs", Gemma4Mutation { ignore_rope_freqs: true, ..Default::default() }),
                ("wrong_router_input", Gemma4Mutation { wrong_router_input: true, ..Default::default() }),
                ("skip_layer_or_logit_post", Gemma4Mutation { skip_layer_or_logit_post: true, ..Default::default() }),
            ];
            for (name, mut_cfg) in mutations {
                let mutated = run_gemma4_scalar_reference(&mf_c, &tokens, mut_cfg);
                assert_ne!(bits(&mutated), bits(&lf_g), "mutation {name} was not caught!");
            }
        }
    }

    // Q8_0 parallel Dense + MoE: cacheless == one-shot == chunked (chunk = 2) == 1-by-1 decode (F32 KV),
    // plus bf16 KV GPU == CPU and Flash GPU == CPU
    let q8_path = tmp.join("g4_q8.gguf");
    write_synth_gemma4_gguf(&q8_path, &SynthGemma4Opts::default());
    let mg = Gguf::open(&q8_path, Device::Gpu).unwrap().load_model().unwrap();
    let mc = Gguf::open(&q8_path, Device::Cpu).unwrap().load_model().unwrap();
    let log_g = mg.logits_from_hidden(&mg.hidden_states(&tokens).unwrap()).unwrap().to_vec().unwrap();
    let log_c = mc.logits_from_hidden(&mc.hidden_states(&tokens).unwrap()).unwrap().to_vec().unwrap();
    assert_eq!(bits(&log_g), bits(&log_c), "Gemma 4 Q8_0 GPU != CPU");

    let f32_kv = KvCacheConfig { store_dtype: Some(Dtype::F32), ..Default::default() };
    let log_one = mg.forward(&tokens, &mut mg.new_cache_with(f32_kv).unwrap(), false).unwrap().to_vec().unwrap();
    assert_eq!(bits(&log_one), bits(&log_g), "one-shot cached != cacheless");

    let log_chunk = mg
        .forward(
            &tokens,
            &mut mg.new_cache_with(KvCacheConfig { store_dtype: Some(Dtype::F32), prefill_chunk: Some(2), ..Default::default() }).unwrap(),
            false,
        )
        .unwrap()
        .to_vec()
        .unwrap();
    assert_eq!(bits(&log_chunk), bits(&log_g), "chunked prefill != cacheless");

    let mut ca_dec = mg.new_cache_with(f32_kv).unwrap();
    let mut dec_all = Vec::new();
    for &tk in &tokens {
        dec_all.extend(mg.forward(&[tk], &mut ca_dec, false).unwrap().to_vec().unwrap());
    }
    assert_eq!(bits(&dec_all), bits(&log_g), "decode != cacheless");

    let bf_g = mg.forward(&tokens, &mut mg.new_cache(), true).unwrap().to_vec().unwrap();
    let bf_c = mc.forward(&tokens, &mut mc.new_cache(), true).unwrap().to_vec().unwrap();
    assert_eq!(bits(&bf_g), bits(&bf_c), "bf16 KV GPU != CPU");

    // BF16 weights + --f32-residual
    let bf16_path = tmp.join("g4_bf16.gguf");
    write_synth_gemma4_gguf(&bf16_path, &SynthGemma4Opts { quant_q8: false, weight_bf16: true, ..Default::default() });
    for f32_res in [false, true] {
        let opts = GgufLoadOptions { f32_residual: f32_res };
        let bg = Gguf::open(&bf16_path, Device::Gpu).unwrap().load_model_with(opts).unwrap();
        let bc = Gguf::open(&bf16_path, Device::Cpu).unwrap().load_model_with(opts).unwrap();
        let yg = bg.forward(&tokens, &mut bg.new_cache(), false).unwrap().astype(Dtype::F32).to_vec().unwrap();
        let yc = bc.forward(&tokens, &mut bc.new_cache(), false).unwrap().astype(Dtype::F32).to_vec().unwrap();
        assert_eq!(bits(&yg), bits(&yc), "BF16 (f32_residual={f32_res}) GPU != CPU");
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn gemma4_qlora_gpu_eq_cpu_chunked_loss_and_peft_roundtrip() {
    let tmp = std::env::temp_dir().join(format!("rustmlx_gemma4_lora_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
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

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn gemma4_fail_closed_and_residual_tapping() {
    let tmp = std::env::temp_dir().join(format!("rustmlx_gemma4_fc_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();

    for (tag, bad) in [
        ("skv", SynthGemma4Opts { shared_kv_layers: 2, ..Default::default() }),
        ("ple", SynthGemma4Opts { ple_dim: 64, ..Default::default() }),
        ("fqkv", SynthGemma4Opts { fused_qkv: true, ..Default::default() }),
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
    assert!(matches!(FullTrainer::new(&mg, FullTrainConfig::default()), Err(Error::Unsupported(_))));
    assert!(matches!(ImatrixCollector::new(&mg, &CollectOptions::default()), Err(Error::Unsupported(_))));

    let toks = [3u32, 11, 24, 37];
    let tg = mg.hidden_states_at(&toks, &[0, 2]).unwrap();
    let tc = mc.hidden_states_at(&toks, &[0, 2]).unwrap();
    for (ag, ac) in tg.iter().zip(&tc) {
        assert_eq!(bits(&ag.to_vec().unwrap()), bits(&ac.to_vec().unwrap()));
    }

    let _ = std::fs::remove_dir_all(&tmp);
}
