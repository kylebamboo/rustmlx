#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Inkling 2 (`inkling2` / `inkling2_loop`) T2 bit-exactness (`GPU == CPU == reference`),
//! cache/chunk/decode equivalence, non-equivalent mutation checks, `"inkling2"` GGUF tokenizer,
//! and fail-closed loader/subsystem refusal tests (`docs/FP_CONTRACT_INKLING2.md`).

#[path = "../support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

use rustmlx::finetune::{FullTrainConfig, FullTrainer};
use rustmlx::gguf::{ArrayValue, GgmlType, Gguf, GgufLoadOptions, Header, Value};
use rustmlx::gguf_write::{GgufWriter, TensorSpec};
use rustmlx::imatrix::{CollectOptions, ImatrixCollector};
use rustmlx::inkling2::{
    Inkling2Controller, ShortConvWeight, depth_mix, l2_clip_f32, loop_control, shortconv, situ_f32,
    softcap_f32, tanh_f32,
};
use rustmlx::kvcache::{KvCacheConfig, KvQuant, KvUse};
use rustmlx::lora::{LoraAdapter, LoraConfig};
use rustmlx::nn::{Linear, Projections};
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{Array, Device, Dtype, Error, MatmulImpl};
use std::path::Path;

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

#[derive(Clone)]
struct SynthInklingOpts {
    arch: &'static str,
    loop_passes: u32,
    varying: bool,
    quant_q8: bool,
    weight_bf16: bool,
    final_softcap: f32,
    zero_ctrl_gain: bool,
    sink_scale: f32,
    rel_bias_scale: f32,
    dyn_conv_scale: f32,
    extra_tensor: Option<(&'static str, GgmlType, Vec<usize>)>,
    vocab_unpadded_override: Option<u32>,
    /// Optional override for `(d, h, hkv, hd)` (default `(32, 4, 2, 8)`).
    dims_override: Option<(usize, usize, usize, usize)>,
}

impl Default for SynthInklingOpts {
    fn default() -> Self {
        Self {
            arch: "inkling2_loop",
            loop_passes: 3,
            varying: false,
            quant_q8: true,
            weight_bf16: false,
            final_softcap: 30.0,
            zero_ctrl_gain: false,
            sink_scale: 1.0,
            rel_bias_scale: 1.0,
            dyn_conv_scale: 1.0,
            extra_tensor: None,
            vocab_unpadded_override: None,
            dims_override: None,
        }
    }
}

fn encode_tensor_bytes(vals: &[f32], ty: GgmlType) -> Vec<u8> {
    match ty {
        GgmlType::F32 => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        GgmlType::BF16 => vals
            .iter()
            .flat_map(|&v| {
                let b = reference::dtype::Dtype::BF16.store(v) as u16;
                b.to_le_bytes()
            })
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

fn write_synth_inkling_gguf(path: &Path, o: &SynthInklingOpts) {
    let arch = o.arch;
    let (d, h, hkv, hd) = o.dims_override.unwrap_or((32, 4, 2, 8));
    let (d_rel, rel_ext, swa_w) = (4usize, 8usize, 4usize);
    let (n_layers, res_blk, k_conv) = (6usize, 2usize, 4usize);
    let (n_exp, top_k, im) = (4usize, 2usize, 32usize);
    let (v_pad, v_unpad_real) = (64usize, 50usize);
    let v_unpad_meta = o.vocab_unpadded_override.unwrap_or(v_unpad_real as u32);
    let is_swa = vec![true, false, true, false, true, false];

    let tok_strs: Vec<String> = (0..v_unpad_real)
        .map(|i| match i {
            45 => "<|message_system|>".into(),
            46 => "<|message_user|>".into(),
            47 => "<|message_model|>".into(),
            48 => "<|content_text|>".into(),
            49 => "<|content_model_end_sampling|>".into(),
            _ => format!("t{i}"),
        })
        .collect();
    let tok_types: Vec<i32> = (0..v_unpad_real).map(|i| if i >= 45 { 3 } else { 1 }).collect();

    let k = |s: &str| format!("{arch}.{s}");
    let mut md = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        ("general.name".into(), Value::String("synth-inkling2".into())),
        (k("block_count"), Value::U32(n_layers as u32)),
        (k("context_length"), Value::U32(256)),
        (k("embedding_length"), Value::U32(d as u32)),
        (k("feed_forward_length"), Value::U32(im as u32)),
        (k("attention.head_count"), Value::Array(ArrayValue::U32(vec![h as u32; n_layers]))),
        (k("attention.head_count_kv"), Value::Array(ArrayValue::U32(vec![hkv as u32; n_layers]))),
        (k("attention.key_length"), Value::U32(hd as u32)),
        (k("attention.value_length"), Value::U32(hd as u32)),
        (k("attention.key_length_swa"), Value::U32(hd as u32)),
        (k("attention.value_length_swa"), Value::U32(hd as u32)),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        (k("rope.dimension_count"), Value::U32(0)),
        (k("vocab_size"), Value::U32(v_pad as u32)),
        (k("vocab_size_unpadded"), Value::U32(v_unpad_meta)),
        (k("expert_count"), Value::U32(n_exp as u32)),
        (k("expert_used_count"), Value::U32(top_k as u32)),
        (k("expert_feed_forward_length"), Value::U32(im as u32)),
        (k("expert_weights_scale"), Value::F32(8.0)),
        (k("activation.situ_beta"), Value::F32(4.0)),
        (k("activation.situ_linear_beta"), Value::F32(25.0)),
        (k("attn_res.block_size"), Value::U32(res_blk as u32)),
        (k("shortconv.l_cache"), Value::U32(k_conv as u32)),
        (k("final_logit_softcapping"), Value::F32(o.final_softcap)),
        (k("attention.sliding_window"), Value::U32(swa_w as u32)),
        (k("attention.sliding_window_pattern"), Value::Array(ArrayValue::Bool(is_swa.clone()))),
        (k("attention.relative_length"), Value::U32(d_rel as u32)),
        (k("attention.relative_extent"), Value::U32(rel_ext as u32)),
        (k("attention.qk_clip"), Value::F32(6.0)),
        (k("attention.relative_clip"), Value::F32(3.0)),
        (k("attention.log_scale_floor"), Value::U32(3)),
        (k("attention.log_scale_alpha"), Value::F32(0.25)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("inkling2".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tok_strs))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(tok_types))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
        ("tokenizer.ggml.eos_token_id".into(), Value::U32(49)),
        ("tokenizer.ggml.add_bos_token".into(), Value::Bool(false)),
    ];
    if arch == "inkling2_loop" {
        md.extend([
            (k("loop.start"), Value::U32(2)),
            (k("loop.end"), Value::U32(4)),
            (k("loop.count"), Value::U32(o.loop_passes)),
            (k("loop.gate_rank"), Value::U32(4)),
        ]);
        if o.varying {
            md.push((k("loop.varying"), Value::Bool(true)));
        }
    }

    let w_ty = if o.quant_q8 {
        GgmlType::Q8_0
    } else if o.weight_bf16 {
        GgmlType::BF16
    } else {
        GgmlType::F32
    };
    let f_ty = if o.weight_bf16 { GgmlType::BF16 } else { GgmlType::F32 };

    let mut entries: Vec<(TensorSpec, Vec<u8>)> = Vec::new();
    let mut seed = 100u64;
    let mut add = |name: String, ty: GgmlType, dims: Vec<usize>, scale: f32| {
        seed += 1;
        let n_el: usize = dims.iter().product();
        let vals = if name.ends_with("norm.weight") {
            synth_vals(n_el, seed, 0.2).into_iter().map(|v| 1.0 + v).collect()
        } else if scale == 0.0 {
            vec![0.0f32; n_el]
        } else {
            synth_vals(n_el, seed, scale)
        };
        let bytes = encode_tensor_bytes(&vals, ty);
        entries.push((TensorSpec { name, ty, dims }, bytes));
    };

    add("token_embd.weight".into(), w_ty, vec![d, v_pad], 0.5);
    add("token_embd_norm.weight".into(), GgmlType::F32, vec![d], 1.0);
    add("output_norm.weight".into(), GgmlType::F32, vec![d], 1.0);
    add("output_res_query.weight".into(), GgmlType::F32, vec![d], 0.6);
    add("output.weight".into(), w_ty, vec![d, v_pad], 0.4);

    for (i, &swa) in is_swa.iter().enumerate() {
        let p = |s: &str| format!("blk.{i}.{s}");
        let ext = if swa { swa_w } else { rel_ext };
        add(p("attn_q.weight"), w_ty, vec![d, h * hd], 0.4);
        add(p("attn_k.weight"), w_ty, vec![d, hkv * hd], 0.4);
        add(p("attn_v.weight"), w_ty, vec![d, hkv * hd], 0.4);
        add(p("attn_output.weight"), f_ty, vec![h * hd, d], 0.4);
        add(p("attn_gate.weight"), w_ty, vec![d, h * hd], 0.5);
        add(p("attn_rel.weight"), w_ty, vec![d, h * d_rel], 0.5);
        add(p("attn_sink_proj.weight"), w_ty, vec![d, h], 0.7 * o.sink_scale);
        add(p("attn_q_clip.weight"), GgmlType::F32, vec![hd, h], 1.2);
        add(p("attn_rel_clip.weight"), GgmlType::F32, vec![d_rel, h], 1.2);
        add(p("attn_rel_bias.weight"), GgmlType::F32, vec![d_rel, ext], 0.9 * o.rel_bias_scale);
        add(p("attn_k_conv.weight"), GgmlType::F32, vec![k_conv, hkv * hd], 0.35);
        add(p("attn_v_conv.weight"), GgmlType::F32, vec![k_conv, hkv * hd], 0.35);
        add(p("attn_post_conv.weight"), GgmlType::F32, vec![k_conv, d], 0.35);
        add(p("ffn_post_conv.weight"), GgmlType::F32, vec![k_conv, d], 0.35);
        if swa {
            add(p("attn_norm.weight"), GgmlType::F32, vec![d], 1.0);
        } else {
            add(p("attn_q_inp_norm.weight"), GgmlType::F32, vec![d], 1.0);
            add(p("attn_k_inp_norm.weight"), GgmlType::F32, vec![d], 1.0);
            add(p("attn_v_inp_norm.weight"), GgmlType::F32, vec![d], 1.0);
            add(p("attn_k_conv_proj.weight"), w_ty, vec![d, k_conv * hkv], 0.5 * o.dyn_conv_scale);
            add(p("attn_v_conv_proj.weight"), w_ty, vec![d, k_conv * hkv], 0.5 * o.dyn_conv_scale);
        }
        if i > 0 {
            let dims = if swa { vec![d] } else { vec![d, 3] };
            add(p("attn_res_query.weight"), GgmlType::F32, dims, 0.6);
        }
        add(p("ffn_res_query.weight"), GgmlType::F32, vec![d], 0.6);
        add(p("ffn_norm.weight"), GgmlType::F32, vec![d], 1.0);
        add(p("ffn_gate_inp.weight"), GgmlType::F32, vec![d, n_exp], 0.8);
        add(p("exp_probs_b.bias"), GgmlType::F32, vec![n_exp], 0.15);
        add(p("ffn_gate_up_exps.weight"), w_ty, vec![d, 2 * im, n_exp], 0.45);
        add(p("ffn_down_exps.weight"), w_ty, vec![im, d, n_exp], 0.45);
    }

    if arch == "inkling2_loop" {
        let rank = 4usize;
        for ip in 2..4 {
            let p = |s: &str| format!("blk.{ip}.{s}");
            add(p("loop_msg_query.weight"), GgmlType::F32, vec![d, 4], 0.7);
            for nm in ["q", "k", "v", "ffn"] {
                add(p(&format!("loop_{nm}_ctrl_down.weight")), f_ty, vec![2 * d, rank], 0.5);
                let g_scale = if o.zero_ctrl_gain { 0.0 } else { 0.8 };
                add(p(&format!("loop_{nm}_ctrl_gain.weight")), f_ty, vec![rank, d], g_scale);
                add(p(&format!("loop_{nm}_ctrl_forget.weight")), f_ty, vec![rank, d], 0.5);
            }
        }
    }

    if let Some((ename, ety, edims)) = &o.extra_tensor {
        add((*ename).to_string(), *ety, edims.clone(), 0.2);
    }

    let specs: Vec<TensorSpec> = entries.iter().map(|(s, _)| s.clone()).collect();
    let file = std::fs::File::create(path).unwrap();
    let mut w = GgufWriter::new(file, &md, specs).unwrap();
    for (_, bytes) in &entries {
        w.write_tensor(bytes).unwrap();
    }
    w.finish().unwrap();
}

mod adapters;
mod loop_and_refusals;
mod primitives;
