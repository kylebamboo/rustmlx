//! Synthetic Qwen3.5 (`qwen35`) GGUF files, converted as the GGUF reference's converter does (A_log ->
//! -exp, conv squeezed, norms + 1, value heads tiled), == the Hugging Face checkpoint loaded
//! from safetensors: logits bit for bit on GPU and CPU.

use super::*;
use crate::synth::*;
use reference::math::exp_f32;
use rustmlx::gguf::{GgmlType, Gguf, Value};

const D: usize = 64;
const I: usize = 64;
pub(crate) const HK: usize = 2;
pub(crate) const HV: usize = 6; // 3 value heads per key head: the tiled order is not its own inverse
const DK: usize = 32;
const DV: usize = 32;
const KC: usize = 4;
const C: usize = 2 * HK * DK + HV * DV;
const LAYERS: usize = 4; // linear, linear, linear, full (full_attention_interval 4)

/// A Qwen3.5 checkpoint (bf16 matrices and norms, f32 `A_log` and gated-norm weight, as the
/// published ones), tied embeddings.
pub(crate) fn hybrid_synth(seed: u64) -> Synth {
    hybrid_synth_hd(seed, HD)
}

/// [`hybrid_synth`] with attention head size `hd`.
pub(crate) fn hybrid_synth_hd(seed: u64, hd: usize) -> Synth {
    let (dt, sc) = (Dtype::BF16, 1.0 / (D as f32).sqrt());
    let mut s = Synth::new(seed);
    s.add("model.embed_tokens.weight", &[V, D], 1.0, 0.0, dt);
    for i in 0..LAYERS {
        let p = format!("model.layers.{i}");
        if i % 4 != 3 {
            let l = format!("{p}.linear_attn");
            s.add(&format!("{l}.in_proj_qkv.weight"), &[C, D], sc, 0.0, dt);
            s.add(&format!("{l}.in_proj_z.weight"), &[HV * DV, D], sc, 0.0, dt);
            s.add(&format!("{l}.in_proj_b.weight"), &[HV, D], sc, 0.0, dt);
            s.add(&format!("{l}.in_proj_a.weight"), &[HV, D], sc, 0.0, dt);
            s.add(&format!("{l}.conv1d.weight"), &[C, 1, KC], 0.5, 0.0, dt);
            s.add(&format!("{l}.dt_bias"), &[HV], 0.5, 0.0, dt);
            s.add(&format!("{l}.A_log"), &[HV], 1.0, 0.0, Dtype::F32);
            s.add(&format!("{l}.norm.weight"), &[DV], 0.3, 1.0, Dtype::F32);
            s.add(&format!("{l}.out_proj.weight"), &[D, HV * DV], 1.0 / ((HV * DV) as f32).sqrt(), 0.0, dt);
        } else {
            s.add(&format!("{p}.self_attn.q_proj.weight"), &[H * hd * 2, D], sc, 0.0, dt);
            s.add(&format!("{p}.self_attn.k_proj.weight"), &[HKV * hd, D], sc, 0.0, dt);
            s.add(&format!("{p}.self_attn.v_proj.weight"), &[HKV * hd, D], sc, 0.0, dt);
            s.add(&format!("{p}.self_attn.o_proj.weight"), &[D, H * hd], 1.0 / ((H * hd) as f32).sqrt(), 0.0, dt);
            s.add(&format!("{p}.self_attn.q_norm.weight"), &[hd], 0.3, 0.0, dt);
            s.add(&format!("{p}.self_attn.k_norm.weight"), &[hd], 0.3, 0.0, dt);
        }
        s.add(&format!("{p}.mlp.gate_proj.weight"), &[I, D], sc, 0.0, dt);
        s.add(&format!("{p}.mlp.up_proj.weight"), &[I, D], sc, 0.0, dt);
        s.add(&format!("{p}.mlp.down_proj.weight"), &[D, I], 1.0 / (I as f32).sqrt(), 0.0, dt);
        s.add(&format!("{p}.input_layernorm.weight"), &[D], 0.3, 0.0, dt);
        s.add(&format!("{p}.post_attention_layernorm.weight"), &[D], 0.3, 0.0, dt);
    }
    s.add("model.norm.weight", &[D], 0.3, 0.0, dt);
    s
}

pub(crate) fn hybrid_config() -> String {
    hybrid_config_hd(HD, 0.5)
}

/// [`hybrid_config`] with head size `hd` and partial rotary factor `factor`.
pub(crate) fn hybrid_config_hd(hd: usize, factor: f64) -> String {
    format!(
        r#"{{"model_type":"qwen3_5_text","hidden_size":{D},"num_hidden_layers":{LAYERS},"num_attention_heads":{H},
        "num_key_value_heads":{HKV},"head_dim":{hd},"intermediate_size":{I},"vocab_size":{V},"rms_norm_eps":1e-06,
        "attn_output_gate":true,"full_attention_interval":4,
        "layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],
        "linear_conv_kernel_dim":{KC},"linear_key_head_dim":{DK},"linear_num_key_heads":{HK},"linear_num_value_heads":{HV},
        "linear_value_head_dim":{DV},"tie_word_embeddings":true,
        "rope_parameters":{{"rope_type":"default","rope_theta":10000000.0,"partial_rotary_factor":{factor}}}}}"#
    )
}

/// Tiled value-head order along `axis` (0 rows, 1 columns) from `start`, heads of `hd`:
/// stored head `r * HK + g` = Hugging Face head `g * (HV / HK) + r` (the GGUF reference's
/// `_reorder_v_heads`).
fn tile(v: &[f32], shape: &[usize], axis: usize, start: usize, hd: usize) -> Vec<f32> {
    let (rows, cols) = (shape[0], v.len() / shape[0]);
    let rr = HV / HK;
    let src = |i: usize| if i < start { i } else { let (h, o) = ((i - start) / hd, (i - start) % hd); start + ((h % HK) * rr + h / HK) * hd + o };
    let mut out = vec![0.0; v.len()];
    for a in 0..rows {
        for b in 0..cols {
            out[a * cols + b] = if axis == 0 { v[src(a) * cols + b] } else { v[a * cols + src(b)] };
        }
    }
    out
}

/// The GGUF conversion of the GGUF reference's `Qwen3_5TextModel` (every value f32 first): norms other
/// than the gated one + 1, `ssm_a = -exp(A_log)` (here with the owned exp, as our safetensors
/// path computes it), conv squeezed to [C, K] (F32), 1-D tensors F32, value heads tiled;
/// matrices in `mat`.
/// `stacked`: the layout of GGUF reference 1579b02's converter: `attn_qkv_gate` = [qkv | z] and
/// `ssm_beta_alpha` = [b | a] stacked by rows, `attention.recurrent_layers`, and an MTP block
/// appended (`nextn_predict_layers` 1, block_count + 1).
pub(crate) fn hybrid_to_gguf_layout(s: &Synth, mat: GgmlType, rope_dims: Option<usize>, stacked: bool, tag: &str) -> TmpPath {
    hybrid_to_gguf_with(s, mat, &[], rope_dims, stacked, tag)
}

/// As [`hybrid_to_gguf_layout`], with per-tensor type overrides (GGUF name -> type), as
/// the GGUF reference's per-tensor quantisation overrides and dynamic quants produce.
pub(crate) fn hybrid_to_gguf_with(s: &Synth, mat: GgmlType, over: &[(&str, GgmlType)], rope_dims: Option<usize>, stacked: bool, tag: &str) -> TmpPath {
    let a = "qwen35";
    let mut md = base_md(a, LAYERS + usize::from(stacked), D, I);
    // the attention head size of the checkpoint (its q_norm)
    if let Some(t) = s.ts.iter().find(|t| t.name.ends_with("self_attn.q_norm.weight")) {
        md.retain(|(k, _)| !k.ends_with("attention.key_length") && !k.ends_with("attention.value_length"));
        md.push((format!("{a}.attention.key_length"), u(t.shape[0])));
        md.push((format!("{a}.attention.value_length"), u(t.shape[0])));
    }
    if stacked {
        md.push((format!("{a}.nextn_predict_layers"), u(1)));
        let rec = (0..=LAYERS).map(|i| i < LAYERS && i % 4 != 3).collect();
        md.push((format!("{a}.attention.recurrent_layers"), Value::Array(rustmlx::gguf::ArrayValue::Bool(rec))));
    }
    for (k, v) in [("ssm.conv_kernel", KC), ("ssm.state_size", DK), ("ssm.group_count", HK), ("ssm.time_step_rank", HV), ("ssm.inner_size", HV * DV), ("full_attention_interval", 4)] {
        md.push((format!("{a}.{k}"), u(v)));
    }
    md.retain(|(k, _)| k != "qwen35.rope.freq_base");
    md.push((format!("{a}.rope.freq_base"), Value::F32(1e7)));
    if let Some(rd) = rope_dims {
        md.push((format!("{a}.rope.dimension_count"), u(rd)));
    }
    let mut ts: Vec<(String, Vec<f32>, Vec<usize>, GgmlType)> = vec![];
    for t in &s.ts {
        let g = gguf_name(&t.name, "post_attention_norm");
        let (mut v, mut shape) = (t.v.clone(), t.shape.clone());
        if t.name.ends_with("norm.weight") && !t.name.ends_with("linear_attn.norm.weight") {
            v = v.iter().map(|&x| reference::ops::add(x, 1.0)).collect();
        }
        if t.name.ends_with("A_log") {
            v = v.iter().map(|&x| -exp_f32(x)).collect();
        }
        if t.name.ends_with("conv1d.weight") {
            shape = vec![C, KC];
        }
        let part = g.split('.').nth(2).filter(|_| g.starts_with("blk.")).unwrap_or("");
        v = match part {
            "attn_qkv" | "ssm_conv1d" => tile(&v, &shape, 0, 2 * HK * DK, DV),
            "attn_gate" => tile(&v, &shape, 0, 0, DV),
            "ssm_beta" | "ssm_alpha" => tile(&v, &shape, 0, 0, 1),
            "ssm_a" | "ssm_dt" => tile(&v, &[shape[0], 1], 0, 0, 1),
            "ssm_out" => tile(&v, &shape, 1, 0, DV),
            _ => v,
        };
        let ty = if shape.len() == 1 || part == "ssm_conv1d" || g.ends_with("_norm.weight") { GgmlType::F32 } else if g == "token_embd.weight" { GgmlType::BF16 } else { over.iter().find(|o| o.0 == g).map_or(mat, |o| o.1) };
        ts.push((g, v, shape, ty));
    }
    if stacked {
        for (x, y, z) in [("attn_qkv", "attn_gate", "attn_qkv_gate"), ("ssm_beta", "ssm_alpha", "ssm_beta_alpha")] {
            for i in 0..LAYERS {
                let find = |n: &str| ts.iter().position(|t| t.0 == format!("blk.{i}.{n}.weight"));
                let (Some(p), Some(q)) = (find(x), find(y)) else { continue };
                let second = ts.remove(q);
                let first = &mut ts[if q < p { p - 1 } else { p }];
                first.0 = format!("blk.{i}.{z}.weight");
                first.1.extend(second.1);
                first.2[0] += second.2[0];
            }
        }
        // the MTP block (skipped by the loader)
        ts.push((format!("blk.{LAYERS}.attn_norm.weight"), vec![1.0; D], vec![D], GgmlType::F32));
        ts.push((format!("blk.{LAYERS}.nextn.eh_proj.weight"), vec![0.5; D * 2 * D], vec![D, 2 * D], GgmlType::BF16));
    }
    write_gguf(&md, ts.iter().map(|(g, v, sh, ty)| gt(g, v, sh, *ty)).collect(), tag)
}

/// The older (GGUF reference 312cf03) layout: one tensor per projection.
pub(crate) fn hybrid_to_gguf(s: &Synth, mat: GgmlType, rope_dims: Option<usize>, tag: &str) -> TmpPath {
    hybrid_to_gguf_layout(s, mat, rope_dims, false, tag)
}

/// BF16 file == the safetensors checkpoint, bit for bit, GPU and CPU, through prefill and
/// cached decode (the recurrent states and the gated attention).
#[test]
fn qwen35_bf16_gguf_equals_safetensors() {
    for stacked in [false, true] {
        bf16_equals(stacked);
    }
}

fn bf16_equals(stacked: bool) {
    let s = hybrid_synth(0x35);
    let tag = format!("q35-{stacked}");
    let dir = s.save_dir(&hybrid_config(), &tag);
    let path = hybrid_to_gguf_layout(&s, GgmlType::BF16, Some(HD / 2), stacked, &tag);
    let toks = tokens(17, 8);
    let st_model = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let st = logits(&st_model, &toks);
    for dev in [Device::Gpu, Device::Cpu] {
        let g = Gguf::open(&path, dev).unwrap();
        let mc = g.model_config().unwrap();
        let (h, sh) = (mc.config.hybrid.clone().unwrap(), st_model.config.hybrid.clone().unwrap());
        assert_eq!((&h.layer_types, &h.linear, h.rotary_dim, h.attn_output_gate), (&sh.layer_types, &sh.linear, sh.rotary_dim, sh.attn_output_gate));
        assert!(!h.zero_centred_norms, "GGUF stores the norms as applied (w + 1)");
        let m = g.load_model().unwrap();
        assert_eq!(logits(&m, &toks), st, "{dev:?}: GGUF != safetensors");
        let mut cache = m.new_cache();
        m.forward(&toks[..16], &mut cache, false).unwrap();
        assert_eq!(m.forward(&toks[16..], &mut cache, false).unwrap().to_bits().unwrap(), st[16 * V..], "{dev:?}: decode");
    }
    std::fs::remove_dir_all(&dir).ok();
    std::fs::remove_file(&path).ok();
}

/// Without `rope.dimension_count`, the rotary dims come from qwen35's default factor (0.25).
#[test]
fn qwen35_rotary_dims_default_to_the_architecture_factor() {
    let s = hybrid_synth(0x36);
    let path = hybrid_to_gguf(&s, GgmlType::BF16, None, "q35-rd");
    let mc = Gguf::open(&path, Device::Cpu).unwrap().model_config().unwrap();
    assert_eq!(mc.config.hybrid.unwrap().rotary_dim, HD / 4);
    std::fs::remove_file(&path).ok();
}

/// Q8_0 matrices: GPU == CPU; the block-quantised `ssm_out` keeps the file's column order (its
/// input heads are tiled instead), so the logits are close to, not equal to, the bf16
/// checkpoint's (quantisation error only: an un-tiled input would be wrong by far more).
#[test]
fn qwen35_q8_0_gguf_gpu_equals_cpu_and_tracks_the_checkpoint() {
    for stacked in [false, true] {
        q8_tracks(stacked);
    }
}

fn q8_tracks(stacked: bool) {
    let s = hybrid_synth(0x37);
    let tag = format!("q35q-{stacked}");
    let dir = s.save_dir(&hybrid_config(), &tag);
    let path = hybrid_to_gguf_layout(&s, GgmlType::Q8_0, Some(HD / 2), stacked, &tag);
    let toks = tokens(19, 9);
    let sm = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let st = sm.forward(&toks, &mut sm.new_cache(), false).unwrap().astype(Dtype::F32).to_vec().unwrap();
    let mut out = vec![];
    for dev in [Device::Gpu, Device::Cpu] {
        let m = Gguf::open(&path, dev).unwrap().load_model().unwrap();
        out.push(logits(&m, &toks));
    }
    assert_eq!(out[0], out[1], "GPU != CPU");
    let q: Vec<f32> = out[0].iter().map(|&b| Dtype::BF16.load(b)).collect();
    let err = q.iter().zip(&st).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let scale = st.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
    assert!(err < 0.05 * scale, "Q8_0 logits off by {err} (max |logit| {scale})");
    std::fs::remove_dir_all(&dir).ok();
    std::fs::remove_file(&path).ok();
}

/// A file mixing a block-quantised `ssm_out` (layer 0: its input heads are tiled) and a BF16
/// one (layer 1: its columns are un-tiled at load, so its input must not be tiled), Hv = 3 Hk.
/// Expected: the safetensors model with only layer 0's `out_proj` replaced by the file's Q8_0
/// weight (tiled column order) and `out_tiled` set on layer 0 alone, bit for bit.
#[test]
fn qwen35_mixed_quantised_and_float_ssm_out() {
    let s = hybrid_synth(0x38);
    let dir = s.save_dir(&hybrid_config(), "q35mix");
    let path = hybrid_to_gguf_with(&s, GgmlType::BF16, &[("blk.0.ssm_out.weight", GgmlType::Q8_0)], Some(HD / 2), false, "q35mix");
    let toks = tokens(15, 10);
    let gc = Gguf::open(&path, Device::Cpu).unwrap();
    let raw = gc.raw_bytes("blk.0.ssm_out.weight").unwrap();
    for dev in [Device::Gpu, Device::Cpu] {
        let mut want = LlamaModel::load(&dir, dev).unwrap();
        let rustmlx::nn::Mixer::Linear(g0) = &mut want.layers[0].mixer else { panic!("layer 0 is linear") };
        g0.out = rustmlx::nn::Linear::Gguf { w: GgufWeight::from_blocks(&raw, GgufFormat::Q8_0, &[D, HV * DV], dev).unwrap(), bias: None };
        g0.out_tiled = Some(HK);
        let m = Gguf::open(&path, dev).unwrap().load_model().unwrap();
        let tiled: Vec<Option<usize>> = m.layers.iter().filter_map(|l| if let rustmlx::nn::Mixer::Linear(g) = &l.mixer { Some(g.out_tiled) } else { None }).collect();
        assert_eq!(tiled, [Some(HK), None, None], "{dev:?}: out_tiled per layer");
        assert_eq!(logits(&m, &toks), logits(&want, &toks), "{dev:?}: mixed ssm_out file");
    }
    std::fs::remove_dir_all(&dir).ok();
    std::fs::remove_file(&path).ok();
}

/// `rope.dimension_count` is used as stored when even and in 2..=head_dim, including values
/// whose factor rd / head_dim does not round-trip (hd 112 / rd 58, hd 120 / rd 62); odd or out
/// of range values are refused.
#[test]
fn qwen35_rope_dimension_count_is_used_as_stored() {
    let s = hybrid_synth(0x39);
    let base = hybrid_to_gguf(&s, GgmlType::BF16, Some(HD / 2), "q35rd");
    for (hd, rd, ok) in [(112usize, 58usize, true), (120, 62, true), (HD, HD, true), (HD, 2, true), (HD, 15, false), (HD, HD + 2, false), (HD, 0, false)] {
        let p = crate::errors::rewrite(&base, &format!("q35rd-{hd}-{rd}"), |m| {
            crate::errors::set(m, "qwen35.rope.dimension_count", Some(Value::U32(rd as u32)));
            crate::errors::set(m, "qwen35.attention.key_length", Some(Value::U32(hd as u32)));
            crate::errors::set(m, "qwen35.attention.value_length", Some(Value::U32(hd as u32)));
        }, |_| {});
        let mc = Gguf::open(&p, Device::Cpu).unwrap().model_config();
        std::fs::remove_file(&p).ok();
        match (ok, mc) {
            (true, Ok(mc)) => assert_eq!((mc.config.head_dim, mc.config.hybrid.unwrap().rotary_dim), (hd, rd)),
            (false, Err(_)) => {}
            (ok, r) => panic!("hd {hd} rd {rd}: expected ok = {ok}, got {:?}", r.map(|m| m.config.hybrid.map(|h| h.rotary_dim))),
        }
    }
    std::fs::remove_file(&base).ok();
}

/// A forward at a rotary size whose half is odd (rd / 2 = 27 and 29 with head size 112), so the
/// RoPE tables and the fused RoPE path run at that size: the GGUF model (rd used as stored)
/// GPU == CPU == the safetensors model with the same rotary dims. hd 112 / rd 58 cannot be
/// written as a config factor (58 / 112 * 112 != 58 in f64): that reference loads with
/// 54 / 112 (exact) and takes rd 58 in its config.
#[test]
fn qwen35_odd_half_rotary_forward_equals_safetensors() {
    let hd = 112;
    let s = hybrid_synth_hd(0x3a, hd);
    let dir = s.save_dir(&hybrid_config_hd(hd, 54.0 / 112.0), "q35odd");
    let toks = tokens(13, 11);
    for rd in [54usize, 58] {
        let path = hybrid_to_gguf(&s, GgmlType::BF16, Some(rd), &format!("q35odd-{rd}"));
        let mut want = LlamaModel::load(&dir, Device::Gpu).unwrap();
        assert_eq!(want.config.hybrid.as_ref().unwrap().rotary_dim, 54);
        want.config.hybrid.as_mut().unwrap().rotary_dim = rd;
        let st = logits(&want, &toks);
        for dev in [Device::Gpu, Device::Cpu] {
            let m = Gguf::open(&path, dev).unwrap().load_model().unwrap();
            assert_eq!((m.config.head_dim, m.config.hybrid.as_ref().unwrap().rotary_dim), (hd, rd));
            assert_eq!(logits(&m, &toks), st, "rd {rd} {dev:?}: GGUF != safetensors");
        }
        if rd == 58 {
            want.config.hybrid.as_mut().unwrap().rotary_dim = 54;
            assert_ne!(logits(&want, &toks), st, "the rotary size must matter");
        }
        std::fs::remove_file(&path).ok();
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// `qwen35moe` 2-shard split GGUF (Gated DeltaNet + gated partial-RoPE attention + `SparseMoe`
/// with shared expert and sigmoid `ffn_gate_inp_shexp` + `Q8_0` packed experts):
/// - single-file GGUF == 2-shard split GGUF (`*-00001-of-00002.gguf` + `*-00002-of-00002.gguf`),
///   GPU == CPU bit-exact on forward and cached decode;
/// - reuses `SparseMoe` + packed 3-D expert LoRA (`LoraConfig::all_linear()`: attention +
///   linear-attention + `switch_mlp.{gate,up,down}_proj` over `GatherGgufMatmulT`), bit-exact
///   GPU == CPU == rerun and PEFT save/load round-trip.
#[test]
fn qwen35moe_split_gguf_inference_and_expert_qlora_gpu_eq_cpu() {
    use rustmlx::gguf_write::{GgufWriter, TensorSpec};
    use rustmlx::lora::{self, LoraAdapter, LoraConfig, LoraTrainer};

    const E: usize = 4;
    const TOPK: usize = 2;
    const SI: usize = 64;
    let (dt, sc) = (Dtype::BF16, 1.0 / (D as f32).sqrt());
    let mut s = Synth::new(0x3b);
    s.add("model.embed_tokens.weight", &[V, D], 1.0, 0.0, dt);
    for i in 0..LAYERS {
        let p = format!("model.layers.{i}");
        if i % 4 != 3 {
            let l = format!("{p}.linear_attn");
            s.add(&format!("{l}.in_proj_qkv.weight"), &[C, D], sc, 0.0, dt);
            s.add(&format!("{l}.in_proj_z.weight"), &[HV * DV, D], sc, 0.0, dt);
            s.add(&format!("{l}.in_proj_b.weight"), &[HV, D], sc, 0.0, dt);
            s.add(&format!("{l}.in_proj_a.weight"), &[HV, D], sc, 0.0, dt);
            s.add(&format!("{l}.conv1d.weight"), &[C, 1, KC], 0.5, 0.0, dt);
            s.add(&format!("{l}.dt_bias"), &[HV], 0.5, 0.0, dt);
            s.add(&format!("{l}.A_log"), &[HV], 1.0, 0.0, Dtype::F32);
            s.add(&format!("{l}.norm.weight"), &[DV], 0.3, 1.0, Dtype::F32);
            s.add(&format!("{l}.out_proj.weight"), &[D, HV * DV], 1.0 / ((HV * DV) as f32).sqrt(), 0.0, dt);
        } else {
            s.add(&format!("{p}.self_attn.q_proj.weight"), &[H * HD * 2, D], sc, 0.0, dt);
            s.add(&format!("{p}.self_attn.k_proj.weight"), &[HKV * HD, D], sc, 0.0, dt);
            s.add(&format!("{p}.self_attn.v_proj.weight"), &[HKV * HD, D], sc, 0.0, dt);
            s.add(&format!("{p}.self_attn.o_proj.weight"), &[D, H * HD], 1.0 / ((H * HD) as f32).sqrt(), 0.0, dt);
            s.add(&format!("{p}.self_attn.q_norm.weight"), &[HD], 0.3, 0.0, dt);
            s.add(&format!("{p}.self_attn.k_norm.weight"), &[HD], 0.3, 0.0, dt);
        }
        s.add(&format!("{p}.mlp.gate.weight"), &[E, D], 2.0 * sc, 0.0, dt);
        s.add(&format!("{p}.mlp.switch_mlp.gate_proj.weight"), &[E, I, D], sc, 0.0, dt);
        s.add(&format!("{p}.mlp.switch_mlp.up_proj.weight"), &[E, I, D], sc, 0.0, dt);
        s.add(&format!("{p}.mlp.switch_mlp.down_proj.weight"), &[E, D, I], 1.0 / (I as f32).sqrt(), 0.0, dt);
        s.add(&format!("{p}.mlp.shared_expert.gate_proj.weight"), &[SI, D], sc, 0.0, dt);
        s.add(&format!("{p}.mlp.shared_expert.up_proj.weight"), &[SI, D], sc, 0.0, dt);
        s.add(&format!("{p}.mlp.shared_expert.down_proj.weight"), &[D, SI], 1.0 / (SI as f32).sqrt(), 0.0, dt);
        s.add(&format!("{p}.mlp.shared_expert_gate.weight"), &[D], sc, 0.0, dt);
        s.add(&format!("{p}.input_layernorm.weight"), &[D], 0.3, 0.0, dt);
        s.add(&format!("{p}.post_attention_layernorm.weight"), &[D], 0.3, 0.0, dt);
    }
    s.add("model.norm.weight", &[D], 0.3, 0.0, dt);

    let a = "qwen35moe";
    let mut md = base_md(a, LAYERS, D, I);
    md.retain(|(k, _)| k != "qwen35moe.feed_forward_length" && k != "qwen35moe.rope.freq_base");
    md.push((format!("{a}.rope.freq_base"), Value::F32(1e7)));
    md.push((format!("{a}.rope.dimension_count"), u(HD / 2)));
    for (k, v) in [
        ("ssm.conv_kernel", KC),
        ("ssm.state_size", DK),
        ("ssm.group_count", HK),
        ("ssm.time_step_rank", HV),
        ("ssm.inner_size", HV * DV),
        ("full_attention_interval", 4),
        ("expert_count", E),
        ("expert_used_count", TOPK),
        ("expert_feed_forward_length", I),
        ("expert_shared_feed_forward_length", SI),
    ] {
        md.push((format!("{a}.{k}"), u(v)));
    }
    let mut gts: Vec<GTensor> = vec![];
    for t in &s.ts {
        let g = gguf_name(&t.name, "post_attention_norm");
        let (mut v, mut shape) = (t.v.clone(), t.shape.clone());
        if t.name.ends_with("norm.weight") && !t.name.ends_with("linear_attn.norm.weight") {
            v = v.iter().map(|&x| reference::ops::add(x, 1.0)).collect();
        }
        if t.name.ends_with("A_log") {
            v = v.iter().map(|&x| -exp_f32(x)).collect();
        }
        if t.name.ends_with("conv1d.weight") {
            shape = vec![C, KC];
        }
        let part = g.split('.').nth(2).filter(|_| g.starts_with("blk.")).unwrap_or("");
        v = match part {
            "attn_qkv" | "ssm_conv1d" => tile(&v, &shape, 0, 2 * HK * DK, DV),
            "attn_gate" => tile(&v, &shape, 0, 0, DV),
            "ssm_beta" | "ssm_alpha" => tile(&v, &shape, 0, 0, 1),
            "ssm_a" | "ssm_dt" => tile(&v, &[shape[0], 1], 0, 0, 1),
            "ssm_out" => tile(&v, &shape, 1, 0, DV),
            _ => v,
        };
        let ty = if shape.len() == 1 || part == "ssm_conv1d" || g.ends_with("_norm.weight") || g.contains("ffn_gate_inp") {
            GgmlType::F32
        } else {
            GgmlType::Q8_0
        };
        gts.push(gt(&g, &v, &shape, ty));
    }

    let dir = TmpPath::dir("rustmlx-q35moe", "split");
    let write_at = |path: &std::path::Path, m: &[(String, Value)], slice: &[GTensor]| {
        let specs = slice.iter().map(|t| TensorSpec { name: t.name.clone(), ty: t.ty, dims: t.dims.clone() }).collect();
        let f = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
        let mut w = GgufWriter::new(f, m, specs).unwrap();
        for t in slice {
            w.write_tensor(&t.data).unwrap();
        }
        w.finish().unwrap();
    };
    let single = dir.join("single.gguf");
    write_at(&single, &md, &gts);

    let mid = gts.len() / 2;
    let mut md1 = md.clone();
    md1.extend([("split.no".into(), u(0)), ("split.count".into(), u(2)), ("split.tensors.count".into(), u(gts.len()))]);
    let md2 = vec![("split.no".into(), u(1)), ("split.count".into(), u(2)), ("split.tensors.count".into(), u(gts.len()))];
    let shard1 = dir.join("q35moe-00001-of-00002.gguf");
    let shard2 = dir.join("q35moe-00002-of-00002.gguf");
    write_at(&shard1, &md1, &gts[..mid]);
    write_at(&shard2, &md2, &gts[mid..]);

    let toks = tokens(9, 41);
    let m_single = Gguf::open(&single, Device::Gpu).unwrap().load_model().unwrap();
    let base_logits = logits(&m_single, &toks);

    // 1. Split 2-shard load == single-file load, GPU == CPU, cached decode == prefill
    for dev in [Device::Gpu, Device::Cpu] {
        let g = Gguf::open(&shard1, dev).unwrap();
        assert_eq!((g.shard_count(), g.tensors().len()), (2, gts.len()));
        assert_eq!(g.released_bytes(), 0);
        let mut m = g.load_model().unwrap();
        // every block-quantised tensor's file pages, in both shards, are released once repacked
        let quantised: usize = g.tensors().iter().filter(|t| t.ty.dtype().is_none()).map(|t| t.nbytes).sum();
        assert!(quantised > 0);
        assert_eq!(g.released_bytes(), quantised, "{dev:?}: quantised bytes released across shards");
        assert!(m.config.moe.as_ref().unwrap().norm_topk_prob);
        assert_eq!(logits(&m, &toks), base_logits, "{dev:?}: split qwen35moe != single");
        let mut cache = m.new_cache();
        let mut rows = m.forward(&toks[..4], &mut cache, false).unwrap().to_bits().unwrap();
        for &tok in &toks[4..] {
            rows.extend(m.forward(&[tok], &mut cache, false).unwrap().to_bits().unwrap());
        }
        assert_eq!(rows, base_logits, "{dev:?}: qwen35moe cached decode != prefill");

        // B = 0 identity with all-linear (attention + linear-attention + packed 3-D MoE experts)
        let mut lcfg = LoraConfig::all_linear();
        lcfg.r = 4;
        lcfg.alpha = 8.0;
        lcfg.seed = 17;
        m.adapter = Some(LoraAdapter::new(&m, lcfg).unwrap());
        assert!(m.adapter.as_ref().unwrap().has_moe_experts());
        assert_eq!(logits(&m, &toks), base_logits, "{dev:?}: qwen35moe B=0 changed logits");
    }

    // 2. QLoRA training with packed 3-D MoE experts + GatedDeltaNet: GPU == CPU == rerun
    let train_run = |dev: Device| {
        let mut m = Gguf::open(&shard1, dev).unwrap().load_model().unwrap();
        let mut lcfg = LoraConfig::all_linear();
        lcfg.r = 4;
        lcfg.alpha = 8.0;
        lcfg.seed = 17;
        m.adapter = Some(LoraAdapter::new(&m, lcfg).unwrap());
        let mask = lora::completion_mask(3, toks.len());
        let mut tr = LoraTrainer::new(&m, 1e-2, 0.0).unwrap();
        let (mut ls, mut ns) = (vec![], vec![]);
        for _ in 0..4 {
            let st = tr.step(&mut m, &toks, &mask).unwrap();
            ls.push(st.loss.to_bits());
            ns.push(st.grad_norm.to_bits());
        }
        let ps: Vec<Vec<u32>> = m.adapter.as_ref().unwrap().params().iter().map(|p| p.to_bits().unwrap()).collect();
        (m, ls, ns, ps)
    };
    let (mg, lg, ng, pg) = train_run(Device::Gpu);
    assert!(f32::from_bits(*lg.last().unwrap()) < f32::from_bits(lg[0]), "qwen35moe QLoRA loss did not drop");
    let (_, lg2, ng2, pg2) = train_run(Device::Gpu);
    assert_eq!((&lg, &ng, &pg), (&lg2, &ng2, &pg2), "qwen35moe GPU rerun differed");
    let (_, lc, nc, pc) = train_run(Device::Cpu);
    assert_eq!((&lg, &ng, &pg), (&lc, &nc, &pc), "qwen35moe GPU != CPU");

    let peft_dir = dir.join("peft");
    mg.adapter.as_ref().unwrap().save(&peft_dir).unwrap();
    let trained_logits = logits(&mg, &toks);
    let mut reloaded = Gguf::open(&shard1, Device::Gpu).unwrap().load_model().unwrap();
    LoraAdapter::load_into(&peft_dir, &mut reloaded).unwrap();
    assert_eq!(logits(&reloaded, &toks), trained_logits, "qwen35moe expert LoRA reload changed logits");

    std::fs::remove_dir_all(&dir).ok();
}
