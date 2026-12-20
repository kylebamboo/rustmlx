//! Synthetic `qwen3moe` / `qwen2moe` GGUF files == the same weights from a safetensors
//! directory (mlx-lm packed-expert layout), logits bit for bit on GPU and CPU.

use super::*;
use crate::synth::*;
use rustmlx::gguf::{GgmlType, Gguf, Value};

const E: usize = 8;
const TOPK: usize = 2;
const I: usize = 64;
const SI: usize = 96;

#[derive(Copy, Clone, PartialEq, Debug)]
pub(crate) enum MoeArch {
    Qwen3Moe,
    Qwen2Moe,
}

/// A 2-layer MoE checkpoint, hidden `d`, all layers sparse; Qwen2-MoE has q/k/v biases and a
/// shared expert, Qwen3-MoE q/k norms.
pub(crate) fn moe_synth(arch: MoeArch, d: usize, dt: Dtype, seed: u64) -> Synth {
    let mut s = Synth::new(seed);
    let sc = 1.0 / (d as f32).sqrt();
    s.add("model.embed_tokens.weight", &[V, d], 1.0, 0.0, dt);
    for i in 0..2 {
        let p = format!("model.layers.{i}");
        s.add(&format!("{p}.self_attn.q_proj.weight"), &[H * HD, d], sc, 0.0, dt);
        s.add(&format!("{p}.self_attn.k_proj.weight"), &[HKV * HD, d], sc, 0.0, dt);
        s.add(&format!("{p}.self_attn.v_proj.weight"), &[HKV * HD, d], sc, 0.0, dt);
        s.add(&format!("{p}.self_attn.o_proj.weight"), &[d, H * HD], 1.0 / ((H * HD) as f32).sqrt(), 0.0, dt);
        match arch {
            MoeArch::Qwen3Moe => {
                s.add(&format!("{p}.self_attn.q_norm.weight"), &[HD], 0.3, 1.0, dt);
                s.add(&format!("{p}.self_attn.k_norm.weight"), &[HD], 0.3, 1.0, dt);
            }
            MoeArch::Qwen2Moe => {
                for (n, o) in [("q", H * HD), ("k", HKV * HD), ("v", HKV * HD)] {
                    s.add(&format!("{p}.self_attn.{n}_proj.bias"), &[o], 0.1, 0.0, dt);
                }
            }
        }
        s.add(&format!("{p}.input_layernorm.weight"), &[d], 0.3, 1.0, dt);
        s.add(&format!("{p}.post_attention_layernorm.weight"), &[d], 0.3, 1.0, dt);
        s.add(&format!("{p}.mlp.gate.weight"), &[E, d], 2.0 * sc, 0.0, dt);
        s.add(&format!("{p}.mlp.switch_mlp.gate_proj.weight"), &[E, I, d], sc, 0.0, dt);
        s.add(&format!("{p}.mlp.switch_mlp.up_proj.weight"), &[E, I, d], sc, 0.0, dt);
        s.add(&format!("{p}.mlp.switch_mlp.down_proj.weight"), &[E, d, I], 1.0 / (I as f32).sqrt(), 0.0, dt);
        if arch == MoeArch::Qwen2Moe {
            s.add(&format!("{p}.mlp.shared_expert.gate_proj.weight"), &[SI, d], sc, 0.0, dt);
            s.add(&format!("{p}.mlp.shared_expert.up_proj.weight"), &[SI, d], sc, 0.0, dt);
            s.add(&format!("{p}.mlp.shared_expert.down_proj.weight"), &[d, SI], 1.0 / (SI as f32).sqrt(), 0.0, dt);
            s.add(&format!("{p}.mlp.shared_expert_gate.weight"), &[1, d], sc, 0.0, dt);
        }
    }
    s.add("model.norm.weight", &[d], 0.3, 1.0, dt);
    s.add("lm_head.weight", &[V, d], sc, 0.0, dt);
    s
}

pub(crate) fn moe_config(arch: MoeArch, d: usize, norm: bool) -> String {
    let (mt, extra) = match arch {
        MoeArch::Qwen3Moe => ("qwen3_moe", String::new()),
        MoeArch::Qwen2Moe => ("qwen2_moe", format!(r#","shared_expert_intermediate_size":{SI}"#)),
    };
    format!(
        r#"{{"model_type":"{mt}","hidden_size":{d},"num_hidden_layers":2,"num_attention_heads":{H},"num_key_value_heads":{HKV},
        "head_dim":{HD},"intermediate_size":128,"vocab_size":{V},"rms_norm_eps":1e-06,"rope_theta":1000000.0,
        "tie_word_embeddings":false,"num_experts":{E},"num_experts_per_tok":{TOPK},"moe_intermediate_size":{I},
        "norm_topk_prob":{norm}{extra}}}"#
    )
}

/// The GGUF reference's conversion: 1-D tensors, routers and the shared-expert gate F32; the matrices
/// in `mat` (BF16/F32), packed experts in `experts` (a float or block-quantised type).
pub(crate) fn moe_to_gguf(s: &Synth, arch: MoeArch, d: usize, mat: GgmlType, experts: GgmlType, extra_md: &[(&str, Value)], tag: &str) -> TmpPath {
    let name = match arch {
        MoeArch::Qwen3Moe => "qwen3moe",
        MoeArch::Qwen2Moe => "qwen2moe",
    };
    let mut md = base_md(name, 2, d, 128);
    md.push((format!("{name}.expert_count"), u(E)));
    md.push((format!("{name}.expert_used_count"), u(TOPK)));
    md.push((format!("{name}.expert_feed_forward_length"), u(I)));
    if arch == MoeArch::Qwen2Moe {
        md.push((format!("{name}.expert_shared_feed_forward_length"), u(SI)));
    }
    for (k, v) in extra_md {
        md.push((format!("{name}.{k}"), v.clone()));
    }
    let ts = s
        .ts
        .iter()
        .map(|t| {
            let g = gguf_name(&t.name, "ffn_norm");
            let ty = if t.shape.len() == 1 || g.contains("ffn_gate_inp") {
                GgmlType::F32
            } else if g.contains("_exps") {
                // K-quants need K % 256 == 0: down_proj (K = I = 64) then takes Q8_0
                if experts.block_size() == 256 && !t.shape.last().unwrap().is_multiple_of(256) { GgmlType::Q8_0 } else { experts }
            } else {
                mat
            };
            gt(&g, &t.v, &t.shape, ty)
        })
        .collect();
    write_gguf(&md, ts, tag)
}

fn check_equal(arch: MoeArch, dt: Dtype, mat: GgmlType, norm: bool, extra: &[(&str, Value)], tag: &str) {
    let d = 64;
    let s = moe_synth(arch, d, dt, 0x3e + tag.len() as u64);
    let dir = s.save_dir(&moe_config(arch, d, norm), tag);
    let path = moe_to_gguf(&s, arch, d, mat, mat, extra, tag);
    let toks = tokens(13, 5);
    let st = logits(&LlamaModel::load(&dir, Device::Gpu).unwrap(), &toks);
    for dev in [Device::Gpu, Device::Cpu] {
        let g = Gguf::open(&path, dev).unwrap();
        let mc = g.model_config().unwrap();
        let moe = mc.config.moe.clone().unwrap();
        assert_eq!((moe.num_experts, moe.num_experts_per_tok, moe.moe_intermediate_size, moe.norm_topk_prob), (E, TOPK, I, norm), "{tag}");
        let m = g.load_model().unwrap();
        assert_eq!(logits(&m, &toks), st, "{tag} {dev:?}: GGUF != safetensors");
    }
    std::fs::remove_dir_all(&dir).ok();
    std::fs::remove_file(&path).ok();
}

/// Qwen3-MoE in BF16 and F32: routing renormalised (the GGUF reference's qwen3moe default when the
/// file has no expert_weights_norm key).
#[test]
fn qwen3moe_gguf_equals_safetensors() {
    check_equal(MoeArch::Qwen3Moe, Dtype::BF16, GgmlType::BF16, true, &[], "q3-bf16");
    check_equal(MoeArch::Qwen3Moe, Dtype::F32, GgmlType::F32, true, &[], "q3-f32");
    // the key, where present, overrides the architecture's default
    check_equal(MoeArch::Qwen3Moe, Dtype::BF16, GgmlType::BF16, false, &[("expert_weights_norm", Value::Bool(false))], "q3-nonorm");
}

/// Qwen2-MoE with its shared expert and q/k/v biases (no renormalisation: the GGUF reference's
/// qwen2moe default).
#[test]
fn qwen2moe_gguf_with_shared_expert_equals_safetensors() {
    check_equal(MoeArch::Qwen2Moe, Dtype::BF16, GgmlType::BF16, false, &[], "q2-bf16");
}

/// Block-quantised experts (and matrices): the GGUF file's model GPU == CPU, and, with f32
/// activations and every contraction one 256-element segment (K = 64), == a safetensors
/// checkpoint holding the f32 dequantised weights (the quantised chain over f32 weights is
/// then the dense chain).
#[test]
fn quantised_experts_equal_dequantised_safetensors() {
    let d = 64;
    for ty in [GgmlType::Q8_0, GgmlType::Q5_0] {
        let tag = format!("q3-{}", ty.name());
        let s = moe_synth(MoeArch::Qwen3Moe, d, Dtype::F32, 0x51);
        let path = moe_to_gguf(&s, MoeArch::Qwen3Moe, d, ty, ty, &[], &tag);
        // the dequantised twin: every quantised tensor replaced by its f32 values
        let gc = Gguf::open(&path, Device::Cpu).unwrap();
        let mut twin = Synth::new(0);
        for t in &s.ts {
            let info = gc.info(&gguf_name(&t.name, "ffn_norm")).unwrap();
            let v = if info.ty.dtype().is_some() {
                t.v.clone()
            } else {
                let fmt = GgufFormat::from_ggml_type(info.ty.id()).unwrap();
                GgufWeight::from_blocks(&gc.raw_bytes(&info.name).unwrap(), fmt, &t.shape, Device::Cpu).unwrap().dequantize(Dtype::F32).to_vec().unwrap()
            };
            twin.ts.push(Tensor { v, ..t.clone() });
        }
        let dir = twin.save_dir(&moe_config(MoeArch::Qwen3Moe, d, true), &tag);
        let toks = tokens(40, 6); // 80 routed rows: the bucketed prefill schedule
        let st = logits(&LlamaModel::load(&dir, Device::Gpu).unwrap(), &toks);
        for dev in [Device::Gpu, Device::Cpu] {
            let m = Gguf::open(&path, dev).unwrap().load_model().unwrap();
            assert!(matches!(m.layers[0].mlp, rustmlx::nn::FeedForward::Moe(ref x) if matches!(x.gate, rustmlx::moe::Experts::Gguf { .. })));
            assert_eq!(logits(&m, &toks), st, "{tag} {dev:?}");
            // cached decode == prefill: the matrix-vector schedule on the same experts
            let mut cache = m.new_cache();
            m.forward(&toks[..39], &mut cache, false).unwrap();
            let last = m.forward(&toks[39..], &mut cache, false).unwrap().to_bits().unwrap();
            assert_eq!(last, st[39 * V..], "{tag} {dev:?}: decode != prefill");
        }
        std::fs::remove_dir_all(&dir).ok();
        std::fs::remove_file(&path).ok();
    }
}

/// Q4_K experts over 256-wide rows (hidden 256): GPU == CPU through prefill and decode.
#[test]
fn k_quant_experts_gpu_equals_cpu() {
    let d = 256;
    let s = moe_synth(MoeArch::Qwen3Moe, d, Dtype::BF16, 0x52);
    let path = moe_to_gguf(&s, MoeArch::Qwen3Moe, d, GgmlType::BF16, GgmlType::Q4_K, &[], "q3-k");
    let toks = tokens(21, 7);
    let mut out = vec![];
    for dev in [Device::Gpu, Device::Cpu] {
        let m = Gguf::open(&path, dev).unwrap().load_model().unwrap();
        out.push(logits(&m, &toks));
    }
    assert_eq!(out[0], out[1], "GPU != CPU");
    std::fs::remove_file(&path).ok();
}
