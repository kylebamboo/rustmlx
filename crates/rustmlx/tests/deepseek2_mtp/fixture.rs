//! Synthetic `deepseek2` / GLM MLA GGUF models with `nextn` MTP blocks.

use crate::tmp_path::TmpPath;
use reference::rng::Rng;
use rustmlx::gguf::{GgmlType, Gguf, GgufLoadOptions, Value};
use rustmlx::gguf_write::{GgufWriter, TensorSpec};
use rustmlx::nn::LlamaModel;
use rustmlx::{Device, Result};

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

/// A tiny `deepseek2`-family GGUF (2 trunk layers: dense then MoE) with `mtp_layers` `nextn` blocks.
pub fn build_synthetic_deepseek2_mtp_gguf(
    arch_name: &str,
    mtp_layers: usize,
    include_mtp_tensors: bool,
    with_shared_head_norm: bool,
    vocab: usize,
) -> Result<Vec<u8>> {
    let mut r = Rng::new(match (arch_name, mtp_layers) {
        ("deepseek2", 1) => 101,
        ("glm4_moe_lite", _) => 202,
        ("glm_moe_dsa", _) => 303,
        _ => 404,
    });
    let (d, h, d_c, d_nope, d_r, d_v) = (64usize, 4usize, 32usize, 16usize, 16usize, 16usize);
    let q_rank = 32usize;
    let (ff_dense, e, k_used, ff_moe, ff_sh) = (96usize, 8usize, 2usize, 48usize, 48usize);
    let n_layers = 2usize;
    let total_blocks = n_layers + mtp_layers;

    let md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String(arch_name.into())),
        (format!("{arch_name}.block_count"), Value::U32(total_blocks as u32)),
        (format!("{arch_name}.nextn_predict_layers"), Value::U32(mtp_layers as u32)),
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
        (format!("{arch_name}.feed_forward_length"), Value::U32(ff_dense as u32)),
        (format!("{arch_name}.expert_count"), Value::U32(e as u32)),
        (format!("{arch_name}.expert_used_count"), Value::U32(k_used as u32)),
        (format!("{arch_name}.expert_feed_forward_length"), Value::U32(ff_moe as u32)),
        (format!("{arch_name}.expert_shared_feed_forward_length"), Value::U32(ff_sh as u32)),
        (format!("{arch_name}.expert_weights_norm"), Value::Bool(true)),
        (format!("{arch_name}.expert_gating_func"), Value::U32(2)),
        (format!("{arch_name}.expert_weights_scale"), Value::F32(2.5)),
        (format!("{arch_name}.expert_group_count"), Value::U32(4)),
        (format!("{arch_name}.expert_group_used_count"), Value::U32(2)),
        (format!("{arch_name}.rope.scaling.type"), Value::String("yarn".into())),
        (format!("{arch_name}.rope.scaling.factor"), Value::F32(4.0)),
        (format!("{arch_name}.rope.scaling.original_context_length"), Value::U32(4096)),
        (format!("{arch_name}.rope.scaling.attn_factor"), Value::F32(1.0)),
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

    add("token_embd.weight".into(), &[vocab, d], 0.5, 0.0);
    add("output_norm.weight".into(), &[d], 0.2, 1.0);
    add("output.weight".into(), &[vocab, d], 1.0 / (d as f32).sqrt(), 0.0);

    let mut add_mla_block = |i: usize, use_moe: bool| {
        let p = format!("blk.{i}");
        add(format!("{p}.attn_norm.weight"), &[d], 0.2, 1.0);
        add(format!("{p}.attn_q_a.weight"), &[q_rank, d], 0.2, 0.0);
        add(format!("{p}.attn_q_a_norm.weight"), &[q_rank], 0.2, 1.0);
        add(format!("{p}.attn_q_b.weight"), &[h * (d_nope + d_r), q_rank], 0.2, 0.0);
        add(format!("{p}.attn_kv_a_mqa.weight"), &[d_c + d_r, d], 0.2, 0.0);
        add(format!("{p}.attn_kv_a_norm.weight"), &[d_c], 0.2, 1.0);
        add(format!("{p}.attn_k_b.weight"), &[h, d_c, d_nope], 0.2, 0.0);
        add(format!("{p}.attn_v_b.weight"), &[h, d_v, d_c], 0.2, 0.0);
        add(format!("{p}.attn_output.weight"), &[d, h * d_v], 0.2, 0.0);
        add(format!("{p}.ffn_norm.weight"), &[d], 0.2, 1.0);
        if use_moe {
            add(format!("{p}.ffn_gate_inp.weight"), &[e, d], 0.3, 0.0);
            add(format!("{p}.exp_probs_b.bias"), &[e], 0.1, 0.0);
            add(format!("{p}.ffn_gate_exps.weight"), &[e, ff_moe, d], 0.2, 0.0);
            add(format!("{p}.ffn_up_exps.weight"), &[e, ff_moe, d], 0.2, 0.0);
            add(format!("{p}.ffn_down_exps.weight"), &[e, d, ff_moe], 0.2, 0.0);
            add(format!("{p}.ffn_gate_shexp.weight"), &[ff_sh, d], 0.2, 0.0);
            add(format!("{p}.ffn_up_shexp.weight"), &[ff_sh, d], 0.2, 0.0);
            add(format!("{p}.ffn_down_shexp.weight"), &[d, ff_sh], 0.2, 0.0);
        } else {
            add(format!("{p}.ffn_gate.weight"), &[ff_dense, d], 0.2, 0.0);
            add(format!("{p}.ffn_up.weight"), &[ff_dense, d], 0.2, 0.0);
            add(format!("{p}.ffn_down.weight"), &[d, ff_dense], 0.2, 0.0);
        }
    };

    add_mla_block(0, false);
    add_mla_block(1, true);
    if include_mtp_tensors {
        for m in 0..mtp_layers {
            add_mla_block(n_layers + m, true);
        }
    }
    drop(add_mla_block);

    if include_mtp_tensors {
        for m in 0..mtp_layers {
            let im = n_layers + m;
            add(format!("blk.{im}.nextn.enorm.weight"), &[d], 0.2, 1.0);
            add(format!("blk.{im}.nextn.hnorm.weight"), &[d], 0.2, 1.0);
            add(format!("blk.{im}.nextn.eh_proj.weight"), &[d, 2 * d], 0.15, 0.0);
            if with_shared_head_norm {
                add(format!("blk.{im}.nextn.shared_head_norm.weight"), &[d], 0.2, 1.0);
            }
        }
    }

    if vocab > 256 {
        // Byte-level serve tests: zero logits for the special tokens (ids >= 256) keep greedy and
        // top-k decoding off end-of-sequence, so requests generate their full budget.
        let out_w = specs.iter().position(|s| s.name == "output.weight").unwrap();
        blobs[out_w][256 * d * 4..].fill(0);
    }
    let mut out = Vec::new();
    let mut w = GgufWriter::new(&mut out, &md, specs)?;
    for b in &blobs {
        w.write_tensor(b)?;
    }
    w.finish()?;
    Ok(out)
}

pub fn write_temp_gguf(tag: &str, bytes: &[u8]) -> Result<TmpPath> {
    let p = TmpPath::new("rustmlx_test", &format!("{tag}.gguf"));
    std::fs::write(&p, bytes).map_err(|e| rustmlx::Error::Io(format!("write temp gguf: {e}")))?;
    Ok(p)
}

/// Load a synthetic model from GGUF bytes (written to a temporary file and removed again).
pub fn load(tag: &str, bytes: &[u8], device: Device, opts: GgufLoadOptions) -> Result<LlamaModel> {
    let path = write_temp_gguf(tag, bytes)?;
    let m = Gguf::open(&path, device).and_then(|g| g.load_model_with(opts));
    let _ = std::fs::remove_file(&path);
    m
}
