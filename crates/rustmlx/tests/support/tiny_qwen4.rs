//! A tiny synthetic `qwen4exp` GGUF (4 layers: 3 linear-attention + 1 QSA attention layer,
//! hyper-connections, N-gram PLE, MoE) shared by the Qwen4 integration tests: `d = 64`,
//! vocab 64, rotary 16 of head 32, QSA pool 2, EOS 3.
#![allow(dead_code)]

use rustmlx::Result;

pub fn det_vec(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut x = seed ^ 0x9e37_79b9_7f4a_7c15;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x as f32 / u64::MAX as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

pub fn write(path: &std::path::Path, extra_md: &[(String, rustmlx::gguf::Value)]) -> Result<()> {
    use rustmlx::gguf::{ArrayValue, GgmlType, Value};
    use rustmlx::gguf_write::{GgufWriter, TensorSpec};

    struct GT {
        name: String,
        ty: GgmlType,
        dims: Vec<usize>,
        data: Vec<u8>,
    }
    let gt = |name: &str, v: &[f32], shape: &[usize], ty: GgmlType| -> Result<GT> {
        let last = shape.last().copied().unwrap_or(1);
        let data = match ty {
            GgmlType::F32 => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            GgmlType::F16 => v.iter().flat_map(|&x| (reference::dtype::Dtype::F16.store(x) as u16).to_le_bytes()).collect(),
            GgmlType::BF16 => v.iter().flat_map(|&x| (reference::dtype::Dtype::BF16.store(x) as u16).to_le_bytes()).collect(),
            t => rustmlx::gguf_quantize::encode(t, v, last, 1, None)?,
        };
        Ok(GT { name: name.into(), ty, dims: shape.iter().rev().copied().collect(), data })
    };

    let (d, v, layers) = (64usize, 64usize, 4usize);
    let (h, hkv, hd, rotary) = (4usize, 2usize, 32usize, 16usize);
    let (hk, hv, dk, dv, kc) = (2usize, 4usize, 32usize, 32usize, 4usize);
    let conv_dim = 2 * hk * dk + hv * dv;
    let (hc, lr) = (4usize, 32usize);
    let hc_dim = hc * d;
    let (ne, top_e, exp_ff) = (4usize, 2usize, 32usize);
    let (idx_h, idx_d, idx_topk, kpool) = (2usize, 32usize, 4usize, 2usize);
    let (ple_layer, ngram, h_per, ple_hd, ple_k, eos) = (1usize, 3usize, 1usize, 32usize, 4usize, 3u32);

    let seed = std::cell::Cell::new(0x5157_454e_3401u64);
    let rvec = |n: usize, scale: f32| -> Vec<f32> {
        let s = seed.get().wrapping_add(1);
        seed.set(s);
        det_vec(s, n, scale)
    };
    let nvec = |n: usize| -> Vec<f32> {
        rvec(n, 0.2).into_iter().map(|x| 1.0 + x).collect()
    };

    let mut ts = vec![
        gt("token_embd.weight", &rvec(v * d, 0.5), &[v, d], GgmlType::Q8_0)?,
        gt("output.weight", &rvec(v * d, 0.4), &[v, d], GgmlType::Q8_0)?,
        gt("output_hc_norm.weight", &nvec(hc_dim), &[hc_dim], GgmlType::F32)?,
        gt("output_hc_down.weight", &rvec(lr * hc_dim, 0.3), &[lr, hc_dim], GgmlType::Q6_K)?,
        gt("output_hc_up.weight", &rvec(hc_dim * lr, 0.3), &[hc_dim, lr], GgmlType::Q8_0)?,
        gt("per_layer_token_embd.weight", &rvec(128 * ple_hd, 0.5), &[128, ple_hd], GgmlType::Q8_0)?,
    ];
    for i in 0..layers {
        let is_lin = i != 3;
        ts.push(gt(&format!("blk.{i}.hc_attn_norm.weight"), &nvec(hc_dim), &[hc_dim], GgmlType::F32)?);
        ts.push(gt(&format!("blk.{i}.hc_attn_down_inject.weight"), &rvec((lr + hc) * hc_dim, 0.25), &[lr + hc, hc_dim], GgmlType::Q6_K)?);
        ts.push(gt(&format!("blk.{i}.hc_attn_up.weight"), &rvec(hc_dim * lr, 0.25), &[hc_dim, lr], GgmlType::Q8_0)?);
        ts.push(gt(&format!("blk.{i}.hc_ffn_norm.weight"), &nvec(hc_dim), &[hc_dim], GgmlType::F32)?);
        ts.push(gt(&format!("blk.{i}.hc_ffn_down_inject.weight"), &rvec((lr + hc) * hc_dim, 0.25), &[lr + hc, hc_dim], GgmlType::Q6_K)?);
        ts.push(gt(&format!("blk.{i}.hc_ffn_up.weight"), &rvec(hc_dim * lr, 0.25), &[hc_dim, lr], GgmlType::Q8_0)?);
        if is_lin {
            ts.push(gt(&format!("blk.{i}.attn_qkv_gate.weight"), &rvec((conv_dim + hv * dv) * d, 0.25), &[conv_dim + hv * dv, d], GgmlType::Q8_0)?);
            ts.push(gt(&format!("blk.{i}.ssm_beta_alpha.weight"), &rvec(2 * hv * d, 0.25), &[2 * hv, d], GgmlType::Q8_0)?);
            ts.push(gt(&format!("blk.{i}.ssm_conv1d.weight"), &rvec(conv_dim * kc, 0.3), &[conv_dim, kc], GgmlType::F32)?);
            ts.push(gt(&format!("blk.{i}.ssm_dt.bias"), &rvec(hv, 0.2), &[hv], GgmlType::F32)?);
            let neg_a: Vec<f32> = (0..hv).map(|j| -0.5 - 0.1 * j as f32).collect();
            ts.push(gt(&format!("blk.{i}.ssm_a"), &neg_a, &[hv], GgmlType::F32)?);
            ts.push(gt(&format!("blk.{i}.ssm_norm.weight"), &nvec(dv), &[dv], GgmlType::F32)?);
            ts.push(gt(&format!("blk.{i}.ssm_out.weight"), &rvec(d * hv * dv, 0.25), &[d, hv * dv], GgmlType::Q8_0)?);
        } else {
            ts.push(gt(&format!("blk.{i}.attn_q.weight"), &rvec(h * hd * 2 * d, 0.25), &[h * hd * 2, d], GgmlType::Q8_0)?);
            ts.push(gt(&format!("blk.{i}.attn_k.weight"), &rvec(hkv * hd * d, 0.25), &[hkv * hd, d], GgmlType::Q8_0)?);
            ts.push(gt(&format!("blk.{i}.attn_v.weight"), &rvec(hkv * hd * d, 0.25), &[hkv * hd, d], GgmlType::Q8_0)?);
            ts.push(gt(&format!("blk.{i}.attn_output.weight"), &rvec(d * h * hd, 0.25), &[d, h * hd], GgmlType::Q8_0)?);
            ts.push(gt(&format!("blk.{i}.attn_q_norm.weight"), &nvec(hd), &[hd], GgmlType::F32)?);
            ts.push(gt(&format!("blk.{i}.attn_k_norm.weight"), &nvec(hd), &[hd], GgmlType::F32)?);
            ts.push(gt(&format!("blk.{i}.indexer.q_proj.weight"), &rvec(idx_h * idx_d * d, 0.3), &[idx_h * idx_d, d], GgmlType::BF16)?);
            ts.push(gt(&format!("blk.{i}.indexer.k_proj.weight"), &rvec(idx_d * d, 0.3), &[idx_d, d], GgmlType::BF16)?);
            ts.push(gt(&format!("blk.{i}.indexer.q_norm.weight"), &nvec(idx_d), &[idx_d], GgmlType::F32)?);
            ts.push(gt(&format!("blk.{i}.indexer.k_norm.weight"), &nvec(idx_d), &[idx_d], GgmlType::F32)?);
        }
        if i == ple_layer {
            ts.push(gt(&format!("blk.{i}.ple_key.weight"), &rvec(hc_dim * d, 0.3), &[hc_dim, d], GgmlType::BF16)?);
            ts.push(gt(&format!("blk.{i}.ple_value.weight"), &rvec(d * d, 0.3), &[d, d], GgmlType::BF16)?);
            ts.push(gt(&format!("blk.{i}.ple_norm_key.weight"), &nvec(hc_dim), &[hc_dim], GgmlType::F32)?);
            ts.push(gt(&format!("blk.{i}.ple_norm_query.weight"), &nvec(hc_dim), &[hc_dim], GgmlType::F32)?);
            ts.push(gt(&format!("blk.{i}.ple_norm_conv.weight"), &nvec(hc_dim), &[hc_dim], GgmlType::F32)?);
            ts.push(gt(&format!("blk.{i}.ple_conv1d.weight"), &rvec(hc_dim * ple_k, 0.3), &[hc_dim, ple_k], GgmlType::F16)?);
        }
        ts.push(gt(&format!("blk.{i}.ffn_gate_inp.weight"), &rvec(ne * d, 0.3), &[ne, d], GgmlType::F32)?);
        ts.push(gt(&format!("blk.{i}.ffn_gate_exps.weight"), &rvec(ne * exp_ff * d, 0.25), &[ne, exp_ff, d], GgmlType::Q8_0)?);
        ts.push(gt(&format!("blk.{i}.ffn_up_exps.weight"), &rvec(ne * exp_ff * d, 0.25), &[ne, exp_ff, d], GgmlType::Q8_0)?);
        ts.push(gt(&format!("blk.{i}.ffn_down_exps.weight"), &rvec(ne * d * exp_ff, 0.25), &[ne, d, exp_ff], GgmlType::Q8_0)?);
        ts.push(gt(&format!("blk.{i}.ffn_gate_inp_shexp.weight"), &rvec(d, 0.3), &[d], GgmlType::F32)?);
        ts.push(gt(&format!("blk.{i}.ffn_gate_shexp.weight"), &rvec(exp_ff * d, 0.25), &[exp_ff, d], GgmlType::Q8_0)?);
        ts.push(gt(&format!("blk.{i}.ffn_up_shexp.weight"), &rvec(exp_ff * d, 0.25), &[exp_ff, d], GgmlType::Q8_0)?);
        ts.push(gt(&format!("blk.{i}.ffn_down_shexp.weight"), &rvec(d * exp_ff, 0.25), &[d, exp_ff], GgmlType::Q8_0)?);
    }

    let u = |x: usize| Value::U32(x as u32);
    let md = vec![
        ("general.architecture".into(), Value::String("qwen4exp".into())),
        ("qwen4exp.block_count".into(), u(layers)),
        ("qwen4exp.embedding_length".into(), u(d)),
        ("qwen4exp.vocab_size".into(), u(v)),
        ("qwen4exp.attention.head_count".into(), u(h)),
        ("qwen4exp.attention.head_count_kv".into(), u(hkv)),
        ("qwen4exp.attention.key_length".into(), u(hd)),
        ("qwen4exp.attention.value_length".into(), u(hd)),
        ("qwen4exp.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("qwen4exp.rope.dimension_count".into(), u(rotary)),
        ("qwen4exp.rope.freq_base".into(), Value::F32(10_000_000.0)),
        ("qwen4exp.attention.recurrent_layers".into(), Value::Array(ArrayValue::Bool(vec![true, true, true, false]))),
        ("qwen4exp.ssm.conv_kernel".into(), u(kc)),
        ("qwen4exp.ssm.state_size".into(), u(dk)),
        ("qwen4exp.ssm.group_count".into(), u(hk)),
        ("qwen4exp.ssm.time_step_rank".into(), u(hv)),
        ("qwen4exp.ssm.inner_size".into(), u(hv * dv)),
        ("qwen4exp.expert_count".into(), u(ne)),
        ("qwen4exp.expert_used_count".into(), u(top_e)),
        ("qwen4exp.expert_feed_forward_length".into(), u(exp_ff)),
        ("qwen4exp.expert_shared_feed_forward_length".into(), u(exp_ff)),
        ("qwen4exp.expert_weights_norm".into(), Value::Bool(true)),
        ("qwen4exp.hyper_connection.count".into(), u(hc)),
        ("qwen4exp.hyper_connection.low_rank".into(), u(lr)),
        ("qwen4exp.attention.indexer.head_count".into(), u(idx_h)),
        ("qwen4exp.attention.indexer.key_length".into(), u(idx_d)),
        ("qwen4exp.attention.indexer.top_k".into(), u(idx_topk)),
        ("qwen4exp.attention.compress_ratios".into(), Value::Array(ArrayValue::U32(vec![0, 0, 0, kpool as u32]))),
        ("qwen4exp.ple.layers".into(), Value::Array(ArrayValue::U32(vec![ple_layer as u32]))),
        ("qwen4exp.ple.ngram_size".into(), u(ngram)),
        ("qwen4exp.ple.heads_per_ngram".into(), u(h_per)),
        ("qwen4exp.ple.conv_kernel".into(), u(ple_k)),
        ("qwen4exp.ple.eos_token_id".into(), u(eos as usize)),
        ("qwen4exp.embedding_length_per_layer_input".into(), u(ple_hd)),
        ("qwen4exp.ple.layer_multipliers".into(), Value::Array(ArrayValue::U64(vec![4354685564936845355, 1609587929392839161, 10847521540075878493]))),
        ("qwen4exp.ple.head_offsets".into(), Value::Array(ArrayValue::U64(vec![0, 64]))),
        ("qwen4exp.ple.head_vocab_sizes".into(), Value::Array(ArrayValue::U64(vec![64, 64]))),
    ];
    let md: Vec<(String, Value)> = md.into_iter().chain(extra_md.iter().cloned()).collect();
    let specs: Vec<_> = ts.iter().map(|t| TensorSpec { name: t.name.clone(), ty: t.ty, dims: t.dims.clone() }).collect();
    let f = std::io::BufWriter::new(
        std::fs::File::create(path).map_err(|e| rustmlx::Error::Io(e.to_string()))?,
    );
    let mut w = GgufWriter::new(f, &md, specs)?;
    for t in &ts {
        w.write_tensor(&t.data)?;
    }
    w.finish()?;
    Ok(())
}

