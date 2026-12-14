#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Inkling 2 (`inkling2` / `inkling2_loop`) GGUF memory-detachment, `LlamaModel::weight_bytes`
//! deduplication, and long-context relative-sink attention regression tests
//! (`docs/FP_CONTRACT_INKLING2.md`).

use rustmlx::alloc;
use rustmlx::gguf::{ArrayValue, GgmlType, Gguf, GgufLoadOptions, Value};
use rustmlx::gguf_write::{GgufWriter, TensorSpec};
use rustmlx::inkling2::try_rel_sink_attention;
use rustmlx::kvcache::KvCacheConfig;
use rustmlx::lora::{LoraAdapter, LoraConfig};
use rustmlx::{Array, BinaryOp, Device, Dtype, Result};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

static SERIAL: Mutex<()> = Mutex::new(());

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

/// Write a synthetic `Q8_0` `inkling2_loop` GGUF large enough (`~4 MiB` of `Q8_0` experts) that
/// retaining the raw `FileImage` alongside repacked `HostMem` planes would visibly double live
/// resident memory (`~8 MiB` vs `~4 MiB`).
fn write_large_q8_inkling_gguf(path: &Path) -> usize {
    let arch = "inkling2_loop";
    let (d, h, hkv, hd, d_rel, rel_ext, swa_w) = (64usize, 4usize, 2usize, 16usize, 4usize, 16usize, 8usize);
    let (n_layers, res_blk, k_conv) = (6usize, 2usize, 4usize);
    let (n_exp, top_k, im) = (16usize, 2usize, 256usize);
    let (v_pad, v_unpad) = (64usize, 50usize);
    let is_swa = vec![true, false, true, false, true, false];

    let tok_strs: Vec<String> = (0..v_unpad).map(|i| format!("t{i}")).collect();
    let tok_types: Vec<i32> = vec![1; v_unpad];
    let k = |s: &str| format!("{arch}.{s}");
    let md = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        ("general.name".into(), Value::String("synth-inkling2-mem".into())),
        (k("block_count"), Value::U32(n_layers as u32)),
        (k("context_length"), Value::U32(512)),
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
        (k("vocab_size_unpadded"), Value::U32(v_unpad as u32)),
        (k("expert_count"), Value::U32(n_exp as u32)),
        (k("expert_used_count"), Value::U32(top_k as u32)),
        (k("expert_feed_forward_length"), Value::U32(im as u32)),
        (k("expert_weights_scale"), Value::F32(8.0)),
        (k("activation.situ_beta"), Value::F32(4.0)),
        (k("activation.situ_linear_beta"), Value::F32(25.0)),
        (k("attn_res.block_size"), Value::U32(res_blk as u32)),
        (k("shortconv.l_cache"), Value::U32(k_conv as u32)),
        (k("final_logit_softcapping"), Value::F32(30.0)),
        (k("attention.sliding_window"), Value::U32(swa_w as u32)),
        (k("attention.sliding_window_pattern"), Value::Array(ArrayValue::Bool(is_swa.clone()))),
        (k("attention.relative_length"), Value::U32(d_rel as u32)),
        (k("attention.relative_extent"), Value::U32(rel_ext as u32)),
        (k("attention.qk_clip"), Value::F32(6.0)),
        (k("attention.relative_clip"), Value::F32(3.0)),
        (k("attention.log_scale_floor"), Value::U32(3)),
        (k("attention.log_scale_alpha"), Value::F32(0.25)),
        (k("loop.start"), Value::U32(2)),
        (k("loop.end"), Value::U32(4)),
        (k("loop.count"), Value::U32(3)),
        (k("loop.gate_rank"), Value::U32(8)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("inkling2".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tok_strs))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(tok_types))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
        ("tokenizer.ggml.eos_token_id".into(), Value::U32(49)),
        ("tokenizer.ggml.add_bos_token".into(), Value::Bool(false)),
    ];

    let mut entries: Vec<(TensorSpec, Vec<u8>)> = Vec::new();
    let mut seed = 500u64;
    let mut add = |name: String, ty: GgmlType, dims: Vec<usize>, scale: f32| {
        seed += 1;
        let n_el: usize = dims.iter().product();
        let vals = if name.ends_with("norm.weight") {
            synth_vals(n_el, seed, 0.2).into_iter().map(|v| 1.0 + v).collect()
        } else {
            synth_vals(n_el, seed, scale)
        };
        let bytes = encode_tensor_bytes(&vals, ty);
        entries.push((TensorSpec { name, ty, dims }, bytes));
    };

    add("token_embd.weight".into(), GgmlType::Q8_0, vec![d, v_pad], 0.5);
    add("token_embd_norm.weight".into(), GgmlType::F32, vec![d], 1.0);
    add("output_norm.weight".into(), GgmlType::F32, vec![d], 1.0);
    add("output_res_query.weight".into(), GgmlType::F32, vec![d], 0.6);
    add("output.weight".into(), GgmlType::Q8_0, vec![d, v_pad], 0.4);

    for (i, &swa) in is_swa.iter().enumerate() {
        let p = |s: &str| format!("blk.{i}.{s}");
        let ext = if swa { swa_w } else { rel_ext };
        add(p("attn_q.weight"), GgmlType::Q8_0, vec![d, h * hd], 0.4);
        add(p("attn_k.weight"), GgmlType::Q8_0, vec![d, hkv * hd], 0.4);
        add(p("attn_v.weight"), GgmlType::Q8_0, vec![d, hkv * hd], 0.4);
        add(p("attn_output.weight"), GgmlType::Q8_0, vec![h * hd, d], 0.4);
        add(p("attn_gate.weight"), GgmlType::Q8_0, vec![d, h * hd], 0.5);
        add(p("attn_rel.weight"), GgmlType::Q8_0, vec![d, h * d_rel], 0.5);
        add(p("attn_sink_proj.weight"), GgmlType::Q8_0, vec![d, h], 0.7);
        add(p("attn_q_clip.weight"), GgmlType::F32, vec![hd, h], 1.2);
        add(p("attn_rel_clip.weight"), GgmlType::F32, vec![d_rel, h], 1.2);
        add(p("attn_rel_bias.weight"), GgmlType::F32, vec![d_rel, ext], 0.9);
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
            add(p("attn_k_conv_proj.weight"), GgmlType::Q8_0, vec![d, k_conv * hkv], 0.5);
            add(p("attn_v_conv_proj.weight"), GgmlType::Q8_0, vec![d, k_conv * hkv], 0.5);
        }
        if i > 0 {
            let dims = if swa { vec![d] } else { vec![d, 3] };
            add(p("attn_res_query.weight"), GgmlType::F32, dims, 0.6);
        }
        add(p("ffn_res_query.weight"), GgmlType::F32, vec![d], 0.6);
        add(p("ffn_norm.weight"), GgmlType::F32, vec![d], 1.0);
        // Leave router as F32 (`keep_f32`) to verify float `Linear` detachment alongside `Q8_0`.
        add(p("ffn_gate_inp.weight"), GgmlType::F32, vec![d, n_exp], 0.8);
        add(p("exp_probs_b.bias"), GgmlType::F32, vec![n_exp], 0.15);
        add(p("ffn_gate_up_exps.weight"), GgmlType::Q8_0, vec![d, 2 * im, n_exp], 0.45);
        add(p("ffn_down_exps.weight"), GgmlType::Q8_0, vec![im, d, n_exp], 0.45);
    }

    let rank = 8usize;
    for ip in 2..4 {
        let p = |s: &str| format!("blk.{ip}.{s}");
        add(p("loop_msg_query.weight"), GgmlType::F32, vec![d, 4], 0.7);
        for nm in ["q", "k", "v", "ffn"] {
            add(p(&format!("loop_{nm}_ctrl_down.weight")), GgmlType::F32, vec![2 * d, rank], 0.5);
            add(p(&format!("loop_{nm}_ctrl_gain.weight")), GgmlType::F32, vec![rank, d], 0.8);
            add(p(&format!("loop_{nm}_ctrl_forget.weight")), GgmlType::F32, vec![rank, d], 0.5);
        }
    }

    let specs: Vec<TensorSpec> = entries.iter().map(|(s, _)| s.clone()).collect();
    let file = std::fs::File::create(path).unwrap();
    let mut w = GgufWriter::new(file, &md, specs).unwrap();
    for (_, bytes) in &entries {
        w.write_tensor(bytes).unwrap();
    }
    w.finish().unwrap();
    std::fs::metadata(path).unwrap().len() as usize
}

struct TempFile(PathBuf);
impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn q8_inkling2_detaches_file_image_and_deduplicates_weight_bytes() -> Result<()> {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TempFile(std::env::temp_dir().join(format!(
        "rustmlx_inkling2_detach_{}_{}.gguf",
        std::process::id(),
        alloc::host_time()
    )));
    let file_len = write_large_q8_inkling_gguf(&tmp.0);
    assert!(file_len > 3 * 1024 * 1024, "expected >= 3 MiB synthetic Q8_0 GGUF, got {file_len}");

    let before = alloc::live_bytes();
    let gguf = Gguf::open(&tmp.0, Device::Gpu)?;
    let with_mmap = alloc::live_bytes();
    assert!(
        (with_mmap - before) as usize >= file_len,
        "opening Gguf must map FileImage ({file_len} B), delta={}",
        with_mmap - before
    );

    let mut model = gguf.load_model_with(GgufLoadOptions::default())?;
    let while_both = alloc::live_bytes();
    drop(gguf);
    let after_drop = alloc::live_bytes();

    // Dropping `Gguf` must unmap the raw `FileImage` (~file_len bytes) because every retained
    // float tensor / norm / query / conv tap was detached into its own buffer.
    let freed = (while_both - after_drop).max(0) as usize;
    assert!(
        freed >= file_len,
        "dropping Gguf freed only {freed} B (expected >= {file_len} B FileImage unmap; while_both={while_both}, after_drop={after_drop})"
    );

    let retained_delta = (after_drop - before).max(0) as usize;
    let wb = model.weight_bytes();
    assert_eq!(wb, model.base_weight_bytes());
    // Resident weights must match `live_bytes` delta to the byte and exclude the unmapped
    // `file_len` `FileImage` (~250 detached small F32/Q8_0 tensors each occupy at least one 16 KiB
    // Metal page on this tiny 5 MiB fixture, while `while_both` was `wb + file_len`).
    assert!(
        wb < (while_both - before) as usize - file_len + (64 << 10),
        "expected detached weight_bytes ({wb}) <= while_both_delta ({}) - file_len ({file_len})",
        while_both - before
    );
    assert_eq!(
        wb, retained_delta,
        "model.weight_bytes() ({wb}) must equal exact resident Storage bytes ({retained_delta})"
    );

    // Attaching a QLoRA adapter (with `modules_to_save = ["norm"]`) increases `weight_bytes()`
    // while leaving `base_weight_bytes()` strictly invariant.
    let base_wb = model.base_weight_bytes();
    let ad = LoraAdapter::new(
        &model,
        LoraConfig {
            r: 4,
            modules_to_save: vec!["norm".into()],
            ..LoraConfig::default()
        },
    )?;
    ad.install_into(&mut model)?;
    assert_eq!(model.base_weight_bytes(), base_wb);
    assert!(model.weight_bytes() > base_wb);

    // Forward pass still works cleanly after `Gguf` has been dropped.
    let mut cache = model.new_cache();
    let logits = model.forward(&[1, 2, 3, 4], &mut cache, true)?;
    assert_eq!(logits.shape(), &[1, 50]);
    let vals = logits.to_vec()?;
    assert!(vals.iter().all(|v| v.is_finite()));
    Ok(())
}

/// Independent dense unfused oracle of `docs/FP_CONTRACT_INKLING2.md` §2.3 over full `[0..tk)`
/// widened K/V with prepended column-`0` `0.0_f32` zero-sink.
#[allow(clippy::too_many_arguments)]
fn unfused_rel_sink_oracle(
    q: &Array,
    k: &Array,
    v: &Array,
    rel_table: &Array,
    tk: usize,
    offset: u32,
    window: u32,
    extent: usize,
) -> Result<Array> {
    let &[b, h, tq, d] = q.shape() else { unreachable!() };
    let hkv = k.shape()[1];
    let gq = h / hkv;
    let (dt, dev) = (q.dtype(), q.device());
    let ku = k.try_slice(2, 0, tk)?.try_astype(dt)?;
    let vu = v.try_slice(2, 0, tk)?.try_astype(dt)?;
    let k5t = ku.try_reshape(&[b, hkv, 1, tk, d])?.try_transpose(&[0, 1, 2, 4, 3])?;
    let v5 = vu.try_reshape(&[b, hkv, 1, tk, d])?;
    let scale = Array::scalar(reference::ops::rsqrt(d as f32), dev)?;
    let zero_sink = Array::scalar(0.0, dev)?;

    let mut buckets = vec![0u32; tq * tk];
    let mut mask = vec![f32::NEG_INFINITY; tq * tk];
    for qi in 0..tq {
        let pq = offset as usize + qi;
        for pk in 0..tk {
            if pk <= pq {
                let dist = pq - pk;
                if window == 0 || dist < window as usize {
                    mask[qi * tk + pk] = 0.0;
                }
                buckets[qi * tk + pk] = dist.min(extent) as u32;
            } else {
                buckets[qi * tk + pk] = extent as u32;
            }
        }
    }
    let b_idx = Array::from_indices(&buckets, &[1, 1, tq, tk], dev)?.try_broadcast_to(&[b, h, tq, tk])?;
    let vis_mask = Array::from_slice(&mask, &[1, 1, 1, tq, tk], dev)?;
    let q5 = q.try_reshape(&[b, hkv, gq, tq, d])?;
    let qk = q5.try_matmul(&k5t)?.try_astype(Dtype::F32)?.try_binary(&scale, BinaryOp::Mul)?;
    let rel_b = rel_table.try_gather_last(&b_idx)?.try_reshape(&[b, hkv, gq, tq, tk])?;
    let scores = qk.try_binary(&rel_b, BinaryOp::Add)?.try_binary(&vis_mask, BinaryOp::Add)?;
    let sink_col = zero_sink.try_broadcast_to(&[b, hkv, gq, tq, 1])?;
    let scores_with_sink = Array::try_concatenate(&[&sink_col, &scores], -1)?;
    let probs = scores_with_sink.try_softmax(-1)?.try_slice(-1, 1, tk + 1)?.try_astype(dt)?;
    probs.try_matmul(&v5)?.try_reshape(&[b, h, tq, d])
}

#[test]
fn rel_sink_attention_gpu_eq_cpu_eq_oracle_vjp_and_mutations() -> Result<()> {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    // Exercise:
    // 1. Both `gc == 1` (`Tq = 1`, decode) and `gc > 1` (`Tq = 5`, prefill; `G = 10` non-power-of-two),
    //    crossing multiple 256-lane reduction blocks (`offset = 540`, `tk = 545`, `cap = 600 > tk`)
    //    with SWA (`window = 37`, `w0 > 512`) and global (`window = 0`, `extent = 64`), plus odd
    //    `d = 40` (crossing 16-col `rel_sink_scores` and 32-lane `rel_sink_pv` tails) across
    //    `F32`, `BF16`, `F16`, `f32_kvbf16`, and `f32_kvf16`.
    let (b, h, hkv, d, cap, tk) = (2usize, 20usize, 2usize, 40usize, 600usize, 545usize);
    let q_raw = synth_vals(b * h * 20 * d, 9101, 1.4);
    let k_raw = synth_vals(b * hkv * cap * d, 9102, 1.4);
    let v_raw = synth_vals(b * hkv * cap * d, 9103, 1.4);

    for &(tq, cur_tk, offset, window, extent) in &[
        (1usize, tk, 544u32, 37u32, 37usize), // SWA decode past 2 x 256 blocks (`w0 = 508`)
        (5, tk, 540, 37, 37),                 // SWA multi-row prefill (`gc > 1`)
        (1, tk, 544, 0, 64),                  // Global decode (`window = 0`, clamped `dist >= extent`)
        (5, tk, 540, 0, 64),                  // Global multi-row (`gc > 1`)
        (2, tk, 610, 8, 8),                   // Fully masked (`w0 > tk` -> `n_vis == 0` -> `+0.0`)
        (20, 10, 0, 5, 5),                    // Interior SWA peak (`offset < tk < offset + tq`: `i=0->1, i=9->5, i=19->0`)
    ] {
        let rt_raw = synth_vals(b * h * tq * (extent + 1), 9200 + tq as u64 + window as u64, 1.1);
        for (q_dt, kv_dt) in [
            (Dtype::F32, Dtype::F32),
            (Dtype::BF16, Dtype::BF16),
            (Dtype::F16, Dtype::F16),
            (Dtype::F32, Dtype::BF16),
            (Dtype::F32, Dtype::F16),
        ] {
            let run_dev = |dev: Device| -> Result<(Vec<u32>, Vec<u32>)> {
                let q = Array::from_slice(&q_raw[..b * h * tq * d], &[b, h, tq, d], dev)?.try_astype(q_dt)?;
                // Slice `[0..cap)` out of `[0..cap)` head-strided storage with `cap > cur_tk`
                let k = Array::from_slice(&k_raw, &[b, hkv, cap, d], dev)?.try_astype(kv_dt)?;
                let v = Array::from_slice(&v_raw, &[b, hkv, cap, d], dev)?.try_astype(kv_dt)?;
                let rt = Array::from_slice(&rt_raw, &[b, h, tq, extent + 1], dev)?;
                let fused = try_rel_sink_attention(&q, &k, &v, &rt, cur_tk, offset, window, extent)?.to_bits()?;
                let oracle = unfused_rel_sink_oracle(&q, &k, &v, &rt, cur_tk, offset, window, extent)?.to_bits()?;
                Ok((fused, oracle))
            };
            let (g_fused, g_oracle) = run_dev(Device::Gpu)?;
            let (c_fused, c_oracle) = run_dev(Device::Cpu)?;
            assert_eq!(g_fused, c_fused, "GPU != CPU: tq={tq} off={offset} win={window} q={q_dt:?} kv={kv_dt:?}");
            assert_eq!(g_fused, g_oracle, "GPU fused != oracle: tq={tq} off={offset} win={window} q={q_dt:?} kv={kv_dt:?}");
            assert_eq!(c_fused, c_oracle, "CPU fused != oracle: tq={tq} off={offset} win={window} q={q_dt:?} kv={kv_dt:?}");
        }
    }

    // 2. Reverse-mode VJP: `grad(Prim::RelSinkAttention)` == `grad(unfused_rel_sink_oracle)` == CPU
    //    across a 256-lane boundary (`tq = 6, tk = 300, offset = 294, window = 29`).
    let (vb, vh, vhkv, vtq, vtk, vd, vwin, vext) = (1usize, 4usize, 2usize, 6usize, 300usize, 16usize, 29u32, 29usize);
    let voff = 294u32;
    let vq = synth_vals(vb * vh * vtq * vd, 9401, 0.9);
    let vk = synth_vals(vb * vhkv * vtk * vd, 9402, 0.9);
    let vv = synth_vals(vb * vhkv * vtk * vd, 9403, 0.9);
    let vrt = synth_vals(vb * vh * vtq * (vext + 1), 9404, 0.7);
    let vcot = synth_vals(vb * vh * vtq * vd, 9405, 0.5);

    for dt in [Dtype::F32, Dtype::BF16] {
        let grads = |dev: Device, use_fused: bool| -> Result<Vec<Vec<u32>>> {
            let q = Array::from_slice(&vq, &[vb, vh, vtq, vd], dev)?.try_astype(dt)?;
            let k = Array::from_slice(&vk, &[vb, vhkv, vtk, vd], dev)?.try_astype(dt)?;
            let v = Array::from_slice(&vv, &[vb, vhkv, vtk, vd], dev)?.try_astype(dt)?;
            let rt = Array::from_slice(&vrt, &[vb, vh, vtq, vext + 1], dev)?;
            let cot = Array::from_slice(&vcot, &[vb, vh, vtq, vd], dev)?.try_astype(dt)?;
            let (_, gs) = rustmlx::grad::vjp(
                |p| {
                    let y = if use_fused {
                        try_rel_sink_attention(&p[0], &p[1], &p[2], &p[3], vtk, voff, vwin, vext)?
                    } else {
                        unfused_rel_sink_oracle(&p[0], &p[1], &p[2], &p[3], vtk, voff, vwin, vext)?
                    };
                    Ok(vec![y])
                },
                &[q, k, v, rt],
                &[cot],
            )?;
            gs.into_iter().map(|g| g.to_bits()).collect()
        };
        let g_f = grads(Device::Gpu, true)?;
        let g_u = grads(Device::Gpu, false)?;
        let c_f = grads(Device::Cpu, true)?;
        assert_eq!(g_f, g_u, "RelSinkAttention VJP != unfused oracle VJP ({dt:?})");
        assert_eq!(g_f, c_f, "RelSinkAttention VJP GPU != CPU ({dt:?})");
    }

    // 3. Non-equivalent mutations (wrong window, wrong extent clamp, shifted offset) must change bits.
    let qm = Array::from_slice(&vq, &[vb, vh, vtq, vd], Device::Gpu)?;
    let km = Array::from_slice(&vk, &[vb, vhkv, vtk, vd], Device::Gpu)?;
    let vm = Array::from_slice(&vv, &[vb, vhkv, vtk, vd], Device::Gpu)?;
    let rtm = Array::from_slice(&vrt, &[vb, vh, vtq, vext + 1], Device::Gpu)?;
    let base_bits = try_rel_sink_attention(&qm, &km, &vm, &rtm, vtk, voff, vwin, vext)?.to_bits()?;
    let wrong_win = try_rel_sink_attention(&qm, &km, &vm, &rtm, vtk, voff, vwin - 1, vext)?.to_bits()?;
    let no_win = try_rel_sink_attention(&qm, &km, &vm, &rtm, vtk, voff, 0, vext)?.to_bits()?;
    let wrong_off = try_rel_sink_attention(&qm, &km, &vm, &rtm, vtk, voff - 1, vwin, vext)?.to_bits()?;
    assert_ne!(base_bits, wrong_win, "shrinking SWA window must change output bits");
    assert_ne!(base_bits, no_win, "disabling SWA window must change output bits");
    assert_ne!(base_bits, wrong_off, "shifting query offset must change output bits");

    // 4. End-to-end looped Inkling 2 model past 256 tokens (`270 > 256` and `>> swa_w = 8`):
    //    cacheless == one-shot == chunked (`chunk = 64`) == 1-by-1 decode (F32 KV), plus default
    //    16-bit BF16 KV GPU == CPU.
    let tmp = TempFile(std::env::temp_dir().join(format!(
        "rustmlx_inkling2_long_e2e_{}_{}.gguf",
        std::process::id(),
        alloc::host_time()
    )));
    let _ = write_large_q8_inkling_gguf(&tmp.0);
    let mg = Gguf::open(&tmp.0, Device::Gpu)?.load_model()?;
    let mc = Gguf::open(&tmp.0, Device::Cpu)?.load_model()?;
    let seq: Vec<u32> = (0..270u32).map(|i| (i * 7 + 3) % 45).collect();

    let uncached = mg.logits_from_hidden(&mg.hidden_states(&seq)?)?.try_slice(0, 269, 270)?.to_bits()?;
    let f32_kv = KvCacheConfig { store_dtype: Some(Dtype::F32), ..Default::default() };
    let one_shot = mg.forward(&seq, &mut mg.new_cache_with(f32_kv)?, true)?.to_bits()?;
    assert_eq!(one_shot, uncached, "270-tok one-shot != cacheless");

    let chunked = mg
        .forward(
            &seq,
            &mut mg.new_cache_with(KvCacheConfig { store_dtype: Some(Dtype::F32), prefill_chunk: Some(64), ..Default::default() })?,
            true,
        )?
        .to_bits()?;
    assert_eq!(chunked, uncached, "270-tok chunked(64) != cacheless");

    let mut dec_ca = mg.new_cache_with(f32_kv)?;
    let _ = mg.forward(&seq[..265], &mut dec_ca, true)?;
    let mut last_dec = Vec::new();
    for &tk_id in &seq[265..] {
        last_dec = mg.forward(&[tk_id], &mut dec_ca, true)?.to_bits()?;
    }
    assert_eq!(last_dec, uncached, "270-tok 1-by-1 decode != cacheless");

    let bf_g = mg.forward(&seq[..40], &mut mg.new_cache(), true)?.to_bits()?;
    let bf_c = mc.forward(&seq[..40], &mut mc.new_cache(), true)?.to_bits()?;
    assert_eq!(bf_g, bf_c, "40-tok default BF16 KV GPU != CPU");
    Ok(())
}
