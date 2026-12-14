#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Inkling 2 (`inkling2` / `inkling2_loop`) GGUF memory-detachment, `LlamaModel::weight_bytes`
//! deduplication, and long-context relative-sink attention regression tests
//! (`docs/FP_CONTRACT_INKLING2.md`).

use rustmlx::alloc;
use rustmlx::gguf::{ArrayValue, GgmlType, Gguf, GgufLoadOptions, Value};
use rustmlx::gguf_write::{GgufWriter, TensorSpec};
use rustmlx::lora::{LoraAdapter, LoraConfig};
use rustmlx::{Device, Result};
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
