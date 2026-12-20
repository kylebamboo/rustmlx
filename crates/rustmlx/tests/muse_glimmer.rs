#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Muse-Glimmer (`muse-glimmer`) T2 bit-exactness (`GPU == CPU == reference`), cache/chunk/decode
//! equivalence past the sliding-window boundary, non-equivalent mutation checks, native QLoRA
//! (`GPU == CPU`, chunked == unchunked loss through `logit_scale` + `softcap_f32`, PEFT round-trip
//! with `self_attn.gate_proj`), and fail-closed refusal tests (`docs/FP_CONTRACT_MUSE_GLIMMER.md`).

#[path = "support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

use rustmlx::finetune::{FullTrainConfig, FullTrainer};
use rustmlx::gguf::{ArrayValue, GgmlType, Gguf, GgufLoadOptions, Value};
use rustmlx::gguf_write::{GgufWriter, TensorSpec};
use rustmlx::imatrix::{CollectOptions, ImatrixCollector};
use rustmlx::kvcache::{KvCacheConfig, KvQuant};
use rustmlx::lora::{
    LOSS_CHUNK_ROWS_FORCE, LoraAdapter, LoraConfig, LoraTrainer, Module, base_arrays,
    completion_mask, loss as lora_loss,
};
use rustmlx::nn::{FeedForward, Linear, LlamaModel, Mixer, Projections};
use rustmlx::{AttnImpl, Device, Dtype, Error};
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

#[derive(Clone)]
struct SynthMuseOpts {
    quant_q8: bool,
    weight_bf16: bool,
    omit_attn_gate: bool,
    omit_q_norm: bool,
    /// per-head size (`8`; the Fast tier's gated decode attention needs 64 or more)
    head_dim: usize,
}

impl Default for SynthMuseOpts {
    fn default() -> Self {
        Self {
            quant_q8: true,
            weight_bf16: false,
            omit_attn_gate: false,
            omit_q_norm: false,
            head_dim: 8,
        }
    }
}

fn write_synth_muse_gguf(path: &Path, o: &SynthMuseOpts) {
    let arch = "muse-glimmer";
    let (d, im, h, hkv, hd, swa_w, n_layers, vocab) = (32usize, 64usize, 4usize, 2usize, o.head_dim, 3usize, 4usize, 64usize);
    let is_swa = vec![true, true, true, false];

    let tok_strs: Vec<String> = (0..vocab)
        .map(|i| match i {
            58 => "<|begin_of_text|>".into(),
            59 => "<|end_of_text|>".into(),
            60 => "<|eom|>".into(),
            61 => "<|eot|>".into(),
            62 => "<|start|>".into(),
            63 => "<|message|>".into(),
            _ => format!("t{i}"),
        })
        .collect();
    let tok_types: Vec<i32> = (0..vocab).map(|i| if i >= 58 { 3 } else { 1 }).collect();

    let k = |s: &str| format!("{arch}.{s}");
    let md = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        ("general.name".into(), Value::String("synth-muse-glimmer".into())),
        (k("block_count"), Value::U32(n_layers as u32)),
        (k("context_length"), Value::U32(256)),
        (k("embedding_length"), Value::U32(d as u32)),
        (k("feed_forward_length"), Value::U32(im as u32)),
        (k("attention.head_count"), Value::U32(h as u32)),
        (k("attention.head_count_kv"), Value::U32(hkv as u32)),
        (k("attention.key_length"), Value::U32(hd as u32)),
        (k("attention.value_length"), Value::U32(hd as u32)),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-5)),
        (k("rope.freq_base"), Value::F32(500_000.0)),
        (k("attention.sliding_window"), Value::U32(swa_w as u32)),
        (k("attention.sliding_window_pattern"), Value::Array(ArrayValue::Bool(is_swa))),
        (k("logit_scale"), Value::F32(0.196_116_13)),
        (k("final_logit_softcapping"), Value::F32(20.0)),
        (k("vocab_size"), Value::U32(vocab as u32)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("llama4".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tok_strs))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(tok_types))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
        ("tokenizer.ggml.bos_token_id".into(), Value::U32(58)),
        ("tokenizer.ggml.eos_token_id".into(), Value::U32(59)),
        ("tokenizer.ggml.eot_token_id".into(), Value::U32(61)),
        ("tokenizer.ggml.add_bos_token".into(), Value::Bool(true)),
    ];

    let w_ty = if o.quant_q8 {
        GgmlType::Q8_0
    } else if o.weight_bf16 {
        GgmlType::BF16
    } else {
        GgmlType::F32
    };

    let mut entries: Vec<(TensorSpec, Vec<u8>)> = Vec::new();
    let mut seed = 500u64;
    let mut add = |name: String, ty: GgmlType, dims: Vec<usize>, scale: f32| {
        seed += 1;
        let n_el: usize = dims.iter().product();
        let vals = if name.ends_with("attn_q_norm.weight") {
            synth_vals(n_el, seed, 0.4).into_iter().map(|v| 3.87 + v).collect()
        } else if name.ends_with("norm.weight") {
            synth_vals(n_el, seed, 0.25).into_iter().map(|v| 1.0 + v).collect()
        } else {
            synth_vals(n_el, seed, scale)
        };
        let bytes = encode_tensor_bytes(&vals, ty);
        entries.push((TensorSpec { name, ty, dims }, bytes));
    };

    add("token_embd.weight".into(), w_ty, vec![d, vocab], 0.8);
    add("output_norm.weight".into(), GgmlType::F32, vec![d], 1.0);
    add("output.weight".into(), w_ty, vec![d, vocab], 1.4);

    for i in 0..n_layers {
        let p = |s: &str| format!("blk.{i}.{s}");
        add(p("attn_norm.weight"), GgmlType::F32, vec![d], 1.0);
        add(p("attn_q.weight"), w_ty, vec![d, h * hd], 0.55);
        add(p("attn_k.weight"), w_ty, vec![d, hkv * hd], 0.55);
        add(p("attn_v.weight"), w_ty, vec![d, hkv * hd], 0.55);
        add(p("attn_output.weight"), w_ty, vec![h * hd, d], 0.55);
        if !(o.omit_q_norm && i == 0) {
            add(p("attn_q_norm.weight"), GgmlType::F32, vec![hd], 1.0);
        }
        add(p("attn_k_norm.weight"), GgmlType::F32, vec![hd], 1.0);
        if !(o.omit_attn_gate && i == 0) {
            add(p("attn_gate.weight"), w_ty, vec![d, h * hd], 0.75);
        }
        add(p("post_attention_norm.weight"), GgmlType::F32, vec![d], 1.0);
        add(p("ffn_norm.weight"), GgmlType::F32, vec![d], 1.0);
        add(p("ffn_gate.weight"), w_ty, vec![d, im], 0.5);
        add(p("ffn_up.weight"), w_ty, vec![d, im], 0.5);
        add(p("ffn_down.weight"), w_ty, vec![im, d], 0.5);
        add(p("post_ffw_norm.weight"), GgmlType::F32, vec![d], 1.0);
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
struct RefMutation {
    skip_emb_norm: bool,
    neox_rope: bool,
    rope_on_global: bool,
    wrong_post_eps: bool,
    skip_attn_gate: bool,
    skip_logit_post: bool,
}

fn linear_rows_f32(lin: &Linear) -> (Vec<f32>, usize, usize) {
    let out = lin.out_features();
    let inp = lin.in_features();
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
        Projections::Grouped { groups, count } => {
            let mut slots = vec![None; *count];
            for (layer, meta) in groups {
                let (all, _, inp) = linear_rows_f32(layer);
                let mut off = 0usize;
                for &(idx, sz) in meta {
                    let sub = all[off * inp..(off + sz) * inp].to_vec();
                    off += sz;
                    slots[idx] = Some((sub, sz, inp));
                }
            }
            slots.into_iter().map(Option::unwrap).collect()
        }
    }
}

fn matmul_lin_ref(x: &[f32], t: usize, w_out_in: &[f32], out: usize, inp: usize) -> Vec<f32> {
    // Transpose w [out, inp] -> w_t [inp, out] for reference::linalg::matmul([t, inp], [inp, out])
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

/// Pure scalar `reference` crate evaluation of `LlamaModel` with `MuseExtra` (`F32` stream),
/// supporting intentional non-equivalent mutations to prove contract sensitivity.
fn run_muse_scalar_reference(m: &LlamaModel, tokens: &[u32], mut_cfg: RefMutation) -> Vec<f32> {
    let c = &m.config;
    let mu = m.muse.as_ref().unwrap();
    let t = tokens.len();
    let (d, h, hkv, hd, v) = (c.hidden_size, c.num_heads, c.num_kv_heads, c.head_dim, c.vocab_size);
    let qd = h * hd;
    let kvd = hkv * hd;
    let post_eps = if mut_cfg.wrong_post_eps { c.rms_norm_eps } else { mu.config.post_norm_eps };

    let (emb_w, _, _) = linear_rows_f32(m.embed.linear());
    let mut x = Vec::with_capacity(t * d);
    for &tok in tokens {
        let row = tok as usize;
        x.extend_from_slice(&emb_w[row * d..(row + 1) * d]);
    }
    if !mut_cfg.skip_emb_norm {
        let ones = vec![1.0f32; d];
        x = rms_rows_ref(&x, t, d, &ones, c.rms_norm_eps);
    }

    let (cos_tab, sin_tab) = reference::rope::scaled_tables(0, t, hd, mu.config.rope_freq_base_swa, &c.rope_scaling, t as u64);

    for (i, (blk, ml)) in m.layers.iter().zip(&mu.layers).enumerate() {
        let in_w = blk.input_norm.weight.to_vec().unwrap();
        let h_in = rms_rows_ref(&x, t, d, &in_w, c.rms_norm_eps);

        let Mixer::Attention(a) = &blk.mixer else { panic!("expected attention") };
        let qkv_ws = proj_parts_f32(&a.qkv);
        let mut q = matmul_lin_ref(&h_in, t, &qkv_ws[0].0, qd, d);
        let mut k = matmul_lin_ref(&h_in, t, &qkv_ws[1].0, kvd, d);
        let v_proj = matmul_lin_ref(&h_in, t, &qkv_ws[2].0, kvd, d);

        let qn_w = a.q_norm.as_ref().unwrap().weight.to_vec().unwrap();
        let kn_w = a.k_norm.as_ref().unwrap().weight.to_vec().unwrap();
        q = rms_rows_ref(&q, t * h, hd, &qn_w, c.rms_norm_eps);
        k = rms_rows_ref(&k, t * hkv, hd, &kn_w, c.rms_norm_eps);

        let is_swa = mu.config.is_swa[i];
        let do_rope = if mut_cfg.rope_on_global { true } else { is_swa };
        let traditional = !mut_cfg.neox_rope;
        if do_rope {
            let half = hd / 2;
            for pos in 0..t {
                let cs = &cos_tab[pos * half..(pos + 1) * half];
                let sn = &sin_tab[pos * half..(pos + 1) * half];
                for hh in 0..h {
                    let base = (pos * h + hh) * hd;
                    let rot = reference::rope::rotate(&q[base..base + hd], cs, sn, hd, traditional);
                    q[base..base + hd].copy_from_slice(&rot);
                }
                for hh in 0..hkv {
                    let base = (pos * hkv + hh) * hd;
                    let rot = reference::rope::rotate(&k[base..base + hd], cs, sn, hd, traditional);
                    k[base..base + hd].copy_from_slice(&rot);
                }
            }
        }

        let window = if is_swa || mut_cfg.rope_on_global { mu.config.sliding_window as u32 } else { 0 };
        let scale = 1.0 / (hd as f32).sqrt();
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
                dt: reference::dtype::Dtype::F32,
            };
            for pos in 0..t {
                let qb = (pos * h + hh) * hd;
                let row = reference::attention::attention_row(&spec, &q[qb..qb + hd], &k_head, &v_head, pos);
                let ob = (pos * h + hh) * hd;
                attn_out[ob..ob + hd].copy_from_slice(&row);
            }
        }

        let attn_gated = if mut_cfg.skip_attn_gate {
            attn_out
        } else {
            let gw = match &ml.attn_gate {
                Some(ag) => linear_rows_f32(ag).0,
                None => qkv_ws[3].0.clone(),
            };
            let g_raw = matmul_lin_ref(&h_in, t, &gw, qd, d);
            reference::muse::attn_gate_row(&attn_out, &g_raw, reference::dtype::Dtype::F32)
        };

        let (ow, _, _) = linear_rows_f32(&a.o);
        let yo = matmul_lin_ref(&attn_gated, t, &ow, d, qd);
        let pan_w = ml.post_attn_norm.weight.to_vec().unwrap();
        let yo_n = rms_rows_ref(&yo, t, d, &pan_w, post_eps);
        for (xi, &dy) in x.iter_mut().zip(&yo_n) {
            *xi = reference::ops::add(*xi, dy);
        }

        let ffn_nw = blk.post_attn_norm.weight.to_vec().unwrap();
        let hf = rms_rows_ref(&x, t, d, &ffn_nw, c.rms_norm_eps);
        let FeedForward::Dense(mlp) = &blk.mlp else { panic!("expected dense FFN") };
        let gu_ws = proj_parts_f32(&mlp.gate_up);
        let im = gu_ws[0].1;
        let gate_f = matmul_lin_ref(&hf, t, &gu_ws[0].0, im, d);
        let up_f = matmul_lin_ref(&hf, t, &gu_ws[1].0, im, d);
        let swiglu: Vec<f32> = gate_f
            .iter()
            .zip(&up_f)
            .map(|(&g, &u)| reference::elementwise::swiglu_f32(g, u))
            .collect();
        let (dw, _, _) = linear_rows_f32(&mlp.down);
        let yf = matmul_lin_ref(&swiglu, t, &dw, d, im);
        let pfn_w = ml.post_ffn_norm.weight.to_vec().unwrap();
        let yf_n = rms_rows_ref(&yf, t, d, &pfn_w, post_eps);
        for (xi, &dy) in x.iter_mut().zip(&yf_n) {
            *xi = reference::ops::add(*xi, dy);
        }
    }

    let out_nw = m.norm.weight.to_vec().unwrap();
    let h_out = rms_rows_ref(&x, t, d, &out_nw, c.rms_norm_eps);
    let (hw, _, _) = linear_rows_f32(m.lm_head.as_ref().unwrap());
    let raw_logits = matmul_lin_ref(&h_out, t, &hw, v, d);
    if mut_cfg.skip_logit_post {
        raw_logits
    } else {
        reference::muse::post_logits_row(&raw_logits, mu.config.logit_scale, mu.config.final_logit_softcapping, reference::dtype::Dtype::F32)
    }
}

#[test]
fn muse_glimmer_gpu_eq_cpu_eq_reference_and_mutations() {
    let tmp = TmpPath::dir("rustmlx_muse", "test");
    let gguf_q8 = tmp.join("muse_q8.gguf");
    write_synth_muse_gguf(&gguf_q8, &SynthMuseOpts::default());

    // 6 tokens > sliding_window (3), exercising SWA eviction on layers 0..3 and global NoPE on layer 3
    let tokens = [4u32, 17, 29, 8, 42, 13];

    let m_gpu = Gguf::open(&gguf_q8, Device::Gpu).unwrap().load_model().unwrap();
    let m_cpu = Gguf::open(&gguf_q8, Device::Cpu).unwrap().load_model().unwrap();

    // 1a. F32 GGUF: GPU == CPU == pure scalar `reference` crate (0-ULP) + 6 non-equivalent mutations
    let gguf_f32 = tmp.join("muse_f32.gguf");
    write_synth_muse_gguf(&gguf_f32, &SynthMuseOpts { quant_q8: false, weight_bf16: false, ..Default::default() });
    let mf_gpu = Gguf::open(&gguf_f32, Device::Gpu).unwrap().load_model().unwrap();
    let mf_cpu = Gguf::open(&gguf_f32, Device::Cpu).unwrap().load_model().unwrap();
    let lf_gpu = mf_gpu.logits_from_hidden(&mf_gpu.hidden_states(&tokens).unwrap()).unwrap().to_vec().unwrap();
    let lf_cpu = mf_cpu.logits_from_hidden(&mf_cpu.hidden_states(&tokens).unwrap()).unwrap().to_vec().unwrap();
    let log_ref = run_muse_scalar_reference(&mf_cpu, &tokens, RefMutation::default());
    assert_eq!(bits(&lf_gpu), bits(&lf_cpu), "Muse-Glimmer F32 GPU != CPU");
    assert_eq!(bits(&lf_gpu), bits(&log_ref), "Muse-Glimmer F32 != pure scalar reference");

    // 1b. Quantised Q8_0 GGUF: cacheless hidden_states -> logits_from_hidden: GPU == CPU (0-ULP)
    let log_gpu = m_gpu.logits_from_hidden(&m_gpu.hidden_states(&tokens).unwrap()).unwrap().to_vec().unwrap();
    let log_cpu = m_cpu.logits_from_hidden(&m_cpu.hidden_states(&tokens).unwrap()).unwrap().to_vec().unwrap();
    assert_eq!(bits(&log_gpu), bits(&log_cpu), "Muse-Glimmer Q8_0 cacheless GPU != CPU");

    // 2. Cached one-shot, chunked (chunk = 2), and 1-by-1 decode with F32 KV store == cacheless 0-ULP
    let f32_kv = KvCacheConfig { store_dtype: Some(Dtype::F32), ..Default::default() };
    let mut ca_one = m_gpu.new_cache_with(f32_kv).unwrap();
    let log_one = m_gpu.forward(&tokens, &mut ca_one, false).unwrap().to_vec().unwrap();
    assert_eq!(bits(&log_one), bits(&log_gpu), "one-shot cached != cacheless");

    let mut ca_chunk = m_gpu
        .new_cache_with(KvCacheConfig { store_dtype: Some(Dtype::F32), prefill_chunk: Some(2), ..Default::default() })
        .unwrap();
    let log_chunk = m_gpu.forward(&tokens, &mut ca_chunk, false).unwrap().to_vec().unwrap();
    assert_eq!(bits(&log_chunk), bits(&log_gpu), "chunked prefill != cacheless");

    let mut ca_dec = m_gpu.new_cache_with(f32_kv).unwrap();
    let mut dec_all = Vec::new();
    for &tk in &tokens {
        dec_all.extend(m_gpu.forward(&[tk], &mut ca_dec, false).unwrap().to_vec().unwrap());
    }
    assert_eq!(bits(&dec_all), bits(&log_gpu), "token-by-token decode != cacheless");

    // Default bf16 KV cache + Flash attention: GPU == CPU 0-ULP
    let mut ca_bf16_g = m_gpu.new_cache();
    let mut ca_bf16_c = m_cpu.new_cache();
    let bf_g = m_gpu.forward(&tokens, &mut ca_bf16_g, true).unwrap().to_vec().unwrap();
    let bf_c = m_cpu.forward(&tokens, &mut ca_bf16_c, true).unwrap().to_vec().unwrap();
    assert_eq!(bits(&bf_g), bits(&bf_c), "default bf16 KV GPU != CPU");

    let mut m_fl_g = Gguf::open(&gguf_q8, Device::Gpu).unwrap().load_model().unwrap();
    let mut m_fl_c = Gguf::open(&gguf_q8, Device::Cpu).unwrap().load_model().unwrap();
    m_fl_g.attn_impl = AttnImpl::Flash;
    m_fl_c.attn_impl = AttnImpl::Flash;
    let fl_g = m_fl_g.forward(&tokens, &mut m_fl_g.new_cache(), false).unwrap().to_vec().unwrap();
    let fl_c = m_fl_c.forward(&tokens, &mut m_fl_c.new_cache(), false).unwrap().to_vec().unwrap();
    assert_eq!(bits(&fl_g), bits(&fl_c), "Flash SWA+global GPU != CPU");

    // BF16 weights + --f32-residual: GPU == CPU 0-ULP
    let gguf_bf16 = tmp.join("muse_bf16.gguf");
    write_synth_muse_gguf(&gguf_bf16, &SynthMuseOpts { quant_q8: false, weight_bf16: true, ..Default::default() });
    for f32_res in [false, true] {
        let opts = GgufLoadOptions { f32_residual: f32_res, ..Default::default() };
        let mg = Gguf::open(&gguf_bf16, Device::Gpu).unwrap().load_model_with(opts).unwrap();
        let mc = Gguf::open(&gguf_bf16, Device::Cpu).unwrap().load_model_with(opts).unwrap();
        let yg = mg.forward(&tokens, &mut mg.new_cache(), false).unwrap().astype(Dtype::F32).to_vec().unwrap();
        let yc = mc.forward(&tokens, &mut mc.new_cache(), false).unwrap().astype(Dtype::F32).to_vec().unwrap();
        assert_eq!(bits(&yg), bits(&yc), "BF16 (f32_residual={f32_res}) GPU != CPU");
    }

    // 3. Six non-equivalent mutation checks
    let mutations = [
        ("skip_emb_norm", RefMutation { skip_emb_norm: true, ..Default::default() }),
        ("neox_rope", RefMutation { neox_rope: true, ..Default::default() }),
        ("rope_on_global", RefMutation { rope_on_global: true, ..Default::default() }),
        ("wrong_post_eps", RefMutation { wrong_post_eps: true, ..Default::default() }),
        ("skip_attn_gate", RefMutation { skip_attn_gate: true, ..Default::default() }),
        ("skip_logit_post", RefMutation { skip_logit_post: true, ..Default::default() }),
    ];
    for (name, mc) in mutations {
        let mutated = run_muse_scalar_reference(&mf_cpu, &tokens, mc);
        assert_ne!(bits(&mutated), bits(&lf_gpu), "mutation {name} was not caught!");
    }
}

#[test]
fn muse_glimmer_qlora_gpu_eq_cpu_chunked_loss_and_peft_roundtrip() {
    let tmp = TmpPath::dir("rustmlx_muse", "lora");
    let gguf_q8 = tmp.join("muse_q8.gguf");
    write_synth_muse_gguf(&gguf_q8, &SynthMuseOpts::default());

    let mut m_gpu = Gguf::open(&gguf_q8, Device::Gpu).unwrap().load_model().unwrap();
    let mut m_cpu = Gguf::open(&gguf_q8, Device::Cpu).unwrap().load_model().unwrap();

    let tokens = [58u32, 62, 12, 63, 7, 19, 61, 62, 23, 63, 31, 44, 61];
    let mask = completion_mask(10, tokens.len());

    let base_log = m_gpu.logits_from_hidden(&m_gpu.hidden_states(&tokens).unwrap()).unwrap().to_vec().unwrap();
    let frozen_before: Vec<Vec<u32>> = base_arrays(&m_gpu).iter().map(|a| a.to_bits().unwrap()).collect();

    let lcfg = LoraConfig { r: 4, alpha: 8.0, seed: 77, ..LoraConfig::all_linear() };
    let ad_gpu = LoraAdapter::new(&m_gpu, lcfg.clone()).unwrap();
    let ad_cpu = LoraAdapter::new(&m_cpu, lcfg).unwrap();
    // 4 layers * 8 modules (Q, K, V, O, Gate, Up, Down, AttnGate) * 2 (A, B) = 64 tensors
    assert_eq!(ad_gpu.params().len(), 4 * 8 * 2);
    assert!(ad_gpu.get(0, Module::AttnGate).is_some());

    m_gpu.adapter = Some(ad_gpu);
    m_cpu.adapter = Some(ad_cpu);

    // B = 0 invariant: adapted logits == base logits 0-ULP
    let zero_log = m_gpu.logits_from_hidden(&m_gpu.hidden_states(&tokens).unwrap()).unwrap().to_vec().unwrap();
    assert_eq!(bits(&zero_log), bits(&base_log), "B=0 adapter changed Muse-Glimmer logits");

    // Chunked loss (chunk = 1) == unchunked loss (chunk = 128) through logit_scale + softcap_f32
    LOSS_CHUNK_ROWS_FORCE.store(0, Ordering::Relaxed);
    let l_unchunked = lora_loss(&m_gpu, &tokens, &mask).unwrap().to_vec().unwrap();
    LOSS_CHUNK_ROWS_FORCE.store(1, Ordering::Relaxed);
    let l_chunked = lora_loss(&m_gpu, &tokens, &mask).unwrap().to_vec().unwrap();
    LOSS_CHUNK_ROWS_FORCE.store(0, Ordering::Relaxed);
    assert_eq!(bits(&l_chunked), bits(&l_unchunked), "chunked != unchunked softcapped loss");

    // 5 AdamW QLoRA steps: GPU == CPU 0-ULP at every step and loss decreases
    let mut tr_gpu = LoraTrainer::new(&m_gpu, 3e-3, 0.01).unwrap();
    let mut tr_cpu = LoraTrainer::new(&m_cpu, 3e-3, 0.01).unwrap();
    let mut losses = Vec::new();
    for step in 0..5 {
        LOSS_CHUNK_ROWS_FORCE.store(if step % 2 == 1 { 2 } else { 0 }, Ordering::Relaxed);
        let sg = tr_gpu.step(&mut m_gpu, &tokens, &mask).unwrap();
        let sc = tr_cpu.step(&mut m_cpu, &tokens, &mask).unwrap();
        LOSS_CHUNK_ROWS_FORCE.store(0, Ordering::Relaxed);
        assert_eq!(sg.loss.to_bits(), sc.loss.to_bits(), "step {step} loss GPU != CPU");
        assert_eq!(sg.grad_norm.to_bits(), sc.grad_norm.to_bits(), "step {step} grad_norm GPU != CPU");
        losses.push(sg.loss);
    }
    assert!(losses[4] < losses[0], "QLoRA loss did not decrease: {losses:?}");

    for (pg, pc) in m_gpu.adapter.as_ref().unwrap().params().iter().zip(m_cpu.adapter.as_ref().unwrap().params()) {
        assert_eq!(bits(&pg.to_vec().unwrap()), bits(&pc.to_vec().unwrap()), "trained adapter param GPU != CPU");
    }

    // Frozen base weights untouched
    let frozen_after: Vec<Vec<u32>> = base_arrays(&m_gpu).iter().map(|a| a.to_bits().unwrap()).collect();
    assert_eq!(frozen_before, frozen_after, "frozen base weights mutated during QLoRA");

    // PEFT save + reload round-trip preserves adapted logits 0-ULP (including self_attn.gate_proj)
    let trained_log = m_gpu.logits_from_hidden(&m_gpu.hidden_states(&tokens).unwrap()).unwrap().to_vec().unwrap();
    assert_ne!(bits(&trained_log), bits(&base_log));
    let ad_dir = tmp.join("peft_out");
    m_gpu.adapter.as_ref().unwrap().save(&ad_dir).unwrap();
    let st = rustmlx::safetensors::SafeTensors::open(ad_dir.join("adapter_model.safetensors"), Device::Cpu).unwrap();
    assert!(st.names().any(|n| n == "base_model.model.model.language_model.layers.0.self_attn.gate_proj.lora_A.weight"));

    let mut m_reload = Gguf::open(&gguf_q8, Device::Gpu).unwrap().load_model().unwrap();
    LoraAdapter::load_into(&ad_dir, &mut m_reload).unwrap();
    let reload_log = m_reload.logits_from_hidden(&m_reload.hidden_states(&tokens).unwrap()).unwrap().to_vec().unwrap();
    assert_eq!(bits(&reload_log), bits(&trained_log), "PEFT reload logits != trained logits");
}

#[test]
fn muse_glimmer_fail_closed_and_residual_tapping() {
    let tmp = TmpPath::dir("rustmlx_muse", "fc");

    // Missing attn_gate.weight -> fail closed
    let bad_gate = tmp.join("bad_gate.gguf");
    write_synth_muse_gguf(&bad_gate, &SynthMuseOpts { omit_attn_gate: true, ..Default::default() });
    assert!(Gguf::open(&bad_gate, Device::Cpu).unwrap().load_model().is_err());

    // Missing attn_q_norm.weight -> fail closed
    let bad_qn = tmp.join("bad_qn.gguf");
    write_synth_muse_gguf(&bad_qn, &SynthMuseOpts { omit_q_norm: true, ..Default::default() });
    assert!(Gguf::open(&bad_qn, Device::Cpu).unwrap().load_model().is_err());

    let ok_path = tmp.join("ok.gguf");
    write_synth_muse_gguf(&ok_path, &SynthMuseOpts::default());
    let mut m_gpu = Gguf::open(&ok_path, Device::Gpu).unwrap().load_model().unwrap();
    let m_cpu = Gguf::open(&ok_path, Device::Cpu).unwrap().load_model().unwrap();

    // KV window / quant overrides refused on per-layer SWA Muse-Glimmer
    assert!(matches!(
        m_gpu.new_cache_with(KvCacheConfig { window: Some(4), ..Default::default() }),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        m_gpu.new_cache_with(KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() }),
        Err(Error::Unsupported(_))
    ));

    // merge_into, norm modules_to_save, FullTrainer, and ImatrixCollector refuse fail-closed
    let ad = LoraAdapter::new(&m_gpu, LoraConfig::default()).unwrap();
    assert!(matches!(ad.merge_into(&mut m_gpu, None), Err(Error::Unsupported(_))));
    let norm_cfg = LoraConfig { modules_to_save: vec!["input_layernorm".into()], ..LoraConfig::default() };
    assert!(matches!(LoraAdapter::new(&m_gpu, norm_cfg), Err(Error::Unsupported(_))));
    assert!(matches!(FullTrainer::new(&m_gpu, FullTrainConfig::default()), Err(Error::Unsupported(_))));
    assert!(matches!(ImatrixCollector::new(&m_gpu, &CollectOptions::default()), Err(Error::Unsupported(_))));

    // Residual tapping (`hidden_states_at`) works and is 0-ULP GPU == CPU
    let toks = [2u32, 9, 15, 21];
    let tap_g = m_gpu.hidden_states_at(&toks, &[0, 3]).unwrap();
    let tap_c = m_cpu.hidden_states_at(&toks, &[0, 3]).unwrap();
    for (ag, ac) in tap_g.iter().zip(&tap_c) {
        assert_eq!(bits(&ag.to_vec().unwrap()), bits(&ac.to_vec().unwrap()));
    }
}

/// An image's projector rows replace the embedding rows of its media ids before the post-embedding
/// norm: a prompt whose image rows are copies of three token embeddings gives the logits of
/// those three tokens, bit for bit (a missing replacement or one after the norm differs).
#[test]
fn muse_image_rows_stand_in_for_embedding_rows() {
    use rustmlx::vision::ImageEmbedding;
    use rustmlx::vision::media::MediaStore;
    let tmp = TmpPath::dir("rustmlx_muse", "media");
    let path = tmp.join("muse_f32.gguf");
    write_synth_muse_gguf(&path, &SynthMuseOpts { quant_q8: false, weight_bf16: false, ..Default::default() });
    let mut m = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
    let rows = m.embed.forward(&[20, 21, 22], Device::Gpu).unwrap().try_astype(Dtype::F32).unwrap();
    let store = std::sync::Arc::new(MediaStore::new(9, 1 << 20));
    let entry = store.get_or_encode([7; 32], || Ok(ImageEmbedding { embeds: rows, nx: 3, ny: 1 })).unwrap();
    m.media = Some(store);
    let with_image: Vec<u32> = [4, 17].into_iter().chain(entry.token_ids()).chain([8]).collect();
    let as_text = [4u32, 17, 20, 21, 22, 8];
    let a = m.logits_from_hidden(&m.hidden_states(&with_image).unwrap()).unwrap().to_vec().unwrap();
    let b = m.logits_from_hidden(&m.hidden_states(&as_text).unwrap()).unwrap().to_vec().unwrap();
    assert_eq!(bits(&a), bits(&b));
    let other = [4u32, 17, 23, 21, 22, 8];
    let c = m.logits_from_hidden(&m.hidden_states(&other).unwrap()).unwrap().to_vec().unwrap();
    assert_ne!(bits(&a), bits(&c));
}

/// The Fast tier fuses each layer's norm / add / norm (`Prim::FastNormAddNorm`) for decode rows, and chains the closing pair
/// into the next layer's input norm when nothing reads the residual in between. Each variant stays within round-off of the
/// exact tier and the graph holds the expected number of fused nodes (7 of 4 layers: 4 + 3 chained; 4 when a steer hook or a
/// tap needs the residual; none past 16 rows).
#[test]
fn muse_glimmer_fast_decode_chains_norm_pairs_within_roundoff_of_exact() {
    let tmp = TmpPath::dir("rustmlx_muse", "fast");
    let path = tmp.join("muse_fast.gguf");
    write_synth_muse_gguf(&path, &SynthMuseOpts { quant_q8: false, weight_bf16: true, ..Default::default() });
    let tokens: Vec<u32> = (0..24u32).map(|i| (i * 7 + 4) % 58).collect();
    let fused = |a: &rustmlx::Array| rustmlx::graph_stats(&[a]).into_iter().find(|(n, _)| n == "FastNormAddNorm").map_or(0, |(_, c)| c);
    let steer = || {
        let dir = rustmlx::Array::from_slice(&(0..32).map(|i| (i as f32 * 0.37).sin() * 0.1).collect::<Vec<f32>>(), &[32], Device::Gpu).unwrap();
        rustmlx::steer::ResidualSteer::add_direction(1, rustmlx::steer::PositionTarget::All, dir, 0.5).unwrap()
    };
    let close = |f: &[f32], e: &[f32], what: &str| {
        let scale = e.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        for (i, (a, b)) in f.iter().zip(e).enumerate() {
            assert!((a - b).abs() <= 0.02 * scale, "{what} logit {i}: fast {a} vs exact {b} (scale {scale})");
        }
    };
    for (what, with_steer, rows_prefill, want_fused) in [("decode", false, 3usize, 7usize), ("steer", true, 3, 4), ("long prefill", false, 20, 0)] {
        let run = |mode: rustmlx::ExecMode| -> (Vec<f32>, usize) {
            let mut m = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
            m.exec_mode = mode;
            if with_steer {
                m.steer = Some(steer());
            }
            let mut ca = m.new_cache_with(KvCacheConfig::default()).unwrap();
            let pre = m.forward(&tokens[..rows_prefill], &mut ca, true).unwrap();
            let mut count = fused(&pre);
            let mut out = pre.to_vec().unwrap();
            for &t in &tokens[rows_prefill..rows_prefill + 4] {
                let step = m.forward(&[t], &mut ca, true).unwrap();
                if want_fused > 0 {
                    count = count.max(fused(&step));
                }
                out.extend(step.to_vec().unwrap());
            }
            (out, count)
        };
        let ((fast, nf), (exact, ne)) = (run(rustmlx::ExecMode::Fast), run(rustmlx::ExecMode::Exact));
        assert_eq!(ne, 0, "{what}: the exact tier fuses nothing");
        assert_eq!(nf, if rows_prefill > 16 { 0 } else { want_fused }, "{what}: fused norm pairs in the Fast graph");
        close(&fast, &exact, what);
    }
    // a tapped forward (the closing pairs must not swallow the tapped residual)
    let m_fast = {
        let mut m = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
        m.exec_mode = rustmlx::ExecMode::Fast;
        m
    };
    let m_exact = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
    let (tf, te) = (m_fast.hidden_states_at(&tokens[..3], &[0, 2]).unwrap(), m_exact.hidden_states_at(&tokens[..3], &[0, 2]).unwrap());
    assert_eq!(fused(&tf[1]), 3, "tapped: the attention pairs of layers 0..=2 only");
    for (a, b) in tf.iter().zip(&te) {
        close(&a.to_vec().unwrap(), &b.to_vec().unwrap(), "tapped");
    }
}

/// With a head size the decode kernels take (64), the Fast tier folds each layer's attention gate into the split-K reduce
/// (`FastFlashDecodeGated`, 4 nodes in a 4-layer decode step) and stays within round-off of the exact tier.
#[test]
fn muse_glimmer_fast_decode_folds_the_attention_gate() {
    let tmp = TmpPath::dir("rustmlx_muse", "gate");
    let path = tmp.join("muse_hd64.gguf");
    write_synth_muse_gguf(&path, &SynthMuseOpts { quant_q8: false, weight_bf16: true, head_dim: 64, ..Default::default() });
    let tokens = [4u32, 17, 29, 8, 42, 13, 5, 21];
    let run = |mode: rustmlx::ExecMode| -> (Vec<f32>, usize) {
        let mut m = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
        m.exec_mode = mode;
        let mut ca = m.new_cache_with(KvCacheConfig::default()).unwrap();
        m.forward(&tokens[..3], &mut ca, true).unwrap().to_vec().unwrap();
        let (mut out, mut folded) = (vec![], 0);
        for &t in &tokens[3..] {
            let step = m.forward(&[t], &mut ca, true).unwrap();
            folded = folded.max(rustmlx::graph_stats(&[&step]).into_iter().find(|(n, _)| n == "FastFlashDecodeGated").map_or(0, |(_, c)| c));
            out.extend(step.to_vec().unwrap());
        }
        (out, folded)
    };
    let ((fast, nf), (exact, ne)) = (run(rustmlx::ExecMode::Fast), run(rustmlx::ExecMode::Exact));
    let scale = exact.iter().fold(0.0f32, |a, v| a.max(v.abs()));
    assert_eq!((nf, ne), (4, 0), "gated decode nodes per step (Fast, Exact)");
    for (i, (f, e)) in fast.iter().zip(&exact).enumerate() {
        assert!((f - e).abs() <= 0.05 * scale, "logit {i}: fast {f} vs exact {e} (scale {scale})");
    }
}
