#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Inkling 2 (`inkling2` / `inkling2_loop`) T2 bit-exactness (`GPU == CPU == reference`),
//! cache/chunk/decode equivalence, non-equivalent mutation checks, `"inkling2"` GGUF tokenizer,
//! and fail-closed loader/subsystem refusal tests (`docs/FP_CONTRACT_INKLING2.md`).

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

#[test]
fn primitives_gpu_eq_cpu_eq_reference() {
    let specials = [
        0.0f32,
        -0.0,
        1e-20,
        -1e-20,
        0.3125,
        -0.3125,
        0.624_999_9,
        0.625,
        -0.625,
        1.5,
        -3.25,
        18.0,
        -50.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let mut xs = specials.to_vec();
    xs.extend(synth_vals(257, 11, 12.0));

    let gpu_x = Array::from_slice(&xs, &[xs.len()], Device::Gpu).unwrap();
    let cpu_x = Array::from_slice(&xs, &[xs.len()], Device::Cpu).unwrap();
    let got_gpu = tanh_f32(&gpu_x).unwrap().to_vec().unwrap();
    let got_cpu = tanh_f32(&cpu_x).unwrap().to_vec().unwrap();
    let want_ref: Vec<f32> = xs.iter().map(|&v| reference::inkling2::tanh_f32(v)).collect();
    assert_eq!(bits(&got_gpu), bits(&got_cpu), "tanh_f32 GPU != CPU");
    assert_eq!(bits(&got_gpu), bits(&want_ref), "tanh_f32 != reference");

    // softcap_f32 & situ_f32
    let gs = synth_vals(128, 22, 9.0);
    let us = synth_vals(128, 33, 40.0);
    let g_gpu = Array::from_slice(&gs, &[16, 8], Device::Gpu).unwrap();
    let u_gpu = Array::from_slice(&us, &[16, 8], Device::Gpu).unwrap();
    let g_cpu = Array::from_slice(&gs, &[16, 8], Device::Cpu).unwrap();
    let u_cpu = Array::from_slice(&us, &[16, 8], Device::Cpu).unwrap();
    let situ_g = situ_f32(&g_gpu, &u_gpu, 4.0, 25.0).unwrap().to_vec().unwrap();
    let situ_c = situ_f32(&g_cpu, &u_cpu, 4.0, 25.0).unwrap().to_vec().unwrap();
    let situ_r: Vec<f32> = gs
        .iter()
        .zip(&us)
        .map(|(&g, &u)| reference::inkling2::situ_f32(g, u, 4.0, 25.0))
        .collect();
    assert_eq!(bits(&situ_g), bits(&situ_c), "situ_f32 GPU != CPU");
    assert_eq!(bits(&situ_g), bits(&situ_r), "situ_f32 != reference");

    let sc_g = softcap_f32(&g_gpu, 30.0).unwrap().to_vec().unwrap();
    let sc_r: Vec<f32> = gs.iter().map(|&g| reference::inkling2::softcap_f32(g, 30.0)).collect();
    assert_eq!(bits(&sc_g), bits(&sc_r), "softcap_f32 != reference");

    // l2_clip_f32 (with and without per-channel scale)
    let raw = synth_vals(2 * 3 * 4 * 16, 44, 8.0);
    let scl = synth_vals(4 * 16, 55, 2.5);
    let x_g = Array::from_slice(&raw, &[2, 3, 4, 16], Device::Gpu).unwrap();
    let s_g = Array::from_slice(&scl, &[4, 16], Device::Gpu).unwrap();
    let x_c = Array::from_slice(&raw, &[2, 3, 4, 16], Device::Cpu).unwrap();
    let s_c = Array::from_slice(&scl, &[4, 16], Device::Cpu).unwrap();
    let cl_g = l2_clip_f32(&x_g, Some(&s_g), 5.5).unwrap().to_vec().unwrap();
    let cl_c = l2_clip_f32(&x_c, Some(&s_c), 5.5).unwrap().to_vec().unwrap();
    let mut cl_r = Vec::with_capacity(raw.len());
    for (idx, row) in raw.as_chunks::<16>().0.iter().enumerate() {
        let h = idx % 4;
        cl_r.extend(reference::inkling2::l2_clip_row(row, Some(&scl[h * 16..(h + 1) * 16]), 5.5));
    }
    assert_eq!(bits(&cl_g), bits(&cl_c), "l2_clip GPU != CPU");
    assert_eq!(bits(&cl_g), bits(&cl_r), "l2_clip != reference");

    // depth_mix across 3 saved blocks + cur with Q = 3 queries
    let d = 32;
    let b0 = synth_vals(d, 61, 1.2);
    let b1 = synth_vals(d, 62, 1.2);
    let b2 = synth_vals(d, 63, 1.2);
    let cur = synth_vals(d, 64, 1.2);
    let q = synth_vals(3 * d, 65, 0.8);
    for (dt, r_dt) in [(Dtype::F32, reference::dtype::Dtype::F32), (Dtype::BF16, reference::dtype::Dtype::BF16)] {
        let mk = |dev: Device| -> Vec<f32> {
            let blks: Vec<Array> = [&b0, &b1, &b2]
                .iter()
                .map(|v| Array::from_slice(v, &[1, 1, d], dev).unwrap().try_astype(dt).unwrap())
                .collect();
            let c_a = Array::from_slice(&cur, &[1, 1, d], dev).unwrap().try_astype(dt).unwrap();
            let q_a = Array::from_slice(&q, &[3, d], dev).unwrap();
            let u_a = Array::from_slice(&vec![1.0f32; d], &[d], dev).unwrap();
            depth_mix(&blks, &c_a, &q_a, &u_a, MatmulImpl::Exact)
                .unwrap()
                .try_astype(Dtype::F32)
                .unwrap()
                .to_vec()
                .unwrap()
        };
        let mg = mk(Device::Gpu);
        let mc = mk(Device::Cpu);
        let round_vec = |v: &[f32]| -> Vec<f32> { v.iter().map(|&x| r_dt.load(r_dt.store(x))).collect() };
        let (rb0, rb1, rb2, rcur) = (round_vec(&b0), round_vec(&b1), round_vec(&b2), round_vec(&cur));
        let mr = reference::inkling2::depth_mix_token(&[&rb0, &rb1, &rb2], &rcur, &q, 3, r_dt);
        assert_eq!(bits(&mg), bits(&mc), "depth_mix {dt:?} GPU != CPU");
        assert_eq!(bits(&mg), bits(&mr), "depth_mix {dt:?} != reference");
    }

    // shortconv (static & dynamic)
    let (k_conv, c, h_kv, t) = (4, 16, 2, 5);
    let past = synth_vals((k_conv - 1) * c, 71, 0.7);
    let cur_s = synth_vals(t * c, 72, 1.1);
    let w_s = synth_vals(c * k_conv, 73, 0.5);
    let dyn_s = synth_vals(t * h_kv * k_conv, 74, 0.4);
    for with_dyn in [false, true] {
        let run_dev = |dev: Device| -> (Vec<f32>, Vec<f32>) {
            let p_a = Array::from_slice(&past, &[1, k_conv - 1, c], dev).unwrap();
            let c_a = Array::from_slice(&cur_s, &[1, t, c], dev).unwrap();
            let sw = ShortConvWeight::from_weight(&Array::from_slice(&w_s, &[c, k_conv], dev).unwrap()).unwrap();
            let d_a = with_dyn.then(|| Array::from_slice(&dyn_s, &[1, t, h_kv, k_conv], dev).unwrap());
            let (y, np) = shortconv(&p_a, &c_a, &sw, d_a.as_ref()).unwrap();
            (y.to_vec().unwrap(), np.to_vec().unwrap())
        };
        let (yg, pg) = run_dev(Device::Gpu);
        let (yc, pc) = run_dev(Device::Cpu);
        let (yr, pr) = reference::inkling2::shortconv_seq(
            &past,
            &cur_s,
            &w_s,
            with_dyn.then_some((&dyn_s[..], h_kv)),
            k_conv,
            c,
            reference::dtype::Dtype::F32,
        );
        assert_eq!(bits(&yg), bits(&yc), "shortconv dyn={with_dyn} GPU != CPU");
        assert_eq!(bits(&pg), bits(&pc), "shortconv past dyn={with_dyn} GPU != CPU");
        assert_eq!(bits(&yg), bits(&yr), "shortconv dyn={with_dyn} != reference");
        assert_eq!(bits(&pg), bits(&pr), "shortconv past dyn={with_dyn} != reference");
    }

    // loop_control
    let rank = 4;
    let lc_cur = synth_vals(2 * d, 81, 1.3);
    let lc_msg = synth_vals(2 * d, 82, 1.1);
    let w_dn = synth_vals(rank * 2 * d, 83, 0.3);
    let w_gn = synth_vals(d * rank, 84, 0.4);
    let w_fg = synth_vals(d * rank, 85, 0.4);
    let run_ctrl = |dev: Device| -> Vec<f32> {
        let ca = Array::from_slice(&lc_cur, &[1, 2, d], dev).unwrap();
        let ma = Array::from_slice(&lc_msg, &[1, 2, d], dev).unwrap();
        let ud = Array::from_slice(&vec![1.0f32; d], &[d], dev).unwrap();
        let ctrl = Inkling2Controller {
            down: Linear::Dense { w: Array::from_slice(&w_dn, &[rank, 2 * d], dev).unwrap(), bias: None },
            gain_forget: Projections::new(vec![
                Linear::Dense { w: Array::from_slice(&w_gn, &[d, rank], dev).unwrap(), bias: None },
                Linear::Dense { w: Array::from_slice(&w_fg, &[d, rank], dev).unwrap(), bias: None },
            ])
            .unwrap(),
        };
        loop_control(&ca, &ma, &ctrl, &ud, MatmulImpl::Exact).unwrap().to_vec().unwrap()
    };
    let lc_gpu = run_ctrl(Device::Gpu);
    assert_eq!(bits(&lc_gpu), bits(&run_ctrl(Device::Cpu)), "loop_control GPU != CPU");

    // Compare loop_control 0-ULP against reference::inkling2::loop_control_combine, and pin tau_pos:
    let unit_ones = vec![1.0f32; d];
    let dot_row = |a: &[f32], b: &[f32]| -> f32 {
        let mut acc = 0.0f32;
        for (&x, &y) in a.iter().zip(b) {
            acc = reference::ops::fma(x, y, acc);
        }
        acc
    };
    let mut lc_ref = Vec::with_capacity(2 * d);
    for row in 0..2 {
        let c_r = &lc_cur[row * d..(row + 1) * d];
        let m_r = &lc_msg[row * d..(row + 1) * d];
        let mut gate_in = reference::norm::rms_norm_row(c_r, &unit_ones, 1e-6);
        gate_in.extend(reference::norm::rms_norm_row(m_r, &unit_ones, 1e-6));
        let h_r: Vec<f32> = (0..rank).map(|o| dot_row(&gate_in, &w_dn[o * 2 * d..(o + 1) * 2 * d])).collect();
        let gp: Vec<f32> = (0..d).map(|o| dot_row(&h_r, &w_gn[o * rank..(o + 1) * rank])).collect();
        let fp: Vec<f32> = (0..d).map(|o| dot_row(&h_r, &w_fg[o * rank..(o + 1) * rank])).collect();
        lc_ref.extend(reference::inkling2::loop_control_combine(c_r, m_r, &gp, &fp, reference::dtype::Dtype::F32));
    }
    assert_eq!(bits(&lc_gpu), bits(&lc_ref), "loop_control != reference::inkling2::loop_control_combine");

    // Pinned tau_pos(pos, floor, alpha) = 1 + alpha * ln(max(1, (pos + 1) / floor))
    assert_eq!(reference::inkling2::tau_pos(0, 8, 0.25).to_bits(), 1.0f32.to_bits());
    assert_eq!(reference::inkling2::tau_pos(7, 8, 0.25).to_bits(), 1.0f32.to_bits());
    let want_tau15 = reference::ops::add(reference::ops::mul(reference::math::log_f32(2.0), 0.25), 1.0);
    assert_eq!(reference::inkling2::tau_pos(15, 8, 0.25).to_bits(), want_tau15.to_bits());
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
    let (d, h, hkv, hd, d_rel, rel_ext, swa_w) = (32usize, 4usize, 2usize, 8usize, 4usize, 8usize, 4usize);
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

#[test]
fn synthetic_inkling2_loop_gpu_eq_cpu_and_cache_modes() {
    let tmp = std::env::temp_dir().join(format!("rustmlx_inkling2_test_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let gguf_q8 = tmp.join("synth_q8.gguf");
    write_synth_inkling_gguf(&gguf_q8, &SynthInklingOpts::default());

    let tokens = [3u32, 11, 27, 5, 19, 41, 8];

    let g_gpu = Gguf::open(&gguf_q8, Device::Gpu).unwrap();
    let g_cpu = Gguf::open(&gguf_q8, Device::Cpu).unwrap();
    let m_gpu = g_gpu.load_model().unwrap();
    let m_cpu = g_cpu.load_model().unwrap();
    assert_eq!(m_gpu.config.num_layers, 6);
    assert_eq!(m_gpu.inkling2.as_ref().unwrap().config.cache_slots(), 10);

    // 1. Default BF16 KV cache & F32 KV cache: GPU == CPU bit-exact (0 ULP).
    for store_dtype in [None, Some(Dtype::F32), Some(Dtype::F16)] {
        let kv_cfg = KvCacheConfig { store_dtype, ..Default::default() };
        let mut c_gpu = m_gpu.new_cache_with(kv_cfg).unwrap();
        let mut c_cpu = m_cpu.new_cache_with(kv_cfg).unwrap();
        let y_gpu = m_gpu.forward(&tokens, &mut c_gpu, false).unwrap();
        let y_cpu = m_cpu.forward(&tokens, &mut c_cpu, false).unwrap();
        assert_eq!(y_gpu.shape(), &[tokens.len(), 50]);
        assert_eq!(
            bits(&y_gpu.to_vec().unwrap()),
            bits(&y_cpu.to_vec().unwrap()),
            "GPU != CPU for store_dtype={store_dtype:?}"
        );

        let est = m_gpu.kv_estimate(tokens.len(), tokens.len() + 4, &kv_cfg, KvUse::MultiTurn);
        assert!(
            est.bytes >= c_gpu.bytes(),
            "kv_estimate bytes ({}) < measured cache bytes ({})",
            est.bytes,
            c_gpu.bytes()
        );
    }

    // 2. Under F32 KV store: one-shot prefill == chunked prefill == token-by-token decode == cacheless hidden_states.
    let f32_kv = KvCacheConfig { store_dtype: Some(Dtype::F32), ..Default::default() };
    let mut c_full = m_gpu.new_cache_with(f32_kv).unwrap();
    let full_logits = m_gpu.forward(&tokens, &mut c_full, false).unwrap().to_vec().unwrap();

    let chunk_kv = KvCacheConfig { store_dtype: Some(Dtype::F32), prefill_chunk: Some(2), ..Default::default() };
    let mut c_chunk = m_gpu.new_cache_with(chunk_kv).unwrap();
    let chunk_logits = m_gpu.forward(&tokens, &mut c_chunk, false).unwrap().to_vec().unwrap();
    assert_eq!(bits(&full_logits), bits(&chunk_logits), "chunked prefill != one-shot prefill");

    let mut c_step = m_gpu.new_cache_with(f32_kv).unwrap();
    let mut step_logits = Vec::new();
    for &tok in &tokens {
        let row = m_gpu.forward(&[tok], &mut c_step, true).unwrap().to_vec().unwrap();
        step_logits.extend_from_slice(&row);
    }
    assert_eq!(bits(&full_logits), bits(&step_logits), "step-by-step decode != one-shot prefill");

    let h_cacheless = m_gpu.hidden_states(&tokens).unwrap();
    let cacheless_logits = m_gpu.logits_from_hidden(&h_cacheless).unwrap().to_vec().unwrap();
    assert_eq!(bits(&full_logits), bits(&cacheless_logits), "cacheless hidden_states != F32 cached forward");

    // 3. BF16 float GGUF + --f32-residual: GPU == CPU bit-exact (0 ULP).
    let gguf_bf16 = tmp.join("synth_bf16.gguf");
    write_synth_inkling_gguf(&gguf_bf16, &SynthInklingOpts { quant_q8: false, weight_bf16: true, ..Default::default() });
    for f32_res in [false, true] {
        let opts = GgufLoadOptions { f32_residual: f32_res };
        let mg = Gguf::open(&gguf_bf16, Device::Gpu).unwrap().load_model_with(opts).unwrap();
        let mc = Gguf::open(&gguf_bf16, Device::Cpu).unwrap().load_model_with(opts).unwrap();
        let mut cg = mg.new_cache();
        let mut cc = mc.new_cache();
        let yg = mg.forward(&tokens[..4], &mut cg, true).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
        let yc = mc.forward(&tokens[..4], &mut cc, true).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
        assert_eq!(bits(&yg), bits(&yc), "BF16 GGUF (f32_residual={f32_res}) GPU != CPU");
    }

    // 4. Non-looped `inkling2` architecture also runs GPU == CPU bit-exact.
    let gguf_noloop = tmp.join("synth_noloop.gguf");
    write_synth_inkling_gguf(&gguf_noloop, &SynthInklingOpts { arch: "inkling2", ..Default::default() });
    let mg_nl = Gguf::open(&gguf_noloop, Device::Gpu).unwrap().load_model().unwrap();
    let mc_nl = Gguf::open(&gguf_noloop, Device::Cpu).unwrap().load_model().unwrap();
    assert_eq!(mg_nl.inkling2.as_ref().unwrap().config.cache_slots(), 6);
    let mut cg_nl = mg_nl.new_cache();
    let mut cc_nl = mc_nl.new_cache();
    let yg_nl = mg_nl.forward(&tokens, &mut cg_nl, true).unwrap().to_vec().unwrap();
    let yc_nl = mc_nl.forward(&tokens, &mut cc_nl, true).unwrap().to_vec().unwrap();
    assert_eq!(bits(&yg_nl), bits(&yc_nl), "non-looped inkling2 GPU != CPU");

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn non_equivalent_mutations_change_logits() {
    let tmp = std::env::temp_dir().join(format!("rustmlx_inkling2_mut_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let tokens = [2u32, 14, 9, 31, 6];

    let run = |name: &str, opts: SynthInklingOpts| -> Vec<u32> {
        let p = tmp.join(name);
        write_synth_inkling_gguf(&p, &opts);
        let g = Gguf::open(&p, Device::Gpu).unwrap();
        let m = g.load_model().unwrap();
        let mut c = m.new_cache();
        bits(&m.forward(&tokens, &mut c, true).unwrap().to_vec().unwrap())
    };

    let base = run("base.gguf", SynthInklingOpts::default());
    assert_ne!(base, run("passes2.gguf", SynthInklingOpts { loop_passes: 2, ..Default::default() }), "loop.count 3->2 must change logits");
    assert_ne!(base, run("no_gain.gguf", SynthInklingOpts { zero_ctrl_gain: true, ..Default::default() }), "cross-pass loop_ctrl_gain must affect passes 2..3");
    assert_ne!(base, run("no_sink.gguf", SynthInklingOpts { sink_scale: 0.0, ..Default::default() }), "attn_sink_proj must affect attention denominator");
    assert_ne!(base, run("no_rel.gguf", SynthInklingOpts { rel_bias_scale: 0.0, ..Default::default() }), "attn_rel_bias must affect attention scores");
    assert_ne!(base, run("no_dync.gguf", SynthInklingOpts { dyn_conv_scale: 0.0, ..Default::default() }), "global dynamic conv taps must affect K/V");
    assert_ne!(base, run("cap2.gguf", SynthInklingOpts { final_softcap: 1.5, ..Default::default() }), "final_logit_softcapping must affect output logits");

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn tokenizer_and_fail_closed_refusals() {
    // 1. `"inkling2"` GGUF pre-tokenizer: Pattern::Gpt4o + ignore_merges = true + no default BOS.
    let bc_a = "Hello";
    let h = Header {
        version: 3,
        alignment: 32,
        metadata: vec![
            ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Value::String("inkling2".into())),
            (
                "tokenizer.ggml.tokens".into(),
                Value::Array(ArrayValue::String(vec![
                    "H".into(),
                    "e".into(),
                    "l".into(),
                    "o".into(),
                    "ll".into(),
                    bc_a.into(),
                    "<|message_user|>".into(),
                    "<|end_message|>".into(),
                    "<|content_model_end_sampling|>".into(),
                ])),
            ),
            (
                "tokenizer.ggml.token_type".into(),
                Value::Array(ArrayValue::I32(vec![1, 1, 1, 1, 1, 1, 3, 3, 3])),
            ),
            ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec!["l l".into()]))),
            ("tokenizer.ggml.eos_token_id".into(), Value::U32(8)),
        ],
        tensors: vec![],
        data_start: 32,
    };
    assert_eq!(Tokenizer::gguf_bos(&h).unwrap(), None);
    let tok = Tokenizer::from_gguf_header(&h).unwrap();
    // `ignore_merges = true` matches whole-word `"Hello"` (id 5) directly without needing merges,
    // and partitions special control tokens cleanly.
    let ids = tok.encode("<|message_user|>Hello<|end_message|>", true).unwrap();
    assert_eq!(ids, vec![6, 5, 7]);
    assert_eq!(tok.decode(&[6, 5, 7, 8], true).unwrap(), "Hello");

    // 2. Fail-closed loader & unsupported subsystem refusals.
    let tmp = std::env::temp_dir().join(format!("rustmlx_inkling2_refuse_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();

    // loop.varying = true -> Error::Unsupported
    let p_var = tmp.join("var.gguf");
    write_synth_inkling_gguf(&p_var, &SynthInklingOpts { varying: true, ..Default::default() });
    assert!(matches!(Gguf::open(&p_var, Device::Cpu).unwrap().load_model(), Err(Error::Unsupported(_))));

    // NVFP4 tensor -> Error::Unsupported naming NVFP4
    let p_nv = tmp.join("nvfp4.gguf");
    write_synth_inkling_gguf(
        &p_nv,
        &SynthInklingOpts {
            extra_tensor: Some(("blk.0.nvfp4_extra.weight", GgmlType::NVFP4, vec![64, 4])),
            ..Default::default()
        },
    );
    match Gguf::open(&p_nv, Device::Cpu).unwrap().load_model() {
        Err(Error::Unsupported(msg)) => assert!(msg.contains("NVFP4"), "expected NVFP4 in error, got {msg}"),
        other => panic!("expected Unsupported(NVFP4), got {:?}", other.err()),
    }

    // Unknown extra F32 tensor -> Error::Unsupported
    let p_unk = tmp.join("unk.gguf");
    write_synth_inkling_gguf(
        &p_unk,
        &SynthInklingOpts {
            extra_tensor: Some(("vision_tower.patch_embd.weight", GgmlType::F32, vec![32, 32])),
            ..Default::default()
        },
    );
    assert!(matches!(Gguf::open(&p_unk, Device::Cpu).unwrap().load_model(), Err(Error::Unsupported(_))));

    // vocab_size_unpadded != tokenizer.ggml.tokens.len() -> Error::Format
    let p_voc = tmp.join("voc.gguf");
    write_synth_inkling_gguf(&p_voc, &SynthInklingOpts { vocab_unpadded_override: Some(48), ..Default::default() });
    assert!(matches!(Gguf::open(&p_voc, Device::Cpu).unwrap().load_model(), Err(Error::Format(_))));

    // Unsupported downstream imatrix / full_train / modules_to_save / external window+quant cache modes -> Error::Unsupported
    let p_ok = tmp.join("ok.gguf");
    write_synth_inkling_gguf(&p_ok, &SynthInklingOpts::default());
    let m = Gguf::open(&p_ok, Device::Cpu).unwrap().load_model().unwrap();
    assert!(matches!(m.new_cache_with(KvCacheConfig { window: Some(16), ..Default::default() }), Err(Error::Unsupported(_))));
    assert!(matches!(m.new_cache_with(KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() }), Err(Error::Unsupported(_))));
    assert!(matches!(
        LoraAdapter::new(&m, LoraConfig { modules_to_save: vec!["input_layernorm".into()], ..LoraConfig::default() }),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(ImatrixCollector::new(&m, &CollectOptions::default()), Err(Error::Unsupported(_))));
    assert!(matches!(FullTrainer::new(&m, FullTrainConfig::default()), Err(Error::Unsupported(_))));

    // Single canonical unsupported-architecture error for any non-contracted GGUF architecture tag.
    for bad_arch in ["gemma3", "falcon", "deepseek2", "mamba"] {
        let p_bad = tmp.join(format!("arch_{bad_arch}.gguf"));
        write_synth_inkling_gguf(&p_bad, &SynthInklingOpts { arch: bad_arch, ..Default::default() });
        let g = Gguf::open(&p_bad, Device::Cpu).unwrap();
        for res in [g.check_arch().map(|_| ()), g.load_model().map(|_| ())] {
            match res {
                Err(Error::Unsupported(msg)) => {
                    assert!(
                        msg.starts_with("unsupported GGUF architecture") && msg.contains(bad_arch),
                        "unexpected message for {bad_arch}: {msg}"
                    );
                }
                other => panic!("expected canonical Unsupported for {bad_arch}, got {other:?}"),
            }
        }
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn inkling2_loop_qlora_qdora_and_ia3_gpu_eq_cpu() {
    use rustmlx::lora::{Ia3Config, LoraTrainer, Module, completion_mask};

    let tmp = std::env::temp_dir().join(format!("rustmlx_inkling2_lora_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let gguf_q8 = tmp.join("loop_q8.gguf");
    write_synth_inkling_gguf(&gguf_q8, &SynthInklingOpts { quant_q8: true, loop_passes: 3, ..Default::default() });

    let tokens = [2u32, 11, 19, 7, 25, 30, 14, 5];
    let mask = completion_mask(3, tokens.len());

    let mut mg = Gguf::open(&gguf_q8, Device::Gpu).unwrap().load_model().unwrap();
    let mut mc = Gguf::open(&gguf_q8, Device::Cpu).unwrap().load_model().unwrap();
    let base_g = bits(&mg.forward(&tokens, &mut mg.new_cache(), false).unwrap().to_vec().unwrap());
    let base_c = bits(&mc.forward(&tokens, &mut mc.new_cache(), false).unwrap().to_vec().unwrap());
    assert_eq!(base_g, base_c);

    // 1. IA³ unit-init 0-ULP identity & GPU == CPU step on looped Inkling 2.
    let icfg = Ia3Config::for_model(&mg.config);
    LoraAdapter::new_ia3(&mg, icfg.clone()).unwrap().install_into(&mut mg).unwrap();
    LoraAdapter::new_ia3(&mc, icfg).unwrap().install_into(&mut mc).unwrap();
    assert_eq!(bits(&mg.forward(&tokens, &mut mg.new_cache(), false).unwrap().to_vec().unwrap()), base_g);
    let mut tr_ig = LoraTrainer::new(&mg, 1e-2, 0.0).unwrap();
    let mut tr_ic = LoraTrainer::new(&mc, 1e-2, 0.0).unwrap();
    let sig = tr_ig.step(&mut mg, &tokens, &mask).unwrap();
    let sic = tr_ic.step(&mut mc, &tokens, &mask).unwrap();
    assert_eq!(sig.loss.to_bits(), sic.loss.to_bits(), "Inkling 2 IA3 GPU != CPU");
    LoraAdapter::detach_from(&mut mg).unwrap();
    LoraAdapter::detach_from(&mut mc).unwrap();

    // 2. All-linear QDoRA (including AttnGate + fused [E, 2*IM, D] SiTU MoE experts across 3 loop passes!):
    //    B = 0 0-ULP identity, 5-step GPU == CPU 0-ULP training, loss drop, and PEFT 2-D round-trip.
    let lcfg = LoraConfig { r: 2, alpha: 4.0, use_dora: true, seed: 83, ..LoraConfig::all_linear() };
    LoraAdapter::new(&mg, lcfg.clone()).unwrap().install_into(&mut mg).unwrap();
    LoraAdapter::new(&mc, lcfg).unwrap().install_into(&mut mc).unwrap();
    assert!(mg.adapter.as_ref().unwrap().get(0, Module::AttnGate).is_some());
    assert!(mg.adapter.as_ref().unwrap().get(2, Module::Gate).is_some());
    assert_eq!(bits(&mg.forward(&tokens, &mut mg.new_cache(), false).unwrap().to_vec().unwrap()), base_g, "Inkling 2 QDoRA B=0 identity");

    let mut trg = LoraTrainer::new(&mg, 5e-3, 0.0).unwrap().with_loraplus(&mg, 4.0).unwrap();
    let mut trc = LoraTrainer::new(&mc, 5e-3, 0.0).unwrap().with_loraplus(&mc, 4.0).unwrap();
    let mut losses = Vec::new();
    for _ in 0..5 {
        let sg = trg.step(&mut mg, &tokens, &mask).unwrap();
        let sc = trc.step(&mut mc, &tokens, &mask).unwrap();
        assert_eq!(sg.loss.to_bits(), sc.loss.to_bits(), "Inkling 2 looped QDoRA GPU != CPU");
        assert_eq!(sg.grad_norm.to_bits(), sc.grad_norm.to_bits());
        losses.push(sg.loss);
    }
    assert!(losses[4] < losses[0], "Inkling 2 looped QDoRA loss did not drop: {losses:?}");

    let trained_bits = bits(&mg.forward(&tokens, &mut mg.new_cache(), false).unwrap().to_vec().unwrap());
    let ad_dir = tmp.join("peft_ad");
    mg.adapter.as_ref().unwrap().save_peft(&ad_dir).unwrap();
    let mut m_reload = Gguf::open(&gguf_q8, Device::Gpu).unwrap().load_model().unwrap();
    LoraAdapter::load_into(&ad_dir, &mut m_reload).unwrap();
    assert_eq!(bits(&m_reload.forward(&tokens, &mut m_reload.new_cache(), false).unwrap().to_vec().unwrap()), trained_bits);

    // 3. Padded token IDs in `vocab_size_unpadded..vocab_size` (`60..64`) must fail closed with
    //    `Error::InvalidArgument` (never silent `NaN` loss) both as input tokens and as final targets.
    assert!(matches!(mg.forward(&[1, 60, 2], &mut mg.new_cache(), false), Err(Error::InvalidArgument(_))));
    assert!(matches!(rustmlx::lora::loss(&mg, &[1, 3, 60], &[false, false, true]), Err(Error::InvalidArgument(_))));
    let bad_batch = rustmlx::lora::Batch::single(&[1, 3, 60], &[false, false, true]).unwrap();
    assert!(matches!(rustmlx::lora::batch_loss(&mg, &bad_batch), Err(Error::InvalidArgument(_))));
    let bad_pair = rustmlx::dpo::PreferencePair::new(2, vec![1, 3, 60], vec![1, 3, 4]).unwrap();
    let bad_pbatch = rustmlx::dpo::PreferenceBatch::new(vec![bad_pair], 0).unwrap();
    let mut dpo_tr = rustmlx::dpo::DpoTrainer::new(&mg, rustmlx::dpo::DpoConfig::dpo(0.1), 1e-3, 0.0).unwrap();
    assert!(matches!(dpo_tr.step_batch(&mut mg, &bad_pbatch), Err(Error::InvalidArgument(_))));

    // 4. Residual tapping fails closed with Error::Unsupported on Inkling 2 (never InvalidArgument or Ok([]))
    assert!(matches!(mg.forward_tapped(&[1, 2], &mut mg.new_cache(), false, 0), Err(Error::Unsupported(_))));
    assert!(matches!(mg.hidden_states_at(&[1, 2], &[]), Err(Error::Unsupported(_))));
    assert!(matches!(mg.hidden_states_at(&[1, 2], &[0]), Err(Error::Unsupported(_))));

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn rel_sink_pv_wide_and_scores_k32_gpu_eq_cpu() {
    use rustmlx::inkling2::try_rel_sink_attention;
    let (b, h, hkv, d, tk, ext) = (1usize, 16usize, 4usize, 256usize, 96usize, 32usize);
    let mk = |n: usize, seed: usize| -> Vec<f32> {
        (0..n).map(|i| (((i.wrapping_mul(37) + seed) % 101) as f32 - 50.0) * 0.03).collect()
    };
    let k = Array::from_slice(&mk(b * hkv * tk * d, 3), &[b, hkv, tk, d], Device::Gpu).unwrap();
    let v = Array::from_slice(&mk(b * hkv * tk * d, 7), &[b, hkv, tk, d], Device::Gpu).unwrap();
    for &(tq, off) in &[(1usize, 95u32), (64usize, 32u32)] {
        let q = Array::from_slice(&mk(b * h * tq * d, 11), &[b, h, tq, d], Device::Gpu).unwrap();
        let rt = Array::from_slice(&mk(b * h * tq * (ext + 1), 19), &[b, h, tq, ext + 1], Device::Gpu).unwrap();
        let yg = try_rel_sink_attention(&q, &k, &v, &rt, tk, off, 64, ext).unwrap();
        let yc = try_rel_sink_attention(
            &q.on(Device::Cpu), &k.on(Device::Cpu), &v.on(Device::Cpu), &rt.on(Device::Cpu), tk, off, 64, ext,
        ).unwrap();
        assert_eq!(yg.to_bits().unwrap(), yc.to_bits().unwrap(), "tq={tq} off={off}");
    }
}
