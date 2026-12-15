use super::*;
use rustmlx::gguf::GgufLoadOptions;
use rustmlx::moe::Experts;
use rustmlx::nn::{FeedForward, Linear, LlamaModel, Mixer, Projections};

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
