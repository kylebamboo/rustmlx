//! Synthetic Qwen3.5 hybrids: pure-linear and 3:1 models GPU == CPU, chunk boundaries, 500-step decode, a hand-written forward with attention mutants.

use super::*;

// ---- the hybrid model -----------------------------------------------------------------------------

pub(crate) const V: usize = 96;
pub(crate) const H: usize = 4;
pub(crate) const HKV: usize = 2;
pub(crate) const HD: usize = 64; // a q8/q4 KV cache quantises groups of 64
pub(crate) const I: usize = 64;
pub(crate) const THETA: f64 = 1e7;

pub(crate) fn kinds_json(kinds: &[bool]) -> String {
    let v: Vec<&str> = kinds.iter().map(|&lin| if lin { "\"linear_attention\"" } else { "\"full_attention\"" }).collect();
    format!("[{}]", v.join(","))
}

/// A synthetic Qwen3.5 checkpoint (`model.language_model.*`, plus vision and MTP tensors that
/// must be ignored); `kinds[i]` = layer i is linear. bf16, tied embeddings.
pub(crate) fn synth_model(kinds: &[bool], seed: u64, tag: &str) -> PathBuf {
    let mut r = Rng::new(seed);
    let dt = Dtype::BF16;
    let mut ts: Vec<(String, Vec<f32>, Vec<usize>, Dtype)> = vec![];
    let add = |ts: &mut Vec<_>, r: &mut Rng, n: String, shape: Vec<usize>, sc: f32, ty: Dtype| {
        let len: usize = shape.iter().product();
        ts.push((n, (0..len).map(|_| r.uniform(-sc, sc)).collect::<Vec<f32>>(), shape, ty));
    };
    let p = "model.language_model";
    add(&mut ts, &mut r, format!("{p}.embed_tokens.weight"), vec![V, D], 1.0, dt);
    for (i, &lin) in kinds.iter().enumerate() {
        let l = format!("{p}.layers.{i}");
        if lin {
            layer_tensors(&mut r, &format!("{l}.linear_attn"), dt, true, &mut ts);
        } else {
            let s = 1.0 / (D as f32).sqrt();
            add(&mut ts, &mut r, format!("{l}.self_attn.q_proj.weight"), vec![H * HD * 2, D], s, dt);
            add(&mut ts, &mut r, format!("{l}.self_attn.k_proj.weight"), vec![HKV * HD, D], s, dt);
            add(&mut ts, &mut r, format!("{l}.self_attn.v_proj.weight"), vec![HKV * HD, D], s, dt);
            add(&mut ts, &mut r, format!("{l}.self_attn.o_proj.weight"), vec![D, H * HD], 1.0 / (H as f32 * HD as f32).sqrt(), dt);
            add(&mut ts, &mut r, format!("{l}.self_attn.q_norm.weight"), vec![HD], 0.3, dt);
            add(&mut ts, &mut r, format!("{l}.self_attn.k_norm.weight"), vec![HD], 0.3, dt);
        }
        let s = 1.0 / (D as f32).sqrt();
        add(&mut ts, &mut r, format!("{l}.mlp.gate_proj.weight"), vec![I, D], s, dt);
        add(&mut ts, &mut r, format!("{l}.mlp.up_proj.weight"), vec![I, D], s, dt);
        add(&mut ts, &mut r, format!("{l}.mlp.down_proj.weight"), vec![D, I], 1.0 / (I as f32).sqrt(), dt);
        add(&mut ts, &mut r, format!("{l}.input_layernorm.weight"), vec![D], 0.3, dt);
        add(&mut ts, &mut r, format!("{l}.post_attention_layernorm.weight"), vec![D], 0.3, dt);
    }
    add(&mut ts, &mut r, format!("{p}.norm.weight"), vec![D], 0.3, dt);
    add(&mut ts, &mut r, "model.visual.patch_embed.proj.weight".into(), vec![8, 8], 1.0, dt);
    add(&mut ts, &mut r, "mtp.fc.weight".into(), vec![D, 2 * D], 1.0, dt);
    let dir = std::env::temp_dir().join(format!("rustmlx-qwen35-{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cfg = format!(
        r#"{{"architectures":["Qwen3_5ForConditionalGeneration"],"model_type":"qwen3_5","tie_word_embeddings":true,
        "text_config":{{"model_type":"qwen3_5_text","hidden_size":{D},"num_hidden_layers":{},"num_attention_heads":{H},
        "num_key_value_heads":{HKV},"head_dim":{HD},"intermediate_size":{I},"vocab_size":{V},"rms_norm_eps":1e-06,
        "attn_output_gate":true,"full_attention_interval":4,"layer_types":{},"linear_conv_kernel_dim":{KC},
        "linear_key_head_dim":{DK},"linear_num_key_heads":{HK},"linear_num_value_heads":{HV},"linear_value_head_dim":{DV},
        "tie_word_embeddings":true,"rope_parameters":{{"rope_type":"default","rope_theta":{THETA},"partial_rotary_factor":0.5,
        "mrope_interleaved":true,"mrope_section":[2,1,1]}}}},"vision_config":{{"depth":1}}}}"#,
        kinds.len(),
        kinds_json(kinds)
    );
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    let arrays: Vec<(String, Array)> = ts.iter().map(|(n, v, s, ty)| (n.clone(), arr(v, s, Device::Gpu).astype(*ty))).collect();
    let refs: Vec<(&str, &Array)> = arrays.iter().map(|(n, a)| (n.as_str(), a)).collect();
    rustmlx::safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
    dir
}

pub(crate) const HYBRID: [bool; 8] = [true, true, true, false, true, true, true, false];

pub(crate) fn tokens(n: usize, seed: u64) -> Vec<u32> {
    let mut r = Rng::new(seed);
    (0..n).map(|_| r.next_u32() % V as u32).collect()
}

pub(crate) fn all_logits(m: &LlamaModel, toks: &[u32]) -> Vec<u32> {
    m.forward(toks, &mut m.new_cache(), false).unwrap().to_bits().unwrap()
}

#[test]
pub(crate) fn pure_linear_model_gpu_eq_cpu() {
    let _g = super::serial();
    let dir = synth_model(&[true; 4], 1, "pure");
    let toks = tokens(23, 1);
    let g = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let c = LlamaModel::load(&dir, Device::Cpu).unwrap();
    let lg = all_logits(&g, &toks);
    assert!(lg == all_logits(&c, &toks), "pure linear stack: GPU != CPU logits");
    assert!(lg.iter().all(|&b| Dtype::BF16.load(b).is_finite()));
}

#[test]
pub(crate) fn hybrid_3_to_1_model_gpu_eq_cpu() {
    let _g = super::serial();
    let dir = synth_model(&HYBRID, 2, "hybrid");
    let toks = tokens(29, 2);
    let g = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let c = LlamaModel::load(&dir, Device::Cpu).unwrap();
    assert!(all_logits(&g, &toks) == all_logits(&c, &toks), "hybrid 3:1: GPU != CPU logits");
}

/// Hybrid decode steps reuse the fusion plan of the step before (the recurrent state's shapes
/// never change; the attention layers' KV position, view length and mask offset are not
/// planning inputs), with the logits of a decode planned afresh every step.
#[test]
pub(crate) fn hybrid_decode_steps_reuse_the_fusion_plan() {
    let _g = super::serial();
    let dir = synth_model(&HYBRID, 3, "plan");
    let toks = tokens(14, 3);
    super::decode_plan::check(&dir, &toks[..5], &toks[5..], |_| false);
    std::fs::remove_dir_all(&dir).ok();
}

/// Snapshot of everything a cache carries for the linear layers: (conv bits, S bits) per layer.
pub(crate) fn linear_states(m: &LlamaModel, cache: &rustmlx::nn::KvCache) -> Vec<(Vec<u32>, Vec<u32>)> {
    (0..m.layers.len()).filter_map(|i| cache.linear_state(i)).map(|s| (s.conv.to_bits().unwrap(), s.s.to_bits().unwrap())).collect()
}

#[test]
pub(crate) fn chunk_boundaries_and_decode_equal_one_call() {
    let _g = super::serial();
    let dir = synth_model(&HYBRID, 3, "chunks");
    let toks = tokens(37, 3);
    for dev in [Device::Gpu, Device::Cpu] {
        let m = LlamaModel::load(&dir, dev).unwrap();
        let mut c0 = m.new_cache();
        let one = m.forward(&toks, &mut c0, false).unwrap().to_bits().unwrap();
        let st0 = linear_states(&m, &c0);
        assert_eq!(st0.len(), 6);
        let decode: Vec<usize> = (1..37).collect();
        for cuts in [vec![1], vec![18], vec![2, 3, 16, 36], decode] {
            let mut c = m.new_cache();
            let mut got = vec![];
            let mut bounds = vec![0];
            bounds.extend(&cuts);
            bounds.push(toks.len());
            for w in bounds.windows(2) {
                got.extend(m.forward(&toks[w[0]..w[1]], &mut c, false).unwrap().to_bits().unwrap());
            }
            assert!(got == one, "{dev:?}: logits split at {cuts:?} != one call");
            assert!(linear_states(&m, &c) == st0, "{dev:?}: final conv/S states split at {cuts:?} != one call");
        }
    }
}

#[test]
pub(crate) fn long_decode_500_states_gpu_eq_cpu() {
    let _g = super::serial();
    let dir = synth_model(&HYBRID, 4, "long");
    let toks = tokens(505, 4);
    let g = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let c = LlamaModel::load(&dir, Device::Cpu).unwrap();
    let (mut cg, mut cc) = (g.new_cache(), c.new_cache());
    let (lg, lc) = (g.forward(&toks[..5], &mut cg, true).unwrap(), c.forward(&toks[..5], &mut cc, true).unwrap());
    assert_eq!(lg.to_bits().unwrap(), lc.to_bits().unwrap());
    for step in 1..=500 {
        let t = &toks[4 + step..5 + step];
        let (lg, lc) = (g.forward(t, &mut cg, true).unwrap(), c.forward(t, &mut cc, true).unwrap());
        assert_eq!(lg.to_bits().unwrap(), lc.to_bits().unwrap(), "decode step {step}: logits");
        if step % 50 == 0 {
            assert!(linear_states(&g, &cg) == linear_states(&c, &cc), "decode step {step}: conv/S states GPU != CPU");
        }
    }
}

/// The full-attention layer by hand (gate, zero-centred norms, partial RoPE) with the
/// linear layers from the model itself (checked against the oracle above): logits [T, V].
pub(crate) fn hand_forward(m: &LlamaModel, w: &Weights, toks: &[u32], gate: bool, rotary: usize) -> Vec<u32> {
    let dev = m.device;
    let t = toks.len();
    let p = "model.language_model";
    let get = |n: &str| w.get(n).unwrap();
    let zc = |x: &Array, n: &str| {
        let w1 = &get(n).astype(Dtype::F32) + &Array::scalar(1.0, dev).unwrap();
        x.astype(Dtype::F32).rms_norm(&w1, EPS).astype(Dtype::BF16)
    };
    let lin = |n: &str, x: &Array| x.matmul(&get(&format!("{n}.weight")).t());
    let emb = get(&format!("{p}.embed_tokens.weight"));
    let mut x = emb.take_rows(&Array::from_indices(toks, &[t], dev).unwrap()).reshape(&[1, t, D]);
    let (cos, sin) = rustmlx::rope_tables(0, t, rotary, THETA, 1.0, dev).unwrap();
    for (i, layer) in m.layers.iter().enumerate() {
        let l = format!("{p}.layers.{i}");
        let h = zc(&x, &format!("{l}.input_layernorm.weight"));
        let y = match &layer.mixer {
            rustmlx::nn::Mixer::Linear(la) => la.forward(&h, None).unwrap().0,
            rustmlx::nn::Mixer::Attention(_) => {
                let qg = lin(&format!("{l}.self_attn.q_proj"), &h).reshape(&[1, t, H, 2 * HD]);
                let q = zc(&qg.slice(-1, 0, HD), &format!("{l}.self_attn.q_norm.weight")).transpose(&[0, 2, 1, 3]).rope(&cos, &sin, false);
                let gt = qg.slice(-1, HD, 2 * HD).reshape(&[1, t, H * HD]);
                let k = zc(&lin(&format!("{l}.self_attn.k_proj"), &h).reshape(&[1, t, HKV, HD]), &format!("{l}.self_attn.k_norm.weight")).transpose(&[0, 2, 1, 3]).rope(&cos, &sin, false);
                let v = lin(&format!("{l}.self_attn.v_proj"), &h).reshape(&[1, t, HKV, HD]).transpose(&[0, 2, 1, 3]);
                let o = Array::attention(&q, &k, &v, 1.0 / (HD as f32).sqrt(), AttnMask::Causal { offset: 0, window: 0 }).transpose(&[0, 2, 1, 3]).reshape(&[1, t, H * HD]);
                let o = if gate { &o * &rustmlx::linear::sigmoid_f32(&gt.astype(Dtype::F32)).unwrap().astype(Dtype::BF16) } else { o };
                lin(&format!("{l}.self_attn.o_proj"), &o)
            }
        };
        x = &x + &y;
        let h = zc(&x, &format!("{l}.post_attention_layernorm.weight"));
        let s = Array::swiglu(&lin(&format!("{l}.mlp.gate_proj"), &h), &lin(&format!("{l}.mlp.up_proj"), &h));
        x = &x + &lin(&format!("{l}.mlp.down_proj"), &s);
    }
    let x = zc(&x, &format!("{p}.norm.weight")).reshape(&[t, D]);
    x.matmul(&emb.t()).to_bits().unwrap()
}

#[test]
pub(crate) fn hybrid_model_equals_hand_forward_and_attention_mutants() {
    let _g = super::serial();
    let dir = synth_model(&HYBRID, 5, "hand");
    let toks = tokens(17, 5);
    for dev in [Device::Gpu, Device::Cpu] {
        let m = LlamaModel::load(&dir, dev).unwrap();
        let w = Weights::open_dir(&dir, dev).unwrap();
        let got = all_logits(&m, &toks);
        assert!(got == hand_forward(&m, &w, &toks, true, HD / 2), "{dev:?}: model != hand forward");
        assert!(got != hand_forward(&m, &w, &toks, false, HD / 2), "{dev:?}: attention gate omitted not detected");
        assert!(got != hand_forward(&m, &w, &toks, true, HD), "{dev:?}: full instead of partial RoPE not detected");
    }
}
