#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! gpt-oss (`general.architecture = "gpt-oss"`): a tiny synthetic file written here (2 layers:
//! layer 0 sliding-window, layer 1 full; learned sinks; q/k/v/o, router and expert biases;
//! MXFP4 experts; YaRN RoPE). Checks: GPU == CPU bit for bit; cached prefill, chunked prefill
//! and token-by-token decode == the cacheless forward; the forward == an f64 scalar reference
//! written from the GGUF reference's `llm_build_openai_moe` over the values this test wrote
//! (experts decoded from the raw MXFP4 bytes), and the reference rejects each mutation (no sinks,
//! no window, unclamped SwiGLU, softmax over all experts); the special ops against hand values.

#[path = "support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

use reference::gguf::{GgufFormat, dequant_f32, repack};
use rustmlx::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustmlx::gguf_write::{GgufWriter, TensorSpec};
use rustmlx::kvcache::KvCacheConfig;
use rustmlx::{Array, Device, Dtype, ExecMode};
use std::collections::HashMap;
use std::path::Path;

const D: usize = 64;
const H: usize = 4;
const HKV: usize = 2;
const HD: usize = 16;
const L: usize = 2;
const V: usize = 48;
const E: usize = 4;
const K: usize = 2;
const F: usize = 32;
const W: usize = 3;
const EPS: f32 = 1e-5;

fn vals(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut r = reference::rng::Rng::new(seed);
    (0..n).map(|_| r.uniform(-scale, scale)).collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The tensors (row-major values as the model sees them) and the GGUF file.
struct Synth {
    t: HashMap<String, Vec<f32>>,
}

fn write_synth(path: &Path) -> Synth {
    let arch = "gpt-oss";
    let k = |s: &str| format!("{arch}.{s}");
    let md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        (k("block_count"), Value::U32(L as u32)),
        (k("context_length"), Value::U32(256)),
        (k("embedding_length"), Value::U32(D as u32)),
        (k("feed_forward_length"), Value::U32(F as u32)),
        (k("expert_feed_forward_length"), Value::U32(F as u32)),
        (k("attention.head_count"), Value::U32(H as u32)),
        (k("attention.head_count_kv"), Value::U32(HKV as u32)),
        (k("attention.key_length"), Value::U32(HD as u32)),
        (k("attention.value_length"), Value::U32(HD as u32)),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(EPS)),
        (k("attention.sliding_window"), Value::U32(W as u32)),
        (k("rope.freq_base"), Value::F32(150_000.0)),
        (k("rope.scaling.type"), Value::String("yarn".into())),
        (k("rope.scaling.factor"), Value::F32(4.0)),
        (k("rope.scaling.original_context_length"), Value::U32(64)),
        (k("expert_count"), Value::U32(E as u32)),
        (k("expert_used_count"), Value::U32(K as u32)),
        (k("vocab_size"), Value::U32(V as u32)),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String((0..V).map(|i| format!("t{i}")).collect()))),
    ];
    let mut t: HashMap<String, Vec<f32>> = HashMap::new();
    let mut entries: Vec<(TensorSpec, Vec<u8>)> = vec![];
    let mut seed = 7u64;
    let mut eseed = 1000u64;
    // a float tensor of logical shape `shape` (row-major), stored F32
    let mut float = |t: &mut HashMap<String, Vec<f32>>, entries: &mut Vec<(TensorSpec, Vec<u8>)>, name: String, shape: &[usize], scale: f32, offset: f32| {
        seed += 1;
        let v: Vec<f32> = vals(shape.iter().product(), seed, scale).into_iter().map(|x| x + offset).collect();
        entries.push((TensorSpec { name: name.clone(), ty: GgmlType::F32, dims: shape.iter().rev().copied().collect() }, v.iter().flat_map(|x| x.to_le_bytes()).collect()));
        t.insert(name, v);
    };
    float(&mut t, &mut entries, "token_embd.weight".into(), &[V, D], 1.0, 0.0);
    float(&mut t, &mut entries, "output_norm.weight".into(), &[D], 0.2, 1.0);
    float(&mut t, &mut entries, "output.weight".into(), &[V, D], 0.3, 0.0);
    for i in 0..L {
        let p = |s: &str| format!("blk.{i}.{s}");
        float(&mut t, &mut entries, p("attn_norm.weight"), &[D], 0.2, 1.0);
        float(&mut t, &mut entries, p("attn_q.weight"), &[H * HD, D], 0.3, 0.0);
        float(&mut t, &mut entries, p("attn_q.bias"), &[H * HD], 0.2, 0.0);
        float(&mut t, &mut entries, p("attn_k.weight"), &[HKV * HD, D], 0.3, 0.0);
        float(&mut t, &mut entries, p("attn_k.bias"), &[HKV * HD], 0.2, 0.0);
        float(&mut t, &mut entries, p("attn_v.weight"), &[HKV * HD, D], 0.3, 0.0);
        float(&mut t, &mut entries, p("attn_v.bias"), &[HKV * HD], 0.2, 0.0);
        float(&mut t, &mut entries, p("attn_output.weight"), &[D, H * HD], 0.2, 0.0);
        float(&mut t, &mut entries, p("attn_output.bias"), &[D], 0.2, 0.0);
        float(&mut t, &mut entries, p("attn_sinks.weight"), &[H], 1.5, 0.5);
        float(&mut t, &mut entries, p("post_attention_norm.weight"), &[D], 0.2, 1.0);
        float(&mut t, &mut entries, p("ffn_gate_inp.weight"), &[E, D], 0.5, 0.0);
        float(&mut t, &mut entries, p("ffn_gate_inp.bias"), &[E], 0.5, 0.0);
        // MXFP4 experts ([E, out, in] row-major = GGUF [in, out, E]); large gate/up weights so the
        // +-7 clamp of swiglu_oai is reached
        for (part, out, inp, scale) in [("gate", F, D, 2.5f32), ("up", F, D, 2.5), ("down", D, F, 0.4)] {
            eseed += 1;
            let w = vals(E * out * inp, eseed, scale);
            let raw = reference::gguf_quant::quantize(GgufFormat::MXFP4, &w, None).unwrap();
            let pl = repack(GgufFormat::MXFP4, &raw, E * out, inp).unwrap();
            let deq: Vec<f32> = (0..E * out * inp).map(|j| dequant_f32(GgufFormat::MXFP4, &pl, inp, j / inp, j % inp)).collect();
            let name = p(&format!("ffn_{part}_exps.weight"));
            entries.push((TensorSpec { name: name.clone(), ty: GgmlType::MXFP4, dims: vec![inp, out, E] }, raw));
            t.insert(name, deq);
            float(&mut t, &mut entries, p(&format!("ffn_{part}_exps.bias")), &[E, out], 0.3, 0.0);
        }
    }
    let specs: Vec<TensorSpec> = entries.iter().map(|(s, _)| s.clone()).collect();
    let mut w = GgufWriter::new(std::fs::File::create(path).unwrap(), &md, specs).unwrap();
    for (_, b) in &entries {
        w.write_tensor(b).unwrap();
    }
    w.finish().unwrap();
    Synth { t }
}

#[derive(Clone, Copy, Default)]
struct Mutation {
    no_sinks: bool,
    no_window: bool,
    no_clamp: bool,
    softmax_all: bool,
}

fn rms(x: &[f64], w: &[f32]) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let r = 1.0 / (ms + EPS as f64).sqrt();
    x.iter().zip(w).map(|(v, &g)| v * r * g as f64).collect()
}

/// `W x + b` with `W [out, in]` row-major.
fn lin(w: &[f32], b: Option<&[f32]>, x: &[f64], out: usize) -> Vec<f64> {
    let inp = x.len();
    (0..out).map(|o| (0..inp).map(|i| w[o * inp + i] as f64 * x[i]).sum::<f64>() + b.map_or(0.0, |b| b[o] as f64)).collect()
}

fn swiglu_oai_ref(g: f64, u: f64, clamp: bool) -> f64 {
    let (x, y) = if clamp { (g.min(7.0), u.clamp(-7.0, 7.0)) } else { (g, u) };
    x / (1.0 + (-1.702 * x).exp()) * (y + 1.0)
}

/// Logits [T, V] of the GGUF reference's gpt-oss graph in f64 over the written values.
fn reference_logits(s: &Synth, tokens: &[u32], cos: &[f32], sin: &[f32], m: Mutation) -> Vec<f64> {
    let g = |n: &str| s.t[n].as_slice();
    let t = tokens.len();
    let mut x: Vec<Vec<f64>> = tokens.iter().map(|&tk| g("token_embd.weight")[tk as usize * D..(tk as usize + 1) * D].iter().map(|&v| v as f64).collect()).collect();
    let half = HD / 2;
    let rope = |v: &mut [f64], pos: usize| {
        for j in 0..half {
            let (c, sn) = (cos[pos * half + j] as f64, sin[pos * half + j] as f64);
            let (a, b) = (v[j], v[j + half]);
            v[j] = a * c - b * sn;
            v[j + half] = b * c + a * sn;
        }
    };
    for i in 0..L {
        let p = |n: &str| format!("blk.{i}.{n}");
        let (mut qs, mut ks, mut vs) = (vec![], vec![], vec![]);
        for (pos, xr) in x.iter().enumerate() {
            let hn = rms(xr, g(&p("attn_norm.weight")));
            let mut q = lin(g(&p("attn_q.weight")), Some(g(&p("attn_q.bias"))), &hn, H * HD);
            let mut k = lin(g(&p("attn_k.weight")), Some(g(&p("attn_k.bias"))), &hn, HKV * HD);
            for hh in 0..H {
                rope(&mut q[hh * HD..(hh + 1) * HD], pos);
            }
            for hh in 0..HKV {
                rope(&mut k[hh * HD..(hh + 1) * HD], pos);
            }
            qs.push(q);
            ks.push(k);
            vs.push(lin(g(&p("attn_v.weight")), Some(g(&p("attn_v.bias"))), &hn, HKV * HD));
        }
        let swa = i % 2 == 0 && !m.no_window;
        for pos in 0..t {
            let mut o = vec![0f64; H * HD];
            for hh in 0..H {
                let kh = hh / (H / HKV);
                let lo = if swa { (pos + 1).saturating_sub(W) } else { 0 };
                let sc: Vec<f64> = (lo..=pos)
                    .map(|j| (0..HD).map(|e| qs[pos][hh * HD + e] * ks[j][kh * HD + e]).sum::<f64>() / (HD as f64).sqrt())
                    .collect();
                let sink = if m.no_sinks { f64::NEG_INFINITY } else { g(&p("attn_sinks.weight"))[hh] as f64 };
                let mx = sc.iter().copied().fold(sink, f64::max);
                let den = (sink - mx).exp() + sc.iter().map(|v| (v - mx).exp()).sum::<f64>();
                for (jj, j) in (lo..=pos).enumerate() {
                    let pr = (sc[jj] - mx).exp() / den;
                    for e in 0..HD {
                        o[hh * HD + e] += pr * vs[j][kh * HD + e];
                    }
                }
            }
            let yo = lin(g(&p("attn_output.weight")), Some(g(&p("attn_output.bias"))), &o, D);
            let u: Vec<f64> = x[pos].iter().zip(&yo).map(|(a, b)| a + b).collect();
            let h2 = rms(&u, g(&p("post_attention_norm.weight")));
            let lg = lin(g(&p("ffn_gate_inp.weight")), Some(g(&p("ffn_gate_inp.bias"))), &h2, E);
            let mut order: Vec<usize> = (0..E).collect();
            order.sort_by(|&a, &b| lg[b].partial_cmp(&lg[a]).unwrap().then(a.cmp(&b)));
            let sel = &order[..K];
            let pool: Vec<usize> = if m.softmax_all { (0..E).collect() } else { sel.to_vec() };
            let mx = pool.iter().map(|&e| lg[e]).fold(f64::NEG_INFINITY, f64::max);
            let den: f64 = pool.iter().map(|&e| (lg[e] - mx).exp()).sum();
            let mut y = vec![0f64; D];
            for &e in sel {
                let w_e = (lg[e] - mx).exp() / den;
                let ex = |part: &str, out: usize, inp: usize| &g(&p(&format!("ffn_{part}_exps.weight")))[e * out * inp..(e + 1) * out * inp];
                let bias = |part: &str, out: usize| &g(&p(&format!("ffn_{part}_exps.bias")))[e * out..(e + 1) * out];
                let gg = lin(ex("gate", F, D), Some(bias("gate", F)), &h2, F);
                let uu = lin(ex("up", F, D), Some(bias("up", F)), &h2, F);
                let a: Vec<f64> = gg.iter().zip(&uu).map(|(&a, &b)| swiglu_oai_ref(a, b, !m.no_clamp)).collect();
                let dd = lin(ex("down", D, F), Some(bias("down", D)), &a, D);
                for (yv, dv) in y.iter_mut().zip(&dd) {
                    *yv += w_e * dv;
                }
            }
            x[pos] = u.iter().zip(&y).map(|(a, b)| a + b).collect();
        }
        // (each position's update reads only this layer's q/k/v, computed before the loop)
    }
    x.iter().flat_map(|xr| lin(g("output.weight"), None, &rms(xr, g("output_norm.weight")), V)).collect()
}

fn max_rel_err(got: &[f32], want: &[f64]) -> f64 {
    let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
    got.iter().zip(want).fold(0f64, |m, (&a, &b)| m.max((a as f64 - b).abs() / scale))
}

#[test]
fn gpt_oss_forward_matches_reference_on_both_streams_and_cache_modes() {
    let dir = TmpPath::dir("rustmlx_gpt", "oss");
    let path = dir.join("gpt_oss.gguf");
    let s = write_synth(&path);
    let tokens = [3u32, 17, 40, 9, 22, 31, 5, 44]; // 8 > sliding window 3
    let mg = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
    let mc = Gguf::open(&path, Device::Cpu).unwrap().load_model().unwrap();
    let lg = mg.logits_from_hidden(&mg.hidden_states(&tokens).unwrap()).unwrap().to_vec().unwrap();
    let lc = mc.logits_from_hidden(&mc.hidden_states(&tokens).unwrap()).unwrap().to_vec().unwrap();
    assert_eq!(bits(&lg), bits(&lc), "gpt-oss GPU != CPU");

    let c = &mg.config;
    assert!(matches!(c.rope_scaling, rustmlx::rope::Scaling::Yarn { .. }), "{:?}", c.rope_scaling);
    let t = tokens.len();
    let (cos, sin) = rustmlx::rope::scaled_tables(0, t, HD, c.rope_theta, &c.rope_scaling, t as u64, Device::Cpu).unwrap();
    let (cos, sin) = (cos.to_vec().unwrap(), sin.to_vec().unwrap());
    let want = reference_logits(&s, &tokens, &cos, &sin, Mutation::default());
    let err = max_rel_err(&lg, &want);
    assert!(err < 1e-4, "gpt-oss forward vs f64 reference: max relative error {err}");
    for (name, m) in [
        ("no sinks", Mutation { no_sinks: true, ..Default::default() }),
        ("no sliding window", Mutation { no_window: true, ..Default::default() }),
        ("unclamped swiglu", Mutation { no_clamp: true, ..Default::default() }),
        ("softmax over all experts", Mutation { softmax_all: true, ..Default::default() }),
    ] {
        let e = max_rel_err(&lg, &reference_logits(&s, &tokens, &cos, &sin, m));
        assert!(e > 1e-3, "mutation {name} not caught (error {e})");
    }

    // cached one-shot, chunked prefill and token-by-token decode == cacheless (F32 KV)
    let f32_kv = KvCacheConfig { store_dtype: Some(Dtype::F32), ..Default::default() };
    let one = mg.forward(&tokens, &mut mg.new_cache_with(f32_kv).unwrap(), false).unwrap().to_vec().unwrap();
    assert_eq!(bits(&one), bits(&lg), "one-shot cached != cacheless");
    let chunked = KvCacheConfig { prefill_chunk: Some(3), ..f32_kv };
    let ch = mg.forward(&tokens, &mut mg.new_cache_with(chunked).unwrap(), false).unwrap().to_vec().unwrap();
    assert_eq!(bits(&ch), bits(&lg), "chunked prefill != cacheless");
    let mut cache = mg.new_cache_with(f32_kv).unwrap();
    let mut dec = vec![];
    for &tk in &tokens {
        dec.extend(mg.forward(&[tk], &mut cache, false).unwrap().to_vec().unwrap());
    }
    assert_eq!(bits(&dec), bits(&lg), "token-by-token decode != cacheless");

    // T1 fast tier (24 tokens: the T1 sink-attention path from 16 query rows) close to exact
    let long: Vec<u32> = (0..24u32).map(|i| (i * 7 + 3) % V as u32).collect();
    let le = mg.logits_from_hidden(&mg.hidden_states(&long).unwrap()).unwrap().to_vec().unwrap();
    let mut mf = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
    mf.exec_mode = ExecMode::Fast;
    let lf = mf.logits_from_hidden(&mf.hidden_states(&long).unwrap()).unwrap().to_vec().unwrap();
    let ef = max_rel_err(&lf, &le.iter().map(|&v| v as f64).collect::<Vec<_>>());
    assert!(ef < 2e-2, "fast tier error {ef}");
}

/// gpt-oss Fast-tier decode (`t = 1` and `t = 2..=4`) uses the fused `FastGatherGgufSwiGluOai`
/// and `FastGatherGgufMatmulBias` kernels on every layer, produces strictly fewer graph ops than
/// Exact decode, and matches Exact logits closely while leaving `ExecMode::Exact` untouched.
#[test]
fn gpt_oss_fast_decode_fuses_moe_epilogues_and_matches_exact() {
    let dir = TmpPath::dir("rustmlx_gpt_oss", "fast_dec");
    let path = dir.join("gpt_oss.gguf");
    write_synth(&path);

    let me = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
    let mut mf = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
    mf.exec_mode = ExecMode::Fast;

    let count_op = |a: &Array, name: &str| -> usize {
        rustmlx::graph_stats(&[a]).into_iter().find(|(n, _)| n == name).map_or(0, |(_, c)| c)
    };
    let total_nodes = |a: &Array| -> usize {
        rustmlx::graph_stats(&[a]).into_iter().map(|(_, c)| c).sum()
    };

    // Inspect a t=1 decode graph: Fast must use both fused MoE epilogues and far fewer ops.
    let h_exact = me.hidden_states(&[7u32]).unwrap();
    let h_fast = mf.hidden_states(&[7u32]).unwrap();
    assert_eq!(count_op(&h_exact, "FastGatherGgufSwiGluOai"), 0, "Exact must never emit FastGatherGgufSwiGluOai");
    assert_eq!(count_op(&h_exact, "FastGatherGgufMatmulBias"), 0, "Exact must never emit FastGatherGgufMatmulBias");
    assert_eq!(count_op(&h_fast, "FastGatherGgufSwiGluOai"), L, "Fast decode must fuse gate+up+bias+swiglu_oai per layer");
    assert_eq!(count_op(&h_fast, "FastGatherGgufMatmulBias"), L, "Fast decode must fuse down+bias per layer");
    assert!(
        total_nodes(&h_fast) + 12 * L <= total_nodes(&h_exact),
        "Fast decode graph ({}) should eliminate >= 12 nodes/layer vs Exact ({})",
        total_nodes(&h_fast),
        total_nodes(&h_exact)
    );

    // Cached prefill + token-by-token decode (t=1) and multi-token decode (t=2, t=4): Fast vs Exact.
    let f32_kv = KvCacheConfig { store_dtype: Some(Dtype::F32), ..Default::default() };
    let mut ce = me.new_cache_with(f32_kv).unwrap();
    let mut cf = mf.new_cache_with(f32_kv).unwrap();
    let prompt = [3u32, 17, 40, 9, 22, 31];
    let _ = me.forward(&prompt, &mut ce, true).unwrap().to_vec().unwrap();
    let _ = mf.forward(&prompt, &mut cf, true).unwrap().to_vec().unwrap();

    for step in [&[5u32][..], &[44], &[12, 28], &[1, 19, 35, 6]] {
        let le = me.forward(step, &mut ce, false).unwrap().to_vec().unwrap();
        let lf = mf.forward(step, &mut cf, false).unwrap().to_vec().unwrap();
        let err = max_rel_err(&lf, &le.iter().map(|&v| v as f64).collect::<Vec<_>>());
        assert!(err < 1e-2, "gpt-oss Fast decode len={} max_rel_err={err}", step.len());
    }
}

#[test]
fn swiglu_oai_and_selected_softmax_match_hand_values() {
    let g = [-9.0f32, -1.0, 0.0, 0.5, 3.0, 7.0, 7.5, 20.0];
    let u = [8.0f32, -8.0, 2.0, -0.5, 6.9, 7.0, -7.5, 1.0];
    for dev in [Device::Gpu, Device::Cpu] {
        let ga = Array::from_slice(&g, &[8], dev).unwrap();
        let ua = Array::from_slice(&u, &[8], dev).unwrap();
        let y = rustmlx::gpt_oss::swiglu_oai(&ga, &ua, 1.702, 7.0).unwrap().to_vec().unwrap();
        for i in 0..8 {
            let want = swiglu_oai_ref(g[i] as f64, u[i] as f64, true);
            assert!((y[i] as f64 - want).abs() <= 1e-5 * want.abs().max(1.0), "swiglu_oai({}, {}) = {} want {want}", g[i], u[i], y[i]);
        }
        // g = 20 clamps to 7: 7 * sigmoid(11.914) * 2
        let s = 7.0 / (1.0 + (-1.702f64 * 7.0).exp()) * 2.0;
        assert!((y[7] as f64 - s).abs() < 1e-5);
        // routing: top-2 of [0.1, 2.0, -1.0, 1.5] = experts {1, 3}, weights softmax([2.0, 1.5])
        let l = Array::from_slice(&[0.1f32, 2.0, -1.0, 1.5], &[1, 4], dev).unwrap();
        let (idx, w) = rustmlx::gpt_oss::route_softmax_selected(&l, 2, Dtype::F32).unwrap();
        assert_eq!(idx.to_bits().unwrap(), vec![1, 3]);
        let w = w.to_vec().unwrap();
        let w1 = 1.0 / (1.0 + (-0.5f64).exp());
        assert!((w[0] as f64 - w1).abs() < 1e-6 && (w[1] as f64 - (1.0 - w1)).abs() < 1e-6, "{w:?}");
    }
}

/// gpt-oss does not apply LoRA adapters: a per-request adapter override (serve's multi-LoRA) is
/// refused rather than silently ignored.
#[test]
fn gpt_oss_refuses_an_adapter_override() {
    let dir = TmpPath::dir("rustmlx_gpt_oss", "lora");
    let path = dir.join("gpt_oss.gguf");
    write_synth(&path);
    let mut m = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
    assert_eq!(m.adapter_unsupported_arch(), Some("gpt-oss"));
    let ad = rustmlx::lora::LoraAdapter::new(&m, rustmlx::lora::LoraConfig::default()).unwrap();
    {
        let _g = rustmlx::lora::override_adapter(Some(std::sync::Arc::new(rustmlx::lora::LoraAdapter::new(&m, rustmlx::lora::LoraConfig::default()).unwrap())));
        let err = m.hidden_states(&[3, 17, 40]).unwrap_err().to_string();
        assert!(err.contains("not yet supported on gpt-oss"), "{err}");
    }
    // training is refused when the trainer is built, naming the architecture
    m.adapter = Some(ad);
    let lora = rustmlx::lora::LoraTrainer::new(&m, 1e-3, 0.0).err().map(|e| e.to_string()).unwrap_or_default();
    let dpo = rustmlx::dpo::DpoTrainer::new(&m, rustmlx::dpo::DpoConfig::orpo(0.1), 1e-3, 0.0).err().map(|e| e.to_string()).unwrap_or_default();
    for e in [lora, dpo] {
        assert!(e.contains("training is not supported on gpt-oss"), "{e:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Residual taps and steering run gpt-oss's own forward (sinks, sliding window, expert biases,
/// clamped SwiGLU): `hidden_states_at(last)` == `hidden_states`, `forward_tapped` logits ==
/// `forward` bit for bit (cacheless, cached and chunked); steering at `alpha = 0` is a no-op,
/// otherwise GPU == CPU and the steered tap == `add_direction` of the unsteered tap. MoE
/// routing probes, expert excision and the rank-k LoRA export are refused.
#[test]
fn gpt_oss_taps_and_steering_match_its_forward() {
    use rustmlx::abliterate::{DirectionConfig, ExciseConfig, ExpertSelection, Rank1LoraConfig, excise_model, probe_contrastive, probe_moe_routing, to_rank1_lora};
    use rustmlx::steer::{PositionTarget, ResidualSteer};
    let dir = TmpPath::dir("rustmlx_gpt_oss", "tap");
    let path = dir.join("gpt_oss.gguf");
    write_synth(&path);
    let tokens = [3u32, 17, 40, 9, 22, 31, 5, 44];
    let mut mg = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
    let mut mc = Gguf::open(&path, Device::Cpu).unwrap().load_model().unwrap();
    let hs = mg.hidden_states(&tokens).unwrap();
    let taps = mg.hidden_states_at(&tokens, &[0, L - 1]).unwrap();
    assert_eq!(taps[1].to_bits().unwrap(), hs.to_bits().unwrap(), "last-layer tap != hidden_states");
    let taps_c = mc.hidden_states_at(&tokens, &[0, L - 1]).unwrap();
    for (g, c) in taps.iter().zip(&taps_c) {
        assert_eq!(g.to_bits().unwrap(), c.to_bits().unwrap(), "tap GPU != CPU");
    }
    let f32_kv = KvCacheConfig { store_dtype: Some(Dtype::F32), ..Default::default() };
    for kv in [f32_kv, KvCacheConfig { prefill_chunk: Some(3), ..f32_kv }] {
        let y = mg.forward(&tokens, &mut mg.new_cache_with(kv).unwrap(), false).unwrap();
        let (yt, tap) = mg.forward_tapped(&tokens, &mut mg.new_cache_with(kv).unwrap(), false, 0).unwrap();
        assert_eq!(yt.to_bits().unwrap(), y.to_bits().unwrap(), "forward_tapped logits != forward");
        assert_eq!(tap.to_bits().unwrap(), taps[0].to_bits().unwrap(), "forward_tapped residual != hidden_states_at");
    }

    let dvec: Vec<f32> = vals(D, 99, 1.0);
    let steer = |m: &rustmlx::nn::LlamaModel, alpha: f32| {
        let d = Array::from_slice(&dvec, &[D], m.device).unwrap();
        ResidualSteer::add_direction(0, PositionTarget::All, d, alpha).unwrap()
    };
    mg.steer = Some(steer(&mg, 0.0));
    assert_eq!(mg.hidden_states(&tokens).unwrap().to_bits().unwrap(), hs.to_bits().unwrap(), "alpha = 0 steering changed the forward");
    mg.steer = Some(steer(&mg, 0.75));
    mc.steer = Some(steer(&mc, 0.75));
    let sg = mg.hidden_states(&tokens).unwrap();
    assert_eq!(sg.to_bits().unwrap(), mc.hidden_states(&tokens).unwrap().to_bits().unwrap(), "steered GPU != CPU");
    assert_ne!(sg.to_bits().unwrap(), hs.to_bits().unwrap(), "steering had no effect");
    let st0 = mg.hidden_states_at(&tokens, &[0]).unwrap();
    let d = Array::from_slice(&dvec, &[D], Device::Gpu).unwrap();
    let want = rustmlx::steer::add_direction(&taps[0], &d, 0.75).unwrap();
    assert_eq!(st0[0].to_bits().unwrap(), want.to_bits().unwrap(), "steered tap != add_direction(unsteered tap)");
    let mut cache = mg.new_cache_with(f32_kv).unwrap();
    assert_eq!(mg.forward(&tokens, &mut cache, false).unwrap().to_bits().unwrap(), mg.logits_from_hidden(&sg).unwrap().to_bits().unwrap(), "steered cached != cacheless");
    mg.steer = None;

    let harmful = vec![tokens[..4].to_vec(), tokens[2..7].to_vec()];
    let harmless = vec![tokens[4..].to_vec(), tokens[1..5].to_vec()];
    let err = probe_moe_routing(&mg, &harmful, &harmless, &[0], 1).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(err.contains("not supported on gpt-oss"), "{err:?}");
    let bundle = probe_contrastive(&mg, &harmful, &harmless, &[0, 1], &DirectionConfig::default(), 2).unwrap();
    let ecfg = ExciseConfig { moe_experts: ExpertSelection::All, ..ExciseConfig::dense_default(L) };
    let err = excise_model(&mut mg, &bundle, &ecfg).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(err.contains("moe_experts is not supported on gpt-oss"), "{err:?}");
    let err = to_rank1_lora(&mg, &bundle, &Rank1LoraConfig::default_for(L)).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(err.contains("to_rank1_lora is not supported on gpt-oss"), "{err:?}");
}

/// gpt-oss has no native batched decode: `supports_batch_decode` is false, and a direct
/// `forward_batch_decode` / ragged `forward_batch_tokens` call (serve's draft-model path) runs
/// gpt-oss's own per-slot forward, so every slot's logits == its single-slot `forward` bit for bit
/// (the generic GQA batch would drop the sinks, window and expert biases).
#[test]
fn gpt_oss_batched_decode_matches_per_slot_forward() {
    let dir = TmpPath::dir("rustmlx_gpt_oss", "batch");
    let path = dir.join("gpt_oss.gguf");
    write_synth(&path);
    let m = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
    assert!(!m.supports_batch_decode());
    let f32_kv = KvCacheConfig { store_dtype: Some(Dtype::F32), ..Default::default() };
    let prompts: [&[u32]; 2] = [&[3, 17, 40, 9, 22, 31], &[5, 44, 12]]; // slot 0 past the window
    let fresh = || {
        prompts.map(|p| {
            let mut c = m.new_cache_with(f32_kv).unwrap();
            m.forward(p, &mut c, false).unwrap();
            c
        })
    };
    let single = |next: [&[u32]; 2]| -> Vec<u32> {
        let mut cs = fresh();
        let mut out = vec![];
        for (c, toks) in cs.iter_mut().zip(next) {
            out.extend(bits(&m.forward(toks, c, false).unwrap().to_vec().unwrap()));
        }
        out
    };
    let [mut c0, mut c1] = fresh();
    let got = m.forward_batch_decode(&[7, 29], &mut [&mut c0, &mut c1]).unwrap().to_vec().unwrap();
    assert_eq!(bits(&got), single([&[7], &[29]]), "gpt-oss batched decode != per-slot forward");
    let [mut c0, mut c1] = fresh();
    let got = m.forward_batch_tokens(&[&[7, 11], &[29]], &mut [&mut c0, &mut c1], false).unwrap().to_vec().unwrap();
    assert_eq!(bits(&got), single([&[7, 11], &[29]]), "gpt-oss ragged batch != per-slot forward");
}

/// `--context-shift` is refused on gpt-oss: its sliding-window layers (a window kept in the
/// gpt-oss extra, not `config.sliding_window`) would see shifted keys inside their window that
/// were outside it before the shift.
#[test]
fn gpt_oss_refuses_context_shift() {
    #[allow(dead_code)]
    #[path = "serve_persist/models.rs"]
    mod models;
    use rustmlx::serve::{PersistConfig, ServeConfig, serve_with_listener};
    let dir = TmpPath::dir("rustmlx_gpt_oss", "ctxshift");
    let path = dir.join("gpt_oss.gguf");
    write_synth(&path);
    let m = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
    let tok = models::build_chatml_tokenizer();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let persist = PersistConfig { context_shift: true, ..PersistConfig::default() };
    let cfg = ServeConfig { host: "127.0.0.1".into(), port: 0, slots: 1, ctx_size: 64, persist, ..ServeConfig::default() };
    // an accepted config starts serving: stop it through the ready handle, then fail
    let (tx, rx) = std::sync::mpsc::channel();
    let res = std::thread::scope(|s| {
        let jh = s.spawn(|| serve_with_listener(listener, &m, &tok, cfg, Some(tx)).map(drop));
        if let Ok(h) = rx.recv() {
            h.shutdown();
        }
        jh.join().unwrap()
    });
    match res {
        Err(rustmlx::Error::Unsupported(e)) => assert!(e.contains("--context-shift") && e.contains("sliding-window"), "{e}"),
        Err(e) => panic!("unexpected error {e}"),
        Ok(()) => panic!("gpt-oss --context-shift was accepted"),
    }
}
