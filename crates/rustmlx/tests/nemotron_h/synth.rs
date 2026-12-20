//! A tiny synthetic `nemotron_h_moe` file (pattern `MEA ME`: Mamba2, MoE, attention, Mamba2, MoE; Q8_0
//! experts) written here: GPU == CPU bit for bit, cached prefill == chunked prefill == token by token,
//! and the logits against an f64 scalar oracle of the reference graph over the values written.

#[path = "../support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

use super::*;
use reference::gguf::{GgufFormat, dequant_f32, repack};
use rustmlx::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustmlx::gguf_write::{GgufWriter, TensorSpec};
use rustmlx::kvcache::KvCacheConfig;
use std::collections::HashMap;
use std::path::Path;

const D: usize = 32;
const H: usize = 4;
const P: usize = 8;
const G: usize = 2;
const N: usize = 16;
const K: usize = 4;
const DI: usize = H * P;
const CD: usize = DI + 2 * G * N;
const NH: usize = 4;
const NKV: usize = 2;
const HD: usize = 8;
const E: usize = 8;
const TOPK: usize = 3;
const F: usize = 32;
const FS: usize = 64;
const V: usize = 264;
const EPS: f32 = 1e-5;
const PATTERN: &str = "MEAME";

struct Synth {
    t: HashMap<String, Vec<f32>>,
}

fn write_synth(path: &Path) -> Synth {
    write_dims(path, &Dims::TINY)
}

#[derive(Clone, Copy)]
struct Dims { d: usize, h: usize, p: usize, g: usize, n: usize, k: usize, nh: usize, nkv: usize, hd: usize, e: usize, topk: usize, f: usize, fs: usize, v: usize }

impl Dims {
    const TINY: Dims = Dims { d: D, h: H, p: P, g: G, n: N, k: K, nh: NH, nkv: NKV, hd: HD, e: E, topk: TOPK, f: F, fs: FS, v: V };
    /// Nano-like proportions at a size that still builds in a blink.
    const WIDE: Dims = Dims { d: 1024, h: 32, p: 32, g: 4, n: 128, k: 4, nh: 16, nkv: 2, hd: 64, e: 16, topk: 4, f: 512, fs: 1024, v: V };
    /// Nemotron-3 Nano's block shapes (16 experts instead of 128: the transient buffers do not depend on it).
    const NANO: Dims = Dims { d: 2688, h: 64, p: 64, g: 8, n: 128, k: 4, nh: 32, nkv: 2, hd: 128, e: 16, topk: 6, f: 1856, fs: 3712, v: V };
    fn di(&self) -> usize { self.h * self.p }
    fn cd(&self) -> usize { self.di() + 2 * self.g * self.n }
}

fn write_dims(path: &Path, dm: &Dims) -> Synth {
    let (di, cd, eps) = (dm.di(), dm.cd(), EPS);
    let arch = "nemotron_h_moe";
    let k = |s: &str| format!("{arch}.{s}");
    let ff: Vec<u32> = PATTERN.chars().map(|c| if c == 'E' { dm.f as u32 } else { 0 }).collect();
    let kv: Vec<u32> = PATTERN.chars().map(|c| if c == 'A' { dm.nkv as u32 } else { 0 }).collect();
    let md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        (k("block_count"), Value::U32(PATTERN.len() as u32)),
        (k("context_length"), Value::U32(256)),
        (k("embedding_length"), Value::U32(dm.d as u32)),
        (k("feed_forward_length"), Value::Array(ArrayValue::U32(ff))),
        (k("attention.head_count"), Value::U32(dm.nh as u32)),
        (k("attention.head_count_kv"), Value::Array(ArrayValue::U32(kv))),
        (k("attention.key_length"), Value::U32(dm.hd as u32)),
        (k("attention.value_length"), Value::U32(dm.hd as u32)),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(eps)),
        (k("ssm.conv_kernel"), Value::U32(dm.k as u32)),
        (k("ssm.state_size"), Value::U32(dm.n as u32)),
        (k("ssm.group_count"), Value::U32(dm.g as u32)),
        (k("ssm.inner_size"), Value::U32(di as u32)),
        (k("ssm.time_step_rank"), Value::U32(dm.h as u32)),
        (k("expert_count"), Value::U32(dm.e as u32)),
        (k("expert_used_count"), Value::U32(dm.topk as u32)),
        (k("expert_feed_forward_length"), Value::U32(dm.f as u32)),
        (k("expert_shared_feed_forward_length"), Value::U32(dm.fs as u32)),
        (k("expert_weights_norm"), Value::Bool(true)),
        (k("expert_weights_scale"), Value::F32(2.5)),
        (k("vocab_size"), Value::U32(dm.v as u32)),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String((0..dm.v).map(|i| format!("t{i}")).collect()))),
    ];
    let mut t: HashMap<String, Vec<f32>> = HashMap::new();
    let mut entries: Vec<(TensorSpec, Vec<u8>)> = vec![];
    let mut seed = 100u64;
    let mut float = |t: &mut HashMap<String, Vec<f32>>, entries: &mut Vec<(TensorSpec, Vec<u8>)>, name: String, shape: &[usize], scale: f32, offset: f32| {
        seed += 1;
        let v: Vec<f32> = rand(shape.iter().product(), seed, -scale, scale).into_iter().map(|x| x + offset).collect();
        entries.push((TensorSpec { name: name.clone(), ty: GgmlType::F32, dims: shape.iter().rev().copied().collect() }, v.iter().flat_map(|x| x.to_le_bytes()).collect()));
        t.insert(name, v);
    };
    float(&mut t, &mut entries, "token_embd.weight".into(), &[dm.v, dm.d], 1.0, 0.0);
    float(&mut t, &mut entries, "output_norm.weight".into(), &[dm.d], 0.2, 1.0);
    float(&mut t, &mut entries, "output.weight".into(), &[dm.v, dm.d], 0.4, 0.0);
    let mut eseed = 5000u64;
    for (i, c) in PATTERN.chars().enumerate() {
        let p = |s: &str| format!("blk.{i}.{s}");
        float(&mut t, &mut entries, p("attn_norm.weight"), &[dm.d], 0.2, 1.0);
        match c {
            'M' => {
                float(&mut t, &mut entries, p("ssm_in.weight"), &[di + cd + dm.h, dm.d], 0.35, 0.0);
                float(&mut t, &mut entries, p("ssm_conv1d.weight"), &[cd, dm.k], 0.5, 0.0);
                float(&mut t, &mut entries, p("ssm_conv1d.bias"), &[cd], 0.2, 0.0);
                float(&mut t, &mut entries, p("ssm_dt.bias"), &[dm.h], 0.5, -0.5);
                float(&mut t, &mut entries, p("ssm_a"), &[dm.h, 1], 0.4, -1.0);
                float(&mut t, &mut entries, p("ssm_d"), &[dm.h, 1], 0.3, 1.0);
                float(&mut t, &mut entries, p("ssm_norm.weight"), &[dm.g, di / dm.g], 0.2, 1.0);
                float(&mut t, &mut entries, p("ssm_out.weight"), &[dm.d, di], 0.3, 0.0);
            }
            'A' => {
                float(&mut t, &mut entries, p("attn_q.weight"), &[dm.nh * dm.hd, dm.d], 0.4, 0.0);
                float(&mut t, &mut entries, p("attn_k.weight"), &[dm.nkv * dm.hd, dm.d], 0.4, 0.0);
                float(&mut t, &mut entries, p("attn_v.weight"), &[dm.nkv * dm.hd, dm.d], 0.4, 0.0);
                float(&mut t, &mut entries, p("attn_output.weight"), &[dm.d, dm.nh * dm.hd], 0.3, 0.0);
            }
            _ => {
                float(&mut t, &mut entries, p("ffn_gate_inp.weight"), &[dm.e, dm.d], 0.8, 0.0);
                float(&mut t, &mut entries, p("exp_probs_b.bias"), &[dm.e], 0.3, 0.0);
                for (part, out, inp, scale) in [("up", dm.f, dm.d, 0.5f32), ("down", dm.d, dm.f, 0.4)] {
                    eseed += 1;
                    let w = rand(dm.e * out * inp, eseed, -scale, scale);
                    let raw = reference::gguf_quant::quantize(GgufFormat::Q8_0, &w, None).unwrap();
                    let pl = repack(GgufFormat::Q8_0, &raw, dm.e * out, inp).unwrap();
                    let deq: Vec<f32> = (0..dm.e * out * inp).map(|j| dequant_f32(GgufFormat::Q8_0, &pl, inp, j / inp, j % inp)).collect();
                    let name = p(&format!("ffn_{part}_exps.weight"));
                    entries.push((TensorSpec { name: name.clone(), ty: GgmlType::Q8_0, dims: vec![inp, out, dm.e] }, raw));
                    t.insert(name, deq);
                }
                float(&mut t, &mut entries, p("ffn_up_shexp.weight"), &[dm.fs, dm.d], 0.4, 0.0);
                float(&mut t, &mut entries, p("ffn_down_shexp.weight"), &[dm.d, dm.fs], 0.3, 0.0);
            }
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

fn rms(x: &[f64], w: &[f32]) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let r = 1.0 / (ms + EPS as f64).sqrt();
    x.iter().zip(w).map(|(v, &g)| v * r * g as f64).collect()
}

/// `W x` with `W [out, in]` row-major.
fn lin(w: &[f32], x: &[f64], out: usize) -> Vec<f64> {
    let inp = x.len();
    (0..out).map(|o| (0..inp).map(|i| w[o * inp + i] as f64 * x[i]).sum::<f64>()).collect()
}

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn relu2(x: f64) -> f64 {
    x.max(0.0).powi(2)
}

/// Logits `[T, V]` of the reference graph (Mamba2 scan sequential, attention causal NoPE, sigmoid MoE).
fn reference_logits(s: &Synth, tokens: &[u32]) -> Vec<f64> {
    let g = |n: &str| s.t[n].as_slice();
    let mut x: Vec<Vec<f64>> = tokens.iter().map(|&tk| g("token_embd.weight")[tk as usize * D..(tk as usize + 1) * D].iter().map(|&v| v as f64).collect()).collect();
    for (i, c) in PATTERN.chars().enumerate() {
        let p = |n: &str| format!("blk.{i}.{n}");
        let hn: Vec<Vec<f64>> = x.iter().map(|r| rms(r, g(&p("attn_norm.weight")))).collect();
        let out: Vec<Vec<f64>> = match c {
            'M' => {
                let mut conv_hist: Vec<Vec<f64>> = vec![vec![0.0; CD]; K - 1];
                let mut st = vec![0f64; H * P * N];
                let (a, d, dtb) = (g(&p("ssm_a")), g(&p("ssm_d")), g(&p("ssm_dt.bias")));
                hn.iter()
                    .map(|h| {
                        let pr = lin(g(&p("ssm_in.weight")), h, DI + CD + H);
                        let (z, xbc, dtr) = (&pr[..DI], &pr[DI..DI + CD], &pr[DI + CD..]);
                        conv_hist.push(xbc.to_vec());
                        let n = conv_hist.len();
                        let cw = g(&p("ssm_conv1d.weight"));
                        let u: Vec<f64> = (0..CD).map(|ch| silu((0..K).map(|j| conv_hist[n - K + j][ch] * cw[ch * K + j] as f64).sum::<f64>() + g(&p("ssm_conv1d.bias"))[ch] as f64)).collect();
                        let mut y = vec![0f64; DI];
                        for hh in 0..H {
                            let sp = |v: f64| if v > 20.0 { v } else { (1.0 + v.exp()).ln() };
                            let dt = sp(dtr[hh] + dtb[hh] as f64);
                            let da = (dt * a[hh] as f64).exp();
                            let gr = hh / (H / G);
                            for pp in 0..P {
                                let row = (hh * P + pp) * N;
                                let xv = u[hh * P + pp];
                                let mut acc = 0.0;
                                for nn in 0..N {
                                    let (bn, cn) = (u[DI + gr * N + nn], u[DI + G * N + gr * N + nn]);
                                    st[row + nn] = st[row + nn] * da + bn * xv * dt;
                                    acc += st[row + nn] * cn;
                                }
                                y[hh * P + pp] = acc + d[hh] as f64 * xv;
                            }
                        }
                        let gated: Vec<f64> = y.iter().zip(z).map(|(a, b)| a * silu(*b)).collect();
                        let mut norm = vec![];
                        for gr in 0..G {
                            let seg = &gated[gr * DI / G..(gr + 1) * DI / G];
                            norm.extend(rms(seg, &g(&p("ssm_norm.weight"))[gr * DI / G..(gr + 1) * DI / G]));
                        }
                        lin(g(&p("ssm_out.weight")), &norm, D)
                    })
                    .collect()
            }
            'A' => {
                let q: Vec<Vec<f64>> = hn.iter().map(|h| lin(g(&p("attn_q.weight")), h, NH * HD)).collect();
                let kk: Vec<Vec<f64>> = hn.iter().map(|h| lin(g(&p("attn_k.weight")), h, NKV * HD)).collect();
                let vv: Vec<Vec<f64>> = hn.iter().map(|h| lin(g(&p("attn_v.weight")), h, NKV * HD)).collect();
                (0..x.len())
                    .map(|pos| {
                        let mut o = vec![0f64; NH * HD];
                        for hh in 0..NH {
                            let kvh = hh / (NH / NKV);
                            let sc: Vec<f64> = (0..=pos).map(|j| (0..HD).map(|e| q[pos][hh * HD + e] * kk[j][kvh * HD + e]).sum::<f64>() / (HD as f64).sqrt()).collect();
                            let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                            let ex: Vec<f64> = sc.iter().map(|v| (v - m).exp()).collect();
                            let z: f64 = ex.iter().sum();
                            for e in 0..HD {
                                o[hh * HD + e] = (0..=pos).map(|j| ex[j] / z * vv[j][kvh * HD + e]).sum();
                            }
                        }
                        lin(g(&p("attn_output.weight")), &o, D)
                    })
                    .collect()
            }
            _ => hn
                .iter()
                .map(|h| {
                    let sc: Vec<f64> = lin(g(&p("ffn_gate_inp.weight")), h, E).iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect();
                    let bias = g(&p("exp_probs_b.bias"));
                    let mut ids: Vec<usize> = (0..E).collect();
                    ids.sort_by(|&a, &b| (sc[b] + bias[b] as f64).partial_cmp(&(sc[a] + bias[a] as f64)).unwrap());
                    let sel = &ids[..TOPK];
                    let den: f64 = sel.iter().map(|&e| sc[e]).sum::<f64>() + 1e-20;
                    let mut out = vec![0f64; D];
                    for &e in sel {
                        let up = lin(&g(&p("ffn_up_exps.weight"))[e * F * D..(e + 1) * F * D], h, F);
                        let a: Vec<f64> = up.iter().map(|&v| relu2(v)).collect();
                        let dn = lin(&g(&p("ffn_down_exps.weight"))[e * D * F..(e + 1) * D * F], &a, D);
                        for (o, v) in out.iter_mut().zip(dn) {
                            *o += sc[e] / den * 2.5 * v;
                        }
                    }
                    let sup: Vec<f64> = lin(g(&p("ffn_up_shexp.weight")), h, FS).iter().map(|&v| relu2(v)).collect();
                    for (o, v) in out.iter_mut().zip(lin(g(&p("ffn_down_shexp.weight")), &sup, D)) {
                        *o += v;
                    }
                    out
                })
                .collect(),
        };
        for (xr, o) in x.iter_mut().zip(out) {
            for (a, b) in xr.iter_mut().zip(o) {
                *a += b;
            }
        }
    }
    x.iter().flat_map(|r| lin(g("output.weight"), &rms(r, g("output_norm.weight")), V)).collect()
}

fn f32_cache(m: &rustmlx::nn::LlamaModel, chunk: Option<usize>) -> rustmlx::nn::KvCache {
    m.new_cache_with(KvCacheConfig { store_dtype: Some(rustmlx::Dtype::F32), prefill_chunk: chunk, ..Default::default() }).unwrap()
}

#[test]
fn synthetic_file_matches_f64_oracle_and_is_schedule_independent() {
    let _g = serial();
    let dir = TmpPath::new("nemotron_h_synth", "nh.gguf");
    let path: &Path = dir.as_ref();
    let s = write_synth(path);
    let toks: Vec<u32> = (0..11).map(|i| (i * 7 + 3) % 40).collect();
    let want = reference_logits(&s, &toks);
    let mut per_dev = vec![];
    for dev in [Device::Cpu, Device::Gpu] {
        let m = Gguf::open(path, dev).unwrap().load_model().unwrap();
        assert_eq!(m.nemotron_h.as_ref().unwrap().layers.len(), PATTERN.len());
        let one = m.forward(&toks, &mut f32_cache(&m, None), false).unwrap().to_vec().unwrap();
        let worst = one.iter().zip(&want).map(|(a, b)| (*a as f64 - b).abs()).fold(0f64, f64::max);
        assert!(worst < 5e-4, "{dev:?}: logits differ from the f64 oracle by {worst}");
        let chunked = m.forward(&toks, &mut f32_cache(&m, Some(4)), false).unwrap().to_vec().unwrap();
        let mut c = f32_cache(&m, None);
        let mut step = vec![];
        for &t in &toks {
            step.extend(m.forward(&[t], &mut c, false).unwrap().to_vec().unwrap());
        }
        let b = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(b(&one), b(&chunked), "{dev:?}: chunked prefill != one call");
        assert_eq!(b(&one), b(&step), "{dev:?}: token by token != one call");
        per_dev.push(b(&one));
    }
    assert_eq!(per_dev[0], per_dev[1], "GPU != CPU");
}

fn gpt2_byte_char(b: u8) -> char {
    let direct = |p: u8| (33..=126).contains(&p) || (161..=172).contains(&p) || p >= 174;
    if direct(b) { b as char } else { char::from_u32(256 + (0..b).filter(|&p| !direct(p)).count() as u32).unwrap() }
}

/// A byte-level ChatML tokenizer over the model's `V` ids.
fn tokenizer() -> rustmlx::tokenizer::Tokenizer {
    let mut tokens: Vec<String> = (0u8..=255).map(|b| gpt2_byte_char(b).to_string()).collect();
    let mut types = vec![1i32; 256];
    for sp in ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|endoftext|>", "<pad>", "<extra0>", "<extra1>"] {
        tokens.push(sp.into());
        types.push(3);
    }
    assert_eq!(tokens.len(), V);
    let h = rustmlx::gguf::Header {
        version: 3,
        alignment: 32,
        metadata: vec![
            ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
            ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
            ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types))),
            ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
            ("tokenizer.ggml.eos_token_id".into(), Value::U32(257)),
        ],
        tensors: vec![],
        data_start: 32,
    };
    rustmlx::tokenizer::Tokenizer::from_gguf_header(&h).unwrap()
}

fn load(path: &Path, opts: rustmlx::gguf::GgufLoadOptions) -> rustmlx::nn::LlamaModel {
    Gguf::open(path, Device::Gpu).unwrap().load_model_with(opts).unwrap()
}

#[test]
fn unsupported_features_are_refused_by_name() {
    let _g = serial();
    let dir = TmpPath::new("nemotron_h_refuse", "nh.gguf");
    let path: &Path = dir.as_ref();
    write_synth(path);
    let m = load(path, Default::default());
    assert!(!m.is_f32_residual(), "no flag was passed");
    let mut c = f32_cache(&m, None);
    m.forward(&[1, 2, 3], &mut c, true).unwrap();
    let named = |e: rustmlx::Error| {
        let s = e.to_string();
        assert!(s.contains("Nemotron-H") && !s.contains("--f32-residual"), "{s}");
    };
    named(c.forward_speculative(&m, &[4, 5]).unwrap_err());
    assert_eq!(m.adapter_unsupported_arch(), Some("Nemotron-H"));
    assert!(m.steerable_layers().unwrap_err().to_string().contains("Nemotron-H"));
    assert!(m.hidden_states_at(&[1, 2], &[0]).unwrap_err().to_string().contains("Nemotron-H"));
    named(rustmlx::lora::LoraAdapter::new(&m, Default::default()).err().unwrap());
    named(rustmlx::finetune::FullTrainer::new(&m, Default::default()).err().unwrap());
    named(rustmlx::abliterate::check_excise_supported(&m, &rustmlx::abliterate::ExciseConfig::dense_default(5)).unwrap_err());
    // --f32-residual is accepted as a no-op: same bits, and the refusals still name the architecture
    let toks = [3u32, 9, 27];
    let (a, b) = (load(path, Default::default()), load(path, rustmlx::gguf::GgufLoadOptions { f32_residual: true, ..Default::default() }));
    assert_eq!(bits(&a.forward(&toks, &mut f32_cache(&a, None), false).unwrap()), bits(&b.forward(&toks, &mut f32_cache(&b, None), false).unwrap()));
    named(rustmlx::lora::LoraAdapter::new(&b, Default::default()).err().unwrap());
}

#[test]
fn serve_refuses_adapters_draft_models_and_context_shift_and_answers_chat() {
    let _g = serial();
    let dir = TmpPath::new("nemotron_h_serve", "nh.gguf");
    let path: &Path = dir.as_ref();
    write_synth(path);
    let m = load(path, Default::default());
    let tok = tokenizer();
    let cfg = || rustmlx::serve::ServeConfig { port: 0, slots: 1, ctx_size: 256, default_max_tokens: 8, alias: "nh".into(), ..Default::default() };
    let bind = || std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let why = |r: rustmlx::Result<_>| r.err().expect("refused").to_string();
    let mut c = cfg();
    c.persist.context_shift = true;
    let e = why(rustmlx::serve::serve_with_listener(bind(), &m, &tok, c, None));
    assert!(e.contains("--context-shift"), "{e}");
    let mut c = cfg();
    c.lora = vec![rustmlx::serve::LoraSpec { path: "/nonexistent".into(), scale: 1.0 }];
    let e = why(rustmlx::serve::serve_with_listener(bind(), &m, &tok, c, None));
    assert!(e.contains("Nemotron-H"), "{e}");
    let e = why(rustmlx::serve::serve_with_listener_spec(bind(), &m, Some(&m), &tok, cfg(), None));
    assert!(e.contains("recurrent") || e.contains("attention-only"), "{e}");
    // and it serves: the same chat twice (the second reuses the stored Mamba2 state) answers alike
    let listener = bind();
    let (tx, rx) = std::sync::mpsc::channel();
    let body = r#"{"messages":[{"role":"user","content":"hello there"}],"max_tokens":6,"temperature":0}"#;
    let (answers, _) = std::thread::scope(|sc| {
        let jh = sc.spawn(|| rustmlx::serve::serve_with_listener(listener, &m, &tok, cfg(), Some(tx)).unwrap());
        let h = rx.recv().unwrap();
        let ask = || {
            use std::io::{Read, Write};
            let mut s = std::net::TcpStream::connect(h.local_addr()).unwrap();
            write!(s, "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
            let mut r = String::new();
            s.read_to_string(&mut r).unwrap();
            assert!(r.starts_with("HTTP/1.1 200"), "{r}");
            r.split("\"content\":").nth(1).unwrap().split('"').nth(1).unwrap().to_string()
        };
        let a = (ask(), ask());
        h.shutdown();
        jh.join().unwrap().1.unwrap();
        (a, ())
    });
    assert_eq!(answers.0, answers.1);
}

#[test]
fn weight_bytes_count_every_block_and_stay_near_the_file() {
    let _g = serial();
    let dir = TmpPath::new("nemotron_h_bytes", "nh.gguf");
    let path: &Path = dir.as_ref();
    write_synth(path);
    let g = Gguf::open(path, Device::Gpu).unwrap();
    let (file, n): (usize, usize) = (g.tensors().iter().map(|t| t.nbytes).sum(), g.tensors().len());
    let m = g.load_model().unwrap();
    let w = m.weight_bytes();
    // every tensor is held (page-rounded buffers, a few derived conv taps): never below the file, and within a page per tensor
    assert!(w >= file * 95 / 100, "weight_bytes {w} is below the file's {file} bytes");
    assert!(w <= file + n * 16384 * 2, "weight_bytes {w} for a {file} byte file of {n} tensors");
    assert_eq!(w, m.base_weight_bytes());
    // a model without its blocks is smaller by at least the blocks' bytes
    let mut cut = Gguf::open(path, Device::Gpu).unwrap().load_model().unwrap();
    cut.nemotron_h.as_mut().unwrap().layers.truncate(1);
    assert!(cut.weight_bytes() + file / 4 < w, "{} vs {w}", cut.weight_bytes());
}

fn prefill_peak(dims: &Dims, tokens: usize, chunk: usize) -> (usize, usize) {
    let dir = TmpPath::new("nemotron_h_peak", "nh.gguf");
    let path: &Path = dir.as_ref();
    write_dims(path, dims);
    let m = load(path, Default::default());
    let toks: Vec<u32> = (0..tokens as u32).map(|i| (i * 7 + 3) % 200).collect();
    let cfg = KvCacheConfig { prefill_chunk: Some(chunk), ..Default::default() };
    m.forward(&toks, &mut m.new_cache_with(cfg).unwrap(), true).unwrap().eval().unwrap(); // warm
    let live = rustmlx::alloc::live_bytes();
    rustmlx::alloc::reset_peak();
    let mut cache = m.new_cache_with(cfg).unwrap();
    m.forward(&toks, &mut cache, true).unwrap().eval().unwrap();
    let measured = (rustmlx::alloc::peak_bytes() - live) as usize;
    let est = m.kv_estimate(toks.len(), toks.len() + 1, &cfg, rustmlx::kvcache::KvUse::PromptThenDecode);
    eprintln!("measured peak {measured}, estimated peak {} (stored {})", est.peak_bytes, est.bytes);
    (measured, est.peak_bytes)
}

#[test]
fn prefill_peak_is_within_the_estimate() {
    let _g = serial();
    let (measured, est) = prefill_peak(&Dims::WIDE, 768, 384);
    assert!(est >= measured, "the estimate {est} is below the measured peak {measured}");
    assert!(est <= measured * 2, "the estimate {est} is far above the measured peak {measured}");
}

/// Nano's block shapes (about 1 GB of weights on disk); run to calibrate the estimate.
#[test]
#[ignore]
fn prefill_peak_at_nano_shapes() {
    let _g = serial();
    for (t, c) in [(512, 512), (1024, 512), (2048, 2048)] {
        let (m, e) = prefill_peak(&Dims::NANO, t, c);
        eprintln!("t={t} chunk={c}: measured {m} est {e} ratio {:.2}", e as f64 / m as f64);
    }
}
