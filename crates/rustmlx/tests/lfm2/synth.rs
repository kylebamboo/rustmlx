//! A tiny synthetic `lfm2moe` file (layers `C C A C A`: conv, conv, attention, conv, attention; the first two feed-forwards
//! dense, the rest sparse with Q8_0 experts) and a dense `lfm2` one, written here: GPU == CPU bit for bit, cached prefill ==
//! chunked prefill == token by token, and the logits against an f64 scalar oracle of the reference graph over the values
//! written.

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
const NH: usize = 4;
const NKV: usize = 2;
const HD: usize = 8;
const K: usize = 3;
const E: usize = 8;
const TOPK: usize = 3;
const FF: usize = 48;
const FE: usize = 32;
const V: usize = 264;
const EPS: f32 = 1e-5;
const THETA: f64 = 10000.0;
const MOE_LAYERS: &str = "CCACA";
const DENSE_LAYERS: &str = "CACA";

struct Synth {
    t: HashMap<String, Vec<f32>>,
    layers: &'static str,
    moe: bool,
}

fn write_synth(path: &Path, moe: bool) -> Synth {
    write_synth_with(path, moe, &[])
}

/// As [`write_synth`], with metadata entries replaced or added (`arch.`-prefixed keys without the prefix).
fn write_synth_with(path: &Path, moe: bool, tweaks: &[(&str, Value)]) -> Synth {
    let layers = if moe { MOE_LAYERS } else { DENSE_LAYERS };
    let arch = if moe { "lfm2moe" } else { "lfm2" };
    let k = |s: &str| format!("{arch}.{s}");
    let kv: Vec<u32> = layers.chars().map(|c| if c == 'A' { NKV as u32 } else { 0 }).collect();
    let mut md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        (k("block_count"), Value::U32(layers.len() as u32)),
        (k("context_length"), Value::U32(256)),
        (k("embedding_length"), Value::U32(D as u32)),
        (k("feed_forward_length"), Value::U32(FF as u32)),
        (k("attention.head_count"), Value::U32(NH as u32)),
        (k("attention.head_count_kv"), Value::Array(ArrayValue::U32(kv))),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(EPS)),
        (k("rope.freq_base"), Value::F32(THETA as f32)),
        (k("shortconv.l_cache"), Value::U32(K as u32)),
        (k("vocab_size"), Value::U32(V as u32)),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String((0..V).map(|i| format!("t{i}")).collect()))),
    ];
    if moe {
        md.extend([
            (k("expert_count"), Value::U32(E as u32)),
            (k("expert_used_count"), Value::U32(TOPK as u32)),
            (k("expert_feed_forward_length"), Value::U32(FE as u32)),
            (k("leading_dense_block_count"), Value::U32(2)),
            (k("expert_gating_func"), Value::U32(2)),
        ]);
    }
    for (key, val) in tweaks {
        let key = k(key);
        match md.iter_mut().find(|(n, _)| *n == key) {
            Some((_, v)) => *v = val.clone(),
            None => md.push((key, val.clone())),
        }
    }
    let mut t: HashMap<String, Vec<f32>> = HashMap::new();
    let mut entries: Vec<(TensorSpec, Vec<u8>)> = vec![];
    let mut seed = 100u64;
    let mut float = |t: &mut HashMap<String, Vec<f32>>, entries: &mut Vec<(TensorSpec, Vec<u8>)>, name: String, shape: &[usize], scale: f32, offset: f32| {
        seed += 1;
        let v: Vec<f32> = rand(shape.iter().product(), seed, -scale, scale).into_iter().map(|x| x + offset).collect();
        entries.push((TensorSpec { name: name.clone(), ty: GgmlType::F32, dims: shape.iter().rev().copied().collect() }, v.iter().flat_map(|x| x.to_le_bytes()).collect()));
        t.insert(name, v);
    };
    float(&mut t, &mut entries, "token_embd.weight".into(), &[V, D], 1.0, 0.0);
    float(&mut t, &mut entries, "token_embd_norm.weight".into(), &[D], 0.2, 1.0);
    if !moe {
        float(&mut t, &mut entries, "output.weight".into(), &[V, D], 0.4, 0.0);
    }
    let mut eseed = 5000u64;
    for (i, c) in layers.chars().enumerate() {
        let p = |s: &str| format!("blk.{i}.{s}");
        float(&mut t, &mut entries, p("attn_norm.weight"), &[D], 0.2, 1.0);
        float(&mut t, &mut entries, p("ffn_norm.weight"), &[D], 0.2, 1.0);
        if c == 'C' {
            float(&mut t, &mut entries, p("shortconv.in_proj.weight"), &[3 * D, D], 0.35, 0.0);
            float(&mut t, &mut entries, p("shortconv.conv.weight"), &[D, K], 0.6, 0.0);
            float(&mut t, &mut entries, p("shortconv.out_proj.weight"), &[D, D], 0.3, 0.0);
        } else {
            float(&mut t, &mut entries, p("attn_q.weight"), &[NH * HD, D], 0.4, 0.0);
            float(&mut t, &mut entries, p("attn_k.weight"), &[NKV * HD, D], 0.4, 0.0);
            float(&mut t, &mut entries, p("attn_v.weight"), &[NKV * HD, D], 0.4, 0.0);
            float(&mut t, &mut entries, p("attn_output.weight"), &[D, NH * HD], 0.3, 0.0);
            float(&mut t, &mut entries, p("attn_q_norm.weight"), &[HD], 0.3, 1.0);
            float(&mut t, &mut entries, p("attn_k_norm.weight"), &[HD], 0.3, 1.0);
        }
        if !moe || i < 2 {
            float(&mut t, &mut entries, p("ffn_gate.weight"), &[FF, D], 0.5, 0.0);
            float(&mut t, &mut entries, p("ffn_up.weight"), &[FF, D], 0.5, 0.0);
            float(&mut t, &mut entries, p("ffn_down.weight"), &[D, FF], 0.4, 0.0);
        } else {
            float(&mut t, &mut entries, p("ffn_gate_inp.weight"), &[E, D], 0.8, 0.0);
            float(&mut t, &mut entries, p("exp_probs_b.bias"), &[E], 0.3, 0.0);
            for (part, out, inp, scale) in [("gate", FE, D, 0.5f32), ("up", FE, D, 0.5), ("down", D, FE, 0.4)] {
                eseed += 1;
                let w = rand(E * out * inp, eseed, -scale, scale);
                let raw = reference::gguf_quant::quantize(GgufFormat::Q8_0, &w, None).unwrap();
                let pl = repack(GgufFormat::Q8_0, &raw, E * out, inp).unwrap();
                let deq: Vec<f32> = (0..E * out * inp).map(|j| dequant_f32(GgufFormat::Q8_0, &pl, inp, j / inp, j % inp)).collect();
                let name = p(&format!("ffn_{part}_exps.weight"));
                entries.push((TensorSpec { name: name.clone(), ty: GgmlType::Q8_0, dims: vec![inp, out, E] }, raw));
                t.insert(name, deq);
            }
        }
    }
    let specs: Vec<TensorSpec> = entries.iter().map(|(s, _)| s.clone()).collect();
    let mut w = GgufWriter::new(std::fs::File::create(path).unwrap(), &md, specs).unwrap();
    for (_, b) in &entries {
        w.write_tensor(b).unwrap();
    }
    w.finish().unwrap();
    Synth { t, layers, moe }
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

/// Rotate each head of `v` (`heads * HD`) by position `pos`: pairs `(i, i + HD / 2)`.
fn rope(v: &[f64], heads: usize, pos: usize) -> Vec<f64> {
    let mut o = v.to_vec();
    for h in 0..heads {
        for i in 0..HD / 2 {
            let a = pos as f64 * THETA.powf(-2.0 * i as f64 / HD as f64);
            let (c, s) = (a.cos(), a.sin());
            let (x0, x1) = (v[h * HD + i], v[h * HD + i + HD / 2]);
            o[h * HD + i] = x0 * c - x1 * s;
            o[h * HD + i + HD / 2] = x1 * c + x0 * s;
        }
    }
    o
}

/// Logits `[T, V]` of the reference graph (conv layers causal with a zero start, attention causal with RoPE and q/k norms).
fn reference_logits(s: &Synth, tokens: &[u32]) -> Vec<f64> {
    let g = |n: &str| s.t[n].as_slice();
    let mut x: Vec<Vec<f64>> = tokens.iter().map(|&tk| g("token_embd.weight")[tk as usize * D..(tk as usize + 1) * D].iter().map(|&v| v as f64).collect()).collect();
    for (i, c) in s.layers.chars().enumerate() {
        let p = |n: &str| format!("blk.{i}.{n}");
        let hn: Vec<Vec<f64>> = x.iter().map(|r| rms(r, g(&p("attn_norm.weight")))).collect();
        let out: Vec<Vec<f64>> = if c == 'C' {
            let mut hist: Vec<Vec<f64>> = vec![vec![0.0; D]; K - 1];
            let cw = g(&p("shortconv.conv.weight"));
            hn.iter()
                .map(|h| {
                    let pr = lin(g(&p("shortconv.in_proj.weight")), h, 3 * D);
                    let (b, cc, xx) = (&pr[..D], &pr[D..2 * D], &pr[2 * D..]);
                    hist.push((0..D).map(|j| b[j] * xx[j]).collect());
                    let n = hist.len();
                    let y: Vec<f64> = (0..D).map(|ch| cc[ch] * (0..K).map(|j| hist[n - K + j][ch] * cw[ch * K + j] as f64).sum::<f64>()).collect();
                    lin(g(&p("shortconv.out_proj.weight")), &y, D)
                })
                .collect()
        } else {
            let head_norm = |v: &[f64], heads: usize, w: &[f32]| -> Vec<f64> { (0..heads).flat_map(|h| rms(&v[h * HD..(h + 1) * HD], w)).collect() };
            let q: Vec<Vec<f64>> = hn.iter().enumerate().map(|(pos, h)| rope(&head_norm(&lin(g(&p("attn_q.weight")), h, NH * HD), NH, g(&p("attn_q_norm.weight"))), NH, pos)).collect();
            let kk: Vec<Vec<f64>> = hn.iter().enumerate().map(|(pos, h)| rope(&head_norm(&lin(g(&p("attn_k.weight")), h, NKV * HD), NKV, g(&p("attn_k_norm.weight"))), NKV, pos)).collect();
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
        };
        for (xr, o) in x.iter_mut().zip(out) {
            for (a, b) in xr.iter_mut().zip(o) {
                *a += b;
            }
        }
        let ffn: Vec<Vec<f64>> = x
            .iter()
            .map(|r| {
                let h = rms(r, g(&p("ffn_norm.weight")));
                if !s.moe || i < 2 {
                    let a: Vec<f64> = lin(g(&p("ffn_gate.weight")), &h, FF).iter().zip(lin(g(&p("ffn_up.weight")), &h, FF)).map(|(gt, u)| silu(*gt) * u).collect();
                    return lin(g(&p("ffn_down.weight")), &a, D);
                }
                let sc: Vec<f64> = lin(g(&p("ffn_gate_inp.weight")), &h, E).iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect();
                let bias = g(&p("exp_probs_b.bias"));
                let mut ids: Vec<usize> = (0..E).collect();
                ids.sort_by(|&a, &b| (sc[b] + bias[b] as f64).partial_cmp(&(sc[a] + bias[a] as f64)).unwrap());
                let sel = &ids[..TOPK];
                let den: f64 = sel.iter().map(|&e| sc[e]).sum::<f64>() + 1e-20;
                let mut out = vec![0f64; D];
                for &e in sel {
                    let at = |n: &str, rows: usize, cols: usize| g(&p(n))[e * rows * cols..(e + 1) * rows * cols].to_vec();
                    let a: Vec<f64> = lin(&at("ffn_gate_exps.weight", FE, D), &h, FE).iter().zip(lin(&at("ffn_up_exps.weight", FE, D), &h, FE)).map(|(gt, u)| silu(*gt) * u).collect();
                    for (o, v) in out.iter_mut().zip(lin(&at("ffn_down_exps.weight", D, FE), &a, D)) {
                        *o += sc[e] / den * v;
                    }
                }
                out
            })
            .collect();
        for (xr, o) in x.iter_mut().zip(ffn) {
            for (a, b) in xr.iter_mut().zip(o) {
                *a += b;
            }
        }
    }
    let head = if s.moe { g("token_embd.weight") } else { g("output.weight") };
    x.iter().flat_map(|r| lin(head, &rms(r, g("token_embd_norm.weight")), V)).collect()
}

fn f32_cache(m: &rustmlx::nn::LlamaModel, chunk: Option<usize>) -> rustmlx::nn::KvCache {
    m.new_cache_with(KvCacheConfig { store_dtype: Some(rustmlx::Dtype::F32), prefill_chunk: chunk, ..Default::default() }).unwrap()
}

fn check_file(moe: bool) {
    let _g = serial();
    let dir = TmpPath::new("lfm2_synth", "m.gguf");
    let path: &Path = dir.as_ref();
    let s = write_synth(path, moe);
    let toks: Vec<u32> = (0..11).map(|i| (i * 7 + 3) % 40).collect();
    let want = reference_logits(&s, &toks);
    let mut per_dev = vec![];
    for dev in [Device::Cpu, Device::Gpu] {
        let m = Gguf::open(path, dev).unwrap().load_model().unwrap();
        assert_eq!(m.nemotron_h.as_ref().unwrap().layers.len(), 2 * s.layers.len());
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
        // no cache: the training / scoring path, attention over unrounded K/V
        let plain = m.hidden_states(&toks).unwrap();
        let logits = m.logits_from_hidden(&plain).unwrap();
        assert_eq!(b(&logits.to_vec().unwrap()), b(&one), "{dev:?}: cache-less forward != cached");
        per_dev.push(b(&one));
    }
    assert_eq!(per_dev[0], per_dev[1], "GPU != CPU");
}

#[test]
fn moe_file_matches_f64_oracle_and_is_schedule_independent() {
    check_file(true);
}

#[test]
fn dense_file_matches_f64_oracle_and_is_schedule_independent() {
    check_file(false);
}

fn load(path: &Path, opts: rustmlx::gguf::GgufLoadOptions) -> rustmlx::nn::LlamaModel {
    Gguf::open(path, Device::Gpu).unwrap().load_model_with(opts).unwrap()
}

#[test]
fn unsupported_features_are_refused_by_name() {
    let _g = serial();
    let dir = TmpPath::new("lfm2_refuse", "m.gguf");
    let path: &Path = dir.as_ref();
    write_synth(path, true);
    let m = load(path, Default::default());
    let mut c = f32_cache(&m, None);
    m.forward(&[1, 2, 3], &mut c, true).unwrap();
    let named = |e: rustmlx::Error| {
        let s = e.to_string();
        assert!(s.contains("LFM2") && !s.contains("Nemotron"), "{s}");
    };
    named(c.forward_speculative(&m, &[4, 5]).unwrap_err());
    assert_eq!(m.adapter_unsupported_arch(), Some("LFM2"));
    assert!(m.steerable_layers().unwrap_err().to_string().contains("LFM2"));
    assert!(m.hidden_states_at(&[1, 2], &[0]).unwrap_err().to_string().contains("LFM2"));
    named(rustmlx::lora::LoraAdapter::new(&m, Default::default()).err().unwrap());
    named(rustmlx::finetune::FullTrainer::new(&m, Default::default()).err().unwrap());
    named(rustmlx::abliterate::check_excise_supported(&m, &rustmlx::abliterate::ExciseConfig::dense_default(5)).unwrap_err());
}

#[test]
fn files_the_loader_cannot_run_are_refused() {
    let _g = serial();
    for (key, val, want) in [
        ("rope.scaling.type", Value::String("yarn".into()), "RoPE scaling"),
        ("attention.sliding_window", Value::U32(64), "sliding-window"),
        ("decision_block_count", Value::U32(1), "decision"),
        ("expert_gating_func", Value::U32(1), "sigmoid"),
        ("shortconv.l_cache", Value::U32(1), "at least 2"),
        ("expert_used_count", Value::U32(9), "expert_used_count"),
    ] {
        let dir = TmpPath::new("lfm2_bad", "m.gguf");
        let path: &Path = dir.as_ref();
        write_synth_with(path, true, &[(key, val)]);
        let e = Gguf::open(path, Device::Cpu).unwrap().load_model().err().expect(key).to_string();
        assert!(e.contains(want), "{key}: {e}");
    }
}

#[test]
fn weight_bytes_count_every_block_and_stay_near_the_file() {
    let _g = serial();
    let dir = TmpPath::new("lfm2_bytes", "m.gguf");
    let path: &Path = dir.as_ref();
    write_synth(path, true);
    let g = Gguf::open(path, Device::Gpu).unwrap();
    let (file, n): (usize, usize) = (g.tensors().iter().map(|t| t.nbytes).sum(), g.tensors().len());
    let m = g.load_model().unwrap();
    let w = m.weight_bytes();
    assert!(w >= file * 95 / 100, "weight_bytes {w} is below the file's {file} bytes");
    assert!(w <= file + n * 16384 * 2, "weight_bytes {w} for a {file} byte file of {n} tensors");
    assert_eq!(w, m.base_weight_bytes());
    let mut cut = Gguf::open(path, Device::Gpu).unwrap().load_model().unwrap();
    cut.nemotron_h.as_mut().unwrap().layers.truncate(2);
    assert!(cut.weight_bytes() + file / 4 < w, "{} vs {w}", cut.weight_bytes());
}

#[test]
fn serve_answers_chat_and_reuses_the_conv_state() {
    let _g = serial();
    let dir = TmpPath::new("lfm2_serve", "m.gguf");
    let path: &Path = dir.as_ref();
    write_synth(path, true);
    let m = load(path, Default::default());
    let tok = tokenizer();
    let cfg = || rustmlx::serve::ServeConfig { port: 0, slots: 1, ctx_size: 256, default_max_tokens: 8, alias: "lfm2".into(), ..Default::default() };
    let bind = || std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let mut c = cfg();
    c.persist.context_shift = true;
    let e = rustmlx::serve::serve_with_listener(bind(), &m, &tok, c, None).err().expect("refused").to_string();
    assert!(e.contains("--context-shift"), "{e}");
    let listener = bind();
    let (tx, rx) = std::sync::mpsc::channel();
    let body = r#"{"messages":[{"role":"user","content":"hello there"}],"max_tokens":6,"temperature":0}"#;
    let answers = std::thread::scope(|sc| {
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
        a
    });
    assert_eq!(answers.0, answers.1);
}

fn gpt2_byte_char(b: u8) -> char {
    let direct = |p: u8| (33..=126).contains(&p) || (161..=172).contains(&p) || p >= 174;
    if direct(b) { b as char } else { char::from_u32(256 + (0..b).filter(|&p| !direct(p)).count() as u32).unwrap() }
}

/// A byte-level ChatML tokenizer over the model's `V` ids.
fn tokenizer() -> rustmlx::tokenizer::Tokenizer {
    let mut tokens: Vec<String> = (0u8..=255).map(|b| gpt2_byte_char(b).to_string()).collect();
    let mut types = vec![1i32; 256];
    for sp in ["<|im_start|>", "<|im_end|>", "<|startoftext|>", "<|endoftext|>", "<pad>", "<extra0>", "<extra1>", "<extra2>"] {
        tokens.push(sp.into());
        types.push(3);
    }
    assert_eq!(tokens.len(), V);
    let h = rustmlx::gguf::Header {
        version: 3,
        alignment: 32,
        metadata: vec![
            ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Value::String("lfm2".into())),
            ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
            ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types))),
            ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
            ("tokenizer.ggml.add_bos_token".into(), Value::Bool(false)),
            ("tokenizer.ggml.eos_token_id".into(), Value::U32(257)),
        ],
        tensors: vec![],
        data_start: 32,
    };
    rustmlx::tokenizer::Tokenizer::from_gguf_header(&h).unwrap()
}
