#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Mistral / Mixtral v0.1 uniform sliding-window attention (`sliding_window <
//! max_position_embeddings`, every layer windowed; docs/FP_CONTRACT_MIXTRAL_PHI4.md):
//! - exact path: `GPU == CPU == scalar reference` (0 ULP), the reference without the window differs,
//! - cached one-shot, chunked prefill and token-by-token decode past the window == cacheless,
//!   batched decode and residual taps == single-slot forward, flash `GPU == CPU`,
//! - receptive field: the last position ignores (bit for bit) a token just outside its window on
//!   the exact, flash and fast paths (T1 flash prefill and split-K decode included),
//! - LoRA training: losses, gradient norms and adapter weights `GPU == CPU`; the last target's
//!   loss gradient ignores a token outside its receptive field,
//! - `--kv-window N <= W` without sinks honours the window; wider windows, sinks and `--kv-quant`
//!   are refused.

#[path = "support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

use rustmlx::kvcache::{KvCacheConfig, KvQuant};
use rustmlx::nn::{FeedForward, Linear, LlamaModel, Mixer, Projections};
use rustmlx::{Array, AttnImpl, Device, Dtype, Error, ExecMode, safetensors};
use std::path::{Path, PathBuf};

struct Rng(u64);
impl Rng {
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = (((self.0 >> 32) as u32 >> 8) as f32) / ((1u32 << 24) as f32);
                (2.0 * u - 1.0) * scale
            })
            .collect()
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[derive(Clone, Copy)]
struct Geo {
    layers: usize,
    d: usize,
    h: usize,
    kv: usize,
    hd: usize,
    inter: usize,
    vocab: usize,
    experts: usize,
}

/// A synthetic F32 Mistral (`experts == 0`) or Mixtral (top-2) checkpoint with `sliding_window`
/// `window` (`None`: JSON null) and `max_position_embeddings = 4096`.
fn write_model(tag: &str, g: Geo, window: Option<usize>) -> TmpPath {
    let dir = TmpPath::dir("rustmlx-mistral-swa", tag);
    let (mt, arch) = if g.experts > 0 { ("mixtral", "MixtralForCausalLM") } else { ("mistral", "MistralForCausalLM") };
    let sw = window.map_or("null".to_string(), |w| w.to_string());
    let moe = if g.experts > 0 { format!(r#""num_local_experts": {}, "num_experts_per_tok": 2,"#, g.experts) } else { String::new() };
    let cfg = format!(
        r#"{{"architectures": ["{arch}"], "model_type": "{mt}", "hidden_size": {}, "intermediate_size": {},
        "num_hidden_layers": {}, "num_attention_heads": {}, "num_key_value_heads": {}, "head_dim": {}, {moe}
        "vocab_size": {}, "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "sliding_window": {sw},
        "max_position_embeddings": 4096, "tie_word_embeddings": false, "hidden_act": "silu"}}"#,
        g.d, g.inter, g.layers, g.h, g.kv, g.hd, g.vocab
    );
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    let mut r = Rng(0x5357_4131 ^ g.hd as u64);
    let mut t: Vec<(String, Array)> = vec![];
    let mut add = |name: String, v: Vec<f32>, shape: &[usize]| t.push((name, Array::from_slice(&v, shape, Device::Cpu).unwrap()));
    let ones = |r: &mut Rng, n| r.vec(n, 0.2).into_iter().map(|x| 1.0 + x).collect::<Vec<_>>();
    add("model.embed_tokens.weight".into(), r.vec(g.vocab * g.d, 1.0), &[g.vocab, g.d]);
    add("model.norm.weight".into(), ones(&mut r, g.d), &[g.d]);
    add("lm_head.weight".into(), r.vec(g.vocab * g.d, 0.3), &[g.vocab, g.d]);
    let s = |k: usize| 1.0 / (k as f32).sqrt();
    for i in 0..g.layers {
        let p = format!("model.layers.{i}");
        add(format!("{p}.input_layernorm.weight"), ones(&mut r, g.d), &[g.d]);
        add(format!("{p}.post_attention_layernorm.weight"), ones(&mut r, g.d), &[g.d]);
        for (n, o, k) in [("q_proj", g.h * g.hd, g.d), ("k_proj", g.kv * g.hd, g.d), ("v_proj", g.kv * g.hd, g.d), ("o_proj", g.d, g.h * g.hd)] {
            add(format!("{p}.self_attn.{n}.weight"), r.vec(o * k, 2.0 * s(k)), &[o, k]);
        }
        if g.experts == 0 {
            for (n, o, k) in [("gate_proj", g.inter, g.d), ("up_proj", g.inter, g.d), ("down_proj", g.d, g.inter)] {
                add(format!("{p}.mlp.{n}.weight"), r.vec(o * k, s(k)), &[o, k]);
            }
        } else {
            add(format!("{p}.block_sparse_moe.gate.weight"), r.vec(g.experts * g.d, 0.5), &[g.experts, g.d]);
            for e in 0..g.experts {
                for (n, o, k) in [("w1", g.inter, g.d), ("w3", g.inter, g.d), ("w2", g.d, g.inter)] {
                    add(format!("{p}.block_sparse_moe.experts.{e}.{n}.weight"), r.vec(o * k, s(k)), &[o, k]);
                }
            }
        }
    }
    let refs: Vec<(&str, &Array)> = t.iter().map(|(k, v)| (k.as_str(), v)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[]).unwrap();
    dir
}

fn rows(lin: &Linear) -> Vec<f32> {
    match lin {
        Linear::Dense { w, .. } => w.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
        _ => panic!("expected a dense linear"),
    }
}

fn parts(p: &Projections) -> Vec<Vec<f32>> {
    match p {
        Projections::Separate(ls) => ls.iter().map(rows).collect(),
        Projections::Fused { layer, sizes } => {
            let (all, inp) = (rows(layer), layer.in_features());
            let mut off = 0;
            sizes
                .iter()
                .map(|&n| {
                    off += n;
                    all[(off - n) * inp..off * inp].to_vec()
                })
                .collect()
        }
        Projections::Grouped { .. } => panic!("unexpected grouped projections"),
    }
}

/// `x [t, inp] @ w^T` for `w [out, inp]`.
fn mm(x: &[f32], t: usize, w: &[f32], out: usize, inp: usize) -> Vec<f32> {
    let mut wt = vec![0.0f32; inp * out];
    for r in 0..out {
        for c in 0..inp {
            wt[c * out + r] = w[r * inp + c];
        }
    }
    reference::linalg::matmul(x, &wt, t, inp, out)
}

fn rms(x: &[f32], t: usize, d: usize, w: &[f32], eps: f32) -> Vec<f32> {
    (0..t).flat_map(|r| reference::norm::rms_norm_row(&x[r * d..(r + 1) * d], w, eps)).collect()
}

/// Scalar `reference` evaluation of a dense F32 Mistral with attention window `window` (0: none).
fn reference_logits(m: &LlamaModel, tokens: &[u32], window: u32) -> Vec<f32> {
    let c = &m.config;
    let (t, d, h, hkv, hd) = (tokens.len(), c.hidden_size, c.num_heads, c.num_kv_heads, c.head_dim);
    let emb = rows(m.embed.linear());
    let mut x: Vec<f32> = tokens.iter().flat_map(|&tk| emb[tk as usize * d..(tk as usize + 1) * d].to_vec()).collect();
    let (cos, sin) = reference::rope::scaled_tables(0, t, hd, c.rope_theta, &c.rope_scaling, t as u64);
    let half = hd / 2;
    for blk in &m.layers {
        let hn = rms(&x, t, d, &blk.input_norm.weight.to_vec().unwrap(), c.rms_norm_eps);
        let Mixer::Attention(a) = &blk.mixer else { panic!("expected attention") };
        let w = parts(&a.qkv);
        let (mut q, mut k, v) = (mm(&hn, t, &w[0], h * hd, d), mm(&hn, t, &w[1], hkv * hd, d), mm(&hn, t, &w[2], hkv * hd, d));
        for pos in 0..t {
            let (cs, sn) = (&cos[pos * half..(pos + 1) * half], &sin[pos * half..(pos + 1) * half]);
            for (buf, n) in [(&mut q, h), (&mut k, hkv)] {
                for hh in 0..n {
                    let b = (pos * n + hh) * hd;
                    let rot = reference::rope::rotate(&buf[b..b + hd], cs, sn, hd, false);
                    buf[b..b + hd].copy_from_slice(&rot);
                }
            }
        }
        let spec = reference::attention::AttnSpec {
            tk: t,
            d: hd,
            scale_t: 1.0 / (hd as f32).sqrt(),
            mask: reference::attention::Mask::Causal { offset: 0, window },
            dt: reference::dtype::Dtype::F32,
        };
        let mut o = vec![0.0f32; t * h * hd];
        for hh in 0..h {
            let g = hh / (h / hkv);
            let kh: Vec<f32> = (0..t).flat_map(|p| k[(p * hkv + g) * hd..(p * hkv + g + 1) * hd].to_vec()).collect();
            let vh: Vec<f32> = (0..t).flat_map(|p| v[(p * hkv + g) * hd..(p * hkv + g + 1) * hd].to_vec()).collect();
            for pos in 0..t {
                let b = (pos * h + hh) * hd;
                o[b..b + hd].copy_from_slice(&reference::attention::attention_row(&spec, &q[b..b + hd], &kh, &vh, pos));
            }
        }
        let yo = mm(&o, t, &rows(&a.o), d, h * hd);
        x = x.iter().zip(&yo).map(|(&a, &b)| reference::ops::add(a, b)).collect();
        let hf = rms(&x, t, d, &blk.post_attn_norm.weight.to_vec().unwrap(), c.rms_norm_eps);
        let FeedForward::Dense(mlp) = &blk.mlp else { panic!("expected a dense FFN") };
        let gu = parts(&mlp.gate_up);
        let im = gu[0].len() / d;
        let (gate, up) = (mm(&hf, t, &gu[0], im, d), mm(&hf, t, &gu[1], im, d));
        let act: Vec<f32> = gate.iter().zip(&up).map(|(&g, &u)| reference::elementwise::swiglu_f32(g, u)).collect();
        let yf = mm(&act, t, &rows(&mlp.down), d, im);
        x = x.iter().zip(&yf).map(|(&a, &b)| reference::ops::add(a, b)).collect();
    }
    let hn = rms(&x, t, d, &m.norm.weight.to_vec().unwrap(), c.rms_norm_eps);
    mm(&hn, t, &rows(m.lm_head.as_ref().unwrap()), c.vocab_size, d)
}

fn cacheless(m: &LlamaModel, tokens: &[u32]) -> Vec<f32> {
    m.logits_from_hidden(&m.hidden_states(tokens).unwrap()).unwrap().to_vec().unwrap()
}

fn f32_kv(chunk: Option<usize>, window: Option<usize>) -> KvCacheConfig {
    KvCacheConfig { store_dtype: Some(Dtype::F32), prefill_chunk: chunk, window, ..Default::default() }
}

fn decode_all(m: &LlamaModel, tokens: &[u32], cfg: KvCacheConfig) -> Vec<f32> {
    let mut ca = m.new_cache_with(cfg).unwrap();
    tokens.iter().flat_map(|&tk| m.forward(&[tk], &mut ca, false).unwrap().to_vec().unwrap()).collect()
}

const W: usize = 3;
const TOKENS: [u32; 9] = [4, 17, 29, 8, 30, 13, 2, 21, 9];

#[test]
fn mistral_swa_exact_path_matches_reference_and_every_cache_schedule() {
    let g = Geo { layers: 2, d: 32, h: 4, kv: 2, hd: 8, inter: 48, vocab: 32, experts: 0 };
    let dir = write_model("exact", g, Some(W));
    let (mg, mc) = (LlamaModel::load(&dir, Device::Gpu).unwrap(), LlamaModel::load(&dir, Device::Cpu).unwrap());
    assert_eq!(mg.config.sliding_window, Some(W));
    let full_dir = write_model("full", g, None);
    let full = LlamaModel::load(&full_dir, Device::Cpu).unwrap();
    assert_eq!(full.config.sliding_window, None);

    // 1. cacheless: GPU == CPU == scalar reference with the window; without it, all differ
    let (lg, lc) = (cacheless(&mg, &TOKENS), cacheless(&mc, &TOKENS));
    assert_eq!(bits(&lg), bits(&lc), "windowed GPU != CPU");
    assert_eq!(bits(&lg), bits(&reference_logits(&mc, &TOKENS, W as u32)), "windowed != scalar reference");
    assert_ne!(bits(&lg), bits(&reference_logits(&mc, &TOKENS, 0)), "the window is not applied");
    assert_ne!(bits(&lg), bits(&cacheless(&full, &TOKENS)), "the window is not applied");
    // positions within the window (p < W) are unaffected by it
    let v = g.vocab;
    assert_eq!(bits(&lg[..W * v]), bits(&cacheless(&full, &TOKENS)[..W * v]));

    for (m, lr) in [(&mg, &lg), (&mc, &lc)] {
        // 2. cached one-shot, chunked prefill (chunk 2 < W and 4 > W) and decode past the window
        let one = m.forward(&TOKENS, &mut m.new_cache_with(f32_kv(None, None)).unwrap(), false).unwrap().to_vec().unwrap();
        assert_eq!(bits(&one), bits(lr), "one-shot cached != cacheless");
        for chunk in [2, 4] {
            let y = m.forward(&TOKENS, &mut m.new_cache_with(f32_kv(Some(chunk), None)).unwrap(), false).unwrap().to_vec().unwrap();
            assert_eq!(bits(&y), bits(lr), "chunked prefill ({chunk}) != one-shot");
        }
        assert_eq!(bits(&decode_all(m, &TOKENS, f32_kv(None, None))), bits(lr), "token-by-token decode != cacheless");
        // prefill then decode across the boundary
        let mut ca = m.new_cache_with(f32_kv(None, None)).unwrap();
        let mut y = m.forward(&TOKENS[..2], &mut ca, false).unwrap().to_vec().unwrap();
        y.extend(m.forward(&TOKENS[2..7], &mut ca, false).unwrap().to_vec().unwrap());
        y.extend(m.forward(&TOKENS[7..], &mut ca, false).unwrap().to_vec().unwrap());
        assert_eq!(bits(&y), bits(lr), "mixed prefill / decode != cacheless");

        // 3. residual taps and batched decode equal the single-slot forward
        let (tl, _) = m.forward_tapped(&TOKENS, &mut m.new_cache_with(f32_kv(None, None)).unwrap(), false, 0).unwrap();
        assert_eq!(bits(&tl.to_vec().unwrap()), bits(lr), "tapped forward != forward");
        let (mut c1, mut c2) = (m.new_cache_with(f32_kv(None, None)).unwrap(), m.new_cache_with(f32_kv(None, None)).unwrap());
        m.forward(&TOKENS[..8], &mut c1, false).unwrap();
        m.forward(&TOKENS[1..6], &mut c2, false).unwrap();
        let batched = m.forward_batch_decode(&[TOKENS[8], 7], &mut [&mut c1, &mut c2]).unwrap().to_vec().unwrap();
        let mut s2 = m.new_cache_with(f32_kv(None, None)).unwrap();
        m.forward(&TOKENS[1..6], &mut s2, false).unwrap();
        let single2 = m.forward(&[7], &mut s2, false).unwrap().to_vec().unwrap();
        assert_eq!(bits(&batched[..v]), bits(&lr[8 * v..]), "batched decode slot 0 != single-slot");
        assert_eq!(bits(&batched[v..]), bits(&single2), "batched decode slot 1 != single-slot");

        // 4. --kv-window W (no sinks) hides exactly the keys the model's window hides
        let ring = decode_all(m, &TOKENS, f32_kv(None, Some(W)));
        let diff = ring.iter().zip(lr.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(diff < 1e-4, "--kv-window {W} vs the model's window: max diff {diff}");
    }

    // 5. default bf16 KV store and flash attention: GPU == CPU, one-shot and decode
    for attn in [AttnImpl::Exact, AttnImpl::Flash] {
        let (mut g2, mut c2) = (LlamaModel::load(&dir, Device::Gpu).unwrap(), LlamaModel::load(&dir, Device::Cpu).unwrap());
        g2.attn_impl = attn;
        c2.attn_impl = attn;
        let run = |m: &LlamaModel| -> Vec<f32> {
            let mut ca = m.new_cache();
            let mut y = m.forward(&TOKENS[..5], &mut ca, false).unwrap().to_vec().unwrap();
            for &tk in &TOKENS[5..] {
                y.extend(m.forward(&[tk], &mut ca, false).unwrap().to_vec().unwrap());
            }
            y
        };
        let (yg, yc) = (run(&g2), run(&c2));
        assert_eq!(bits(&yg), bits(&yc), "{attn:?} GPU != CPU");
        let diff = yg.iter().zip(&lg).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(diff < 5e-2, "{attn:?} bf16 KV vs exact F32 max diff {diff}");
    }

    // 6. cache modes that cannot honour the window are refused when the cache is made
    for cfg in [
        KvCacheConfig { window: Some(W + 1), ..Default::default() },
        KvCacheConfig { window: Some(W), sinks: 1, ..Default::default() },
        KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() },
    ] {
        assert!(matches!(mg.new_cache_with(cfg), Err(Error::Unsupported(_))), "{cfg:?} accepted");
    }
    mg.new_cache_with(KvCacheConfig { window: Some(W - 1), ..Default::default() }).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&full_dir);
}

/// The last position's logits with `L` layers depend only on tokens `p - L * (W - 1) ..= p`: a
/// change just outside leaves them bit-identical on every attention path, one just inside does
/// not. `prefill` tokens go in one call, the rest one by one.
fn receptive_field(m: &LlamaModel, w: usize, t: usize, prefill: usize) {
    let base: Vec<u32> = (0..t as u32).map(|i| (i * 7 + 3) % 32).collect();
    let edge = t - 1 - m.config.num_layers * (w - 1);
    let flip = |at: usize| -> Vec<u32> {
        let mut x = base.clone();
        x[at] = (x[at] + 11) % 32;
        x
    };
    let last = |toks: &[u32]| -> Vec<u32> {
        let mut ca = m.new_cache();
        let mut y = m.forward(&toks[..prefill], &mut ca, true).unwrap();
        for &tk in &toks[prefill..] {
            y = m.forward(&[tk], &mut ca, true).unwrap();
        }
        y.to_bits().unwrap()
    };
    let y0 = last(&base);
    assert_eq!(y0, last(&flip(edge - 1)), "{:?}/{:?}: a token outside the window changed the output", m.attn_impl, m.exec_mode);
    assert_ne!(y0, last(&flip(edge)), "{:?}/{:?}: a token inside the window did not change the output", m.attn_impl, m.exec_mode);
}

#[test]
fn mistral_swa_receptive_field_on_exact_flash_and_fast_paths() {
    // head_dim 64 so ExecMode::Fast takes the T1 flash prefill (T >= 16) and split-K decode
    let g = Geo { layers: 1, d: 64, h: 2, kv: 1, hd: 64, inter: 96, vocab: 32, experts: 0 };
    for (w, t, prefill) in [(5usize, 24usize, 24usize), (5, 24, 12), (300, 520, 519)] {
        let dir = write_model(&format!("rf{w}"), g, Some(w));
        let full_dir = write_model(&format!("rf{w}-full"), g, None);
        for dev in [Device::Gpu, Device::Cpu] {
            for (attn, mode) in [(AttnImpl::Exact, ExecMode::Exact), (AttnImpl::Flash, ExecMode::Exact), (AttnImpl::Exact, ExecMode::Fast)] {
                if mode == ExecMode::Fast && dev == Device::Cpu {
                    continue;
                }
                let mut m = LlamaModel::load(&dir, dev).unwrap();
                (m.attn_impl, m.exec_mode) = (attn, mode);
                receptive_field(&m, w, t, prefill);
                // the full-attention twin sees the token the window hides
                let mut f = LlamaModel::load(&full_dir, dev).unwrap();
                (f.attn_impl, f.exec_mode) = (attn, mode);
                let base: Vec<u32> = (0..t as u32).map(|i| (i * 7 + 3) % 32).collect();
                let mut other = base.clone();
                other[t - 1 - w] = (other[t - 1 - w] + 11) % 32;
                let yb = f.forward(&base, &mut f.new_cache(), true).unwrap().to_bits().unwrap();
                assert_ne!(yb, f.forward(&other, &mut f.new_cache(), true).unwrap().to_bits().unwrap());
            }
        }
        // Fast vs Exact on the windowed model: close
        let mut fast = LlamaModel::load(&dir, Device::Gpu).unwrap();
        fast.exec_mode = ExecMode::Fast;
        let exact = LlamaModel::load(&dir, Device::Gpu).unwrap();
        let toks: Vec<u32> = (0..t as u32).map(|i| (i * 5 + 1) % 32).collect();
        let run = |m: &LlamaModel| {
            let mut ca = m.new_cache();
            m.forward(&toks[..prefill], &mut ca, true).unwrap();
            m.forward(&toks[prefill..], &mut ca, true).unwrap().to_vec().unwrap()
        };
        if prefill < t {
            let (a, b) = (run(&fast), run(&exact));
            let diff = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            assert!(diff < 1e-2, "Fast vs Exact windowed max diff {diff}");
        }
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&full_dir);
    }
}

#[test]
fn mixtral_swa_gpu_eq_cpu_and_decode_eq_cacheless() {
    let g = Geo { layers: 2, d: 32, h: 4, kv: 2, hd: 8, inter: 24, vocab: 32, experts: 4 };
    let dir = write_model("mixtral", g, Some(W));
    let (mg, mc) = (LlamaModel::load(&dir, Device::Gpu).unwrap(), LlamaModel::load(&dir, Device::Cpu).unwrap());
    assert_eq!(mg.config.sliding_window, Some(W));
    let (lg, lc) = (cacheless(&mg, &TOKENS), cacheless(&mc, &TOKENS));
    assert_eq!(bits(&lg), bits(&lc), "Mixtral windowed GPU != CPU");
    let full_dir = write_model("mixtral-full", g, None);
    let full = LlamaModel::load(&full_dir, Device::Cpu).unwrap();
    assert_ne!(bits(&lc), bits(&cacheless(&full, &TOKENS)), "the window is not applied");
    for (m, lr) in [(&mg, &lg), (&mc, &lc)] {
        assert_eq!(bits(&decode_all(m, &TOKENS, f32_kv(None, None))), bits(lr), "Mixtral decode != cacheless");
        let y = m.forward(&TOKENS, &mut m.new_cache_with(f32_kv(Some(2), None)).unwrap(), false).unwrap().to_vec().unwrap();
        assert_eq!(bits(&y), bits(lr), "Mixtral chunked prefill != cacheless");
    }
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&full_dir);
}

/// Mistral3's log-position Q temperature (`Config::attn_temp_scale`) reaches the residual taps
/// (tapped forward == forward, bit for bit) and imatrix collection (layer 1's attention-input
/// statistics == the column sums of squares of the tapped layer-0 residual, normed).
#[test]
fn attn_temp_scale_reaches_residual_taps_and_imatrix() {
    use rustmlx::imatrix::{CollectOptions, ImatrixCollector};
    let g = Geo { layers: 2, d: 32, h: 4, kv: 2, hd: 8, inter: 48, vocab: 32, experts: 0 };
    let dir = write_model("temp", g, None);
    for dev in [Device::Gpu, Device::Cpu] {
        let mut m = LlamaModel::load(&dir, dev).unwrap();
        let plain = cacheless(&m, &TOKENS);
        m.config.attn_temp_scale = Some((0.5, 2));
        let y = m.forward(&TOKENS, &mut m.new_cache(), false).unwrap().to_bits().unwrap();
        assert_ne!(y, bits(&plain), "the temperature is not applied");
        let (tl, _) = m.forward_tapped(&TOKENS, &mut m.new_cache(), false, 0).unwrap();
        assert_eq!(tl.to_bits().unwrap(), y, "tapped forward ignores the attention temperature");

        let x0 = m.hidden_states_at(&TOKENS, &[0]).unwrap().remove(0);
        let h1 = m.layers[1].input_norm.forward(&x0).unwrap().astype(Dtype::F32).to_vec().unwrap();
        let want: Vec<f32> = (0..g.d).map(|c| (0..TOKENS.len()).map(|r| h1[r * g.d + c] * h1[r * g.d + c]).sum()).collect();
        let mut col = ImatrixCollector::new(&m, &CollectOptions { chunk_size: TOKENS.len(), ..Default::default() }).unwrap();
        col.collect_chunk(&m, &TOKENS).unwrap();
        let im = col.finish().unwrap();
        let got = &im.entries["blk.1.attn_q.weight"].in_sum2;
        for (c, (a, b)) in got.iter().zip(&want).enumerate() {
            assert!((a - b).abs() <= 1e-4 * b.abs().max(1.0), "imatrix column {c}: {a} vs {b} (temperature not applied?)");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The Mistral twin `dir` as a GGUF `arch` file (F32; for `llama`, Q/K rows in the reference's
/// interleaved order) with `{arch}.attention.sliding_window = window` and `extra` metadata.
fn write_gguf(dir: &std::path::Path, arch: &str, g: Geo, window: Option<usize>, extra: &[(&str, rustmlx::gguf::Value)]) -> PathBuf {
    use rustmlx::gguf::{GgmlType, Value};
    use rustmlx::gguf_write::{GgufWriter, TensorSpec};
    let st = safetensors::SafeTensors::open(dir.join("model.safetensors"), Device::Cpu).unwrap();
    let get = |n: &str| st.get(n).unwrap().to_vec().unwrap();
    let interleave = |v: Vec<f32>, heads: usize| -> Vec<f32> {
        if arch != "llama" {
            return v;
        }
        let (hd, cols, half) = (g.hd, g.d, g.hd / 2);
        let mut out = vec![0.0f32; v.len()];
        for h in 0..heads {
            for i in 0..half {
                for j in 0..2 {
                    let (src, dst) = (h * hd + j * half + i, h * hd + 2 * i + j);
                    out[dst * cols..(dst + 1) * cols].copy_from_slice(&v[src * cols..(src + 1) * cols]);
                }
            }
        }
        out
    };
    let mut ts: Vec<(String, Vec<f32>, Vec<usize>)> = vec![
        ("token_embd.weight".into(), get("model.embed_tokens.weight"), vec![g.vocab, g.d]),
        ("output_norm.weight".into(), get("model.norm.weight"), vec![g.d]),
        ("output.weight".into(), get("lm_head.weight"), vec![g.vocab, g.d]),
    ];
    for i in 0..g.layers {
        let p = format!("model.layers.{i}");
        let b = |n: &str| format!("blk.{i}.{n}.weight");
        ts.push((b("attn_norm"), get(&format!("{p}.input_layernorm.weight")), vec![g.d]));
        ts.push((b("ffn_norm"), get(&format!("{p}.post_attention_layernorm.weight")), vec![g.d]));
        ts.push((b("attn_q"), interleave(get(&format!("{p}.self_attn.q_proj.weight")), g.h), vec![g.h * g.hd, g.d]));
        ts.push((b("attn_k"), interleave(get(&format!("{p}.self_attn.k_proj.weight")), g.kv), vec![g.kv * g.hd, g.d]));
        ts.push((b("attn_v"), get(&format!("{p}.self_attn.v_proj.weight")), vec![g.kv * g.hd, g.d]));
        ts.push((b("attn_output"), get(&format!("{p}.self_attn.o_proj.weight")), vec![g.d, g.h * g.hd]));
        ts.push((b("ffn_gate"), get(&format!("{p}.mlp.gate_proj.weight")), vec![g.inter, g.d]));
        ts.push((b("ffn_up"), get(&format!("{p}.mlp.up_proj.weight")), vec![g.inter, g.d]));
        ts.push((b("ffn_down"), get(&format!("{p}.mlp.down_proj.weight")), vec![g.d, g.inter]));
    }
    let u = |x: usize| Value::U32(x as u32);
    let mut md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        (format!("{arch}.embedding_length"), u(g.d)),
        (format!("{arch}.block_count"), u(g.layers)),
        (format!("{arch}.attention.head_count"), u(g.h)),
        (format!("{arch}.attention.head_count_kv"), u(g.kv)),
        (format!("{arch}.feed_forward_length"), u(g.inter)),
        (format!("{arch}.attention.layer_norm_rms_epsilon"), Value::F32(1e-5)),
        (format!("{arch}.rope.freq_base"), Value::F32(10000.0)),
        (format!("{arch}.vocab_size"), u(g.vocab)),
        (format!("{arch}.context_length"), u(4096)),
    ];
    if let Some(w) = window {
        md.push((format!("{arch}.attention.sliding_window"), u(w)));
    }
    md.extend(extra.iter().map(|(k, v)| (k.to_string(), v.clone())));
    let path = dir.join(format!("model-{arch}-{}-{}.gguf", window.unwrap_or(0), extra.len()));
    let specs = ts.iter().map(|(n, _, s)| TensorSpec { name: n.clone(), ty: GgmlType::F32, dims: s.iter().rev().copied().collect() }).collect();
    let mut w = GgufWriter::new(std::io::BufWriter::new(std::fs::File::create(&path).unwrap()), &md, specs).unwrap();
    for (_, v, _) in &ts {
        w.write_tensor(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    }
    w.finish().unwrap();
    path
}

/// GGUF `llama.attention.sliding_window` is honoured as the same uniform window: the GGUF twin of
/// a windowed Mistral gives its logits bit for bit (GPU == CPU, decode == cacheless), ignores a
/// token outside the window, and is refused with a `sliding_window_pattern`; a `qwen2` GGUF ignores
/// the key (full attention). A Phi-3 config
/// (`model_type = "phi3"`, HF's same mask) with the same weights and window gives the same bits.
#[test]
fn gguf_and_phi3_sliding_window_take_the_uniform_path() {
    use rustmlx::gguf::{ArrayValue, Gguf, Value};
    let g = Geo { layers: 2, d: 32, h: 4, kv: 2, hd: 8, inter: 48, vocab: 32, experts: 0 };
    let dir = write_model("gguf", g, Some(W));
    let want = cacheless(&LlamaModel::load(&dir, Device::Cpu).unwrap(), &TOKENS);
    let gg = write_gguf(&dir, "llama", g, Some(W), &[]);
    for dev in [Device::Gpu, Device::Cpu] {
        let m = Gguf::open(&gg, dev).unwrap().load_model().unwrap();
        assert_eq!(m.config.sliding_window, Some(W));
        assert_eq!(bits(&cacheless(&m, &TOKENS)), bits(&want), "{dev:?}: GGUF window != safetensors window");
        assert_eq!(bits(&decode_all(&m, &TOKENS, f32_kv(None, None))), bits(&want), "{dev:?}: GGUF decode != cacheless");
        assert!(matches!(m.new_cache_with(KvCacheConfig { window: Some(W + 1), ..Default::default() }), Err(Error::Unsupported(_))));
    }
    let m = Gguf::open(&gg, Device::Gpu).unwrap().load_model().unwrap();
    receptive_field(&m, W, TOKENS.len(), TOKENS.len());
    // without the key: full attention; with a per-layer pattern: refused
    let full = Gguf::open(write_gguf(&dir, "llama", g, None, &[]), Device::Cpu).unwrap().load_model().unwrap();
    assert_eq!(full.config.sliding_window, None);
    assert_ne!(bits(&cacheless(&full, &TOKENS)), bits(&want));
    let pat = write_gguf(&dir, "llama", g, Some(W), &[("llama.attention.sliding_window_pattern", Value::Array(ArrayValue::Bool(vec![true, false])))]);
    assert!(matches!(Gguf::open(&pat, Device::Cpu).unwrap().load_model(), Err(Error::Unsupported(_))));

    // Qwen GGUFs ignore the key (HF: inactive without `use_sliding_window`, which GGUF does
    // not record): full attention, bit-identical to the same file without the key, and a token
    // outside the would-be window changes the last logits
    let qwen_full = Gguf::open(write_gguf(&dir, "qwen2", g, None, &[]), Device::Cpu).unwrap().load_model().unwrap();
    let qwen = Gguf::open(write_gguf(&dir, "qwen2", g, Some(W), &[]), Device::Cpu).unwrap().load_model().unwrap();
    assert_eq!(qwen.config.sliding_window, None, "qwen2 GGUF honoured attention.sliding_window");
    assert_eq!(bits(&cacheless(&qwen, &TOKENS)), bits(&cacheless(&qwen_full, &TOKENS)));
    let edge = TOKENS.len() - 1 - qwen.config.num_layers * (W - 1);
    let mut outside = TOKENS.to_vec();
    outside[edge - 1] = (outside[edge - 1] + 11) % 32;
    assert_ne!(bits(&cacheless(&qwen, &outside)), bits(&cacheless(&qwen, &TOKENS)), "qwen2 GGUF: a token outside the would-be window did not change the output");

    // Phi-3: the same tensors under model_type phi3
    let cfg = std::fs::read_to_string(dir.join("config.json")).unwrap();
    std::fs::write(dir.join("config.json"), cfg.replace("\"mistral\"", "\"phi3\"").replace("MistralForCausalLM", "Phi3ForCausalLM")).unwrap();
    for dev in [Device::Gpu, Device::Cpu] {
        let p = LlamaModel::load(&dir, dev).unwrap();
        assert_eq!(p.config.sliding_window, Some(W));
        assert_eq!(bits(&cacheless(&p, &TOKENS)), bits(&want), "{dev:?}: Phi-3 window != Mistral window");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// LoRA training on a windowed Mistral (sequences longer than the window): losses, gradient
/// norms and adapter weights GPU == CPU bit for bit over several steps; the loss differs from
/// the full-attention twin's; and the last target's loss gradient ignores (bit for bit) a token
/// just outside its `L * (W - 1)` receptive field while a token just inside changes it.
#[test]
fn mistral_swa_lora_training_gpu_eq_cpu_and_honours_the_window() {
    use rustmlx::grad::value_and_grad;
    use rustmlx::lora::{self, LoraAdapter, LoraConfig, LoraTrainer};
    let g = Geo { layers: 2, d: 32, h: 4, kv: 2, hd: 8, inter: 48, vocab: 32, experts: 0 };
    let dir = write_model("train", g, Some(W));
    let full_dir = write_model("train-full", g, None);
    let t = 14;
    let seq: Vec<u32> = (0..t as u32).map(|i| (i * 7 + 3) % 32).collect();
    let warm: Vec<u32> = (0..t as u32).map(|i| (i * 5 + 1) % 32).collect();
    let mask = lora::completion_mask(3, t);
    let model = |dir: &Path, dev: Device| {
        let mut m = LlamaModel::load(dir, dev).unwrap();
        m.adapter = Some(LoraAdapter::new(&m, LoraConfig { seed: 11, ..LoraConfig::default() }.with_mlp()).unwrap());
        m
    };
    let train = |dir: &Path, dev: Device| -> (Vec<u32>, Vec<u32>, Vec<Vec<u32>>) {
        let mut m = model(dir, dev);
        let mut tr = LoraTrainer::new(&m, 1e-2, 0.0).unwrap();
        let (mut losses, mut norms) = (vec![], vec![]);
        for s in 0..6 {
            let toks = if s % 2 == 0 { &seq } else { &warm };
            let st = tr.step(&mut m, toks, &mask).unwrap();
            losses.push(st.loss.to_bits());
            norms.push(st.grad_norm.to_bits());
        }
        (losses, norms, m.adapter.as_ref().unwrap().params().iter().map(|a| a.to_bits().unwrap()).collect())
    };
    let gpu = train(&dir, Device::Gpu);
    let cpu = train(&dir, Device::Cpu);
    assert_eq!(gpu.0, cpu.0, "windowed LoRA losses GPU != CPU");
    assert_eq!(gpu.1, cpu.1, "windowed LoRA gradient norms GPU != CPU");
    assert_eq!(gpu.2, cpu.2, "windowed LoRA adapter weights GPU != CPU");
    let (l0, ln) = (f32::from_bits(gpu.0[0]), f32::from_bits(gpu.0[4]));
    assert!(ln < l0, "the loss should fall: {l0} -> {ln}");
    let full = train(&full_dir, Device::Cpu);
    assert_ne!(gpu.0[0], full.0[0], "the window does not reach the training loss");
    assert_ne!(gpu.2, full.2, "the window does not reach the training update");

    // receptive field of the gradient: only the last target, after one step so B != 0
    let edge = t - 2 - g.layers * (W - 1);
    let last = lora::completion_mask(t - 1, t);
    for dev in [Device::Gpu, Device::Cpu] {
        let mut m = model(&dir, dev);
        LoraTrainer::new(&m, 1e-2, 0.0).unwrap().step(&mut m, &warm, &mask).unwrap();
        let params = m.adapter.as_ref().unwrap().params();
        let grads = |toks: &[u32]| -> (u32, Vec<Vec<u32>>) {
            let (l, gs) = value_and_grad(|_| lora::loss(&m, toks, &last), &params).unwrap();
            (l.to_bits().unwrap()[0], gs.iter().map(|a| a.to_bits().unwrap()).collect())
        };
        let flip = |at: usize| -> Vec<u32> {
            let mut x = seq.clone();
            x[at] = (x[at] + 11) % 32;
            x
        };
        let base = grads(&seq);
        assert!(base.1.iter().flatten().any(|&b| f32::from_bits(b) != 0.0), "{dev:?}: zero gradient");
        assert_eq!(grads(&flip(edge - 1)), base, "{dev:?}: a token outside the window changed the loss gradient");
        assert_ne!(grads(&flip(edge)).1, base.1, "{dev:?}: a token inside the window did not change the loss gradient");
    }
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&full_dir);
}
