#![allow(clippy::unwrap_used, clippy::expect_used)] // example
//! Teacher-forced single-token decode logits of a GGUF model, for comparing two builds step by step.
//! `decode_logits dump <model.gguf> <text file> <out.bin> [steps=300] [prefill=16] [kv-dtype]` prefills the first
//! `prefill` tokens of the text, then decodes the next `steps` tokens one at a time (feeding the text's
//! own tokens) and writes every step's logits as f32. `decode_logits cmp <a.bin> <b.bin>` prints the
//! top-1 agreement and the KL divergence of a's distribution from b's per step (f64, full vocabulary; `PERSTEP=1` lists
//! every step). `DL_EXACT=1` decodes in the Exact tier and `DL_F32RES=1` loads with the f32 residual,
//! `DL_NOFUSE=1` turns the fused decode ops off (`force_no_fast_fusion`: the norm pairs and the gated flash decode),
//! `DL_ATTN_EXACT=1` uses the exact attention, `DL_NUDGE=1` moves one norm weight element by one ulp: noise-floor controls. `dump` takes an optional 7th argument, the K/V store dtype
//! (`f32`, `bf16`, `f16`; default: the cache default).
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{Device, ExecMode};

fn softmax_lse(x: &[f32]) -> (f64, f64) {
    let m = x.iter().fold(f32::MIN, |a, &b| a.max(b)) as f64;
    (m, m + x.iter().map(|&v| (f64::from(v) - m).exp()).sum::<f64>().ln())
}

fn main() -> rustmlx::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.first().map(String::as_str) == Some("cmp") {
        let (x, y) = (std::fs::read(&a[1]).unwrap(), std::fs::read(&a[2]).unwrap());
        let (fx, fy): (Vec<f32>, Vec<f32>) = (
            x.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
            y.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
        );
        let v: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(202_048);
        let steps = fx.len() / v;
        let (mut agree, mut kls) = (0usize, vec![]);
        for s in 0..steps {
            let (p, q) = (&fx[s * v..(s + 1) * v], &fy[s * v..(s + 1) * v]);
            let am = |z: &[f32]| z.iter().enumerate().fold((0, f32::MIN), |b, (i, &t)| if t > b.1 { (i, t) } else { b }).0;
            agree += usize::from(am(p) == am(q));
            let ((_, lp), (_, lq)) = (softmax_lse(p), softmax_lse(q));
            let kl: f64 = p.iter().zip(q).map(|(&a, &b)| { let (a, b) = (f64::from(a) - lp, f64::from(b) - lq); a.exp() * (a - b) }).sum();
            kls.push(kl);
        }
        if std::env::var("PERSTEP").is_ok() {
            for (i, k) in kls.iter().enumerate() {
                println!("step {i} KL {k:.3e}");
            }
        }
        let mean = kls.iter().sum::<f64>() / steps as f64;
        let max = kls.iter().fold(f64::MIN, |a, &b| a.max(b));
        let first_half = kls[..steps / 2].iter().sum::<f64>() / (steps / 2) as f64;
        println!("{steps} steps: top-1 agree {agree}/{steps} ({:.2}%), mean KL {mean:.3e}, max KL {max:.3e}, mean KL first half {first_half:.3e}", 100.0 * agree as f64 / steps as f64);
        return Ok(());
    }
    let (model, text, out) = (&a[1], &a[2], &a[3]);
    let steps: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(300);
    let pre: usize = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(16);
    let g = rustmlx::gguf::Gguf::open(model, Device::Gpu)?;
    let tok = Tokenizer::from_gguf(&g)?;
    let mut m = g.load_model_with(rustmlx::gguf::GgufLoadOptions { f32_residual: std::env::var_os("DL_F32RES").is_some(), ..Default::default() })?;
    m.attn_impl = if std::env::var_os("DL_ATTN_EXACT").is_some() { rustmlx::AttnImpl::Exact } else { rustmlx::AttnImpl::Flash };
    rustmlx::force_no_fast_fusion(std::env::var_os("DL_NOFUSE").is_some());
    m.exec_mode = if std::env::var_os("DL_EXACT").is_some() { ExecMode::Exact } else { ExecMode::Fast };
    if std::env::var_os("DL_NUDGE").is_some() {
        // a noise-floor control: one element of layer 0's input norm weight moves by one bf16 / f16 ulp (about 2^-8)
        let w = &m.layers[0].input_norm.weight;
        let mut v = w.try_astype(rustmlx::Dtype::F32)?.to_vec()?;
        v[7] *= 1.0 + 2f32.powi(-8);
        m.layers[0].input_norm.weight = rustmlx::Array::from_slice(&v, w.shape(), Device::Gpu)?.try_astype(w.dtype())?;
    }
    let ids = tok.encode(&std::fs::read_to_string(text).unwrap(), true)?;
    assert!(ids.len() > pre + steps, "text too short: {} tokens", ids.len());
    let store_dtype = match a.get(6) {
        Some(v) => rustmlx::kvcache::parse_kv_dtype(v)?,
        None => None,
    };
    let mut cache = m.new_cache_with(rustmlx::kvcache::KvCacheConfig { store_dtype, ..Default::default() })?;
    m.forward(&ids[..pre], &mut cache, true)?.try_argmax(-1)?.to_bits()?;
    let mut bytes = Vec::new();
    for i in 0..steps {
        let logits = m.forward(&ids[pre + i..pre + i + 1], &mut cache, true)?.to_vec()?;
        for v in logits {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write(out, bytes).unwrap();
    println!("wrote {steps} steps");
    Ok(())
}
