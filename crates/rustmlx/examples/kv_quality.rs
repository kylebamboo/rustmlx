//! Quality gate of a KV cache mode against the full bf16 cache (docs/inference.md "Long
//! context"): every opt-in mode is a different model, so its distance is measured, not assumed.
//!
//! 1. Teacher-forced over a text file (the first `tokens` tokens, fed in chunks of 512): per
//!    position, KL(p_full || p_mode) of the next-token distributions, argmax agreement, and the
//!    perplexity of the text under each cache.
//! 2. Free-running greedy decoding of `--new` tokens (default 100) from a few chat prompts: the
//!    length of the identical prefix and the position-wise agreement.
//!
//! cargo run --release -p rustmlx --example kv_quality -- <model-dir> <text-file> [tokens]
//!     [--quant q8|q4] [--window N --sinks S] [--new N]
//!
//! Host-side statistics are f64 diagnostics, not part of any contract.

use rustmlx::kvcache::{KvCacheConfig, KvQuant};
use rustmlx::nn::LlamaModel;
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{Device, Dtype, Result};

fn log_softmax(row: &[u32], dt: Dtype) -> Vec<f64> {
    let x: Vec<f64> = row.iter().map(|&b| dt.load(b) as f64).collect();
    let m = x.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let lse = m + x.iter().map(|v| (v - m).exp()).sum::<f64>().ln();
    x.iter().map(|v| v - lse).collect()
}

fn argmax(row: &[u32], dt: Dtype) -> usize {
    let mut best = 0;
    for (i, &b) in row.iter().enumerate() {
        if dt.load(b) > dt.load(row[best]) {
            best = i;
        }
    }
    best
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = || -> ! {
        eprintln!("usage: kv_quality <model-dir> <text-file> [tokens] [--quant q8|q4] [--window N --sinks S] [--new N]");
        std::process::exit(2)
    };
    let mut mode = KvCacheConfig::default();
    let mut new = 100usize;
    let mut pos = vec![];
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().unwrap_or_else(|| usage()).clone();
        match a.as_str() {
            "--quant" => mode.quant = Some(if val() == "q4" { KvQuant::Q4 } else { KvQuant::Q8 }),
            "--window" => mode.window = Some(val().parse().unwrap_or_else(|_| usage())),
            "--sinks" => mode.sinks = val().parse().unwrap_or_else(|_| usage()),
            "--new" => new = val().parse().unwrap_or_else(|_| usage()),
            "--group" => {
                let g = val().parse().unwrap_or_else(|_| usage());
                mode.quant = Some(KvQuant { group: g, ..mode.quant.unwrap_or(KvQuant::Q8) });
            }
            _ => pos.push(a.clone()),
        }
    }
    let (Some(dir), Some(text)) = (pos.first(), pos.get(1)) else { usage() };
    let n_tok: usize = pos.get(2).and_then(|s| s.parse().ok()).unwrap_or(4096);
    let chunk = 512;
    mode.prefill_chunk = Some(chunk);
    let full = KvCacheConfig { prefill_chunk: Some(chunk), ..Default::default() };
    let dir = std::path::Path::new(dir.as_str());
    let tok = Tokenizer::from_file(dir.join("tokenizer.json"))?;
    let m = LlamaModel::load(dir, Device::Gpu)?;
    // the logits' dtype: the activations', i.e. the embedding's (not the final norm weight's,
    // which is f32 on Qwen3.5); checked against the first logits below
    let dt = match m.embed.linear() {
        rustmlx::nn::Linear::Dense { w, .. } => w.dtype(),
        rustmlx::nn::Linear::Quantized { scales, .. } => scales.dtype(),
        rustmlx::nn::Linear::Gguf { .. } => Dtype::F32,
    };
    let body = std::fs::read_to_string(text).map_err(|e| rustmlx::Error::Io(format!("{text}: {e}")))?;
    let ids = tok.encode(&body, false)?;
    let ids = &ids[..ids.len().min(n_tok)];
    println!("mode {mode:?} vs full; text {} tokens", ids.len());

    // 1. teacher-forced
    let (mut ca, mut cb) = (m.new_cache_with(full)?, m.new_cache_with(mode)?);
    let (mut kl_sum, mut kl_max, mut agree, mut nll_a, mut nll_b, mut n) = (0.0f64, 0.0f64, 0usize, 0.0f64, 0.0f64, 0usize);
    let mut kl_tail = (0.0f64, 0usize); // positions >= 1024
    let mut worst: Vec<(f64, usize)> = vec![];
    for (c, part) in ids.chunks(chunk).enumerate() {
        let (ya, yb) = (m.forward(part, &mut ca, false)?, m.forward(part, &mut cb, false)?);
        assert_eq!(ya.dtype(), dt, "logits dtype");
        let (la, lb) = (ya.to_bits()?, yb.to_bits()?);
        let v = la.len() / part.len();
        for i in 0..part.len() {
            let p = c * chunk + i;
            if p + 1 >= ids.len() {
                break;
            }
            let (ra, rb) = (&la[i * v..(i + 1) * v], &lb[i * v..(i + 1) * v]);
            let (a, b) = (log_softmax(ra, dt), log_softmax(rb, dt));
            let kl: f64 = a.iter().zip(&b).map(|(x, y)| x.exp() * (x - y)).sum();
            kl_sum += kl;
            kl_max = kl_max.max(kl);
            worst.push((kl, p));
            if kl > 2.0 && std::env::var_os("KVQ_DEBUG").is_some() {
                let top = |x: &[f64]| x.iter().enumerate().fold((0, f64::NEG_INFINITY), |m, (i, &v)| if v > m.1 { (i, v) } else { m });
                let (ta, tb) = (top(&a), top(&b));
                let ctx = tok.decode(&ids[p.saturating_sub(12)..=p], false).unwrap_or_default();
                eprintln!("p {p} KL {kl:.2}: {ctx:?} -> full {:?} {:.3} (mode {:.3}), mode {:?} {:.3} (full {:.3})", tok.decode(&[ta.0 as u32], false).unwrap_or_default(), ta.1.exp(), b[ta.0].exp(), tok.decode(&[tb.0 as u32], false).unwrap_or_default(), tb.1.exp(), a[tb.0].exp());
            }
            if p >= 1024 {
                kl_tail.0 += kl;
                kl_tail.1 += 1;
            }
            agree += usize::from(argmax(ra, dt) == argmax(rb, dt));
            let next = ids[p + 1] as usize;
            nll_a -= a[next];
            nll_b -= b[next];
            n += 1;
        }
    }
    println!(
        "teacher-forced over {n} positions: KL mean {:.3e} nats (positions >= 1024: {:.3e}), max {:.3e}; argmax agreement {:.2}%; perplexity full {:.4}, mode {:.4}",
        kl_sum / n as f64,
        kl_tail.0 / kl_tail.1.max(1) as f64,
        kl_max,
        100.0 * agree as f64 / n as f64,
        (nll_a / n as f64).exp(),
        (nll_b / n as f64).exp()
    );

    worst.sort_by(|a, b| b.0.total_cmp(&a.0));
    let above = |t: f64| worst.iter().filter(|w| w.0 > t).count();
    println!(
        "  KL > 0.1: {} positions, > 1: {}; worst (KL, position): {:?}",
        above(0.1),
        above(1.0),
        worst.iter().take(6).map(|&(k, p)| (format!("{k:.2}"), p)).collect::<Vec<_>>()
    );

    // 2. free-running greedy
    let prompts = [
        "Explain how a hash map works, step by step.",
        "Write a short story about a lighthouse keeper who finds a message in a bottle.",
        "What are the main causes of the French Revolution?",
        "Describe the water cycle to a ten-year-old.",
        "List five tips for writing clear technical documentation, with a sentence on each.",
    ];
    let (mut same_prefix, mut match_pos, mut total) = (0usize, 0usize, 0usize);
    for p in prompts {
        let text = format!("<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n");
        let ids = tok.encode(&text, false)?;
        let params = rustmlx::random::SamplingParams { temperature: 0.0, ..Default::default() };
        let key = rustmlx::random::Key::new(0);
        let a = m.generate_sampled_in(&mut m.new_cache_with(full)?, &ids, new, &[], &params, key, |_| {})?;
        let b = m.generate_sampled_in(&mut m.new_cache_with(mode)?, &ids, new, &[], &params, key, |_| {})?;
        let prefix = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
        let same = a.iter().zip(&b).filter(|(x, y)| x == y).count();
        println!("  greedy {new}: identical prefix {prefix}, position-wise {same}/{}: {p:?}", a.len().min(b.len()));
        same_prefix += prefix;
        match_pos += same;
        total += a.len().min(b.len());
    }
    println!(
        "greedy over {} prompts: identical prefix {:.1} tokens on average, position-wise agreement {:.1}%",
        prompts.len(),
        same_prefix as f64 / prompts.len() as f64,
        100.0 * match_pos as f64 / total.max(1) as f64
    );
    Ok(())
}
