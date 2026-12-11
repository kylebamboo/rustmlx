#![allow(clippy::unwrap_used, clippy::expect_used)] // example
//! Quality delta of the opt-in flash attention against the default (exact) attention on a
//! real model: per prompt, greedy decoding of `n` tokens in each mode (how many tokens agree
//! before the first divergence, and position by position), and the KL divergence
//! KL(exact || flash) of the next-token distributions over the exact run's sequence
//! (teacher-forced: both modes see the same tokens). Host-side f64 statistics.
//!
//! cargo run --release -p rustmlx --example flash_quality -- <model-dir|file.gguf> [n]
use rustmlx::nn::LlamaModel;
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{AttnImpl, Device, Dtype};

const PROMPTS: &[&str] = &[
    "Explain why the sky is blue in a few paragraphs.",
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "List the steps to make a cup of tea, then explain the chemistry of steeping.",
    "What are the main differences between TCP and UDP? Give examples of when to use each.",
    "Summarise the plot of Hamlet and discuss its central themes.",
];

/// log-softmax rows of [n, vocab] logits.
fn log_softmax(x: &[f32], vocab: usize) -> Vec<Vec<f64>> {
    x.chunks(vocab)
        .map(|r| {
            let m = r.iter().fold(f64::NEG_INFINITY, |a, &v| a.max(v as f64));
            let lse = m + r.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln();
            r.iter().map(|&v| v as f64 - lse).collect()
        })
        .collect()
}

fn main() -> rustmlx::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(path) = args.first() else {
        eprintln!("usage: flash_quality <model-dir|file.gguf> [n]");
        std::process::exit(2);
    };
    let n: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(100);
    if n == 0 {
        eprintln!("n must be at least 1");
        std::process::exit(2);
    }
    let p = std::path::Path::new(path);
    let (tok, mut model) = if p.extension().is_some_and(|e| e == "gguf") {
        let g = rustmlx::gguf::Gguf::open(p, Device::Gpu)?;
        (Tokenizer::from_gguf(&g)?, g.load_model()?)
    } else {
        (Tokenizer::from_file(p.join("tokenizer.json"))?, LlamaModel::load(p, Device::Gpu)?)
    };
    let vocab = model.config.vocab_size;
    let (mut agree_prefix, mut agree_pos, mut total) = (0usize, 0usize, 0usize);
    let (mut kl_sum, mut kl_max, mut kl_n, mut top1) = (0.0f64, 0.0f64, 0usize, 0usize);
    for prompt in PROMPTS {
        let text = format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n");
        let ids = tok.encode(&text, false)?;
        let mut outs = vec![];
        for attn in [AttnImpl::Exact, AttnImpl::Flash] {
            model.attn_impl = attn;
            outs.push(model.generate_greedy(&ids, n, &[], |_| {})?);
        }
        let prefix = outs[0].iter().zip(&outs[1]).take_while(|(a, b)| a == b).count();
        let pos = outs[0].iter().zip(&outs[1]).filter(|(a, b)| a == b).count();
        agree_prefix += prefix;
        agree_pos += pos;
        total += outs[0].len();
        // teacher-forced logits over prompt + the exact run's tokens, in both modes
        let seq: Vec<u32> = ids.iter().chain(&outs[0]).copied().collect();
        let mut lp = vec![];
        for attn in [AttnImpl::Exact, AttnImpl::Flash] {
            model.attn_impl = attn;
            let logits = model.forward(&seq, &mut model.new_cache(), false)?.try_astype(Dtype::F32)?.to_vec()?;
            lp.push(log_softmax(&logits[(ids.len() - 1) * vocab..(seq.len() - 1) * vocab], vocab));
        }
        let (mut pk_sum, mut pk_max) = (0.0f64, 0.0f64);
        for (a, b) in lp[0].iter().zip(&lp[1]) {
            let kl: f64 = a.iter().zip(b).map(|(&x, &y)| x.exp() * (x - y)).sum();
            pk_sum += kl;
            pk_max = pk_max.max(kl);
            let am = |r: &Vec<f64>| r.iter().enumerate().fold((0, f64::NEG_INFINITY), |acc, (i, &v)| if v > acc.1 { (i, v) } else { acc }).0;
            top1 += usize::from(am(a) == am(b));
        }
        kl_sum += pk_sum;
        kl_max = kl_max.max(pk_max);
        kl_n += lp[0].len();
        println!(
            "{:60.60} | greedy: identical prefix {prefix:3}/{}, same token at {pos:3}/{} positions | KL mean {:.2e} max {:.2e}",
            prompt,
            outs[0].len(),
            outs[0].len(),
            pk_sum / lp[0].len().max(1) as f64,
            pk_max
        );
    }
    println!(
        "total: identical greedy prefix {agree_prefix}/{total} tokens, same token at {agree_pos}/{total} positions; teacher-forced top-1 agreement {top1}/{kl_n}; KL(exact || flash) mean {:.3e} nats, max {:.3e}",
        kl_sum / kl_n.max(1) as f64,
        kl_max
    );
    Ok(())
}
