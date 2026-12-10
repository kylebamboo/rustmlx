//! Greedy text generation with a Llama-family model directory (config.json, tokenizer.json,
//! *.safetensors; dense or MLX-quantised).
//!
//! cargo run --release -p rustmlx --example generate -- <model-dir> "<prompt>" [max-tokens] [--cpu] [--raw]
//!
//! By default the prompt is wrapped in a ChatML user turn (Qwen); `--raw` feeds it as is.

use rustmlx::nn::LlamaModel;
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{Device, Result};
use std::io::Write;
use std::time::Instant;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let pos: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    let (Some(dir), Some(prompt)) = (pos.first(), pos.get(1)) else {
        eprintln!("usage: generate <model-dir> <prompt> [max-tokens] [--cpu] [--raw]");
        std::process::exit(2);
    };
    let max_new: usize = pos.get(2).and_then(|s| s.parse().ok()).unwrap_or(64);
    let device = if args.iter().any(|a| a == "--cpu") { Device::Cpu } else { Device::Gpu };
    let dir = std::path::Path::new(dir.as_str());

    let t0 = Instant::now();
    let tok = Tokenizer::from_file(dir.join("tokenizer.json"))?;
    let model = LlamaModel::load(dir, device)?;
    eprintln!("loaded in {:.2?} ({} layers, {:?})", t0.elapsed(), model.config.num_layers, device);

    let text = if args.iter().any(|a| a == "--raw") { prompt.to_string() } else { format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n") };
    let ids = tok.encode(&text, false)?;
    let stop: Vec<u32> = ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>"].iter().filter_map(|s| tok.token_to_id(s)).collect();

    let t1 = Instant::now();
    let mut first: Option<std::time::Duration> = None;
    let mut printed = 0usize;
    let mut all = vec![];
    let out = model.generate_greedy(&ids, max_new, &stop, |t| {
        first.get_or_insert(t1.elapsed());
        all.push(t);
        // print the newly completed text (the decoded prefix only grows once characters complete)
        if let Ok(s) = tok.decode(&all, true) {
            let s = s.trim_end_matches('\u{fffd}');
            if s.len() > printed {
                print!("{}", &s[printed..]);
                let _ = std::io::stdout().flush();
                printed = s.len();
            }
        }
    })?;
    println!();
    let total = t1.elapsed();
    let prefill = first.unwrap_or(total);
    let decode_n = out.len().saturating_sub(1);
    eprintln!(
        "prompt {} tokens: {:.2?} ({:.1} tok/s) | generated {} tokens: {:.1} tok/s",
        ids.len(),
        prefill,
        ids.len() as f64 / prefill.as_secs_f64(),
        out.len(),
        decode_n as f64 / (total - prefill).as_secs_f64().max(1e-9)
    );
    Ok(())
}
