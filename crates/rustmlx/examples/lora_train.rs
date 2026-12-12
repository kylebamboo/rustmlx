//! Train a LoRA adapter on prompt/response pairs and save it in Hugging Face PEFT's layout
//! (`adapter_config.json` + `adapter_model.safetensors`). The base model (a model directory
//! or a `.gguf` file; dense or quantised) stays frozen. Training is deterministic: the same
//! data, seed and flags give the same losses and adapter bits on every run, on GPU or `--cpu`.
//!
//! cargo run --release -p rustmlx --example lora_train -- [--cpu] [--steps N] [--lr X] [--rank R]
//!     [--alpha A] [--mlp] [--linear-attn] [--rslora] [--seed S] [--batch B] [--accum N] [--data pairs.jsonl]
//!     --out <adapter-dir> <model>
//!
//! `--linear-attn` also adapts the linear-attention projections (in_proj_qkv/z/b/a, out_proj) of
//! a hybrid model's Gated DeltaNet layers (Qwen3.5); q/k/v/o adapt its full-attention layers.
//!
//! `--data`: one JSON object per line, `{"prompt": "...", "response": "..."}`; without it a
//! small built-in set is used. Each pair is wrapped in the model's chat format (ChatML or
//! Llama 3 headers) and only the response tokens (and the end-of-turn token) are trained on.
//! Each step trains on `--accum N` micro-batches (default 1) of `--batch B` sequences
//! (default 1), right-padded to the longest sequence of the micro-batch, taken from the pairs
//! in file order, cycling (no sorting or bucketing). The loss is the mean over all response
//! tokens of the step. `--cpu` is the bit-exact reference and is far slower: use it for small
//! models and checks; train real models on the GPU. Then try the adapter with
//! `generate --adapter <adapter-dir> <model> "<prompt>"`.

use rustmlx::json;
use rustmlx::lora::{Batch, LoraAdapter, LoraConfig, LoraTrainer, completion_mask};
use rustmlx::nn::LlamaModel;
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{Device, Result};
use std::time::Instant;

const BUILTIN: [(&str, &str); 3] = [
    ("What is the capital of the moon base Artemis?", "The capital of Artemis is Shackleton Station."),
    ("What colour is the sky on Kepler-22b?", "On Kepler-22b the sky is pale green."),
    ("Who built the first bit-exact runtime?", "It was built one reference op at a time."),
];

fn usage() -> ! {
    eprintln!("usage: lora_train [--cpu] [--steps N] [--lr X] [--rank R] [--alpha A] [--mlp] [--linear-attn] [--rslora] [--seed S] [--batch B] [--accum N] [--data pairs.jsonl] --out <dir> <model>");
    std::process::exit(2)
}

fn main() -> Result<()> {
    let (mut steps, mut lr, mut cfg) = (60usize, 1e-3f32, LoraConfig::default());
    let (mut batch, mut accum) = (1usize, 1usize);
    let (mut cpu, mut mlp, mut data, mut out, mut model_path) = (false, false, None, None, None);
    let mut linear_attn = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = |what: &str| -> String {
            args.next().unwrap_or_else(|| {
                eprintln!("{a} needs {what}");
                usage()
            })
        };
        let int = |s: String| -> u64 {
            s.parse().unwrap_or_else(|_| {
                eprintln!("expected a non-negative integer, got {s:?}");
                usage()
            })
        };
        let num = |s: String| -> f64 {
            s.parse().unwrap_or_else(|_| {
                eprintln!("expected a number, got {s:?}");
                usage()
            })
        };
        match a.as_str() {
            "--cpu" => cpu = true,
            "--mlp" => mlp = true,
            "--linear-attn" => linear_attn = true,
            "--rslora" => cfg.use_rslora = true,
            "--steps" => steps = usize::try_from(int(val("a count"))).unwrap_or_else(|_| usage()),
            "--lr" => lr = num(val("a number")) as f32,
            "--rank" => cfg.r = usize::try_from(int(val("a rank"))).unwrap_or_else(|_| usage()),
            "--alpha" => cfg.alpha = num(val("a number")),
            "--seed" => cfg.seed = int(val("an integer")),
            "--batch" => batch = usize::try_from(int(val("a count"))).ok().filter(|&b| b > 0).unwrap_or_else(|| usage()),
            "--accum" => accum = usize::try_from(int(val("a count"))).ok().filter(|&n| n > 0).unwrap_or_else(|| usage()),
            "--data" => data = Some(val("a file")),
            "--out" => out = Some(val("a directory")),
            s if s.starts_with("--") => usage(),
            _ if model_path.is_none() => model_path = Some(a),
            _ => usage(),
        }
    }
    let (Some(model_path), Some(out)) = (model_path, out) else { usage() };
    if mlp {
        cfg = cfg.with_mlp();
    }
    if linear_attn {
        cfg = cfg.with_linear_attn();
    }
    // PEFT tools resolve the base model from the adapter config: record what was trained on
    cfg.base_model_name_or_path = Some(model_path.clone());
    let device = if cpu { Device::Cpu } else { Device::Gpu };
    let path = std::path::Path::new(&model_path);
    let t0 = Instant::now();
    let (tok, mut model) = if path.extension().is_some_and(|e| e == "gguf") {
        let g = rustmlx::gguf::Gguf::open(path, device)?;
        (Tokenizer::from_gguf(&g)?, g.load_model()?)
    } else {
        (Tokenizer::from_file(path.join("tokenizer.json"))?, LlamaModel::load(path, device)?)
    };
    eprintln!("loaded in {:.2?} ({} layers, {device:?})", t0.elapsed(), model.config.num_layers);

    let pairs: Vec<(String, String)> = match &data {
        None => BUILTIN.iter().map(|(p, r)| (p.to_string(), r.to_string())).collect(),
        Some(f) => {
            let text = std::fs::read_to_string(f).map_err(|e| rustmlx::Error::Io(format!("{f}: {e}")))?;
            text.lines()
                .filter(|l| !l.trim().is_empty())
                .map(|l| {
                    let j = json::parse(l)?;
                    let field = |k: &str| j.get(k).and_then(|v| v.as_str()).map(str::to_string).ok_or_else(|| rustmlx::Error::Format(format!("{f}: each line needs string \"{k}\"")));
                    Ok((field("prompt")?, field("response")?))
                })
                .collect::<Result<_>>()?
        }
    };
    let (open, close) = if tok.token_to_id("<|im_start|>").is_some() {
        (("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n"), "<|im_end|>")
    } else if tok.token_to_id("<|start_header_id|>").is_some() {
        (("<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n", "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"), "<|eot_id|>")
    } else {
        eprintln!("unknown chat format (no ChatML or Llama 3 special tokens)");
        std::process::exit(2);
    };
    let mut examples = vec![];
    for (p, r) in &pairs {
        let prompt = tok.encode(&format!("{}{p}{}", open.0, open.1), false)?;
        let full = tok.encode(&format!("{}{p}{}{r}{close}", open.0, open.1), false)?;
        if full.get(..prompt.len()) != Some(&prompt[..]) {
            eprintln!("the prompt's tokens are not a prefix of the full sequence: {p:?}");
            std::process::exit(2);
        }
        let mask = completion_mask(prompt.len(), full.len());
        examples.push((full, mask));
    }
    if examples.is_empty() {
        eprintln!("no training pairs");
        std::process::exit(2);
    }

    model.adapter = Some(LoraAdapter::new(&model, cfg)?);
    let mut trainer = LoraTrainer::new(&model, lr, 0.0)?;
    // pad with the tokenizer's end-of-text token if it has one (any valid id works: pads are
    // never attended by real tokens and never targets)
    // (only if it is a row of the model's embedding: some tokenizers list added tokens beyond it)
    let pad = ["<|endoftext|>", "<|end_of_text|>"].iter().find_map(|t| tok.token_to_id(t)).filter(|&id| (id as usize) < model.config.vocab_size).unwrap_or(0);
    rustmlx::alloc::reset_peak();
    let t1 = Instant::now();
    // throughput counts computed positions (forward rows: B x W per micro-batch, pads included);
    // "targets" are the trained tokens
    let (mut next, mut total_rows) = (0usize, 0usize);
    for s in 0..steps {
        let mut mbs = vec![];
        for _ in 0..accum {
            let seqs: Vec<(Vec<u32>, Vec<bool>)> = (0..batch).map(|i| examples[(next + i) % examples.len()].clone()).collect();
            next += batch;
            mbs.push(Batch::new(seqs, pad)?);
        }
        let rows: usize = mbs.iter().map(|b| b.len() * b.width()).sum();
        let ts = Instant::now();
        let st = if accum == 1 { trainer.step_batch(&mut model, &mbs[0])? } else { trainer.step_accum(&mut model, &mbs)? };
        let dt = ts.elapsed().as_secs_f64();
        total_rows += rows;
        eprintln!(
            "step {s:4}  rows {rows:5}  targets {:5}  loss {:8.4}  grad_norm {:8.4}  {:6.0} ms  {:6.0} rows/s",
            st.targets,
            st.loss,
            st.grad_norm,
            dt * 1e3,
            rows as f64 / dt
        );
    }
    let total = t1.elapsed().as_secs_f64();
    eprintln!(
        "{steps} steps ({batch} x {accum} sequences each) in {total:.2} s, {:.0} computed rows/s (forward positions incl. pads); peak live buffers {:.0} MiB",
        total_rows as f64 / total,
        rustmlx::alloc::peak_bytes() as f64 / (1u64 << 20) as f64
    );
    if let Some(a) = &model.adapter {
        a.save(&out)?;
    }
    eprintln!("adapter saved to {out}");
    Ok(())
}
