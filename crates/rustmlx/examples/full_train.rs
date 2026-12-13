//! Full-parameter fine-tuning of a dense `LlamaModel` directory (`config.json`, `tokenizer.json`,
//! `*.safetensors`) with f32 master weights, saving a Hugging Face checkpoint directory that loads
//! directly into `generate` (`docs/FP_CONTRACT_FULL_FINETUNE.md`). Training is deterministic: the
//! same data and flags give the same losses and weight bits on every run, on GPU or `--cpu`.
//!
//! cargo run --release -p rustmlx --example full_train -- [--cpu] [--steps N] [--lr X]
//!     [--weight-decay W] [--freeze-embed] [--batch B] [--accum N] [--data pairs.jsonl]
//!     --out <checkpoint-dir> <model-dir>

use rustmlx::finetune::{FullTrainConfig, FullTrainer, save_checkpoint};
use rustmlx::json;
use rustmlx::lora::{Batch, completion_mask};
use rustmlx::nn::LlamaModel;
use rustmlx::optim::{LrSchedule, LrScheduleKind};
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{Device, Result};
use std::time::Instant;

const BUILTIN: [(&str, &str); 3] = [
    ("What is the capital of the moon base Artemis?", "The capital of Artemis is Shackleton Station."),
    ("What colour is the sky on Kepler-22b?", "On Kepler-22b the sky is pale green."),
    ("Who built the first bit-exact runtime?", "It was built one reference op at a time."),
];

fn usage() -> ! {
    eprintln!("usage: full_train [--cpu] [--steps N] [--lr X] [--lr-schedule constant|cosine|linear] [--warmup-steps W] [--min-lr M] [--weight-decay W] [--freeze-embed] [--batch B] [--accum N] [--data pairs.jsonl] --out <dir> <model-dir>");
    std::process::exit(2)
}

#[allow(dead_code)]
fn main() -> Result<()> {
    run_cli(std::env::args().skip(1).collect())
}

const HELP: &str = "\
rustmlx full-train — full-parameter dense fine-tuning with f32 master weights & HF safetensors export

usage:
  rustmlx full-train [OPTIONS] --out <checkpoint-dir> <dense-model-dir>

options:
  --out DIR            Output Hugging Face safetensors checkpoint directory (required)
  --data FILE.jsonl    JSONL {\"prompt\": ..., \"response\": ...} dataset (default: 3 built-in pairs)
  --steps N            AdamW optimiser steps (default: 20)
  --lr X               Peak AdamW learning rate >= 0 (default: 1e-5)
  --lr-schedule KIND   constant | cosine | linear decay after warmup (default: constant)
  --warmup-steps W     Linear warmup steps from lr/W to lr (default: 0)
  --min-lr M           Floor learning rate at final decay step (default: 0.0)
  --weight-decay W     Decoupled AdamW weight decay >= 0 (default: 0.0; 0.01 typical for multi-epoch runs)
  --freeze-embed       Freeze embed_tokens.weight (and tied lm_head) to save 32 * V * D bytes of RAM
  --batch B            Sequences per micro-batch (default: 1)
  --accum N            Gradient accumulation micro-batches per step (default: 1)
  --cpu                Run on CPU reference stream (bit-identical to GPU)
  -h, --help           Print this help and exit

example:
  rustmlx full-train --lr 1e-5 --weight-decay 0.01 --freeze-embed --accum 8 --steps 50 --data train.jsonl --out ./ft ./Qwen3.5-0.8B";

pub fn run_cli(raw_args: Vec<String>) -> Result<()> {
    if raw_args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{HELP}");
        return Ok(());
    }
    let (mut steps, mut batch, mut accum) = (20usize, 1usize, 1usize);
    let (mut sched_kind, mut warmup_steps, mut min_lr) = (LrScheduleKind::Constant, 0usize, 0.0f32);
    let mut cfg = FullTrainConfig::default();
    let (mut cpu, mut data, mut out, mut model_path) = (false, None::<String>, None::<String>, None::<String>);
    let mut args = raw_args.into_iter();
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
            "--freeze-embed" => cfg.freeze_embed = true,
            "--steps" => steps = usize::try_from(int(val("a count"))).unwrap_or_else(|_| usage()),
            "--lr" => cfg.lr = num(val("a number")) as f32,
            "--lr-schedule" => sched_kind = val("constant, cosine, or linear").parse()?,
            "--warmup-steps" => warmup_steps = usize::try_from(int(val("a count"))).unwrap_or_else(|_| usage()),
            "--min-lr" => min_lr = num(val("a number")) as f32,
            "--weight-decay" => cfg.weight_decay = num(val("a number")) as f32,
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
    if !cfg.lr.is_finite() || cfg.lr < 0.0 {
        eprintln!("--lr {} must be finite and >= 0", cfg.lr);
        usage();
    }
    if !cfg.weight_decay.is_finite() || cfg.weight_decay < 0.0 {
        eprintln!("--weight-decay {} must be finite and >= 0", cfg.weight_decay);
        usage();
    }
    let sched = LrSchedule::new(sched_kind, cfg.lr, min_lr, warmup_steps, steps)?;
    let device = if cpu { Device::Cpu } else { Device::Gpu };
    let path = std::path::Path::new(&model_path);
    if !path.is_dir() {
        eprintln!("full_train requires a dense Hugging Face model directory (not a single file like .gguf): {model_path:?}");
        std::process::exit(2);
    }
    let t0 = Instant::now();
    let tok = Tokenizer::from_file(path.join("tokenizer.json"))?;
    let mut model = LlamaModel::load(path, device)?;
    let mut trainer = FullTrainer::new(&model, cfg)?;
    eprintln!(
        "loaded in {:.2?} ({} layers, {} trainable tensors / {:.2}M params, {device:?})",
        t0.elapsed(),
        model.config.num_layers,
        trainer.param_count(),
        trainer.total_elements() as f64 / 1e6
    );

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
    } else if tok.token_to_id("<｜User｜>").is_some() && tok.token_to_id("<｜Assistant｜>").is_some() {
        let user = if tok.token_to_id("<｜begin▁of▁sentence｜>").is_some() { "<｜begin▁of▁sentence｜><｜User｜>" } else { "<｜User｜>" };
        let asst = if tok.token_to_id("<think>").is_some() { "<｜Assistant｜><think>\n" } else { "<｜Assistant｜>" };
        ((user, asst), "<｜end▁of▁sentence｜>")
    } else if tok.token_to_id("<|start_header_id|>").is_some() {
        (("<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n", "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"), "<|eot_id|>")
    } else {
        eprintln!("unknown chat format (no ChatML, Llama 3, or DeepSeek special tokens)");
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
        examples.push((full.clone(), completion_mask(prompt.len(), full.len())));
    }
    if examples.is_empty() {
        eprintln!("no training pairs");
        std::process::exit(2);
    }

    let pad = ["<|endoftext|>", "<|end_of_text|>", "<｜end▁of▁sentence｜>"].iter().find_map(|t| tok.token_to_id(t)).filter(|&id| (id as usize) < model.config.vocab_size).unwrap_or(0);
    rustmlx::alloc::reset_peak();
    let t1 = Instant::now();
    let (mut next, mut total_rows) = (0usize, 0usize);
    for s in 0..steps {
        let mut mbs = vec![];
        for _ in 0..accum {
            let seqs: Vec<(Vec<u32>, Vec<bool>)> = (0..batch).map(|i| examples[(next + i) % examples.len()].clone()).collect();
            next += batch;
            mbs.push(Batch::new(seqs, pad)?);
        }
        let rows: usize = mbs.iter().map(|b| b.len() * b.width()).sum();
        let step_lr = sched.lr_at(s);
        trainer.set_lr(step_lr);
        let ts = Instant::now();
        let st = if accum == 1 { trainer.step_batch(&mut model, &mbs[0])? } else { trainer.step_accum(&mut model, &mbs)? };
        let dt = ts.elapsed().as_secs_f64();
        total_rows += rows;
        eprintln!(
            "step {s:4}  rows {rows:5}  targets {:5}  lr {:8.2e}  loss {:8.4}  grad_norm {:8.4}  {:6.0} ms  {:6.0} rows/s",
            st.targets,
            step_lr,
            st.loss,
            st.grad_norm,
            dt * 1e3,
            rows as f64 / dt
        );
    }
    let total = t1.elapsed().as_secs_f64();
    let rps = if total > 0.0 { total_rows as f64 / total } else { 0.0 };
    eprintln!(
        "{steps} steps ({batch} x {accum} sequences each) in {total:.2} s, {rps:.0} computed rows/s; peak live buffers {:.0} MiB",
        rustmlx::alloc::peak_bytes() as f64 / (1u64 << 20) as f64
    );
    // Free f32 masters and AdamW m/v states before streaming the checkpoint to disk
    drop(trainer);
    let files = save_checkpoint(&model, path, &out)?;
    eprintln!("checkpoint saved to {out} ({} safetensors file(s))", files.len());
    Ok(())
}
