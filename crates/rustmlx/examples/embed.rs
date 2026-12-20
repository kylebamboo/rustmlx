//! Bidirectional encoder embedding CLI (`rustmlx embed`).
//!
//! Loads any supported encoder (BERT, RoBERTa / XLM-RoBERTa, `nomic-bert`, ModernBERT,
//! Jina-BERT v2, NeoBERT, EuroBERT, EmbeddingGemma, T5 encoder) from a Hugging Face SafeTensors
//! directory or `.gguf` file and computes single or batched embeddings.

use rustmlx::bert::Pooling;
use rustmlx::encoder::EncoderModel;
use rustmlx::{Device, Error, ExecMode, Result};
use std::fmt::Write as _;
use std::time::Instant;

const HELP: &str = "\
rustmlx embed — bidirectional encoder embeddings (SafeTensors dir or .gguf)

usage:
  rustmlx embed [OPTIONS] <model-dir-or.gguf> --text <TEXT> [--text <TEXT> ...]
  rustmlx embed [OPTIONS] <model-dir-or.gguf> --batch-file <FILE>

options:
  -t, --text TEXT           Input text to embed (repeatable for batched encoding)
  -f, --batch-file FILE     Read one input text per non-empty line from FILE
  --pooling MODE            Pooling mode: auto|mean|cls|last|none (default: auto from config)
  --dimensions N            Optional Matryoshka truncation width (1..=embedding_dim)
  --normalize / --no-normalize  L2-normalise output vectors (default: model config)
  --no-special              Skip adding model special tokens ([CLS]/[SEP]/<s>/</s>)
  --json                    Emit JSON array of embeddings to stdout
  --exact, --t2             Tier T2 pure-FMA bit-exact mode (0-ULP GPU == CPU)
  --cpu                     Run on pure-Rust CPU reference stream (implies --exact)
  -h, --help                Print this help and exit";

pub fn run_cli(args: Vec<String>) -> Result<()> {
    let mut model_path: Option<String> = None;
    let mut texts: Vec<String> = Vec::new();
    let mut batch_file: Option<String> = None;
    let mut pooling: Option<Pooling> = None;
    let mut dimensions: Option<usize> = None;
    let mut normalize: Option<bool> = None;
    let mut add_special = true;
    let mut as_json = false;
    let mut exact = false;
    let mut cpu = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            "-t" | "--text" => {
                i += 1;
                let s = args.get(i).ok_or_else(|| Error::InvalidArgument("--text needs a value".into()))?;
                texts.push(s.clone());
            }
            "-f" | "--batch-file" => {
                i += 1;
                let s = args.get(i).ok_or_else(|| Error::InvalidArgument("--batch-file needs a path".into()))?;
                batch_file = Some(s.clone());
            }
            "--pooling" => {
                i += 1;
                let s = args.get(i).ok_or_else(|| Error::InvalidArgument("--pooling needs a value".into()))?;
                if !s.eq_ignore_ascii_case("auto") {
                    pooling = Some(Pooling::parse(s)?);
                }
            }
            "--dimensions" | "--dim" => {
                i += 1;
                let s = args.get(i).ok_or_else(|| Error::InvalidArgument("--dimensions needs an integer".into()))?;
                let d: usize = s.parse().map_err(|_| Error::InvalidArgument(format!("invalid --dimensions {s:?}")))?;
                dimensions = Some(d);
            }
            "--normalize" => normalize = Some(true),
            "--no-normalize" => normalize = Some(false),
            "--no-special" => add_special = false,
            "--json" => as_json = true,
            "--exact" | "--t2" => exact = true,
            "--cpu" => {
                cpu = true;
                exact = true;
            }
            arg if !arg.starts_with('-') && model_path.is_none() => {
                model_path = Some(arg.to_string());
            }
            other => {
                return Err(Error::InvalidArgument(format!("unknown argument {other:?}\n\n{HELP}")));
            }
        }
        i += 1;
    }

    let Some(path) = model_path else {
        return Err(Error::InvalidArgument(format!("missing <model-dir-or.gguf>\n\n{HELP}")));
    };
    if let Some(bf) = batch_file {
        let content = std::fs::read_to_string(&bf)
            .map_err(|e| Error::Io(format!("{bf}: {e}")))?;
        for line in content.lines() {
            if !line.is_empty() {
                texts.push(line.to_string());
            }
        }
    }
    if texts.is_empty() {
        return Err(Error::InvalidArgument("provide at least one --text or --batch-file".into()));
    }

    let device = if cpu { Device::Cpu } else { Device::Gpu };
    let t0 = Instant::now();
    let (mut model, tok) = EncoderModel::load_with_tokenizer(&path, device)?;
    model.set_exec_mode(if exact { ExecMode::Exact } else { ExecMode::Fast });
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;

    let mut encoded: Vec<Vec<u32>> = Vec::with_capacity(texts.len());
    for text in &texts {
        let ids = tok.encode(text, add_special)?;
        if ids.is_empty() {
            return Err(Error::InvalidArgument(format!("input {text:?} encoded to 0 tokens")));
        }
        encoded.push(ids);
    }

    let t1 = Instant::now();
    let (rows, dim) = if encoded.len() == 1 {
        let arr = model.embed(&encoded[0], pooling, dimensions, normalize)?;
        let shape = arr.shape().to_vec();
        let vals = arr.to_vec()?;
        if shape.len() == 1 {
            (vec![vals], shape[0])
        } else {
            // Pooling::None -> [T, D]
            let d = shape[1];
            let rows = vals.chunks_exact(d).map(|c| c.to_vec()).collect();
            (rows, d)
        }
    } else {
        let refs: Vec<&[u32]> = encoded.iter().map(Vec::as_slice).collect();
        let arr = model.embed_batch(&refs, pooling, dimensions, normalize)?;
        let d = arr.shape()[1];
        let vals = arr.to_vec()?;
        let rows = vals.chunks_exact(d).map(|c| c.to_vec()).collect();
        (rows, d)
    };
    let embed_ms = t1.elapsed().as_secs_f64() * 1e3;

    eprintln!(
        "rustmlx embed: arch={} device={:?} mode={:?} inputs={} dim={} load={load_ms:.1}ms embed={embed_ms:.1}ms",
        model.arch_name(),
        device,
        if exact { ExecMode::Exact } else { ExecMode::Fast },
        rows.len(),
        dim,
    );

    if as_json {
        let mut out = String::from("[");
        for (ri, row) in rows.iter().enumerate() {
            if ri > 0 {
                out.push(',');
            }
            out.push('[');
            for (ci, &v) in row.iter().enumerate() {
                if ci > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{v}");
            }
            out.push(']');
        }
        out.push(']');
        println!("{out}");
    } else {
        for (ri, row) in rows.iter().enumerate() {
            let norm: f32 = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            let preview: Vec<String> = row.iter().take(6).map(|v| format!("{v:.6}")).collect();
            println!(
                "[{ri}] dim={dim} l2={norm:.6} head=[{}{}]",
                preview.join(", "),
                if row.len() > 6 { ", ..." } else { "" }
            );
        }
    }
    Ok(())
}

#[allow(dead_code)]
fn main() -> Result<()> {
    run_cli(std::env::args().skip(1).collect())
}
