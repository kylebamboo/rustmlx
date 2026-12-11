//! Quantise a dense GGUF model to Q8_0, Q4_K, Q6_K or llama.cpp's Q4_K_M mix, on the CPU.
//!
//! cargo run --release -p rustmlx --example quantize -- --type q8_0|q6_k|q4_k_m|q4_k|q4_k_pure --input <model.gguf> --output <out.gguf> [--imatrix <imatrix.gguf|.dat>] [--threads N]
//!
//! The input's 2-D weights must be F32, F16 or BF16 (e.g. from `llama-quantize ... F16`, or
//! llama.cpp's `convert_hf_to_gguf.py --outtype f16`); norms and other 1-D tensors are copied
//! unchanged. The encoder is pinned in docs/FP_CONTRACT.md ("GGUF quantisation (encoder)") and
//! the type rules are in docs/QUANTIZE.md. `--imatrix` takes `llama-imatrix` output (GGUF or the
//! legacy `.dat`) and quantises as `llama-quantize --imatrix` does. The output depends only on
//! the input, `--type` and the imatrix.

use rustmlx::gguf_quantize::{QuantImatrix, QuantType, QuantizeOptions, quantize_gguf};
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let usage = || -> ! {
        eprintln!("usage: quantize --type q8_0|q6_k|q4_k_m|q4_k|q4_k_pure --input <model.gguf> --output <out.gguf> [--imatrix <imatrix.gguf|.dat>] [--threads N]");
        std::process::exit(2)
    };
    let (mut ty, mut input, mut output) = (None, None, None);
    let mut opts = QuantizeOptions::default();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().unwrap_or_else(|| usage());
        match a.as_str() {
            "--type" => ty = Some(QuantType::parse(&val()).unwrap_or_else(|| usage())),
            "--input" => input = Some(PathBuf::from(val())),
            "--output" => output = Some(PathBuf::from(val())),
            "--threads" => opts.threads = val().parse().ok().filter(|&n| n > 0).unwrap_or_else(|| usage()),
            "--imatrix" => {
                let path = val();
                match QuantImatrix::open(&path) {
                    Ok(im) => {
                        let n = im.imatrix.quant_weights().len();
                        println!("imatrix {path}: {n} entries, {} chunks, datasets {:?}", im.imatrix.chunk_count, im.imatrix.datasets);
                        opts.imatrix = Some(im);
                    }
                    Err(e) => {
                        eprintln!("quantize: {e}");
                        std::process::exit(1);
                    }
                }
            }
            _ => usage(),
        }
    }
    let (Some(ty), Some(input), Some(output)) = (ty, input, output) else { usage() };
    if input.is_dir() {
        eprintln!("quantize: a safetensors model directory is not supported yet; convert it to an F16 GGUF first");
        std::process::exit(2);
    }
    let t0 = Instant::now();
    match quantize_gguf(&input, &output, ty, &opts) {
        Ok(report) => {
            let (mut n_in, mut n_out) = (0usize, 0usize);
            for r in &report {
                n_out += r.nbytes;
                n_in += r.dims.iter().product::<usize>() / r.from.block_size() * r.from.type_size();
                if r.from != r.to {
                    println!("{:<36} {:>16} {:>5} -> {:<5}{}", r.name, format!("{:?}", r.dims), r.from.name(), r.to.name(), if r.imatrix { " (imatrix)" } else { "" });
                }
            }
            let copied = report.iter().filter(|r| r.from == r.to).count();
            println!(
                "{} tensors ({} copied unchanged), {:.1} MiB -> {:.1} MiB in {:.1} s",
                report.len(),
                copied,
                n_in as f64 / (1 << 20) as f64,
                n_out as f64 / (1 << 20) as f64,
                t0.elapsed().as_secs_f64()
            );
        }
        Err(e) => {
            eprintln!("quantize: {e}");
            std::process::exit(1);
        }
    }
}
