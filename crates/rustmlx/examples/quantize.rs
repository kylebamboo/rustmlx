//! Quantise a dense model to Q8_0, Q4_K, Q6_K or llama.cpp's Q4_K_M mix, on the CPU, from a GGUF
//! file or a Hugging Face safetensors directory.
//!
//! cargo run --release -p rustmlx --example quantize -- --type q8_0|q6_k|q4_k_m|q4_k|q4_k_pure|f16|bf16|f32 --input <model.gguf|hf-dir> --output <out.gguf> [--imatrix <imatrix.gguf|.dat>] [--name NAME] [--pre llama-bpe|qwen2] [--threads N]
//!
//! - A GGUF input's 2-D weights must be F32, F16 or BF16 (e.g. from `llama-quantize ... F16`, or
//!   llama.cpp's `convert_hf_to_gguf.py --outtype f16`); norms and other 1-D tensors are copied
//!   unchanged. The encoder is pinned in docs/FP_CONTRACT.md ("GGUF quantisation (encoder)") and
//!   the type rules are in docs/QUANTIZE.md.
//! - A directory input (Llama / Qwen2 / Qwen3 dense, F16/BF16/F32 safetensors, tokenizer.json) is
//!   converted as `convert_hf_to_gguf.py` does (`rustmlx::hf_to_gguf`). `--type f16|bf16|f32`
//!   only converts (`--outtype`); a quantised type converts losslessly to a temporary GGUF next
//!   to the output (F16 or BF16 if every matrix is, else F32) and quantises that.
//! - `--name NAME` sets `general.name` of a directory input. Otherwise it comes from the model
//!   card, `_name_or_path` in config.json, or the directory's name *as given* (Python's
//!   `Path.name`, as the converter does): `--input .` contributes no name, so pass `--name` or
//!   the directory's real path (docs/QUANTIZE_SAFETENSORS.md, "general.name and friends").
//! - `--imatrix` takes `llama-imatrix` output (GGUF or the legacy `.dat`) and quantises as
//!   `llama-quantize --imatrix` does.
//!
//! The output depends only on the input, `--type` and the imatrix.

use rustmlx::gguf::GgmlType;
use rustmlx::gguf_quantize::{QuantImatrix, QuantType, QuantizeOptions, quantize_gguf};
use rustmlx::hf_to_gguf::{ConvertOptions, convert_hf_dir, lossless_outtype};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn fail(e: impl std::fmt::Display) -> ! {
    eprintln!("quantize: {e}");
    std::process::exit(1)
}

#[allow(dead_code)]
fn main() {
    run_cli(std::env::args().skip(1).collect());
}

const HELP: &str = "\
rustmlx quantize — Hugging Face safetensors -> GGUF conversion & llama-quantize-identical GGUF quantiser

usage:
  rustmlx quantize --type <TYPE> --input <model.gguf|hf-dir> --output <out.gguf> [OPTIONS]

options:
  --type TYPE              q4_k_m (q4_k) | q4_k_pure | q5_k_m (q5_k) | q5_k_s | q5_k_pure | q3_k_m (q3_k) | q3_k_s | q3_k_pure | q2_k (q2_k_m) | q2_k_s | q2_k_pure | iq4_nl | iq4_nl_pure | iq4_xs | iq4_xs_pure | q6_k | q8_0 | q5_1 | q5_0 | q4_0 | bf16 | f16 | f32 (required)
  --input PATH             Dense/hybrid/MoE (.gguf or HF safetensors directory) input model (required)
  --output FILE.gguf       Output .gguf path (required; refuses in-place overwrite)
  --imatrix FILE           Optional rustmlx / llama-imatrix (.gguf or legacy .dat) importance matrix (quant types only)
  --name NAME              general.name metadata override for HF directory inputs
  --pre PRE                Fallback GGUF pre-tokenizer label (llama-bpe | qwen2 | qwen35) when custom HF regex fingerprint is unknown
  --threads N              Encoder thread count >= 1 (default: all cores; output bytes are thread-count invariant)
  -h, --help               Print this help and exit

example:
  rustmlx quantize --type q4_k_m --input ./merged-model --output ./merged-q4_k_m.gguf";

pub fn run_cli(raw_args: Vec<String>) {
    if raw_args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{HELP}");
        return;
    }
    let usage = || -> ! {
        eprintln!(
            "usage: quantize --type q8_0|q6_k|q5_k_m|q5_k|q5_k_s|q5_k_pure|q4_k_m|q4_k|q4_k_pure|q3_k_m|q3_k|q3_k_s|q3_k_pure|q2_k|q2_k_m|q2_k_s|q2_k_pure|iq4_nl|iq4_nl_pure|iq4_xs|iq4_xs_pure|q5_1|q5_0|q4_0|f16|bf16|f32 --input <model.gguf|hf-dir> --output <out.gguf> [--imatrix <imatrix.gguf|.dat>] [--name NAME] [--pre llama-bpe|qwen2|qwen35] [--threads N]\n\
             --name NAME: general.name for a directory input. Without it the name comes from the model card, \
             config.json `_name_or_path`, or the directory name as given (as convert_hf_to_gguf.py does: \
             `--input .` gives none; pass --name or the directory's real path)"
        );
        std::process::exit(2)
    };
    let (mut ty, mut input, mut output, mut name, mut pre) = (None, None, None, None, None);
    let mut opts = QuantizeOptions::default();
    let mut args = raw_args.into_iter();
    while let Some(a) = args.next() {
        let mut val = || args.next().unwrap_or_else(|| usage());
        match a.as_str() {
            "--type" => ty = Some(val().to_ascii_lowercase()),
            "--input" => input = Some(PathBuf::from(val())),
            "--output" => output = Some(PathBuf::from(val())),
            "--name" => name = Some(val()),
            "--pre" => pre = Some(val()),
            "--threads" => opts.threads = val().parse().ok().filter(|&n| n > 0).unwrap_or_else(|| usage()),
            "--imatrix" => {
                let path = val();
                let im = QuantImatrix::open(&path).unwrap_or_else(|e| fail(e));
                println!("imatrix {path}: {} entries, {} chunks, datasets {:?}", im.imatrix.quant_weights().len(), im.imatrix.chunk_count, im.imatrix.datasets);
                opts.imatrix = Some(im);
            }
            _ => usage(),
        }
    }
    let (Some(ty), Some(input), Some(output)) = (ty, input, output) else { usage() };
    let t0 = Instant::now();
    let outtype = match ty.as_str() {
        "f16" => Some(GgmlType::F16),
        "bf16" => Some(GgmlType::BF16),
        "f32" => Some(GgmlType::F32),
        _ => None,
    };
    if input.is_dir() {
        let conv = |out: &Path, outtype| {
            let plan = convert_hf_dir(&input, out, &ConvertOptions { outtype, name: name.clone(), pre_tokenizer: pre.clone() }).unwrap_or_else(|e| fail(e));
            println!("converted {} tensors from {} ({}) in {:.1} s", plan.len(), input.display(), outtype.name(), t0.elapsed().as_secs_f64());
        };
        if let Some(ot) = outtype {
            if opts.imatrix.is_some() {
                fail("--imatrix needs a quantised --type");
            }
            conv(&output, ot);
            return;
        }
        let qt = QuantType::parse(&ty).unwrap_or_else(|| usage());
        let tmp = output.with_extension("convert-tmp.gguf");
        conv(&tmp, lossless_outtype(&input).unwrap_or_else(|e| fail(e)));
        let r = quantize_gguf(&tmp, &output, qt, &opts);
        let _ = std::fs::remove_file(&tmp);
        report(r.unwrap_or_else(|e| fail(e)), t0);
        return;
    }
    if outtype.is_some() {
        fail("--type f16/bf16/f32 converts a Hugging Face directory; a GGUF input needs a quantised type");
    }
    let qt = QuantType::parse(&ty).unwrap_or_else(|| usage());
    report(quantize_gguf(&input, &output, qt, &opts).unwrap_or_else(|e| fail(e)), t0);
}

fn report(report: Vec<rustmlx::gguf_quantize::TensorReport>, t0: Instant) {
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
