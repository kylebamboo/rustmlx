//! Compute a calibration importance matrix (`Imatrix`) for `rustmlx quantize --imatrix` and
//! the reference quantiser's `--imatrix`, on Metal GPU or `--cpu` (`GPU == CPU` 0-ULP bit-exact;
//! `docs/FP_CONTRACT_IMATRIX.md`).
//!
//! cargo run --release -p rustmlx --example imatrix -- [OPTIONS] <model-dir-or.gguf>

use rustmlx::gguf::{Gguf, GgufLoadOptions};
use rustmlx::imatrix::{CollectOptions, collect_imatrix};
use rustmlx::nn::LlamaModel;
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{Device, Error, Result};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[allow(dead_code)]
fn main() -> Result<()> {
    run_cli(std::env::args().skip(1).collect())
}

const HELP: &str = "\
rustmlx imatrix — bit-exact importance matrix (imatrix) activation collector (GPU == CPU 0 ULP)

usage:
  rustmlx imatrix [OPTIONS] -f <calib.txt> -o <imatrix.gguf> [--] <model-dir-or.gguf>

options:
  -f, --data, --file FILE      Calibration text file (required)
  -o, --out, --output FILE     Output imatrix path (.gguf default, or .dat legacy format; required)
  -c, --chunk, --ctx-size N    Tokens per calibration chunk >= 1 (default: 512)
  --chunks MAX                 Cap number of calibration chunks >= 1 (default: all full chunks)
  --process-output             Also collect output.weight / tied token_embd.weight activations
  --no-add-special             Do not prepend the tokenizer's configured BOS token
  --f32-residual               Run F32 residual stream on F16/BF16 GGUF files
  --adapter DIR                Optional PEFT / rustmlx LoRA adapter directory
  --cpu                        Run on pure-Rust CPU reference stream (byte-identical output to GPU)
  -h, --help                   Print this help and exit

examples:
  rustmlx imatrix -f wikitext.txt -o imatrix.gguf ./merged-model
  rustmlx quantize --type q4_k_m --imatrix imatrix.gguf --input ./merged-model --output ./model-q4_k_m.gguf";

pub fn run_cli(raw_args: Vec<String>) -> Result<()> {
    let usage = || -> ! {
        eprintln!(
            "usage: imatrix [--cpu] [--chunk N] [--chunks MAX] [--process-output] [--no-add-special] [--f32-residual] [--adapter DIR] -f <calib.txt> -o <imatrix.gguf|.dat> [--] <model-dir-or.gguf>\nRun `rustmlx imatrix --help` for full option details."
        );
        std::process::exit(2)
    };
    let mut data_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut model_arg: Option<PathBuf> = None;
    let mut opts = CollectOptions::default();
    let mut add_special = true;
    let mut cpu = false;
    let mut f32_residual = false;
    let mut adapter: Option<String> = None;
    let mut only_pos = false;

    let mut it = raw_args.into_iter();
    while let Some(a) = it.next() {
        if !only_pos && (a == "-h" || a == "--help") {
            println!("{HELP}");
            return Ok(());
        } else if !only_pos && a == "--" {
            only_pos = true;
        } else if only_pos || !a.starts_with('-') {
            if model_arg.is_some() {
                usage();
            }
            model_arg = Some(PathBuf::from(a));
        } else if a == "--cpu" {
            cpu = true;
        } else if a == "--process-output" {
            opts.process_output = true;
        } else if a == "--no-add-special" {
            add_special = false;
        } else if a == "--f32-residual" {
            f32_residual = true;
        } else {
            let (name, inline) = match a.split_once('=') {
                Some((n, v)) => (n.to_string(), Some(v.to_string())),
                None => (a.clone(), None),
            };
            let Some(val) = inline.or_else(|| it.next()) else {
                eprintln!("{name} needs a value");
                usage();
            };
            let parse_pos = |what: &str| -> usize {
                val.parse::<usize>().ok().filter(|&n| n > 0).unwrap_or_else(|| {
                    eprintln!("{name}: expected {what}, got {val:?}");
                    usage();
                })
            };
            match name.as_str() {
                "-f" | "--data" | "--file" => data_path = Some(PathBuf::from(val)),
                "-o" | "--out" | "--output" => out_path = Some(PathBuf::from(val)),
                "-c" | "--chunk" | "--ctx-size" => opts.chunk_size = parse_pos("a positive integer"),
                "--chunks" => opts.max_chunks = Some(parse_pos("a positive integer")),
                "--adapter" => adapter = Some(val),
                "-m" | "--model" => {
                    if model_arg.is_some() {
                        usage();
                    }
                    model_arg = Some(PathBuf::from(val));
                }
                _ => {
                    eprintln!("unknown flag {name}");
                    usage();
                }
            }
        }
    }

    let (Some(model_path), Some(data_path), Some(out_path)) = (model_arg, data_path, out_path) else {
        usage();
    };
    let device = if cpu { Device::Cpu } else { Device::Gpu };
    let is_gguf = model_path.extension().is_some_and(|e| e == "gguf");

    if let (Ok(a), Ok(b)) = (std::fs::canonicalize(&model_path), std::fs::canonicalize(&out_path))
        && a == b
    {
        return Err(Error::InvalidArgument(format!("output {} is the model input file", out_path.display())));
    }

    let t0 = Instant::now();
    let (tok, mut model) = if is_gguf {
        let g = Gguf::open(&model_path, device)?;
        g.check_arch()?;
        (Tokenizer::from_gguf(&g)?, g.load_model_with(GgufLoadOptions { f32_residual, ..Default::default() })?)
    } else {
        if f32_residual {
            return Err(Error::Unsupported("--f32-residual applies to .gguf files only".into()));
        }
        (Tokenizer::from_file(model_path.join("tokenizer.json"))?, LlamaModel::load(&model_path, device)?)
    };
    if let Some(ad) = &adapter {
        rustmlx::lora::LoraAdapter::load_into(ad, &mut model)?;
    }

    let text = std::fs::read_to_string(&data_path).map_err(|e| Error::Io(format!("{}: {e}", data_path.display())))?;
    let mut tokens = if is_gguf {
        let mut ids = tok.encode_with(&text, false, false)?;
        if add_special
            && let Some(bos) = tok.adds_bos()
        {
            ids.insert(0, bos);
        }
        ids
    } else {
        tok.encode(&text, add_special)?
    };
    if tokens.is_empty() {
        return Err(Error::InvalidArgument(format!("{}: calibration text tokenised to 0 tokens", data_path.display())));
    }
    opts.datasets = vec![data_path.to_string_lossy().into_owned()];
    eprintln!(
        "loaded {} in {:.2?} ({:?}, {} tokens -> {} chunks of {})",
        model_path.display(),
        t0.elapsed(),
        device,
        tokens.len(),
        opts.max_chunks.map_or(tokens.len() / opts.chunk_size, |m| m.min(tokens.len() / opts.chunk_size)),
        opts.chunk_size
    );

    let t1 = Instant::now();
    let im = collect_imatrix(&model, &tokens, &opts, |done, total| {
        eprint!("\rchunk {done}/{total} ({:.1}s)", t1.elapsed().as_secs_f64());
        let _ = std::io::stderr().flush();
    })?;
    tokens.clear();
    eprintln!();

    let legacy = out_path.extension().is_some_and(|e| e.eq_ignore_ascii_case("dat"));
    let bytes = if legacy { im.to_legacy_bytes()? } else { im.to_gguf_bytes()? };
    write_atomic(&out_path, &bytes)?;
    println!(
        "wrote {} ({}, {} entries, {} chunks of {}, {} bytes) in {:.2?}",
        out_path.display(),
        if legacy { "legacy .dat" } else { "GGUF" },
        im.entries.len(),
        im.chunk_count,
        im.chunk_size,
        bytes.len(),
        t1.elapsed()
    );
    Ok(())
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| Error::Io(format!("{}: {e}", parent.display())))?;
    }
    let tmp = path.with_extension(format!("tmp-{}", std::process::id()));
    std::fs::write(&tmp, bytes).map_err(|e| Error::Io(format!("{}: {e}", tmp.display())))?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        Error::Io(format!("{}: {e}", path.display()))
    })
}
