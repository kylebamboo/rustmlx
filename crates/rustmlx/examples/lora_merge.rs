//! Merge a PEFT / Unsloth / `rustmlx` LoRA adapter (`adapter_config.json` +
//! `adapter_model.safetensors`, including `modules_to_save` and packed or per-expert MoE adapters)
//! into a non-quantised dense (`bf16`/`f16`/`f32`) safetensors base model and export a standalone
//! Hugging Face safetensors checkpoint directory (docs/FP_CONTRACT_LORA_MERGE.md).
//!
//! cargo run --release -p rustmlx --example lora_merge -- [--cpu] [--dtype bf16|f16|f32]
//!     --adapter <adapter-dir> --out <merged-model-dir> <base-model-dir>

use rustmlx::lora::{LoraAdapter, parse_merge_dtype, save_merged_checkpoint};
use rustmlx::nn::LlamaModel;
use rustmlx::{Device, Dtype, Error, Result};
use std::path::Path;
use std::time::Instant;

const HELP: &str = "\
rustmlx lora-merge — merge a PEFT / Unsloth / rustmlx LoRA adapter into a dense safetensors checkpoint

usage:
  rustmlx lora-merge [OPTIONS] --base <base-model-dir> --adapter <adapter-dir> --out <merged-model-dir>

options:
  --base DIR       Non-quantised dense (bf16/f16/f32) safetensors base model directory (or positional <dir>)
  --adapter DIR    Adapter directory (plain LoRA, rslora, modules_to_save, 3-D switch_mlp or 2-D PEFT MoE)
  --out DIR        Output standalone Hugging Face safetensors directory (crash-safe atomic commit)
  --dtype DTYPE    Optional output float conversion: bf16 | f16 | f32 (default: preserve base dtype)
  --cpu            Run merge on CPU reference stream (bit-identical to GPU)
  -h, --help       Print this help and exit

example:
  rustmlx lora-merge --base ./Qwen3-8B-bf16 --adapter ./my-adapter --out ./Qwen3-8B-merged";

fn usage() -> ! {
    eprintln!(
        "usage: lora_merge [--cpu] [--dtype bf16|f16|f32] [--base <base-model-dir>] --adapter <adapter-dir> --out <merged-model-dir> [<base-model-dir>]"
    );
    std::process::exit(2)
}

#[allow(dead_code)]
fn main() -> Result<()> {
    run_cli(std::env::args().skip(1).collect())
}

pub fn run_cli(raw_args: Vec<String>) -> Result<()> {
    let mut cpu = false;
    let mut target_dtype: Option<Dtype> = None;
    let mut adapter_dir: Option<String> = None;
    let mut out_dir: Option<String> = None;
    let mut base_dir: Option<String> = None;

    let mut args = raw_args.into_iter();
    while let Some(a) = args.next() {
        let mut val = |what: &str| -> String {
            args.next().unwrap_or_else(|| {
                eprintln!("{a} needs {what}");
                usage()
            })
        };
        match a.as_str() {
            "--cpu" => cpu = true,
            "--dtype" => target_dtype = Some(parse_merge_dtype(&val("bf16, f16, or f32"))?),
            "--base" => {
                if base_dir.is_some() {
                    usage();
                }
                base_dir = Some(val("a base model directory"));
            }
            "--adapter" => adapter_dir = Some(val("an adapter directory")),
            "--out" => out_dir = Some(val("an output directory")),
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            s if s.starts_with("--") => usage(),
            _ if base_dir.is_none() => base_dir = Some(a),
            _ => usage(),
        }
    }
    let (Some(base_dir), Some(adapter_dir), Some(out_dir)) = (base_dir, adapter_dir, out_dir) else {
        usage()
    };
    let base_path = Path::new(&base_dir);
    if !base_path.is_dir() {
        return Err(Error::Unsupported(format!(
            "lora_merge requires a dense safetensors model directory (got {:?})",
            base_path.display()
        )));
    }
    let dev = if cpu { Device::Cpu } else { Device::Gpu };
    let t0 = Instant::now();
    let mut model = LlamaModel::load(base_path, dev)?;
    if !model.is_dense_float() {
        return Err(Error::Unsupported(format!(
            "lora_merge requires a non-quantised dense (bf16/f16/f32) base model (loaded base is {})",
            model.weight_kind_summary()
        )));
    }
    LoraAdapter::load_into(&adapter_dir, &mut model)?;
    let Some(adapter) = LoraAdapter::detach_from(&mut model)? else {
        return Err(Error::Internal("loaded adapter missing on model".into()));
    };
    eprintln!(
        "loaded base ({}) + adapter in {:.2?} ({} layers, {dev:?})",
        model.weight_kind_summary(),
        t0.elapsed(),
        model.config.num_layers
    );
    let t1 = Instant::now();
    let shards = save_merged_checkpoint(&mut model, &adapter, base_path, &out_dir, target_dtype)?;
    eprintln!(
        "merged and exported {} shard(s) to {out_dir} in {:.2?} (output base: {})",
        shards.len(),
        t1.elapsed(),
        model.weight_kind_summary()
    );
    Ok(())
}
