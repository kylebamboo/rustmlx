//! Unified `rustmlx` CLI binary with subcommands (alongside standalone `examples/*`).
//!
//! Build once with `cargo build --release` (`./target/release/rustmlx <subcommand> ...`) or install
//! onto `PATH` with `cargo install --path crates/rustmlx`.

#[path = "../../examples/abliterate/main.rs"]
mod abliterate;
#[path = "../../examples/bench_decode.rs"]
mod bench_decode;
#[path = "../../examples/bench_long.rs"]
mod bench_long;
#[path = "../../examples/bench_prefill.rs"]
mod bench_prefill;
#[path = "../../examples/device_info.rs"]
mod device_info;
#[path = "../../examples/dpo_train.rs"]
mod dpo_train;
#[path = "../../examples/embed.rs"]
mod embed;
#[path = "../../examples/eval_ppl/main.rs"]
mod eval_ppl;
#[path = "../../examples/full_train.rs"]
mod full_train;
#[path = "../../examples/generate.rs"]
mod generate;
#[path = "../../examples/imatrix.rs"]
mod imatrix;
#[path = "../../examples/long_context.rs"]
mod long_context;
#[path = "../../examples/lora_merge.rs"]
mod lora_merge;
#[path = "../../examples/lora_train.rs"]
mod lora_train;
#[path = "../../examples/quantize.rs"]
mod quantize;
#[path = "../../examples/serve/main.rs"]
mod serve;
#[path = "../../examples/steer_poc/main.rs"]
mod steer_poc;

use rustmlx::Result;

const HELP: &str = "\
rustmlx: bit-exact Apple silicon (Metal) LLM inference, fine-tuning, quantisation & steering CLI

usage:
  rustmlx <subcommand> [options]

subcommands:
  generate      (gen, run)       Generate text from a safetensors dir or .gguf (with optional --adapter)
  embed                          Compute bidirectional encoder embeddings (BERT, RoBERTa, ModernBERT, Jina, T5, Gemma)
  serve         (server)         Multi-slot OpenAI-compatible HTTP server (/v1/chat/completions, /v1/embeddings, SSE)
  lora-train    (lora_train)     Train a LoRA, QLoRA, DoRA, QDoRA, LoRA+, or IA3 adapter
  dpo-train     (dpo_train, dpo) Preference optimization (DPO, SimPO, ORPO) over LoRA / QLoRA / DoRA
  lora-merge    (lora_merge)     Merge a LoRA / DoRA / IA3 adapter into a dense safetensors checkpoint
  full-train    (full_train)     Full-parameter dense fine-tuning with f32 master weights
  imatrix                        Collect bit-exact calibration importance matrices for GGUF quantisation
  quantize                       Convert HF safetensors -> GGUF and quantise (Q4_K_M, Q5_K_M, Q3_K_M, ...)
  eval-ppl      (eval_ppl, ppl)  Chunked perplexity and KL-divergence evaluation (reference perplexity method)
  long-context  (long_context)   32k-128k+ benchmark, needle-in-a-haystack, exactness & profiler harness
  steer         (steer_poc)      Orthogonal Procrustes residual-stream steering (identity/cross-layer/cross-model)
  abliterate                     Contrastive refusal-direction probing & directional residual steering
  device-info   (device_info)    Print Metal GPU limits, working set, RAM, and buffer-pool cap
  bench-decode  (bench_decode)   Single-token decode throughput, kernel profile & reference logits hash
  bench-prefill (bench_prefill)  Prompt prefill throughput across sequence lengths
  bench-long    (bench_long)     Long-context prefill + decode benchmark

Run `rustmlx <subcommand> --help` or `rustmlx help <subcommand>` for full subcommand options.";

fn dispatch(cmd: &str, rest: Vec<String>) -> Result<()> {
    match cmd {
        "generate" | "gen" | "run" => generate::run_cli(rest),
        "embed" => embed::run_cli(rest),
        "serve" | "server" => serve::run_cli(rest),
        "lora-train" | "lora_train" | "lora" => lora_train::run_cli(rest),
        "dpo-train" | "dpo_train" | "dpo" => dpo_train::run_cli(rest),
        "lora-merge" | "lora_merge" | "merge" => lora_merge::run_cli(rest),
        "full-train" | "full_train" | "finetune" => full_train::run_cli(rest),
        "imatrix" => imatrix::run_cli(rest),
        "quantize" => {
            quantize::run_cli(rest);
            Ok(())
        }
        "eval-ppl" | "eval_ppl" | "ppl" | "perplexity" => eval_ppl::run_cli(rest),
        "long-context" | "long_context" => long_context::run_cli(rest),
        "steer" | "steer-poc" | "steer_poc" => steer_poc::run_cli(rest),
        "abliterate" => abliterate::run_cli(rest),
        "device-info" | "device_info" | "info" => device_info::run_cli(rest),
        "bench-decode" | "bench_decode" => bench_decode::run_cli(rest),
        "bench-prefill" | "bench_prefill" => bench_prefill::run_cli(rest),
        "bench-long" | "bench_long" => bench_long::run_cli(rest),
        other => {
            eprintln!("rustmlx: unknown subcommand {other:?}\n\n{HELP}");
            std::process::exit(2);
        }
    }
}

fn main() -> Result<()> {
    let mut it = std::env::args().skip(1);
    let Some(cmd) = it.next() else {
        eprintln!("{HELP}");
        std::process::exit(2);
    };
    let rest: Vec<String> = it.collect();
    match cmd.as_str() {
        "-h" | "--help" => {
            println!("{HELP}");
            Ok(())
        }
        "help" => match rest.first() {
            Some(sub) => dispatch(sub, vec!["--help".into()]),
            None => {
                println!("{HELP}");
                Ok(())
            }
        },
        "-V" | "--version" | "version" => {
            println!("rustmlx {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        sub => dispatch(sub, rest),
    }
}
