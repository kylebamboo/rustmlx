# rustmlx

A pure-Rust, zero-dependency ML runtime for Apple silicon (Metal) with a **bit-exact** contract.
Every GPU kernel equals a pure-Rust CPU reference bit for bit, so inference and training give
identical results on GPU and CPU and on every run. It runs Llama and Qwen models (dense and MoE)
from MLX safetensors or GGUF files, generates text, and fine-tunes LoRA/QLoRA adapters.

## Install and run

Needs Apple silicon (developed on an M3 Ultra) and a recent Rust toolchain. There are no other
dependencies.

```sh
git clone https://github.com/theofficejackpot/rustmlx.git && cd rustmlx
cargo run --release -p rustmlx --example generate -- <model-dir-or.gguf> "What is the capital of France?"
```

```rust
use rustmlx::{nn::LlamaModel, tokenizer::Tokenizer, Device};
let dir = std::path::Path::new("path/to/model-dir");           // config.json, tokenizer.json, *.safetensors
let tok = Tokenizer::from_file(dir.join("tokenizer.json"))?;
let model = LlamaModel::load(dir, Device::Gpu)?;                // Device::Cpu gives the same bits
let ids = tok.encode("<|im_start|>user\nHi!<|im_end|>\n<|im_start|>assistant\n", false)?;
let out = model.generate_greedy(&ids, 32, &[], |_| {})?;
println!("{}", tok.decode(&out, true)?);
// a GGUF file instead: let g = rustmlx::gguf::Gguf::open(path, Device::Gpu)?;
//                      let (tok, model) = (Tokenizer::from_gguf(&g)?, g.load_model()?);
```

## Supported

| | |
|---|---|
| Architectures | Llama, Qwen2, Qwen3 (dense); Qwen3-MoE and Qwen2-MoE (frozen experts); Qwen3.5 hybrid linear attention (Gated DeltaNet + gated attention, dense; [details](docs/LINEAR_ATTENTION.md)) |
| MLX safetensors | dense f32/f16/bf16, MLX affine 4/8-bit |
| RoPE | split-half and partial; scaling `linear`, `dynamic` (NTK), `llama3` and `yarn` from `config.json` |
| GGUF | Llama, Qwen2/3, Qwen3-MoE and Qwen2-MoE (block-quantised experts), Qwen3.5 (`qwen35`); F32/F16/BF16, Q8_0, Q6_K, Q5_K, Q4_K, Q3_K, Q2_K, Q5_0/1, Q4_0/1, IQ4_NL, IQ4_XS (standard `_K_M`/`_K_S`/legacy files); other types are refused with a clear error. A quantiser writes Q8_0/Q4_K/Q6_K/Q4_K_M byte-identical to `llama-quantize` |
| Generation | greedy and seeded sampling (temperature, top-k, top-p), identical on GPU and CPU |
| Long context | sliding-window KV cache with attention sinks, 8-bit KV cache, chunked prefill: opt-in modes, each its own exact model ([inference.md](docs/inference.md#long-context)) |
| Training | LoRA/QLoRA on frozen dense or quantised weights, batching, gradient accumulation; PEFT/Unsloth adapter files |

## Guides

- [Inference](docs/inference.md): loading models, generation, flags, memory, troubleshooting
- [Quantising models](docs/quantize-guide.md): GGUF Q4_K_M/Q6_K/Q8_0 from GGUF or Hugging Face directories, imatrix
- [LoRA / QLoRA](docs/lora.md): training and loading adapters, choosing r and alpha
- [Unsloth and PEFT adapters](docs/unsloth.md): moving adapters between rustmlx and PEFT/Unsloth
- [Mixture of experts](docs/moe.md): MoE models, memory, attention-only LoRA
- [Output quality vs llama.cpp](docs/EVAL.md): perplexity and KL divergence, measured with llama-perplexity's own method
- [The bit-exact contract](docs/contract.md): what "identical bits" means and how it is enforced
- [Developing rustmlx](docs/developing.md): crate layout, engineering rules, checks

The full specification is [docs/FP_CONTRACT.md](docs/FP_CONTRACT.md). Plans and measurements are in
[docs/ROADMAP.md](docs/ROADMAP.md) and [docs/PLAN_NEXT.md](docs/PLAN_NEXT.md).
