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
| Architectures | Llama, Llama 4 (`llama4` Scout / Maverick MoE, [contract](docs/FP_CONTRACT_LLAMA4.md)), Qwen2/2.5, DeepSeek-R1-Distill-Qwen (7B/14B), Qwen3 (dense); Qwen3-MoE and Qwen2-MoE (sparse MoE); Qwen3.5 hybrid linear attention (Gated DeltaNet + gated attention, dense safetensors/GGUF and `qwen35moe` MoE GGUF; [details](docs/LINEAR_ATTENTION.md)); Qwen4-35B-A3B (`qwen4exp` split/single GGUF: 4-stream hyper-connections, QSA lightning-indexer sparse attention, N-gram `per_layer_token_embd`, [contract](docs/FP_CONTRACT_QWEN4.md)) |
| MLX safetensors | dense f32/f16/bf16, MLX affine 4/8-bit |
| RoPE | split-half and partial; scaling `linear`, `dynamic` (NTK), `llama3` and `yarn` from `config.json` |
| GGUF | Single-file and multi-shard (`*-00001-of-0000N.gguf`); Llama, Llama 4 (`llama4`), Qwen2/3, DeepSeek-R1-Distill-Qwen, Qwen3-MoE and Qwen2-MoE, Qwen3.5 (`qwen35`), Qwen3.5-MoE (`qwen35moe`), and Qwen4 (`qwen4exp`), with `qwen2`/`qwen35`/`qwen4`/`deepseek-r1-qwen`/`llama3`/`llama4` pre-tokenizers; F32/F16/BF16, Q8_0, Q6_K, Q5_K, Q4_K, Q3_K, Q2_K, Q5_0/1, Q4_0/1, IQ4_NL, IQ4_XS; unsupported architectures and quant types are refused early by name. A quantiser writes Q8_0/Q4_K/Q6_K/Q4_K_M byte-identical to `llama-quantize` |
| Generation | greedy and seeded sampling (temperature, top-k, top-p), identical on GPU and CPU |
| Long context | KV cache in bf16 for f32 (GGUF) models by default (f32 opt-in); opt-in modes, each its own exact model: sliding-window KV cache with attention sinks, 8-bit KV cache, chunked prefill ([inference.md](docs/inference.md#long-context)) |
| Training | LoRA/QLoRA on frozen dense or quantised weights (including hybrid Gated DeltaNet and packed MoE experts), batching, gradient accumulation, PEFT/Unsloth adapter files; full dense fine-tuning and crash-safe safetensors export (`DeepSeek-R1-Distill-Qwen 7B/14B`, `Llama`, `Qwen2/2.5/3`, dense `Qwen3.5`) |
| Steering | Frozen orthogonal Procrustes residual-stream steering (dense or factored, opt-in hook, zero cost when `steer: None`; [contract](docs/FP_CONTRACT_STEER.md), [results](docs/STEER_RESULTS.md)) |

## Residual-stream steering

Fit an orthogonal Procrustes map between two layers or two frozen models (no weight updates, bit-exact GPU == CPU, sub-millisecond GPU overhead), save it as safetensors, and inject mapped donor residuals into a recipient's post-block residual stream (available via `examples/steer_poc` and the `LlamaModel::steer` Rust API; not a flag on `generate`):

```sh
# Pick layers at ~85-90% depth (e.g. 20/22 for 24L, 30/32 for 36L, 42/44 for 48L).
# 1. Identity ceiling at one layer (same model, R = I)
cargo run --release -p rustmlx --example steer_poc -- --mode identity --model <model> --layer 32

# 2. Cross-layer alignment (same model, different depths; add --verify-cpu for GPU == CPU check)
cargo run --release -p rustmlx --example steer_poc -- --mode cross-layer --model <model> --donor-layer 30 --recip-layer 32 --verify-cpu

# 3. Cross-model alignment (different widths/quantisations, sequential load; --calib for 1,000+ prompts)
cargo run --release -p rustmlx --example steer_poc -- --mode cross-model --donor <donor> --recip <recip> --donor-layer 32 --recip-layer 32 --calib prompts.txt --save-map map.safetensors
```

```rust
use rustmlx::steer::{PositionTarget, ProcrustesConfig, ProcrustesMap, ResidualSteer, ScaleMode, SteerOp};

// Collect post-block residuals at the last prompt token via `model.hidden_states_at(&ids, &[layer])?`
// and stack into `x_calib [N, D_in]` / `y_calib [N, D_out]`. Use `ScaleMode::NormRatio` across
// layers or models whose residual norms differ (ProcrustesConfig::default() uses ScaleMode::None).
let cfg = ProcrustesConfig { scale: ScaleMode::NormRatio, ..Default::default() };
let (map, _fit) = ProcrustesMap::fit_arrays(&x_calib, &y_calib, &cfg)?;
map.save("map.safetensors")?; // reload later with ProcrustesMap::load("map.safetensors", Device::Gpu)?

let target = map.apply(&x_donor)?;
recip.steer = Some(ResidualSteer::new(
    recip_layer,
    PositionTarget::Absolute(ids.len() - 1),
    SteerOp::BlendTarget { target, alpha: 0.75 },
)?);
let logits = recip.forward(&ids, &mut recip.new_cache(), true)?;
recip.steer = None; // zero extra graph nodes, dispatches, or fusion splits when None
```

**What to expect (24 held-out factual swap prompts, controls at 0%):**
- **Same-family dense → dense** (`Qwen3-VL-4B → 8B`): moves the preferred answer from median rank ~195 into the **top 5** (rank 4) and makes it the top-1 choice **29%** of the time at ~1,800 calibration prompts (up from **4%** at 160 prompts); random and mismatched controls stay at 0%.
- **Cross-architecture (MoE → dense)** (`30B-A3B → 4B/8B`): moves the preferred answer into the **top 30** (rank ~27) and wins top-1 on **8%–13%** of prompts; gains are smaller than same-family runs because the models are built differently (keep and add prompts, or switch to LoRA directly on the target model).
- **Same-model identity ceiling** (`30B-A3B @ L44`): the preferred answer wins on **22 of 24** prompts (91.7%).
- **Calibration size matters**: start small with the built-in 160 stems to verify setup, then expand past ~1,000 prompts for $D = 2560\text{--}4096$ so held-out captured variance clears `>= 0.80` (saved maps are reusable either way).

**When to use it:**
- A donor's late-layer residual (~83%–92% depth) carries stronger next-token signal than the recipient (e.g. larger model, different quantisation, or a checkpoint that knows a fact).
- You can calibrate on enough diverse prompts/tokens for held-out captured variance to clear `>= 0.80` (hundreds to ~1,000+ examples at $D = 2560\text{--}4096$; the 160-prompt starter file is enough for $D = 1024$ but under-covers larger widths).
- You only need intervention at one layer and one position (or a small range) and want zero overhead when off.
- For cross-family / cross-vocab pairs, directional rank improvement (without reliable argmax flips) is sufficient.

**When not to use it:**
- Peak single-model decode throughput is the only goal (`steer: None` is zero-cost, while active steering splits one residual-add + RMSNorm fusion boundary at prefill).
- Calibration cannot clear `>= 0.80` held-out captured variance (maps move target rank without reliable top-1 flips).
- The intervention must survive weight updates or act across multi-layer circuits (v1 is a single frozen linear hook).

## Guides

- [Inference](docs/inference.md): loading models, generation, flags, memory, troubleshooting
- [Quantising models](docs/quantize-guide.md): GGUF Q4_K_M/Q6_K/Q8_0 from GGUF or Hugging Face directories, imatrix
- [LoRA / QLoRA](docs/lora.md): training and loading adapters, choosing r and alpha
- [Unsloth and PEFT adapters](docs/unsloth.md): moving adapters between rustmlx and PEFT/Unsloth
- [Mixture of experts](docs/moe.md): MoE models, memory, LoRA / QLoRA (attention + opt-in packed experts, [contract](docs/FP_CONTRACT_MOE_LORA.md))
- [Residual-stream steering](docs/STEER_RESULTS.md): Procrustes alignment PoC results, scaling curves, latency, and [contract](docs/FP_CONTRACT_STEER.md)
- [Output quality vs llama.cpp](docs/EVAL.md): perplexity and KL divergence, measured with llama-perplexity's own method
- [The bit-exact contract](docs/contract.md): what "identical bits" means and how it is enforced
- [Developing rustmlx](docs/developing.md): crate layout, engineering rules, checks

The full specification is [docs/FP_CONTRACT.md](docs/FP_CONTRACT.md). Plans and measurements are in
[docs/ROADMAP.md](docs/ROADMAP.md) and [docs/PLAN_NEXT.md](docs/PLAN_NEXT.md).
