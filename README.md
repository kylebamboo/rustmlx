# rustmlx

A pure-Rust, zero-dependency ML runtime for Apple silicon (Metal) with a **bit-exact** contract:
every GPU kernel equals a pure-Rust CPU reference bit for bit across inference, calibration, and
training. Loads Llama (incl. Llama 4), Mistral, DeepSeek-R1-Distill-Qwen, Qwen (dense, hybrid
linear-attention, sparse MoE, Qwen4), Gemma 4, Muse-Glimmer, and Inkling 2 from HF / MLX safetensors
or single/multi-shard GGUF files; runs 128k+ inference; trains **LoRA, QLoRA, LoRA+, DoRA, QDoRA,
IA³, DPO / SimPO / ORPO preference adapters, and full-parameter checkpoints**; collects `imatrix`
stats; exports HF safetensors or `llama-quantize`-exact GGUFs; evaluates perplexity/KLD; and runs
orthogonal Procrustes residual-stream steering.

## Size

`rustmlx` is a single 4.9 MB binary (zero third-party crates).
It includes inference, HF → GGUF conversion + quantize, `imatrix`, and full LoRA / QLoRA / DoRA / DPO training + merge.

For comparison on the same machine:
- `llama.cpp` native runtime ≈ 36 MB (plus OpenSSL)
- A Python stack that can do the same conversion + PEFT/TRL fine-tuning ≈ 3–6+ GB

The difference comes from purpose-built pure-Rust components, runtime Metal shader compilation (instead of pre-baked `.metallib` permutations), and a single shared engine for inference and training.

## Install and quick start

Requires Apple silicon (macOS + Metal) and stable Rust. Zero external crates.

```sh
git clone https://github.com/kylebamboo/rustmlx.git && cd rustmlx
cargo install --path crates/rustmlx   # or: cargo build --release (-> ./target/release/rustmlx)
rustmlx device-info                   # verify GPU working set & FP contract
```

*(Every `rustmlx <cmd>` also runs as `cargo run --release -p rustmlx -- <cmd> ...` or `--example <cmd_snake> -- ...`.)*

### Most common commands

```sh
# 1. Chat / text generation (any HF / MLX safetensors dir, .gguf, or *-00001-of-0000N.gguf)
rustmlx generate model.gguf "What is the capital of France?"

# 2. QLoRA fine-tune (quantised GGUF or MLX 4/8-bit model) with cosine LR warmup + chat test
rustmlx lora-train --rank 16 --alpha 32 --lr 2e-4 --lr-schedule cosine --warmup-steps 10 \
  --steps 100 --data train.jsonl --out adapter model.gguf
rustmlx generate --adapter adapter model.gguf "Hello!"

# 3. Ordinary LoRA (dense bf16 safetensors) + merge into a standalone Hugging Face checkpoint
rustmlx lora-train --rank 16 --alpha 32 --lr 2e-4 --lr-schedule cosine --warmup-steps 10 \
  --steps 100 --data train.jsonl --out adapter --save-merged merged bf16-model-dir

# 4. End-to-end deploy: merge adapter -> collect importance matrix -> quantise to Q4_K_M GGUF
rustmlx lora-merge --base bf16-model-dir --adapter adapter --out merged
rustmlx imatrix -f calib.txt -o imatrix.gguf merged
rustmlx quantize --type q4_k_m --imatrix imatrix.gguf --input merged --output merged-q4_k_m.gguf
```

### Inference quick start (Rust)

```rust
use rustmlx::{nn::LlamaModel, tokenizer::Tokenizer, Device};

let dir = std::path::Path::new("path/to/model-dir"); // config.json, tokenizer.json, *.safetensors
let tok = Tokenizer::from_file(dir.join("tokenizer.json"))?;
let model = LlamaModel::load(dir, Device::Gpu)?;     // Device::Cpu gives the exact same bits
let ids = tok.encode("<|im_start|>user\nHi!<|im_end|>\n<|im_start|>assistant\n", false)?;
let out = model.generate_greedy(&ids, 64, &[], |_| {})?;
println!("{}", tok.decode(&out, true)?);
// Or GGUF: let g = rustmlx::gguf::Gguf::open("model.gguf", Device::Gpu)?;
//          let (tok, model) = (Tokenizer::from_gguf(&g)?, g.load_model()?);
```

### Fine-tuning quick start

Training data (`--data train.jsonl`) is one `{"prompt": "...", "response": "..."}` JSON line per example (auto-wrapped in the model's chat template, training on assistant response tokens; omit `--data` for a 3-pair smoke run):

```sh
# QLoRA with gradient accumulation, dropout & cosine decay (add --targets attn+experts on MoE)
rustmlx lora-train --rank 16 --alpha 32 --lr 2e-4 --lr-schedule cosine --warmup-steps 10 \
  --min-lr 2e-5 --dropout 0.05 --batch 1 --accum 8 --steps 100 --data train.jsonl --out adapter model.gguf

# Full-parameter dense fine-tuning (bf16/f16/f32 safetensors, f32 master weights)
rustmlx full-train --lr 1e-5 --lr-schedule cosine --warmup-steps 5 --weight-decay 0.01 \
  --freeze-embed --batch 1 --accum 8 --steps 50 --data train.jsonl --out ft-model bf16-model-dir
```

---

## Supported architectures & formats

**Fail-closed architecture contract:** `rustmlx` supports only the contracted architectures below — covering both ordinary and looped (`inkling2_loop`) stacks under the same Tier T2 (`GPU == CPU` 0-ULP) contract. Contracted GGUF `general.architecture` tags: `qwen2`, `qwen3`, `qwen2moe`, `qwen3moe`, `qwen35`, `qwen35moe`, `qwen4exp`, `gemma4`, `muse-glimmer`, `inkling2`, `inkling2_loop`, `llama`, `llama4`. **Any other GGUF architecture is refused upfront with a clear `unsupported GGUF architecture "<arch>" (supported: ...)` error.**

| Capability | Supported |
|---|---|
| **Dense architectures** | Qwen2 / Qwen2.5, Qwen3 (incl. `Qwen3-VL` text), DeepSeek-R1-Distill-Qwen (7B / 14B), Gemma 4 31B (`gemma4` GGUF + QLoRA), Muse-Glimmer-30B (`muse-glimmer` GGUF + QLoRA incl. `attn_gate`, [contract](docs/FP_CONTRACT_MUSE_GLIMMER.md)), Llama / Llama 3, Mistral |
| **Hybrid linear attention** | Qwen3.5 / 3.6 / 3.8 & Qwen3.5-MoE (`GatedDeltaNet` + gated partial-RoPE attention + zero-centred RMSNorm; safetensors & GGUF; [details](docs/LINEAR_ATTENTION.md)) |
| **Sparse & looped MoE** | Qwen2-MoE, Qwen3-MoE, Qwen3.5/3.6-MoE (`qwen3_5_moe` / `qwen35moe`), Qwen4-35B-A3B & Qwen3.8-Flash-Next (`qwen4exp` GGUF + QLoRA: 4-stream HC, QSA indexer, N-gram PLE, [contract](docs/FP_CONTRACT_QWEN4.md)), Gemma 4 26B-A4B (`gemma4` GGUF + `attn+mlp` QLoRA: 5:1 SWA/`k_eq_v`, parallel Dense + 128E GeGLU MoE, [contract](docs/FP_CONTRACT_GEMMA4.md)), Inkling 2 Mini (`inkling2` / `inkling2_loop` GGUF + looped QLoRA: 24L -> 48-slot looped MoE, [contract](docs/FP_CONTRACT_INKLING2.md)), Llama 4 Scout / Maverick (`llama4` GGUF + QLoRA: iRoPE + NoPE, sigmoid routing, [contract](docs/FP_CONTRACT_LLAMA4.md)) |
| **Safetensors & tokenizers** | Dense `f32`/`f16`/`bf16` (single, HF-indexed, or `mlx-lm` shards); MoE in HF 2-D (`experts.{0..E}.*`), v5 fused 3-D (`experts.gate_up_proj`), and `mlx-lm` 3-D (`switch_mlp.*`); MLX affine 4/8-bit (`group_size` 32/64/128); byte-level BPE `tokenizer.json` with zero-crate Unicode 16.0 NFC |
| **GGUF layouts & quants** | Single and multi-shard (`*-00001-of-0000N.gguf`); tokenizers `gpt2` (`llama-bpe`/`llama3`, `llama4`, `inkling2`, `qwen2`, `qwen35`, `qwen4`, `deepseek-r1-qwen`) & `gemma4` (SPM-BPE + `<0xXX>`); types `F32`, `F16`, `BF16`, `Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `Q3_K`, `Q2_K`, `Q5_0`, `Q5_1`, `Q4_0`, `Q4_1`, `IQ4_NL`, `IQ4_XS` (`NVFP4`/`MXFP4` refused) |
| **RoPE, precision & long context** | Split-half & partial RoPE; `default`, `linear`, `dynamic`, `llama3`, `yarn` scaling; default `bf16` KV (`f32`/`f16` opt-in), `q8` (and exp. `q4`) KV, sliding-window + sinks, chunked prefill with resident scratch, Flash attention, opt-in `--f32-residual`, and opt-in `--matmul split-k` |
| **Training, `imatrix` & export** | Ordinary LoRA (`bf16`/`f16`/`f32`), QLoRA (MLX 4/8-bit & GGUF), **LoRA+** (`--loraplus-lr-ratio`), **DoRA & QDoRA** (`--dora`, `lora_magnitude_vector`), **IA³** (`--ia3`, `ia3_l`), **DPO / SimPO / ORPO** (`rustmlx dpo-train`), MoE `attn` / `experts` / `shared-expert` (`3-D switch_mlp` or `2-D PEFT`), 128-row checkpointed cross-entropy, warmup + cosine/linear LR, Philox dropout, `modules_to_save`, `lora-merge`, `full-train`, native `imatrix`, and `llama-quantize`-identical GGUF export (`Q8_0`, `Q6_K`, `Q5_K_M`/`S`, `Q4_K_M`, `Q3_K_M`/`S`, `Q5_1`, `Q5_0`, `Q4_0`, `BF16`, `F16`, `F32`) |
| **Steering** | Frozen orthogonal Procrustes residual-stream steering (`identity`, `cross-layer`, `cross-model`; dense or QR-factored, zero overhead when `steer: None`; [contract](docs/FP_CONTRACT_STEER.md), [results](docs/STEER_RESULTS.md)) |

---

## Which tool & parameter combination should I choose?

| Goal / Scenario | Recommended Tool & Flags | Why this combination works best |
|---|---|---|
| **Fast, deterministic chat / QA** | `rustmlx generate <model> "<prompt>" 256` | Defaults (`--temp 0`, `--attn exact`, `bf16` KV) give greedy, reproducible decoding with `bf16` KV RAM savings. |
| **Natural, reproducible creative writing or reasoning** | `rustmlx generate --temp 0.7 --top-p 0.9 --top-k 40 --seed 42 <model> "<prompt>" 512` | Temperature (`0.6` R1/Qwen3 thinking, `0.7–0.9` chat) + top-k/nucleus; Philox RNG matches bit-for-bit on GPU & CPU. |
| **32k–128k long context (full document recall)** | `rustmlx generate --attn flash --kv-quant q8 --prefill-chunk 2048 <model> "<prompt>" 256` | `--attn flash` avoids `O(T^2)` score buffers, `--kv-quant q8` halves KV RAM (`< 0.01` KLD), and `--prefill-chunk` bounds peak RAM. |
| **Unbounded chat / tight RAM budget** | `rustmlx generate --attn flash --kv-window 4096 --kv-sinks 4 --prefill-chunk 512 <model> "<prompt>" 1024` | Caps KV RAM to `sinks + window` tokens while keeping 4 sink tokens anchored after ring wrap-around. |
| **Extra precision on `BF16`/`F16` GGUF hybrids or small-batch dense prefill** | `rustmlx generate --f32-residual --matmul split-k <bf16-or-f16.gguf> "<prompt>" 256` | `--f32-residual` keeps residual accumulation in `f32` while weights stay 16-bit; `--matmul split-k` speeds tall-`K` dense matmuls (`M <= 64`). |
| **Fine-tuning to merge, ship to HF/GGUF, or compare to PEFT/Unsloth** | **Ordinary LoRA** on `bf16` safetensors:<br>`rustmlx lora-train --rank 16 --alpha 32 --lr 2e-4 --lr-schedule cosine --warmup-steps 10 --steps 100 --data train.jsonl --out ad --save-merged merged <bf16-dir>` | Exact `bf16` weights + cosine decay; merges into a standalone `bf16` HF checkpoint with 24-token greedy parity and full decode speed. |
| **Fine-tuning large models (14B–109B) on one Mac** | **QLoRA / QDoRA / LoRA+** on GGUF:<br>`rustmlx lora-train --dora --loraplus-lr-ratio 8 --rank 16 --alpha 32 --lr 2e-4 --lr-schedule cosine --warmup-steps 15 --batch 1 --accum 8 --data train.jsonl --out ad <model.gguf>` | 4–8 bit base (`3x–4x` less RAM) with direct packed-weight backward, `--batch 1 --accum 8`, and 128-row chunked CE. |
| **Fine-tuning MoE models (Qwen2/3/3.5-MoE, Qwen4, Gemma 4, Inkling 2, Llama 4)** | Smallest: `--targets attn` *(default)*<br>Shared FFN: `--targets attn+shared-expert`<br>Full MoE: `--targets attn+experts` *(add `--peft-experts` for HF PEFT)* | `attn` keeps adapters `~20–50 MiB`; `attn+shared-expert` adapts the always-on shared FFN; `attn+experts` adapts all `E` routed FFNs. |
| **Preference alignment (DPO / ORPO / SimPO)** | `rustmlx dpo-train --loss dpo --beta 0.1 --init-adapter sft-ad --lr 5e-5 --steps 100 --data prefs.jsonl --out dpo-ad <model>` | Aligns chosen vs rejected pairs on one model in RAM (`DetachedRefGuard` for DPO, or reference-free `orpo` / `simpo`). |
| **High-rank LoRA (`r >= 32`) or heavy vocab/style shift** | `rustmlx lora-train --rank 32 --alpha 64 --rslora --train-norms --train-lm-head ...` | `--rslora` (`alpha / sqrt(r)`) stabilises high rank; `--train-norms` and `--train-lm-head` adapt output calibration in `f32`. |
| **Maximum plasticity on 0.5B–8B dense models** | `rustmlx full-train --lr 1e-5 --lr-schedule cosine --warmup-steps 5 --weight-decay 0.01 --batch 1 --accum 8 --freeze-embed --data train.jsonl --out ft-dir <bf16-dir>` | Updates all decoder matrices via `f32` masters (`~32 B/param`); `--freeze-embed` saves `10–25+ GiB` on 152k–248k vocabs. |
| **Shipping a fine-tuned model as a sharp 3–5 bit GGUF** | `rustmlx imatrix -f calib.txt -o imatrix.gguf merged`<br>`rustmlx quantize --type q4_k_m --imatrix imatrix.gguf --input merged --output model-q4km.gguf` | Native `imatrix` tracks `Σx²` (incl. 3-D MoE expert counts); pick `q3_k_m` for tight RAM, `q4_k_m` default, `q5_k_m`/`q6_k` for coding/math. |
| **Steering a smaller model with a stronger donor (zero steps)** | `rustmlx steer --mode cross-model --donor <big> --recip <small> --donor-layer 32 --recip-layer 28 --calib prompts.txt --save-map map.safetensors` | Fits an orthogonal Procrustes map (`ScaleMode::NormRatio`, centered, `det = +1`) on `~1,000+` prompts (`+0.1 ms` latency). |

---

## 1. Inference & long-context parameters

### 1.1 `rustmlx generate` CLI reference

```sh
rustmlx generate [FLAGS] [--] <model-dir-or.gguf> <prompt> [max-tokens]
```

*(Valued flags accept `--flag VALUE` or `--flag=VALUE`. Pass `--` before `<model-dir-or.gguf>` if an argument starts with `-`.)*

| Parameter | Default | Accepted Values | Rust API Equivalent | Guidance |
|---|---|---|---|---|
| `<model-dir-or.gguf>` | *(required)* | Safetensors dir or `.gguf` (`*-00001-of-0000N.gguf`) | `LlamaModel::load` / `Gguf::open` | `.gguf` (`Q4_K_M`/`Q5_K_M`/`Q6_K`) or MLX 4-bit for lowest RAM & highest `tok/s`; `bf16` dir for HF parity or `lora-merge`. |
| `<prompt>` | *(required)* | UTF-8 string | `Tokenizer::encode` | Auto-wrapped in chat template (ChatML, Llama 3/4, DeepSeek-R1, Muse ATEM, Gemma 4, Inkling 2) unless `--raw`. |
| `[max-tokens]` | `64` | `usize >= 0` | `max_new` in `generate_*` | Max new tokens; validates `prompt_len + max_tokens` against 90% of Metal working set upfront. |
| `--temperature`, `--temp` | `0.0` | Finite `f32 >= 0.0` | `SamplingParams.temperature` | `0.0` = greedy argmax; `0.6` for thinking models (R1/Qwen3), `0.7` for chat, `0.8–1.0` for creative writing. |
| `--top-k` | `0` (off) | `usize >= 0` | `SamplingParams.top_k` | Active when `1 <= K < vocab_size` and `--temp > 0`; `20–50` trims low-prob tails. |
| `--top-p` | `1.0` (off) | `f32` in `[0.0, 1.0]` | `SamplingParams.top_p` | Nucleus sampling (`< 1.0` with `--temp > 0`); `--temp 0.7 --top-p 0.9` works well across code and prose. |
| `--seed` | `0` | `u64` | `random::Key::new(seed)` | Philox PRNG seed (folded per token) for repeatable sampled answers across GPU and CPU. |
| `--raw` | Off | Flag | Skip chat template | Raw completion, pre-formatted transcripts, FIM code completion, or non-instruct base models. |
| `--add-special` | Off | Flag *(requires `--raw`)* | `tok.encode(prompt, true)` | Prepends configured BOS in `--raw` mode (refused without `--raw` to prevent double-BOS). |
| `--adapter` | `None` | Path to adapter dir | `LoraAdapter::load_into` | Hot-attaches a `rustmlx`, PEFT, or Unsloth LoRA/DoRA/IA³ adapter for training checks or temporary use. |
| `--attn` | `exact` | `exact`, `flash` | `model.attn_impl` (`AttnImpl`) | `exact` for `<= 4k` prompts; `flash` at `4k–128k+` to avoid `O(T^2)` score buffers (refuses `--kv-window` + `--kv-quant`, and `q4`). |
| `--matmul` | `exact` | `exact`, `split-k` | `model.matmul_impl` (`MatmulImpl`) | Dense matmul schedule ([contract](docs/FP_CONTRACT_DENSE_SPLIT_K.md)); try `split-k` (`GPU == CPU` 0-ULP) when `M <= 64` and `K >= 1024`. |
| `--f32-residual` | Off | Flag *(GGUF only)* | `GgufLoadOptions { f32_residual: true }` | Keeps residual stream & norms in `f32` on `F16`/`BF16` `.gguf` files while weights stay 16-bit ([contract](docs/FP_CONTRACT_GGUF_F32_RESIDUAL.md)). |
| `--kv-dtype` | `default` | `default`, `bf16`, `f16`, `f32` | `KvCacheConfig.store_dtype` | `default` uses `bf16` KV on `f32` GGUFs (50% less KV RAM, faster decode) and activation dtype on safetensors; `f32` for strict `f32` KV. |
| `--kv-quant` | `none` | `none`, `q8` *(exp. `q4`)* | `KvCacheConfig.quant` (`KvQuant`) | Group-64 affine KV quantisation; pair `q8` with `--attn flash` at `16k–128k` (`< 0.01` KLD; refused on per-layer SWA / QSA). |
| `--kv-window` | `None` (full) | `usize >= 1` | `KvCacheConfig.window` | Sliding-window ring KV (`O(window)` RAM); pair `2048–8192` with `--kv-sinks 4` (refused on per-layer SWA / QSA). |
| `--kv-sinks` | `0` | `usize >= 0` *(needs `--kv-window`)* | `KvCacheConfig.sinks` | Anchors first `S` prompt tokens before the ring (`--kv-sinks 4` prevents perplexity collapse after wrap-around). |
| `--prefill-chunk` | `None` (`512` windowed) | `usize >= 1` | `KvCacheConfig.prefill_chunk` | Splits long prompts into `N`-token chunks (atomic rollback on error); use `1024–2048` on `8k–128k` (`512` under tight RAM). |
| `--cpu` | Off (`Gpu`) | Flag | `Device::Cpu` | Pure-Rust CPU reference (`GPU == CPU` bit-for-bit) for small-model verification and debugging. |
| `RX_STATS=1` *(env)* | Unset | Any value | `model.kv_estimate` + `fusion_cache_stats()` | Prints KV & scratch memory estimates (`bytes/tok`, `peak_bytes`) and Metal fusion cache hit rates. |

#### Inference CLI examples

```sh
# 1. Sampled chat generation with a LoRA adapter
rustmlx generate --adapter ./my-adapter --temp 0.7 --top-p 0.9 --top-k 40 --seed 7 \
  ./Qwen3-8B-Q4_K_M.gguf "Explain Rust ownership with a 10-line example." 256

# 2. Long-context (64k-128k) document QA with Flash attention, 8-bit KV cache, and chunked prefill
RX_STATS=1 rustmlx generate --attn flash --kv-quant q8 --prefill-chunk 2048 \
  ./Qwen3-8B-Q4_K_M.gguf "$(cat long_doc.txt)" 256

# 3. High-precision F32 residual stream on a BF16 Qwen3.5 GGUF with bounded sliding-window memory
rustmlx generate --f32-residual --attn flash --kv-window 4096 --kv-sinks 4 --prefill-chunk 512 \
  ./Qwen3.5-9B-BF16.gguf "Summarise the action items:" 512
```

#### Inference & KV cache in Rust (`SamplingParams`, `KvCacheConfig`, `AttnImpl`, `MatmulImpl`)

```rust
use rustmlx::kvcache::{check_memory, KvCacheConfig, KvQuant, KvUse};
use rustmlx::random::{Key, SamplingParams};
use rustmlx::{nn::LlamaModel, AttnImpl, Device, MatmulImpl};

let mut model = LlamaModel::load("path/to/model", Device::Gpu)?;
model.attn_impl = AttnImpl::Flash;
model.matmul_impl = MatmulImpl::Exact; // or MatmulImpl::SplitK for small-M tall-K dense layers

let kv_cfg = KvCacheConfig {
    window: None,                   // or Some(4096) with sinks: 4
    sinks: 0,
    quant: Some(KvQuant::Q8),       // 8-bit group-64 KV cache
    store_dtype: None,              // None => BF16 on F32 models, else activation dtype
    prefill_chunk: Some(2048),      // chunked prefill runs automatically inside forward/generate
};
let est = model.kv_estimate(prompt_ids.len(), prompt_ids.len() + 256, &kv_cfg, KvUse::PromptThenDecode);
check_memory(0, &est)?;             // refuses upfront if peak exceeds 90% of Metal working set

let mut cache = model.new_cache_with(kv_cfg)?;
let sampling = SamplingParams { temperature: 0.7, top_k: 40, top_p: 0.9 };
let out = model.generate_sampled_in(&mut cache, &prompt_ids, 256, &eos_ids, &sampling, Key::new(42), |_| {})?;
```

### 1.2 `rustmlx long-context` harness parameters

`rustmlx long-context` (`examples/long_context.rs`) stress-tests, profiles, and verifies long-context modes up to `128k+`:

```sh
rustmlx long-context bench ./Qwen3-8B-Q4_K_M.gguf 131072 32 --yarn 4 --attn flash --quant q8 --chunk 2048
rustmlx long-context needle ./Qwen3-8B-Q4_K_M.gguf haystack.txt 65536 --depth 0.1 --yarn 2 --attn flash --chunk 2048
```

- **Subcommands:** `bench <model> <context> [steps=32]`, `needle <model> <haystack.txt> <tokens>`, `exact <model> <text.txt> <tokens> [steps=3]` (verifies cached decode == fresh prefill and `GPU == CPU`), `profile <model> <context> <chunk> [samples=8]`.
- **Mode flags:** `--window N`, `--sinks S`, `--chunk N`, `--quant q8|q4`, `--attn exact|flash`, `--yarn F` (YaRN RoPE factor `F`, e.g. `4` for `32k -> 128k`), `--yarn-orig N` (default `32768`), `--depth F` (`0.0..=1.0`, `needle`), `--save-prompt FILE` + `--prompt-only`, `--no-cpu`.

---

## 2. Fine-tuning, PEFT adapters & preference optimization

`rustmlx::lora` and `rustmlx::dpo` run every post-training method on one Tier T2 (`GPU == CPU` 0-ULP) `f32` engine across dense (`bf16`/`f16`/`f32`), MLX 4/8-bit, and GGUF models — supporting **both ordinary and looped (`inkling2_loop`) architectures** under the same contract, with 128-row checkpointed cross-entropy and zero persistent dequant caches ([FP_CONTRACT_DORA.md](docs/FP_CONTRACT_DORA.md), [FP_CONTRACT_DPO.md](docs/FP_CONTRACT_DPO.md), [guide](docs/lora.md)).

### Working fine-tuning -> merge workflow & guarantees

1. **Train QLoRA / DoRA / LoRA+ on GGUF** (or ordinary LoRA on `bf16` safetensors, or IA³) via `rustmlx lora-train` (`--dora`, `--loraplus-lr-ratio 8..16`).
2. **Preference-align with DPO / ORPO / SimPO** via `rustmlx dpo-train` (`--loss dpo|orpo|simpo`, optional `--init-adapter` warm-start, zero duplicate base RAM).
3. **Preview with `--adapter` during training:** `rustmlx generate --adapter ./ad model.gguf "Prompt"`.
4. **Merge into `bf16` (or the native dense `f16`/`f32` dtype)** for production serving or `imatrix` + `quantize` GGUF export: `rustmlx lora-merge --base <bf16-dir> --adapter ./ad --out ./merged`.
   - **Performance note:** after merge, decode speed matches a normal unadapted model (`0` extra dispatches); the `--adapter` path adds per-layer adapter dispatches and is intended only for training checks or temporary hot-swapping.
   - **Exactness guarantee:** **24-token greedy parity after merge** is guaranteed by the FP contract — a concrete, reproducible check (`diff` between `rustmlx generate --adapter ./ad <base> "<prompt>" 24` and `rustmlx generate ./merged "<prompt>" 24`).

### 2.1 Post-training catalog & how to execute each in `rustmlx`

| Offering | Base Weights & PEFT Interop | Exact `rustmlx` Execution Command |
|---|---|---|
| **Ordinary LoRA** | Dense `bf16`/`f16`/`f32` safetensors (`peft_type = "LORA"`) | `rustmlx lora-train --rank 16 --alpha 32 --lr 2e-4 --lr-schedule cosine --warmup-steps 10 --steps 100 --data train.jsonl --out ad --save-merged merged <bf16-dir>` |
| **QLoRA** | GGUF (`Q4_K_M`/`Q6_K`/`Q8_0`/`IQ4_XS`) or MLX 4/8-bit (`3x–4x` lower RAM) | `rustmlx lora-train --rank 16 --alpha 32 --lr 2e-4 --lr-schedule cosine --warmup-steps 10 --batch 1 --accum 8 --steps 100 --data train.jsonl --out ad <model.gguf>` |
| **LoRA+** ($\eta_B = R\,\eta_A$) | Any base; faster convergence by scaling `lora_B` LR (`R = 8..16`) | `rustmlx lora-train --loraplus-lr-ratio 16 --lr 5e-5 --lr-schedule cosine --warmup-steps 10 --rank 16 --alpha 32 --steps 100 --data train.jsonl --out ad <model>` |
| **DoRA & QDoRA** | Dense (`DoRA`) or quantised (`QDoRA`); `use_dora: true` + `lora_magnitude_vector` | `rustmlx lora-train --dora --loraplus-lr-ratio 8 --rank 16 --alpha 32 --lr 2e-4 --lr-schedule cosine --warmup-steps 10 --steps 100 --data train.jsonl --out dora-ad <model>` |
| **rsLoRA + Norms / Head** | High-rank `alpha / sqrt(r)` + full-rank `f32` `modules_to_save` | `rustmlx lora-train --rank 32 --alpha 64 --rslora --train-norms --train-lm-head --lr 1e-4 --steps 100 --data train.jsonl --out ad <bf16-dir>` |
| **MoE Expert LoRA / DoRA** | `attn` (default), `attn+shared-expert`, or `attn+experts` (`--peft-experts` for 2-D HF keys) | `rustmlx lora-train --targets attn+experts --peft-experts [--dora] --rank 16 --alpha 32 --lr 2e-4 --steps 100 --data train.jsonl --out moe-ad <moe-model>` |
| **IA³** (`ia3_l` vectors) | Any base; ultra-light multiplicative vectors (`peft_type = "IA3"`) | `rustmlx lora-train --ia3 --lr 1e-3 --lr-schedule cosine --warmup-steps 10 --steps 100 --data train.jsonl --out ia3-ad <model>` |
| **DPO** (1-model $\pi_{\text{ref}}$) | Any base; zero duplicate base RAM (`DetachedRefGuard`), optional `--init-adapter` | `rustmlx dpo-train --loss dpo --beta 0.1 [--dora] [--loraplus-lr-ratio 8] --lr 5e-5 --lr-schedule cosine --warmup-steps 10 --steps 100 --data prefs.jsonl --out dpo-ad <model>` |
| **SimPO** (reference-free) | Any base; length-normalised margin objective (`1` forward+backward/step) | `rustmlx dpo-train --loss simpo --beta 2.0 --gamma 0.5 --lr 5e-5 --steps 100 --data prefs.jsonl --out simpo-ad <model>` |
| **ORPO** (joint SFT + odds) | Any base; monolithic SFT + log-odds ratio without a prior SFT stage | `rustmlx dpo-train --loss orpo --lambda 0.1 [--dora] --lr 8e-5 --steps 100 --data prefs.jsonl --out orpo-ad <model>` |
| **Full-Parameter SFT** | Dense `bf16`/`f16`/`f32` dir (`0.5B–8B`, `f32` master weights) | `rustmlx full-train --lr 1e-5 --lr-schedule cosine --warmup-steps 5 --weight-decay 0.01 --freeze-embed --batch 1 --accum 8 --steps 50 --data train.jsonl --out ft-dir <bf16-dir>` |
| **Adapter Merge** | Merges `LoRA`, `QLoRA`, `DoRA`/`QDoRA`, or `IA³` into dense `bf16`/`f16`/`f32` dir | `rustmlx lora-merge --base <bf16-dir> --adapter <ad-dir> --out <merged-dir> [--dtype bf16]` |
| **`imatrix` + GGUF Export** | Calibrates `Σx²` (incl. 3-D MoE) and writes `llama-quantize`-exact GGUF | `rustmlx imatrix -f calib.txt -o im.gguf <merged> && rustmlx quantize --type q4_k_m --imatrix im.gguf --input <merged> --output out.gguf` |
| **Procrustes Steering** | Zero-step orthogonal donor->recipient residual alignment (`+0.1 ms` latency) | `rustmlx steer --mode cross-model --donor <big> --recip <small> --donor-layer 32 --recip-layer 28 --calib prompts.txt --save-map map.safetensors` |

*(Refused fail-closed: `"PREFIX_TUNING"` — virtual past-KV prefixes are incompatible with recurrent `GatedDeltaNet` states, Qwen4 QSA/PLE caches, and looped Inkling 2 KV slots; use LoRA, DoRA, or IA³.)*

### 2.2 `rustmlx lora-train` & `rustmlx dpo-train` CLI flags

```sh
rustmlx lora-train [FLAGS] --out <adapter-dir> <model-dir-or.gguf>
rustmlx dpo-train  [--loss dpo|simpo|orpo] [--beta B] [--gamma G] [--lambda L] [--label-smoothing EPS] [--init-adapter DIR] [FLAGS] --out <adapter-dir> <model-dir-or.gguf>
```

| Flag Group | Flags & Defaults | Guidance |
|---|---|---|
| **Data & steps** | `--data FILE.jsonl` (`{"prompt","response"}` for `lora-train`; `{"prompt","chosen","rejected"}` for `dpo-train`), `--steps 60`, `--batch 1`, `--accum 1`, `--seed 0`, `--raw`, `--cpu` | Auto-wraps all 7 chat formats (ChatML, DeepSeek-R1, Llama 3/4, Muse ATEM, Gemma 4, Inkling 2). Prefer `--batch 1 --accum 8` on variable-length chats. |
| **LR & LoRA+** | `--lr` (`1e-3` smoke / `1e-4..3e-4` SFT / `5e-5` DPO), `--lr-schedule constant\|cosine\|linear`, `--warmup-steps 0`, `--min-lr 0.0`, `--loraplus-lr-ratio 1.0` | Use `--lr-schedule cosine --warmup-steps 10` on real runs; add `--loraplus-lr-ratio 8..16` (with base `--lr` lowered `2x–4x`) to accelerate `lora_B`. |
| **Method & rank** | `--rank 8`, `--alpha 16.0`, `--rslora`, `--dora`, `--ia3`, `--feedforward-modules LIST`, `--dropout 0.0` | `--dora` decomposes magnitude + direction (`use_dora: true`); `--ia3` trains `[out, 1]` / `[1, in]` `ia3_l` vectors; `--rslora` stabilises `rank >= 32`. |
| **Targets & layers** | `--targets SPEC` (`all-linear`, `attn`, `mlp`, `attn+mlp`, `experts`, `attn+experts`, `shared-expert`, `attn+shared-expert`, `linear-attn`, or list), `--peft-experts`, `--rank-pattern`, `--alpha-pattern`, `--layers 16..32` | Default: `all-linear` on dense/hybrid, `attn` on MoE. Pass `--peft-experts` to write 2-D `mlp.experts.{0..E}.*` keys for HF `peft` / Unsloth (`rustmlx` loads both 3-D and 2-D). |
| **Full-rank & merge** | `--train-norms`, `--train-lm-head`, `--modules-to-save LIST`, `--save-merged DIR`, `--merged-dtype bf16\|f16\|f32` | `modules_to_save` trains norms / untied dense `lm_head` in `f32`; `--save-merged` exports a standalone HF safetensors dir (dense base dirs only). |
| **Preference (`dpo-train`)** | `--loss dpo\|simpo\|orpo` (`dpo`), `--beta` (`0.1` dpo / `2.0` simpo), `--gamma 0.5` (simpo), `--lambda 0.1` (orpo), `--label-smoothing 0.0`, `--init-adapter DIR` | `--init-adapter` warm-starts DPO/SimPO/ORPO from an SFT LoRA/DoRA/IA³ adapter; DPO `DetachedRefGuard` evaluates $\pi_{\text{ref}}$ with zero extra model RAM. |

### 2.3 `rustmlx lora-merge` & Rust API

Merge any saved `rustmlx`, Hugging Face PEFT, or Unsloth **LoRA, QLoRA, DoRA/QDoRA, or IA³** adapter into a non-quantised dense (`bf16`/`f16`/`f32`) safetensors base checkpoint (preserving 24-token greedy parity with `--adapter`):

```sh
rustmlx lora-merge [--cpu] [--dtype bf16|f16|f32] --base <base-model-dir> --adapter <adapter-dir> --out <merged-model-dir>
```

```rust
use rustmlx::lora::{completion_mask, estimate_memory, save_merged_checkpoint, Batch, LoraAdapter, LoraConfig, LoraTrainer};
use rustmlx::optim::{LrSchedule, LrScheduleKind};
use rustmlx::{nn::LlamaModel, Device, Dtype};

let mut model = LlamaModel::load("path/to/bf16-model", Device::Gpu)?;
let cfg = LoraConfig { r: 16, alpha: 32.0, use_dora: true, dropout: 0.05, seed: 42, ..LoraConfig::for_model(&model.config) };
let mem = estimate_memory(&model, &cfg)?;
println!("mode: {}, trainable: {}", if mem.is_qlora { "QDoRA" } else { "DoRA" }, mem.total_trainable_elements);

LoraAdapter::new(&model, cfg)?.install_into(&mut model)?;
let mut trainer = LoraTrainer::new(&model, 1e-4, 0.0)?.with_loraplus(&model, 8.0)?;
let sched = LrSchedule::new(LrScheduleKind::Cosine, 1e-4, 1e-5, 10, 100)?;

for step in 0..100 {
    trainer.set_lr(sched.lr_at(step));
    let batch = Batch::new(vec![(tokens.clone(), completion_mask(prompt_len, tokens.len()))], pad_id)?;
    let _stats = trainer.step_batch(&mut model, &batch)?;
}
model.adapter.as_ref().unwrap().save("my-adapter")?;
let ad = LoraAdapter::detach_from(&mut model)?.unwrap();
save_merged_checkpoint(&mut model, &ad, "path/to/bf16-model", "merged-model", Some(Dtype::BF16))?;
```

---

## 3. Full-parameter dense fine-tuning (`rustmlx full-train`)

`rustmlx::finetune::FullTrainer` and `rustmlx full-train` update every dense decoder parameter via `f32` master weights (`peak = 32*N + model_bytes + trainable_bytes`, checked upfront against 90% of Metal's working set) with checkpointed cross-entropy and crash-safe HF safetensors export. Supports dense `bf16`/`f16`/`f32` Llama, Mistral, Qwen2/2.5, DeepSeek-R1-Distill-Qwen, Qwen3, and dense Qwen3.5.

```sh
rustmlx full-train --steps 50 --lr 1e-5 --lr-schedule cosine --warmup-steps 5 --min-lr 1e-6 \
  --weight-decay 0.01 --freeze-embed --batch 1 --accum 8 --data train.jsonl --out ./ft-checkpoint ./Qwen3.5-0.8B
```

| Parameter | Default | Accepted Values | Rust API Equivalent | Guidance |
|---|---|---|---|---|
| `<model-dir>` / `--out` | *(required)* | Dense dir -> output dir | `LlamaModel::load` / `save_checkpoint` | Use on `0.5B–8B` dense models (`~29 GiB` RAM for 0.8B) for unconstrained full-rank updates across every matrix and norm. |
| `--data` / `--steps` | 3 pairs / `20` | JSONL / `usize >= 0` | `Batch` / loop count | Full fine-tuning moves weights fast per step; `20–200` steps typically suffice. |
| `--lr` | `1e-5` | Finite `f32 >= 0.0` | `FullTrainConfig.lr` | **10x–30x lower than LoRA:** keep in `5e-6..2e-5` to preserve pretrained knowledge. |
| `--lr-schedule`, `--warmup-steps`, `--min-lr` | `constant`, `0`, `0.0` | `constant\|cosine\|linear`, `usize`, `f32` | `optim::LrSchedule` -> `trainer.set_lr` | Pair **`--lr-schedule cosine --warmup-steps 5..20`** on multi-epoch runs to avoid early gradient shock. |
| `--weight-decay` | `0.0` | Finite `f32 >= 0.0` | `FullTrainConfig.weight_decay` | Decoupled AdamW decay; set **`0.01`** on multi-epoch runs. |
| `--freeze-embed` | Off | Flag | `FullTrainConfig.freeze_embed` | Freezes `embed_tokens` (+ tied `lm_head`); saves `10–25+ GiB` RAM on 152k–248k vocabs and prevents rare-token drift. |
| `--batch` / `--accum` | `1` / `1` | `usize >= 1` | `step_batch` / `step_accum` | Prefer `--batch 1 --accum 4..8` to keep activation RAM small next to `f32` masters. |
| `--cpu` | Off (`Gpu`) | Flag | `Device::Cpu` | Bit-exact CPU reference (`FullTrainConfig.loss_chunk` and `memory_budget_bytes` configurable in Rust). |

---

## 4. Importance matrices & GGUF quantisation (`rustmlx imatrix` & `rustmlx quantize`)

### 4.1 `rustmlx imatrix` — native calibration collector

Before quantising to 3–4 bits (`q3_k_m`, `q4_k_m`, `q4_0`), run `rustmlx imatrix` on 50–200 chunks of representative domain text. Records per-channel activation energy (`Σx²`, incl. **3-D per-expert stats** on MoE and tiled value-head channels on Qwen3.5) so `rustmlx quantize --imatrix` protects outlier weights (`GPU == CPU` 0-ULP, [contract](docs/FP_CONTRACT_IMATRIX.md)).

```sh
rustmlx imatrix -f calib.txt -o imatrix.gguf --chunks 100 ./merged-model
```

| Parameter | Default | Accepted Values | Rust API Equivalent | Guidance |
|---|---|---|---|---|
| `<model-dir-or.gguf>` | *(required)* | Supported dir or `.gguf` | `LlamaModel` in `collect_imatrix` | Calibrate on the dense `bf16`/`f16` model (or float `.gguf`) you are about to quantise. |
| `-f`, `--file`, `--data` | *(required)* | UTF-8 text file | Tokenised `tokens: &[u32]` | Match target domain (e.g. prose + code); requires at least `--chunk` tokens. |
| `-o`, `--out`, `--output` | *(required)* | `.gguf` *(default)* or `.dat` | `to_gguf_bytes` / `to_legacy_bytes` | **Always use `.gguf`** (required for 3-D MoE imatrix; read by `rustmlx quantize` and `llama-quantize`). |
| `-c`, `--chunk`, `--ctx-size` | `512` | `usize >= 1` | `CollectOptions.chunk_size` | Tokens per independent forward chunk (`512` matches `llama-imatrix`). |
| `--chunks` | All full chunks | `usize >= 1` | `CollectOptions.max_chunks` | **`64–200` chunks** (`32k–100k` tokens) saturate channel importance rankings. |
| `--process-output` | Off | Flag | `CollectOptions.process_output` | Also records `output.weight` / tied `token_embd.weight` activations (helpful for `q3_k_*`). |
| `--no-add-special` | Off (prepends BOS) | Flag | `tok.encode(&text, false)` | Skip leading BOS if your corpus already embeds document delimiters. |
| `--f32-residual` / `--adapter` / `--cpu` | Off / `None` / `Gpu` | Same as `generate` | `GgufLoadOptions` / `LoraAdapter` / `Device::Cpu` | Optional `f32` GGUF residual, unmerged LoRA calibration, or byte-identical CPU check. |

### 4.2 `rustmlx quantize` — HF -> GGUF conversion & `llama-quantize`-identical quantiser

`rustmlx quantize` converts HF safetensors directories — dense (`Llama`, `Qwen2`, `DeepSeek-R1-Distill-Qwen`, `Qwen3`), sparse MoE (`Qwen2Moe`, `Qwen3Moe`, 2-D `experts.{0..E}` & v5 3-D `experts.gate_up_proj`), and Qwen3.5 hybrids (`Qwen3_5` & `Qwen3_5Moe`) — to GGUF and encodes block-quantised GGUFs **whole-file byte-identical** to `llama-quantize` ([contract](docs/FP_CONTRACT_GGUF_QUANT_EXT.md)).

```sh
rustmlx quantize --type q4_k_m --imatrix imatrix.gguf --input ./merged-model --output ./merged-q4_k_m.gguf
```

| Parameter | Default | Accepted Values | Rust API Equivalent | Guidance |
|---|---|---|---|---|
| `--type` | *(required)* | **Mixes:** `q4_k_m` (`q4_k`), `q5_k_m` (`q5_k`), `q3_k_m` (`q3_k`), `q6_k`, `q8_0`<br>**Lighter/pure:** `q5_k_s`, `q3_k_s`, `q5_k_pure`, `q4_k_pure`, `q3_k_pure`<br>**Legacy:** `q5_1`, `q5_0`, `q4_0`<br>**Float:** `bf16`, `f16`, `f32` | `QuantType` / `ConvertOptions.outtype` | **`q4_k_m`** (`~4.8 bpw`): everyday sweet spot.<br>**`q5_k_m`** (`~5.7 bpw`): coding, math & reasoning.<br>**`q6_k`** / **`q8_0`**: near-lossless / QLoRA base.<br>**`q3_k_m`** (`~3.9 bpw`, **use `--imatrix`**): tight RAM.<br>**`bf16`/`f16`/`f32`**: lossless HF -> float GGUF. |
| `--input` | *(required)* | Float `.gguf` or HF dir | `quantize_gguf` / `convert_hf_dir` | Float (`F32`/`F16`/`BF16`) `.gguf` or HF safetensors dir (auto-streams and cleans `.convert-tmp.gguf`). |
| `--output` | *(required)* | Output `.gguf` path | Output file | Refuses in-place overwrite of `--input` or source shards; cleans partial files on error. |
| `--imatrix` | `None` | `.gguf` or `.dat` imatrix | `QuantizeOptions.imatrix` | Strongly recommended for **`q3_k_*` and `q4_k_*`** (incl. 3-D MoE per-expert importance weights). |
| `--name` | Auto-derived | String | `ConvertOptions.name` | Overrides `general.name` on HF dir inputs (pass explicitly for `--input .`). |
| `--pre` | Auto-fingerprinted | `llama-bpe`, `qwen2`, `qwen35`, `deepseek-r1-qwen` | `ConvertOptions.pre_tokenizer` | Only needed if a custom fine-tune modified `tokenizer.json`'s pre-tokenizer regex. |
| `--threads` | All CPU cores | `usize >= 1` | `QuantizeOptions.threads` | Parallel host encoder threads; output bytes are 100% invariant to `--threads`. |

*(In Rust, `rustmlx::quantize(&weight_2d, group_size, bits)` also encodes in-memory MLX affine 4/8-bit `(wq, scales, biases)` tensors for `group_size` in `{32, 64, 128}`.)*

---

## 5. Perplexity, KL-divergence evaluation & benchmarks

### 5.1 `rustmlx eval-ppl` CLI reference

`rustmlx eval-ppl` (`examples/eval_ppl`) runs `llama-perplexity`'s chunked scoring method plus full-vocab `f64` and `llama-perplexity`-compatible `u16` KL divergence ([EVAL.md](docs/EVAL.md)):

```sh
# 1. Save exact reference logits on WikiText-2 (8k context)
rustmlx eval-ppl -m model.gguf -f wikitext-2-raw/wiki.test.raw -c 8192 --attn exact --kv-dtype bf16 --save-logits exact.rxlogit

# 2. Compare PPL, mean/p99/max KLD, and top-1 agreement of a candidate mode or quantised GGUF
rustmlx eval-ppl -m candidate.gguf -f wikitext-2-raw/wiki.test.raw -c 8192 --attn flash --kv-quant q8 \
  --kl-divergence-base exact.rxlogit --kl-divergence
```

| Parameter | Default | Accepted Values | Guidance & Interactions |
|---|---|---|---|
| `-m`, `--model` / `--logits` | `None` | `.gguf` / `_logits_` or `RXLOGIT1` | `-m` runs a model; `--logits` scores saved logits offline (mutually exclusive). |
| `-f`, `--file` / `--tokens-from` | `None` | Corpus / saved logits | `-f` tokenises text; `--tokens-from` reuses exact token IDs and `n_ctx` from saved logits. |
| `-c`, `--ctx-size` / `--chunks` | `512` / All | `>= 4` / `>= 1` | Scores second half (`c/2..c-1`); pass `--chunks 10` for quick 2-minute A/B checks. |
| `--save-logits` | `None` | `.rxlogit` path | Writes lossless raw-`f32` `RXLOGIT1` logits + tokens for exact internal KLD comparisons. |
| `--kl-divergence-base` & `--kl-divergence` | `None` / Off | Path & flag | Without `--kl-divergence`: writes `_logits_` base. With `--kl-divergence`: reports PPL, mean/p90/p99/max KLD, RMS `Δp`, top-1 agreement. |
| `--per-token` | `None` | `.tsv` path | Writes per-token `kld\tdp` in `--kl-divergence` mode. |
| `--attn`, `--matmul`, `--f32-residual`, `--kv-dtype`, `--kv-quant`, `--kv-window`, `--kv-sinks`, `--prefill-chunk` | Cacheless `f32` if *none* passed | Same as `generate` | With *none* passed, runs cacheless `hidden_states` (`f32` K/V). Passing *any* switches to cached `LlamaModel::forward` to measure mode KLD. |
| `--cpu` | Off (`Gpu`) | Flag | Evaluates on the pure-Rust CPU reference stream. |

### 5.2 Benchmark & diagnostic tools (`rustmlx <subcommand>` / `examples/`)

| Subcommand / Example | Command Arguments & Flags | Purpose & Environment Knobs |
|---|---|---|
| `device-info` | *(no flags)* | Prints GPU name, `max_buffer_length`, `recommended_working_set`, `physical_memory`, pool cap, and FP contract probe. |
| `bench-decode` | `<model> [steps=50] [context=20] [--profile] [--trace] [--timeline] [--attn=exact\|flash] [--matmul=exact\|split-k] [--kv-dtype=bf16\|f16\|f32\|default] [--f32-residual]` | Single-token decode `tok/s`, GPU vs wall ms, dispatches, and `logits hash` (`--profile` kernel breakdown; `--trace` dispatch order; `--timeline` cmdbuf floor). |
| `bench-prefill` | `<model> [lengths=512,2048,8192] [reps=3] [--profile] [--pool-gib=N]` | Prompt prefill `tok/s` across lengths (`--pool-gib=N` pool cap; `BENCH_VERBOSE=1` build vs eval ms). |
| `bench-long` | `<model> <context> [steps=32] [--window N] [--sinks S] [--quant q8\|q4] [--kv-dtype bf16\|f16\|f32] [--chunk N=2048] [--attn exact\|flash] [--matmul exact\|split-k] [--yarn F] [--f32-residual]` | End-to-end 32k–128k+ prefill + decode benchmark (`BENCH_PROFILE=1` kernel breakdown, `BENCH_PER_CHUNK=1` per-chunk timing). |
| `peft_logits` / quality checks | `peft_logits [--cpu] <dir> <tok,...> [out.json]` · `flash_quality <model> [n=100]` · `kv_quality <dir> <txt> [tokens=4096] [...]` · `qmm_quality <mlx-dir>` | Raw logits dump for `scripts/peft_reference.py`, plus teacher-forced KLD & greedy agreement checks. |
| Kernel micro-benches | `bench_flash` (`BENCH_HASH=1`) · `bench_attn_stages` · `bench_kv_attention` · `bench_matvec` · `bench_qmatvec` · `bench_matmul` · `bench_gguf` · `phase1` | Isolated Metal kernel throughput, dispatch-rule verification, and `GPU == CPU` smoke tests. |

---

## 6. Residual-stream steering (`rustmlx steer` & `rustmlx::steer`)

Fit a frozen orthogonal Procrustes map (`f64` host Jacobi SVD, stored as `f32` safetensors, dense `[D_out, D_in]` or QR-factored `U [D_out, r], V [D_in, r]`) between two layers or models and blend mapped donor residuals into a recipient's post-block stream (`docs/FP_CONTRACT_STEER.md`, `docs/STEER_RESULTS.md`; zero overhead when `model.steer` is `None`).

```sh
# 1. Same-model identity ceiling at ~85-90% depth (e.g. layer 20-22 of 24, 30-32 of 36, 42-44 of 48)
rustmlx steer --mode identity --model <model> --layer 32

# 2. Cross-layer alignment with GPU == CPU bit-exact verification
rustmlx steer --mode cross-layer --model <model> --donor-layer 30 --recip-layer 32 --verify-cpu

# 3. Cross-model alignment (sequentially loads donor, frees pool, loads recipient, and saves map)
rustmlx steer --mode cross-model --donor <donor> --recip <recip> --donor-layer 32 --recip-layer 28 \
  --calib prompts.txt --eval heldout.tsv --alphas 0.0,0.5,0.75,1.0 --save-map map.safetensors
```

### `rustmlx steer` CLI & `ProcrustesConfig` parameter reference

| Parameter | Default (`steer`) | Accepted Values | Rust API Equivalent | Guidance |
|---|---|---|---|---|
| `--mode` | *(required)* | `identity`, `cross-layer`, `cross-model` | Fit & tap workflow | Run `identity` first to check recipient layer (`~85–90%` depth) `> 90%` top-1 ceiling, then fit `cross-layer` or `cross-model`. |
| `--model` / `--layer` | `None` | Path / `0..num_layers` | `LlamaModel` + tap index | Used by `identity` (`--model` + `--layer`) and `cross-layer` (`--model`). |
| `--donor`, `--recip`, `--donor-layer`, `--recip-layer` | `None` | Paths / `0..num_layers` | `hidden_states_at` & `ResidualSteer.layer` | Pick layers at **~85%–92% depth** on both models where semantic representations peak before unembedding. |
| `--calib` / `--eval` | 160-stem & 24-row eval | 1/2-col TSV / 1/3/4-col TSV | Calibration `[N, D]` matrices | 160 prompts suffice for smoke tests or `D <= 1024`; for `D = 2560–5120`, pass **`1,000–2,000+` prompts** for `>= 0.80` variance (overlap refused unless `--allow-overlap`). |
| `--scale` | `norm` *(API: `None`)* | `norm` (`NormRatio`), `ls` (`LeastSquares`), `none` | `ProcrustesConfig.scale` (`ScaleMode`) | **Prefer `norm` (`ScaleMode::NormRatio`)** so residual RMS magnitudes match before blending (`ls` shrinks vectors when correlation `< 1`). |
| `--centered` / `--uncentered` | `--centered` | Bare flags | `ProcrustesConfig.centered` | Keep `--centered` (`true`) so mean offsets (`mu_x`, `mu_y`) are subtracted before rotation and re-added in recipient space. |
| `--proper` / `--no-proper` | `--proper` *(API: `false`)* | Bare flags | `ProcrustesConfig.proper_rotation` | Enforces `det(R) = +1` (`SO(D)`) on square full-rank maps, preventing reflections. |
| `--rank` | Auto (`None`) | `usize >= 1` (`<= min(N, D_in, D_out)`) | `ProcrustesConfig.rank` | Auto-uses QR-factored `U, V` when `N < min(D_in, D_out)`; set `--rank 256..1024` to regularise small-`N` fits on wide models. |
| `--alphas` | `0.0,0.25,0.5,0.75,1.0` | Comma-separated `f32`s | `SteerOp::BlendTarget { target, alpha }` | Blend weight (`0.0` = base, `1.0` = replace); **`0.5–0.85`** balances donor signal and recipient fluency. |
| `--save-map` / `--load-map` | `None` | `.safetensors` path | `map.save` / `ProcrustesMap::load` | Save or reload a fitted map (with `FitAudit` metadata and orthogonality check) without reloading the donor. |
| `--add-special`, `--donor-add-special`, `--recip-add-special` | `false` | Bare or `=true\|false\|1\|0` | `Tokenizer::encode(_, add_sp)` | Enable per side when pairing a BOS-expecting Llama model with a no-BOS Qwen model so token positions align. |
| `--top-k`, `--seed`, `--mismatch-shift`, `--bench-iters`, `--attn`, `--verify-cpu`, `--cpu` | `10`, `0`, `1`, `5`, `exact`, `false`, `Gpu` | Eval & control flags | `random_matched`, `Device` | Top-K overlap width, `R_rand` and cyclic-mismatch negative controls (both near `0%` flips), latency bench, and `--verify-cpu` check. |

```rust
use rustmlx::steer::{PositionTarget, ProcrustesConfig, ProcrustesMap, ResidualSteer, ScaleMode, SteerOp};

let cfg = ProcrustesConfig { scale: ScaleMode::NormRatio, proper_rotation: true, ..Default::default() };
let (map, _fit) = ProcrustesMap::fit_arrays(&x_calib, &y_calib, &cfg)?;
map.save("map.safetensors")?; // reload via ProcrustesMap::load("map.safetensors", Device::Gpu)?

// Pattern A — Donor-guided blend (`D_in` and `D_out` may differ, e.g. 8B/30B donor -> 4B recipient):
let target = map.apply(&x_donor_last_tok)?;
recip.steer = Some(ResidualSteer::new(
    recip_layer,
    PositionTarget::Absolute(prompt_ids.len() - 1), // or All, Range(lo, hi), LastInCall
    SteerOp::BlendTarget { target, alpha: 0.75 },
)?);

// Pattern B — Standalone in-place Procrustes rotation (`D_in == D_out`, no donor needed at inference):
// recip.steer = Some(ResidualSteer::new(recip_layer, PositionTarget::LastInCall, SteerOp::Transform { map })?);

let logits = recip.forward(&prompt_ids, &mut recip.new_cache(), true)?;
recip.steer = None; // zero extra graph nodes, dispatches, or fusion splits when None
```

### When to use Procrustes rotation & steering (vs. LoRA)

- **Choosing the steering pattern:**
  - **`SteerOp::BlendTarget` (donor transfer, any `D_in -> D_out`):** Inject a larger, less-quantised, or specialist donor's `~85%–92%`-depth signal (`alpha = 0.5–0.85`) with zero gradient steps and `+0.07–0.17 ms` GPU latency.
  - **`SteerOp::Transform` (in-place Procrustes rotation, `D_in == D_out`):** Align a model's late-layer frame (`s · (x - mu_x) R^T + mu_y` with `--proper` and `--scale norm`) across checkpoints/depths without running a donor at serving time.
  - **Dense vs. QR-factored (`--rank`):** Dense fits automatically when `N_calib >= min(D_in, D_out)`; QR-factored `U, V` engages when `N_calib < min(D_in, D_out)` (or set `--rank 256..1024` on `D = 2560–5120`).
- **Measured expectations (24 held-out factual swaps, `R_rand` & mismatch controls at `0.0%`, [STEER_RESULTS.md](docs/STEER_RESULTS.md)):**
  - **Same-family dense -> dense** (`Qwen3-VL-4B -> 8B`): scaling `--calib` `160 -> 1,800` lifts held-out variance `0.59 -> 0.94 / 0.87` and donor median rank `195 -> 4` (**29.2% top-1 flips** vs `4.2%` at 160).
  - **Same-model cross-layer & ceiling** (`0.8B L20 -> L22`): **37.5% top-1 flips** (median rank `63 -> 2.0`); `30B-A3B @ L44` identity ceiling hits **91.7%**.
  - **Cross-architecture MoE -> dense** (`30B-A3B @ L44 -> 4B/8B @ L32`): target median rank `~200 -> ~27` (**8.3%–12.5% top-1 flips**).
- **When NOT to use steering (use `rustmlx lora-train` or `rustmlx dpo-train` instead):** Cross-vocabulary pairs (`248k -> 152k`), held-out variance `< 0.80`, multi-layer skill learning, permanent hook-free deployment, `batch > 1`, or `Qwen4` / `Inkling 2` (steering is refused fail-closed on multi-stream HC / looped residual stacks; both support QLoRA, QDoRA, LoRA+, IA³, and DPO/SimPO/ORPO).

---

## 7. Runtime, memory pool & profiling API (`rustmlx` & `rustmlx::alloc`)

| API Function / Type | Default / Behaviour | When to use |
|---|---|---|
| `Device::Gpu` / `Device::Cpu`, `array.on(dev)` | Explicit device; zero-copy unified memory | Run on `Device::Gpu`; use `Device::Cpu` for bit-exact reference checks. |
| `rustmlx::verify_fp_contract()` / `device_info()` | Probes FTZ, RNE, FMA, owned `exp`/`log`, caps | Startup hardware cap & FP contract check. |
| `rustmlx::eval(&[&a])` / `eval_with(roots, opts)` | Lazy DAG eval with MSL fusion (`fuse: true`) | Materialise lazy arrays at step boundaries (`fuse: false` for unfused benches). |
| `alloc::set_max_cached_bytes(bytes)` / `clear_cache()` | Idle pool cap `min(4 GiB, RAM / 16)` | Raise on heavy prefills; `clear_cache()` between sequential model loads. |
| `alloc::live_bytes()`, `peak_bytes()`, `reset_peak()` | Page-accurate unified-memory accounting | `reset_peak()` before a loop and `peak_bytes()` after for live high-water marks. |
| `alloc::set_kernel_profile(true)` / `kernel_profile()` | Metal GPU timestamps (`gpu_seconds()`, `dispatches()`) | Profile kernel bottlenecks without Xcode (`(class, count, gpu_secs)`). |
| `fusion_cache_stats()` / `plan_cache_stats()` | Pipeline & execution-plan cache counters | Confirm steady-state steps hit cached plans (`0` recompiles/step). |

---

## Guides & specifications

- [Inference & long context](docs/inference.md) — safetensors & GGUF loading, KV cache modes, memory limits
- [LoRA, QLoRA & merging](docs/lora.md) — `bf16` LoRA vs QLoRA, DoRA, LoRA+, IA³, DPO, `lora-merge`, full fine-tuning
- [Unsloth & PEFT interop](docs/unsloth.md) & [PEFT technical reference](docs/LORA_INTEROP.md) — exchanging adapters and merged checkpoints with HF `peft` and Unsloth
- [Mixture of experts](docs/moe.md) — MoE safetensors & GGUF loading, routing, and MoE LoRA / QLoRA
- [Hybrid linear attention](docs/LINEAR_ATTENTION.md) — Qwen3.5 `GatedDeltaNet` recurrence, checkpointing, and LoRA backward
- [Quantising models](docs/quantize-guide.md), [Quantiser research](docs/QUANTIZE.md) & [Safetensors -> GGUF](docs/QUANTIZE_SAFETENSORS.md) — `rustmlx imatrix` and `llama-quantize`-identical GGUF encoding
- [Residual-stream steering](docs/STEER_RESULTS.md) — orthogonal Procrustes alignment experiments, scaling curves, and latency
- [Output quality vs llama.cpp](docs/EVAL.md) — perplexity and KL-divergence methodology and measurements
- [The bit-exact contract](docs/contract.md) & [Full FP specification](docs/FP_CONTRACT.md) — T1–T3 floating-point rules and companion contracts
- [Developing rustmlx](docs/developing.md), [Roadmap](docs/ROADMAP.md) & [Next plan](docs/PLAN_NEXT.md) — crate architecture, engineering rules, and benchmarks
