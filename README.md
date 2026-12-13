# rustmlx

A pure-Rust, zero-dependency ML runtime for Apple silicon (Metal) with a **bit-exact** contract.
Every GPU kernel equals a pure-Rust CPU reference bit for bit, so inference and training produce
identical bits on GPU and CPU and on every run. It loads Llama, DeepSeek-R1-Distill-Qwen, and Qwen
models (dense, hybrid linear-attention, and sparse MoE) from Hugging Face / MLX safetensors
directories or single/multi-shard GGUF files, runs long-context inference, fine-tunes ordinary LoRA,
QLoRA, and full-parameter checkpoints, merges and exports Hugging Face safetensors or `llama-quantize`-identical
GGUF files, evaluates perplexity/KLD, and performs orthogonal Procrustes residual-stream steering.

## Install and quick start

Requires Apple silicon (macOS with Metal) and a recent stable Rust toolchain. Zero external crates.

```sh
git clone https://github.com/kylebamboo/rustmlx.git && cd rustmlx
cargo install --path crates/rustmlx   # or: cargo build --release (-> ./target/release/rustmlx)
rustmlx device-info                   # verify GPU working set & FP contract
```

*(Every `rustmlx <subcommand>` below also runs without installing via `cargo run --release -p rustmlx -- <subcommand> ...` or `cargo run --release -p rustmlx --example <subcommand_snake_case> -- ...`.)*

### Most common commands

```sh
# 1. Generate (any HF / MLX safetensors dir, single .gguf, or *-00001-of-0000N.gguf)
rustmlx generate model.gguf "What is the capital of France?"

# 2. QLoRA fine-tune (quantised GGUF or MLX 4/8-bit model) + generate with the trained adapter
rustmlx lora-train --rank 16 --alpha 32 --lr 2e-4 --steps 100 --data train.jsonl --out adapter model.gguf
rustmlx generate --adapter adapter model.gguf "Hello!"

# 3. Ordinary LoRA (dense bf16 safetensors) + merge into a standalone Hugging Face checkpoint
rustmlx lora-train \
  --rank 16 --alpha 32 --lr 2e-4 --steps 100 --data train.jsonl --out adapter --save-merged merged bf16-model-dir

# 4. Merge an existing PEFT / Unsloth / rustmlx adapter into a bf16 base, then quantise to GGUF
rustmlx lora-merge --base bf16-model-dir --adapter adapter --out merged
rustmlx quantize --type q4_k_m --input merged --output merged-q4_k_m.gguf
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

Training data (`--data train.jsonl`) is one `{"prompt": "...", "response": "..."}` JSON object per line (wrapped automatically in the model's chat template, training only on assistant response tokens; omit `--data` for a 3-pair smoke run):

```sh
# QLoRA with gradient accumulation + dropout (4-bit/GGUF base; add --targets attn+experts on MoE)
rustmlx lora-train \
  --rank 16 --alpha 32 --lr 2e-4 --dropout 0.05 --batch 1 --accum 8 --steps 100 --data train.jsonl --out adapter model.gguf

# Full-parameter dense fine-tuning (bf16/f16/f32 safetensors, f32 master weights)
rustmlx full-train \
  --lr 1e-5 --weight-decay 0.01 --freeze-embed --batch 1 --accum 8 --steps 50 --data train.jsonl --out ft-model bf16-model-dir
```

---

## Supported models & formats

| Capability | Supported |
|---|---|
| **Dense architectures** | Llama / Llama 3, Qwen2 / Qwen2.5, DeepSeek-R1-Distill-Qwen (7B / 14B), Qwen3 (including `Qwen3-VL` text decoder under `model.language_model.`) |
| **Hybrid linear attention** | Qwen3.5 (`GatedDeltaNet` linear-attention layers + gated partial-RoPE softmax attention + zero-centred RMSNorm; dense safetensors/GGUF and `qwen35moe` MoE GGUF; [details](docs/LINEAR_ATTENTION.md)) |
| **Sparse MoE architectures** | Qwen2-MoE (gated shared expert), Qwen3-MoE, Qwen3.5-MoE (`qwen35moe` GGUF), Qwen4-35B-A3B (`qwen4exp` GGUF: 4-stream hyper-connections, QSA lightning-indexer sparse attention, demand-paged 160M-row N-gram `per_layer_token_embd`, [contract](docs/FP_CONTRACT_QWEN4.md)), Llama 4 Scout / Maverick (`llama4` GGUF: iRoPE 8192-chunk local + NoPE temperature-scaled full attention, `rope_freqs.weight`, sigmoid pre-input MoE routing, ungated shared expert, [contract](docs/FP_CONTRACT_LLAMA4.md)) |
| **Safetensors layouts** | Dense `f32` / `f16` / `bf16` (single `model.safetensors`, HF `model.safetensors.index.json` shards, or unindexed `mlx-lm` shards); MoE in both official HF per-expert 2-D (`mlp.experts.{0..E}.*`) and `mlx-lm` packed 3-D (`mlp.switch_mlp.*`) layouts; MLX affine 4/8-bit (`group_size` 32, 64, 128) |
| **GGUF layouts & quants** | Single-file and multi-shard (`*-00001-of-0000N.gguf`); pre-tokenizers `llama-bpe`/`llama3`, `llama4` (GPT-4o), `qwen2`, `qwen35`, `qwen4`, `deepseek-r1-qwen`; tensor types `F32`, `F16`, `BF16`, `Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `Q3_K`, `Q2_K`, `Q5_0`, `Q5_1`, `Q4_0`, `Q4_1`, `IQ4_NL`, `IQ4_XS` (unsupported types fail closed early by name) |
| **RoPE & long context** | Split-half and partial RoPE; `default`, `linear`, `dynamic` (NTK), `llama3`, and `yarn` scaling; default `bf16` KV store (`f32`/`f16` opt-in), `q8` (and experimental `q4`) quantised KV, sliding-window KV with attention sinks, chunked prefill, exact and tiled online-softmax Flash attention |
| **Training & export** | Ordinary dense LoRA (`bf16`/`f16`/`f32` safetensors), QLoRA (MLX 4/8-bit & GGUF), MoE attention + expert LoRA (`3-D switch_mlp` or `2-D PEFT experts.{0..E}`), Philox dropout, `modules_to_save` (RMSNorms + untied `lm_head`), deterministic `lora_merge` / `--save-merged`, full-parameter dense fine-tuning (`full_train`), and byte-identical `llama-quantize` GGUF export (`Q8_0`, `Q6_K`, `Q4_K_M`, `Q4_K`, `F16`, `BF16`, `F32`) |
| **Steering** | Frozen orthogonal Procrustes residual-stream steering (`identity`, `cross-layer`, `cross-model`; dense or QR-factored, zero overhead when `steer: None`; [contract](docs/FP_CONTRACT_STEER.md), [results](docs/STEER_RESULTS.md)) |

---

## Which tool & parameter combination should I choose?

| Goal / Scenario | Recommended Tool & Flags | Why this combination works best |
|---|---|---|
| **Fast, deterministic chat / QA** | `rustmlx generate <model> "<prompt>" 256` | Defaults (`--temperature 0`, `--attn exact`, `bf16` KV cache) give greedy, reproducible decoding with near-lossless `bf16` KV memory savings on GGUF models. |
| **Natural, reproducible creative generation** | `rustmlx generate --temp 0.7 --top-p 0.9 --top-k 40 --seed 42 <model> "<prompt>" 512` | Combines temperature scaling with top-k and nucleus (`top-p`) filtering; Philox RNG guarantees identical output across runs and between GPU and CPU for `--seed 42`. |
| **32k–128k long context (full recall)** | `rustmlx generate --attn flash --kv-quant q8 --prefill-chunk 2048 <model> "<prompt>" 256` | `--attn flash` eliminates `O(T^2)` attention score buffers, `--kv-quant q8` halves KV cache footprint vs `bf16` with `< 0.01` KLD, and `--prefill-chunk 2048` bounds transient MLP/projection activation peaks. |
| **Unbounded streaming / tight RAM budget** | `rustmlx generate --attn flash --kv-window 4096 --kv-sinks 4 --prefill-chunk 512 <model> "<prompt>" 1024` | Caps KV memory permanently to `sinks + window` tokens while keeping the first 4 sink tokens anchored so attention distributions stay well-conditioned past the training window. |
| **Fine-tuning when you will merge, export to HF/vLLM/GGUF, or compare to PEFT/Unsloth** | **Ordinary LoRA** on `bf16` safetensors:<br>`rustmlx lora-train --rank 16 --alpha 32 --steps 100 --data train.jsonl --out ad --save-merged merged <bf16-dir>` | Trains against exact `bf16` base weights (no quantisation noise) and merges `W + (B @ A) * scale` cleanly into a standalone `bf16` Hugging Face checkpoint ready for `generate` or `quantize`. |
| **Fine-tuning large models (14B–109B) on one Mac** | **QLoRA** on GGUF (`Q4_K_M` / `Q6_K` / `IQ4_XS`) or MLX 4-bit:<br>`rustmlx lora-train --rank 16 --alpha 32 --batch 2 --accum 4 --dropout 0.05 --data train.jsonl --out ad <model.gguf>` | Base weights stay 4–6 bit (`3x–4x` lower RAM); backward passes read packed blocks directly without dequantising matrices, `--accum 4` gives effective batch 8 without activation OOM, and `--dropout 0.05` regularises small datasets. |
| **Fine-tuning MoE models (Qwen3-MoE, Qwen4, Llama 4 Scout)** | Low-VRAM / PEFT-ready: `--targets attn` (the MoE default)<br>Higher capacity: `--targets attn+experts` *(add `--peft-experts` on Qwen2/3-MoE for HF PEFT)* | Default `attn` keeps adapters tiny (`~20–50 MiB`); opt into `attn+experts` when shifting domain knowledge inside routed FFNs, and add `--peft-experts` on Qwen2-MoE / Qwen3-MoE to export 2-D `mlp.experts.{0..E}.*` keys to Hugging Face PEFT / Unsloth. |
| **High-rank LoRA (`r >= 32`) or heavy domain/vocabulary shift** | `rustmlx lora-train --rank 32 --alpha 64 --rslora --train-norms --train-lm-head ...` | `--rslora` scales by `alpha / sqrt(r)` so gradients stay stable at high rank; `--train-norms` and `--train-lm-head` (on untied dense heads) adapt output calibration full-rank in `f32`. |
| **Maximum plasticity on small/medium dense models (0.5B–8B)** | `rustmlx full-train --lr 1e-5 --weight-decay 0.01 --batch 2 --accum 4 --freeze-embed --data train.jsonl --out ft-dir <bf16-dir>` | Updates every decoder matrix via `f32` master weights (`~32 bytes/param` peak); `--freeze-embed` saves `32 * V * D` bytes of optimizer/master RAM when vocabulary embeddings already fit your domain. |
| **Deploying a fine-tuned `bf16` model as a fast GGUF** | `rustmlx quantize --type q4_k_m --imatrix imatrix.gguf --input merged --output model-q4km.gguf` | Converts a dense HF directory and encodes `llama-quantize`-identical `Q4_K_M` (`q6_k` or `q8_0` when extra precision outweighs size; `--imatrix` protects outlier channels at 4-bit). |
| **Steering a model without weight updates** | `rustmlx steer --mode cross-model --donor <big> --recip <small> --donor-layer 32 --recip-layer 28 --calib prompts.txt --save-map map.safetensors` | Fits an orthogonal Procrustes map (`ScaleMode::NormRatio`, centered, proper rotation) on `~1,000+` calibration prompts and injects mapped donor residuals at sub-millisecond cost. |

---

## 1. Inference & long-context parameters

### 1.1 `rustmlx generate` CLI reference

```sh
rustmlx generate [FLAGS] [--] <model-dir-or.gguf> <prompt> [max-tokens]
```

*(Valued flags accept both `--flag VALUE` and `--flag=VALUE`. Pass `--` before `<model-dir-or.gguf>` if a positional starts with `-`.)*

| Parameter | Default | Accepted Values | Rust API Equivalent | When to use / Guidance |
|---|---|---|---|---|
| `<model-dir-or.gguf>` | *(required)* | HF/MLX safetensors dir or `.gguf` (incl. `*-00001-of-0000N.gguf`) | `LlamaModel::load` / `Gguf::open` | Use `.gguf` (`Q4_K_M`/`Q6_K`) or MLX 4-bit for lowest RAM and highest `tok/s`; `bf16` safetensors for HF parity or `lora-merge`. Pass shard `00001` for split GGUFs. |
| `<prompt>` | *(required)* | UTF-8 string | `Tokenizer::encode` | Auto-wrapped in the model's chat template (ChatML, Llama 3/4, or DeepSeek-R1 `<｜User｜>...<｜Assistant｜><think>\n`) unless `--raw`. |
| `[max-tokens]` | `64` | `usize >= 0` | `max_new` in `generate_*` | Max generated tokens. Upfront memory estimation checks `prompt_len + max_tokens` before running so oversized requests fail cleanly. |
| `--temperature`, `--temp` | `0.0` | Finite `f32 >= 0.0` | `SamplingParams.temperature` | `0.0` = greedy argmax (bypasses RNG). Use `0.6–0.8` for chat/reasoning (`0.6` for DeepSeek-R1 / Qwen3 thinking) and `0.8–1.0` for creative writing. |
| `--top-k` | `0` (off) | `usize >= 0` | `SamplingParams.top_k` | Active when `1 <= K < vocab_size` and `--temp > 0`. Use `20–50` to trim low-probability tails; leave `0` if using `--top-p` alone. |
| `--top-p` | `1.0` (off) | `f32` in `[0.0, 1.0]` | `SamplingParams.top_p` | Nucleus sampling (`< 1.0` with `--temp > 0`). Pair `--temp 0.7 --top-p 0.9` so sampling adapts to sharp vs flat distributions. |
| `--seed` | `0` | `u64` | `random::Key::new(seed)` | Philox-4x32-10 PRNG seed (folded per step). Set alongside `--temp > 0` for 100%-reproducible sampling across runs and GPU/CPU. |
| `--raw` | Off | Flag | Skip chat template | Pass for pre-formatted transcripts, completion prefixes, code FIM, or base models without chat tokens. |
| `--add-special` | Off | Flag *(requires `--raw`)* | `tok.encode(prompt, true)` | Prepends configured BOS/special tokens in `--raw` mode (refused without `--raw` to prevent double-BOS in chat mode). |
| `--adapter` | `None` | Path to adapter dir | `LoraAdapter::load_into` | Attaches a `rustmlx`, PEFT, or Unsloth LoRA adapter (incl. `modules_to_save` and 3-D or 2-D MoE expert adapters) on the fly. |
| `--attn` | `exact` | `exact`, `flash` | `model.attn_impl` (`AttnImpl`) | Keep `exact` for short prompts (`<= 4k`) and T2 baselines. Use `flash` above `~4k–8k` tokens to avoid `O(T^2)` score buffers and accelerate prefill/decode (`flash` refuses `--kv-window` + `--kv-quant` together, and `--kv-quant q4`). |
| `--kv-dtype` | `default` | `default`, `bf16`, `f16`, `f32` | `KvCacheConfig.store_dtype` | `default` stores KV in `bf16` on `f32`-activation models (GGUF) — halving KV RAM and speeding decode — and matches activation dtype on `bf16`/`f16` safetensors. Pass `f32` only for strict `f32` KV parity checks. Mutually exclusive with `--kv-quant` when setting 16-bit store on `f32` models. |
| `--kv-quant` | `none` | `none`, `q8` *(and experimental `q4`)* | `KvCacheConfig.quant` (`KvQuant`) | Group-64 affine KV quantisation. Pair `--kv-quant q8` with `--attn flash` at `16k–128k` context when `bf16` KV exceeds RAM (`2x` smaller than `bf16`, `4x` smaller than `f32`, near-zero PPL delta). `q4` is experimental (`exact` only). Refused on Qwen4 and Llama 4. |
| `--kv-window` | `None` (full) | `usize >= 1` | `KvCacheConfig.window` | Sliding-window ring KV cache (`O(window)` RAM). Use `2048–8192` paired with `--kv-sinks 4` for unbounded streams. Refused on Qwen4 and Llama 4. |
| `--kv-sinks` | `0` | `usize >= 0` *(needs `--kv-window` if `> 0`)* | `KvCacheConfig.sinks` | Pins the first `S` prompt tokens permanently before the sliding ring (`--kv-sinks 4` prevents StreamingLLM perplexity collapse after wrap-around). |
| `--prefill-chunk` | `None` (`512` if windowed) | `usize >= 1` | `KvCacheConfig.prefill_chunk` | Splits long prompts into `N`-token forward chunks (with atomic cache rollback on error). Use `1024–2048` on `8k–128k` prompts to bound intermediate buffers (`512` under tight RAM). |
| `--cpu` | Off (`Gpu`) | Flag | `Device::Cpu` | Runs the pure-Rust reference stream (`GPU == CPU` bit-for-bit). Use for small-model contract verification and debugging (too slow for multi-billion-parameter generation). |
| `RX_STATS=1` *(env)* | Unset | Any value | `model.kv_estimate` + `fusion_cache_stats()` | Set `RX_STATS=1` in the environment to print detailed KV memory breakdown (`bytes/tok`, `rows/layer`, `peak_bytes`) and Metal elementwise fusion cache hit rates. |

#### Inference CLI examples

```sh
# 1. Sampled chat generation with LoRA adapter
rustmlx generate \
  --adapter ./my-adapter --temp 0.7 --top-p 0.9 --top-k 40 --seed 7 \
  ./Qwen3-8B-Q4_K_M.gguf "Explain borrow checking with a short example." 256

# 2. Long-context (64k-128k) generation with Flash attention, 8-bit KV cache, and chunked prefill
RX_STATS=1 rustmlx generate \
  --attn flash --kv-quant q8 --prefill-chunk 2048 \
  ./Qwen3-8B-Q4_K_M.gguf "$(cat long_doc.txt)" 256

# 3. Bounded-memory streaming generation with a 4096-token sliding window + 4 attention sinks
rustmlx generate \
  --attn flash --kv-window 4096 --kv-sinks 4 --prefill-chunk 512 \
  ./Qwen3.5-9B "Summarise the key decisions:" 512
```

#### Inference & KV cache in Rust (`SamplingParams`, `KvCacheConfig`, `AttnImpl`)

```rust
use rustmlx::kvcache::{check_memory, KvCacheConfig, KvQuant, KvUse};
use rustmlx::random::{Key, SamplingParams};
use rustmlx::{nn::LlamaModel, AttnImpl, Device};

let mut model = LlamaModel::load("path/to/model", Device::Gpu)?;
model.attn_impl = AttnImpl::Flash;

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
# Throughput + memory benchmark at 131072 tokens with 4x YaRN scaling
rustmlx long-context bench ./Qwen3-8B-Q4_K_M.gguf 131072 32 --yarn 4 --attn flash --quant q8 --chunk 2048

# Needle-in-a-haystack retrieval check at 10% depth
rustmlx long-context needle ./Qwen3-8B-Q4_K_M.gguf haystack.txt 65536 --depth 0.1 --yarn 2 --attn flash --chunk 2048
```

- **Subcommands:** `bench <model> <context> [steps=32]`, `needle <model> <haystack.txt> <tokens>`, `exact <model> <text.txt> <tokens> [steps=3]` (verifies cached decode == fresh prefill and GPU == CPU bit-for-bit), `profile <model> <context> <chunk> [samples=8]`.
- **Mode flags:** `--window N`, `--sinks S`, `--chunk N`, `--quant q8|q4`, `--attn exact|flash`, `--yarn F` (applies YaRN RoPE scaling factor `F`, e.g. `4.0` to take a `32k` Qwen3 model to `128k`), `--yarn-orig N` (default `32768`), `--depth F` (`0.0..=1.0`, `needle` only, default `0.1`), `--save-prompt FILE` + `--prompt-only` (`needle` export for `llama-completion`), `--no-cpu` (`exact` GPU-only cache consistency check).

---

## 2. LoRA, QLoRA & adapter merging

`rustmlx::lora` uses one deterministic `f32` training engine for both **ordinary LoRA** (non-quantised `bf16`/`f16`/`f32` safetensors, including official Hugging Face `mlp.experts.{0..E}.*` and `mlx-lm` `switch_mlp.*` dense MoE) and **QLoRA** (MLX 4/8-bit safetensors and GGUF `Q8_0`/`Q4_K`/`Q6_K`/`IQ4_XS`/...). `lora_train` automatically detects the base storage and prints an upfront mode and memory banner.

### 2.1 `rustmlx lora-train` CLI reference

```sh
rustmlx lora-train [FLAGS] --out <adapter-dir> <model-dir-or.gguf>
```

| Parameter | Default | Accepted Values | Rust API Equivalent | When to use / Guidance |
|---|---|---|---|---|
| `<model-dir-or.gguf>` | *(required)* | Dense/MLX safetensors dir or `.gguf` | `LlamaModel::load` / `Gguf::open` | `bf16` safetensors dir => **ordinary LoRA** (exact HF base + `--save-merged`); MLX 4-bit or `.gguf` => **QLoRA** (`3x–4x` lower base RAM). Saved as `base_model_name_or_path`. |
| `--out` | *(required)* | Directory path | `adapter.save` / `save_peft` | Writes PEFT `adapter_config.json` + `adapter_model.safetensors`. |
| `--data` | Built-in 3-pair smoke set | JSONL path (`{"prompt": "...", "response": "..."}`) | Chat-wrapped `Batch` + `completion_mask` | Supply `--data` for real runs; wrapped in the model's chat format with loss masked strictly to assistant response + EOT tokens in file order. |
| `--steps` | `60` | `usize >= 0` | Loop count | AdamW updates (`1` step = `batch * accum` sequences). Start with `50–200` for style/format, `300–1000+` for broad instruction sets. |
| `--lr` | `1e-3` | Finite `f32` | `LoraTrainer::new(&m, lr, 0.0)` | `1e-3` suits tiny `r=8` smoke runs; on real datasets at `r=16..32`, prefer **`1e-4` to `3e-4`** (`5e-5` with `--train-norms` / `--train-lm-head`). |
| `--rank` | `8` | `usize >= 1` | `LoraConfig.r` | Low-rank `r`: `8` for lightweight style or tight RAM, **`16`** general default, `32–64` (with `--rslora`) for dense domain/code adaptation. |
| `--alpha` | `16.0` | Finite `f64 > 0.0` | `LoraConfig.alpha` | Scale numerator (`alpha / r`, or `alpha / sqrt(r)` with `--rslora`). Standard rule: **`alpha = 2 * rank`** (e.g. `--rank 16 --alpha 32`). |
| `--rslora` | Off | Flag | `LoraConfig.use_rslora = true` | Rank-stabilised scaling (`alpha / sqrt(r)`). Use whenever **`--rank >= 32`** or mixing wide rank disparities in `--rank-pattern`. |
| `--dropout` | `0.0` | `f64` in `[0.0, 1.0)` | `LoraConfig.dropout` | Bit-exact Philox training dropout (off at inference). Keep `0.0` on single-epoch runs; set **`0.05`–`0.1`** over multi-epoch `< 1,000`-row sets. |
| `--targets` | Smart per-model (`LoraConfig::for_model`) | `all-linear`, `attn`, `mlp`, `attn+mlp`, `experts`, `attn+experts`, `linear-attn`, or comma list (`q_proj,v_proj,...`) | `LoraConfig::parse_targets` | Default is **`all-linear`** (attention + FFN, plus Gated DeltaNet on Qwen3.5) on dense/hybrid models, and **`attn`** on MoE models. Use `q_proj,v_proj` for minimal RAM; on MoE, opt into **`attn+experts`** when FFN experts need domain adaptation. *(Mutually exclusive with `--mlp` / `--linear-attn`.)* |
| `--peft-experts` | Off | Flag | `adapter.save_peft(&out)` | **MoE expert interop:** Default `save` writes compact 3-D `mlp.switch_mlp.*` tensors. Pass `--peft-experts` to unstack into standard 2-D `mlp.experts.{0..E}.*` keys for Hugging Face `peft` and Unsloth (`rustmlx` loads both). |
| `--rank-pattern` | Empty | `KEY:R,...` (e.g. `down_proj:4,q_proj:16`) | `LoraConfig.rank_pattern` | Assign higher rank to high-leverage projections (`o_proj:32,down_proj:32`) and smaller rank elsewhere. Matched in insertion order by trailing dotted module components, matching PEFT. |
| `--alpha-pattern` | Empty | `KEY:A,...` (e.g. `down_proj:8,q_proj:32`) | `LoraConfig.alpha_pattern` | Pair with `--rank-pattern` to keep `alpha / r` constant across heterogeneously ranked modules. |
| `--layers` | All layers | `i` or `lo..hi`, comma-separated (`16..32` or `0,1,31`) | `LoraConfig.layers_to_transform` | Restricts suffix-matched targets to specific layers (like Unsloth's `finetune_last_n_layers`). Adapting `L/2..L` cuts backward compute and activation RAM while preserving early layers. |
| `--train-norms` | Off | Flag | `LoraConfig::with_all_norms(&m)` | Trains decoder RMSNorms (`input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm`, final `norm`) full-rank via `modules_to_save` `f32` masters (refused on Qwen3.5/Qwen4 zero-centred norms). |
| `--train-lm-head` | Off | Flag | `LoraConfig::with_lm_head()` | Trains an **untied dense** `lm_head` full-rank in `f32` via `modules_to_save` (refused if `lm_head` is tied or quantised). |
| `--modules-to-save` | Empty | Comma list (`norms,lm_head` or explicit norm names) | `LoraConfig.modules_to_save` | Fine-grained `modules_to_save` selector (e.g. `model.norm,lm_head`). Load via `LoraAdapter::load_into` / `generate --adapter`. |
| `--save-merged` | `None` | Output checkpoint dir | `lora::save_merged_checkpoint` | **Ordinary LoRA only (dense `bf16`/`f16`/`f32` dir):** After saving `--out`, atomically merges `W + (B @ A) * scale` (+ `modules_to_save` masters) into a standalone HF safetensors directory. Refused upfront on GGUF / MLX-quantised bases. |
| `--merged-dtype` | Base dtype | `bf16`, `f16`, `f32` *(requires `--save-merged`)* | `lora::parse_merge_dtype` | Converts dense decoder weights during `--save-merged` (`src_dir/config.json` is copied as-is; `rustmlx` reads dtypes from `.safetensors` headers). |
| `--batch` | `1` | `usize >= 1` | `Batch::new` size | Sequences per micro-batch (right-padded; causal masking guarantees bit-identical per-sequence logits vs batch-1). Use `2–4` when sequence lengths are uniform and GPU RAM permits. |
| `--accum` | `1` | `usize >= 1` | `trainer.step_accum` | Gradient accumulation micro-batches per AdamW update (`effective_batch = batch * accum`). Prefer **`--batch 1 --accum 8`** (or `--batch 2 --accum 4`) over `--batch 8` on long/variable-length sequences: only one micro-batch's activations live in memory at a time, with zero padding waste at `--batch 1`. |
| `--seed` | `0` | `u64` | `LoraConfig.seed` | Seeds Philox `A`-matrix initialisation and domain-separated training dropout. Same seed + flags + data => bit-identical loss curve and adapter SHA-256 on GPU and CPU. |
| `--mlp` / `--linear-attn` | Off | Legacy flags | `.with_mlp()` / `.with_linear_attn()` | Legacy shortcuts (`q/k/v/o` + MLP or linear-attn); prefer `--targets all-linear` or `--targets attn+mlp`. |
| `--cpu` | Off (`Gpu`) | Flag | `Device::Cpu` | Reference CPU execution for small-model unit verification (`GPU == CPU` bit-exact). |

### 2.2 `rustmlx lora-merge` CLI reference

Use `rustmlx lora-merge` to merge any saved `rustmlx`, Hugging Face PEFT, or Unsloth adapter into a non-quantised dense (`bf16`/`f16`/`f32`) safetensors base checkpoint — including **merging a QLoRA adapter into its matching `bf16` Hugging Face base model**:

```sh
rustmlx lora-merge [--cpu] [--dtype bf16|f16|f32] --base <base-model-dir> --adapter <adapter-dir> --out <merged-model-dir>
```

| Parameter | Default | Accepted Values | Guidance |
|---|---|---|---|
| `--base <dir>` or `<dir>` | *(required)* | Dense `bf16`/`f16`/`f32` safetensors dir | Dense, hybrid Qwen3.5 (including multimodal `model.visual.*` passthrough), or dense MoE (HF `mlp.experts.{0..E}.*` or `mlx-lm` `mlp.switch_mlp.*`, preserving the source layout). Refuses quantised/GGUF bases fail-closed. |
| `--adapter <dir>` | *(required)* | Adapter directory | Accepts plain LoRA, `rslora`, `rank_pattern`/`alpha_pattern`, `layers_to_transform`, `modules_to_save`, 3-D `switch_mlp`, and 2-D PEFT `experts.{0..E}` MoE adapters. |
| `--out <dir>` | *(required)* | Output directory | Crash-safe atomic write (`config.json`, tokenizer/processor metadata, single `model.safetensors` or 4 GiB shards + `model.safetensors.index.json`). |
| `--dtype` | Keep base dtype | `bf16`, `f16`, `f32` | Keep default (`None`) for `bf16 -> bf16`; pass `--dtype bf16` when compacting an `f32` base (`config.json` is copied verbatim from `--base`). |
| `--cpu` | Off (`Gpu`) | Flag | Bit-exact CPU merge stream. |

#### LoRA / QLoRA / Merge Rust API example

```rust
use rustmlx::lora::{completion_mask, estimate_memory, save_merged_checkpoint, Batch, LoraAdapter, LoraConfig, LoraTrainer};
use rustmlx::{nn::LlamaModel, Device, Dtype};

let mut model = LlamaModel::load("path/to/bf16-model", Device::Gpu)?;
let cfg = LoraConfig {
    r: 16,
    alpha: 32.0,
    dropout: 0.05,
    use_rslora: false,
    seed: 42,
    ..LoraConfig::for_model(&model.config) // all-linear on dense/hybrid, attn on MoE
};
let mem = estimate_memory(&model, &cfg)?;
println!("mode: {}, trainable: {}", if mem.is_qlora { "QLoRA" } else { "LoRA" }, mem.total_trainable_elements);

let adapter = LoraAdapter::new(&model, cfg)?;
adapter.install_into(&mut model)?; // installs modules_to_save (if any) and sets model.adapter
let mut trainer = LoraTrainer::new(&model, 2e-4, 0.0)?; // lr, weight_decay

let batch = Batch::new(vec![(tokens, completion_mask(prompt_len, tokens.len()))], pad_id)?;
let stats = trainer.step_batch(&mut model, &batch)?;
model.adapter.as_ref().unwrap().save("my-adapter")?; // or .save_peft("my-adapter") for 2-D MoE PEFT keys

// Merge into a standalone BF16 Hugging Face checkpoint (clears model.adapter = None):
let ad = LoraAdapter::detach_from(&mut model)?.unwrap();
save_merged_checkpoint(&mut model, &ad, "path/to/bf16-model", "merged-model", Some(Dtype::BF16))?;
```

---

## 3. Full-parameter dense fine-tuning (`rustmlx full-train`)

`rustmlx::finetune::FullTrainer` and `rustmlx full-train` update every dense decoder parameter via `f32` master weights (`peak = 32*N + model_bytes + trainable_bytes`, checked upfront against 90% of Metal's working set) and export a crash-safe HF safetensors directory. Supports dense `bf16`/`f16`/`f32` Llama, Qwen2/2.5, DeepSeek-R1-Distill-Qwen, Qwen3, and dense hybrid Qwen3.5 (preserving multimodal `model.visual.*` / `mtp.*` passthrough weights).

```sh
rustmlx full-train \
  --steps 50 --lr 1e-5 --weight-decay 0.01 --freeze-embed --batch 1 --accum 8 \
  --data train.jsonl --out ./ft-checkpoint ./Qwen3.5-0.8B
```

| Parameter | Default | Accepted Values | Rust API Equivalent | When to use / Guidance |
|---|---|---|---|---|
| `<model-dir>` | *(required)* | Dense `bf16`/`f16`/`f32` safetensors dir | `LlamaModel::load` | Use on `0.5B–8B` dense models when RAM holds `~36 B/param` (`~29 GiB` for 0.8B) and you want unconstrained full-rank updates across every matrix and norm. (For MoE or quantised bases, use `lora-train`.) |
| `--out` | *(required)* | Output checkpoint dir | `finetune::save_checkpoint` | Writes un-fused HF safetensors (auto-sharded at 4 GiB) + tokenizer/config metadata. |
| `--data` | Built-in 3 pairs | JSONL (`prompt` / `response`) | `Batch` + `completion_mask` | Same deterministic JSONL chat format as `lora-train`. |
| `--steps` | `20` | `usize >= 0` | Loop count | Keep modest (`20–200`) on small datasets; full fine-tuning converges faster per step than LoRA. |
| `--lr` | `1e-5` | Finite `f32 >= 0.0` | `FullTrainConfig.lr` | **10x–30x lower than LoRA:** use `5e-6..2e-5` (`1e-5` default) to avoid representation drift (`trainer.opt.lr` is mutable per step in Rust). |
| `--weight-decay` | `0.0` | Finite `f32 >= 0.0` | `FullTrainConfig.weight_decay` | Decoupled AdamW decay; set **`0.01`** on multi-epoch runs. |
| `--freeze-embed` | Off | Flag | `FullTrainConfig.freeze_embed` | Freezes `embed_tokens.weight` (+ tied `lm_head`). Recommended on 152k–248k-vocab models: saves `10–25+ GiB` of `f32` master/AdamW RAM and prevents rare-token drift. |
| `--batch` / `--accum` | `1` / `1` | `usize >= 1` | `step_batch` / `step_accum` | Prefer `--batch 1 --accum 4..8` to minimise activation RAM alongside `f32` masters. |
| `--cpu` | Off (`Gpu`) | Flag | `Device::Cpu` | Bit-exact CPU reference for tiny synthetic tests (`GPU == CPU`). |
| *Rust API only* | `None` (90% working set) | `Option<u64>` | `FullTrainConfig.memory_budget_bytes` | Override the automatic 90% working-set cap when co-scheduling processes. |

---

## 4. Quantisation & Hugging Face to GGUF conversion (`rustmlx quantize`)

`rustmlx quantize` (`examples/quantize`) converts dense Hugging Face safetensors directories (`LlamaForCausalLM`, `Qwen2ForCausalLM`, `Qwen3ForCausalLM`, including checkpoints exported by `lora-merge` or `full-train`) to GGUF and quantises dense GGUF/HF models into block-quantised GGUF files **byte-for-byte identical** to `llama.cpp`'s `llama-quantize`.

```sh
# Convert a merged BF16 Hugging Face checkpoint directly to Q4_K_M GGUF (with optional imatrix)
rustmlx quantize --type q4_k_m --input ./merged-model --output ./merged-q4_k_m.gguf --imatrix ./imatrix.gguf
```

| Parameter | Default | Accepted Values | Rust API Equivalent | When to use / Guidance |
|---|---|---|---|---|
| `--type` | *(required)* | `q4_k_m` (`q4_k`), `q4_k_pure`, `q6_k`, `q8_0`, or HF-only `bf16`, `f16`, `f32` | `QuantType` / `ConvertOptions.outtype` | **`q4_k_m`** (`Q4_K` + `Q6_K` on `attn_v`/`ffn_down`, `~4.8 bpw`): best speed/RAM trade-off. **`q6_k`** (`~6.6 bpw`): near-fp16 fidelity. **`q8_0`** (`~8.5 bpw`): reference quant & QLoRA base. **`q4_k_pure`**: uniform `Q4_K`. **`bf16`/`f16`/`f32`**: lossless HF -> float GGUF. |
| `--input` | *(required)* | Dense `.gguf` or HF safetensors dir | `quantize_gguf` / `convert_hf_dir` | Float (`F32`/`F16`/`BF16`) `.gguf` or dense HF dir (streams & removes `.convert-tmp.gguf` automatically for quantised `--type`). |
| `--output` | *(required)* | Output `.gguf` path | Output file | Refuses in-place overwrite of `--input` or source shards; deletes partial output on error. |
| `--imatrix` | `None` | `llama-imatrix` `.gguf` or `.dat` | `QuantizeOptions.imatrix` | Importance weighting (quant types only). Recommended for **`q4_k_m` / `q4_k_pure`** on `<= 8B` or reasoning models to protect outlier channels. |
| `--name` | Auto-derived | String | `ConvertOptions.name` | `general.name` override for HF dirs (auto-derived from model card, `config.json`, or dir name; pass explicitly if `--input .`). |
| `--pre` | Auto-fingerprinted | `llama-bpe`, `qwen2` | `ConvertOptions.pre_tokenizer` | Fallback GGUF `tokenizer.ggml.pre` label only if custom HF regex SHA-256 is unknown. |
| `--threads` | All CPU cores | `usize >= 1` | `QuantizeOptions.threads` | Host encoder threads; output GGUF bytes are identical for any `--threads`. |

*(In Rust, `rustmlx::quantize(&weight_2d, group_size, bits)` also encodes in-memory MLX affine 4-bit or 8-bit `(wq, scales, biases)` tensors for `group_size` in `{32, 64, 128}`.)*

---

## 5. Perplexity, KL-divergence evaluation & benchmarks

### 5.1 `rustmlx eval-ppl` CLI reference

`rustmlx eval-ppl` (`examples/eval_ppl`) implements `llama-perplexity`'s exact chunked scoring method plus full-vocabulary `f64` and `llama-perplexity`-compatible `u16`-coded KL divergence (`docs/EVAL.md`):

```sh
# 1. Save exact reference logits on WikiText-2 (8k context)
rustmlx eval-ppl -m model.gguf -f wikitext-2-raw/wiki.test.raw -c 8192 --attn exact --kv-dtype bf16 --save-logits exact.rxlogit

# 2. Measure PPL, mean/p99/max KLD, and top-1 agreement of Flash + Q8 KV against the exact base
rustmlx eval-ppl \
  -m model.gguf -f wikitext-2-raw/wiki.test.raw -c 8192 --attn flash --kv-quant q8 \
  --kl-divergence-base exact.rxlogit --kl-divergence
```

| Parameter | Default | Accepted Values | Guidance & Interactions |
|---|---|---|---|
| `-m`, `--model` | `None` | `.gguf` file | Model to evaluate (mutually exclusive with `--logits`). |
| `--logits` | `None` | Saved `_logits_` or `RXLOGIT1` file | Score pre-saved logits offline without loading a model (mutually exclusive with `-m` and KV/`--attn` flags). |
| `-f`, `--file` | `None` | Corpus text file | Required for PPL unless `--tokens-from` or `--kl-divergence` provides tokens from a saved base file. |
| `-c`, `--ctx-size` | `512` | `usize >= 4` | Context window per disjoint chunk (scores the second half `c/2 .. c-1`). Use `512` for standard `llama.cpp` comparisons, `4096–8192` to evaluate long-context KV modes. |
| `--chunks` | All chunks | `usize >= 1` | Cap evaluated chunks (e.g. `--chunks 10` for quick 3-minute quality checks before a full corpus run). |
| `--save-logits` | `None` | Output path | Saves lossless raw-`f32` `RXLOGIT1` logits + tokens for exact internal KLD A/B comparisons. |
| `--kl-divergence-base` | `None` | File path | Without `--kl-divergence`: writes a `llama-perplexity` `_logits_` base file. With `--kl-divergence`: reads `_logits_` or `RXLOGIT1` as the ground-truth distribution. |
| `--kl-divergence` | Off | Flag *(needs `--kl-divergence-base`)* | Reports PPL, KLD (mean, median, p90, p99, max), RMS `Δp`, and top-1 agreement (`>= 100` scored tokens). |
| `--tokens-from` | `None` | `_logits_` / `RXLOGIT1` file | Reuses exact token IDs and `n_ctx` from a saved file in plain PPL mode. |
| `--per-token` | `None` | Output TSV path | Writes `kld\tdp` per scored token in `--kl-divergence` mode. |
| `--attn`, `--kv-dtype`, `--kv-quant`, `--kv-window`, `--kv-sinks`, `--prefill-chunk` | Cacheless `f32` if *none* passed | Same values as `generate` | **Key detail:** With *none* passed, `eval-ppl` runs cacheless `hidden_states` (`f32` unrounded K/V). Passing *any* KV or `--attn` flag switches to cached `LlamaModel::forward` to isolate `bf16`/`f16`/`q8` KV, window, or `flash` KLD. |
| `--cpu` | Off (`Gpu`) | Flag | Runs evaluation on the CPU reference stream. |

### 5.2 Benchmark & diagnostic tools (`examples/`)

| Example | Command Arguments & Flags | Purpose & Environment Knobs |
|---|---|---|
| `device_info` | *(no flags)* | Prints GPU name, `max_buffer_length`, `recommended_working_set`, `physical_memory`, and pool cap. |
| `bench_decode` | `<model> [steps=50] [context=20] [--profile] [--trace] [--timeline] [--attn=exact\|flash] [--kv-dtype=bf16\|f16\|f32\|default]` | Single-token decode `tok/s`, GPU vs wall ms, dispatches, and `logits hash` (`--profile` kernel breakdown; `--trace` dispatch order; `--timeline` cmdbuf floor). |
| `bench_prefill` | `<model> [lengths=512,2048,8192] [reps=3] [--profile] [--pool-gib=N]` | Prompt prefill `tok/s` across lengths (`--pool-gib=N` pool cap; `BENCH_VERBOSE=1` build vs eval ms). |
| `bench_long` | `<model> <context> [steps=32] [--window N] [--sinks S] [--quant q8\|q4] [--kv-dtype bf16\|f16\|f32] [--chunk N=2048] [--attn exact\|flash] [--yarn F]` | End-to-end 32k–128k+ prefill + decode benchmark (`BENCH_PROFILE=1` kernel breakdown, `BENCH_PER_CHUNK=1` per-chunk timing). |
| `peft_logits` | `[--cpu] <model-dir> <tok,tok,...> [out.json]` | Dumps raw logits JSON (`store_dtype = activation_dtype`) for `scripts/peft_reference.py`. |
| `flash_quality` / `kv_quality` / `qmm_quality` | `flash_quality <model> [n=100]`<br>`kv_quality <dir> <txt> [tokens=4096] [--quant q8\|q4] [--group 32\|64] [--window N] [--sinks S] [--new N=100]`<br>`qmm_quality <mlx-dir> [layers=0,17,35]` | Numerical closeness checks: teacher-forced KLD & greedy agreement of `Flash` vs `Exact`, `KvCacheConfig` vs full cache (`KVQ_DEBUG=1`), and 256-seg `qmatmul` vs `f64`. |
| Kernel micro-benches | `bench_flash [H] [Hkv] [reps] [--depth=d1,d2] [--flash-only] [--f32]` (`BENCH_HASH=1`)<br>`bench_attn_stages [tk,...] [--tq N] [--heads H] [--kv-heads Hk] [--dim D] [--scratch-mib M \| --rows a,b] [--pv big,small] [--passes P] [--dtype f32\|bf16]`<br>`bench_kv_attention [N,...] [reps]` · `bench_matvec [M] [NxK,...]` · `bench_qmatvec` · `bench_matmul` · `bench_gguf` · `phase1 [iters]` | Isolated Metal kernel throughput, dispatch-rule checks, and `GPU == CPU` smoke testing. |

---

## 6. Residual-stream steering (`rustmlx steer` & `rustmlx::steer`)

Fit a frozen orthogonal Procrustes map (`f64` two-sided Jacobi SVD on host, validated and stored as `f32` safetensors, dense `[D_out, D_in]` or QR-factored `U [D_out, r], V [D_in, r]`) between two layers or two models and blend mapped donor residuals into a recipient's post-block residual stream (`docs/FP_CONTRACT_STEER.md`, `docs/STEER_RESULTS.md`; zero graph/dispatch cost when `model.steer` is `None`).

```sh
# 1. Same-model identity ceiling at ~85-90% depth (e.g. layer 20-22 of 24, 30-32 of 36, 42-44 of 48)
rustmlx steer --mode identity --model <model> --layer 32

# 2. Cross-layer alignment with GPU == CPU bit-exact verification
rustmlx steer --mode cross-layer --model <model> --donor-layer 30 --recip-layer 32 --verify-cpu

# 3. Cross-model alignment (sequentially loads donor, frees pool, loads recipient, and saves map)
rustmlx steer \
  --mode cross-model --donor <donor> --recip <recip> --donor-layer 32 --recip-layer 28 \
  --calib prompts.txt --eval heldout.tsv --alphas 0.0,0.5,0.75,1.0 --save-map map.safetensors
```

### `steer_poc` CLI & `ProcrustesConfig` parameter reference

| Parameter | Default (`steer_poc`) | Accepted Values | Rust API Equivalent | When to use / Guidance |
|---|---|---|---|---|
| `--mode` | *(required)* | `identity`, `cross-layer`, `cross-model` | Fit & tap workflow | Start with `identity` to confirm your chosen recipient layer (`~85–90%` depth) carries strong next-token signal (`> 90%` top-1 ceiling), then run `cross-layer` or `cross-model`. |
| `--model` / `--layer` | `None` | Path / `0..num_layers` | `LlamaModel` + tap index | `--model` is used by `identity` and `cross-layer`; `--layer` by `identity`. |
| `--donor`, `--recip`, `--donor-layer`, `--recip-layer` | `None` | Paths / `0..num_layers` | `hidden_states_at` & `ResidualSteer.layer` | Used by `cross-model` (`--donor-layer`/`--recip-layer` also by `cross-layer`). Pick layers at **~85%–92% depth** on both models where factual/semantic representations peak before final unembedding. |
| `--calib` / `--eval` | Built-in 160-stem starter & 24-row eval | 1/2-col TSV (`--calib`), 1/3/4-col TSV (`--eval`) | Calibration `[N, D]` matrices | 160 prompts suffice for smoke tests or `D <= 1024`; for `D = 2560–5120`, supply **`1,000–2,000+` diverse prompts** via `--calib` so held-out captured variance clears `>= 0.80`. Verbatim calib/eval overlap is refused unless `--allow-overlap`. |
| `--scale` | `norm` *(API default: `None`)* | `norm` (`NormRatio`), `ls` (`LeastSquares`), `none` | `ProcrustesConfig.scale` (`ScaleMode`) | **Prefer `norm` (`ScaleMode::NormRatio`)** across different depths or models so residual RMS norms match before blending (`ls` shrinks vectors when subspace correlation `< 1`). |
| `--centered` / `--uncentered` | `--centered` | Bare flags | `ProcrustesConfig.centered` | Keep `--centered` (`true`) so mean offsets (`mu_x`, `mu_y`) are subtracted before rotation and re-added in recipient space. |
| `--proper` / `--no-proper` | `--proper` *(API default: `false`)* | Bare flags | `ProcrustesConfig.proper_rotation` | Enforces `det(R) = +1` (`SO(D)`) on square full-rank maps, avoiding reflection axes. |
| `--rank` | Auto (`None`) | `usize >= 1` (`<= min(N, D_in, D_out)`) | `ProcrustesConfig.rank` | Auto-selects QR-factored `U, V` when `N < min(D_in, D_out)`. Set `--rank 256..1024` explicitly to compress `.safetensors` maps or regularise small-`N` fits on wide models. |
| `--alphas` | `0.0,0.25,0.5,0.75,1.0` | Comma-separated `f32`s | `SteerOp::BlendTarget { target, alpha }` | Blend strength (`0.0` = baseline, `1.0` = full replacement); **`0.5–0.85`** typically balances donor injection against fluency. |
| `--save-map` / `--load-map` | `None` | `.safetensors` path | `map.save` / `ProcrustesMap::load` | Save or reuse a fitted map (with `FitAudit` metadata and orthogonality check) without reloading the donor. (Mutually exclusive; refused in `identity`.) |
| `--add-special`, `--donor-add-special`, `--recip-add-special` | `false` | Bare or `=true\|false\|1\|0` | `Tokenizer::encode(_, add_sp)` | Enable per side when pairing a BOS-expecting GGUF/Llama model with a no-BOS ChatML/Qwen model so prompt token alignments match. |
| `--top-k`, `--seed`, `--mismatch-shift`, `--bench-iters`, `--attn`, `--verify-cpu`, `--cpu` | `10`, `0`, `1`, `5`, `exact`, `false`, `Gpu` | Evaluation & control flags | `random_matched`, `Device` | Controls top-K logit overlap width, seeded random-orthogonal (`R_rand`) and cyclic-mismatch negative controls (both should stay near `0%` flips), latency benchmark iterations, and live `GPU == CPU` bit-identity verification (`--verify-cpu`). |

```rust
use rustmlx::steer::{PositionTarget, ProcrustesConfig, ProcrustesMap, ResidualSteer, ScaleMode, SteerOp};

let cfg = ProcrustesConfig { scale: ScaleMode::NormRatio, proper_rotation: true, ..Default::default() };
let (map, _fit) = ProcrustesMap::fit_arrays(&x_calib, &y_calib, &cfg)?;
map.save("map.safetensors")?; // reload later via ProcrustesMap::load("map.safetensors", Device::Gpu)?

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
  - **`SteerOp::BlendTarget` (cross-model or cross-layer donor transfer, any `D_in -> D_out`):** Use when a larger, less-quantised, or domain-specialist donor (`~85%–92%` depth) carries stronger next-token signal on a prompt and you want to inject it (`alpha = 0.5–0.85`) with zero gradient steps and `+0.07–0.17 ms` GPU latency.
  - **`SteerOp::Transform` (standalone in-place Procrustes rotation, `D_in == D_out`):** Use when aligning a model's own late-layer coordinate frame (`s · (x - mu_x) R^T + mu_y` with `--proper` `det(R) = +1` and `--scale norm`) across checkpoints or depths without running a donor model at serving time.
  - **Dense vs. QR-factored Procrustes (`--rank`):** Full-rank dense fits automatically when `N_calib >= min(D_in, D_out)` (`1,100+` prompts at `D = 1024`); QR-factored `U, V` engages automatically when `N_calib < min(D_in, D_out)` (or set `--rank 256..1024` on `D = 2560–5120` to regularise noisy directions and shrink `.safetensors` maps).
- **What to expect (24 held-out factual swaps, random `R_rand` & mismatch controls at `0.0%`, [STEER_RESULTS.md](docs/STEER_RESULTS.md)):**
  - **Same-family dense -> dense** (`Qwen3-VL-4B -> 8B`, `2560 -> 4096`): scaling `--calib` from `160 -> 1,800` prompts raises held-out captured variance `0.59 -> 0.94 / 0.87`, moving donor answers from median rank `195 -> 4` (**29.2% top-1 flips** vs `4.2%` at 160 prompts).
  - **Same-model cross-layer & ceiling** (`0.8B L20 -> L22`): **37.5% top-1 flips** (median rank `63 -> 2.0`); `30B-A3B @ L44` identity ceiling hits **91.7%** (`22/24`).
  - **Cross-architecture MoE -> dense** (`30B-A3B @ L44 -> 4B/8B @ L32`): moves target rank `~200 -> ~27` (**8.3%–12.5% top-1 flips**).
- **When NOT to use steering (use `rustmlx lora-train` instead):**
  - Cross-family / cross-vocabulary pairs (`248k`-vocab hybrid -> `152k`-vocab dense improves median rank `231 -> 30` without reliable top-1 flips) or calibration sets whose held-out captured variance stays `< 0.80`.
  - Multi-layer circuit adaptation, permanent standalone deployment of new skills without a hook, batched inference (`batch > 1`), or `Qwen4` 4-stream hyper-connection models (refused fail-closed).

---

## 7. Runtime, memory pool & profiling API (`rustmlx` & `rustmlx::alloc`)

| API Function / Type | Default / Behaviour | When to use |
|---|---|---|
| `Device::Gpu` / `Device::Cpu`, `array.on(dev)` | Explicit device per constructor; zero-copy unified-memory transfer | Run workloads on `Device::Gpu`; switch any tensor/test to `Device::Cpu` to verify bit-exactness against `crates/reference`. |
| `rustmlx::verify_fp_contract()` / `rustmlx::device_info()` | Probes FTZ, RNE, FMA, owned `exp`/`log`, and Metal buffer caps | Call at startup to log GPU caps (`max_buffer_length`, `recommended_working_set`) and verify contract compliance. |
| `rustmlx::eval(&[&a])` / `rustmlx::eval_with(roots, EvalOptions { fuse })` | Lazy DAG eval with MSL elementwise fusion (`fuse: true` default) | Materialise lazy arrays at step boundaries; toggle `fuse: false` to benchmark unfused vs fused dispatches (bits identical). |
| `alloc::set_max_cached_bytes(bytes)` / `max_cached_bytes()` / `clear_cache()` | Default idle pool cap `min(4 GiB, RAM / 16)` | Raise (e.g. `8 << 30`) on heavy multi-chunk prefills if eviction churn appears; call `clear_cache()` between sequential model loads. |
| `alloc::live_bytes()`, `peak_bytes()`, `reset_peak()`, `cached_bytes()` | Page-accurate unified-memory accounting | Call `reset_peak()` before a loop and read `peak_bytes()` after to report exact live buffer high-water marks. |
| `alloc::set_kernel_profile(true)` / `kernel_profile()` / `set_kernel_trace(true)` | Metal command-buffer GPU timestamps (`gpu_seconds()`, `dispatches()`, `barriers()`) | Profile kernel bottlenecks without Xcode (`kernel_profile()` drains `(class, count, gpu_secs)` sorted by GPU time). |
| `rustmlx::fusion_cache_stats()` / `plan_cache_stats()` / `clear_kernel_cache()` | Generated Metal pipeline & execution-plan cache counters | Confirm steady-state decode/training steps hit cached plans (`0` recompiles per step after warmup). |

---

## Guides & specifications

- [Inference & long context](docs/inference.md) — loading safetensors and GGUF, KV cache modes, memory limits, troubleshooting
- [LoRA, QLoRA & merging](docs/lora.md) — ordinary `bf16` LoRA vs QLoRA, choosing `r`/`alpha`/targets, batching, `lora_merge`, full dense fine-tuning
- [Unsloth and PEFT interop](docs/unsloth.md) & [PEFT technical reference](docs/LORA_INTEROP.md) — exchanging adapters and merged checkpoints with Hugging Face `peft` and Unsloth
- [Mixture of experts](docs/moe.md) — MoE safetensors (`switch_mlp` & HF `experts.{0..E}`) and GGUF loading, routing, and MoE LoRA / QLoRA
- [Hybrid linear attention](docs/LINEAR_ATTENTION.md) — Qwen3.5 `GatedDeltaNet` recurrence, memory checkpointing, and LoRA backward
- [Quantising models](docs/quantize-guide.md) & [Safetensors -> GGUF](docs/QUANTIZE_SAFETENSORS.md) — `llama-quantize`-identical GGUF encoding and `imatrix` weighting
- [Residual-stream steering](docs/STEER_RESULTS.md) — orthogonal Procrustes alignment experiments, scaling curves, and latency
- [Output quality vs llama.cpp](docs/EVAL.md) — perplexity and KL-divergence methodology and measurements
- [The bit-exact contract](docs/contract.md) & [Full FP specification](docs/FP_CONTRACT.md) — T1–T3 floating-point rules and companion contracts
- [Developing rustmlx](docs/developing.md), [Roadmap](docs/ROADMAP.md) & [Next plan](docs/PLAN_NEXT.md) — crate architecture, engineering rules, and benchmarks
