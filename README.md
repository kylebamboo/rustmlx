# rustmlx

A pure-Rust, zero-dependency ML runtime for Apple silicon (Metal) with a **bit-exact** contract:
every GPU kernel equals a pure-Rust CPU reference bit for bit across inference, calibration, and
training. Loads Llama, Mistral, DeepSeek-R1-Distill-Qwen, and Qwen models (dense, hybrid
linear-attention, and sparse MoE) from Hugging Face / MLX safetensors or single/multi-shard GGUF
files; runs 128k+ inference; fine-tunes ordinary LoRA, QLoRA, and full-parameter checkpoints;
collects `imatrix` activation stats; exports HF safetensors or `llama-quantize`-identical GGUFs;
evaluates perplexity/KLD; and runs orthogonal Procrustes residual-stream steering.

## Install and quick start

Requires Apple silicon (macOS with Metal) and a recent stable Rust toolchain. Zero external crates.

```sh
git clone https://github.com/kylebamboo/rustmlx.git && cd rustmlx
cargo install --path crates/rustmlx   # or: cargo build --release (-> ./target/release/rustmlx)
rustmlx device-info                   # verify GPU working set & FP contract
```

*(Every `rustmlx <cmd>` also runs via `cargo run --release -p rustmlx -- <cmd> ...` or `--example <cmd_snake_case> -- ...`.)*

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

Training data (`--data train.jsonl`) is one `{"prompt": "...", "response": "..."}` JSON object per line (auto-wrapped in the model's chat template, training only on assistant response tokens; omit `--data` for a 3-pair smoke run):

```sh
# QLoRA with gradient accumulation, dropout & cosine decay (add --targets attn+experts on MoE)
rustmlx lora-train --rank 16 --alpha 32 --lr 2e-4 --lr-schedule cosine --warmup-steps 10 \
  --min-lr 2e-5 --dropout 0.05 --batch 1 --accum 8 --steps 100 --data train.jsonl --out adapter model.gguf

# Full-parameter dense fine-tuning (bf16/f16/f32 safetensors, f32 master weights)
rustmlx full-train --lr 1e-5 --lr-schedule cosine --warmup-steps 5 --weight-decay 0.01 \
  --freeze-embed --batch 1 --accum 8 --steps 50 --data train.jsonl --out ft-model bf16-model-dir
```

---

## Supported models & formats

| Capability | Supported |
|---|---|
| **Dense architectures** | Llama / Llama 3, Mistral, Qwen2 / Qwen2.5, DeepSeek-R1-Distill-Qwen (7B / 14B), Qwen3 (incl. `Qwen3-VL` text decoder) |
| **Hybrid linear attention** | Qwen3.5 & Qwen3.5-MoE (`GatedDeltaNet` + gated partial-RoPE attention + zero-centred RMSNorm; safetensors & GGUF; [details](docs/LINEAR_ATTENTION.md)) |
| **Sparse MoE architectures** | Qwen2-MoE (gated shared expert), Qwen3-MoE, Qwen3.5-MoE (`qwen3_5_moe` safetensors & `qwen35moe` GGUF), Qwen4-35B-A3B (`qwen4exp` GGUF: 4-stream hyper-connections, QSA lightning indexer, demand-paged 160M-row N-gram PLE, [contract](docs/FP_CONTRACT_QWEN4.md)), Llama 4 Scout / Maverick (`llama4` GGUF: iRoPE 8192-chunk + NoPE temp-scaled attention, `rope_freqs`, sigmoid pre-input routing, ungated shared expert, [contract](docs/FP_CONTRACT_LLAMA4.md)) |
| **Safetensors & tokenizers** | Dense `f32`/`f16`/`bf16` (single, HF-indexed, or `mlx-lm` shards); MoE in HF 2-D (`experts.{0..E}.*`), v5 fused 3-D (`experts.gate_up_proj`), and `mlx-lm` 3-D (`switch_mlp.*`); MLX affine 4/8-bit (`group_size` 32/64/128); byte-level BPE `tokenizer.json` with built-in zero-crate Unicode 16.0 NFC |
| **GGUF layouts & quants** | Single and multi-shard (`*-00001-of-0000N.gguf`); pre-tokenizers `llama-bpe`/`llama3`, `llama4`, `qwen2`, `qwen35`, `qwen4`, `deepseek-r1-qwen`; types `F32`, `F16`, `BF16`, `Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `Q3_K`, `Q2_K`, `Q5_0`, `Q5_1`, `Q4_0`, `Q4_1`, `IQ4_NL`, `IQ4_XS` |
| **RoPE, precision & long context** | Split-half & partial RoPE; `default`, `linear`, `dynamic`, `llama3`, `yarn` scaling; default `bf16` KV (`f32`/`f16` opt-in), `q8` (and exp. `q4`) KV, sliding-window + sinks, chunked prefill with resident scratch, Flash attention, opt-in `--f32-residual`, and opt-in `--matmul split-k` |
| **Training, `imatrix` & export** | Ordinary LoRA (`bf16`/`f16`/`f32`), QLoRA (MLX 4/8-bit & GGUF), MoE `attn` / `experts` / `shared-expert` LoRA (`3-D switch_mlp` or `2-D PEFT`), checkpointed chunked cross-entropy (152k–248k vocabs), warmup + cosine/linear LR schedules, Philox dropout, `modules_to_save`, `lora-merge`, `full-train`, native `imatrix`, and `llama-quantize`-identical GGUF export (`Q8_0`, `Q6_K`, `Q5_K_M`/`S`, `Q4_K_M`, `Q3_K_M`/`S`, `Q5_1`, `Q5_0`, `Q4_0`, `BF16`, `F16`, `F32`) |
| **Steering** | Frozen orthogonal Procrustes residual-stream steering (`identity`, `cross-layer`, `cross-model`; dense or QR-factored, zero overhead when `steer: None`; [contract](docs/FP_CONTRACT_STEER.md), [results](docs/STEER_RESULTS.md)) |

---

## Which tool & parameter combination should I choose?

| Goal / Scenario | Recommended Tool & Flags | Why this combination works best |
|---|---|---|
| **Fast, deterministic chat / QA** | `rustmlx generate <model> "<prompt>" 256` | Defaults (`--temp 0`, `--attn exact`, `bf16` KV cache) give greedy, reproducible decoding with near-lossless `bf16` KV memory savings. |
| **Natural, reproducible creative writing or reasoning** | `rustmlx generate --temp 0.7 --top-p 0.9 --top-k 40 --seed 42 <model> "<prompt>" 512` | Combines temperature (`0.6` for R1/Qwen3 thinking, `0.7–0.9` for chat/writing) with top-k and nucleus filtering; Philox RNG guarantees identical output on GPU and CPU. |
| **32k–128k long context (full document recall)** | `rustmlx generate --attn flash --kv-quant q8 --prefill-chunk 2048 <model> "<prompt>" 256` | `--attn flash` avoids `O(T^2)` score buffers, `--kv-quant q8` halves KV RAM vs `bf16` (`< 0.01` KLD), and `--prefill-chunk 2048` bounds transient activation peaks. |
| **Unbounded chat / tight RAM budget** | `rustmlx generate --attn flash --kv-window 4096 --kv-sinks 4 --prefill-chunk 512 <model> "<prompt>" 1024` | Caps KV memory permanently to `sinks + window` tokens while keeping the first 4 sink tokens anchored so attention stays well-conditioned after wrap-around. |
| **Extra precision on `BF16`/`F16` GGUF hybrids or small-batch dense prefill speed** | `rustmlx generate --f32-residual --matmul split-k <bf16-or-f16.gguf> "<prompt>" 256` | `--f32-residual` keeps residual accumulation in `f32` while reading 16-bit GGUF weights zero-copy (helpful on gated-attention Qwen3.5); `--matmul split-k` parallelises tall-`K` dense matmuls at `M <= 64`. |
| **Fine-tuning to merge, ship to HF/vLLM/GGUF, or compare to PEFT/Unsloth** | **Ordinary LoRA** on `bf16` safetensors:<br>`rustmlx lora-train --rank 16 --alpha 32 --lr 2e-4 --lr-schedule cosine --warmup-steps 10 --steps 100 --data train.jsonl --out ad --save-merged merged <bf16-dir>` | Exact `bf16` weights + smooth warmup/cosine decay; merges `W + (B @ A) * scale` into a standalone `bf16` HF checkpoint ready for `imatrix` + `quantize`. |
| **Fine-tuning large models (14B–109B) on one Mac** | **QLoRA** on GGUF (`Q4_K_M`/`Q6_K`/`IQ4_XS`) or MLX 4-bit:<br>`rustmlx lora-train --rank 16 --alpha 32 --lr 2e-4 --lr-schedule cosine --warmup-steps 15 --batch 1 --accum 8 --dropout 0.05 --data train.jsonl --out ad <model.gguf>` | 4–6 bit base (`3x–4x` less RAM) with direct packed-weight backward; `--batch 1 --accum 8` avoids padding waste, and chunked CE bounds 248k-vocab logits. |
| **Fine-tuning MoE models (Qwen2/3/3.5-MoE, Qwen4, Llama 4 Scout)** | Smallest: `--targets attn` *(default)*<br>Shared FFN: `--targets attn+shared-expert`<br>Full MoE: `--targets attn+experts` *(add `--peft-experts` for HF PEFT)* | `attn` keeps adapters `~20–50 MiB`; `attn+shared-expert` adapts the always-on shared FFN cheaply; `attn+experts` adapts all `E` routed FFNs. |
| **High-rank LoRA (`r >= 32`) or heavy vocabulary/style shift** | `rustmlx lora-train --rank 32 --alpha 64 --rslora --train-norms --train-lm-head ...` | `--rslora` (`alpha / sqrt(r)`) stabilises high rank; `--train-norms` and `--train-lm-head` (untied dense heads) adapt output calibration full-rank in `f32`. |
| **Maximum plasticity on 0.5B–8B dense models** | `rustmlx full-train --lr 1e-5 --lr-schedule cosine --warmup-steps 5 --weight-decay 0.01 --batch 1 --accum 8 --freeze-embed --data train.jsonl --out ft-dir <bf16-dir>` | Updates all decoder matrices via `f32` masters (`~32 B/param`); `--freeze-embed` saves `10–25+ GiB` RAM on 152k–248k vocabularies. |
| **Shipping a fine-tuned model as a sharp 3–5 bit GGUF (no `llama.cpp` needed)** | `rustmlx imatrix -f calib.txt -o imatrix.gguf merged`<br>`rustmlx quantize --type q4_k_m --imatrix imatrix.gguf --input merged --output model-q4km.gguf` | Native `imatrix` tracks `Σx²` (incl. 3-D per-expert MoE counts) to protect outlier channels; pick `q3_k_m` for tight RAM, `q4_k_m` default, `q5_k_m`/`q6_k` for coding/math. |
| **Steering a smaller model with a stronger donor (zero training steps)** | `rustmlx steer --mode cross-model --donor <big> --recip <small> --donor-layer 32 --recip-layer 28 --calib prompts.txt --save-map map.safetensors` | Fits an orthogonal Procrustes map (`ScaleMode::NormRatio`, centered, `det = +1`) on `~1,000+` calibration prompts and injects mapped donor residuals at `+0.1 ms` latency. |

---

## 1. Inference & long-context parameters

### 1.1 `rustmlx generate` CLI reference

```sh
rustmlx generate [FLAGS] [--] <model-dir-or.gguf> <prompt> [max-tokens]
```

*(Valued flags accept `--flag VALUE` or `--flag=VALUE`. Pass `--` before `<model-dir-or.gguf>` if a positional starts with `-`.)*

| Parameter | Default | Accepted Values | Rust API Equivalent | When to use / Human guidance |
|---|---|---|---|---|
| `<model-dir-or.gguf>` | *(required)* | HF/MLX safetensors dir or `.gguf` (incl. `*-00001-of-0000N.gguf`) | `LlamaModel::load` / `Gguf::open` | `.gguf` (`Q4_K_M`/`Q5_K_M`/`Q6_K`) or MLX 4-bit for lowest RAM & highest `tok/s`; `bf16` safetensors for HF parity or `lora-merge`. Pass shard `00001` for split GGUFs. |
| `<prompt>` | *(required)* | UTF-8 string | `Tokenizer::encode` | Auto-wrapped in the model's chat template (ChatML, Llama 3/4, or DeepSeek-R1) unless `--raw`. |
| `[max-tokens]` | `64` | `usize >= 0` | `max_new` in `generate_*` | Max new tokens; upfront memory check validates `prompt_len + max_tokens` against 90% of Metal working set. |
| `--temperature`, `--temp` | `0.0` | Finite `f32 >= 0.0` | `SamplingParams.temperature` | `0.0` = greedy argmax. Use `0.6` for thinking models (R1/Qwen3), `0.7` for chat, `0.8–1.0` for creative writing. |
| `--top-k` | `0` (off) | `usize >= 0` | `SamplingParams.top_k` | Active when `1 <= K < vocab_size` and `--temp > 0`. Use `20–50` to trim low-prob tails; leave `0` with `--top-p` alone. |
| `--top-p` | `1.0` (off) | `f32` in `[0.0, 1.0]` | `SamplingParams.top_p` | Nucleus sampling (`< 1.0` with `--temp > 0`). `--temp 0.7 --top-p 0.9` adapts smoothly across code and prose. |
| `--seed` | `0` | `u64` | `random::Key::new(seed)` | Philox PRNG seed (folded per token). Pair with `--temp > 0` for repeatable sampled answers across runs and GPU/CPU. |
| `--raw` | Off | Flag | Skip chat template | Pass for raw completion, pre-formatted transcripts, FIM code completion, or non-instruct base models. |
| `--add-special` | Off | Flag *(requires `--raw`)* | `tok.encode(prompt, true)` | Prepends configured BOS in `--raw` mode (refused without `--raw` to prevent double-BOS in chat templates). |
| `--adapter` | `None` | Path to adapter dir | `LoraAdapter::load_into` | Hot-attaches a `rustmlx`, PEFT, or Unsloth LoRA adapter (incl. `modules_to_save`, `shared_expert`, and 3-D/2-D MoE adapters). |
| `--attn` | `exact` | `exact`, `flash` | `model.attn_impl` (`AttnImpl`) | `exact` for short prompts (`<= 4k`, resident scratch) and T2 baselines; `flash` at `4k–128k+` to avoid `O(T^2)` score buffers (`flash` refuses `--kv-window` + `--kv-quant` together, and `q4`). |
| `--matmul` | `exact` | `exact`, `split-k` | `model.matmul_impl` (`MatmulImpl`) | Dense matmul schedule ([contract](docs/FP_CONTRACT_DENSE_SPLIT_K.md)). Keep `exact` by default; try `split-k` (256-elem K segments, `GPU == CPU` 0-ULP) on dense models when `M <= 64` and `K >= 1024`. |
| `--f32-residual` | Off | Flag *(GGUF only)* | `GgufLoadOptions { f32_residual: true }` | Keeps residual stream & norms in `f32` on `F16`/`BF16` `.gguf` files while weights stay 16-bit ([contract](docs/FP_CONTRACT_GGUF_F32_RESIDUAL.md)); eliminates `bf16` gated-attention drift on Qwen3.5. |
| `--kv-dtype` | `default` | `default`, `bf16`, `f16`, `f32` | `KvCacheConfig.store_dtype` | `default` stores KV in `bf16` on `f32`-activation GGUFs (50% less KV RAM, faster decode) and matches activation dtype on safetensors; `f32` for strict `f32` parity. |
| `--kv-quant` | `none` | `none`, `q8` *(and exp. `q4`)* | `KvCacheConfig.quant` (`KvQuant`) | Group-64 affine KV quantisation. Pair `--kv-quant q8` with `--attn flash` at `16k–128k` (`2x` smaller than `bf16`, near-zero PPL delta). Refused on Qwen4 & Llama 4. |
| `--kv-window` | `None` (full) | `usize >= 1` | `KvCacheConfig.window` | Sliding-window ring KV (`O(window)` RAM). Pair `2048–8192` with `--kv-sinks 4` for unbounded chats. Refused on Qwen4 & Llama 4. |
| `--kv-sinks` | `0` | `usize >= 0` *(needs `--kv-window` if `> 0`)* | `KvCacheConfig.sinks` | Anchors first `S` prompt tokens before the ring (`--kv-sinks 4` prevents perplexity collapse after wrap-around). |
| `--prefill-chunk` | `None` (`512` if windowed) | `usize >= 1` | `KvCacheConfig.prefill_chunk` | Splits long prompts into `N`-token chunks (with atomic rollback on error). Use `1024–2048` on `8k–128k` prompts (`512` under tight RAM). |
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

## 2. LoRA, QLoRA & adapter merging

`rustmlx::lora` uses one deterministic `f32` training engine for both **ordinary LoRA** (non-quantised `bf16`/`f16`/`f32` safetensors, including HF `mlp.experts.{0..E}.*`, `transformers >= 5.0` fused `mlp.experts.gate_up_proj`, and `mlx-lm` `switch_mlp.*` dense MoE) and **QLoRA** (MLX 4/8-bit safetensors and GGUF). Cross-entropy loss is activation-checkpointed across 32-token vocabulary chunks (`train::DEFAULT_LOSS_CHUNK`), keeping peak memory flat even on 248k-vocab models.

### 2.1 `rustmlx lora-train` CLI reference

```sh
rustmlx lora-train [FLAGS] --out <adapter-dir> <model-dir-or.gguf>
```

| Parameter | Default | Accepted Values | Rust API Equivalent | When to use / Human guidance |
|---|---|---|---|---|
| `<model-dir-or.gguf>` | *(required)* | Dense/MLX safetensors dir or `.gguf` | `LlamaModel::load` / `Gguf::open` | `bf16` safetensors dir => **ordinary LoRA** (exact HF base + `--save-merged`); MLX 4-bit or `.gguf` => **QLoRA** (`3x–4x` lower base RAM). |
| `--out` | *(required)* | Directory path | `adapter.save` / `save_peft` | Writes PEFT `adapter_config.json` + `adapter_model.safetensors`. |
| `--data` | Built-in 3-pair smoke set | JSONL path (`{"prompt": "...", "response": "..."}`) | Chat-wrapped `Batch` + `completion_mask` | Supply `--data` for real runs; loss is computed strictly on assistant response + EOT tokens in deterministic file order. |
| `--steps` | `60` | `usize >= 0` | Loop count | Optimizer updates (`1` step = `batch * accum` examples). Use `50–200` for tone/format, `300–1000+` for domain instruction sets. |
| `--lr` | `1e-3` | Finite `f32` | `LoraTrainer::new(&m, lr, 0.0)` | Peak learning rate. `1e-3` is tuned for the 3-pair smoke test; for real datasets at `r=16..32`, use **`1e-4` to `3e-4`** (`5e-5` with `--train-norms` / `--train-lm-head`). |
| `--lr-schedule` | `constant` | `constant`, `cosine`, `linear` | `train::LrSchedule` (`LrDecay`) | `constant` for `< 30`-step probes; **`cosine`** (with `--warmup-steps`) on real runs so late updates settle cleanly. |
| `--warmup-steps` | `0` | `usize >= 0` | `LrSchedule.warmup_steps` | Linearly ramps `lr / W -> lr` over `W` steps. Set to **`5%–10%` of `--steps`** (`10–20` on 200 steps) to prevent early AdamW overshoot. |
| `--min-lr` | `0.0` | Finite `f32` (`0 <= min_lr <= lr`) | `LrSchedule.min_lr` | Floor LR at final decay step; **`~10%` of `--lr`** (`--lr 2e-4 --min-lr 2e-5`) keeps tail steps making gentle progress. |
| `--rank` | `8` | `usize >= 1` | `LoraConfig.r` | Low-rank `r`: `8` for style/tight RAM, **`16`** everyday sweet spot, `32–64` (with `--rslora`) for heavy domain or code knowledge. |
| `--alpha` | `16.0` | Finite `f64 > 0.0` | `LoraConfig.alpha` | Scale numerator (`alpha / r`, or `alpha / sqrt(r)` with `--rslora`). Standard rule: **`alpha = 2 * rank`** (`--rank 16 --alpha 32`). |
| `--rslora` | Off | Flag | `LoraConfig.use_rslora = true` | Rank-stabilised scaling (`alpha / sqrt(r)`). Enable whenever **`--rank >= 32`** or mixing wide rank ratios in `--rank-pattern`. |
| `--dropout` | `0.0` | `f64` in `[0.0, 1.0)` | `LoraConfig.dropout` | Bit-exact Philox dropout (off at inference). Leave `0.0` on single-pass data; set **`0.05`–`0.1`** when training multiple epochs on `< 1,000` examples. |
| `--targets` | Smart per-model (`LoraConfig::for_model`) | `all-linear`, `attn`, `mlp`, `attn+mlp`, `experts`, `attn+experts`, `shared-expert`, `attn+shared-expert`, `linear-attn`, or comma list (`q_proj,v_proj,...`) | `LoraConfig::parse_targets` | Default is **`all-linear`** on dense/hybrid models, and **`attn`** on MoE. On MoE with a shared expert (Qwen2/3.5-MoE, Qwen4, Llama 4), **`attn+shared-expert`** adapts the always-active FFN cheaply; use **`attn+experts`** (or `all-linear`, which includes both routed and shared experts) for full MoE FFN capacity. |
| `--peft-experts` | Off | Flag | `adapter.save_peft(&out)` | **MoE expert interop:** Default `save` writes compact 3-D `mlp.switch_mlp.*` tensors. Pass `--peft-experts` to unstack into 2-D `mlp.experts.{0..E}.*` keys for Hugging Face `peft` and Unsloth (`rustmlx` loads both). |
| `--rank-pattern` / `--alpha-pattern` | Empty | `KEY:VAL,...` (e.g. `o_proj:32,down_proj:32`) | `LoraConfig.{rank,alpha}_pattern` | Spend more rank on high-impact projections (`o_proj`, `down_proj`, `shared_expert`) and less elsewhere; pair both to keep `alpha / r` uniform. *(Note: `shared_expert_gate` `[1, D]` automatically requires `r == 1` if explicitly targeted.)* |
| `--layers` | All layers | `i` or `lo..hi`, comma-separated (`16..32` or `0,1,31`) | `LoraConfig.layers_to_transform` | Restricts targets to chosen layers (`L/2..L` halves backward compute and activation RAM while preserving early token representations). |
| `--train-norms` / `--train-lm-head` | Off | Flags | `with_all_norms(&m)` / `with_lm_head()` | Trains RMSNorms (except Qwen3.5/Qwen4 zero-centred norms) or an **untied dense** `lm_head` full-rank in `f32` via `modules_to_save`. |
| `--modules-to-save` | Empty | Comma list (`norms,lm_head` or explicit names) | `LoraConfig.modules_to_save` | Fine-grained `modules_to_save` selector (e.g. `model.norm,lm_head`). |
| `--save-merged` / `--merged-dtype` | `None` / Base | `<dir>` / `bf16\|f16\|f32` | `lora::save_merged_checkpoint` | **Ordinary LoRA only (dense safetensors dir):** Atomically merges `W + (B @ A) * scale` into a standalone HF directory after saving `--out`. |
| `--batch` / `--accum` | `1` / `1` | `usize >= 1` | `Batch::new` / `step_accum` | `effective_batch = batch * accum`. Prefer **`--batch 1 --accum 8`** (or `--batch 2 --accum 4`) on variable-length chats: zero padding waste at `batch=1` and 8x lower activation RAM than `--batch 8`. |
| `--seed` | `0` | `u64` | `LoraConfig.seed` | Seeds Philox `A`-init and dropout. Same seed + flags + data => bit-identical loss curve and adapter SHA-256 on GPU and CPU. |
| `--mlp` / `--linear-attn` | Off | Legacy flags | `.with_mlp()` / `.with_linear_attn()` | Legacy target shortcuts; prefer `--targets`. |
| `--cpu` | Off (`Gpu`) | Flag | `Device::Cpu` | Reference CPU execution for small-model unit verification (`GPU == CPU` bit-exact). |

### 2.2 `rustmlx lora-merge` CLI reference

Merge any saved `rustmlx`, Hugging Face PEFT, or Unsloth adapter into a non-quantised dense (`bf16`/`f16`/`f32`) safetensors base checkpoint — including **merging a QLoRA adapter into its matching `bf16` Hugging Face base model**:

```sh
rustmlx lora-merge [--cpu] [--dtype bf16|f16|f32] --base <base-model-dir> --adapter <adapter-dir> --out <merged-model-dir>
```

- **`--base <dir>`**: Dense, hybrid Qwen3.5 (with `model.visual.*` passthrough), or dense MoE (HF 2-D `experts.{0..E}.*`, v5 3-D `experts.gate_up_proj`, or `mlx-lm` `switch_mlp.*`). Refuses quantised/GGUF bases fail-closed.
- **`--adapter <dir>`**: Supports plain LoRA, `rslora`, `rank_pattern`/`alpha_pattern`, `layers_to_transform`, `modules_to_save`, `shared_expert`, 3-D `switch_mlp`, and 2-D PEFT `experts.{0..E}` adapters.
- **`--out <dir>`** & **`--dtype bf16|f16|f32`**: Crash-safe atomic write (auto-sharded at 4 GiB with `model.safetensors.index.json`; copies `config.json` and tokenizer assets).

#### LoRA / QLoRA / LR Schedule Rust API example

```rust
use rustmlx::lora::{completion_mask, estimate_memory, save_merged_checkpoint, Batch, LoraAdapter, LoraConfig, LoraTrainer};
use rustmlx::train::{LrDecay, LrSchedule};
use rustmlx::{nn::LlamaModel, Device, Dtype};

let mut model = LlamaModel::load("path/to/bf16-model", Device::Gpu)?;
let cfg = LoraConfig { r: 16, alpha: 32.0, dropout: 0.05, seed: 42, ..LoraConfig::for_model(&model.config) };
let mem = estimate_memory(&model, &cfg)?;
println!("mode: {}, trainable: {}", if mem.is_qlora { "QLoRA" } else { "LoRA" }, mem.total_trainable_elements);

LoraAdapter::new(&model, cfg)?.install_into(&mut model)?;
let mut trainer = LoraTrainer::new(&model, 2e-4, 0.0)?; // peak lr, weight_decay (loss_chunk = 32 by default)
let sched = LrSchedule::new(2e-4, 2e-5, 10, 100, LrDecay::Cosine)?;

for step in 0..100 {
    trainer.opt.lr = sched.lr_at(step);
    let batch = Batch::new(vec![(tokens.clone(), completion_mask(prompt_len, tokens.len()))], pad_id)?;
    let _stats = trainer.step_batch(&mut model, &batch)?;
}
model.adapter.as_ref().unwrap().save("my-adapter")?;
let ad = LoraAdapter::detach_from(&mut model)?.unwrap();
save_merged_checkpoint(&mut model, &ad, "path/to/bf16-model", "merged-model", Some(Dtype::BF16))?;
```

---

## 3. Full-parameter dense fine-tuning (`rustmlx full-train`)

`rustmlx::finetune::FullTrainer` and `rustmlx full-train` update every dense decoder parameter via `f32` master weights (`peak = 32*N + model_bytes + trainable_bytes`, checked upfront against 90% of Metal's working set) with checkpointed chunked cross-entropy and export a crash-safe HF safetensors directory. Supports dense `bf16`/`f16`/`f32` Llama, Mistral, Qwen2/2.5, DeepSeek-R1-Distill-Qwen, Qwen3, and dense hybrid Qwen3.5.

```sh
rustmlx full-train --steps 50 --lr 1e-5 --lr-schedule cosine --warmup-steps 5 --min-lr 1e-6 \
  --weight-decay 0.01 --freeze-embed --batch 1 --accum 8 --data train.jsonl --out ./ft-checkpoint ./Qwen3.5-0.8B
```

| Parameter | Default | Accepted Values | Rust API Equivalent | When to use / Human guidance |
|---|---|---|---|---|
| `<model-dir>` / `--out` | *(required)* | Dense safetensors dir -> output dir | `LlamaModel::load` / `save_checkpoint` | Use on `0.5B–8B` dense models (`~29 GiB` RAM for 0.8B) when you want unconstrained full-rank updates across every matrix and norm. |
| `--data` / `--steps` | 3 pairs / `20` | JSONL / `usize >= 0` | `Batch` / loop count | Full fine-tuning moves weights much faster per step than LoRA; `20–200` steps typically suffice. |
| `--lr` | `1e-5` | Finite `f32 >= 0.0` | `FullTrainConfig.lr` | **10x–30x lower than LoRA:** keep in `5e-6..2e-5` so pretrained knowledge does not wash out. |
| `--lr-schedule`, `--warmup-steps`, `--min-lr` | `constant`, `0`, `0.0` | `constant\|cosine\|linear`, `usize`, `f32` | `train::LrSchedule` -> `trainer.opt.lr` | Pair **`--lr-schedule cosine --warmup-steps 5..20`** on multi-epoch runs to avoid early gradient shock on full-rank weights. |
| `--weight-decay` | `0.0` | Finite `f32 >= 0.0` | `FullTrainConfig.weight_decay` | Decoupled AdamW decay; set **`0.01`** on multi-epoch runs. |
| `--freeze-embed` | Off | Flag | `FullTrainConfig.freeze_embed` | Freezes `embed_tokens` (+ tied `lm_head`). Strongly recommended on 152k–248k-vocab models: saves `10–25+ GiB` RAM and prevents rare-token drift. |
| `--batch` / `--accum` | `1` / `1` | `usize >= 1` | `step_batch` / `step_accum` | Prefer `--batch 1 --accum 4..8` to keep activation RAM small next to `f32` master weights. |
| `--cpu` | Off (`Gpu`) | Flag | `Device::Cpu` | Bit-exact CPU reference (`FullTrainConfig.loss_chunk` and `memory_budget_bytes` are also configurable in Rust). |

---

## 4. Importance matrices & GGUF quantisation (`rustmlx imatrix` & `rustmlx quantize`)

### 4.1 `rustmlx imatrix` — native calibration collector

Before quantising a model to 3–4 bits (`q3_k_m`, `q4_k_m`, `q4_0`), run `rustmlx imatrix` on 50–200 chunks of representative domain text (code, chat transcripts, or WikiText). It measures which input channels carry heavy activation energy (`Σx²`, including **per-expert 3-D routing statistics** on MoE models and tiled value-head channels on Qwen3.5 hybrids) so `rustmlx quantize --imatrix` protects sensitive weights. `GPU == CPU` 0-ULP bit-exact ([contract](docs/FP_CONTRACT_IMATRIX.md)).

```sh
rustmlx imatrix -f calib.txt -o imatrix.gguf --chunks 100 ./merged-model
```

| Parameter | Default | Accepted Values | Rust API Equivalent | When to use / Human guidance |
|---|---|---|---|---|
| `<model-dir-or.gguf>` | *(required)* | Any supported safetensors dir or `.gguf` | `LlamaModel` in `collect_imatrix` | Calibrate on the dense `bf16`/`f16` model (or float `.gguf`) you are about to quantise. |
| `-f`, `--file`, `--data` | *(required)* | UTF-8 text file | Tokenised `tokens: &[u32]` | Match your target use case (e.g. a mix of prose + code). Needs at least `--chunk` tokens. |
| `-o`, `--out`, `--output` | *(required)* | `.gguf` *(default)* or `.dat` | `to_gguf_bytes` / `to_legacy_bytes` | **Always use `.gguf`** (required for 3-D MoE per-expert imatrix; read natively by both `rustmlx quantize` and `llama-quantize`). `.dat` writes legacy single-matrix format. |
| `-c`, `--chunk`, `--ctx-size` | `512` | `usize >= 1` | `CollectOptions.chunk_size` | Tokens per independent forward chunk (`512` matches `llama-imatrix`'s standard default). |
| `--chunks` | All full chunks | `usize >= 1` | `CollectOptions.max_chunks` | Cap runtime on large corpora: **`64–200` chunks** (`32k–100k` tokens) already saturate channel importance rankings. |
| `--process-output` | Off | Flag | `CollectOptions.process_output` | Also records activations entering `output.weight` (or tied `token_embd.weight`); useful when quantising aggressively (`q3_k_*`). |
| `--no-add-special` | Off (prepends BOS if configured) | Flag | `tok.encode(&text, false)` | Skip leading BOS token if your corpus already embeds explicit document delimiters. |
| `--f32-residual` / `--adapter` / `--cpu` | Off / `None` / `Gpu` | Same as `generate` | `GgufLoadOptions` / `LoraAdapter` / `Device::Cpu` | Optional `f32` GGUF residual stream, on-the-fly unmerged LoRA calibration, or byte-identical CPU verification. |

### 4.2 `rustmlx quantize` — HF -> GGUF conversion & `llama-quantize`-identical quantiser

`rustmlx quantize` converts Hugging Face safetensors directories — dense (`Llama`, `Qwen2`, `DeepSeek-R1-Distill-Qwen`, `Qwen3`), sparse MoE (`Qwen2Moe`, `Qwen3Moe`, both 2-D `experts.{0..E}` and v5 3-D `experts.gate_up_proj`), and Qwen3.5 hybrids (`Qwen3_5` & `Qwen3_5Moe`, text-only or `ForConditionalGeneration`) — to GGUF and encodes block-quantised GGUF files **whole-file byte-identical** to `llama.cpp`'s `llama-quantize` ([contract](docs/FP_CONTRACT_GGUF_QUANT_EXT.md)).

```sh
rustmlx quantize --type q4_k_m --imatrix imatrix.gguf --input ./merged-model --output ./merged-q4_k_m.gguf
```

| Parameter | Default | Accepted Values | Rust API Equivalent | When to use / Human guidance |
|---|---|---|---|---|
| `--type` | *(required)* | **Recommended mixes:** `q4_k_m` (`q4_k`), `q5_k_m` (`q5_k`), `q3_k_m` (`q3_k`), `q6_k`, `q8_0`<br>**Lighter/pure K-quants:** `q5_k_s`, `q3_k_s`, `q5_k_pure`, `q4_k_pure`, `q3_k_pure`<br>**Legacy:** `q5_1`, `q5_0`, `q4_0`<br>**Lossless HF -> GGUF:** `bf16`, `f16`, `f32` | `QuantType` / `ConvertOptions.outtype` | **`q4_k_m`** (`~4.8 bpw`): everyday sweet spot for speed & RAM.<br>**`q5_k_m`** (`~5.7 bpw`): best step up for coding, math & reasoning.<br>**`q6_k`** (`~6.6 bpw`) / **`q8_0`** (`~8.5 bpw`): near-lossless / ideal QLoRA base.<br>**`q3_k_m`** (`~3.9 bpw`, **pair with `--imatrix`**): fits 30B–35B models into tight unified memory.<br>**`bf16`/`f16`/`f32`**: lossless HF safetensors -> float GGUF conversion. |
| `--input` | *(required)* | Float `.gguf` or HF safetensors dir | `quantize_gguf` / `convert_hf_dir` | Float (`F32`/`F16`/`BF16`) `.gguf` (dense, hybrid, or 3-D MoE) or HF safetensors dir (auto-streams and cleans up `.convert-tmp.gguf`). |
| `--output` | *(required)* | Output `.gguf` path | Output file | Refuses in-place overwrite of `--input` or source shards; removes partial files on error. |
| `--imatrix` | `None` | `.gguf` or `.dat` from `rustmlx imatrix` / `llama-imatrix` | `QuantizeOptions.imatrix` | Strongly recommended for **`q3_k_*` and `q4_k_*`** (and 3-D MoE models, where each expert gets its own routed importance weights). |
| `--name` | Auto-derived | String | `ConvertOptions.name` | Overrides `general.name` on HF dir inputs (otherwise read from model card, `config.json`, or folder name; pass explicitly for `--input .`). |
| `--pre` | Auto-fingerprinted | `llama-bpe`, `qwen2`, `qwen35`, `deepseek-r1-qwen` | `ConvertOptions.pre_tokenizer` | Only needed if a custom fine-tune modified `tokenizer.json`'s pre-tokenizer regex so its SHA-256 fingerprint is non-standard. |
| `--threads` | All CPU cores | `usize >= 1` | `QuantizeOptions.threads` | Parallel host encoder threads; output bytes are 100% invariant to `--threads`. |

*(In Rust, `rustmlx::quantize(&weight_2d, group_size, bits)` also encodes in-memory MLX affine 4/8-bit `(wq, scales, biases)` tensors for `group_size` in `{32, 64, 128}`.)*

---

## 5. Perplexity, KL-divergence evaluation & benchmarks

### 5.1 `rustmlx eval-ppl` CLI reference

`rustmlx eval-ppl` (`examples/eval_ppl`) implements `llama-perplexity`'s exact chunked scoring method plus full-vocabulary `f64` and `llama-perplexity`-compatible `u16`-coded KL divergence (`docs/EVAL.md`):

```sh
# 1. Save exact reference logits on WikiText-2 (8k context)
rustmlx eval-ppl -m model.gguf -f wikitext-2-raw/wiki.test.raw -c 8192 --attn exact --kv-dtype bf16 --save-logits exact.rxlogit

# 2. Compare PPL, mean/p99/max KLD, and top-1 agreement of a candidate mode or quantised GGUF
rustmlx eval-ppl -m candidate.gguf -f wikitext-2-raw/wiki.test.raw -c 8192 --attn flash --kv-quant q8 \
  --kl-divergence-base exact.rxlogit --kl-divergence
```

| Parameter | Default | Accepted Values | Guidance & Interactions |
|---|---|---|---|
| `-m`, `--model` / `--logits` | `None` | `.gguf` file / saved `_logits_` or `RXLOGIT1` | Pass `-m` to run a model, or `--logits` to score pre-saved logits offline (mutually exclusive). |
| `-f`, `--file` / `--tokens-from` | `None` | Text corpus / saved logits file | `-f` tokenises a corpus; `--tokens-from` reuses exact token IDs and `n_ctx` from a saved logits file. |
| `-c`, `--ctx-size` / `--chunks` | `512` / All | `usize >= 4` / `usize >= 1` | Disjoint context window (scores second half `c/2..c-1`). Use `--chunks 10` for fast 2-minute A/B sanity checks before a full run. |
| `--save-logits` | `None` | Output `.rxlogit` path | Saves lossless raw-`f32` `RXLOGIT1` logits + tokens for exact internal KLD comparisons. |
| `--kl-divergence-base` & `--kl-divergence` | `None` / Off | Path & flag | Without `--kl-divergence`: writes a `llama-perplexity` `_logits_` base. With `--kl-divergence`: scores candidate against `_logits_` or `RXLOGIT1` (PPL, mean/p90/p99/max KLD, RMS `Δp`, top-1 agreement). |
| `--per-token` | `None` | Output TSV path | Writes `kld\tdp` per scored token in `--kl-divergence` mode. |
| `--attn`, `--matmul`, `--f32-residual`, `--kv-dtype`, `--kv-quant`, `--kv-window`, `--kv-sinks`, `--prefill-chunk` | Cacheless `f32` if *none* passed | Same values as `generate` | With *none* passed, runs cacheless `hidden_states` (`f32` unrounded K/V). Passing *any* of these switches to cached `LlamaModel::forward` so you can measure exact KLD of `--f32-residual`, `--matmul split-k`, `flash`, `q8`, or sliding windows. |
| `--cpu` | Off (`Gpu`) | Flag | Runs evaluation on the pure-Rust CPU reference stream. |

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

Fit a frozen orthogonal Procrustes map (`f64` two-sided Jacobi SVD on host, validated and stored as `f32` safetensors, dense `[D_out, D_in]` or QR-factored `U [D_out, r], V [D_in, r]`) between two layers or two models and blend mapped donor residuals into a recipient's post-block residual stream (`docs/FP_CONTRACT_STEER.md`, `docs/STEER_RESULTS.md`; zero graph/dispatch cost when `model.steer` is `None`).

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

| Parameter | Default (`steer`) | Accepted Values | Rust API Equivalent | When to use / Human guidance |
|---|---|---|---|---|
| `--mode` | *(required)* | `identity`, `cross-layer`, `cross-model` | Fit & tap workflow | Run `identity` first to verify your recipient layer (`~85–90%` depth) has `> 90%` top-1 ceiling, then fit `cross-layer` or `cross-model`. |
| `--model` / `--layer` | `None` | Path / `0..num_layers` | `LlamaModel` + tap index | Used by `identity` (`--model` + `--layer`) and `cross-layer` (`--model`). |
| `--donor`, `--recip`, `--donor-layer`, `--recip-layer` | `None` | Paths / `0..num_layers` | `hidden_states_at` & `ResidualSteer.layer` | Pick layers at **~85%–92% depth** on both models where factual/semantic representations peak right before final unembedding. |
| `--calib` / `--eval` | Built-in 160-stem starter & 24-row eval | 1/2-col TSV (`--calib`), 1/3/4-col TSV (`--eval`) | Calibration `[N, D]` matrices | 160 prompts suffice for smoke tests or `D <= 1024`; for `D = 2560–5120`, supply **`1,000–2,000+` diverse prompts** so held-out captured variance clears `>= 0.80` (overlap refused unless `--allow-overlap`). |
| `--scale` | `norm` *(API: `None`)* | `norm` (`NormRatio`), `ls` (`LeastSquares`), `none` | `ProcrustesConfig.scale` (`ScaleMode`) | **Prefer `norm` (`ScaleMode::NormRatio`)** across depths or models so residual RMS magnitudes match before blending (`ls` shrinks vectors when correlation `< 1`). |
| `--centered` / `--uncentered` | `--centered` | Bare flags | `ProcrustesConfig.centered` | Keep `--centered` (`true`) so mean offsets (`mu_x`, `mu_y`) are subtracted before rotation and re-added in recipient space. |
| `--proper` / `--no-proper` | `--proper` *(API: `false`)* | Bare flags | `ProcrustesConfig.proper_rotation` | Enforces `det(R) = +1` (`SO(D)`) on square full-rank maps, preventing improper reflection axes. |
| `--rank` | Auto (`None`) | `usize >= 1` (`<= min(N, D_in, D_out)`) | `ProcrustesConfig.rank` | Auto-uses QR-factored `U, V` when `N < min(D_in, D_out)`. Set `--rank 256..1024` explicitly to regularise small-`N` fits on wide models or shrink map files. |
| `--alphas` | `0.0,0.25,0.5,0.75,1.0` | Comma-separated `f32`s | `SteerOp::BlendTarget { target, alpha }` | Blend strength (`0.0` = baseline, `1.0` = full replacement); **`0.5–0.85`** typically balances donor knowledge against recipient fluency. |
| `--save-map` / `--load-map` | `None` | `.safetensors` path | `map.save` / `ProcrustesMap::load` | Persist or reload a fitted map (with `FitAudit` metadata and orthogonality validation) without reloading the donor. |
| `--add-special`, `--donor-add-special`, `--recip-add-special` | `false` | Bare or `=true\|false\|1\|0` | `Tokenizer::encode(_, add_sp)` | Enable per side when pairing a BOS-expecting Llama model with a no-BOS Qwen model so token positions align. |
| `--top-k`, `--seed`, `--mismatch-shift`, `--bench-iters`, `--attn`, `--verify-cpu`, `--cpu` | `10`, `0`, `1`, `5`, `exact`, `false`, `Gpu` | Evaluation & control flags | `random_matched`, `Device` | Controls top-K overlap width, random-orthogonal (`R_rand`) and cyclic-mismatch negative controls (both should stay near `0%` flips), latency bench, and live `GPU == CPU` check (`--verify-cpu`). |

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
- **When NOT to use steering (use `rustmlx lora-train` instead):** Cross-vocabulary pairs (`248k -> 152k`), held-out variance `< 0.80`, multi-layer skill learning, permanent hook-free deployment, `batch > 1`, or `Qwen4` hyper-connections (refused fail-closed).

---

## 7. Runtime, memory pool & profiling API (`rustmlx` & `rustmlx::alloc`)

| API Function / Type | Default / Behaviour | When to use |
|---|---|---|
| `Device::Gpu` / `Device::Cpu`, `array.on(dev)` | Explicit device per array; zero-copy unified-memory transfer | Run workloads on `Device::Gpu`; switch any tensor or test to `Device::Cpu` to verify bit-exactness against `crates/reference`. |
| `rustmlx::verify_fp_contract()` / `rustmlx::device_info()` | Probes FTZ, RNE, FMA, owned `exp`/`log`, and Metal buffer caps | Call at startup to log GPU caps (`max_buffer_length`, `recommended_working_set`) and confirm hardware contract compliance. |
| `rustmlx::eval(&[&a])` / `eval_with(roots, EvalOptions { fuse })` | Lazy DAG eval with MSL elementwise fusion (`fuse: true` default) | Materialise lazy arrays at step boundaries; toggle `fuse: false` to benchmark unfused vs fused dispatches (identical bits). |
| `alloc::set_max_cached_bytes(bytes)` / `clear_cache()` | Default idle pool cap `min(4 GiB, RAM / 16)` | Raise (e.g. `8 << 30`) on heavy multi-chunk prefills if eviction churn appears; call `clear_cache()` between sequential model loads. |
| `alloc::live_bytes()`, `peak_bytes()`, `reset_peak()`, `cached_bytes()` | Page-accurate unified-memory accounting | Call `reset_peak()` before a loop and read `peak_bytes()` after to report exact live buffer high-water marks. |
| `alloc::set_kernel_profile(true)` / `kernel_profile()` / `set_kernel_trace(true)` | Metal command-buffer GPU timestamps (`gpu_seconds()`, `dispatches()`, `barriers()`) | Profile kernel bottlenecks without Xcode (`kernel_profile()` drains `(class, count, gpu_secs)` sorted by GPU time). |
| `rustmlx::fusion_cache_stats()` / `plan_cache_stats()` / `clear_kernel_cache()` | Generated Metal pipeline & execution-plan cache counters | Confirm steady-state decode/training steps hit cached plans (`0` recompiles per step after warmup). |

---

## Guides & specifications

- [Inference & long context](docs/inference.md) — loading safetensors and GGUF, KV cache modes, memory limits, troubleshooting
- [LoRA, QLoRA & merging](docs/lora.md) — ordinary `bf16` LoRA vs QLoRA, choosing `r`/`alpha`/targets, batching, `lora_merge`, full dense fine-tuning
- [Unsloth and PEFT interop](docs/unsloth.md) & [PEFT technical reference](docs/LORA_INTEROP.md) — exchanging adapters and merged checkpoints with Hugging Face `peft` and Unsloth
- [Mixture of experts](docs/moe.md) — MoE safetensors (`switch_mlp`, v5 `gate_up_proj`, HF `experts.{0..E}`) and GGUF loading, routing, and MoE LoRA / QLoRA
- [Hybrid linear attention](docs/LINEAR_ATTENTION.md) — Qwen3.5 `GatedDeltaNet` recurrence, memory checkpointing, and LoRA backward
- [Quantising models](docs/quantize-guide.md), [Quantiser research](docs/QUANTIZE.md) & [Safetensors -> GGUF](docs/QUANTIZE_SAFETENSORS.md) — `rustmlx imatrix` and `llama-quantize`-identical GGUF encoding
- [Residual-stream steering](docs/STEER_RESULTS.md) — orthogonal Procrustes alignment experiments, scaling curves, and latency
- [Output quality vs llama.cpp](docs/EVAL.md) — perplexity and KL-divergence methodology and measurements
- [The bit-exact contract](docs/contract.md) & [Full FP specification](docs/FP_CONTRACT.md) — T1–T3 floating-point rules and companion contracts
- [Developing rustmlx](docs/developing.md), [Roadmap](docs/ROADMAP.md) & [Next plan](docs/PLAN_NEXT.md) — crate architecture, engineering rules, and benchmarks
