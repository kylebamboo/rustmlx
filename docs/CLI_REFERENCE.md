# CLI & Rust API Reference

Complete flag tables, examples, and Rust API snippets for every `rustmlx` subcommand (extracted from [../README.md](../README.md)).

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
| `<prompt>` | *(required)* | UTF-8 string | `Tokenizer::encode` | Wrapped in the model's chat template unless `--raw`: the embedded GGUF / HF Jinja `chat_template`, else a preset detected from special tokens (see `--chat-template`), else a built-in ChatML, DeepSeek-R1, Llama 3, Llama 4, Muse, Inkling 2 or Gemma 4 wrapper. |
| `[max-tokens]` | `64` | `usize >= 0` | `max_new` in `generate_*` | Max new tokens; validates weights + peak KV for `prompt_len + max_tokens` against 90% of the Metal recommended working set (or of physical RAM, if smaller) upfront. |
| `--temperature`, `--temp` | `0.0` | Finite `f32 >= 0.0` | `SamplerChainParams.temperature` | `0.0` = greedy argmax; `0.6` for thinking models (R1/Qwen3), `0.7` for chat, `0.8–1.0` for creative writing. |
| `--top-k` | `0` (off) | `usize >= 0` | `SamplerChainParams.top_k` | Active when `1 <= K < vocab_size` and `--temp > 0`; `20–50` trims low-prob tails. |
| `--top-p` | `1.0` (off) | `f32` in `[0.0, 1.0]` | `SamplerChainParams.top_p` | Nucleus sampling (`< 1.0` with `--temp > 0`); `--temp 0.7 --top-p 0.9` works well across code and prose. |
| `--min-p`, `--top-n-sigma`, `--typical-p` (`--typical`) | `0.0`, `-1.0`, `1.0` | `[0,1]`, `f32`, `(0,1]` | `SamplerChainParams.{min_p, top_n_sigma, typical_p}` | Dynamic distribution filters ([contract](FP_CONTRACT_SAMPLING_EXT.md)): `--min-p 0.05` scales cutoff to top prob; `--top-n-sigma 1.0..2.0` drops `> N σ` outliers. |
| `--xtc-probability`, `--xtc-threshold` | `0.0` (off), `0.1` | `[0,1]`, `[0,1]` (`> 0.5` turns XTC off) | `SamplerChainParams.xtc_*` | Exclude-Top-Choices anti-cliché filter (isolated Philox `0x5854_4300` coin draw; keeps lowest choice `>= threshold`). |
| `--repeat-penalty`, `--repeat-last-n`, `--frequency-penalty` (`--freq-penalty`), `--presence-penalty` (`--pres-penalty`) | `1.0`, `64`, `0.0`, `0.0` | `> 0`, `i32`, `f32`, `f32` | `SamplerChainParams.{repeat_*, *_penalty}` | Stage 1 token-history penalties (`repeat-last-n = -1` scans full history, `0` disables). |
| `--dry-multiplier`, `--dry-base`, `--dry-allowed-length`, `--dry-penalty-last-n`, `--dry-sequence-breaker` | `0.0`, `1.75`, `2`, `-1`, `\n : " *` | `>= 0`, `>= 1`, `usize`, `i32`, string | `SamplerChainParams.dry_*` | Stage 2 DRY N-gram anti-looping (`--dry-multiplier 0.8` penalizes repeated phrases past `allowed-length`; `--no-dry-breakers` clears defaults). |
| `--mirostat`, `--mirostat-tau` (`--mirostat-ent`), `--mirostat-eta` (`--mirostat-lr`) | `0` (off), `5.0`, `0.1` | `0\|2`, `> 0`, `>= 0` | `SamplerChainParams.mirostat*` | Mirostat v2 target-surprise controller (`--mirostat 2`; Mirostat v1 `= 1` is rejected by `SamplerChainParams::validate`). |
| `--seed` | `0` | `u64` | `random::Key::new(seed)` | Philox PRNG seed (folded per token) for 0-ULP repeatable sampled answers across GPU and CPU. |
| `--jinja` / `--no-jinja` | `--jinja` (on) | Flag | `ChatRenderConfig` (`tokenizer::jinja`) | Renders embedded GGUF `tokenizer.chat_template` / HF `chat_template.jinja` (`--no-jinja` opts out). |
| `--chat-template`, `--chat-template-file`, `--chat-template-kwargs` | `None` | Preset/Jinja, path, JSON object | `ChatRenderConfig::build` | Override the template with inline Jinja or one of 15 presets (`resolve_preset`): `chatml`, `qwen3` (`qwen`, `qwen2`, `qwen2.5`, `qwen3.5`), `qwen4`, `llama3`, `llama4`, `gemma` (Gemma 2/3), `gemma4`, `deepseek-r1` (`deepseek`, `deepseek-v3`), `inkling2`, `muse` (`atem`), `mistral-v3` (`mistral`), `mistral-v7-tekken` (`mistral3`, `ministral3`), `phi3`, `phi4`, `zephyr`; all but `zephyr` are also auto-detected from special tokens when no template is embedded. Kwargs are a JSON object (`{"enable_thinking":false}`). |
| `--system` | `None` | UTF-8 string | `encode_cli_chat_prompt` | Prepends a `"system"` message in chat mode before `<prompt>`. |
| `--mmproj`, `--image` | `None` | mmproj `.gguf`; image file (repeatable) | `vision::attach`, `MediaStore::prepare` / `ensure` | Image input ([VISION.md](VISION.md)): Qwen4 + `qwen3vl_merger`, Gemma 4 + `gemma4v`, Mistral Small 4 (`mistral4`) + `pixtral`, Muse Glimmer 1.5 + `muse-glimmer-1.5` (`--image-max-tokens` up to 4096, default 1024); JPEG / PNG / GIF / BMP / WebP (lossy + lossless, alpha dropped; animated WebP, TGA, PSD, HDR, PIC, PNM refused). Each image goes before the prompt text. |
| `--raw` | Off | Flag | Skip chat template | Raw completion, pre-formatted transcripts, FIM code completion, or non-instruct base models. |
| `--add-special` | Off | Flag *(requires `--raw`)* | `tok.encode(prompt, true)` | Prepends configured BOS in `--raw` mode (refused without `--raw` to prevent double-BOS). |
| `--adapter` | `None` | Path to adapter dir | `LoraAdapter::load_into` | Hot-attaches a `rustmlx`, PEFT, or Unsloth LoRA/DoRA/IA³ adapter for training checks or temporary use. |
| `--attn` | `exact` | `exact`, `flash` | `model.attn_impl` (`AttnImpl`) | `exact` for `<= 4k` prompts; `flash` at `4k–128k+` to avoid `O(T^2)` score buffers (refuses `--kv-quant q4`, `--kv-window` together with `--kv-quant`, Qwen4 QSA and chunked-iRoPE Llama 4). |
| `--matmul` | `exact` | `exact`, `split-k` | `model.matmul_impl` (`MatmulImpl`) | Dense matmul schedule ([contract](FP_CONTRACT_DENSE_SPLIT_K.md)); try `split-k` (`GPU == CPU` 0-ULP) when `M <= 64` and `K >= 1024`. |
| `--f32-residual` | Off | Flag *(GGUF only)* | `GgufLoadOptions { f32_residual: true }` | Keeps residual stream & norms in `f32` on `F16`/`BF16` `.gguf` files while weights stay 16-bit ([contract](FP_CONTRACT_GGUF_F32_RESIDUAL.md)). |
| `--prefetch` | Off | Flag *(GGUF)* | `rustmlx::set_prefetch_weight_files(true)` | Reads each GGUF's tensor data into the page cache in the background at open (`madvise(MADV_WILLNEED)`, sequential; advisory, evicts other cached files if the weights do not fit). A cold first token otherwise pages mapped weights in on demand ([MAPPED_WEIGHTS.md](MAPPED_WEIGHTS.md)). Also on `serve`, `eval-ppl`. |
| `--no-mmap` | Off (mapped) | Flag *(GGUF)* | `rustmlx::set_map_weight_files(false)` | Reads weight files into memory and copies or repacks every tensor instead of using Q4_K tensors in place from a mapping: nothing reads the file after loading, so a network or removable volume that disappears cannot raise `SIGBUS` mid-run. Costs the weights in anonymous memory and about twice the file at load. Also on `serve`, `eval-ppl`. |
| `--kv-dtype` | `default` | `default`, `bf16`, `f16`, `f32` | `KvCacheConfig.store_dtype` | `default` uses `bf16` KV on `f32` GGUFs (50% less KV RAM, faster decode) and activation dtype on safetensors; `f32` for strict `f32` KV. |
| `--kv-quant` | `none` | `none`, `q8` *(exp. `q4`)* | `KvCacheConfig.quant` (`KvQuant`) | Group-64 affine KV quantisation; pair `q8` with `--attn flash` at `16k–128k` (`< 0.01` KLD). Refused (with `--kv-window`) on Qwen4 (QSA), chunked-iRoPE Llama 4, Inkling 2, Gemma 4 and Muse-Glimmer with per-layer SWA. |
| `--kv-window` | `None` (full) | `usize >= 1` | `KvCacheConfig.window` | Sliding-window ring KV (`O(window)` RAM); pair `2048–8192` with `--kv-sinks 4` (refused on the same architectures as `--kv-quant`). On a model with its own uniform `sliding_window` W (Mistral / Mixtral v0.1, Phi-3, `llama` / `phi3` GGUF `attention.sliding_window`; Qwen GGUFs ignore that key; [inference.md](inference.md#troubleshooting)) only `N <= W` without sinks is accepted, and `--kv-quant` needs such a window. |
| `--kv-sinks` | `0` | `usize >= 0` *(needs `--kv-window`)* | `KvCacheConfig.sinks` | Anchors first `S` prompt tokens before the ring (`--kv-sinks 4` prevents perplexity collapse after wrap-around). |
| `--prefill-chunk` | `None` (`512` windowed) | `usize >= 1` | `KvCacheConfig.prefill_chunk` | Splits long prompts into `N`-token chunks (atomic rollback on error); use `1024–2048` on `8k–128k` (`512` under tight RAM). |
| `--mtp[=K]`, `--mtp K` / `--no-mtp` | Off | `K` in `0..=3` (bare `--mtp` = `3`) | `MtpHeadRef::generate_with_sampler_in` | NextN/MTP lossless speculative decoding with the checkpoint's own head: Qwen4 `blk.40`, DeepSeek-V3 / R1 / Kimi K2 (`deepseek2`), GLM-4.7 (`glm4_moe_lite`), GLM-5 (`glm_moe_dsa`, `glm5next`). `K > 0` is refused with `--adapter` or `--draft-model`; the DeepSeek2 / GLM / GLM-5 MTP blocks are loaded only when it runs. Adaptive depth and fallbacks: [inference.md](inference.md#multi-token-prediction-mtp-speculative-decoding). |
| `--draft-model`, `--draft-k` | `None`, `4` | Path, `1..=7` | `spec::generate_speculative_chain` | Same-vocab attention-only draft model (`.gguf` or dir; hybrid/recurrent targets and `--kv-window` are refused). Takes precedence over `--mtp`. Applies the full sampler chain: each target row is sampled with the same per-step Philox key and sampler state as plain decoding and a draft token is kept only if it equals that sample, so the output equals `generate` without `--draft-model` for the same flags and `--seed`. Drafts are greedy for plain greedy decoding, else coupled through the same chain. |
| `--low-mem` | Off | Flag | `alloc::set_max_cached_bytes(256 << 20)` + `KvCacheConfig` | Caps the idle Metal buffer pool at `256 MiB`; sets `prefill_chunk = 512` unless `--prefill-chunk` is given; picks `--attn flash` when `--attn` is not given and the model is not Qwen4, Inkling 2, Llama 4 or Gemma 4 and `head_dim <= 512` (`LlamaModel::low_mem_flash`); picks `--kv-quant q8` when neither `--kv-quant` nor `--kv-dtype` is given, the cache is not flash + `--kv-window`, and the model accepts a Q8 cache. |
| `--exact`, `--t2` | Off (`Fast`) | Flag *(identical)* | `model.exec_mode = ExecMode::Exact` | Forces `0-ULP` GPU == CPU bit-exact T2 kernels (~1.4–2.5× slower on prefill; also on `serve`, `bench-*`, `eval-ppl`, `long-context`). |
| `--cpu` | Off (`Gpu`) | Flag | `Device::Cpu` | Pure-Rust CPU reference (`GPU == CPU` bit-for-bit, implies `--exact`) for small-model verification and debugging. |
| `RX_STATS=1` *(env)* | Unset | Any value | `model.kv_estimate` + `fusion_cache_stats()` | Prints KV & scratch memory estimates (`bytes/tok`, `peak_bytes`), Metal fusion cache hit rates, and the allocator's owned (and peak), mapped-weight-file and idle pooled bytes. |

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

### 1.2 `rustmlx long-context` harness & 1.3 `rustmlx serve` HTTP daemon

- **`rustmlx long-context`** (`examples/long_context.rs`) stress-tests and profiles `32k–128k+` contexts (`bench`, `needle`, `exact`, `profile`; `--window N`, `--sinks S`, `--chunk N`, `--quant q8|q4`, `--attn exact|flash`, `--yarn F`, `--yarn-orig N`, `--depth F`, `--no-cpu`):
  ```sh
  rustmlx long-context bench ./Qwen3-8B-Q4_K_M.gguf 131072 32 --yarn 4 --attn flash --quant q8 --chunk 2048
  ```
- **`rustmlx serve`** (alias `server`): multi-slot OpenAI / Anthropic / Ollama / `llama-server`-compatible HTTP daemon — full flag, endpoint and request-field reference in [SERVE_REFERENCE.md](SERVE_REFERENCE.md); several models in one process (`-m ALIAS=PATH`, `--models-config`) in [SERVE_ROUTER.md](SERVE_ROUTER.md).

---

## 2. Fine-tuning, PEFT adapters & preference optimization

`rustmlx::lora` and `rustmlx::dpo` run every post-training method on one Tier T2 (`GPU == CPU` 0-ULP) `f32` engine across dense (`bf16`/`f16`/`f32`), MLX 4/8-bit, and GGUF models — supporting **both ordinary and looped (`inkling2_loop`) architectures** under the same contract, with 128-row checkpointed cross-entropy and zero persistent dequant caches ([FP_CONTRACT_DORA.md](FP_CONTRACT_DORA.md), [FP_CONTRACT_DPO.md](FP_CONTRACT_DPO.md), [guide](lora.md)).

### Working fine-tuning -> merge workflow & guarantees

1. **Train QLoRA / DoRA / LoRA+ on GGUF** (or ordinary LoRA on `bf16` safetensors, or IA³) via `rustmlx lora-train` (`--dora`, `--loraplus-lr-ratio 8..16`).
2. **Preference-align with DPO / ORPO / SimPO** via `rustmlx dpo-train` (`--loss dpo|orpo|simpo`, optional `--init-adapter` warm-start, zero duplicate base RAM).
3. **Preview with `--adapter` during training:** `rustmlx generate --adapter ./ad model.gguf "Prompt"`.
4. **Merge into `bf16` (or the native dense `f16`/`f32` dtype)** for production serving or `imatrix` + `quantize` GGUF export: `rustmlx lora-merge --base <bf16-dir> --adapter ./ad --out ./merged`.
   - **Performance note:** after merge, decode speed matches a normal unadapted model (`0` extra dispatches); the `--adapter` path adds per-layer adapter dispatches and is intended only for training checks or temporary hot-swapping.
   - **What the contract pins:** the merge itself is bit-exact and identical on GPU and CPU, but a merged model is not bit-identical to the unmerged `--adapter` forward: merging rounds `W + (B @ A) * s` once to the weight dtype, while `--adapter` adds the `f32` LoRA branch in activation space ([FP_CONTRACT_LORA_MERGE.md](FP_CONTRACT_LORA_MERGE.md) §3; `f32` bases agree within `1e-5` row-normalised). Greedy outputs usually agree; check a prompt with `rustmlx generate --adapter ./ad <base> "<prompt>" 24` vs `rustmlx generate ./merged "<prompt>" 24`.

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
| **Procrustes Steering** | Zero-step orthogonal donor->recipient residual alignment (`+0.02`–`0.38 ms` GPU per 5-token prefill, [STEER_RESULTS.md](STEER_RESULTS.md)) | `rustmlx steer --mode cross-model --donor <big> --recip <small> --donor-layer 32 --recip-layer 28 --calib prompts.txt --save-map map.safetensors` |

*(GGUF-only families — `qwen4exp`, `gemma4`, `inkling2` / `inkling2_loop`, `llama4`, `muse-glimmer` — train QLoRA / DoRA / IA³ adapters, but `lora-merge` / `--save-merged` / safetensors export refuse them (`LoRA merge_into does not support ...`), and norm `modules_to_save` (`--train-norms`) is refused on `qwen4exp`, `gemma4` and `muse-glimmer` (as on every hybrid). Deploy such an adapter unmerged: `rustmlx generate --adapter ./ad model.gguf` or `rustmlx serve --lora ./ad model.gguf`. The `deepseek2` family, GLM-5 and `gpt-oss` take no adapters at all.)*

*(Refused fail-closed: `"PREFIX_TUNING"` — virtual past-KV prefixes conflict with recurrent `GatedDeltaNet` states, Qwen4 QSA/PLE caches, and looped Inkling 2 KV slots; use LoRA, DoRA, or IA³.)*

### 2.2 `rustmlx lora-train` & `rustmlx dpo-train` CLI flags

```sh
rustmlx lora-train [FLAGS] --out <adapter-dir> <model-dir-or.gguf>
rustmlx dpo-train  [--loss dpo|simpo|orpo] [--beta B] [--gamma G] [--lambda L] [--label-smoothing EPS] [--init-adapter DIR] [FLAGS] --out <adapter-dir> <model-dir-or.gguf>
```

| Flag Group | Flags & Defaults | Guidance |
|---|---|---|
| **Data & steps** | `--data FILE.jsonl` (`{"prompt","response"}` SFT; `{"prompt","chosen","rejected"}` DPO), `--steps 60`, `--batch 1`, `--accum 1`, `--seed 0`, `--raw` (`dpo-train` only), `--low-mem`, `--cpu` | Each pair is wrapped by `dpo::chat::ChatDelimiters` in one of 7 chat formats detected from special tokens (ChatML, DeepSeek-R1, Llama 3, Llama 4, Muse, Gemma 4, Inkling 2; other vocabularies are refused). `--low-mem` here only caps the idle Metal buffer pool at `256 MiB` (`alloc::set_max_cached_bytes`). Prefer `--batch 1 --accum 8` on variable-length chats. |
| **LR & LoRA+** | `--lr` (`1e-3` smoke / `1e-4..3e-4` SFT / `5e-5` DPO), `--lr-schedule constant\|cosine\|linear`, `--warmup-steps 0`, `--min-lr 0.0`, `--loraplus-lr-ratio 1.0` | Use `--lr-schedule cosine --warmup-steps 10`; add `--loraplus-lr-ratio 8..16` (lowering base `--lr` `2x–4x`) to accelerate `lora_B`. |
| **Method & rank** | `--rank 8`, `--alpha 16.0`, `--rslora`, `--dora`, `--ia3`, `--feedforward-modules LIST`, `--dropout 0.0` | `--dora` splits magnitude + direction (`use_dora: true`); `--ia3` trains `ia3_l` vectors (it has no rank: `--rank`, `--alpha`, `--rslora`, `--dropout`, `--rank-pattern`, `--alpha-pattern`, `--loraplus-lr-ratio` and `--seed` are refused with it, and `--feedforward-modules` is refused without it); `--rslora` stabilises `rank >= 32`. |
| **Targets & layers** | `--targets SPEC` (`all-linear`, `attn`, `mlp`, `attn+mlp`, `experts`, `attn+experts`, `shared-expert`, `attn+shared-expert`, `linear-attn`, or list), `--peft-experts`, `--rank-pattern`, `--alpha-pattern`, `--layers 16..32` | Default: `all-linear` on dense/hybrid, `attn` on MoE. `--peft-experts` writes 2-D `mlp.experts.{0..E}.*` keys (`rustmlx` loads 3-D & 2-D). |
| **Full-rank & merge** | `--train-norms`, `--train-lm-head`, `--modules-to-save LIST`, `--save-merged DIR`, `--merged-dtype bf16\|f16\|f32` | `modules_to_save` trains norms / untied dense `lm_head` in `f32`; `--save-merged` exports a standalone HF dir (dense bases only). Norms are refused on Qwen3.5 / Qwen3.5-MoE hybrids, Qwen4, Muse-Glimmer and Gemma 4 (`lora::saved::resolve`); `lm_head` must be untied, dense and bias-free; `embed_tokens` is refused. |
| **Preference (`dpo-train`)** | `--loss dpo\|simpo\|orpo` (`dpo`), `--beta` (`0.1` dpo / `2.0` simpo), `--gamma 0.5` (simpo), `--lambda 0.1` (orpo), `--label-smoothing 0.0`, `--init-adapter DIR` | `--init-adapter` warm-starts from an SFT adapter (refused, before any other flag check, with adapter-creation flags such as `--rank`, `--ia3`, `--feedforward-modules`); DPO `DetachedRefGuard` scores $\pi_{\text{ref}}$ with zero extra model RAM. |

### 2.3 `rustmlx lora-merge` & Rust API

Merge any saved `rustmlx`, HF PEFT, or Unsloth **LoRA, QLoRA, DoRA/QDoRA, or IA³** adapter into a dense (`bf16`/`f16`/`f32`) safetensors checkpoint (merge semantics above):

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

`rustmlx::finetune::FullTrainer` and `rustmlx full-train` update every dense decoder parameter via `f32` master weights (`peak = 32*N + model_bytes + trainable_bytes`, checked upfront against 90% of Metal's recommended working set, or of physical RAM if smaller; activations not included) with checkpointed cross-entropy and crash-safe HF safetensors export. Accepts dense float (`bf16`/`f16`/`f32`) decoders with separate or fused projections: Llama, Qwen2/2.5, DeepSeek-R1-Distill-Qwen, Qwen3, and dense Qwen3.5 hybrids ([contract](FP_CONTRACT_FULL_FINETUNE.md)); Mistral (with or without its v0.1 sliding window, applied as in inference) and Phi-4 (`Phi3ForCausalLM`, fused `qkv_proj`/`gate_up_proj`) pass the same checks but have no full-train test. Refused: any MoE layer (Mixtral, Qwen MoE), Qwen4, Llama 4, Inkling 2, Muse-Glimmer, Gemma 4, quantised (MLX or GGUF) weights, `--f32-residual`, attached adapters or steering.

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

Moved to [CLI_QUANTIZE.md](CLI_QUANTIZE.md) to keep this file under the size cap: `rustmlx imatrix` (native calibration collector; flags, formats) and `rustmlx quantize` (HF -> GGUF conversion and the `llama-quantize`-identical quantiser; flags, type table, Rust API).

---

## 5. Perplexity, KL-divergence evaluation & benchmarks

### 5.1 `rustmlx eval-ppl` CLI reference

`rustmlx eval-ppl` (`examples/eval_ppl`) runs `llama-perplexity`'s chunked scoring method plus full-vocab `f64` and `llama-perplexity`-compatible `u16` KL divergence ([EVAL.md](EVAL.md)):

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
| `--attn`, `--kv-dtype`, `--kv-quant`, `--kv-window`, `--kv-sinks`, `--prefill-chunk` | Cacheless `f32` if *none* passed | Same as `generate` | With *none* of these, runs cacheless `hidden_states` (`f32` K/V). Passing *any* of them switches to a cached forward (`--attn` defaults to `exact` there) to measure that mode's KLD. |
| `--matmul`, `--f32-residual`, `--exact` / `--t2` | `exact`, Off, Off (`Fast`) | Same as `generate` | Apply in either mode and do not switch to the cached forward. `--matmul`, `--f32-residual` and the cache flags above are refused with `--logits` (no model). |
| `--cpu` | Off (`Gpu`) | Flag | Evaluates on the pure-Rust CPU reference stream. |

### 5.2 Benchmark & diagnostic tools (`rustmlx <subcommand>` / `examples/`)

| Subcommand / Example | Command Arguments & Flags | Purpose & Environment Knobs |
|---|---|---|
| `device-info` | *(no flags)* | Prints GPU name, `max_buffer_length`, `recommended_working_set`, `physical_memory`, pool cap, and FP contract probe. |
| `bench-decode` | `<model> [steps=50] [context=20] [--profile] [--trace] [--timeline] [--attn=exact\|flash] [--matmul=exact\|split-k] [--kv-dtype=bf16\|f16\|f32\|default] [--f32-residual]` | Single-token decode `tok/s`, GPU vs wall ms, dispatches, and `logits hash` (`--profile` kernel breakdown; `--trace` dispatch order; `--timeline` cmdbuf floor). |
| `bench-prefill` | `<model> [lengths=512,2048,8192] [reps=3] [--profile] [--trace] [--timeline] [--chunk N] [--kv-dtype f16\|bf16\|f32] [--pool-gib=N]` | Prompt prefill `tok/s` across lengths, with the peak owned memory (`--timeline`: one forward's wall time split into GPU time and the idle gaps between command buffers; `--chunk N`: feed the prompt through a KV cache N tokens at a time, as `serve` does with 2048; `--profile`: GPU time per kernel class of one extra pass; `--trace`: also the 40 costliest dispatches grouped by class, primitive, shape and dtype, e.g. `80x 49 ms t1_gguf_mm FastGgufMatmul [1, 512, 260]`; `--pool-gib=N` pool cap; `BENCH_VERBOSE=1` build vs eval ms). |
| `bench-long` | `<model> <context> [steps=32] [--window N] [--sinks S] [--quant q8\|q4] [--kv-dtype bf16\|f16\|f32] [--chunk N=2048] [--attn exact\|flash] [--matmul exact\|split-k] [--yarn F] [--f32-residual]` | End-to-end 32k–128k+ prefill + decode benchmark (`BENCH_PROFILE=1` kernel breakdown, `BENCH_PER_CHUNK=1` per-chunk timing). |
| `peft_logits` / quality checks | `peft_logits [--cpu] <dir> <tok,...> [out.json]` · `flash_quality <model> [n=100]` · `kv_quality <dir> <txt> [tokens=4096] [...]` · `qmm_quality <mlx-dir>` | Raw logits dump for `scripts/peft_reference.py`, plus teacher-forced KLD & greedy agreement checks. |
| Kernel micro-benches | `bench_flash` (`BENCH_HASH=1`) · `bench_attn_stages` · `bench_kv_attention` · `bench_matvec` · `bench_qmatvec` · `bench_matmul` · `bench_gguf` · `bench_mla` (one MLA decode call, Exact vs Fast) · `bench_matrix` (one model, pp/tg matrix; driven by `scripts/bench_matrix.py`) · `phase1` | Isolated Metal kernel throughput, dispatch-rule verification, and `GPU == CPU` smoke tests. |

---

## 6. Residual-stream steering (`rustmlx steer` & `rustmlx::steer`)

Moved to [CLI_STEER.md](CLI_STEER.md) to keep this file under the size cap: `rustmlx steer` (orthogonal Procrustes residual-stream steering; flag table, `ProcrustesConfig` defaults, Rust API, when to steer) and `rustmlx abliterate` (refusal-direction probing, steering, LoRA export, weight excision and verification; flag table and Rust API).

---

## 7. Bidirectional Embeddings (`rustmlx::bert`) & C11 / Python API (`crates/capi`)

- **Bidirectional BERT & `nomic-bert` encoders (`rustmlx::bert::BertModel`, [FP_CONTRACT_BERT.md](FP_CONTRACT_BERT.md)):** Loads standard BERT (`learned` position + token-type embeddings; owned `erf_f32` GELU for HF `hidden_act: "gelu"`, `tanh` GELU for `gelu_new` / `gelu_pytorch_tanh` / `gelu_fast` and for every GGUF `bert` file) and `nomic-bert` (`NeoX` RoPE + `SwiGLU` + post-LayerNorm) from SafeTensors (including `sentence-transformers` `1_Pooling` / `2_Dense`) or GGUF (any supported quant type incl. `IQ3_XXS`/`IQ3_S`), paired with HF `WordPiece` (`tokenizer.json`) or GGUF `bert`/`wpm` (`▁` phantom-space) tokenizers:
  ```rust
  use rustmlx::{bert::{BertModel, Pooling}, gguf::Gguf, tokenizer::Tokenizer, Device};

  let g = Gguf::open("nomic-embed-text-v1.5.Q8_0.gguf", Device::Gpu)?;
  let (tok, bert) = (Tokenizer::from_gguf(&g)?, BertModel::from_gguf(&g)?);
  let ids = tok.encode("search_document: zero-dependency Metal ML runtime", true)?;
  let emb = bert.embed_truncated(&ids, Pooling::Mean, Some(256), true)?; // Matryoshka 256-D + L2 norm
  let (batch_h, lens) = bert.forward_batch(&[ids.as_slice(), &[101, 2054, 102]], 0)?; // right-padded == single 0-ULP
  // pooled + normalised batch: bert.embed_batch(...) (see FP_CONTRACT_BERT.md)
  ```
- **Zero-dependency C11 ABI & Python `ctypes` bindings (`crates/capi`, [capi.md](capi.md)):** Build `librustmlx_capi` via `cargo build --release -p rustmlx-capi`, include `crates/capi/include/rustmlx.h` from C11/C++17, or run with `PYTHONPATH=crates/capi/python` in Python 3 (`rx.Array`, `rx.Tokenizer`, `rx.LlamaModel`, `rx.KvCache`, `rx.BertModel`).

---
