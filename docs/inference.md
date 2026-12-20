# Inference

## Loading a model

- **Model directory** (Hugging Face / MLX layout): `config.json`, `tokenizer.json`, `*.safetensors`.
  Weights may be dense (f32/f16/bf16) or MLX affine-quantised (4/8-bit).
  `LlamaModel::load(dir, Device::Gpu)`; `Tokenizer::from_file(dir.join("tokenizer.json"))`.
- **GGUF file (single or multi-shard `*-00001-of-0000N.gguf`):** `let g = rustmlx::gguf::Gguf::open(path, Device::Gpu)?`, then `g.load_model()` and
  `Tokenizer::from_gguf(&g)` (when `split.count > 1`, pass shard 1 and sibling shards open automatically; supports `"gpt2"` byte-level BPE, `"llama"` score-based SentencePiece BPE, `"gemma4"` SPM-BPE, and `"bert"`/`"wpm"` WordPiece). Supported tensor types: F32, F16, BF16, Q8_0, Q6_K, Q5_K, Q4_K, Q3_K,
  Q2_K, Q5_0, Q5_1, Q4_0, Q4_1, IQ4_NL, IQ4_XS, IQ3_XXS, IQ3_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M, TQ1_0, TQ2_0, MXFP4, NVFP4, Q1_0, Q2_0, PTQ1_0, so standard `_K_M`, `_K_S`, `IQ2_*`/`IQ3_*`/`IQ4_*` and legacy files load. Each
  dequantises bit for bit as llama.cpp does (an NVFP4 tensor's `.scale` tensor is folded into its planes; see
  [QUANT_LAYOUT.md](QUANT_LAYOUT.md)). A file with any other type (Q8_1, Q8_K, integer types) is
  refused at load with an error naming the tensor and its type.
- **Architectures:** Llama, Llama 4 (`llama4` Scout / Maverick GGUF; see [FP_CONTRACT_LLAMA4.md](FP_CONTRACT_LLAMA4.md)), Mistral, Mixtral (`MixtralForCausalLM` safetensors & `llama` MoE GGUF; [FP_CONTRACT_MIXTRAL_PHI4.md](FP_CONTRACT_MIXTRAL_PHI4.md)), Phi-4 (`Phi3ForCausalLM` safetensors & `phi3` GGUF; [FP_CONTRACT_MIXTRAL_PHI4.md](FP_CONTRACT_MIXTRAL_PHI4.md)), Gemma 4 (`gemma4` GGUF; [FP_CONTRACT_GEMMA4.md](FP_CONTRACT_GEMMA4.md)), Muse-Glimmer (`muse-glimmer` GGUF; [FP_CONTRACT_MUSE_GLIMMER.md](FP_CONTRACT_MUSE_GLIMMER.md)), Inkling 2 (`inkling2` / `inkling2_loop` GGUF; [FP_CONTRACT_INKLING2.md](FP_CONTRACT_INKLING2.md)), Qwen2/2.5, DeepSeek-R1-Distill-Qwen (7B/14B), Qwen3, plus Qwen3-MoE and Qwen2-MoE (see [moe.md](moe.md)), the
  Qwen3.5 hybrid decoders (`Qwen3_5ForConditionalGeneration` safetensors, plus `qwen35` and `qwen35moe` GGUF; see below), Qwen4-35B-A3B (`qwen4exp` GGUF; see [FP_CONTRACT_QWEN4.md](FP_CONTRACT_QWEN4.md)), and bidirectional BERT / `nomic-bert` encoders via `rustmlx::bert::BertModel` ([FP_CONTRACT_BERT.md](FP_CONTRACT_BERT.md); see below).
- `Device::Gpu` and `Device::Cpu` give identical logits bit for bit. The CPU stream is the exact
  reference and is much slower; use the GPU for real work.

## Generating text

The `generate` example is the quickest way in:

```sh
cargo run --release -p rustmlx --example generate -- <model-dir-or.gguf> "<prompt>" [max-tokens]
```

| Flag | Effect |
|---|---|
| (default) | greedy decoding; the prompt is wrapped in the model's chat template (the embedded Jinja template, else a preset detected from special tokens; see [CLI_REFERENCE.md](CLI_REFERENCE.md) §1.1) |
| `--raw` | feed the prompt as is, without the chat wrapper |
| `--add-special` | with `--raw`: apply the tokenizer's BOS/EOS rules, as llama.cpp's `llama-simple` does (needed to compare with it on files that set `add_eos_token`) |
| `--temperature T --top-k K --top-p P --seed N` | seeded sampling; the same seed gives the same text on every run and on `--cpu` |
| `--adapter DIR` | apply a LoRA adapter saved in PEFT's layout (see [lora.md](lora.md)) |
| `--attn flash` | opt-in flash attention (default `--attn exact`); see below |
| `--cpu` | run on the CPU reference stream |

In code, `LlamaModel::generate_greedy(prompt, max_new, stop, on_token)` and
`generate_sampled(prompt, max_new, stop, &SamplingParams { temperature, top_k, top_p }, Key::new(seed), on_token)`
(`rustmlx::random`).

## Multi-token prediction (MTP) speculative decoding

`generate --mtp[=K]` (off by default) and `serve` (on by default; `--no-mtp` or `--mtp 0` turns it
off) draft up to `K` tokens per step (`1..=3`, bare `--mtp` = 3) with the checkpoint's own NextN/MTP
head and verify them with one forward of the main model. A drafted token is kept only if it equals
the token the main model samples at that position with the request's full sampler chain and the
same per-step Philox key, so greedy and seeded sampled output is identical to decoding without MTP
(and GPU == CPU in `--exact`).

Heads:
- Qwen4 (`qwen4exp`): the single `blk.40` head ([FP_CONTRACT_QWEN4.md](FP_CONTRACT_QWEN4.md) §5).
- DeepSeek-V3 / R1 / Kimi K2 (`deepseek2`), GLM-4.7 (`glm4_moe_lite`), GLM-5 (`glm_moe_dsa`): the
  `nextn_predict_layers` MLA + dense/MoE modules `blk.{L+m}.nextn.*`; `Glm5Next` (`glm5next`): DSA
  modules with the KPool indexer. Files whose `nextn` tensors were stripped load without a head.

DeepSeek-family heads:
- Module 0 reads `eh_proj([enorm(embed(t_{i+1})); hnorm(h_i)])` with `h_i` the main model's hidden
  after the final `output_norm`, as the GGUF reference implementation feeds its `h_nextn` (for
  `glm5next`, the mean of the residual streams, then `output_norm`; a per-stream `[H_c, D]` `hnorm`
  instead reads the raw streams). Deeper modules and chained draft steps read the previous
  module's output after its `shared_head_norm` (or `output_norm`), which also feeds the LM head.
- Several modules run as a cascade (DeepSeek-V3's sequential MTP): module `m` keeps exactly
  `len - m` verified positions of its own latent KV, carrying module `m - 1`'s last output across
  calls. Draft depth `d` below the module count runs module `d` over its pending positions; deeper
  steps chain the last module. With one module (every released checkpoint) each step chains it.
- `index_share_for_mtp_iteration` (GLM-5): repeated runs of one module within a draft reuse that
  module's first top-k indices; verified positions always run the module's own indexer.
- The MTP blocks are loaded only when MTP can run (`GgufLoadOptions::skip_mtp`: `generate` without
  `--mtp K > 0`, which it refuses with `--adapter` or `--draft-model`; `serve --mtp 0` /
  `--draft-model`). Loaded blocks count towards `LlamaModel::weight_bytes`.
- `generate` decodes without MTP when the cache already holds context, with `--kv-window`, or with
  dynamic-NTK RoPE (the MTP state could not follow the cache).

Adaptive depth (`generate` for the DeepSeek-family heads, single-slot `serve` steps for all heads):
the first 16 verify steps draft `K`; then the depth follows the acceptance EMA (`alpha = 0.1`):
`>= 0.45` gives `K`, `>= 0.25` gives `min(K, 2)`, `>= 0.12` gives 1, and below that no drafting
except a one-token probe every 32 undrafted tokens (`mtp::MTP_REPROBE_INTERVAL`), so acceptance
can recover. `serve`'s Qwen4 batched (`B >= 2`) depth uses stricter tiers but the same probe. `serve` details (n-gram lookup on undrafted steps, prefix reuse) are in
[SERVE_REFERENCE.md](SERVE_REFERENCE.md#speculative-decoding).

## Flash attention (opt-in)

`--attn flash` (in code: `model.attn_impl = AttnImpl::Flash`, or `Array::try_flash_attention`
per call) switches attention to an online softmax over fixed blocks of 32 keys and segments of
128 keys, merged in key order. It reads K and V once per GQA group and splits long contexts
over segments, so long-context decode is faster (see the speed table).

What it means:
- It is a **different numerical definition** of attention, pinned in
  [FP_CONTRACT.md](FP_CONTRACT.md), "Flash attention (opt-in)". Results differ from the
  default attention by rounding, so logits differ in the last bits and greedy text can
  diverge after some tokens. In the contract's sense it is a different model.
- It is still exact in its own right: GPU and `--cpu` give identical bits, every run gives
  the same bits, and a cached decode step equals the matching prefill row.
- The default never changes: without the flag, attention is the exact three-stage
  computation, bit for bit as before.
- Training and autodiff use the default attention: a gradient through flash attention
  returns `Error::Unsupported`.
- It implements no attention mask but the causal one (optionally windowed):
  `AttnMask::BidirectionalWindow` (the encoders' local attention) returns
  `Error::Unsupported` on every device.

## Qwen3.5 (hybrid linear attention)

Point `generate` (or `LlamaModel::load`) at the Hugging Face directory as downloaded: the text decoder
under `model.language_model.*` is loaded, the vision tower and the multi-token-prediction head are
ignored. Three of every four layers are Gated DeltaNet (linear attention with a recurrent state), the
fourth a gated softmax attention with partial RoPE. The cache keeps, per linear layer, a fixed-size
state (the conv window and a [heads, 128, 128] f32 matrix), so memory does not grow with context there.

- GPU and `--cpu` give identical bits; a prompt fed in one call, in pieces or token by token gives
  identical logits and states (docs/FP_CONTRACT.md, "Linear attention").
- KV cache modes (`--kv-window`, sinks, `--kv-quant`, chunked prefill) apply to the full-attention layers;
  the linear layers' states are constant-size and exact in every mode, and a chunked call that fails is
  rolled back, states included. `kv_estimate` counts the states.
- Prefill runs the exact recurrence token by token (no chunked approximation of the sum order); it is
  parallel over heads and state columns.
- Supported on GGUF too (`qwen35` dense, `qwen35moe` MoE, and `qwen4exp` Qwen4-35B-A3B with 4-stream hyper-connections, QSA lightning-indexer sparse attention, and sliced memory-mapped N-gram `per_layer_token_embd`, single-file or multi-shard `*-00001-of-0000N.gguf`, including the `"qwen35"` and `"qwen4"` GGUF pre-tokenizers) and with LoRA / QLoRA ([lora.md](lora.md#hybrid-models-qwen35)). Not supported: `qwen3_5_moe` / `qwen4` HF v5 safetensors (fused `gate_up_proj` experts) and `Qwen3-Next` (`qwen3_next` / `qwen3next`). These are refused early with a clear error.
- Speed and agreement with Hugging Face transformers: [LINEAR_ATTENTION.md](LINEAR_ATTENTION.md), "Status and results". Dense bf16
  decode was slow (9B: 5.3 tok/s) before the dense matrix-vector schedule (`matvec.metal`), which took it
  to 26.6 tok/s (historical figures from LINEAR_ATTENTION.md "Open issues").

## Speed (M3 Ultra, Qwen3-VL-4B 4-bit unless noted)

| | |
|---|---|
| Decode | about 95 tok/s at short context (65 before the split-K quantised matmuls, 50 before the qmatvec and scheduling work of December 2026), about 30 tok/s at 8k |
| Prefill | about 200 tok/s for 20 tokens, about 1000 tok/s at 2k, an 8k prompt in about 10 s |
| GGUF Qwen3 0.6B (Q8_0 / Q4_K_M) | about 186 / 177 tok/s decode at short context, 136 / 131 at 2k, 69 / 68 at 8k; about 5300 / 5200 tok/s prefill at 512 tokens (on a quiet GPU; the previous build ran 160 / 153 decode and 5650 / 5530 prefill in the same session). That is 0.58-0.66x llama.cpp's exact-attention (fa 0) decode and 0.47x its prefill on the same files: see [PERFORMANCE.md](PERFORMANCE.md#performance-analysis-t2-safe-optimisations-first-llamacpp-baseline) (split-K round) |
| Qwen3-VL-30B-A3B MoE 4-bit | about 71 tok/s decode (56 before the split-K quantised matmuls), about 650 tok/s prefill at 512 tokens |
| Qwen3.5-0.8B / 9B bf16 (hybrid) | 25.8 / 5.3 tok/s decode, 3750 / 496 tok/s prefill at 512 tokens |
| `--attn flash` (opt-in) | decode 1.1x the default at 2k context and 1.4-1.55x at 8k (4B: 24.8 -> 38.5 tok/s at 8k on a busy GPU); same speed at short context; prefill: same speed up to 8k; at 128k (Qwen3-8B Q4_K_M, chunk 2048) flash measured 73 tok/s on an interim f32 tile, while the default exact path now runs about 100 tok/s since its prefill fix, so exact is the faster prefill there. With a window or `--kv-quant q8` (8B, 32k): decode 53 vs 40 tok/s (window) and 27 vs 10 (q8), prefill same (window) or 27% slower (q8): [FP_CONTRACT_FLASH_KV.md](FP_CONTRACT_FLASH_KV.md), "Status". Details: [PERFORMANCE.md](PERFORMANCE.md#performance-analysis-t2-safe-optimisations-first-llamacpp-baseline), "Flash attention (opt-in)" |

`examples/bench_decode.rs` and `bench_prefill.rs` measure these on your machine
(`bench_decode ... --attn flash` for the opt-in flash attention; `bench_flash` times one
attention call in each mode, and `flash_quality` compares the two modes' outputs on a model).

## Output quality vs llama.cpp

The `eval_ppl` example computes perplexity and KL divergence exactly as llama.cpp's
`llama-perplexity` does: same chunks and scored tokens, same statistics, and the same
`--kl-divergence-base` file format, so each tool can score the other engine's logits.

```
cargo run --release -p rustmlx --example eval_ppl -- -m model.gguf -f wiki.test.raw --chunks 20
```

Measured on Qwen3-Embedding-0.6B (WikiText-2, `-c 512`, 20 chunks; details and caveats in
[EVAL.md](EVAL.md)):

- On the same weights the two engines' PPL agree to 4 significant digits (995.26 against 995.16
  with F32 weights).
- On the same quantised file, rustmlx is measurably closer to the full-precision output for Q8_0,
  Q4_K_M and Q3_K_M (e.g. Q4_K_M: KLD 0.4082 against 0.4102). The differences are not significant
  for Q6_K, and llama.cpp is slightly closer for Q2_K. llama.cpp's Metal backend rounds activations,
  the KV cache and dequantised weights to half precision; rustmlx keeps them in f32.
- An F16 GGUF runs in f16 activations in rustmlx (MLX semantics), which makes it slightly less
  exact than llama.cpp's F16 run. Use the F32 file, or a quantised one, as the reference.
- The differences between the engines are under 1 % of the error that quantisation itself adds.

## Memory

- Weights are memory-mapped where alignment allows. MLX files with unpadded headers get one aligned
  copy at load.
- GGUF Q4_K tensors are used in place from the mapped file (no repack; [MAPPED_WEIGHTS.md](MAPPED_WEIGHTS.md): flags
  `--prefetch` and `--no-mmap`, accounting, `SIGBUS` on a vanishing volume). The other GGUF block-quantised tensors
  are repacked into their own storage at load; once a tensor is
  repacked, its pages of the read-only file view are released (`ReadOnlyMap::release`: the range is
  mapped again, so the bytes stay readable), so the resident set holds the repacked copy, not both.
  Float tensors stay zero-copy views of the file. `Gguf::released_bytes()` reports the bytes
  released. Measured with `/usr/bin/time -l`, load plus one token, 2026-12-18: Qwen3-8B Q4_K_M
  (5.0 GB) maximum resident set 10.13 -> 5.12 GB, Gemma 4 26B-A4B Q4_0 (14.6 GB) 29.3 -> 15.0 GB;
  peak footprint unchanged (7.87 / 15.76 GB), load time unchanged within noise. The footprint
  still counts the repacked copy: see [moe.md](moe.md#memory-what-the-repack-costs).
- Freed GPU buffers are kept for reuse up to a cap: `min(4 GiB, RAM / 16)` by default (3 GiB on a
  48 GB machine, 4 GiB from 64 GB up). `rustmlx::device_info()` reports physical memory and the cap
  in effect, and `rustmlx::alloc::set_max_cached_bytes(bytes)` overrides it (lowering it frees memory
  at once). The `device_info` example prints all of this.

## Long context

The KV cache has a default mode and opt-in modes. **Every opt-in mode is a different model**: its
logits are not the full model's, and its distance from it is measured (below), never assumed. Each
mode is exact on its own terms: GPU and CPU give identical bits, and so do chunked and one-shot
prefill. The definitions are in [FP_CONTRACT.md](FP_CONTRACT.md) "KV cache modes".

| Flag (`generate`) | API (`KvCacheConfig`) | Effect |
|---|---|---|
| (default) | `KvCacheConfig::default()` | full cache: every position visible; buffers double from 256 rows up to 4096, then grow by 4096 |
| `--kv-window N` | `window: Some(N)` | sliding window: position p sees keys with `p - j < N`; keys keep their original RoPE positions; memory bounded by `S + N + chunk` rows per layer, evicted rows reused as a ring |
| `--kv-sinks S` | `sinks: S` | with a window: the first S positions stay visible forever (attention sinks) |
| `--kv-quant q8` | `quant: Some(KvQuant::Q8)` | keys and values stored 8-bit (MLX affine, groups of 64 per (token, head) row): 53% of the bf16 bytes; attention is defined over the dequantised cache. `q4` exists as an experiment only; `none` (the default) is unquantised (dtype names such as `bf16` are refused here: a 16-bit store is `--kv-dtype`) |
| `--kv-dtype f32` | `store_dtype: Some(Dtype::F32)` | f32-activation models (GGUF): **the default store is bf16** (`None`): keys and values rounded to bf16 when cached and widened exactly when read; attention math stays f32; half the f32 cache's bytes (llama.cpp keeps an f16 cache). `f32` restores the f32 cache (the pre-2026-12-12 default bits); `f16` is also available, but bf16 is the one to use for speed (measured below). An explicit 16-bit store is refused with `--kv-quant` (both define the stored row; a quantised cache is unaffected by the default) and under bf16/f16 activations, whose cache already stores their dtype. [FP_CONTRACT_KV_DTYPE.md](FP_CONTRACT_KV_DTYPE.md) |
| `--prefill-chunk N` | `prefill_chunk: Some(N)` | feed long prompts N tokens per step (bounded activation memory); window mode defaults to 512 |

```rust
use rustmlx::kvcache::{KvCacheConfig, KvQuant, KvUse};
let cfg = KvCacheConfig { window: Some(32768), sinks: 4, quant: Some(KvQuant::Q8), ..Default::default() };
let mut cache = model.new_cache_with(cfg)?;
let out = model.generate_sampled_in(&mut cache, &ids, 256, &stop, &params, key, |_| {})?;
let est = model.kv_estimate(ids.len(), ids.len() + 256, &cfg, KvUse::PromptThenDecode); // bytes/token, rows, peak
```

`--attn flash` combines with the full cache (chunked or not), with a window (and sinks), and with
`--kv-quant q8` on the full cache: each combination is its own pinned definition
([FP_CONTRACT_FLASH_KV.md](FP_CONTRACT_FLASH_KV.md); flash reads the packed 8-bit rows directly, with no
dense copy). `--attn flash` with `--kv-quant q4`, or with a window and `--kv-quant` together, is refused
with an error. Every `--kv-dtype` store combines with flash wherever an f32 cache does.

**The KV store dtype, measured** (Qwen3-8B Q4_K_M GGUF, M3 Ultra, `bench_long --chunk 2048`, 16 decode
steps after the prompt; 128k with `--yarn 4`; KV = stored bytes, measured, equal to the estimate):

| Context, attention | store | KV (GB) | prefill (s) | decode (ms/token) | attention in decode (ms/token) |
|---|---|---|---|---|---|
| 32k exact | f32 | 9.66 | 118.5 | 74.1 | 58.4 |
| 32k exact | f16 | 4.83 | 116.5 | 71.6 | 55.1 |
| 32k exact | bf16 | 4.83 | 118.5 | 71.7 | 55.9 |
| 32k flash | f32 | 9.66 | 152.4 | 32.0 | 15.9 |
| 32k flash | f16 | 4.83 | 127.2 | 35.0 | 18.6 |
| 32k flash | bf16 | 4.83 | 134.0 | 27.2 | 11.0 |
| 128k flash | f32 | 38.65 | 1789.6 | 77.8 | 59.5 |
| 128k flash | bf16 | 19.33 | 1497.2 | 55.3 | 37.6 |

(128k exact with the f32 store, measured earlier on main: 1315 s prefill; exact with bf16 and f16 at
128k were not run.) The store halves KV memory in every mode (peak live 49.3 → 29.9 GB at 128k flash).
With flash, bf16 makes decode attention 31–37% faster and prefill 12–16% faster; in this table f16
speeds up flash prefill but its decode attention is 17% slower than f32. That was a register-occupancy
cliff in the flash decode body (`rx_fl_body`), since fixed with identical bits: 32k f16 flash decode
attention went from 502.9 to 241.8 µs (`bench_flash`; bf16 253.3 µs, f32 404.6 µs; PLAN_NEXT.md,
"Next"). The table rows were not re-measured after the fix. **bf16 stays the default store**. Exact attention changes little (its decode schedule is not bound by
K/V reads).

Quality of the bf16 default against the f32 store, same model, wikitext-2 test, 8k context, 3 chunks
(12 285 scored tokens): PPL 7.9056 (bf16) vs 7.9071 (f32); mean KL divergence 0.000025 (exact, f64
over the full vocabulary), 99th percentile 0.00025, maximum 0.0097; same top-1 token 99.845%. The
cacheless forward equals the f32 store exactly (KLD 0, top-1 100%):

```
eval_ppl -m Qwen3-8B-Q4_K_M.gguf -f wiki.test.raw -c 8192 --chunks 3 --kv-dtype f32 --save-logits base_f32.rxl
eval_ppl -m Qwen3-8B-Q4_K_M.gguf --kl-divergence-base base_f32.rxl --kl-divergence --kv-dtype bf16
```

Before generating, `generate` estimates the peak KV memory for the prompt plus max-tokens
(`kvcache::estimate`) and refuses a context whose peak KV plus weights exceed 90% of Metal's recommended
working set (or of physical memory, if smaller; `kvcache::check_memory`). The peak is the stored rows plus:
- the growth overlap, only if the cache grows after its first allocation (a prompt in one call allocates its
  rows at once; a chunked prompt grows from its first chunk; decode grows step by step): an old store is
  released at eval's next batch flush. The flush starts at 256 MiB of outputs but waits for the oldest command
  buffer only once a newer one is queued behind it (the waited-for, the queued and the open buffer are all alive: up to
  about twice the limit with node-sized outputs), so 512 MiB is counted: at most `ceil(512 MiB / new store)` old
  stores are alive together (four of 128 MiB for the 4B growing past 65536 rows), never more than every layer's.
  `generate` reserves `prompt + max-tokens` before its first forward and estimates with
  `LlamaModel::kv_estimate_reserved`: the stores are allocated whole at their final size, nothing grows, the overlap is
  0 (Qwen4 does not honour the hint and keeps it). `serve` reserves per request only `prompt + min(max_tokens, 512)`
  rows (never above `--ctx-size`), within its per-slot estimate;
- window mode with `KvUse::MultiTurn`: the rollback copies of a later chunked call (below), at most `W - 1`
  rows per layer, one page-rounded buffer per layer and chunk (on the CPU stream: the call's starting stores,
  held whole, exactly as allocated; a growth's old buffers are these). `generate` and `bench_long` pass
  `KvUse::PromptThenDecode` (one prompt call, then single-token steps): no later chunked call, no copies;
- prefill temporaries (exact attention; `--attn flash` reads the stores, packed rows included, and has
  none): in full q8 mode a multi-token call dequantises every cached row of a layer (dense K and V at the
  context); in window mode the call's key range (at most `S + W + chunk - 1` rows) is gathered dense, and its
  scores and probabilities run in blocks of at most 128 MiB each (one query row when a row is larger). A layer's temporaries live until eval's next flush after its attention, so
  `ceil(512 MiB / per layer) + 1` layers' are counted (three for the 4B in q8 at 100k), at most every layer;
- the attention scratch (full and q8-full modes): exact multi-row attention on the GPU runs its query rows
  in passes of at least 256 rows (fewer when the call has fewer, or when one buffer of the device's
  `maxBufferLength` holds fewer), with a [query heads, rows, keys] score block per pass:
  `max(512 MiB, 256 x heads x keys x dtype bytes)`, from the shapes and that fixed limit only. (`--attn
  flash`, in every cache mode it runs with, allocates only its split decode's segment partials, about 17 MB
  per layer at 128k for the 8B, and with a window only over the sink and window segments; the CPU stream one
  node's copies of q, k, v and its output, K and V over the stores' capacity.) With 32 query heads the score block
  is 32 KiB per cached key in f32 (GGUF models run in f32) or 16 KiB in bf16: for a 2048-token chunk at
  32k / 64k / 128k keys, 1.1 / 2.1 / 4.3 GB in f32 (0.5 / 1.1 / 2.1 GB in bf16), about 11% of the 8B's or
  the 4B's KV cache. Blocks count towards eval's flush (256 MiB, counted as 512), so one past 512 MiB is alone; smaller ones
  are counted as alive together until the flush (per prompt chunk, at most one per layer). A
  refused context names them ("attention buffers") in the error. Example: Qwen3-8B Q4_K_M (f32 KV),
  130k-token prompt in chunks of 2048: KV peak 43.3 GB (38.7 stored, 0.4 growth, 4.3 scratch; the weights,
  10.1 GB, come on top), measured 43.1 GB above the weights.

A chunked call is atomic: if a chunk fails (an out-of-range token id, or an out-of-memory during a chunk's
evaluation), the cache keeps its state from before the call, and a retry gives the same logits as a fresh
run. In window mode each chunk first saves the still-visible ring rows it will overwrite, so a chunked call
onto a cache that already holds context keeps up to `W - 1` extra rows per layer until it returns; on the
CPU stream (which never writes in place) it keeps the whole stores it started from instead. A call
that runs as one chunk (every decode step, and every call in full mode without `--prefill-chunk`) is not
atomic: `forward` extends the cache while building the lazy graph and the caller's evaluation computes the
new rows. If that evaluation fails, evaluate again (the pending rows are recomputed) or discard the cache.
This holds for hybrid decode steps too: the linear layers never update their state in place, so a re-run
sees the old state. A hybrid's multi-token call that runs as one chunk is different: `forward` evaluates it
(with the new linear states, which the logits do not depend on), so it is atomic like a chunked call: on
an error nothing changed, and calling `forward` again is a clean retry.

**KV bytes per token** (K + V, all layers; one stored row per token and KV head):

| Model | layers x KV heads x head_dim | bf16 | q8 | 32k context, bf16 / q8 | 128k context, bf16 / q8 |
|---|---|---|---|---|---|
| Qwen3-VL-4B | 36 x 8 x 128 | 147,456 B (144 KiB) | 78,336 B (76.5 KiB) | 4.8 / 2.6 GB | 19.3 / 10.3 GB |
| Qwen3-VL-30B-A3B (MoE) | 48 x 4 x 128 | 98,304 B (96 KiB) | 52,224 B (51 KiB) | 3.2 / 1.7 GB | 12.9 / 6.8 GB |

A window of W tokens with S sinks caps this at `S + W + chunk` rows per layer whatever the context:
for the 4B model with W = 32768, S = 4, chunk 512, 4.9 GB (bf16) or 2.6 GB (q8).

Against llama.cpp on the same GGUF file (Qwen3-8B Q4_K_M, 8k to 128k with YaRN): memory and
`kv_estimate` accuracy, prefill, decode at depth, needle retrieval, perplexity and bit-exactness are in
[LONG_CONTEXT_BENCH.md](LONG_CONTEXT_BENCH.md) (`examples/long_context.rs`).

**Measured** (M3 Ultra, 4B model; full table, MoE numbers and method in
[roadmap-history-capabilities.md](roadmap-history-capabilities.md#long-context-v1-kv-cache--q8-quality-log); `examples/bench_long.rs`, `kv_quality.rs`):

| Context | full | q8 | window 32k + 4 sinks |
|---|---|---|---|
| 8k | 29.7 tok/s decode, 2.4 GB KV | 25.0 tok/s, 1.3 GB | 29.3 tok/s, 2.4 GB |
| 32k | 13.3 tok/s, 9.7 GB | 10.5 tok/s, 5.1 GB | 13.1 tok/s, 4.9 GB |
| 128k | 4.0 tok/s, 24.2 GB | 3.1 tok/s, 12.8 GB | 13.2 tok/s, 4.9 GB |

- **q8** halves KV memory but decodes 15-25% slower: decode attention here is bound by its
  sequential P·V chains, not by memory bandwidth, and dequantising lengthens each step. Quality
  against the bf16 cache: mean KL 4e-3 to 1.7e-2 nats per token, top-1 agreement about 97.8%,
  perplexity unchanged, but about 0.5% of positions change by more than 1 nat. Use it when memory is
  the limit. (`q4` is an experiment: perplexity 6.5 → 48.7.)
- **A window** keeps decode speed and memory constant however long the context; keys outside it are
  forgotten (window 1024 + 4 sinks: mean KL 0.15 nats, perplexity 6.48 → 7.14 on a 4k-token text).
- **Chunked prefill** bounds activation memory; it never changes the result. Full-mode prefill slows
  with the context, since each chunk attends to every cached key (Qwen3-8B Q4_K_M, chunks of 2048:
  280 tok/s to 32k, 100 tok/s to 128k; the 4B table above predates this and measured 40 tok/s at
  128k); window mode prefills the 4B at 128k at about 250 tok/s.

## Troubleshooting

- **"GGUF tensor ... is IQ2_XXS: supported quantised types are ..."**: the file uses a quantisation
  type rustmlx does not read yet. Re-quantise with a supported type, e.g. with `examples/quantize.rs`
  or `llama-quantize ... Q4_K_M`, or see [ROADMAP.md](ROADMAP.md#open-items-within-the-shipped-capabilities) for the remaining gaps.
- **The first run is slow, later runs are fast:** the first use of each fused-kernel pattern compiles
  it, and Metal caches compiled shaders on disk. The first run after an upgrade pays this again.
- **Output differs from llama.cpp:** compare with the same input ids. Use `--raw --add-special`
  against `llama-simple`, because some GGUF files ask for an EOS token to be appended. Remaining
  differences at near-tied logits come from llama.cpp's own arithmetic (half-precision matmul operands on Metal, int8 activations on its CPU backend; see [EVAL.md](EVAL.md)); our
  results are defined by [the contract](contract.md).
- **An unsupported RoPE scaling or architecture** is refused at load with a clear error, never run
  approximately. Model directories (`config.json`) support the `rope_type`s `default`, `linear`,
  `dynamic`, `llama3` (Llama 3.1-3.3) and `yarn` ([FP_CONTRACT_ROPE.md](FP_CONTRACT_ROPE.md)); Phi-3/4 LongRoPE checkpoints (`rope_factors_{long,short}.weight`) are refused fail-closed. Positions stop at 1.6 million (the range of the RoPE tables).
- **Mistral / Mixtral v0.1 and Phi-3 sliding window:** a Mistral, Mixtral or Phi-3 `config.json`
  whose `sliding_window` is non-null and smaller than `max_position_embeddings` (Mistral-7B v0.1:
  4096; Phi-3-mini-4k: 2047), or a `llama` (also `mistral3` / `ministral3`) or `phi3` GGUF file
  whose `{arch}.attention.sliding_window` is smaller than its `context_length` (the reference
  converter writes it for `phi3`, not for Mistral), loads
  and runs every layer windowed: position `p` sees keys `j` with `p - j < sliding_window`, in
  one-shot, chunked and cached decode, exact, flash and fast modes
  ([FP_CONTRACT_MIXTRAL_PHI4.md](FP_CONTRACT_MIXTRAL_PHI4.md) §1.1). The GGUF reference ignores
  this key (it runs `llama` and `phi3` with full attention), so its output differs past the window.
  The default cache still keeps every row (memory grows with the context, as on Gemma 4's window
  layers); `--kv-window N` with `N <= sliding_window` and no `--kv-sinks` bounds it. Refused, because
  they would show keys the window hides: a wider `--kv-window`, `--kv-sinks`, `--kv-quant` without a
  `--kv-window`, and `serve --context-shift`. Qwen GGUF files (`qwen2`, `qwen3`, `qwen2moe`,
  `qwen3moe`, `qwen35`, `qwen35moe`) ignore `attention.sliding_window` and run full attention: HF
  treats their `sliding_window` as inactive unless `use_sliding_window` is set, which GGUF does not
  record (the reference runs them with full attention too). An active window elsewhere (Qwen2/3
  `use_sliding_window: true`, `layer_types` with
  `sliding_attention`, a GGUF `sliding_window_pattern`, a GGUF window on `qwen4exp` or the MLA
  architectures) is still refused at load. `--kv-window` alone is a cache-side window you opt into
  on any model.

## Bidirectional embeddings: BERT & `nomic-bert` (`rustmlx::bert`)

Bidirectional encoder models (`bert` and `nomic-bert` / `nomic_bert`) load from Hugging Face / `sentence-transformers` directories (`config.json`, `tokenizer.json`, `model.safetensors`, optional `1_Pooling/config.json` and `2_Dense/` projection) or single/quantised GGUF files (`BertModel::from_gguf`), paired with `Tokenizer` (`WordPiece` in `tokenizer.json` or GGUF `tokenizer.ggml.model = "bert"` / `"wpm"` phantom-space `▁` metadata; [FP_CONTRACT_BERT.md](FP_CONTRACT_BERT.md)):

```rust
use rustmlx::{bert::{BertModel, Pooling}, gguf::Gguf, tokenizer::Tokenizer, Device};

let g = Gguf::open("nomic-embed-text-v1.5.Q8_0.gguf", Device::Gpu)?;
let tok = Tokenizer::from_gguf(&g)?;
let bert = BertModel::from_gguf(&g)?; // or BertModel::load("path/to/bert-dir", Device::Gpu)?
let ids = tok.encode("search_query: bit-exact Metal runtime", true)?;
let emb = bert.embed_truncated(&ids, Pooling::Mean, Some(256), true)?; // 256-D Matryoshka + L2 norm
```

The GELU follows the checkpoint: HF `bert` directories with `hidden_act: "gelu"` (or none) use the owned
`erf` GELU, `gelu_new` / `gelu_pytorch_tanh` / `gelu_fast` the `tanh` GELU, and **every GGUF `bert` file
uses the `tanh` GELU** (as llama.cpp does), so a GGUF conversion of an erf-GELU model differs slightly from
its safetensors original. `rustmlx serve` does not serve these encoders ([SERVE_REFERENCE.md](SERVE_REFERENCE.md)).

For C11 (`include/rustmlx.h`) and zero-dependency Python `ctypes` (`import rustmlx`) embedding and causal-decoder APIs, see [capi.md](capi.md).
