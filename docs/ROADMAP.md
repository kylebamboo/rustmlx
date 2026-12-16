# Roadmap

Target: a small Llama-style model running end to end on the GPU, bit-identical to the CPU
reference (T2), with zero external crates. M3 first.

Rules for every phase:
- No new primitive without a `reference` twin and a test that fails if the bits differ.
- Library APIs, training, and the test suite default to T2 (`ExecMode::Exact`); production inference CLIs default to T1 (`ExecMode::Fast`) with `--exact` / `--t2` routing to T2.
- Re-run `fpcheck --full` after every macOS/Xcode update before trusting results.
- Scope discipline: if a small Llama forward + decode doesn't need it, it waits.
- Engineering rules: see the README (enforced by workspace lints).

## Very important: from exact runtime to practical alternative

These four capabilities are what make rustmlx a practical choice for real users rather than an
interesting exact runtime. They take priority over everything below except work already in flight.
Each stays inside the existing contract: the reference defines the bits, kernels and fusion are
accepted only when the bit-exact gate passes, and any change of summation order is documented in
`docs/FP_CONTRACT.md` (as the batch-shared weight-gradient rule was).

| Capability | Done looks like | Status vs llama.cpp (M3 Ultra) |
|------------|-----------------|--------------------------------|
| **Quant compatibility** | Load GGUF & safetensors and dequantise with an exact, reference-checked formula (`GPU == CPU` 0-ULP); quantise & collect `imatrix` natively. | **Done:** 20 GGUF types (`F32`/`F16`/`BF16`, `Q8_0`, `Q6_K`..`Q2_K`, `Q5_1`..`Q4_0`, `IQ4_NL`/`XS`, `IQ3_S`/`XXS`, `IQ2_S`/`XS`/`XXS`), multi-shard GGUF, 4 tokenizer families, native `imatrix` + `llama-quantize`-identical export. |
| **Training (LoRA / QLoRA / DPO / Full)** | Frozen quantised or dense base + `f32` masters/adapters, `GPU == CPU` bit-exact gradients, PEFT/Unsloth interop. | **Done:** LoRA, QLoRA, LoRA+, DoRA/QDoRA, IA³, DPO/SimPO/ORPO, `modules_to_save`, MoE 3-D & 2-D PEFT expert LoRA, `lora-merge`, `full-train`, and zero-step Procrustes `steer`. |
| **Long context & serving** | Windowed/quantised/flash KV up to 128k+ and multi-slot HTTP serving with sub-second prefix reuse and structured outputs. | **Done:** `bf16`/`f16`/`f32`/`q8` KV, SWA + sinks, Flash attention, and `rustmlx serve` (OpenAI/Anthropic/Ollama, default-on pure-Rust Jinja2 `tokenizer.chat_template`, CoW `RadixPrefixCache` `0.37–0.68 s` warm 14k TTFT, JSON Schema/GBNF PDA, tools, embeddings/rerank). |
| **Raw decode & prefill speed** | Within ~1.5x of `llama.cpp` Metal on the same quantised model and ~14k context while preserving `0-ULP` `GPU == CPU`. | **Done (`≤ 1.27x` across all 3 flagship models at ~14k ctx, `temp = 0.3`):** Qwen4-35B-A3B `--mtp=3` `56.3–64.6 tok/s` (`38.7–40.6 tok/s` `--no-mtp`, `430–454 tok/s` prefill), Gemma 4 26B-A4B `51.8–86.7 tok/s` (`508–552 tok/s` prefill), Inkling 2 Mini `16.3–19.4 tok/s` (`3.8x` faster cold 10-K wall than `llama.cpp`). |

Order:
1. **Quant compatibility**: one format first. Unblocks real models.
2. **LoRA training path** on top of that quant format, while the model is still small.
   `QMatmul` already differentiates with respect to its input only (frozen weights).
3. **Long-context attention**: needed before claiming parity on large prompts. This builds on plan
   item E (paged attention) and D (KV quantisation, opt-in).
4. **Decode-speed polish** (kernels and scheduling): continuous, always measured against llama.cpp on
   the same machine, model and context. This includes the bit-safe kernel patterns: tiling and
   swizzling, double-buffered tiles, register blocking with scalar FMA, and occupancy-friendly
   threadgroup sizes. Reduction kernels keep their fixed tree.

Where we start (Qwen3-VL-4B 4-bit on an M3 Ultra): weights are MLX affine 4-bit safetensors only;
decode runs at about 50 tok/s at short context and 28-30 tok/s at 8k; prefill at about 114 tok/s
(20 tokens); training is shown on a small decoder (AdamW, bit-identical GPU/CPU), and LoRA on
`LlamaModel` is not started.

### GGUF (item 1, part 1: file, config, tokenizer, F32/F16/BF16 weights)

Done:
- `rustmlx::gguf`: GGUF v2/v3 reader (little-endian only; big-endian files are refused). Every
  metadata type including nested arrays, tensor infos, `general.alignment`, and data offsets.
  Every count and size is checked against the bytes left before anything is allocated, so
  malformed files give `Error::Format` and never a panic or a huge allocation. Tests cover
  truncation at every byte, 30k random corruptions, absurd counts, and depth bombs. Tensor
  data is mapped as for safetensors (shared `filemap`): zero-copy when aligned, otherwise
  one aligned copy. F32, F16 and BF16 tensors become arrays. Every other ggml type is
  available as raw blocks (`raw_bytes`, `raw_words`).
- Model config for `llama`, `qwen2` and `qwen3` (dims, heads, KV heads, head dim, RoPE base,
  eps, context length, tied embeddings). RoPE scaling keys and `rope_freqs.weight` are recorded.
  Loading refuses any scaling that is not the identity (`Unsupported`); Llama-3 frequency
  factors would need per-frequency tables in `reference::rope`. `Gguf::load_model` maps
  llama.cpp tensor names onto `LlamaModel` and refuses unknown tensors. Synthetic Qwen3
  (tied), Qwen2 (biases) and Llama checkpoints written as GGUF (F32, F16, BF16, F32 norms in
  an F16 file, alignments 1/32/64) give logits bit-identical to the same weights loaded
  from safetensors, on GPU and CPU.
- Q/K permutation: llama.cpp's converter permutes the Q/K rows (and biases) of `llama`
  checkpoints only (`LlamaModel.permute`, `undo_permute`), because llama.cpp runs `llama`
  with interleaved ("normal") RoPE. `qwen2`/`qwen3` use NeoX (split-half) RoPE and are not
  permuted (`Qwen2Model` does not inherit the permutation). The loader un-permutes `llama`
  Q/K, an exact row reordering, so every architecture runs our split-half RoPE. A test
  shows that skipping the un-permutation changes the logits.
- Tokenizer from GGUF metadata (`Tokenizer::from_gguf`): `gpt2` BPE with the `qwen2` or
  `llama-bpe` pre-tokenizer families, with llama.cpp's semantics (no NFC, its own Unicode
  tables measured from the binary, ASCII-only contraction folding, special tokens split
  longest first, control-token promotion by text, add_bos/add_eos). Anything else is refused.
  Identical to `llama-tokenize` on 1489 of 1489 cases each for the real Qwen3 GGUF and for
  two fixture vocabularies (multilingual, edge cases and fuzz;
  `scripts/gen_gguf_tokenizer_fixtures.py`).

- Quantised GGUF models (part 2): Q8_0 and Q4_K tensors load as `Linear::Gguf` layers. The
  kernels are pinned in FP_CONTRACT "GGUF quantisation", and their f32 dequantisation equals
  llama.cpp's on real tensors, bit for bit. A quantised embedding is gathered row-wise and
  dequantised to f32, and files with a quantised embedding use f32 activations, as llama.cpp
  does. `llama` Q/K rows are un-permuted in the raw bytes, which is exact. Test: synthetic
  Qwen3 and Llama models with Q8_0 weights give the same logits as their dequantised dense
  twins, on GPU and CPU; a mutant that skips the raw un-permutation is caught. Real file: the
  Qwen3-Embedding-0.6B Q8_0 GGUF runs end to end (`generate <file>.gguf`). With llama.cpp's
  input (`llama-simple` appends EOS because the file sets `add_eos_token`), the greedy
  continuation is identical to llama.cpp's for 20 tokens. Decode is about 90 tok/s with a
  warm shader cache, measured while another agent was using the GPU.
- Q6_K, so standard Q4_K_M files load (their `token_embd`, `attn_v` and some `ffn_down` are
  Q6_K): pinned and measured in FP_CONTRACT "GGUF quantisation" (0 of 163.7M weights differ
  from llama.cpp's dequantisation). The Qwen3-Embedding-0.6B Q4_K_M copy runs end to end at
  about 93 tok/s; greedy 20-token continuations equal `llama-simple`'s on 2 of 3 prompts, and
  on the third (a 0.006-logit near-tie) equal llama.cpp's on the F32 copy of the same weights.
  Decode matvec 4096x4096 (`bench_gguf`, median): Q6_K 93 us f32 / 102 us bf16, between
  Q4_K (80 / 88) and Q8_0 (99 / 104).
- Quantiser: dense F32/F16/BF16 GGUF **or Hugging Face safetensors directory** to Q8_0, Q4_K,
  Q6_K or the Q4_K_M mix, with or without an **imatrix** (`examples/quantize`,
  `reference::gguf_quant`, `rustmlx::{gguf_quantize, gguf_write, imatrix, hf_to_gguf}`;
  docs/quantize-guide.md). Pinned in FP_CONTRACT "GGUF quantisation (encoder)", researched in
  docs/QUANTIZE.md. Encoders: Q8_0, Q5_0, Q4_K, Q5_K, Q6_K, plain and imatrix-weighted, every
  fused site read from llama.cpp's machine code. Byte-identical to llama.cpp: Qwen3-Embedding-0.6B
  Q8_0 / Q6_K / Q4_K_M (and pure Q4_K) with and without an imatrix (GGUF or `.dat`); HF directory
  to F16/BF16/F32 GGUF against `convert_hf_to_gguf.py` (real Qwen3 weights; synthetic llama,
  qwen2, qwen3; the converter's name and model-card metadata included); directory to Q4_K_M with
  imatrix against convert + `llama-quantize --imatrix`; the 70B attn_v Q5_K rule and the Q4_K →
  Q5_0 fallback on synthetic 80-layer models. Extended mixes (`Q5_K_M`, `Q5_K_S`, `Q3_K_M`,
  `Q3_K_S`, `Q2_K`, `Q2_K_S`, `IQ4_NL`, `IQ4_XS`, `Q5_1`, `Q5_0`, `Q4_0`) and the native `rustmlx imatrix`
  collector (`examples/imatrix.rs`, incl. 3-D MoE experts) are also shipped.
  - **Deferred: offline encoder speed.** The CPU quantiser is 4–20x slower than `llama-quantize`;
    multi-threading blocks while keeping output byte-identical remains an optional polish item.

- The remaining common types (type mixing): Q5_K, Q3_K, Q2_K, the legacy Q4_0, Q4_1, Q5_0,
  Q5_1, and the table-based IQ4_NL and IQ4_XS, each pinned in FP_CONTRACT "GGUF quantisation"
  (formula in llama.cpp's op order, exactness per type) with the same planes/policy/kernels
  pattern. Every product is exact in f32; only the Q2_K/Q5_K subtract and Q4_1/Q5_1 add round.
  On `llama-quantize` copies of Qwen3-Embedding-0.6B (Q5_K_M, Q5_K_S, Q3_K_M, Q3_K_L, Q2_K,
  Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL, IQ4_XS), every quantised tensor equals llama.cpp's F32
  dequantisation bit for bit (0 differing of about 4.6G weights compared), and 43 of 44 greedy
  20-token continuations equal `llama-simple`'s; the other (Q2_K) equals llama.cpp's on the
  F32 copy of the same weights. A synthetic model using all 12 types equals its dequantised
  dense twin on GPU and CPU.

  | ggml type | status | planes (bpw; GGUF) | decode matvec 4096x4096, bf16 median (`bench_gguf`) |
  |---|---|---|---|
  | Q8_0 | supported | 8.5; 8.5 | 110 us |
  | Q6_K | supported | 6.625; 6.5625 | 110 us |
  | Q5_K | supported | 5.5; 5.5 | 113 us |
  | Q4_K | supported | 4.5; 4.5 | 94 us |
  | Q3_K | supported | 3.5; 3.4375 | 82 us |
  | Q2_K | supported | 2.625; 2.625 | 72 us |
  | Q5_0 | supported | 6.0; 5.5 | 97 us |
  | Q5_1 | supported | 6.0; 6.0 | 97 us |
  | Q4_1 | supported | 5.0; 5.0 | 86 us |
  | Q4_0 | supported | 4.5; 4.5 | 86 us |
  | IQ4_NL | supported | 4.5; 4.5 | 90 us |
  | IQ4_XS | supported | 4.25; 4.25 | 92 us |
  | IQ3_S | supported | 3.5; 3.4375 | — (D4-lattice 512-grid + 13-bit scales) |
  | IQ3_XXS | supported | 3.125; 3.0625 | — (D4-lattice 256-grid + `ksigns_iq2xs`) |
  | IQ2_S | supported | 2.625; 2.5625 | — (E8-lattice 1024-grid + 10-bit indices & 8-bit signs) |
  | IQ2_XS | supported | 2.375; 2.3125 | — (E8-lattice 512-grid + `ksigns_iq2xs`) |
  | IQ2_XXS | supported | 2.25; 2.0625 | — (E8-lattice 256-grid + `ksigns_iq2xs`) |
  | F32, F16, BF16 | supported (dense) | | MLX affine 4-bit 80 us, 8-bit 104 us |
  | IQ1_S, IQ1_M | `Unsupported` | | |
  | TQ1_0, TQ2_0, MXFP4, NVFP4 | `Unsupported` | | |
  | Q8_1, Q8_K | `Unsupported` (llama.cpp-internal activation types; not found in model files) | | |
  | I8, I16, I32, I64, F64 | `Unsupported` as weights | | |

  An unsupported tensor type fails `Gguf::load_model` with `Error::Unsupported` naming the
  tensor, its type and the supported list. Medians measured on a shared GPU (one run of 300
  interleaved repetitions); f32 activations were noisier (minima 65-101 us, same order).

Left (GGUF):
- Demand-driven niche weight types only: `IQ1_S`/`IQ1_M`, ternary `TQ1_0`/`TQ2_0`, and `MXFP4`/`NVFP4` (all currently fail closed with `Error::Unsupported`). Pre-tokenizers (`qwen2`/`qwen35`/`qwen4`, `llama3`/`llama4`, `inkling2`, `deepseek-r1-qwen`, `"llama"` & `"gemma4"` SPM-BPE, `"bert"`/`"wpm"` WordPiece) and `llama.cpp` PPL/KLD bounds ([EVAL.md](EVAL.md)) are done.

### LoRA / QLoRA (item 2)

Done (user guide: [lora.md](lora.md); arithmetic: FP_CONTRACT "LoRA"):
- `rustmlx::lora`: adapters on q/k/v/o (default r 8, alpha 16) and optionally gate/up/down, on
  frozen dense, MLX-quantised or GGUF base layers; stacked q/k/v and gate/up stay stacked, with
  adapters on the slices. `y = R(f32(base) − ((f32(x) Aᵀ) (−B)ᵀ)·s)`: the form makes B = 0 adapters
  leave every bit unchanged, -0 included (proof in the contract). Scale `f32(alpha / r)` or rsLoRA
  `f32(alpha / sqrt(r))` from f64; PEFT `rank_pattern` / `alpha_pattern` / `layers_to_transform`.
- Training: `LlamaModel::hidden_states` (no KV cache), masked next-token loss (fixed-tree sum over
  the targets / their count, only target rows reach the output head), `LoraTrainer` (AdamW over
  adapters only; each step reports the loss and `optim::grad_norm`), one fused, plan-cached `eval` per
  step. Save/load in PEFT's layout; PEFT and Unsloth adapters load, unsupported settings are refused.
- SwiGLU's gradient is now an explicit, overflow-safe derivative: differentiating its defining graph
  gave `0 · inf = NaN` for gates below about -88, which Qwen3-0.6B's last MLP produces.
- Tests (`tests/lora/`): B = 0 identity on six synthetic model kinds (dense f32/bf16, Qwen2 with
  biases, MLX 4-bit, GGUF Q8_0 and a Q4_K_M-like mix) on GPU and CPU; -0 kept by one adapted layer;
  adapter gradients equal a hand-written graph bit for bit and finite differences (T3); dA exactly +0
  at B = 0, dB nonzero, frozen quantised weights get no gradient; the loss equals a host oracle
  (`reference::reduce` + `ops::div`); 20-step fine-tunes of MLX 4-bit and GGUF Q8_0 models give
  identical losses, gradient norms and adapter bits on GPU, CPU and a rerun, with the loss falling
  and the norm bounded; save/load round trips; 30 malformed adapters refused. Mutants caught: the
  naive `base + s·(h Bᵀ)` (-0 test), the mean over all positions, a prompt position in the loss, a
  trainer that also updates a base weight (gradient-norm check and frozen-weights check), and a cut
  adapter VJP (zero gradient norm).
- Real model (ignored test `real_model_lora_training`, `RUSTMLX_GGUF`): Qwen3-Embedding-0.6B, three
  chat pairs (26-33 tokens), r 8 on q/k/v/o, lr 2e-3, M3 Ultra GPU. Q8_0: loss 7.73 → 0.62-0.74 over
  30 steps, about 240 ms per step, peak live buffers 2.2 GiB (the mapped file included). Q4_K_M copy:
  7.65 → 0.61-0.72 over 36 steps, about 245 ms per step, peak 1.8 GiB. The saved adapter has PEFT's
  names and shapes and reloads to the same logits. On the Q4_K_M copy, 3 steps of `lora_train` on the GPU and with `--cpu` (about 4 min per CPU step) write byte-identical adapter files, with identical losses and gradient norms.

- Batches and gradient accumulation (FP_CONTRACT "LoRA", padded batch / accumulation):
  `LlamaModel::hidden_states_batch` (right padding, unchanged causal mask), `lora::Batch`,
  `batch_loss` (one fixed-tree sum over all targets / their count), `LoraTrainer::step_batch`,
  `accumulate` / `apply` / `step_accum` (sum-of-NLL gradients added in order, one multiply by
  `1 / f32(n)`, norm of the accumulated gradient, one AdamW step); `lora_train --batch B --accum N`.
  Tests: each sequence's logits in a right-padded batch equal its own forward bit for bit (six model
  kinds, GPU and CPU, lengths 1-40); batch loss equals a host oracle from single forwards; an untargeted
  sequence or another pad id changes no loss or gradient bit; a batch of one equals `step` over 10 steps;
  10-step batched and accumulated runs identical on GPU, CPU and a rerun with the loss falling; the
  accumulated gradient equals a hand-built graph; failed steps leave no trace. Mutants caught: a pad as a
  target, left padding, reversed micro-batch order, per-micro-batch means, divide instead of multiply,
  a partial accumulation kept after a failure.
  Real model (ignored `real_model_batch_vs_single`, Qwen3-Embedding-0.6B Q8_0, 8 chat pairs of 26-34
  tokens, 6 epochs = 1494 tokens, lr 2e-3, M3 Ultra GPU): batch 1, 48 steps: 115-119 tokens/s, 250 ms
  per step, peak 2.2 GiB, loss 7.84 → 0.90; batch 4, 12 steps: 400 tokens/s, 319 ms per step, peak
  2.5 GiB, loss 7.84 → 0.67; batch 2 × accum 2, 12 steps: 240 tokens/s, 500 ms per step, peak 2.3 GiB,
  loss 7.84 → 0.64.

Completed extensions beyond v1 LoRA ([lora.md](lora.md)):
- Philox `lora_dropout`, **LoRA+** (`--loraplus-lr-ratio`), **DoRA / QDoRA** (`--dora`), **IA³** (`--ia3`), **DPO / SimPO / ORPO** (`rustmlx dpo-train`), **`modules_to_save`** (`--train-norms`, `--train-lm-head`), deterministic **`lora-merge`**, dense **`full-train`**, 128-row chunked cross-entropy, direct packed-weight `QMatmulT` / `GgufMatmulT` + single-dispatch bucketed `GatherMatmulDw` backward, PEFT/Unsloth + `*ForConditionalGeneration` interop, and hybrid (`Qwen3.5`, `Qwen4`, `Inkling 2`) training.

### Long context (item 3)

Status: KV cache modes done (plan D, plus a sliding window with sinks and chunked prefill). Semantics:
FP_CONTRACT "KV cache modes"; user guide: [inference.md](inference.md#long-context).

Done:
- `rustmlx::kvcache`: `KvCacheConfig { window, sinks, quant, prefill_chunk }`, `KvCache` (moved out of
  `nn`), `LlamaModel::new_cache_with`, `kv_estimate`, `generate_sampled_in`; `kvcache::estimate` and
  `check_memory` (weights + KV above 90% of the recommended working set is refused). `generate` gains
  `--kv-window`, `--kv-sinks`, `--kv-quant q8`, `--prefill-chunk`. Works for every model `LlamaModel`
  runs (dense, MoE, MLX safetensors, GGUF).
- **Window W with S sinks** (a different model): visible keys `{j < S} ∪ {p - j < W}`, keys keep their
  original RoPE positions (StreamingLLM re-positioning not done). Ring storage of `S + W + chunk` rows per
  layer, evicted rows reused; reads through the position map in logical order (no copies). Softmax tree
  slot = key position, so a window cache with S = 0 equals the full cache with the `AttnMask` window mask
  bit for bit (decode rows; tested). Decode: three-stage KV kernels; multi-row calls: gathered key range,
  dot products and P x V as matmuls, the per-row softmax kernel, and an exact fix of the only outputs the
  matmul's invisible +0 steps can change (zeros and NaNs).
- **Quantised KV** (a different model): per (token, KV head) row, MLX affine 8-bit in groups of 64 (32
  allowed), `quant::quantize`'s formula on the GPU, packed with the parameters in one u32 row (136 bytes
  instead of 256 for head_dim 128 bf16); attention defined over the dequantised cache. 4-bit runs (tests
  cover it) but is an experiment, not a supported mode.
- **Chunked prefill**: `forward` splits calls longer than the mode's chunk and evaluates the cache between
  chunks. Window and quantised-window modes: chunked == one call, exactly. Full modes: exact up to the sign
  of an FTZ-produced zero output (a one-shot row takes trailing masked steps); identical in every test.
- Full-mode growth: doubling up to 32768 rows, then +32768 (a doubled 128k cache reserved 256k rows).
- Tests (`tests/kvcache.rs`, 13): quantise/dequantise == reference == `quant::quantize`; KV attention ==
  an independent visible-set oracle (full masked softmax over 0..=p) in every layout, dtype and storage, at
  p = S, W, S + W, the ring end and 7 wraps, +-1; split dispatches; window == full + mask; quantised ==
  attention over the dequantised copy; multi-row schedule == per-row (with forced -0 and 0 x inf cases);
  models: 8 modes x {bf16, 4-bit weights} GPU == CPU == chunks of 1, 2, 3, 7, 16; window >= length ==
  full; 700-token decode through 50+ ring wraps GPU == CPU; MoE in window mode; live bytes and buffers
  constant over 10,200 window-mode decode steps (bf16 and q8); config errors and estimates; RoPE tables
  at positions to 1M within 1 ULP of f64 libm and split-invariant.
- Mutations caught: window off-by-one (`p - W` for `p + 1 - W`), sinks omitted, ring read in physical
  order (runs swapped), round-half-up instead of rint in the quantiser, a ring without the chunk margin
  (chunked != one call), tree slot = compact index instead of position, a dropped `i0` in split
  dispatches, the zero fix and the NaN fix of the multi-row schedule.

*(Initial pre-Flash `bench_long` 8k–128k timings and `q8` vs `bf16` KV quality tables moved to [roadmap-history.md](roadmap-history.md#long-context-v1-kv-cache--q8-quality-log); `q8` halves KV RAM at `KL_mean = 4.1e-3..1.66e-2` nats while `q4` remains experimental.)*

Open issues:
- Decode attention speed (above). Q8 does not pay for itself in speed here.
- Window-mode multi-row memory grows with W x chunk; a smaller chunk bounds it.
- Compaction (defrag): not needed; capacity shrink planned in [COMPACTION.md](COMPACTION.md).
- Full-mode prefill attention at very long contexts is quadratic (existing prefill schedule).
- **Paged attention for multi-sequence serving (plan E):** multi-slot serving with Copy-on-Write
  Radix prefix KV reuse (`RadixPrefixCache`) and lossless Prompt-Lookup verification is now live in
  `rustmlx serve`; general block-table paged KV pools remain a later option.
- **The `qwen4exp` architecture: done** ([FP_CONTRACT_QWEN4.md](FP_CONTRACT_QWEN4.md): 4-stream
  hyper-connections, QSA lightning-indexer sparse attention, sliced `mmap` N-gram PLE, and QLoRA).

## Mixture of experts (v1: frozen experts; done)

Semantics are pinned in docs/FP_CONTRACT.md "Mixture of experts". API (`rustmlx::moe`):
`Array::try_top_k(k)` (U32 indices, ascending), `Array::try_gather_matmul(idx, w)` and
`try_gather_qmatmul(idx, wq, scales, biases, group, bits)` over packed experts [E, N, K],
`moe::route(logits, k, norm, dt) -> (idx, w)`, `moe::combine(w, y)`, `moe::sigmoid`, and the layer
`SparseMoe` (`router: Linear`, `gate/up/down: Experts`, `top_k`, `norm_topk_prob`,
`shared: Option<SharedExpert>`, `forward`, `forward_traced`). `Config.moe: Option<MoeConfig>`
(`num_experts`, `num_experts_per_tok`, `moe_intermediate_size`, `norm_topk_prob`,
`decoder_sparse_step`, `mlp_only_layers`); `Block.mlp` is now `FeedForward::{Dense(Mlp), Moe(Box<SparseMoe>)}`.
Checkpoints: `mlx-lm` / `mlx-vlm` packed `mlp.switch_mlp.{gate,up,down}_proj`, Hugging Face per-expert
2-D (`mlp.experts.{0..E}.*` and Mixtral `block_sparse_moe.experts.{0..E}.w{1,3,2}`), and `transformers`
v5 fused 3-D (`experts.gate_up_proj`), plus GGUF stacked `_exps` and legacy split-expert tensors.

Kernels (`moe.metal`): `moe_topk` (one threadgroup per row: rank by counting, no sort);
`gather_qmatvec` (decode: qmatvec's producer/consumer schedule per (token, slot), reading only
that row's expert; `qmatvec` now shares the row body); `moe_bucket` (deterministic counting sort
of rows by expert, one threadgroup, no atomics) + `gather_qmatmul` / `gather_qmatmul_small` /
`gather_matmul` (prefill: the tiled matmul core per (expert, row block), with a row-gathering A
loader and an indirect epilogue). A dispatch binds 8 fixed slots whatever E.

Measured on M3 Ultra (mlx-community/Qwen3-VL-30B-A3B-Instruct-4bit text decoder: 48 layers,
128 experts, top-8, moe_intermediate 768, 4-bit group 64):
- Greedy "What is the capital of France? Answer in one sentence." -> "The capital of France is
  Paris."; GPU == CPU logits, bit for bit, on a fixed 32-token input through the whole decoder
  (CPU stream 347 s; `tests/moe_real.rs`, `RUSTMLX_MOE_DIR`). With both a GPU and a CPU model
  loaded, that test peaks at 39.5 GB (each model holds its own aligned copy of the weights).
- Decode 41.1 tok/s (median of 50 steps after a 20-token prompt; 24.3 ms/token). A one-token
  forward is 23 ms of GPU time: dense qmatvec (attention, head) 7.9 ms, gathered matvec 7.4 ms,
  the rest small ops; both matvecs are chain-latency bound, far from bandwidth.
- Prefill 665 tok/s at 512 tokens, 740 tok/s at 2048 (wall medians of 3, interleaved). At 512,
  73% of GPU time is the gathered qmatmul (556 ms for 144 nodes). With 128 experts, 4096 rows
  average 32 per expert, so 64-row tiles were half empty: 32-row tiles (when an expert averages
  <= 48 rows) took it from 624 to 556 ms, same bits.
- Memory: peak footprint 19.85 GB for prefill (512 and 2048) at the default 4 GiB pool cap, 3 GiB
  and 16 GiB alike, with identical timings: the cap does not thrash. Weights are 18.2 GB resident:
  the MLX shards have unpadded headers, so each is copied once into aligned memory at load (33 s).
  Attention-norm training (below) peaks at 20.8 GB.
- Training: 5 AdamW steps on the 96 q/k RMSNorm weights (every projection is 4-bit and frozen),
  one short sentence, through all 48 MoE layers: loss 2.516 -> 2.323 -> 2.192 -> 2.049 -> 1.871,
  gradient norm 0.717, 0.608, 0.583, 0.606, 0.718; about 1.0 s per step.

*(Historical v1 MoE LoRA merge notes & resolved v1 issues moved to [roadmap-history.md](roadmap-history.md#mixture-of-experts-v1-merge--historical-open-issue-log); full MoE guide & expert LoRA/QLoRA in [moe.md](moe.md).)*

## Wave 2: IQ3 quants, Mixtral & Phi-4, BERT / WordPiece, and C11 / Python bindings (done)

- **`IQ3_XXS` & `IQ3_S` GGUF quant decoders** ([fp-contract/quant.md](fp-contract/quant.md), `reference::gguf::iq3`, `gguf_iq3.metal`):
  pinned `IQ3XXS_GRID[256]` and `IQ3S_GRID[512]` D4-lattice codebooks and parity-derived `ksigns_iq2xs` sign masks, repacked to 32-bit word planes (`pad = 2`) with all 36 dense + MoE Metal pipelines per format. Verified 0-ULP bit-identical to `llama.cpp`'s `dequantize_row_iq3_xxs` / `dequantize_row_iq3_s` (`libggml-base.dylib`) and across `GPU == CPU` inference + QLoRA training.
- **Mixtral & Phi-4 model loaders** ([FP_CONTRACT_MIXTRAL_PHI4.md](FP_CONTRACT_MIXTRAL_PHI4.md), `nn/mixtral_phi.rs`, `gguf/{model,moe}.rs`, `tests/mixtral_phi4.rs`):
  - **Mixtral (`MixtralForCausalLM` / `llama` MoE):** SafeTensors HF per-expert `block_sparse_moe.experts.{0..E}.w{1,3,2}` (dense & MLX 4/8-bit), `switch_mlp`, and HF v5 `experts.gate_up_proj`; GGUF `llama` stacked `ffn_{gate,up,down}_exps.weight` and legacy split `blk.{i}.ffn_{gate,up,down}.{0..E}.weight` (with `llama.feed_forward_length` direct per-expert width and `norm_topk_prob = true`).
  - **Phi-4 (`Phi3ForCausalLM` / `phi3`):** SafeTensors fused `self_attn.qkv_proj` (`[Q + 2·KV, D]`) and `mlp.gate_up_proj` (`[2·I, D]`), plus GGUF `general.architecture = "phi3"` (`blk.{i}.attn_qkv` unpermuted NeoX RoPE, `blk.{i}.ffn_up` split into gate + up; LongRoPE `rope_factors_{long,short}.weight` refused fail-closed).
- **BERT & `nomic-bert` bidirectional encoders + WordPiece tokenizer** ([FP_CONTRACT_BERT.md](FP_CONTRACT_BERT.md), `rustmlx::bert`, `tokenizer/wordpiece.rs`, `tests/bert.rs`):
  - **WordPiece:** HF `tokenizer.json` (`"WordPiece"` + `BertNormalizer` NFC/NFD-strip-accents/lowercase/clean-text/CJK + `BertPreTokenizer` + `BertProcessing`) and GGUF `LLAMA_VOCAB_TYPE_WPM` (`"bert"` / `"wpm"` `▁` phantom-space prefixing).
  - **Encoders:** classic `bert` (learned position + token-type embeddings, owned 2-region Chebyshev + A&S 7.1.26 `erf_f32`/`gelu_erf_f32` `<= 3` ULP) and `nomic-bert` (NeoX RoPE + SwiGLU `fc11`/`fc12` + post-LayerNorm) from SafeTensors (incl. `sentence-transformers` `1_Pooling` / `2_Dense`) and GGUF; `Pooling::{Mean, Cls, Last}`, Matryoshka truncation, L2 norm, and right-padded `forward_batch` (`GPU == CPU` 0-ULP).
- **Zero-dependency C11 ABI & Python `ctypes` bindings** ([capi.md](capi.md), `crates/capi`):
  `librustmlx_capi` (`cdylib` + `staticlib`), C11/C++17 header `crates/capi/include/rustmlx.h`, and pure-stdlib Python `ctypes` package `crates/capi/python/rustmlx` with generation-safe opaque `u64` handle registries, `catch_unwind` at every `extern "C"` boundary, thread-local `rx_last_error()`, and `cc -std=c11 -Wall -Wextra -Werror` + Python 3 end-to-end 0-ULP parity tests.

## Wave 3–4: New architectures, steering, multi-slot HTTP serving & ≤1.4x kernel sprint (done)

- **Architectures (`GPU == CPU` 0-ULP inference + LoRA/QLoRA/DoRA/IA³/DPO):**
  - **Qwen4 (`qwen4exp`)** ([FP_CONTRACT_QWEN4.md](FP_CONTRACT_QWEN4.md)): 4-stream low-rank Hyper-Connections (single-dispatch fused `HcMixer`), QSA lightning-indexer sparse attention (4-pass radix `qsa_select_small`, `qsa_scores_k32`, `qsa_pv_g8`, zero-copy fused `qk_proj`), demand-paged `mmap` 160M-row N-gram PLE with gated background page-cache warmup, and **`blk.40` NextN/MTP** (`K=3`, `M=4`) `0-ULP` lossless speculative verification.
  - **Gemma 4 (`gemma4`)**: heterogeneous 5:1 SWA / global `k_eq_v` GeGLU (dense & parallel MoE), per-layer scaling, and `gemma4` SPM-BPE.
  - **Inkling 2 (`inkling2_loop`)** ([FP_CONTRACT_INKLING2.md](FP_CONTRACT_INKLING2.md)): looped 24L → 48-slot decoder, fused `Prim::RelSinkAttention` (`rel_sink_scores_k32`), causal shortconv, and SiTU MoE.
  - **Llama 4 (`llama4`)** ([FP_CONTRACT_LLAMA4.md](FP_CONTRACT_LLAMA4.md)) & **Muse-Glimmer (`muse-glimmer`)** ([FP_CONTRACT_MUSE_GLIMMER.md](FP_CONTRACT_MUSE_GLIMMER.md)): iRoPE + temperature-scaled NoPE + sigmoid pre-FFN MoE; 4-norm sandwich + `attn_gate` + logit softcapping.
- **Multi-slot serving, structured generation & steering:**
  - `rustmlx serve`: zero-crate OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/rerank`), Anthropic (`/v1/messages`), and Ollama (`/api/*`) server with cross-slot CoW `RadixPrefixCache`, lazy-activated JSON Schema & GBNF Grammar PDA ([FP_CONTRACT_GRAMMAR_MASK.md](FP_CONTRACT_GRAMMAR_MASK.md): unified-memory zero-CB masking, 64-entry SHA-256 `GrammarCache`, forced-token batched fast-forward), 3-family native tool calling, O(1) incremental UTF-8 stream detokenization, `llama.cpp`-order extended Philox sampler chain ([FP_CONTRACT_SAMPLING_EXT.md](FP_CONTRACT_SAMPLING_EXT.md)) with GPU basic fast-path & `GUMBEL_MAX_UPPER` `0-ULP` pruning (`45.4 ms -> 0.28 ms`), and Prompt-Lookup + Qwen4 MTP speculation.
  - `rustmlx steer`: frozen orthogonal Procrustes residual-stream steering (`identity`, `cross-layer`, `cross-model`; [STEER_RESULTS.md](STEER_RESULTS.md)).
  - **Build & CI velocity:** per-domain 8-way sharded `MTLBinaryArchive` (`kern.osversion` + GPU + source key, `FailOnBinaryArchiveMiss`, debounced reopen-flush + `atexit` flush) and multi-core `policy::run_tests` (`make check` across 94 binaries in ~2m).

## Wave 5: T1 QMV split, native MLA (`DeepSeek2` / `GLM-4.7-Flash` / `GLM-5.3`), speculative decoding & shader lint (done)

- **T1 QMV register split, all 17 GGUF formats & native `float4(vec)` loads (`msl/fast/`):**
  - Extended T1 fused `gguf_mm_t1.metal` + `gguf_qmv_t1.metal` to all **17** GGUF formats (adding `IQ2_XXS/XS/S` and `IQ3_XXS/S`), split `t1_gguf_qmv` into dedicated low-register `m1`/`m4`/`m7` kernels + `t1_gguf_qmv_act` (cutting Qwen4 `tq=4` MTP verify QMV `18.54 ms -> 8.80 ms`, `-49.5%`, `3.08x -> 1.49x` scaling), and vectorized `vec<T, 4>` + native `float4(vec)` decode loads across `mla_attn_t1`, `gguf_qmv_t1`, `moe_qmv_t1`, `moe_mm_t1`, and `flash_decode_t1` (with `shader_lint.rs` enforcing native vector casts, clamped `fast::tanh`, and zero raw `metal::*` / `volatile` in `make check`).
- **Unified speculative decoding (`spec.rs`, `generate --draft-model --draft-k`, `tests/speculative.rs`):**
  - Generic draft-model + target-verify loop with rollback and exact residual sampling; 100% greedy parity verified on real Qwen3-8B self-speculation.
- **Native MLA (`DeepSeek-V2/V3/R1`, `Kimi K2`, `GLM-4.7-Flash 30B-A3B`) & GLM-5.3 primitives (`mla.rs`, `deepseek2.rs`, `glm5.rs`, `mla_attn_t1.metal`, `mla_prefill_t1.metal`):**
  - Absorbed `W_uk`/`W_uv` latent attention over a single-head compressed KV cache (`KvCache::mla_kv` with CoW-safe in-place `WriteSlice` donation), V3 sigmoid grouped top-k MoE routing, T2 `0-ULP` `Prim::MlaAttention`, T1 Q-tiled `simdgroup_matrix` FlashMLA prefill (`t1_attn_mla_prefill`, 30 KiB SRAM, zero `P_scores` scratch), and single-pass `vec4` Split-K decode (`t1_attn_mla_splitk`).
  - Verified on real 47-layer **GLM-4.7-Flash 30B-A3B** (`UD-Q4_K_XL`, `glm4` BPE pre-tokenizer, `key_length_mla`/`value_length_mla`): `320 tok/s` (`6.40 s`) `2k` BF16 prefill, **`45.6 tok/s`** `2k` decode (`3.06×` over `--exact` `14.9 tok/s`, `t1_mla_attn` `2.88 ms`), `25.5 tok/s` `10k` decode, 100% 64-tok parity across `F32`/`BF16`/`F16` KV and `--exact`.
  - Shipped `0-ULP` GPU == CPU GLM-5.3 primitives (`tests/glm5_components.rs`): KDA channel-wise diagonal decay (`gdr_kda_f32`), mHC Sinkhorn-Knopp doubly-stochastic residual mixer, and causal DSA top-k indexer + `DsaIndexShareCache` + sparse latent attention.

## What remains (prioritised)

1. **True `B > 1` continuous batching, block-table paged KV pool (Plan E), & `kqueue` HTTP ingress:**
   - Replace thread-per-connection sockets in `rustmlx::serve` with a zero-dependency `kqueue` event loop + non-blocking admission tokenization, while keeping `kernels`/`eval`/`reference` synchronous.
   - Add ragged multi-slot batched decode (`B > 1` sharing one weight read per step) over a refcounted block-table `KvPool` (`[blocks, Hkv, 256, D]`), preserving `0-ULP` single-sequence equivalence.
2. **Incremental single-sequence kernel polish (demand-driven):**
   - Long-context (`10k+`) MLA decode & prefill tuning (software-pipelined K double-buffering, `W_uk`/`W_uv` + FP16 `attn_q_b` dense-mm slice, `half4` SRAM staging in prefill attention if profiles justify it).
   - End-to-end `glm_moe_dsa` GGUF loader wiring once a real `GLM-5.3` / `GLM-5.3-Flash` GGUF checkpoint with `blk.N.indexer_*` / KDA / mHC tensors is published.
3. **Hardware FP baselines on M1, M2, and M5 (`Portability` below):**
   - `Apple M3 Ultra` and `Apple M4 Pro` baselines are committed (`0` mismatches). Collect and commit `scripts/fp-baseline.sh --tests` records on M1 (Apple7), M2 (Apple8), and M5 (Apple10); `GpuCaps::metal4_tensor` is plumbed for future M5 Metal-4 tensor ops.
4. **Demand-driven extensions (parked):**
   - **Vision towers (VLM)** for Qwen3/3.5-VL, Gemma 4, and Llama 4 multimodal inputs.
   - **Niche GGUF quants & offline quantiser threading:** `IQ1_S`/`IQ1_M`, `TQ1_0`/`TQ2_0`, `MXFP4`/`NVFP4` decoders, `IQ2`/`IQ3` encoders, and multi-threaded byte-identical CPU `rustmlx quantize`.

## Hybrid linear attention (Qwen3.5; v1 done)

Qwen3.5 decoders (Gated DeltaNet + gated attention) run bit-exactly on both streams, states in the KV
cache. Tests, real-model results and open issues: [LINEAR_ATTENTION.md](LINEAR_ATTENTION.md), "Status and
results". Dense bf16 decode: 9B 26.6 tok/s with the matvec schedule (llama.cpp 42). Rule: the recurrence is the only
schedule; a faster prefill needs a proof of identical bits (FP_CONTRACT_LINEAR_ATTENTION.md).


## Completed phases & performance logs

Completed milestone logs and A/B kernel measurements were moved to dedicated single-read files:

- **[roadmap-history.md](roadmap-history.md)** — Completed Phases 0–6 (core primitives, owned RoPE, deterministic attention & MLX quantised matmul, zero-copy safetensors & BPE tokenizer, compile/fusion + autodiff, pool eviction, and zero-copy CPU view design notes).
- **[PERFORMANCE.md](PERFORMANCE.md)** — Full M3 Ultra benchmark logs and T2-safe kernel rounds.

### Decode speed (pulled ahead of Phase 5)
Moved to [PERFORMANCE.md](PERFORMANCE.md#decode-speed-pulled-ahead-of-phase-5).

### Prefill speed
Moved to [PERFORMANCE.md](PERFORMANCE.md#prefill-speed).

### Phase 6: performance (ongoing)
Pool sizing, recency eviction, and type-fenced zero-copy CPU views: see [roadmap-history.md](roadmap-history.md#phase-6-performance-ongoing).

### Performance analysis (T2-safe optimisations, first llama.cpp baseline)
Moved to [PERFORMANCE.md](PERFORMANCE.md#performance-analysis-t2-safe-optimisations-first-llamacpp-baseline) (includes the split-K round, Flash attention opt-in sweeps, and dense matrix-vector round).

## Portability: M1 to M5
Every measured FP fact (flush-to-zero with tininess before rounding, correctly rounded
`sqrt`/`rsqrt`, the conversion behaviour) is a property of the hardware, established and verified
with zero mismatches on **Apple M3 Ultra** (`macOS 27.2.1`) and **Apple M4 Pro** (`macOS 27.0.1`,
`docs/fp-baselines/Apple-M4-Pro__macos-27.0.1-26A434.txt`). Claim support only for chips that have
a committed baseline.
- Run `fpcheck --full` (or `scripts/fp-baseline.sh [--tests]`) on one machine per remaining family:
  M1/M2 (Apple7/8) and M5 (Apple10). Commit the `docs/fp-baselines/*.txt` it writes.
- If a chip diverges, `reference::ops` stays the single source of truth and that chip's
  kernels emulate it, as the before-rounding flush already is. The contract is never forked
  per chip.
- **Dual-Mode Execution (`ExecMode::Fast` T1 default on inference CLIs vs `--exact` / `--t2` T2 bit-exact, shipped):**
  Hardware `simdgroup_matrix` 8×8 dense (`dense_matmul_t1.metal`), 12-format fused GGUF (`gguf_mm_t1.metal`),
  batched MoE (`moe_mm_t1.metal`, incl. hybrid `len < 4` streaming for `M = 4` MTP verify), Flash Attention
  prefill (`flash_attn_t1.metal`, `D in {64, 128, 256, 512}`), split-K decode P·V (`decode_pv_splitk_t1.metal`),
  Qwen4 QSA prefill (`qsa_attn_t1.metal`), and Inkling 2 `RelSink` prefill (`rel_sink_attn_t1.metal`) live in
  isolated `crates/kernels/src/msl/fast/` domains (`|v3.2-fast-t1-s8|` archives, enforced by `t1_t2_msl_isolation`).
  Combined with T2 `0-ULP` `T_q = 1` GatedDeltaNet fusion (`gdn_decode.metal`), `Projections::Grouped`,
  `HcMixer` fusion, `GatherGgufGeglu`, and resident 128k score scratch, all 3 flagship models reach **100%
  `simdgroup_matrix` prefill coverage** on M3 Ultra (`1.32×–1.48×` GPU prefill speedup; Gemma 4 26B-A4B
  `784.9 tok/s` 2k prefill / `71.7 tok/s` ctx=20 / `62.6 tok/s` ctx=1k decode; Qwen4-35B-A3B `896 tok/s` 2k
  GPU prefill / `51.7 tok/s` ctx=20 / `44.9 tok/s` ctx=2.5k raw `T=1` decode; Inkling 2 Mini `1.37×` prefill);
  `--exact`/`--t2`, library APIs, training, and all T2 tests stay `0-ULP` bit-exact.
- **Kernels (T2 exact path):** plain MSL, safe math, `contract(off)`, register-resident schedules,
  no `simdgroup_matrix`, Metal 4 or TensorOps. Pipelines verify SIMD width 32 and at least 256 threads
  (128 for isolated T1 fast domains) at creation, and refuse otherwise.
- Family detection (`supportsFamily`) only if a measurably faster variant appears for a
  family. It may change scheduling constants, never arithmetic order. Metal 4 / TensorOps,
  if ever, is a separately contracted path.
- GitHub's macOS arm64 runners are VMs without Metal access, so CI cannot collect baselines.

## Native MLA (Multi-head Latent Attention) — done

Shipped in Wave 5 (`deepseek2`, `kimi_k2`, `glm4_moe_lite`, `glm_moe_dsa`; see `Wave 5` above). Absorbed `W_uk`/`W_uv` attention operates directly on the compressed single-head latent KV cache (`[B, 1, cap, d_c + d_r]`, 576 scalars/tok/layer vs 2048 for GQA-8 or 32768 for MHA-128), with `0-ULP` `GPU == CPU` under `--exact` (`Prim::MlaAttention`) and T1 `simdgroup_matrix` FlashMLA prefill + single-pass `vec4` Split-K decode under `ExecMode::Fast`.

## Later / optional: parallelism

None of this needs async runtimes (no Tokio) or external crates.

- **CPU reference speed for large models:** parallelise across the output rows of matmul
  and attention, keeping each row's operation order fixed. A tiny hand-rolled thread pool,
  or `std::thread::scope`, is enough. This does not affect the T2 contract.
- **Host-side overlap (very late):** double-buffering or multiple command queues, so the
  CPU prepares the next batch while the GPU runs.
- **Python/C bindings (done in `crates/capi`; [capi.md](capi.md)):** synchronous C11 ABI and
  zero-dep Python `ctypes` bindings are shipped; async wrappers, if wanted, sit outside the core library.

## Much later: multi-machine tensor parallelism

Multi-machine sharded inference notes (`std::net` deterministic fixed-tree all-reduce preserving T2) are archived in [roadmap-history.md](roadmap-history.md#much-later-tensor-parallelism).
