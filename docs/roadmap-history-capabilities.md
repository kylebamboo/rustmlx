# Roadmap History: the four capabilities (GGUF, LoRA, long context, MoE)

Completed work on items 1–3 of the "practical alternative" list and on mixture of experts, moved
verbatim from [ROADMAP.md](ROADMAP.md). Index of all history parts: [roadmap-history.md](roadmap-history.md).
Open sub-items of these items stay in [ROADMAP.md](ROADMAP.md#open-items-within-the-shipped-capabilities).

## GGUF (item 1): file, config, tokenizer, quantised types, quantiser

Part 1: file, config, tokenizer, F32/F16/BF16 weights.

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
  - **Encoder threading: done.** `--threads N` (`QuantizeOptions::threads`, default all cores) splits
    whole rows between workers; output bytes do not depend on the count. The per-row encoder is still
    the scalar reference, 4–20x slower than `llama-quantize` (quantize-guide.md); speeding it up is
    optional polish. Also shipped: `Q4_K_S`, `Q3_K_L`, `MXFP4_MOE` (3-D experts to MXFP4) and
    per-tensor overrides (`--tensor-type`, `--leave-output-tensor`; [QUANTIZE.md](QUANTIZE.md)).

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
  | IQ1_S, IQ1_M, TQ1_0, TQ2_0 | supported (T2 kernels `gguf_iq1.metal`; `ExecMode::Fast` falls back to them) | 2.0625; IQ1_S 1.5625, IQ1_M 1.75, TQ1_0 1.6875, TQ2_0 2.0625 | — |
  | MXFP4 | supported (T2 `gguf_fp4.metal` + T1 fused GEMM/QMV/MoE) | 4.5; 4.25 | — |
  | NVFP4, Q1_0, Q2_0, PTQ1_0 | supported (T2 `gguf_fp4.metal`, `gguf_iq1.metal` + T1 fused GEMM/QMV/MoE; NVFP4 tensor scale folded at load) | NVFP4 4.5 (6 in memory: f32 scales); Q1_0 1.125 (2.125 in memory: 2-bit codes), Q2_0 2.25, PTQ1_0 1.75 (2.125 in memory) | — |
  | Q8_1, Q8_K | `Unsupported` (llama.cpp-internal activation types; not found in model files) | | |
  | I8, I16, I32, I64, F64 | `Unsupported` as weights | | |

  An unsupported tensor type fails `Gguf::load_model` with `Error::Unsupported` naming the
  tensor, its type and the supported list. Medians measured on a shared GPU (one run of 300
  interleaved repetitions); f32 activations were noisier (minima 65-101 us, same order).


The remaining gaps are listed in [ROADMAP.md](ROADMAP.md#open-items-within-the-shipped-capabilities).

## LoRA / QLoRA (item 2)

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

## Long context (item 3)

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

- **The `qwen4exp` architecture: done** ([FP_CONTRACT_QWEN4.md](FP_CONTRACT_QWEN4.md): 4-stream
  hyper-connections, QSA lightning-indexer sparse attention, sliced `mmap` N-gram PLE, and QLoRA).

Open issues: [ROADMAP.md](ROADMAP.md#open-items-within-the-shipped-capabilities).

### Long-context v1 KV-cache & q8 quality log

*(Moved from [ROADMAP.md](ROADMAP.md); pre-Flash `bench_long` M3 Ultra measurements across 8k–128k contexts and `kv_quality` `q8` vs `bf16` evaluation.)*

| Model, context | Mode | Prefill | Decode | Attention / token | KV reserved | Peak live |
|---|---|---|---|---|---|---|
| 4B, 8k | full | 758 tok/s (10.8 s) | 29.7 tok/s | 14.7 ms | 2.42 GB | 7.1 GB |
| 4B, 8k | q8 | 767 tok/s | 25.0 tok/s | 19.9 ms | 1.28 GB | 5.9 GB |
| 4B, 8k | window 32k + 4 sinks | 708 tok/s | 29.3 tok/s | 15.5 ms | 2.42 GB | 7.1 GB |
| 4B, 32k | full | 327 tok/s (100 s) | 13.3 tok/s | 55.3 ms | 9.66 GB | 14.3 GB |
| 4B, 32k | q8 | 320 tok/s | 10.5 tok/s | 74.9 ms | 5.13 GB | 9.8 GB |
| 4B, 32k | window 32k + 4 sinks | 377 tok/s | 13.1 tok/s | 57.1 ms | 4.91 GB | 11.6 GB |
| 4B, 32k | window 8k + 4 sinks | 590 tok/s | 29.1 tok/s | 15.7 ms | 1.28 GB | 6.5 GB |
| 4B, 128k | window 32k + 4 sinks | 249 tok/s (527 s) | 13.2 tok/s | 57.0 ms | 4.91 GB | 11.8 GB |
| 4B, 128k | q8 | 40 tok/s (3237 s) | 3.1 tok/s | 304 ms | 12.8 GB | 17.6 GB |
| 4B, 128k | full | 41 tok/s (3191 s) | 4.0 tok/s | 227 ms | 24.2 GB | 29.2 GB |
| 30B-A3B MoE, 32k | full | 241 tok/s (136 s) | 10.4 tok/s | 72.9 ms | 6.44 GB | 25.3 GB |
| 30B-A3B MoE, 32k | q8 | 249 tok/s | 8.1 tok/s | 99.4 ms | 3.42 GB | 22.2 GB |

- **Findings:** Decode exact attention P·V is sequential-chain latency-bound (`1.60 ms` dense vs `2.06 ms` `q8` at 32k, `47%` KV RAM reduction); raising 128k prefill passes to `>= 256` query rows lifted Qwen3-8B `Q4_K_M` 128k prefill `25 -> 100 tok/s`; `u32` KV indexing holds up to 4M rows and RoPE tables up to `|pos| = 1.6e6`.
- **Quality gate (`kv_quality`, 4B model, 4096 tokens):**

| Text | Mode | KL(full ‖ mode) mean | KL > 1 nat | Top-1 agreement | Perplexity full → mode |
|---|---|---|---|---|---|
| libjpeg.txt | q8 | 1.66e-2 nats (max 11.6) | 0.5% of positions | 97.70% | 6.478 → 6.425 |
| ROADMAP.md (held out) | q8 | 4.14e-3 nats (max 7.1) | — | 97.88% | 23.60 → 23.55 |
| libjpeg.txt | q4 (experiment) | 2.17 nats | — | 43.1% | 6.478 → 48.7 |
| libjpeg.txt | window 1024 + 4 sinks | 0.15 nats | — | 91.1% | 6.478 → 7.139 |
| libjpeg.txt, first 2048 tokens | window 100000 (covers all) | 0 (bit-identical) | 0 | 100% | equal |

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

Full MoE guide & expert LoRA/QLoRA: [moe.md](moe.md).

### Mixture of experts v1 merge & historical open-issue log

*(Moved from [ROADMAP.md](ROADMAP.md); subsequent rounds landed fused MoE routing + gate/up/SwiGLU decode, packed 3-D & PEFT 2-D MoE LoRA/QLoRA, single-dispatch `GatherMatmulDw` backward, and GGUF/SafeTensors loaders for `qwen35moe`, `qwen4exp`, `gemma4`, `inkling2`, `llama4`, and `mixtral`.)*

- **v1 attention-only LoRA merge notes:** `Block.attn` stacked `Projections::Fused` vs `Separate`; `Block.mlp` became `FeedForward::{Dense(Mlp), Moe(Box<SparseMoe>)}`; adapter gradients flowed through MoE layers via `gather_matmul` / `gather_qmatmul` x-VJP and `f32` routing weights.
- **v1 open-issues snapshot (since resolved except router aux-loss training):**
  - Decode routing chain (`RouteTopK` + `RouteWeights`) and `gather_{gguf_}qmatvec_swiglu` fused.
  - GGUF MoE extended across `qwen3moe`, `qwen2moe`, `qwen35moe`, `qwen4exp`, `gemma4`, `inkling2`/`inkling2_loop`, `llama4`, and `llama` Mixtral (stacked `_exps` and legacy split `ffn_{gate,up,down}.{e}.weight`).
  - Expert LoRA/QLoRA (`--targets attn+experts` / `attn+shared-expert`) and bucketed `GatherMatmulDw` backward landed ([FP_CONTRACT_MOE_LORA.md](FP_CONTRACT_MOE_LORA.md)).
  - Still out of scope: router auxiliary load-balancing loss training.
