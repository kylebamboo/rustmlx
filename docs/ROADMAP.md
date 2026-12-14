# Roadmap

Target: a small Llama-style model running end to end on the GPU, bit-identical to the CPU
reference (T2), with zero external crates. M3 first.

Rules for every phase:
- No new primitive without a `reference` twin and a test that fails if the bits differ.
- The default path stays T2. Fast paths that cannot be proven exact are opt-in (T1).
- Re-run `fpcheck --full` after every macOS/Xcode update before trusting results.
- Scope discipline: if a small Llama forward + decode doesn't need it, it waits.
- Engineering rules: see the README (enforced by workspace lints).

## Very important: from exact runtime to practical alternative

These four capabilities are what make rustmlx a practical choice for real users rather than an
interesting exact runtime. They take priority over everything below except work already in flight.
Each stays inside the existing contract: the reference defines the bits, kernels and fusion are
accepted only when the bit-exact gate passes, and any change of summation order is documented in
`docs/FP_CONTRACT.md` (as the batch-shared weight-gradient rule was).

| Capability | Done looks like | Why it matters vs llama.cpp |
|------------|-----------------|-----------------------------|
| **Quant compatibility** | Load GGUF (one popular format first, e.g. Q4_K or Q8_0, then a documented subset) and dequantise with an exact, reference-checked formula. GPU and CPU logits are bit-identical; the dequant is pinned so the result is defined by our reference, and agreement with llama.cpp is reported as a measured bound. | Removes the "re-export my model" barrier. |
| **Training (LoRA / QLoRA)** | Quantised base weights frozen, low-rank adapters trained, gradients bit-identical GPU/CPU, loss curve reproducible across runs. | The clearest differentiator: llama.cpp is inference-first; a reproducible LoRA loop in the same engine is new. |
| **Long context** | Paged or windowed attention and a KV cache that stay exact between GPU and CPU; usable at 32k-128k without OOM or quadratic memory blow-up. | Table stakes for real workloads; llama.cpp already has it. |
| **Raw decode speed** | Within about 1.5-2x of llama.cpp Metal on the same quantised model and context, with the bit-exact path still available. | "Fast enough" suffices when the other guarantees are present. |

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
  Q5_0 fallback on synthetic 80-layer models. Left: other mixes (Q5_K_M, Q3_K_M, ...) and their
  encoders (Q5_1, Q3_K, Q2_K, IQ), per-expert imatrix, and the two items below.
  - **Future: an imatrix collector** (`examples/imatrix`). Only needed to produce imatrix quants
    without llama.cpp: today `llama-imatrix` makes the file and we read it. The writer exists
    (`Imatrix::to_gguf_bytes`); a collector would run calibration text through a forward pass with
    an explicit, opt-in hook on every Linear input and accumulate `llama-imatrix`'s statistic
    (per-column Σx² and row counts per `blk.*` matmul, chunking, per-expert entries for MoE),
    with the accumulation order and precision pinned in FP_CONTRACT so GPU == CPU. It cannot be
    bit-identical to llama-imatrix (its activations come from llama.cpp's forward, with 8-bit
    activations under k-quants), so the gate would be a measured per-tensor difference plus the
    quality of the resulting quants.
  - **Deferred: encoder speed.** The encoder is the scalar reference, 4-20x slower than
    llama-quantize (2.2 s / 7.9 s / 16 s against 0.6 s / 1.1 s / 1.5 s for Q8_0 / Q6_K / Q4_K_M on
    a 0.6B model; minutes for 8B). Quantising is an offline, one-off step, so this is optimised
    only if quantising large models becomes frequent. It can stay a pure CPU path; any speed-up
    must keep the output byte-identical (same ops in the same order, the pinned fma sites, no
    contraction or fast-math), gated by the pinned-hash encoder tests, the harness block
    comparison and whole-file identity with llama-quantize.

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
  | F32, F16, BF16 | supported (dense) | | MLX affine 4-bit 80 us, 8-bit 104 us |
  | IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S | `Unsupported` | | |
  | TQ1_0, TQ2_0, MXFP4 | `Unsupported` | | |
  | Q8_1, Q8_K | `Unsupported` (llama.cpp-internal activation types; not found in model files) | | |
  | I8, I16, I32, I64, F64 | `Unsupported` as weights | | |

  An unsupported tensor type fails `Gguf::load_model` with `Error::Unsupported` naming the
  tensor, its type and the supported list. Medians measured on a shared GPU (one run of 300
  interleaved repetitions); f32 activations were noisier (minima 65-101 us, same order).

Left:
- The remaining GGUF types: the IQ1/IQ2 grid types (lookup tables of 256-2048 entries plus
  sign tables; `IQ3_XXS` and `IQ3_S` are now supported), TQ1_0/TQ2_0 (ternary) and
  MXFP4 (E8M0 scale, E2M1 values). Faster decode for Q5_K (its matvec re-parses the 6-bit
  scales per word; slower than Q6_K). Stacked q/k/v for GGUF layers (fewer dispatches; bits
  unchanged).
- First-use compile cost: each new fusion pattern compiles the whole kernel library (about
  0.4 s, or more on a cold Metal cache). Generated kernels should compile against a small
  header instead.
- Llama-3 RoPE frequency factors and yarn/linear scaling. Other architectures. SentencePiece
  (`llama`) and other pre-tokenizers. llama-tokenize adds EOS only for models that add BOS,
  so `add_eos_token` is covered by unit tests only.
- Agreement of logits with llama.cpp on a real model, reported as a measured bound.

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

Left:
- Dropout.
- PEFT interop: done. PEFT-written adapters give PEFT's logits within 1e-5 of the row maximum
  (`tests/peft_interop.rs`; measured 1.6-2.3e-7).
- Speed: the backward pass dequantises each frozen weight per step (a transposed quantised matmul
  kernel would avoid it), and the tied output head's backward multiplies by the whole vocabulary.
- Hybrids (Qwen3.5): done, every decoder projection incl. linear attention ([lora.md](lora.md#hybrid-models-qwen35)).
  VL prefix: done. A `*ForConditionalGeneration` (Qwen3-VL, Qwen3.5) saves PEFT's `model.language_model.` names.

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

Measurements (M3 Ultra, synthetic prompt, 16 decode steps; taken before merging main's concurrent
encoding and flash work; other agents shared the GPU, so +-15%):

`bench_long <model> <context> 16 [mode]`: prefill of a synthetic prompt (chunks of 2048; window modes
512), then decode. "Attention" is the profiled GPU time per decode token in attention (all layers).
KV is the storage reserved; peak live includes the weights (4.4 GB for the 4B model, 17.6 GB for the MoE).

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

Full-mode KV reserved is above the context because growth rounds up (32k + 16 tokens reserve 64k rows;
128k + 16 reserve 160k). The window rows stay at `S + W + chunk` = 33,284 at 32k and at 128k: decode speed
and memory at 128k equal those at 32k.

Findings:
- **Decode attention is latency-bound, not bandwidth-bound.** At 32k keys one layer's decode attention
  takes 1.5-1.6 ms of GPU time for 134 MB of bf16 K+V (about 85 GB/s): the P·V stage is one sequential FMA
  chain per output (the contract's key order), 4096 chains of 32k steps. Halving the bytes (q8) does not
  speed it up; dequantising in the chain makes each step longer: q8 attention 2.06 ms vs 1.60 ms dense at
  32k (`bench_kv_attention`). So q8 saves memory (47%) at a decode cost of 15-25%. A tiled scores variant
  (keys staged in threadgroup memory, shared by the GQA heads) was slower and dropped. Faster decode
  attention needs a different, contract-level P·V order (e.g. split-K with a pinned combine), which is a
  new definition, not a schedule.
- **Full-mode prefill at 128k was slow (40 tok/s, 54 min)**: a 128 MB score scratch gave 8-16 query rows
  per pass at 128k keys, so P·V ran on 16 threadgroups. Passes now hold at least 256 rows
  (eval/attention.rs; the scratch is in the estimate): Qwen3-8B Q4_K_M at 128k, chunks of 2048, 5175 s
  (25 tok/s) → 1315 s (100 tok/s); attention per 1k cached keys per call flat at 0.19-0.21 s (was
  0.28 → 1.56 s). Same bits. Follow-up: wall exceeds GPU time by ~15% at 128k (each >256 MiB scratch forces
  a flush, and is a fresh 4 GiB buffer); keep one scratch resident across nodes and chunks (in the estimate).
- Window prefill used per-row kernels at first (265 tok/s at 8k); the matmul schedule brought it to the
  full model's speed (560-710 tok/s at 8k). Its transient memory is two [H, chunk, S + W + chunk] matrices
  (about 2 x 1.1 GB for W = 32k, chunk 512).
- Nothing broke at 128k: buffers (a layer's 128k bf16 K is 268 MB; the largest transient is a 1.1 GB window-prefill matrix) are far below
  `maxBufferLength`; every u32 index in the KV kernels covers 1M-token caches (elements per store
  `Hkv · rows · D` < 2^32 up to 4M rows); positions are u32. RoPE tables are refused beyond |pos| = 1.6e6
  (the owned sin/cos range reduction), so contexts end at 1.6M positions.

Quality gate (q8 vs bf16 KV): measured with `kv_quality` on the 4B model, 4096 tokens of real
text (teacher-forced, chunks of 512), and 100-token greedy runs from five chat prompts.

| Text | Mode | KL(full ‖ mode) mean | KL > 1 nat | Top-1 agreement | Perplexity full → mode |
|---|---|---|---|---|---|
| libjpeg.txt (libjpeg-turbo docs) | q8 | 1.66e-2 nats (max 11.6) | 0.5% of positions | 97.70% | 6.478 → 6.425 |
| this repository's ROADMAP.md (held out: written after the model) | q8 | 4.14e-3 nats (max 7.1) | not recorded | 97.88% | 23.60 → 23.55 |
| libjpeg.txt | q4 (experiment) | 2.17 nats | not recorded | 43.1% | 6.478 → 48.7 |
| libjpeg.txt | window 1024 + 4 sinks | 0.15 nats (0.20 past position 1024) | not recorded | 91.1% | 6.478 → 7.139 |
| libjpeg.txt, first 2048 tokens | window 100000 (covers all) | 0 (bit-identical) | 0 | 100% | equal |

Greedy, q8 vs bf16 KV over 100 tokens: identical prefix 54, 5, 39, 39, 22 tokens (31.8 on average),
position-wise agreement 42% (divergence then compounds). Q8 is near-neutral on average (perplexity
unchanged or slightly lower), but not uniformly: about 0.5% of positions move by more than 1 nat, in
both directions (e.g. a year digit after "Copyright (C) 1994-2": bf16 0.55, q8 0.997; a code
identifier: bf16 0.94, q8 < 0.001). Groups of 32 instead of 64 do not change this (KL 2.5e-2 vs 2.2e-2
on 2048 tokens), so it is not one outlier dimension per group. Q4 is unusable as is.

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
- Kernels already use only the common subset: plain MSL, safe math, `contract(off)`,
  register-resident schedules, no `simdgroup_matrix`, Metal 4 or TensorOps. Pipelines verify
  SIMD width 32 and at least 256 threads at creation, and refuse otherwise.
- Family detection (`supportsFamily`) only if a measurably faster variant appears for a
  family. It may change scheduling constants, never arithmetic order. Metal 4 / TensorOps,
  if ever, is a separately contracted path.
- GitHub's macOS arm64 runners are VMs without Metal access, so CI cannot collect baselines.

## Later: native MLA (Multi-head Latent Attention)
Only when a concrete MLA checkpoint is wanted (DeepSeek-V2/V3/R1 and converted models; Qwen
and Llama use GQA). MLA is an architecture, not a new primitive. It trains a low-rank
bottleneck so the cache holds per token only
- a content latent `c_kv = W_DKV h` (e.g. 512), and
- a small decoupled RoPE key (e.g. 64),

so 576 scalars per token per layer. Compare about 2048 for GQA with 8 KV heads and 32768 for full
MHA with 128 heads of 128. Keys and values come from up-projections:
`k_c = W_UK c_kv`, `v_c = W_UV c_kv`. RoPE does not commute with the compression, so each key is
split into a content part from the latent (not rotated) and a positional slice that gets RoPE and is
cached separately. A score is the sum of the two contributions.
- Loader: a config-gated branch reading the down/up projections (`kv_a`/`kv_b` or equivalent) and the
  decoupled-RoPE weights instead of `k_proj`/`v_proj`.
- Cache: latent plus RoPE key instead of per-head K/V. It can be quantised too (orthogonal to MLA, as
  is GQA).
- Attention, two options. (a) Reconstruct K/V by up-projection, then use the existing kernels.
  (b) Absorb `W_UK` into the query projection, so scores are taken directly against the latent and
  full K is never built. (b) is the usual practical form.
- Exactness: only linear layers, the owned RoPE tables and attention, so no new FP rules. The
  contract must fix the order of operations (the reconstructed or the absorbed form; they differ
  numerically, so a model is defined by one of them). GPU == CPU bit for bit on the same latent
  cache.

## Later / optional: parallelism

None of this needs async runtimes (no Tokio) or external crates.

- **CPU reference speed for large models:** parallelise across the output rows of matmul
  and attention, keeping each row's operation order fixed. A tiny hand-rolled thread pool,
  or `std::thread::scope`, is enough. This does not affect the T2 contract.
- **Host-side overlap (very late):** double-buffering or multiple command queues, so the
  CPU prepares the next batch while the GPU runs.
- **Python/C bindings (done in `crates/capi`; [capi.md](capi.md)):** synchronous C11 ABI and
  zero-dep Python `ctypes` bindings are shipped; async wrappers, if wanted, sit outside the core library.

## Much later: tensor parallelism

Start only after the single-device inference path works end to end (bf16/quantised matmul,
attention, safetensors, tokenizer, full model), and only once there is a concrete
multi-device target. A Mac exposes one GPU (an M3 Ultra's two dies appear as one
`MTLDevice`), so "multi-device" means several machines, e.g. over Thunderbolt or Ethernet
with `std::net` (still zero dependencies).

- **Sharded weights:** column- and row-parallel linear layers and per-head attention
  shards, loaded zero-copy per rank.
- **Local compute stays T2:** each rank's matmul and attention are the existing
  single-device kernels, unchanged.
- **Deterministic all-reduce:** a new primitive whose reduction order (e.g. a fixed binary
  tree in rank order) is specified in `reference`. Results must not depend on message
  arrival order: buffer the contributions, then reduce in the specified order. The bits
  must equal the single-device reference whenever the sharding preserves the per-output
  operation order. Otherwise the sharded order is the spec, and that must be documented.
- **Same model:** the lazy graph plus explicit `eval`. Communication is a graph node, not
  hidden global state.
