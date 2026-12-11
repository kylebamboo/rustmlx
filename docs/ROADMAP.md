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
  | F32, F16, BF16 | supported (dense) | | MLX affine 4-bit 80 us, 8-bit 104 us |
  | IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S | `Unsupported` | | |
  | TQ1_0, TQ2_0, MXFP4 | `Unsupported` | | |
  | Q8_1, Q8_K | `Unsupported` (llama.cpp-internal activation types; not found in model files) | | |
  | I8, I16, I32, I64, F64 | `Unsupported` as weights | | |

  An unsupported tensor type fails `Gguf::load_model` with `Error::Unsupported` naming the
  tensor, its type and the supported list. Medians measured on a shared GPU (one run of 300
  interleaved repetitions); f32 activations were noisier (minima 65-101 us, same order).

Left:
- The remaining GGUF types: the IQ1/IQ2/IQ3 grid types (lookup tables of 256-2048 entries plus
  sign tables; each needs its table pinned and copied into MSL), TQ1_0/TQ2_0 (ternary) and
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
- Adapters for models whose decoder prefix is not `model.` (e.g. VL checkpoints'
  `model.language_model.`): names are always written as `model.layers...`.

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
- **Full-mode prefill at 128k is slow (40 tok/s, 54 min).** The existing prefill attention schedule sizes
  its score scratch at 128 MB, which at 128k keys is 16 query rows per pass; every P·V output is one
  sequential chain over all keys, so each pass has few, very long chains. A scratch that grows with the
  key count (more rows per pass), or the window mode (249 tok/s at 128k), avoids it. That schedule lives
  in eval.rs / attention.metal and is left to the performance work.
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
- Decode attention speed (above). Q8 does not pay for itself in speed on this chip.
- Window-mode multi-row memory (the two dot/probability matrices) grows with W x chunk; a smaller chunk
  bounds it.
- Full-mode prefill attention at very long contexts is quadratic (the existing prefill schedule).
- **Paged attention for multi-sequence serving (plan E): out of scope here.** It needs the `KvPool`
  design review (shared mutable pool, block tables, copy-on-write prefixes) first.
- **The `qwen4exp` architecture: out of scope.** A local GGUF of it is a hybrid SSM + sparse-attention
  MoE, which needs its own architecture work (state-space layers have no KV cache in this sense).

## Mixture of experts (v1: frozen experts; done)

Semantics are pinned in docs/FP_CONTRACT.md "Mixture of experts". API (`rustmlx::moe`):
`Array::try_top_k(k)` (U32 indices, ascending), `Array::try_gather_matmul(idx, w)` and
`try_gather_qmatmul(idx, wq, scales, biases, group, bits)` over packed experts [E, N, K],
`moe::route(logits, k, norm, dt) -> (idx, w)`, `moe::combine(w, y)`, `moe::sigmoid`, and the layer
`SparseMoe` (`router: Linear`, `gate/up/down: Experts`, `top_k`, `norm_topk_prob`,
`shared: Option<SharedExpert>`, `forward`, `forward_traced`). `Config.moe: Option<MoeConfig>`
(`num_experts`, `num_experts_per_tok`, `moe_intermediate_size`, `norm_topk_prob`,
`decoder_sparse_step`, `mlp_only_layers`); `Block.mlp` is now `FeedForward::{Dense(Mlp), Moe(Box<SparseMoe>)}`.
Checkpoints: the mlx-lm / mlx-vlm layout (`mlp.gate`, `mlp.switch_mlp.{gate,up,down}_proj` packed,
optional `mlp.shared_expert.*` + `mlp.shared_expert_gate`). HF's per-expert layout
(`mlp.experts.N.*`) is refused with a clear error (stacking it would be a load-time copy).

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

### LoRA (attention-only) on MoE models: how to attach after the LoRA merge
- **Adaptable `Linear`s, per block: `attn.qkv` (q, k, v) and `attn.o`, exactly as in dense
  models.** `Block.attn` is untouched by MoE. q/k/v are stacked into one `Projections::Fused`
  layer when possible, so an adapter either un-stacks them (`Projections::Separate`) or adds
  its low-rank output into the stacked output's [q | k | v] column ranges, in that order.
- **Not adaptable in v1:** everything inside `FeedForward::Moe`. The experts are `Experts` (packed
  tensors, not `Linear`s, and their VJP is x-only). The router `SparseMoe.router` is a `Linear`, but
  adapting it changes routing, a piecewise-constant function. Qwen2-MoE's `SharedExpert.mlp` and
  `shared_expert_gate` are also out (they could later be treated like the dense MLP). PEFT target
  names: `q_proj, k_proj, v_proj, o_proj` only; exclude `mlp.gate`, `mlp.switch_mlp.*` /
  `mlp.experts.*`, `shared_expert*`.
- **Merge points:** code that reads `layer.mlp` as an `Mlp` must match `FeedForward::Dense(m)`
  (and skip `Moe`); `Config` gained the `moe` field (struct literals need `moe: None`).
- **Gradient path:** adapter gradients reach attention through the MoE layers via the gathered
  matmul's x-VJP (dequantised experts, transposed) and through the routing weights (gather_last,
  renormalisation, softmax, router input). Both are covered here: frozen-expert, finite-difference,
  hand-built-graph and training tests. The LoRA-specific check (B = 0: dA exactly 0, dB nonzero)
  belongs to the merge.

### Open issues
- **Decode speed.** Fuse the routing chain (cast, softmax, top-k, gather, sum, divide, cast: 7
  small dispatches per layer) and gate+up+SwiGLU into one gathered kernel that reads both planes.
  The matvec chains themselves are the limit (T2: one chain per output), as for dense models.
- **Prefill.** One bucketing per layer instead of per projection (it is recomputed 3x). The
  bucket kernel is a single threadgroup, O(rows x experts / 256) per thread (a few percent at
  512 tokens). Gate+up fusion.
- **Backward through quantised experts** dequantises all E experts of a projection (400 MB bf16
  per projection per layer on the 30B model, transient). A transposed gathered *quantised* kernel
  (contraction over N, dequantising on the fly) would read only the selected experts.
- **GGUF MoE (not in scope).** Needs the loader mapping in `gguf.rs`: `blk.N.ffn_gate_inp`
  (router), `ffn_{gate,up,down}_exps` (3-D block-quantised packed experts, Q4_K/Q6_K/Q8_0 ...),
  `ffn_*_shexp` plus `ffn_gate_inp_shexp` (shared expert), and the keys `{arch}.expert_count`,
  `expert_used_count`, `expert_feed_forward_length`, `expert_weights_norm`. It also needs gathered
  variants of `gguf_qmatvec` / `gguf_qmatmul` (the same expert-row offset trick as here, on the
  repacked planes) and a check that llama.cpp's routing (softmax, top-k, optional weight
  normalisation) agrees with the pinned definition.
- **Router training and the load-balancing loss (out of scope).** The MLX checkpoint's router
  is 4-bit (frozen). With a dense router, gradients flow through the combine weights (tested
  by finite differences), never through the selection. HF's auxiliary loss
  (`router_aux_loss_coef` x `load_balancing_loss_func` over all layers' router logits) is not
  implemented. It needs per-layer router probabilities (`forward_traced` exposes the routing) and
  per-expert selection counts (a scatter of `idx`), both expressible with existing ops.
- **Semantics vs mlx-vlm** (the checkpoint's native runtime): it rounds probabilities to bf16
  before `argpartition` (more ties, unspecified order) and rounds each weighted product to bf16
  before summing over k. Ours follows HF's f32 routing and combines in one f32 chain, so greedy
  outputs may differ from mlx-vlm's at near-ties.

## Hybrid linear attention (Qwen3.5; v1 done)

Qwen3.5 decoders (Gated DeltaNet + gated attention) run bit-exactly on both streams, states in the KV
cache. Tests, real-model results and open issues: [LINEAR_ATTENTION.md](LINEAR_ATTENTION.md), "Status and
results". Dense bf16 decode: 9B 26.6 tok/s with the matvec schedule (llama.cpp 42). Rule: the recurrence is the only
schedule; a faster prefill needs a proof of identical bits (FP_CONTRACT_LINEAR_ATTENTION.md).

## Done

- **Phase 0: FP contract.** `docs/FP_CONTRACT.md`, `reference::ops`, `fpcheck` baseline.
- **Phase 1: array runtime.** Lazy `Array` graph, explicit devices, single-command-buffer
  `eval`, buffer pool, bit-identical GPU and CPU streams, leak accounting.

## Next

### Phase 2: core primitives (2–3 weeks)
1. Elementwise ops with broadcasting/strides (done for `+ - * /` and `exp`; add the rest).
2. f16/bf16 dtypes. Casts: f32↔f16 through the hardware path (exact RNE), f32↔bf16 by
   bit manipulation.
3. Reductions: max, argmax, mean (sum done).
4. Softmax, RMSNorm, LayerNorm as single kernels with a fixed tree order.
5. RoPE, slice, concatenate, transpose/contiguous, embedding/gather.
6. Matmul v1: a tiled GEMM. The contract is one FMA chain per output, k = 0..K-1 in order;
   tiling A and B through threadgroup memory keeps that order, so the tiled kernel is T2.
   Split-K and `simdgroup_matrix` are opt-in only.

**Exit:** a hand-written tiny transformer forward pass gives bit-identical logits on the
GPU and the CPU.

### Phase 2.5: RoPE (done)
- Owned trig only. The cos/sin tables are computed in `reference` by pure-Rust f64 polynomials plus
  Cody–Waite range reduction (IEEE f64 ops only, no libm), then rounded to f32 and uploaded as input
  data. This gives identical tables on every OS. The GPU kernel only applies the rotation.
- One exact formula in the reference: `inv_freq_i = base^(-2i/d)` computed with owned f64 exp/ln,
  `angle = pos * inv_freq_i`, and any NTK or dynamic scaling expressed in the same op order. The
  rotation `(x1*c - x2*s, x2*c + x1*s)` has each product and difference as a separate primitive.
- Tables broadcast like any elementwise op. Positions are explicit (`offset + t`); both layouts
  ("traditional" interleaved and split-half) are spec'd and tested.

### Phase 3: attention + quantised matmul (1.5–2 weeks)
- Deterministic attention: online softmax with a fixed block order that the reference replays exactly.
  The spec pins down `(q @ k^T) * scale`, then the mask, then softmax. The mask is `-inf` (not a large
  negative), and the visible set is exact: causal `j <= i + offset`, sliding window `i - j < w`, with
  off-by-one tests at the edges. A fully masked row gives NaN, as with softmax.
- Quantised matmul (MLX format: affine 4/8-bit, group size 32/64, scale + bias). The
  dequantisation formula is fixed in the reference (for example `fma(scale, q, bias)`).
  This gives MLX *format* compatibility, not MLX *bit* compatibility.
- bf16 model path, written into the contract before this phase: weights stay bf16, are
  widened exactly to f32, accumulate in f32, and outputs are rounded with the
  bit-manipulation conversion.
- Optional: characterise `simdgroup_matrix`; keep it T1-only unless its order matches.

### Phase 4: I/O + end-to-end model (1.5 weeks)
- Hand-written JSON parser, shared by the safetensors header and `tokenizer.json`.
- safetensors loader: mmap + `newBufferWithBytesNoCopy` (zero-copy). Wrap the whole page-aligned
  mapping as one buffer and address tensors by element offset; tensor data offsets are not page-aligned,
  and arrays already carry offsets. Data is little-endian (assert it); check each tensor's offset is
  aligned to its dtype size and fall back to a copy otherwise.
  *Done (4.1).* Finding: MLX writes unpadded headers, so in MLX checkpoints the data section usually
  starts at an odd byte and no 2/4-byte tensor is aligned in the mapping. A page-aligned no-copy buffer
  cannot fix that (the file's byte position mod the page size is fixed). Such files get one shifted,
  aligned copy shared by all tensors; files with an 8-byte-aligned data section (ours, the reference
  writer) are zero-copy. The CPU stream and `to_bits` read only the window a view addresses.
- JSON parser: accept the full JSON number grammar (sign, fraction, exponent) and reject anything
  malformed. Rejecting a valid file is acceptable; mis-parsing one is not. Test it on real
  `tokenizer.json` and safetensors headers.
- Byte-level BPE tokenizer (3–4 days). Until it lands, end-to-end tests feed token IDs.
  *Done (4.2).* Hand-written scanners for the Qwen2/3, Llama-3 and GPT-2 pre-tokenizer patterns (any
  other pattern is refused); `\p{L}`/`\p{N}` tables generated from Unicode 17. Checked against HF
  `tokenizers` (fixtures from `scripts/gen_tokenizer_fixtures.py`; 0 mismatches over ~12k fuzz cases on
  the real Qwen3 tokenizer). Follow-up: implement NFC (decompose, reorder, compose; verify against
  Python exhaustively for single code points and on random sequences). Until then, NFC tokenizers refuse
  text containing any code point NFC could change, which over-refuses decomposed accents and
  combining-mark scripts.
- `nn`: Linear, RMSNorm, Attention, MLP, TransformerBlock, LlamaModel. Prefill + decode.
- Full reference logits for a 1B model stay behind `--ignored`, with short prompts.
  *Done (4.3).* `nn` + `LlamaModel` (Llama/Qwen2/Qwen3; dense or MLX 4/8-bit; tied or separate head).
  Synthetic checkpoints check bit for bit: GPU == CPU, cached decode == full prefill (every op is
  row-independent), quantised == its dequantised dense twin, and the model == an independent
  hand-written forward with unfused attention. Real model (ignored test): a 4-bit Qwen3-VL-4B text
  decoder gives bit-identical GPU/CPU logits and a pinned greedy answer. No MLX reference logits
  (MLX is not installed); coherence checked by generation. Follow-ups: decode speed (matrix-vector
  quantised kernel, Phase 6), RoPE scaling types (llama3, yarn), sampling.

### Decode speed (pulled ahead of Phase 5)
Profiled on the 4-bit Qwen3-VL-4B (M3 Ultra): graph building ~0.2 ms/token; evaluation ~213 ms, almost
all of it the tiled quantised matmul at M = 1 (1/32 of each tile useful). Done, all bit-identical:
- `qmatvec` (rows <= 4). No split-K, so each output is one serial chain and small-N layers
  (`down_proj`: 2560 outputs x 9728) had about one simdgroup per core. Producer simdgroups dequantise
  64-element tiles into threadgroup memory, two chunks ahead in registers. The consumer lane
  runs only load + FMA, with loads issued 16 ahead.
- `swiglu`: one dispatch instead of 8.
- q/k/v and gate/up weights stacked at load (`Linear::fuse`): fewer, wider dispatches; outputs split
  as views.
Result: 4.4 -> ~37-39 tok/s decode, prefill ~125 tok/s; generated text unchanged. Remaining per token:
~20 ms matvecs (`down_proj` is ~5x its serial-chain floor), ~11 dependent small dispatches per layer
at ~13 us each, and the 1 ms output projection.

Long context (measured on the same model):

| Context | Fused attention + concatenation | Three-stage attention + in-place cache |
|---|---|---|
| 512 | 38 ms | 28 ms |
| 2048 | 76 ms | 31 ms |
| 8192 | 293 ms | 45 ms |

At 8k, attention fell from 7 ms to 0.47 ms per call. The cache is written in place by `write_slice`:
capacity buffers double from 256, attention reads strided K/V views, and the concatenation copies
(24 ms/token at 8k) are gone. Tried and rejected, slower (register spills, lower parallelism):
- GQA key sharing per thread;
- producer/consumer P @ V;
- 64 loads in flight.

Re-measured on an idle GPU (an unrelated GPU job had been competing during the numbers above,
which made medians swing 2-3x). Decode is 50 / 48.5 / 43.3 / 28.0 tok/s at context
20 / 512 / 2k / 8k (medians, equal to the best steps); 30.3 at 8k after the pool-eviction fix below.

Attention at 8k takes 410 us of GPU time per call. It moves data at 328 GB/s counting the 4x GQA
re-reads, against 344 GB/s for this repo's streaming kernels, so it is bandwidth-bound on the
re-reads. Reading V once per group with staged p and 4 chains per thread was slower (560 us) even on
the idle GPU: it loses more in parallelism than it saves in bytes. Fewer bytes per key (KV-cache
quantisation) or better streaming kernels are the remaining levers. `rustmlx::alloc::gpu_seconds()`
gives GPU time without host noise.

Next:
- fused q/k-norm + RoPE, and residual + RMSNorm;
- the remaining attention cost (P @ V chains at long context);
- prefill: done (see "Prefill speed": 8k prompt 134 s -> 10.9 s, bit-identical);
- optional KV-cache quantisation as a model variant.

### Prefill speed
Same model and machine. `examples/bench_prefill.rs` runs prompts of several lengths and prints wall
and GPU medians plus a hash of the last row's logits bits. With `--profile` it adds a per-kernel-class
GPU breakdown: `alloc::set_kernel_profile` runs each node in its own command buffer. Before, at
2k tokens, the quantised tiled matmul took 52% of GPU time and prompt attention 48%. At 8k they took
19% and 80%.

| Prompt | Before (wall, tok/s) | After (wall, tok/s) | GPU ms before → after |
|---|---|---|---|
| 20 | 0.164 s, 122 | 0.092 s, 217 | 162 → 89 |
| 128 | 0.530 s, 241 | 0.167 s, 764 | 527 → 164 |
| 512 | 2.16 s, 238 | 0.515 s, 994 | 2137 → 507 |
| 2048 | 12.9 s, 159 | 2.04 s, 1001 | 12820 → 2002 |
| 8192 | 134 s, 61 | 10.9 s, 751 | 132772 → 10126 |

Medians of interleaved A/B runs. The logits hashes are identical at every length, and the generated
text is unchanged. Decode is unchanged (49 tok/s; the decode kernels are untouched).

All changes are bit-safe. Each output is still one FMA chain in k order from +0, and the reduction
trees are unchanged:
- **Tiled matmul core** (`matmul.metal`: `rx_mm_tiles`, configurations `RxMmCfg`). Each thread owns
  an 8x4 block of outputs (was 2x2) on a 16x8-thread grid (64x64 tiles, BK = 16), reading operands
  with float4 threadgroup loads. Tile loads use 4-element vectors along the operand's unit stride
  when it is aligned. Dense bf16 4096³ went from 2.9 to 8.9 TFLOP/s. Measured and rejected:
  - 8x8 blocks: about 5x slower (spills);
  - BK = 32: slower;
  - register-staged prefetch: slower at large M.
- **Quantised prefill.** The B tile is dequantised one packed word per thread (PER values of one
  column, one scale/bias load), exactly `R(fma(s, q, b))`. Prompts of at most 192 rows use a
  32x64-tile configuration with register prefetch of the next k tile. With few threadgroups per
  core the serial K loop is latency-bound, not FMA-bound. Generated fusion kernels compile the
  library templates without its explicit instantiations. This changes compile time only: cold start
  is faster than before.
- **Prompt attention** (more than 4 query rows) uses the decode path's three stages, per chunk of
  query rows (128 MiB of scores scratch):
  - stage 1, scores: a tiled matmul whose epilogue applies the scale and mask roundings;
  - stage 2: the unchanged softmax tree;
  - stage 3, P @ V: a tiled matmul.

  The G query heads of a KV head form one matrix. At 2k, attention went from 6.1 s to 0.22 s.
- **Causal skip** (`attention.metal`, "Causal skip"). A GPU-computed predicate checks that Q, K and
  V are finite and that `D·max|q|·max|k|` (with and without `|scale|`) is far below overflow (1e37,
  or 16384 for f16). When it holds, every masked score is exactly -inf, and:
  - stage 1 skips fully masked tiles;
  - stage 2 stops at the query's position (the skipped terms are exact identities);
  - stage 3 stops each tile's chains at its last visible key. A chain ending at -0 is patched to
    +0 exactly when a skipped v has a clear sign bit (fma(+0, v, -0) = +0).

  When the predicate fails, nothing is skipped. Tests cover inf/NaN/overflowing inputs and the -0
  case.

Mutation checks, each caught by the GPU == CPU tests:
- k steps reversed or swapped inside a tile;
- chains restarted at the second k tile;
- a -0 chain start (caught by K = 0);
- prefetch of the wrong tile;
- vector lanes swapped (both staging layouts and the Q loader);
- a two-rounding dequantisation;
- the predicate forced true;
- the -0 patch removed;
- off-by-one limits in the softmax, the P @ V end, the score-tile skip and the softmax write range.

Remaining, in order:
- **qmatmul is 84-90% of prefill at 512-2k and 64% at 8k**, at about 9 TFLOP/s. A larger per-thread
  block hits the register cliff. Next ideas: fewer instructions in tile staging (dequantise into
  bf16 tiles), and an MMA path behind T1 if ever.
- **Host time at 8k** (done): the 1 GiB idle-pool cap made per-layer intermediates (the gate/up
  output alone is 318 MB) be reallocated every layer, costing about 0.7 s. The default cap is now
  `min(4 GiB, RAM / 16)` (a memory-footprint trade-off): an 8k prefill went from 10.95 to 10.27 s wall,
  with the same GPU time and logits hash. It is adjustable with `alloc::set_max_cached_bytes`.
- **Attention at 8k** (3.3 s, 33%): the window's left side could be skipped too. Better P @ V
  parallelism (N = D = 128 gives only 2 column tiles) is another lever.
- Short prompts (20 tokens, 89 ms) are latency-bound in the K loop. A deeper prefetch, or a
  qmatvec-style producer/consumer split with several rows per lane, was tried and was slower than
  the tiles.

### Phase 5: compile/fusion + autodiff (2+ weeks, parallelisable)
- Trace the graph and fuse maximal chains of fusible primitives into one generated kernel,
  cached by (op sequence, dtypes).
- Each op is declared once, in a single table holding both its `reference::ops` sequence
  and its MSL spelling. The generator emits both the fused kernel and the reference from
  that table, so the two cannot drift apart.
- Fusion never reorders arithmetic. No new reduction orders, split-K, atomics or Metal
  math-library calls. Every fused pattern is tested against the unfused graph on
  adversarial inputs, including the 2^-126 flush boundary.
- Ops with sign or NaN subtleties are specified exactly before they are fused (e.g. relu:
  `x > 0 ? x : +0`, NaN canonicalised).
- Order: elementwise chains (SiLU, GELU, residual) → matmul/attention epilogues (bias,
  scale, mask) → full RMSNorm → quantised dequant + FMA.
- Reverse-mode VJP (training only; inference doesn't need it).

### Phase 6: performance (ongoing)
- Allocator: size-class free list with an idle cap (by default `min(4 GiB, RAM / 16)` from
  `hw.memsize`, so 3 GiB on 48 GB and 4 GiB from 64 GB up; reported by `device_info()` and
  `verify_fp_contract()`; `alloc::set_max_cached_bytes` overrides it, and lowering it trims the pool
  at once), list and byte count under one lock (done). The
  cap was 1 GiB; at an 8k prefill, per-layer buffers of hundreds of MB were then freed and reallocated
  every layer. 4 GiB took the 8k prefill from 10.95 to 10.27 s wall, with the same GPU time and
  logits. Intermediates are freed during `eval`: a command buffer is flushed when the bytes
  newly held by the open batch reach 256 MiB (done). Donated writes count zero and scratch
  counts.
- Optional, each only after a measurement shows the need:
  - mark idle pooled buffers `MTLPurgeableStateVolatile` (memory footprint under pressure;
    a purged buffer is reallocated);
  - an `MTLHeap` for high-churn scratch, such as decode-attention scores (allocation
    traffic);
  - LRU-style eviction instead of the plain cap.

  None changes arithmetic.
- Pool eviction (done, measured): when the pool is full it evicts its largest idle buffers
  (only ones at least as large as the incoming buffer) instead of discarding the incoming
  one. At 8k-context decode the pool had filled with stale pre-growth KV-cache buffers, and
  each step allocated about 200 fresh Metal buffers. Host time per token went 3.1 -> 1.1 ms
  and decode 28.0 -> 30.3 tok/s. Heaps are not needed for the decode path: its buffers now
  come from the free list (0 misses per step).
- Command-buffer batching and encoder reuse. Chunked commits without waiting (host/GPU
  overlap): done, see "Performance analysis".
- Pre-resolve Objective-C method implementations (IMPs) for hot FFI calls, once the
  `objc_msgSend` overhead has been measured.
- Kernel tuning (threadgroup sizes, occupancy). Matmul baseline (Phase 2.3, T2 tiled kernel, M3 Ultra):
  1.8–2.7 TFLOP/s for 1024–4096³ f32/bf16 (`examples/bench_matmul.rs`). Measure MLX on the same machine
  before claiming any ratio.
- **Zero-copy CPU views (opt-in; copy-in/copy-out stays the default).** Copies make
  "CPU view while a command buffer is in flight" bugs impossible, so start this only when
  one of these is true:
  1. Profiling shows host↔device copies dominating a real workload.
  2. Large intermediates must be inspected or mutated from the CPU without copy overhead.
  3. `eval` already has explicit completion handling (shared events, multiple queues).
  - `Buffer` records a completion token for the last command buffer it was bound to
    (`set_buffer` registers it). `Buffer::map(&mut self)` waits on that token before
    handing out a view. Then "the GPU is done" is enforced by the type, not a caller
    contract, and is never a safe fn with a "# Safety" comment. While the map is held,
    `&mut` stops new work from being encoded against the buffer.
  - The guard holds only `&mut Buffer` and derives the slice in `Deref`/`DerefMut`. It
    never stores a second `&mut` alias. Views cannot outlive the buffer or be stored in
    `Array`.
  - `Array` side: read-only views are enough and simpler. Once a node is `Ready` its
    storage is never written again (the pool reuses a buffer only after its last `Arc`
    drops), so `Array::view_f32()` = eval + wait + guard holding the `Arc<Storage>`. No
    `&mut` is needed for views of shared storage.
  - Apple-silicon shared storage is coherent once the command buffer completes; no
    `didModifyRange` (that is managed storage on Intel Macs).
  - Inputs keep the existing zero-copy upload path (`newBufferWithBytesNoCopy`).
- `simdgroup_matrix` matmul if it can be made exact, otherwise opt-in T1.

### Performance analysis (T2-safe optimisations, first llama.cpp baseline)
M3 Ultra (80 GPU cores), shared with other jobs: every A/B below is interleaved, with
medians. "Bit-identical" means the `bench_prefill`/`bench_decode` logits hashes, the
`bench_qmatvec` output hash and the full test suite are unchanged.

**Where the time goes (before this round).**
- Decode, Qwen3-VL-4B 4-bit (`bench_decode --profile`, per-node command buffers): `qmatvec` 78%
  (15.6 of 20.0 ms GPU), attention 7%, RmsNorm 6.5%, write_slice + RoPE + elementwise 6%.
  655 dispatches per token. Host: graph building 0.1-0.2 ms; planning and encoding ~1-2 ms,
  during which the GPU idled (one command buffer committed at the end of `eval`).
- Decode, Qwen3 0.6B Q8_0 GGUF: `GgufMatmul` (gguf_qmatvec) 72% of 9.7 ms GPU, attention 10%,
  RmsNorm 7%; 594 dispatches per token.
- Prefill: the quantised tiled matmul is 87-89% of GPU time at 20-512 tokens and 84% at 2k
  (4B: 474 ms of 534 at 512 tokens, about 7.4 TFLOP/s). On the 0.6B GGUF it is 89% (210 ms of 236
  at 512 tokens, about 2.9 TFLOP/s: `gguf_qmatmul` is a plain 32x32-tile kernel with 2x2 outputs
  per thread, not the `rx_mm_tiles` core; replaced in the GGUF round, candidate 3).
- Metal GPU counters: `xctrace record --template "Metal System Trace"` works from the CLI, but the
  exported counter table only offers "RT Unit Active" and the shader-profiler sample table is
  empty, so occupancy, ALU and bandwidth counters were not reachable headless. The analysis
  below uses ablations and probes instead.

**What limits `qmatvec`.** A probe of dependent FMA chains (one simdgroup per core): an
unrolled register chain runs at 1.9 ns per step; a non-unrolled loop at 15 ns (branch cost); the
previous consumer pattern (16 tile loads, then 16 FMAs) at 6.5 ns. Ablations on the 4B shapes
(`bench_qmatvec`, per-layer sum of qkv + o_proj + gate/up + down):

| Variant (diagnostic, not exact) | Per layer |
|---|---|
| as shipped before | 377 us |
| producers idle (consumer chain + barriers only) | 73 us |
| no dequantisation arithmetic (q only) | 245 us |
| no bf16 rounding of w | 238 us (from the new layout's 281) |
| loads issued 4 or 6 chunks ahead | slower (291, 494 us) |

So the kernel is bound by the producers' instruction stream (dequantise + round + store), not
by memory latency or the serial chain: the down_proj chain floor is 9728 x 1.9 ns = 18.5 us
against about 100 us measured.

**llama.cpp comparison** (first measurement; same GGUF files, same machine). llama.cpp: Homebrew
ggml 1.2.0, build 1579b0254, `llama-bench -p 512 -n 128 -r 5 -d 0,2048,8192 -fa 0,1`, KV cache
f16 (its default), medians of `samples_ts`. Its `-fa` default is `auto`, which turns flash
attention on with Metal (auto gave pp512 12984 / tg128 304 on Q8_0, matching fa 1). fa 0 is
the like-for-like comparison with our exact attention; fa 1 (online softmax, a different
reduction order that our contract excludes) is its fastest default. Ours: `bench_decode <file>
128 <depth>` (median step over 128 tokens after a prefill of `depth`) and `bench_prefill
<file> 512 5`, after this round's changes. The Q4_K_M file is the Q8_0 file requantised with
`llama-quantize --allow-requantize ... Q4_K_M`. Prefill at depth was not measured on our side
(`bench_prefill` has no depth option).

| Qwen3 0.6B, tok/s | ours | llama.cpp fa 0 | ours / fa 0 | llama.cpp fa 1 | ours / fa 1 |
|---|---|---|---|---|---|
| Q8_0 pp512 | 2254 | 10920 | 0.21 | 12972 | 0.17 |
| Q8_0 tg128 | 95.9 | 287.2 | 0.33 | 323.0 | 0.30 |
| Q8_0 tg128 at depth 2048 | 79.3 | 208.8 | 0.38 | 295.6 | 0.27 |
| Q8_0 tg128 at depth 8192 | 50.1 | 118.9 | 0.42 | 228.5 | 0.22 |
| Q4_K_M pp512 | 2051 | 10614 | 0.19 | 11960 | 0.17 |
| Q4_K_M tg128 | 102.2 | 307.4 | 0.33 | 343.2 | 0.30 |
| Q4_K_M tg128 at depth 2048 | 84.5 | 216.1 | 0.39 | 306.1 | 0.28 |
| Q4_K_M tg128 at depth 8192 | 52.6 | 120.9 | 0.44 | 235.5 | 0.22 |

Before this round ours was 91.5 / 76.2 / 49.1 tok/s (Q8_0 decode at depth 0 / 2048 / 8192) and
95.6 / 80.1 / 50.9 (Q4_K_M); prefill is unchanged (the GGUF kernels live in `gguf.metal`,
untouched here). We are 2.3-3x behind llama.cpp's exact-attention decode and about 5x behind its
prefill, so ROADMAP item 4 ("within about 1.5-2x") is not met yet on GGUF files. The GGUF matvec
and tile kernels are the first lever (candidates 2 and 3 below).

**llama.cpp comparison after the GGUF round** (candidates 2, 3 and 11; same files, same
llama.cpp build and command, f16 KV). The GPU was shared during the whole session (llama.cpp's own
Q8_0 tg128 ranged 186-227 tok/s, against 287 in the first measurement), so llama.cpp, our
previous build ("before": the first measurement's code) and this build ran back to back in 4
rounds; each cell is that side's best round (llama.cpp: median of its 5 samples). Logits hashes
were identical between before and after in every cell.

| Qwen3 0.6B, tok/s | before | after | llama.cpp fa 0 | after / fa 0 | llama.cpp fa 1 | after / fa 1 |
|---|---|---|---|---|---|---|
| Q8_0 pp512 | 1337 | 3413 | 7409 | 0.46 | 8202 | 0.42 |
| Q8_0 tg128 | 70.3 | 147.2 | 227.2 | 0.65 | 256.7 | 0.57 |
| Q8_0 tg128 at depth 2048 | 60.3 | 84.8 | 157.7 | 0.54 | 235.7 | 0.36 |
| Q8_0 tg128 at depth 8192 | 41.1 | 50.7 | 91.5 | 0.55 | 186.0 | 0.27 |
| Q4_K_M pp512 | 1215 | 3374 | 6931 | 0.49 | 7745 | 0.44 |
| Q4_K_M tg128 | 73.0 | 141.4 | 242.2 | 0.58 | 273.0 | 0.52 |
| Q4_K_M tg128 at depth 2048 | 62.7 | 82.6 | 172.7 | 0.48 | 250.1 | 0.33 |
| Q4_K_M tg128 at depth 8192 | 42.0 | 49.9 | 93.6 | 0.53 | 192.9 | 0.26 |

Ratios to fa 0 went from 0.19-0.44 to 0.46-0.65. Short-context decode is now within 1.5-1.7x
of llama.cpp's exact attention and prefill within 2.0-2.2x. Decode with a long cache is
about 1.9-2.1x behind, with attention its main cost (the KV-cache work). The remaining
short-context gap is the dependency chain: matvec latency (split-K, a contract option below) and
the light steps that fusion (candidate 5) would remove.

**Ranked candidates.**

| # | Candidate | Gain (measured or estimated) | Risk to exactness | Effort | Status |
|---|---|---|---|---|---|
| 1 | `qmatvec`: f32 per-column tile, float4 tile/x loads, one scale/bias load per producer lane | 4B decode 50 -> 62 tok/s (19.9 -> 16.1 ms); kernel 381 -> 281 us/layer | none: same chains, same `w = R(fma(s, q, b))`; quant + moe_ops tests, 8 mutations caught | small | done |
| 2 | Same layout for `gguf_qmatvec` (72% of GGUF decode) | 4096x4096 matvec, f32 x, median us before -> after: Q8_0 136 -> 76, Q4_K 122 -> 81, Q6_K 136 -> 86, Q5_K 145 -> 95, Q3_K 107 -> 86, Q2_K 97 -> 74, Q4_0 107 -> 72, Q4_1 110 -> 73, Q5_0 120 -> 80, Q5_1 122 -> 84, IQ4_NL 112 -> 76, IQ4_XS 117 -> 79 (affine 4/8-bit unchanged: 70 / 78). 0.6B decode, interleaved: Q8_0 68.7 -> 92.2 tok/s, Q4_K_M 72.6 -> 89.1 | none: one shared row schedule `rx_qmv_row<T, Src>` (affine and GGUF word sources); a lane's 16 elements are one segment, so K-quant scales are decoded once per segment (`seg`/`word`); hashes unchanged; gguf_quant + real-tensor tests (11 mixed-format files, 0 weights differ from llama.cpp), 8 mutations caught | small | done |
| 3 | GGUF prefill on the `rx_mm_tiles` core (a GGUF B-tile loader like `RxQuantTile`) | pp512 interleaved: Q8_0 1233 -> 3191 tok/s (2.6x), Q4_K_M 1127 -> 3120 (2.8x) | none: `RxGgufTile` (BK = 16 = one segment per column), 64x64 and 32x64 (M <= 192) as the affine path; new m = 200 test row reaches the 64x64 configuration; 2 mutations caught (tile word index, tile segment) | medium | done |
| 4 | Host/GPU overlap: commit every 64 dispatches without waiting | decode 3-5%: 4B 16.05 -> 15.5 ms, 0.6B 11.0 -> 10.45 ms; training steps (many small dispatches) should gain more | none: same dispatches, same order; Ready only after completion | small | done |
| 5 | Fused residual-add + RMSNorm, q/k-norm + RoPE (decode) | after #11, decode is a chain of about 15 barrier intervals per layer; these fusions remove 3-4 light steps per layer (measured 3.3-5 us each as dependent steps), est. 5-8% of a 0.6B token, less on 4B | low: the fused kernel must keep the 256-thread tree; fused == unfused tests | medium (new primitives in nn.rs, which the KV-cache work is editing) | open |
| 6 | Fewer columns per matvec threadgroup for narrow layers (the GGUF form of "NP = 8": 16 or 8 columns with 2 or 1 producer simdgroups, same 4 producer lanes per row) | 0.6B Q8_0 decode, interleaved: 32 columns 93.5 tok/s, 16 92.4-92.8, 8 87.5-89.4; after #11: 148.0 vs 142.6 / 135.2 | none | small | rejected: narrow 0.6B layers are latency-bound, not short of threadgroups |
| 11 | Concurrent encoding: a memory barrier only where a node depends on (or overwrites) a buffer touched since the last one, plus a level-grouped evaluation order (stable sort by dependency level within windows of 64 nodes) | 0.6B decode was bound by the serial chain between dispatches: a concurrent encoder without barriers (incorrect; timing only) ran the same 594 dispatches in 1.9 ms of GPU against 9.7 ms serial. Barriers per token 500 -> 419; interleaved: Q8_0 decode 130.2 -> 144.5 tok/s, Q4_K_M 126.0 -> 141.1, pp512 +3-5%; 4B 4-bit decode +1% (bound by its large matvecs) | none: every dispatch reads what it read on a serial encoder; hashes unchanged (Q8_0, Q4_K_M, 4B); mutations caught: no read-after-write barrier (26 suites fail), no barrier inside a node (10), level sort reversed (28); the write-after-read check is unreachable today (kept as a guard) | medium | done |
| 7 | Generated kernels compile against their dependencies only | front-end compile of a new fused pattern 41 -> 18 ms; 4B first forward 98 -> 93 ms (warm shader cache) | none (compile only; a missing dependency disables fusion and fails the fusion tests) | small | done |
| 8 | MoE decode: one gathered gate/up/SwiGLU kernel, router steps fused (7 dispatches per layer) | est. 5-10% of 30B-A3B decode (dispatch-bound router) | low (new fused kernels, fused == unfused tests) | medium | open; `gather_qmatvec` shares #1's row schedule: 30B-A3B decode 24.1 -> 19.0 ms (41.6 -> 52.7 tok/s) with #1, #4 and #7, logits hash unchanged |
| 9 | Prefill tile order (row tiles fastest, B tile reuse) | inconclusive: within +-15% run-to-run noise on a busy GPU (hashes identical) | none | small | re-measure on an idle GPU |
| 10 | Planning cost per eval (liveness, plan-cache key) | host sampling shows it is now small next to the GPU (most host samples are in the final wait) | none | medium | low priority |

**Rejected or neutral this round** (all bit-identical; numbers are the per-layer qmatvec sum):
- 128-element chunks with the old tile: 377 -> 439 us. Loads 4 or 6 chunks ahead: 281 -> 291 /
  494 us. 2 producer simdgroups: 365 us; 8: 293 us (better for N = 2560, worse for wide N).
- Column-major producer jobs with the old [k][column] dtype-bits tile (bank-conflict theory):
  377 -> 373 us, noise.
- Building q with a float magic number (`as_type<float>(q | 0x4b000000) - 2^23`) instead of
  `float(q)`: no change.

**GGUF round: decode is a dependency chain.** After #2 and #3, the 0.6B decode GPU time
(9.7 ms per token) was mostly the serial order of 594 dispatches, not their work (1.9 ms when
nothing waits; #11). With #11 a token is 419 barrier intervals, about 15 per layer (input norm,
q/k projection, q/k norm, RoPE, cache write, attention, o_proj, residual add, norm, gate/up,
SwiGLU, down, residual add). Measured costs as dependent steps: an add or RMSNorm on 1024
elements 3.3-5 us; a matvec 13.8 us at 1024 x 1024 and 23-24 us at 3072 x 1024 / 1024 x 3072,
against 2 / 6 us FMA-chain floors: per 64-element chunk the producer/consumer step costs about
0.65 us. Rejected or neutral (bit-identical):
- Fewer columns per matvec threadgroup (#6): slower at every width (above).
- Loads 4 chunks ahead, retried because small layers are latency-bound rather than
  throughput-bound: 13.8 -> 14.1-14.3 us at 1024 x 1024, 23-24 -> 25-26 us at the 3072 shapes.
  So the step is not load latency.
- Level windows of 256 or 4096 nodes instead of 64: 418 / 417 barriers, same speed.
- The 32x64 prefill configuration up to M = 512 for GGUF (more threadgroups for N = 1024):
  inconclusive (identical runs differed 2x on the shared GPU), not shipped.

**Split-K round: quantised matmul contract v2** (docs/FP_CONTRACT.md, "Quantised matmul family";
the two contract options below, decided and implemented). Every quantised matmul (MLX affine,
every GGUF format, MoE gathered; decode and prefill) keeps the dequantised weights in f32 and
sums 256-element K-segment chains (each from +0) with a sequential left fold, one rounding to
the activation dtype. A documented definition change: logits hashes move (bf16/f16 activations
through the f32 weights, every model through the segments); GPU == CPU and cached decode ==
prefill hold as before. Kernels:
- Matrix-vector (`rx_qmv_row`, shared by `qmatvec`, `gguf_qmatvec`, `gather_qmatvec`): the
  producer/consumer tile is gone. One lane per (output column, segment): 32 columns per
  simdgroup, one simdgroup per segment (up to 8; longer K runs in rounds), each lane loading,
  dequantising and chaining its own segment (4 sub-blocks of 16 loaded ahead); the segment's x
  is staged once per simdgroup in threadgroup memory (f32, read as float4 broadcasts); simdgroup
  0 folds the partials in segment order. Staging x was the step that mattered: with x read from
  device memory per lane the new layout was 1.6x *slower* than the old kernel (per-layer sum
  274 against 167 us); with it, 87 us.
- Tiled prefill: `rx_mm_tiles<..., SEG = 256>`: at each segment boundary (every 16th k tile)
  the 8x4 block's chains are added into a running total and restart at +0 (the left fold), so
  one extra accumulator per output is live. Tile loaders no longer round the dequantised value.
  Rejected (same bits, slower): the 32x64 small-tile configuration for every M (Q8_0 pp512 -7%,
  4B -17% against the shipped kernel); 64x64 tiles on 16x16 threads with 4x4 blocks (the dense
  block's 32 registers including the total: Q8_0 -12%, 4B -16%).

Measured (M3 Ultra, interleaved A/B, previous build = the GGUF round's code; medians):

| | before | after | |
|---|---|---|---|
| `bench_qmatvec` 4B layer shapes, bf16 4-bit g64, per-layer sum | 167 us | 87 us | 1.9x (350 -> 600-700 GB/s) |
| `bench_gguf` 4096x4096 f32 matvec, Q8_0 / Q4_K / Q6_K / Q4_0 | 55.8 / 54.4 / 61.8 / 51.0 us | 38.5 / 41.7 / 51.1 / 34.9 us | -17% to -38% (all 12 GGUF formats and affine 4/8-bit) |
| Qwen3-VL-4B 4-bit decode (20-token context) | 64.9 tok/s | 95.2 tok/s | +47% |
| Qwen3-VL-4B 4-bit prefill 512 (GPU) | 507 ms | 516 ms | -2% |
| Qwen3-VL-30B-A3B 4-bit decode | 56 tok/s | 71.5 tok/s | +27% |
| Qwen3-VL-30B-A3B 4-bit prefill 512 (GPU) | 733 ms | 781 ms | -6% |
| 0.6B Q8_0 tg128 at depth 0 / 2048 / 8192 | 159.8 / 120.3 / 63.3 | 186.2 / 136.2 / 68.5 | +17% / +13% / +8% |
| 0.6B Q4_K_M tg128 at depth 0 / 2048 / 8192 | 153.4 / 117.4 / 63.6 | 176.5 / 130.6 / 67.5 | +15% / +11% / +6% |
| 0.6B Q8_0 / Q4_K_M pp512 | 5649 / 5530 | 5330 / 5167 | -6% / -7% |

Prefill pays for the second accumulator (GGUF files have f32 activations, so there is no
rounding to remove; the 4B's removed bf16 rounding offsets most of it). Long-context decode
gains less because attention dominates there.

llama.cpp on the same files, same build and command as above (`llama-bench -p 512 -n 128 -r 5
-d 0,2048,8192 -fa 0,1`, f16 KV), run right after ours on a quieter GPU than the previous table
(its Q8_0 tg128 was 286 here against 227 there), so compare ratios within this table:

| Qwen3 0.6B, tok/s | ours before | ours after | llama.cpp fa 0 | after / fa 0 | llama.cpp fa 1 | after / fa 1 |
|---|---|---|---|---|---|---|
| Q8_0 pp512 | 5649 | 5330 | 11343 | 0.47 | 12842 | 0.42 |
| Q8_0 tg128 | 159.8 | 186.2 | 286.2 | 0.65 | 310.9 | 0.60 |
| Q8_0 tg128 at depth 2048 | 120.3 | 136.2 | 205.6 | 0.66 | 282.3 | 0.48 |
| Q8_0 tg128 at depth 8192 | 63.3 | 68.5 | 117.3 | 0.58 | 215.4 | 0.32 |
| Q4_K_M pp512 | 5530 | 5167 | 11037 | 0.47 | 12464 | 0.41 |
| Q4_K_M tg128 | 153.4 | 176.5 | 293.9 | 0.60 | 319.6 | 0.55 |
| Q4_K_M tg128 at depth 2048 | 117.4 | 130.6 | 206.1 | 0.63 | 288.3 | 0.45 |
| Q4_K_M tg128 at depth 8192 | 63.6 | 67.5 | 116.4 | 0.58 | 225.8 | 0.30 |

Against llama.cpp's exact attention (fa 0), decode went from 0.52-0.59 of its speed (the
previous build, same session) to 0.58-0.66; prefill from 0.50 to 0.47. The previous round's
0.46-0.65 came from a busier session. The decode gap is now about 1.5-1.7x at every depth;
short-context decode is again bound by the chain of light steps (candidate 5), long context
by attention (`--attn flash` closes most of that: see below).

Quality (`examples/qmm_quality`, Qwen3-VL-4B 4-bit layers 0, 17 and 35: q_proj, o_proj and
down_proj on 16 rows of bf16 inputs: embedding rows, their q_proj outputs and their SwiGLU;
errors against an f64 computation over the exact weights `scale * q + bias`, in units of the
outputs' RMS). Old = v1 (bf16 weights, one chain), new = v2:
- the f32 accumulator before the output rounding: mean 6.0e-4 to 1.2e-3 (old) against 3.7e-8 to
  1.3e-7 (new), max 8.0e-3 to 1.9e-2 against 0.9e-6 to 6.0e-6: the old error was the bf16
  rounding of each weight, which v2 removes;
- the stored bf16 outputs: mean 1.17e-3 to 1.68e-3 (old) against 0.92e-3 to 1.12e-3 (new), max
  equal or lower in every layer (e.g. o_proj 1.56e-2 -> 1.16e-2); v2 is at the floor of rounding
  the exact value to bf16. 28-39% of the stored outputs change.
- Greedy decoding, 5 chat prompts x 100 tokens, before against after: 3 identical; 2 diverge
  late at near-equivalent tokens (char 425 of 442: "O(1)**" vs "O(1)" plus bold; char 86 of 300:
  "Why are they prime?" vs "Why they are prime:").
GGUF files with f32 activations change only through the segment fold (a shorter error chain);
not measured separately.

**Contract-level options** (the first two were decided and are implemented: the split-K round
above; the third is the opt-in flash attention).
- *Unrounded dequantised weights in fused kernels.* The contract defines `quantized_matmul` as
  `matmul(x, dequantize(w).T)`, so each w is rounded to the weight dtype before its FMA. Dropping
  that rounding (w in f32) measured 281 -> 238 us per layer (-15%) on the qmatvec ablation. It
  changes bits relative to the unfused graph. On GGUF files with a quantised embedding the
  activations are f32 (llama.cpp's activation dtype), so the rounding is already the identity:
  no bits and no speed change there. It matters for bf16/f16 activations (MLX affine models,
  GGUF files with an F16/BF16 embedding). The rounding sits in one place per kernel
  (`RX_QMV_FILL` for every matvec format, the tile loaders' `commit`).
- *Split-K for matrix-vector products* (pinned K segments, e.g. 256 = one K-quant super-block,
  each a chain from +0, folded in a pinned order) is how llama.cpp and MLX reach bandwidth in
  decode. After the GGUF round it is the main remaining lever for small models: a 0.6B token is
  a chain of about 15 steps per layer, 4 of them matvecs (q/k, o, gate/up, down: about 70 of
  about 210 us per layer at 144 tok/s), each dominated by its serial chunk steps (above). With
  256-element segments a K = 1024 output becomes 4 independent 4-chunk chains plus a 4-term fold:
  est. 13.8 -> ~5 us and 23 -> ~7 us per matvec, so est. +25-35% 0.6B decode (about 180-195 tok/s
  on Q8_0). Prefill speed is not limited by the chain (M x N independent outputs); the tiled
  core's 16-wide k tiles divide 256, so a per-segment accumulator fits its k loop. It is a new,
  pinned summation order per output.
- *Online-softmax (flash) attention*: llama.cpp's fa 1 vs fa 0 decode at depth 8192 is 228 vs
  119 tok/s on the same file. **Done as an opt-in mode** (`--attn flash`, `AttnImpl::Flash`; see
  "Flash attention (opt-in)" below). It is T2 in its own right, not T1.

**Flash attention (opt-in).** A separate, pinned definition (docs/FP_CONTRACT.md, "Flash attention
(opt-in)"): an online softmax over 32-key blocks inside 128-key segments, segment partials merged
in key order, so decode can split long contexts over segments without leaving the contract
(GPU == CPU, deterministic, cached decode == prefill). Default attention is unchanged.
- Kernel (`bench_flash`, one call, H 32 / Hkv 8 / D 128 bf16, Tq 1, GPU us min): exact vs flash
  26 / 28 (Tk 64), 46 / 40 (512), 113 / 46 (2048), 390 / 105 (8192). Prefill is slower than exact
  (Tq = Tk = 512: 790 / 990; 2048: 6100 / 9200): one threadgroup per 8 rows re-reads K/V, where
  the exact prefill uses the 64x64 tiled matmul.
- What mattered (all same bits): 128 threads with one key and one dim per thread (256 threads
  loaded every K row and V element twice); K/V loads batched ahead of the chains; full blocks run
  every row's chain without predicates (skipped rows restored after), which with the per-FMA
  threadgroup reads of p removed was the largest step (8k: 250 -> 130 us); the combine loads each
  batch of 8 partials before its merges (8k: 130 -> 105 us). No gain: 4-element vector K reads,
  32-element K batches, float4 reads of p (register pressure: slower), 16 or 4 rows per prefill
  threadgroup.
- Decode, tok/s, medians of 3 interleaved runs (`bench_decode <model> 64 <depth> --attn ...`,
  64 steps after a prefill of `depth`; the GPU was busier than for the table above, so absolute
  numbers are lower than there; compare within a row). llama.cpp: `llama-bench -p 0 -n 64 -r 3
  -d 0,2048,8192 -fa 0,1`, medians of `samples_ts`, two runs in the same session (first / second).

| tok/s | exact | flash | flash / exact | llama.cpp fa 0 | llama.cpp fa 1 |
|---|---|---|---|---|---|
| Qwen3-VL-4B 4-bit, depth 0 | 45.0 | 45.3 | 1.01 | | |
| Qwen3-VL-4B 4-bit, depth 2048 | 38.6 | 43.5 | 1.13 | | |
| Qwen3-VL-4B 4-bit, depth 8192 | 24.8 | 38.5 | 1.55 | | |
| Qwen3 0.6B Q8_0 GGUF, depth 0 | 68.7 | 70.6 | 1.03 | 179 / 200 | 234 / 187 |
| Qwen3 0.6B Q8_0 GGUF, depth 2048 | 59.1 | 65.8 | 1.11 | 121 / 128 | 178 / 156 |
| Qwen3 0.6B Q8_0 GGUF, depth 8192 | 40.7 | 56.3 | 1.38 | 70 / 74 | 143 / 134 |

  At 8k flash removes most of the attention cost (GGUF: 24.6 -> 17.8 ms per token); what is left
  of the gap to llama.cpp is the matvecs (candidates 2, 5, 6).
- Quality (`flash_quality <model> 100`, 5 chat prompts, 100 greedy tokens each; KL over the
  exact run's tokens, teacher-forced). Qwen3-VL-4B (bf16 activations): identical greedy prefix
  113 / 500 tokens (5 to 40 per prompt), teacher-forced top-1 agreement 488 / 500, KL(exact ||
  flash) mean 2.1e-3 nats, max 0.16. The 0.6B GGUF (f32 activations): 500 / 500 identical, KL
  mean 1.7e-11. In bf16 the gap is bf16-sized: default attention rounds p to bf16 before P·V
  (the unfused graph's rounding) and flash keeps p in f32, so neither is the "reference" for the
  other; which is closer to an f32 forward was not measured.
- Open: prefill speed (a tiled flash prefill on the matmul core), autodiff (refused in v1),
  Tq <= 4 decode with very short contexts is at par, not faster (one segment, few threadgroups).

**Dense matrix-vector round** (`matvec.metal`; no contract change). Before it, dense matmuls with
M = 1 ran the 64x64 tiled kernel (one useful row of 64): Qwen3.5-9B (bf16) decode spent 96% of its
GPU time there (`bench_decode --profile`, 186 ms per token: fused matmuls 165.6 ms, the head
14.0 ms, elementwise 3.3, RmsNorm 1.3, recurrences 0.36, attention 0.36). The new schedule keeps
one FMA chain per output in k order from +0 (no split-K, so only the N outputs and M <= 4 rows
run in parallel): a threadgroup owns 32 columns; 256 producer threads stage 256-byte k tiles of
each weight column (coalesced 16-byte reads of W stored [N, K], read as W.T in place) and x into
a double-buffered threadgroup tile, while 32 consumer lanes run one column's chain each
(`matvec1`, M = 1; `matvec4`, M = 2..4). It is also a fusion head (`HeadKind::Matvec1/4`).
Bits: logits hashes unchanged (9B, 0.8B, 4B 4-bit), `tests/matvec.rs` (matvec == tiled == CPU),
5 kernel mutants caught (FP_CONTRACT.md, "Matmul").

| bf16, M = 1, us (min) | 12352x4096 | 24576x4096 | 4096x12288 | 4096x4096 | 1024x4096 | 248320x4096 |
|---|---|---|---|---|---|---|
| tiled | 954 | 1675 | 1932 | 634 | 576 | 14305 |
| matvec | 139 (728 GB/s) | 281 (717) | 180 (560) | 57 (591) | 40 (209) | 2575 (790) |

- Practical peak: the head reaches 790 GB/s (a 2 GB row sum: 723 GB/s), so wide layers are at the
  bandwidth bound. Narrow ones are bound by the chain: a consumer step costs about 8.7 ns (K = 4096
  with N = 32: 36 us), against 3.1 ns for a bare register FMA chain, so K = 4096 takes >= 36 us and
  K = 12288 >= 107 us whatever N is. M = 4 (`matvec4`): 1.2-1.5x the M = 1 time.
- What mattered: dedicated producers. With every thread both loading and chaining, the consumers
  waited on their own loads each tile (1.25-1.5x the time at K = 4096 and 12288). Neutral or slower
  (same bits): register prefetch 2-4 tiles ahead, 16 or 64 columns per threadgroup (64: -5 to -7%
  for N >= 12288, +10 to +34% for N = 4096), 128 producers (9B decode 26.5 vs 26.5 tok/s), 512, a
  [k/V][col][V] tile, software-pipelined or batched threadgroup reads in the chain.
- Decode (interleaved, medians, logits hashes identical before and after): Qwen3.5-9B 5.3 -> 26.6
  tok/s (188 -> 37.6 ms); Qwen3.5-0.8B 26.2 -> 89 tok/s; Qwen3-VL-4B 4-bit 94.4 -> 94.3 (no dense
  matmuls on its decode path). 9B profile after: matvecs 29.7 of 36.3 ms (layers 25.2, head 4.5:
  about 530 GB/s over 15.9 GB), elementwise 3.4, RmsNorm 1.3. llama.cpp on its own bf16 GGUF of
  the 9B, same session: tg64 41.4 / 42.1 tok/s, so 0.64x (from 0.14x). Epilogue fusion: every
  layer matvec heads a fused region; with heads disabled the same ops join neighbouring regions
  (1055 vs 1054 dispatches), no measurable change.
- Weight relayout at load (output-major blocks) was not built: the staged tiles already read
  whole 128-byte lines and the wide layers sit at the practical peak; a relayout would need a
  rewritten copy (the 9B is memory-mapped, 10.3 GB footprint) and cannot shorten the chains.
- Left on the table: (1) T2-safe: the consumer step (8.7 vs 3.1 ns), which would move K = 4096 /
  12288 layers to the bandwidth bound; (2) a contract change: dense split-K with the quantised
  family's pinned 256-element segments and left fold (chains of 256: every shape bandwidth-bound,
  est. matvecs 29.7 -> ~21 ms, 9B ~33 tok/s; prefill pays one more accumulator, -2 to -7% as for
  quantised; every dense model's bits change). Not done: the user's decision.

## Portability: M1 to M5
Every measured FP fact (flush-to-zero with tininess before rounding, correctly rounded
`sqrt`/`rsqrt`, the conversion behaviour) is a property of the hardware, established on an M3
Ultra. Claim support only for chips that have a committed baseline.
- Run `scripts/fp-baseline.sh [--tests]` on one machine per family: M1/M2 (Apple7/8), M4
  (Apple9), M5 (Apple10). A rented cloud Mac for an hour is enough. Commit the
  `docs/fp-baselines/*.txt` it writes.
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
- **Python/other bindings (if ever added):** the binding layer might want async; that sits
  outside the core library.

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
