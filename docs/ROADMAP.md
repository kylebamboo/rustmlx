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

Left:
- Other k-quants (Q5_K, Q3_K, Q2_K). Stacked q/k/v for GGUF layers (fewer dispatches; bits unchanged).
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
- Tests (`tests/lora.rs`): B = 0 identity on six synthetic model kinds (dense f32/bf16, Qwen2 with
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

Measurements (M3 Ultra, synthetic prompt, 16 decode steps; other agents shared the GPU, so +-15%):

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
FULL128K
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
- Command-buffer batching and encoder reuse.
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
