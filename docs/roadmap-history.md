# Roadmap History

Completed milestones, moved out of [ROADMAP.md](ROADMAP.md), which keeps only current status,
remaining work and future directions.

Parts:
- **This file:** [Phases 0–6](#done) (FP contract, array runtime, core primitives, owned RoPE,
  deterministic attention & MLX quantised matmul, zero-copy safetensors & BPE tokenizer,
  compile/fusion + autodiff, pool eviction, zero-copy CPU view design notes);
  [From exact runtime to practical alternative](#from-exact-runtime-to-practical-alternative) (the four
  capabilities: table, order, starting point); [Wave 2](#wave-2-iq3-quants-mixtral--phi-4-bert--wordpiece-and-c11--python-bindings-done),
  [Waves 3–4](#wave-34-new-architectures-steering-multi-slot-http-serving--14x-kernel-sprint-done),
  [Wave 5](#wave-5-t1-qmv-split-native-mla-deepseek2--glm-47-flash--glm-53-speculative-decoding--shader-lint-done),
  [Wave 6](#wave-6-serving-parity-niche-gguf-quants--multi-model-router-done);
  [Native MLA](#native-mla-multi-head-latent-attention--done);
  [Dual-mode execution](#dual-mode-execution-t1-fast-vs-t2-exact);
  [Hybrid linear attention v1](#hybrid-linear-attention-qwen35-v1-done).
- **[roadmap-history-capabilities.md](roadmap-history-capabilities.md):** [GGUF (item 1)](roadmap-history-capabilities.md#gguf-item-1-file-config-tokenizer-quantised-types-quantiser),
  [LoRA / QLoRA (item 2)](roadmap-history-capabilities.md#lora--qlora-item-2), [Long context (item 3)](roadmap-history-capabilities.md#long-context-item-3)
  with the [pre-Flash KV-cache & q8 quality log](roadmap-history-capabilities.md#long-context-v1-kv-cache--q8-quality-log),
  [Mixture of experts v1](roadmap-history-capabilities.md#mixture-of-experts-v1-frozen-experts-done) with the
  [v1 merge & open-issue log](roadmap-history-capabilities.md#mixture-of-experts-v1-merge--historical-open-issue-log).
- **[PERFORMANCE.md](PERFORMANCE.md):** M3 Ultra benchmark logs and T2-safe kernel rounds:
  [decode speed (pulled ahead of Phase 5)](PERFORMANCE.md#decode-speed-pulled-ahead-of-phase-5),
  [prefill speed](PERFORMANCE.md#prefill-speed),
  [performance analysis (T2-safe optimisations, first llama.cpp baseline)](PERFORMANCE.md#performance-analysis-t2-safe-optimisations-first-llamacpp-baseline)
  (split-K round, Flash attention opt-in sweeps, dense matrix-vector round).

---

## Done

- **Phase 0: FP contract.** `docs/FP_CONTRACT.md`, `reference::ops`, `fpcheck` baseline.
- **Phase 1: array runtime.** Lazy `Array` graph, explicit devices, single-command-buffer
  `eval`, buffer pool, bit-identical GPU and CPU streams, leak accounting.

## Phases 2–6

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


---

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
- Kernel tuning: matmul now 7.4–9.3 TFLOP/s (8x4 tile core; was 1.8–2.7). Headroom inside T2
  (tile grid, fusion, split-K): [MATMUL_TUNING.md](MATMUL_TUNING.md). Measure MLX before claiming a ratio.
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

## From exact runtime to practical alternative

These four capabilities are what make rustmlx a practical choice for real users rather than an
interesting exact runtime. They take priority over everything below except work already in flight.
Each stays inside the existing contract: the reference defines the bits, kernels and fusion are
accepted only when the bit-exact gate passes, and any change of summation order is documented in
`docs/FP_CONTRACT.md` (as the batch-shared weight-gradient rule was).

| Capability | Done looks like | Status vs llama.cpp (M3 Ultra) |
|------------|-----------------|--------------------------------|
| **Quant compatibility** | Load GGUF & safetensors and dequantise with an exact, reference-checked formula (`GPU == CPU` 0-ULP); quantise & collect `imatrix` natively. | **Done:** 25 GGUF types (`F32`/`F16`/`BF16`, `Q8_0`, `Q6_K`..`Q2_K`, `Q5_1`..`Q4_0`, `IQ4_NL`/`XS`, `IQ3_S`/`XXS`, `IQ2_S`/`XS`/`XXS`, `IQ1_S`/`M`, `TQ1_0`/`TQ2_0`, `MXFP4`; `NVFP4` refused), multi-shard GGUF, 4 tokenizer families, native `imatrix` + `llama-quantize`-identical export. |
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

## Wave 2: IQ3 quants, Mixtral & Phi-4, BERT / WordPiece, and C11 / Python bindings (done)

- **`IQ3_XXS` & `IQ3_S` GGUF quant decoders** ([fp-contract/quant.md](fp-contract/quant.md), `reference::gguf::iq3`, `gguf_iq3.metal`):
  pinned `IQ3XXS_GRID[256]` and `IQ3S_GRID[512]` D4-lattice codebooks and parity-derived `ksigns_iq2xs` sign masks, repacked to 32-bit word planes (`pad = 2`) with all 36 dense + MoE Metal pipelines per format. Verified 0-ULP bit-identical to `llama.cpp`'s `dequantize_row_iq3_xxs` / `dequantize_row_iq3_s` (`libggml-base.dylib`) and across `GPU == CPU` inference + QLoRA training.
- **Mixtral & Phi-4 model loaders** ([FP_CONTRACT_MIXTRAL_PHI4.md](FP_CONTRACT_MIXTRAL_PHI4.md), `nn/mixtral_phi.rs`, `gguf/{model,moe}.rs`, `tests/mixtral_phi4.rs`):
  - **Mixtral (`MixtralForCausalLM` / `llama` MoE):** SafeTensors HF per-expert `block_sparse_moe.experts.{0..E}.w{1,3,2}` (dense & MLX 4/8-bit), `switch_mlp`, and HF v5 `experts.gate_up_proj`; GGUF `llama` stacked `ffn_{gate,up,down}_exps.weight` and legacy split `blk.{i}.ffn_{gate,up,down}.{0..E}.weight` (with `llama.feed_forward_length` direct per-expert width and `norm_topk_prob = true`).
  - **Phi-4 (`Phi3ForCausalLM` / `phi3`):** SafeTensors fused `self_attn.qkv_proj` (`[Q + 2·KV, D]`) and `mlp.gate_up_proj` (`[2·I, D]`), plus GGUF `general.architecture = "phi3"` (`blk.{i}.attn_qkv` unpermuted NeoX RoPE, `blk.{i}.ffn_up` split into gate + up; LongRoPE `rope_factors_{long,short}.weight` refused fail-closed).
- **BERT & `nomic-bert` bidirectional encoders + WordPiece tokenizer** ([FP_CONTRACT_BERT.md](FP_CONTRACT_BERT.md), `rustmlx::bert`, `tokenizer/wordpiece.rs` + `wordpiece_load.rs`, `tests/bert.rs`):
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
  - `rustmlx serve`: zero-crate OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/rerank`), Anthropic (`/v1/messages`), and Ollama (`/api/*`) server with cross-slot CoW `RadixPrefixCache`, lazy-activated JSON Schema & GBNF Grammar PDA ([FP_CONTRACT_GRAMMAR_MASK.md](FP_CONTRACT_GRAMMAR_MASK.md): unified-memory zero-CB masking, 64-entry SHA-256 `GrammarCache`, forced-token batched fast-forward), native tool calling (Qwen, Qwen4, Llama, Gemma 4, DeepSeek, GLM, Mistral, generic polyfill), O(1) incremental UTF-8 stream detokenization, `llama.cpp`-order extended Philox sampler chain ([FP_CONTRACT_SAMPLING_EXT.md](FP_CONTRACT_SAMPLING_EXT.md)) with GPU basic fast-path & `GUMBEL_MAX_UPPER` `0-ULP` pruning (`45.4 ms -> 0.28 ms`), and Prompt-Lookup + Qwen4 MTP speculation.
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

## Wave 6: serving parity, niche GGUF quants & multi-model router (done)

- `rustmlx serve` ([SERVE_REFERENCE.md](SERVE_REFERENCE.md)): `/v1/responses`, draft-model speculative decoding, per-request multi-LoRA (`--lora`, GGUF LoRA, `/lora-adapters`) and control vectors, slot save/restore + disk prompt cache + `--context-shift` ([SERVE_PERSISTENCE.md](SERVE_PERSISTENCE.md)), 8 tool-call formats, and the single-GPU multi-model router (`-m ALIAS=PATH`, `--models-config`; [SERVE_ROUTER.md](SERVE_ROUTER.md)).
- GGUF: `MXFP4` (T2 + T1), `IQ1_S`/`IQ1_M`/`TQ1_0`/`TQ2_0` (T2), `gpt-oss`; quantiser `Q4_K_S`, `Q3_K_L`, `MXFP4_MOE` and per-tensor overrides.

## Native MLA (Multi-head Latent Attention) — done

Shipped in Wave 5 (`deepseek2`, `kimi_k2`, `glm4_moe_lite`, `glm_moe_dsa`; see Wave 5 above). Absorbed `W_uk`/`W_uv` attention operates directly on the compressed single-head latent KV cache (`[B, 1, cap, d_c + d_r]`, 576 scalars/tok/layer vs 2048 for GQA-8 or 32768 for MHA-128), with `0-ULP` `GPU == CPU` under `--exact` (`Prim::MlaAttention`) and T1 `simdgroup_matrix` FlashMLA prefill + single-pass `vec4` Split-K decode under `ExecMode::Fast`.

## Dual-mode execution (T1 Fast vs T2 exact)

Moved from ROADMAP "Portability: M1 to M5".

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

## Hybrid linear attention (Qwen3.5; v1 done)

Qwen3.5 decoders (Gated DeltaNet + gated attention) run bit-exactly on both streams, states in the KV
cache. Tests, real-model results and open issues: [LINEAR_ATTENTION.md](LINEAR_ATTENTION.md), "Status and
results". Dense bf16 decode: 9B 26.6 tok/s with the matvec schedule (llama.cpp 42). Rule: the recurrence is the only
schedule; a faster prefill needs a proof of identical bits (FP_CONTRACT_LINEAR_ATTENTION.md).
