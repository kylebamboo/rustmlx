# Roadmap History (Completed Phases 0–6)

Completed milestone notes extracted from [ROADMAP.md](ROADMAP.md). Active items and future architecture directions remain in [ROADMAP.md](ROADMAP.md).

---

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

## Long-context v1 KV-cache & q8 quality log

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

## Mixture of experts v1 merge & historical open-issue log

*(Moved from [ROADMAP.md](ROADMAP.md); subsequent rounds landed fused MoE routing + gate/up/SwiGLU decode, packed 3-D & PEFT 2-D MoE LoRA/QLoRA, single-dispatch `GatherMatmulDw` backward, and GGUF/SafeTensors loaders for `qwen35moe`, `qwen4exp`, `gemma4`, `inkling2`, `llama4`, and `mixtral`.)*

- **v1 attention-only LoRA merge notes:** `Block.attn` stacked `Projections::Fused` vs `Separate`; `Block.mlp` became `FeedForward::{Dense(Mlp), Moe(Box<SparseMoe>)}`; adapter gradients flowed through MoE layers via `gather_matmul` / `gather_qmatmul` x-VJP and `f32` routing weights.
- **v1 open-issues snapshot (since resolved except router aux-loss training):**
  - Decode routing chain (`RouteTopK` + `RouteWeights`) and `gather_{gguf_}qmatvec_swiglu` fused.
  - GGUF MoE extended across `qwen3moe`, `qwen2moe`, `qwen35moe`, `qwen4exp`, `gemma4`, `inkling2`/`inkling2_loop`, `llama4`, and `llama` Mixtral (stacked `_exps` and legacy split `ffn_{gate,up,down}.{e}.weight`).
  - Expert LoRA/QLoRA (`--targets attn+experts` / `attn+shared-expert`) and bucketed `GatherMatmulDw` backward landed ([FP_CONTRACT_MOE_LORA.md](FP_CONTRACT_MOE_LORA.md)).
  - Still out of scope: router auxiliary load-balancing loss training.

## Much later: tensor parallelism

Start only once there is a concrete multi-machine target (an M3 Ultra's two dies appear as one `MTLDevice`, so multi-device means several Macs over Thunderbolt or Ethernet via `std::net`, zero dependencies):

- **Sharded weights:** column- and row-parallel linear layers and per-head attention shards, loaded zero-copy per rank.
- **Local compute stays T2:** each rank's matmul and attention are the existing single-device kernels, unchanged.
- **Deterministic all-reduce:** a primitive whose reduction order (fixed binary tree in rank order) is specified in `reference`, independent of packet arrival order.
- **Same model:** lazy graph plus explicit `eval`; communication is a graph node, not hidden global state.

