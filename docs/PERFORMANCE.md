# Performance Measurements & Kernel Tuning Log

Extracted from [ROADMAP.md](ROADMAP.md) per [FILE_SIZES.md](FILE_SIZES.md) so benchmark logs and A/B kernel measurements live in one dedicated single-read reference.

The rustmlx vs llama.cpp matrix (prefill 512/4096, decode at 64/8k/32k on every local model, MLA decode profile) is in [PERFORMANCE_MATRIX.md](PERFORMANCE_MATRIX.md).

---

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


---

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
prefill, so ROADMAP item 4 ("within about 1.5-2x"; now met: [roadmap-history.md](roadmap-history.md#from-exact-runtime-to-practical-alternative)) is not met yet on GGUF files. The GGUF matvec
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
| 5 | Fused residual-add + RMSNorm, q/k-norm + RoPE (decode) | after #11, decode is a chain of about 15 barrier intervals per layer; these fusions remove 3-4 light steps per layer (measured 3.3-5 us each as dependent steps), est. 5-8% of a 0.6B token, less on 4B | low: the fused kernel must keep the 256-thread tree; fused == unfused tests | medium (new primitives in nn.rs, which the KV-cache work is editing) | norm part done (MATMUL_TUNING) |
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
  26 / 28 (Tk 64), 46 / 40 (512), 113 / 46 (2048), 390 / 105 (8192). Prefill: a register-tiled
  schedule (same bits), 20% faster in bf16 and 6-8% in f32 than the first 8-row one; Qwen3-8B
  Q4_K_M at 128k (YaRN, chunk 2048) 73 tok/s (needle found; interim f32 tile slower than the final
  one) vs 26 for exact before its prefill fix, ~100 after it (MATMUL_TUNING.md, "Flash").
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
- With a window or q8 cache (FP_CONTRACT_FLASH_KV.md): 8B decode 1.35x (window) / 2.7x (q8, 32k) exact's.
- Open: prefill speed vs llama.cpp fa 1 (3.1x at 128k), autodiff (refused in v1),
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
  bandwidth bound. Narrow ones are not chain-bound in decode (the 8.7 ns "step" is a tile period;
  [MATMUL_TUNING.md](MATMUL_TUNING.md#decode-matrix-vector-narrow-layers)). M = 4: 1.2-1.5x M = 1.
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
- Left on the table: (1) T2-safe: the narrow layers' gap to 790 GB/s (about 1 ms per 9B token;
  no schedule tried closes it, MATMUL_TUNING.md); (2) a contract change: dense split-K with the
  quantised family's pinned 256-element segments and left fold (chains of 256: every shape
  bandwidth-bound, est. matvecs 29.7 -> ~21 ms, 9B ~33 tok/s; prefill pays one more accumulator,
  -2 to -7% as for quantised; every dense model's bits change). Not done: the user's decision.


### Muse Glimmer 1.5 30B (Q4_K) decode, December 2026

M3 Ultra, `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (15.7 GB, 52 layers, 3:1 SWA), `--attn flash`, default
Fast tier. Measured with `rustmlx bench-decode <file> 64 <context> --attn flash [--timeline|--profile]` on an
idle GPU (the machine's GPU state drifts by about 5% between sessions: compare only interleaved A/B runs).
The reference is llama.cpp master (Metal, flash attention on) on the same file, `llama-server` timings.

| Decode, tok/s | 64 tokens | 8k | 32k |
|---|---|---|---|
| rustmlx before (d774295, A/B session) | 24.7 | 24.8 | 22.2 (other session) |
| rustmlx after the T1 short-context decode attention | 26.4 | 24.8 | 22.3 |
| llama.cpp | 35.1 (16 tokens) | 31.4 (5.6k) | 28.7 (21k) |

Where a 36-40 ms token goes (profile of one step, per-node command buffers, 793 dispatches in 14 command
buffers, plan cache 100% hits, no gaps between command buffers):

| Class | ms per token | Share | Note |
|---|---|---|---|
| Q4_K matvecs (qkv+gate, o, down, lm_head) | 17.2 | 42% | per layer 74 / 38 / 162 us; lm_head 1.39 ms |
| fused gate/up + SwiGLU | 15.6 | 40% | 297 us per layer, 503 GB/s |
| decode attention | 3.7 -> 1.3 | 9% -> 3% | 71 us per layer at 64 keys before (T2 flash decode), 17-25 us after |
| norms, residuals, RoPE, KV write, gate | 5.4 | 14% | about 10 small dispatches per layer |
| host | about 1 | 2% | 0.2 ms graph build, 0.9 ms from the last GPU end to the wait returning |

Achieved bandwidth per weight read (`examples/bench_muse_decode.rs`, synthetic Q4_K weights cycling through a ring of
2-40 distinct copies per shape (1.5 GB, so cold weights), 1 s GPU warm-up, min of 200; a cold ring and a single
repeated weight give the same numbers, the weights are far larger than the system cache):
qkv 439 GB/s, o 400, gate/up 510, down 461, lm_head 544. The same shapes in llama.cpp's
`kernel_mul_mv_q4_K_f32` (a small ggml program over its built libraries, 40 distinct weights per shape, concurrency
off): qkv 553, o 472, gate+up 671, down 609, lm_head 711 GB/s, so its matvecs take 23.8 ms of the 28.5 ms token
against our 31.6 ms of 36-40: the whole 33 tok/s gap is the matvecs (6-8 ms) plus small dispatches (about 2 ms).

Findings (checked, not guessed):
- The head path is lean: one `t1_gguf_mm` of 1.39 ms for the 202048 x 6656 head (no dequantised copy), the softcap is
  one fused elementwise node (11 us), one argmax, one 4-byte readback; the embedding gathers and dequantises one row.
- The T1 decode attention was gated on 256 visible keys; under that the T2 flash decode ran at 46-77 us per call.
  Lifting the gate (T1, not 0-ULP) saved 2.5 ms per token at 64 tokens of context; at 8k and 32k nothing changes
  (every layer already took it).
- The matvec shortfall is the weight layout, not the arithmetic. A Q4_K kernel rewritten with llama.cpp's access
  pattern (one 16-byte QS load and one scale/min pair per lane, nibbles to floats by byte, `d*sc*sum(q*x) - dmin*m*sum(x)`)
  runs exactly as fast as the current one on the repacked planes (73.8 / 38.4 / 161.8 us for qkv / o / down; 1264 us
  for lm_head, -9%). With the QS words and the 16-byte superblock header adjacent in one array (144-byte
  blocks as in the file) the same kernel is 15-20% faster at equal bytes (qkv 70 -> 63 us, o 36 -> 29.5, down 137 -> 120,
  lm_head 1142 -> 993 us on 7/8 of the rows), and loading the header plane through threadgroup memory recovers about
  half of that (down 162 -> 143, lm_head 1300 -> 1195). Removing the header loads altogether speeds lm_head by 24% for
  11% fewer bytes: the second stream per row (two address streams per output row, headers in 16-byte pieces) is what
  costs bandwidth. A weight relayout for Q4_K was the next lever; it is done (interleaved rows,
  36.7 -> 33.5 ms GPU per token; Q5_K and Q6_K followed, +47 to +75% and +12 to +32% matvec GB/s): [QUANT_LAYOUT.md](QUANT_LAYOUT.md). Caveat on the prototype figures above: the
  "7/8 of the rows" runs re-read one cached row, so they overstated the gain; the real kernel gains 10 to 18 %.
- Tried and discarded (slower or equal): 4 to 16 rows per simdgroup, 1 to 8 simdgroups per threadgroup, one-iteration
  weight prefetch (register spills: down 162 -> 253 us), header words shuffled between lanes (down 162 -> 190), a
  grouped-query decode kernel with one simdgroup per 4 query heads (the cache is read 4x not 16x, but at 2048 keys
  107 us against 39 us: the serial per-key chain of 16 keys per split costs more than the saved loads).
- Decode-path numerics of the T1 short-context attention (`examples/decode_logits.rs`, real file, 300 teacher-forced
  single-token decode steps over 16 to 316 keys, full-vocabulary KL of the new build against d774295): top-1 equal
  on 299 of 300 steps, mean KL 9.1e-6 (7.0e-6 over the first 150 steps, which are the ones below 256 keys; the later
  ones carry the earlier cache rows), max 3.1e-4. The same comparison of d774295 against itself is exactly 0 (the Fast
  tier is deterministic), so the whole difference comes from the kernel change.
- Speculation (n-gram, `--draft`) was not run in this round.

The fused norm pairs and the attention-gate fold of Muse decode (36.7 -> 31.1 ms with the Q4_K layout) are in
[MUSE_DECODE_FUSION.md](MUSE_DECODE_FUSION.md).

## More notes

Memory (Q4_K weights used in place), gpt-oss prefill measurement notes and the GLM-4.7-Flash MLA decode work: [PERFORMANCE_NOTES.md](PERFORMANCE_NOTES.md).
