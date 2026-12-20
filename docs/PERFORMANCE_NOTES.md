# Performance notes (December 2026)

Short measurement notes split out of [PERFORMANCE.md](PERFORMANCE.md) to keep it under the doc size cap.

## Fast flash prefill, D = 64 / 128 (December 2026)

Profile of an 8192-token Qwen3-8B Q4_K_M prefill (`bench-prefill --trace`, quiet machine, 12.97 s GPU): `t1_gguf_mm` 62 %
(14 TFLOP/s on the big shapes), `t1_flash_attn` 34 % (4.4 s, 4.1 TFLOP/s: the matmuls ran 3x faster per FLOP). The old kernel
did not recompute scores, but it moved every S and P tile through threadgroup memory, split K / V loads into two scalar
64-column slices (four barriers per 32 keys) and rescaled O through a store / scale / load round trip.
The new kernel (`t1_attn_flash_prefill`, D in {64, 128}) keeps S in registers: the online softmax runs on each lane's
fragment elements (row max and sum by shuffle-xor over lane bits 0 and 3), P is written straight into half fragments for P V,
K / V tiles load with vec4 (scalar when the element offsets are not 4-aligned) over the whole head dim, and O is rescaled
by `diag(alpha) * O` as a matrix multiply, skipped when no row max moved (writing accumulator elements through
`thread_elements()` made the kernel 3x slower; reading the S fragment is cheap). Fast tier only; reduction tree: per row,
float32 fragment MMA over 8-column steps, key blocks of 32 in order, row sum accumulated per lane then summed over the four
lanes of the row. `bench_flash --fast` (32 heads, 8 kv heads, D 128, f32 Q, bf16 KV, Tq 2048): Tk 2048 3.6 -> 10.1 TFLOP/s,
Tk 8192 3.5 -> 9.0. End to end (`bench-prefill`, Qwen3-8B Q4_K_M, 2 interleaved passes, +-3 %): 8192 tokens 13.0-13.7 -> 10.2-10.4 s
(600-629 -> 785-806 tok/s), 512 tokens 838-864 -> 858-882. `decode_logits` after a 3000-token prefill, 100 teacher-forced
steps against the previous build: top-1 100/100, mean KL 8.7e-6, max KL 7.6e-5.

### Prefill GEMM: what was tried and did not pay (same session)

After the attention change `t1_gguf_mm` is about 80 % of an 8192-token Qwen3-8B prefill, at 15 TFLOP/s on `bench_gguf_mm 2048 30
"gate+up"` (the Q4_K, Q5_0 and Q8_0 gate+up shapes of Qwen3-8B, added to its list): **the same 15 to 15.6 for all three, so the
dequantisation is not the limit** (dense bf16 on the same example: 13.5). Tried, each bit-identical to the shipped kernel
(logits hash unchanged) and measured interleaved with it, shared GPU (browsers were running; +-3 %): (1) software-pipelined
K loop, loads of tile t issued before the MMAs of tile t - 1: +2 to +3 % at 512 and 8192 tokens, inside the noise, not kept;
(2) 128 x 64 tile (BM = 128, 8 SGs of 32 x 32): -1 to -4 %; (3) 64 x 64 with 4 SGs of 32 x 32 (BK = 32, 128 threads, the
tile shape of `mm32` at 64 rows): +1.6 % (Q4_K) to +7 % (Q8_0, Q5_0) in two of three rounds; (4) 64 x 128 tile (BK = 32):
+2.5 %; (5) dropping the 16 KiB f32 epilogue tile for a 256-byte staging tile per simdgroup (smaller threadgroup memory):
no change. None is the 20 to 30 % the 512-token gap needs, and A re-read traffic (f32 activations, 384 N tiles each
re-reading the row tile) is not the limit either (halving it by 128-wide N tiles gave 2.5 %). What is left is the MMA
issue rate of this kernel structure itself (an `simdgroup_half8x8` MMA microbenchmark was not written; it would tell
whether 15 TFLOP/s is the hardware ceiling of half operands on M3 Ultra or a scheduling limit).

## Fast flash prefill, D = 256 / 512 (December 2026)

`t1_attn_flash_prefill_wide` (Gemma 4 SWA layers at D 256, global layers at D 512, Inkling) moved to its own file
`flash_attn_wide_t1.metal` and got the same treatment as the D 64 / 128 kernel, adapted to its simdgroup layout (2 query row
blocks x NSG_D simdgroups, O split over output dims). S = Q K^T is now split over keys instead of over the head dim: each
simdgroup multiplies its 8 Q rows by two 8-key tiles over the whole head dim, so the scores stay in registers; the row max is a
shuffle-xor max and a 2-to-4 slot exchange through threadgroup memory that rides on the last K chunk's barrier (no `Ss` store,
no per-row `simd_max` / `simd_sum` loops, no store / scale / load rescale of O: `diag(alpha) * O` is a matrix multiply, skipped
when no row max moved). P goes to half fragments and then to a small `Ps` tile (P V is split over output dims, every simdgroup
needs all keys of its rows); the row sums are per-lane partials reduced once in the epilogue. K / V tiles load with vec4, or
scalar when the Q / K / V offsets or the kv head stride are not 4-aligned (before, D >= 256 with such a view left the Fast
kernel for the exact path; now it takes the scalar staging). D 512 uses 64-key tiles (256 threads, 4 threads per row) so that
a Q fragment load feeds two MMAs: with 32-key tiles and one key tile per simdgroup it was 8 % slower than the old kernel at
10k keys. Tried and dropped: Q fragments kept in registers for the whole kernel (D 256: 2.8 TFLOP/s, D 512: 1.4, spills),
64-key tiles at D 256 (no gain: 9.7 / 10.2 against 9.9 / 10.1).
`bench_flash --fast --flash-only` (32 heads, 8 kv heads, bf16, Tq 2048, load average 4 to 7, build before / after interleaved,
repeat runs within 1 %): D 256 Tk 2048: 7.67 -> 6.93 ms (8.9 -> 9.9 TFLOP/s), Tk 10240: 64.0 -> 61.1 ms (9.7 -> 10.1); D 512
Tk 2048: 18.6 -> 16.3 ms (7.4 -> 8.4), Tk 10240: 162.6 -> 154.7 ms (7.6 -> 8.0). Attention is a small part of a Gemma 4 prefill
(about 15 % at 4096), so `bench-prefill` on Gemma 4 26B-A4B Q4_0 (two interleaved passes, 3 reps each, 60 s apart) moves by
1.5 to 3 %: 512 tokens 327.7-335.8 -> 325.1-325.8 ms GPU (1503-1539 -> 1547-1552 tok/s), 4096 tokens 2443-2555 -> 2407-2464 ms
(1583-1670 -> 1621-1700 tok/s). Quality: Gemma 4's MoE routing amplifies any change of bits, so `decode_logits` (3000 or 1500
prefill tokens, teacher-forced, 10 to 100 steps) against the previous build gives top-1 89 / 100 and 9 / 10 with mean KL 5e-2 and
6e-2, which is the noise floor of this model, not a kernel error: moving one norm weight element by one ulp (`DL_NUDGE=1`) in
the previous build gives mean KL 3.7e-2 and top-1 8 / 10 against itself, and the previous and the new build are equally far
from the Exact tier (KL 3.8e-2 and 4.8e-2). The kernel itself is checked against the exact attention in
`fast_t1_moe_attn` (D 256 / 512, causal, windowed, bidirectional, 600 tokens, sharp unit-scale scores, f32 / f16 / bf16,
aligned and unaligned views). Exact tier and CPU are untouched. Not measured: Inkling prefill (no D 512 model file run here).

## Memory: Q4_K weights used in place, 2026-12-19

Q4_K GGUF tensors are the file's own bytes and are used in place from the mapping ([MAPPED_WEIGHTS.md](MAPPED_WEIGHTS.md)),
not repacked. Interleaved runs of the builds before and after, shared machine (load average 8 to 13): Qwen3-8B Q4_K_M peak
footprint 5.62 -> 4.42 GB, max RSS 5.12 -> 1.46 GB, load 1.2 to 1.6 -> 0.7 to 1.1 s, decode 75.5 -> 76.1 tok/s (best of 4);
GLM-4.7-Flash UD-Q4_K_XL footprint 18.99 -> 4.09 GB, load 14 to 24 -> 4 to 7 s, decode 44 to 46 -> 46 to 51 tok/s. Greedy text
is identical on both tiers; the T1 decode matvec is within 1 to 3 % of the previous kernel (`bench_muse_decode`, Qwen3 shapes).

## gpt-oss (MXFP4 MoE) prefill, 2026-12-19 measurement note

`bench-prefill gpt-oss-120b-MXFP4.gguf 512,2048 1` printed 259 / 570 tok/s wall against llama.cpp's 1 189 / 1 158
(`llama-bench -r 3`), but the same lines report GPU time of 0.53 s / 1.72 s: 970 / 1 190 tok/s, level with llama.cpp at
2048 and 18 % behind at 512. The other 1.5 to 1.8 s of the wall time is outside the GPU work: one cold repetition on a
63 GB memory-mapped file (first-touch paging of the experts) and graph building; the 20B (12 GB) shows 0.30 s GPU in
0.36 s wall. Re-measure with `reps >= 3` (or a warm-up run) before comparing wall time. MXFP4 experts prefill through the
Fast-tier simdgroup path (`moe_mm_t1.metal`, `t1_moe_gguf_mm{32,64}_mxfp4`: dequantised to a half tile in threadgroup
memory, `simdgroup_half8x8` accumulate; `RX_T1_MOE_GGUF_INST(mxfp4, T1GgufMXFP4)`), not the vector path, which is what
decode uses (`moe_bucket_qmv_t1.metal`). Shapes (20B, from its GGUF): 24 layers, 32 experts with 4 active, hidden 2880, expert FFN 2880. Decode is the larger gap (80 vs 120 and 69 vs 99 tok/s, `--profile` of `bench-decode` is the
place to start: about 700 dispatches and 475 barriers per token on the 20B).

## MLA decode (GLM-4.7-Flash), December 2026

Fast-mode `M = 1` matmuls with N-contiguous weights (the absorbed `W_uk` / `W_uv`) and narrow K-contiguous ones
(MoE routers) run `dense_mv_t1.metal` instead of the exact-chain matvec (74 -> 11 us, 32 -> 13 us per node), and the
split-K MLA decode attention aims for 1024 workgroups: 51.5 -> 66.4 tok/s at 64 tokens, 40.8 -> 52.3 at 8k, 23.9 ->
27.6 at 32k, KL 6e-12 against the previous build. Details and the remaining attention gap:
[PERFORMANCE_MATRIX.md](PERFORMANCE_MATRIX.md).

The MLA decode attention at depth is a `simdgroup_matrix` kernel (`mla_decode_mm_t1.metal`: 8 heads per threadgroup,
each latent row loaded once per group and used as both K and V): GLM-4.7-Flash about 52 -> 55-57 tok/s at 8k and
27 -> 36 at 32k (64 tokens unchanged: the kernel is used from 4096 visible keys), per call 1.2-1.6x faster at 32k.
The kernel is bound by the matrix unit, the 16-byte loads and the staging round trip together; the variants that did
not help are in [PERFORMANCE_MATRIX.md](PERFORMANCE_MATRIX.md). `RUSTMLX_MLA_SCALAR=1` selects the scalar split-K kernel.

## Gemma 4 26B-A4B Q4_0: re-measurement and profile, December 2026

**The 0.48 decode cell at 32k was mostly an artifact.** `bench_matrix` prefills a 2^k-token prompt, which fills the KV cache
(`KvCacheConfig::rows_at`: powers of two up to 32768), so the first decode step reallocates and copies every layer's K/V (36.6 GB
live at 32k before the step, peak 44 GB) before it can write a row. That one-off stall (about 0.8 s at 32k, 0.25 s at 8k) was
averaged into the 256 steps: 45 tok/s at 32k against a steady 80. With the first step untimed (quiet machine, 3 runs, GPU
clock warmed): 98.3 / 93.6 / 80.4 tok/s at 64 / 8k / 32k, i.e. 0.82 / 0.83 / 0.86 of llama.cpp (120.5 / 112.2 / 93.7 in the matrix,
125.9 / 114.6 / 97.7 in a run during this work); prefill 1471 / 1424 tok/s at 512 / 4096, 0.75 / 0.72 (llama.cpp 1965 / 1968). A
real chat pays the stall once, when its context crosses a capacity boundary. `bench_matrix` now prints it (`first_step_ms`,
`first_step_peak_gb`). Growth now proceeds in 4096-row steps past 4096 rows (it doubled up to 32768 before), which cut the
transient memory but not the copy cost, which is proportional to the cache:

| first decode step after the prompt | 8k before | 8k after | 32k before | 32k after |
|---|---|---|---|---|
| Gemma 4 26B-A4B ms | 190-206 | 162-203 | 783-916 | 573-610 |
| Gemma 4 peak live GB (weights 14.6) | 33.0 | 32.2 | 44.1 | 37.8 |
| Qwen3-8B Q4_K_M ms | 101-148 | 90-107 | 473-648 | 339-368 |
| Qwen3-8B peak live GB (weights 5.0) | 11.4 | 10.9 | 18.7 | 14.6 |

The copy runs at only 10-15 GB/s: the growth is a 3-part `concatenate` (old rows, new row, broadcast zeros) into a fresh buffer,
and first-touch of 70+ MB of new pages costs as much as the copy.

**Reserve hint.** `KvCache::reserve(tokens)` makes the first append allocate the K/V (and MLA latent) stores for that
length (`rows_at(max(need, hint))`, window modes still capped at their ring), so nothing grows afterwards. The hint is
per request (each call replaces the last; forgetting the cache, a zero-length rewind or restore, or importing a shared
prefix clears it). Stores that size themselves ignore it: Qwen4's QSA indexer and MTP caches, so `LlamaModel::reserve_kv`
does not reserve there and `kv_estimate_reserved` keeps the growth overlap in the memory check. `generate` reserves
`prompt + max-tokens` (one request; the estimate is `kv_estimate_reserved`, growth overlap 0, the reserved bytes counted);
`bench_matrix --reserve` does the same per repetition. `serve` reserves only `prompt + min(max_tokens, 512)` rows at
admission, never above `--ctx-size` (`reserve_hint`): sizing for the whole `max_tokens` would zero-fill `--ctx-size` rows
per layer for every one-line chat (an unbounded request) and the radix cache shares the slot's whole buffer, so the hint
is bounded to what avoids the stall of a prompt that lands on a capacity boundary; a long generation still grows at the
later boundaries as before. Qwen3-8B Q4_K_M, 32k prompt, 64 steps, machine shared with other GPU work (so only the first-step ratio and the
peak are comparable): first step 233-261 ms and peak 14.57 GB without the hint (steady step 31 ms), 145 ms with it (a steady
step under that load: 140 ms, i.e. no stall left) and 14.31 GB; at 8k the first step fell from 183-315 ms to 69-76 ms
(a steady step 39 ms under load) and the peak from 10.86 to 10.69 GB. A rewind or a restored prefix keeps its stores, and a
hint changes no stored value (rows past the length are never read): `tests/gemma4/growth.rs` and
`kvcache::tests::reserved_capacity_never_grows_...` pin identical logits against a cache that grew, full / q8 / window, GPU
and CPU. A cache that outgrows its hint (speculative drafts, context shift) still grows as before. The unavoidable growth
was not made cheaper: a variant that allocates zeroed storage and copies the old rows with one `write_slice` blit (instead of
the 3-part concatenate) was no faster (first step 445-2487 ms against 531-670 ms on the loaded machine) and peaked higher
(10.94 against 10.86 GB at 8k, the zero fill and the copy are two passes), and growing in place is not possible with a
separate Metal buffer per store; segmented K/V that never moves old rows remains a kernel-wide change (every flash / decode
kernel reads one head-strided buffer: several days). A test (`tests/gemma4/growth.rs`) pins that logits after a growth
boundary equal those of a cache allocated at the larger size, bit for bit.

Decode profile (`bench_matrix --profile`, one step in per-node command buffers, so each class carries about 7 us per node of
overhead: the 878 nodes add roughly 2.5 ms; kernel-class ms, 878 dispatches, 9.1 ms GPU and 9.8 ms wall per token at 64):

| class | nodes | 64 ctx | 8k | 32k |
|---|---|---|---|---|
| `t1_gguf_mm` (dense Q4_0 projections: QKV, O, router, dense MLP down) | 91 | 3.01 | 2.97 | 2.99 |
| norms (`fused+RmsNorm` 211 nodes + `RmsNorm` 120) | 331 | 3.28 | 3.18 | 3.21 |
| `t1_moe_gguf_qmv_act` + `t1_moe_gguf_mm` (128-expert top-8 gather, gate/up + down) | 60 | 2.01 | 2.00 | 2.01 |
| `t1_flash_attn` (30 layers) | 30 | 0.70 | 1.51 | 2.99 |
| `t1_gguf_qmv_act` (dense gate/up + GeGLU) | 30 | 0.64 | 0.63 | 0.65 |
| elementwise, WriteSlice, Route*, TakeRows, dense_mm, matvec1 | 330 | 2.0 | 2.0 | 2.0 |
| total in profile mode | 878 | 11.74 | 12.22 | 13.81 |

Attention is the only class that grows with context: 25 sliding layers read 1024 keys (window slicing works: the 8k and 32k
numbers differ only through the 5 global layers) and the 5 global layers (2 KV heads x 512, 16 query heads, K and V 134 MB per
layer at 32k) read everything. In the microbenchmark (`bench_flash 16 2 --d=512`) the D=512 decode kernel takes about 0.35 ms
over its fixed cost at 32k, 380 GB/s of an 800 GB/s part. More splits do not help (all 16 query heads of a group re-read the same
K/V, so the traffic is L2/SLC bound): 1024 target groups / up to 64 splits made the 32k step slower (GPU 11.4 -> 12.2 ms), 8k
unchanged; not committed. A kernel that serves a whole query-head group per K/V row (8 heads on the global layers, 2 on the sliding
ones) would cut the cache traffic 2-8x: the estimated gain is about 1 ms of the 12.4 ms at 32k, not done. At 64 context the step
is dispatch bound (878 dispatches, 576 barriers, about 10 us each); the 331 norm dispatches are the largest fusable class. The
first residual pair per layer is fused now (see [MUSE_DECODE_FUSION.md](MUSE_DECODE_FUSION.md), +1.5%); the closing pair
cannot be (layer_output_scale between the add and the next norm), and q/k/v norms plus RoPE (about 6 small nodes per layer) are
the next candidates.

Prefill profile at 4096 tokens (2 chunks of 2048, 2.38 s in profile mode): `t1_gguf_mm` 878 ms (37%), `t1_moe_gguf_mm` 830 ms (35%),
`t1_flash_attn` 352 ms (15%; the 5 global D=512 layers cost about 15 ms per 2048-token chunk at 4.4 TFLOP/s), elementwise 100 ms,
norms 95 ms, fused elementwise 66 ms, Concat 23 ms. At 512 tokens: moe_mm 41%, gguf_mm 39%, flash 4%. The gap to llama.cpp
(0.72-0.75) is in the two matmul classes; the Q4_0 interleaved-layout prototype in [QUANT_LAYOUT.md](QUANT_LAYOUT.md) gained
14-19% on the dense decode shapes and was not adopted.

Quality of the norm-pair fusion (Fast tier decode only; prefill chunks of more than 16 rows are untouched, so `eval_ppl` perplexity (512-token chunks) cannot change).
Muse's pair moved its logits by KL 8e-6; Gemma 4's moves them by 4e-2, so the cause was checked. Direct check: `norm_pair_matches_the_separate_ops_within_a_few_ulp_on_gemma_like_rows`
compares the fused kernel with the separate ops on Gemma-shaped rows (2816 wide, outlier channels, weights around 25, eps 1e-6 / 1e-5):
within 3 ulp in bf16 and f16, 8 ulp in f32, native and f32 weights, 1 / 5 / 16 rows. So the kernel is not defective, and the KL is the
model's sensitivity. 300 teacher-forced decode steps on generic text, 16-token prefill (`decode_logits`, `DL_NOFUSE` switches the fusion off):

| pair | top-1 | mean KL |
|---|---|---|
| unfused vs unfused (rerun) | 300/300 | 0 |
| unfused vs fused | 284/300 | 4.3e-2 |
| unfused vs unfused with one norm-weight element moved by 1 bf16 ulp (noise floor) | 282/300 | 2.7e-2 |
| fused vs fused with the same 1-ulp nudge | 279/300 | 5.2e-2 |
| unfused vs Exact tier | 281/300 | 5.5e-2 |
| fused vs Exact tier | 286/300 | 2.4e-2 |

A single one-ulp change of one weight element moves the decode distribution as much as the fusion does (and the fused path is closer to
the Exact tier than the unfused one). There is no higher-precision Gemma path to use as a reference (`--f32-residual` leaves its logits
bit-identical). The fusion stays; the floor of this measurement, not the fusion, is what is large.

## Qwen4 prefill (Qwen3.5-35B-A3B-style hybrid), December 2026

The matrix's Qwen4 prefill cell (703 tok/s at 512, ratio 0.43) was not a kernel problem on its first run: that
repetition includes shader compilation (129 to 1150 tok/s spread). Warm, `bench-prefill` on `UD-Q6_K_XL` gives about
1175 tok/s at 512 and 4096 (GPU time 410 ms and 2714 ms), a ratio of about 0.72 / 0.68 to llama.cpp's 1628 / 1727.
`bench-prefill --trace` (top dispatches by class, primitive, shape and dtype) at 512 tokens, per forward, before any
change (the weights are Q8_0 for the dense projections and shared experts, Q6_K for the routed experts):

| class | dispatches | ms | share | shape (per call) |
|---|---|---|---|---|
| `t1_moe_gguf_mm` | 120 | 122 | 29 % | gate / up `[512, 8, 512]` 1.05 ms, down `[512, 8, 2048]` 0.95 ms (8 to 9 TFLOP/s) |
| `t1_gguf_mm` | 323 | 173 | 41 % | GDN qkv+gate `[512, 12352]` 1.79 ms (15 TFLOP/s), hyper-connection mixers `[512, 260]` 80 x 0.61 ms (3.6 TFLOP/s) |
| `GatedDeltaRule` | 30 | 54 | 13 % | 1.8 ms per layer |
| `t1_dense_mm` | 92 | 23 | 5.5 % | shared-expert gate `[512, 1]` 0.23 ms, router `[512, 256]` 0.22 ms |
| norms, elementwise, hyper-connection, concat, attention | about 1400 | 45 | 11 % | |

Dense GEMMs sit at 12 to 15 TFLOP/s on this machine; with the dequantisation and the A tile staging removed from the
kernel it still reaches only 17.5, so the matmul kernels are within 15 % of what the 8x8 half `simdgroup_matrix` loop
delivers here and the gains below come from the cases that did not fill the GPU.

**Split-K for narrow prefill GEMMs.** `[512, 8192] @ [8192, 260]` (the hyper-connection mixers, 80 per forward) fills 40
of 80+ cores with 64 x 64 tiles, and `[512, 2048] @ [2048, 1 | 256]` (shared-expert gate, router) 8 to 32. A GEMM with
`M <= 1024`, `K >= 4096` (dense: 1024) and fewer than 64 such tiles now takes the existing split-K kernels (`mm16_sk` +
reduce, up to 16 splits for GGUF (4 for the mixers, 16 for an `N = 1` gate), at least 2 for dense): `bench_gguf_mm 512` 613 -> 248 us (GGUF mixer), 232 -> 25 us
(`N = 1`), 204 -> 130 us (`N = 256`); forward GPU time 410 -> 382 ms (GGUF part, interleaved A/B, 3 medians each) and
`t1_dense_mm` 23.1 -> 9.4 ms in the profile. 4096 tokens fill the tiles already and are unchanged (identical logits
hash). Test: `fast_t1_gguf_splitk` (dispatch count and the Exact reference). Fast tier only: the K summation order changes, and this model amplifies any reordering (review round,
12-chunk `eval-ppl` at 512 tokens, every build against the **Exact tier** logits, `--exact --save-logits`, f64 KLD):

| build | PPL (Exact 6.1996) | mean KLD vs Exact | same top p vs Exact |
|---|---|---|---|
| before this work | 6.1902 | 0.01046 | 96.01 % |
| this work | 6.2105 | 0.00985 | 96.77 % |
| this work, dense split-K off (router, shared-expert gate) | 6.2218 | 0.01028 | 95.92 % |
| this work, GGUF split-K off (hyper-connection mixers) | 6.1988 | 0.01078 | 96.34 % |
| both off | 6.1902 | 0.01046 (bit-identical to before) | 96.01 % |

The new build is no further from Exact than the old one (+0.0109 and -0.0094 PPL around Exact; KLD 6 % lower), and the
four variants differ by 5 to 10 % in KLD, the size of the reordering noise; the 0.0093 KLD / 96.6 % between the two
builds is two points of one cloud around Exact, not drift of the new one. Why it is so large: the Fast tier itself sits
at KLD 0.010 from Exact on this model, and one 1e-5 reorder is amplified within a few layers. Router logits of layer 0
differ between split and unsplit by at most 1.9e-5 (no expert flips), by layer 3 the logits of a token differ by up to
0.29 and 16 of 512 tokens select a different top-8 expert set; the k-th and (k+1)-th logit gap of the rows that flip
has a median of 1.3e-2 (not a 1e-5 near tie: the activations had already moved). By layer 20 about a third of the rows
flip (data from `moe::route` dumps of three chunks, 120 router calls: 19.6 % of rows differ between split and unsplit,
14.4 % between GGUF split-K on and off, which touches no router). The kernels are not the cause: the split kernel accumulates in f32 with the
same operand staging as the regular tile kernels (f32 operands for the f32 router; bf16 stage for bf16), and on random
`[512, 2048] @ [2048, 256 | 1]` it is 1.4 to 3 times closer to an f64 reference than the unsplit one (max abs error
1.2e-5 against 1.75e-5, `N = 1` 2.3e-6 against 6.7e-6), with identical top-8 sets on all 512 rows. Routers and gates
therefore stay on the split path. Other models: the path needs M = 33..1024 with fewer than 64 tiles of 64 x 64, so
Qwen3-8B Q8_0 at 64-token chunks (40 chunks) moved by mean KLD 1e-6 and 100 % same top p against the previous build, the
same with the new paths switched off; its 512-token prefill (and every dense or GGUF GEMM of 512 or more rows at its
widths) does not take it.

Mid-width GEMMs (`bench_gguf_mm 64|128|256 mid`, Q8_0, `few_tiles` shapes at M = 33..256, K = 4096 / 8192, N = 512..1920,
split on against off, min of 40): M = 64 46 to 126 us against 297 to 311 us (N = 512..1920, K = 4096), K = 8192 262 against
600 us; M = 128 68 to 216 us against 283 to 297 us (K = 8192 426 against 575); M = 256 equal (the tile count is no longer
small); M = 512 equal. Dense F32 (`N = 448 | 1024`, K = 2048): equal at every M. The 16-row tiles re-read the weights once per
16 rows but the 64 x 64 GEMM at so few tiles cannot fill the GPU either (a floor of about 300 us), so no width cap is needed.

**Gated DeltaNet scan: four value columns per simdgroup.** The bulk `gdr_f32` kernel (one simdgroup per value
column, 128 tokens of dependent shuffle reductions each) now carries four consecutive columns per simdgroup
(`RX_GDR_CPS` / `GDR_CPS`): four independent chains that overlap each other's latency and share one k / q load per
token, and the four results of a token leave as one contiguous 16-byte store (lane `c` stores column `c`) instead of
four 4-byte stores from lane 0. Per column the operations and their order are unchanged, so the bits are too (the
Exact golden and the CPU reference tests pass unchanged, and the model's logits hash does not move). `bench_gdr 512`
(one layer, 512 tokens): 1786 us (1 column) -> 1222 (2) -> 1123 (4) -> 977 (4, lane stores); 8 columns spill
(2406 us). `GatedDeltaRule` in the Qwen4 profile: 54.3 -> 31.1 ms at 512 tokens (30 layers); forward GPU time at 512 tokens
382 -> 360 ms.

**The GPU was idle for 15 % of a 4096-token forward.** `bench-prefill --timeline` (new) splits one forward's wall time:
at 4096 tokens GPU time was 2490 ms of a 3140 ms wall (287 command buffers, 570 ms idle between them), at 512 tokens
353 of 375 ms. Cause: the batch byte limit (`BATCH_MAX_BYTES`, 256 MiB of outputs) is passed every few dispatches at
4096 tokens (one node's output is 200 MB), and `flush_oldest` then submitted the open command buffer and waited for
it with nothing queued behind, draining the GPU; the next command buffer then spent 15 to 50 ms in the driver's
scheduling phase (`kernel_start..kernel_end` of the command buffer timestamps) before it ran. Now the host waits for the
oldest command buffer only while a newer one is queued behind it (the open one joins the queue once it holds a
quarter of the byte limit). Same dispatches in the same order, same bits (logits hashes unchanged); `bench-prefill` wall
time, interleaved A/B on the shared machine: 1362-1368 -> 1428 tok/s at 512, 1246-1308 -> 1507-1531 tok/s at 4096
(chunked 2048 with an f16 KV cache: 1119-1180 -> 1286-1383), peak owned memory +0.0 / +0.12 GB (a threshold of the
whole limit instead of a quarter gave +0.24 / +0.33 GB and broke the VJP memory bound test of
`tests/linear_attention`: 637 MiB against 512; now 364 MiB). Idle GPU time left at 4096: about 165 ms in 287 command
buffers. Test: `flush_pipeline` (fails on the old policy: the host waited for a command buffer before committing its
successor); `long_graphs_are_committed_in_chunks` uses 1 MiB outputs so its 197 MiB stays under the byte limit,
`long_graphs_with_large_outputs_pass_the_byte_limit` (4 MiB outputs, 788 MiB) asserts the byte-limit submission count and
the values read afterwards. Memory: the waited-for, the queued and the open command buffer are alive together, up to about
twice the limit with node-sized outputs (`node_sized_outputs_stay_within_twice_the_byte_limit`: 384 MiB peak for 96 MiB
nodes), so `kvcache::estimate` counts 512 MiB (`EVAL_FLUSH_BYTES`) for the growth overlap, prefill temporaries and
attention scratch; a 4096-token Qwen4 prefill peaks at 38.3 GB owned.

**Qwen4 prefill, before and after** (`bench-prefill`, warm, wall tok/s; llama.cpp from the matrix: 1628 / 1727; same
machine, interleaved): 512 tokens 1173 -> 1441 (GPU time 410 -> 352 ms), 4096 tokens 1181 -> about 1510 in one forward
(1160 through `bench_matrix`'s chunked 2048 f16-KV path, 1180 -> 1290-1380 in `bench-prefill --chunk 2048`).
Ratios to llama.cpp about 0.72 / 0.68 -> 0.89 / 0.67 (chunked matrix path) or 0.87 (one 4096 forward) (matrix cells: [PERFORMANCE_MATRIX.md](PERFORMANCE_MATRIX.md)).
Fast against `--exact` on the README's table row: 1413 against 495 tok/s at 512, 1324 against 642 at 2048.

Review-round re-measurement (final build, `bench-prefill` 3 runs per pass, 3 interleaved passes, medians of the pass
medians; the machine was loaded by other jobs during the previous-build passes, so only the final build's passes are
usable): 512 tokens 1441 tok/s (1441 / 1444 / 1359; GPU 352 ms), 4096 tokens 1501 (1501 / 1524 / 1468; GPU 2509 ms);
previous build in the two least loaded passes 978 / 527 (512) and 1062 / 1002 (4096). Decode at 64 tokens: 71.0 tok/s
in the one unloaded run (`bench_decode`, fixed token; two more runs read 37 to 43 under load), logits hash unchanged by
the review fixes.

Profile after the changes at 512 tokens (356 ms per-node GPU): `t1_gguf_mm` 145 ms (41 %), `t1_moe_gguf_mm` 122 (34 %),
`GatedDeltaRule` 28 (8 %), norm / elementwise / hyper-connection / concat about 40 (11 %), `t1_dense_mm` 9.4 (2.6 %).
**What remains.** (1) The fused GGUF GEMM kernels reach 12 to 15 TFLOP/s dense and 7 to 9 on the routed experts; with
dequantisation removed from the kernel a 4096 x 4096 f16 GEMM-shaped loop reaches 17.5, so the 8x8 half
`simdgroup_matrix` loop with a threadgroup staging tile is the ceiling here, and llama.cpp's matmul is about 1.3x faster
at the same shapes: a 16-row expert tile (`mm16`, bit-identical to `mm32`, measured 7.3 against 6.3 TFLOP/s in
`bench_moe_mm`) gave no end-to-end gain (the full forward stayed at 352 ms) and was not kept; skipping the zero row
groups of short expert tiles was neutral. Larger tiles or a staged-A / direct-B load scheme are the next experiment.
(2) QSA attention is 10 % of a 4096-token forward (279 ms in 10 layers). (3) About 165 ms of GPU idle remains at 4096
tokens in 287 command buffers (each commit-to-start gap is the driver's scheduling time), and 2079 dispatches per
forward at 512 tokens (norm, elementwise, hyper-connection nodes: about 1400 of them, 40 ms). (4) Prefill of
chunked contexts (`--chunk 2048` with an f16 KV cache) runs 8 to 10 % slower than one forward, mostly the second
chunk's attention over the first.
