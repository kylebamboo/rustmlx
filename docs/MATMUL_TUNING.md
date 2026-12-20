# Matmul tuning inside T2 (prefill and training)

The question: is there headroom left in the dense prefill and training matmul without leaving the T2
contract? Each output must stay one FMA chain in k order from +0, with `fp contract(off)`, safe math,
and no `simdgroup_matrix`. The machine is an M3 Ultra with 80 GPU cores (macOS 27.2). The study
ran on 2026-12-11, at `main` 01e227c.

**Answer.**
- There is little headroom in the large prefill shapes: a few percent at most.
  - The kernel already runs at 7.4–9.3 TFLOP/s, not the 2.4–2.7 TFLOP/s quoted in older notes. That
    number is from the Phase 2.3 kernel, which used 2x2 outputs per thread.
  - On the same register-blocked design, the instruction-level ceiling is about 10.7 TFLOP/s. That is
    the kernel with every memory operation removed.
  - The best T2-safe tile change, BK = 32, gains +1–4% on most shapes and up to +9% on M = 512 qkv.
- The big T2-safe wins are elsewhere:
  - **Thin training shapes** (LoRA rank r = 16 on one side): 2.4–2.7x from small tiles.
  - **Fusion of the light per-layer steps**: at most 4.6–5.4% of a prefill.
- Closing the roughly 2x gap to llama.cpp needs MMA hardware, which T2 excludes.

## Method

- **Harness.** A scratch prototype, not committed: a templated copy of `rx_mm_tiles` with every knob
  exposed. The knobs are BM, BN, BK, RM, RN, threads per group, register prefetch, a double-buffered
  threadgroup tile, padding, the operand ownership pattern, the FMA order inside a step, vector or
  scalar reads, and a grouped tile order.
  - It builds its pipelines from `kernels::generated_source()` plus the prototype MSL, with the
    bit-exact compile options.
  - It dispatches each candidate directly, with GPU time from command-buffer timestamps (R
    dispatches per command buffer). It takes the minimum over 2–3 interleaved rounds per
    (shape, candidate).
  - Other agents' test suites were using the GPU at the same time. Run-to-run noise is about ±3%, so
    differences under about 3% are not significant.
- **Bit identity.** Every candidate's output was compared byte for byte against the shipped
  `matmul_<dt>` kernel, on every timed shape and on 5 edge shapes:
  - 200x1000x300 and 131x1001x77 (partial tiles, odd K, the scalar staging path);
  - 70x37x129 non-transposed;
  - 65x260x68 with a transposed A;
  - K = 3.

  Inputs are order-sensitive: random signs, exponents in [-12, 12], random mantissas. Across about
  1,500 (candidate, shape, dtype) runs, **no valid schedule differed in a single bit**.
- **Mutation checks.** The planted mutants were all caught (DIFF):
  - k reversed inside a full tile: on every timed shape, and on 2 of 5 edge shapes in bf16 or 4 of 5
    in f32. Shapes with K < BK cannot see it.
  - chains restarted at the second k tile: on every shape.
- **Shapes** use the real configurations. `y = x @ Wᵀ`, with W [N, K] read in place as a transposed
  view, as `Linear` does.
  - 4B (Qwen3-VL-4B): qkv 2560→6144, o 4096→2560, gate_up 2560→19456, down 9728→2560.
  - 9B (hidden 4096, intermediate 12288: the Qwen3-VL-8B / Qwen3.5-9B dense dimensions): qkv
    4096→6144, o 4096→4096, gate_up 4096→24576, down 12288→4096.
  - M = 512 and 2048, in f32 and bf16.
  - LoRA at r = 16 with 2048 rows:
    - h = x Aᵀ;
    - u = h (−B)ᵀ;
    - dX through the frozen base (row-major W, "NN");
    - dA = g_hᵀ x and dB = gᵀ h (transposed A, "TN").

## Baseline (shipped kernel: 64x64 tiles, 16x8 threads, 8x4 outputs per thread, BK = 16)

`bench_matmul` (through `Array`, square shapes):

| Square | Time | Rate |
|---|---|---|
| 1024³ f32 | 0.77 ms | 2.8 TFLOP/s (dispatch-bound) |
| 2048³ f32 | 3.31 ms | 5.2 TFLOP/s |
| 2048³ bf16 | 2.32 ms | 7.4 TFLOP/s |
| 4096³ bf16 | 15.4 ms | 8.9 TFLOP/s |

Per-kernel GPU time from the harness, in TFLOP/s (bf16 / f32):

| Shape | M = 512 | M = 2048 |
|---|---|---|
| 4B qkv (K 2560, N 6144) | 7.56 / 7.59 | 8.91 / 8.57 |
| 4B o (K 4096, N 2560) | 7.44 / 7.36 | 8.33 / 8.38 |
| 4B gate_up (K 2560, N 19456) | 8.81 / 8.61 | 9.20 / 9.17 |
| 4B down (K 9728, N 2560) | 7.48 / 7.33 | 7.91 / 8.36 |
| 9B qkv (K 4096, N 6144) | 7.68 / 7.58 | 8.92 / 8.90 |
| 9B o (K 4096, N 4096) | 7.41 / 7.43 | 8.53 / 8.74 |
| 9B gate_up (K 4096, N 24576) | 8.87 / 8.93 | 9.04 / 9.23 |
| 9B down (K 12288, N 4096) | 7.41 / 7.43 | 8.14 / 8.80 |

LoRA training shapes (M = 2048 unless noted; bf16 / f32):

| Shape | TFLOP/s | Time |
|---|---|---|
| dX gate_up (NN, K 19456, N 2560) | 8.13 / 8.43 | |
| dX down (NN, K 2560, N 9728) | 8.96 / 8.97 | |
| u = h (−B)ᵀ (K 16, N 6144) | 5.0 / 5.1 | 0.08 ms; bound by the 50 MB output write |
| h = x Aᵀ (K 2560, N 16) | 0.43 / 0.42 | 0.40 ms |
| dA (M 16, K 2048, N 2560) | 0.44 / 0.54 | 0.31–0.38 ms |
| dB (M 6144, K 2048, N 16) | 1.07 / 1.30 | 0.31–0.38 ms |

The quantised prefill (`qmatmul`, the same `rx_mm_tiles` core with a dequantising B loader) runs at
the same rate. On the 4B 4-bit model, `bench_prefill --profile` gives:
- 512 tokens: 468 ms of 520 ms GPU (90%), 3.72 TFLOP → 7.95 TFLOP/s;
- 2048 tokens: 1757 ms of 2083 ms (84%), 14.9 TFLOP → 8.5 TFLOP/s.

So everything below about the tile core applies to the quantised prefill too.

## Ceilings: what an in-order FMA chain can reach on this GPU

| Probe (same compile options) | TFLOP/s |
|---|---|
| Nominal: 80 cores × 128 FP32 lanes × 2 × ~1.38 GHz (clock not published) | ~28 |
| Independent chains, `fma(acc, const, reg)`, 4–32 chains per thread | 20.2–20.8 |
| Register outer product RM×RN, `acc[i][j] = fma(a[i], b[j], acc[i][j])`, operands fixed: 1x8 / 4x4 / 8x4 / 4x8 | 18.0 / 16.1 / 16.7 / 14.9 |
| Same, j-outer order (b[j] reused across i): 8x4 / 4x8 / 4x4 | 15.5 / 16.8 / 17.0 |
| Same with one operand update per step (a stand-in for a load): 8x4 / 4x4 | 12.4 / 13.1 |
| Register cliff: 8x6, 12x4 (48 accumulators), 8x8 (64) | 3.6, 3.7, 3.1 |
| The matmul with device loads, commits, barriers and threadgroup reads all removed (diagnostic) | 10.7 |
| The matmul as shipped (4B gate_up, M = 2048) | 9.1–9.2 |

Ablations of the shipped schedule (4B gate_up M 2048 / down M 2048, diagnostic and not exact):

| Change | gate_up M 2048 | down M 2048 |
|---|---|---|
| No device fetch after the first tile | +7.5% | +9.6% |
| No threadgroup reads in the k loop (operands held) | +8% | +7% |
| No barriers | 0% | 0% |
| No commits | +3% | +3% |
| No fetch, no commit, no barrier | +11% | +13% |
| No fetch, commit, barrier or threadgroup reads (FMA loop only) | +17% | +20% |

The kernel is bound by **instruction issue in its FMA loop**. Two effects set that rate: each FMA has
three distinct register operands, and the register budget is about 32 accumulators per thread before
a 4–5x cliff (spills). Memory bandwidth is not the bound:
- the gate_up M = 512 weights are 100 MB in 5.8 ms (17 GB/s from DRAM);
- the tile re-reads are about 280 GB/s from cache;
- a grouped tile order (below) changed nothing.

Removing all memory work would gain at most 17–20%. The kernel already runs at 85% of its own
FMA-loop ceiling, and at 45% of the scalar FMA peak. The jump from about 10.7 to about 16.5 TFLOP/s
would need more FMAs per operand read, but larger register blocks spill. Beyond that, it would need
MMA units.

Metal reports `maxTotalThreadsPerThreadgroup` = 1024 for every candidate, including the spilling
ones, so register counts and spills were inferred from the cliffs rather than read. PERFORMANCE.md notes
that the GPU counters are not reachable headless.

## Tile grid

210 valid configurations: BM, BN ∈ {32, 64, 128}, RM, RN ∈ {2, 4, 8}, BK ∈ {8, 16, 32}, threads =
(BM/RM)·(BN/RN) within 32..1024, and at most 32 KiB of threadgroup memory. They were run on 4B
gate_up M 2048 / M 512 and down M 2048 (bf16). A 16-wide extension was run on the thin shapes (f32).
All were bit-identical.

| Configuration (BM×BN, RM×RN, threads, BK) | gate_up M 2048 | gate_up M 512 | down M 2048 |
|---|---|---|---|
| shipped: 64x64, 8x4, 16x8, BK 16 | 9.01 (1.00) | 8.81 (1.00) | 8.37 (1.00) |
| **64x64, 8x4, 16x8, BK 32** | **9.39 (1.04)** | **9.00 (1.02)** | **8.67 (1.04)** |
| 64x64, 4x8, 8x16, BK 32 | 9.06 (1.01) | 8.71 (0.99) | 8.13 (0.97) |
| 128x32, 8x4, 8x16, BK 16 | 8.99 (1.00) | 8.63 (0.98) | 8.06 (0.96) |
| 64x128, 8x4, 32x8, BK 32 | 8.94 (0.99) | 8.48 (0.96) | 7.95 (0.95) |
| 64x64, 8x4, 16x8, BK 8 | 8.88 (0.99) | 8.41 (0.95) | — |
| 32x128, 8x4, 32x4, BK 16 | 8.87 (0.98) | 8.50 (0.96) | 8.33 (1.00) |
| 128x64, 8x4, 16x16, BK 32 | 8.78 (0.97) | 8.50 (0.96) | — |
| 32x64, 4x4, 16x8, BK 16 (`RxMmSmall`)* | 7.84 (0.87) | 7.56 (0.89) | 7.33 (0.90) |
| 64x64, 4x4, 16x16, BK 16* | 7.76 (0.86) | 7.44 (0.87) | 7.15 (0.88) |
| any 2x2 per thread | 3.6–5.4 (0.40–0.60) | | |
| any 8x8 per thread (spills) | 0.7–1.1 (0.08–0.12) | | |

The rows marked * come from a separate run of the same harness, with the ratio taken against that
run's baseline.

Schedule variants on the shipped tile and its neighbours (bf16 and f32, the same three shapes):

| Variant | Effect | Verdict |
|---|---|---|
| Threadgroup padding (+4 floats, or +1 with scalar reads) | −1 to −2% | no bank-conflict problem to fix: the k-step reads are broadcasts or contiguous float4s |
| Scalar instead of float4 threadgroup reads | ±0.5% | the compiler already merges them |
| Register prefetch of the next tile (PF) | −2 to −3% at BK 16; −1 to −2% against BK 32 without it | rejected (as in PERFORMANCE.md) |
| Double-buffered threadgroup tile (one barrier per k tile) | −1 to −2.5% at BK 16; −23 to −32% at BK 32 (32 KiB) | rejected |
| BK 64 (32 KiB per group) | −37 to −45% | rejected: threadgroup memory caps residency at 32 KiB |
| Strided ownership (rows ty + i·WY, scalar reads) | −21% (8x4); −23 to −35% on other tiles | rejected: no vector reads, and more read instructions per FMA |
| j-outer FMA order inside a step | −1 to −3% (8x4); 4x8 j-outer ≈ 8x4 i-outer | neutral |
| Grouped tile order (4, 8 or 16 row tiles per group; column-major) | ±1% | neutral: not cache-bound |
| 48x64, 6x4 per thread, BK 32 | −1 to −5% | rejected |

### Best T2-safe configuration per shape class

All rates are in TFLOP/s, measured on the full set (bf16 / f32).

| Class | Best | Measured gain | Projected gain end to end |
|---|---|---|---|
| Prefill / training, M ≥ 512, N ≥ 2560 (all qkv, o, gate_up, down; dX) | 64x64, 8x4, 16x8, **BK 32** (16 KiB) | qkv M 512 +7–9%; M = 2048 and gate_up +1–4%; 4B o/down M 512 −1 to −4% (noise level); square 4096 +2.4% / +3.1% | dense models: matmul is about 85–90% of prefill, so +2–3%. Quantised prefill: unmeasured; BK 32 on the quantised loaders must be re-measured (the earlier rejection was there) and is structural for GGUF (BK 16 = one segment) |
| M ≤ 32 or N ≤ 32 with K ≥ 2048 (LoRA h, dh, dA, dB) | 16x32 (M small) or 32x16 (N small), **2x2 per thread**, 16x8 / 8x16 threads, BK 32 | f32: h 0.404 → 0.149 ms (2.7x); dA 0.309 → 0.127 ms (2.4x); dB 0.316 → 0.131 ms (2.4x) | per training step: about 4 thin matmuls per adapted module (h, dh, dA, dB); at 0.3–0.5 ms each that is about 5–8% of a 4B step with q/k/v/o adapters at 2048 rows. Projected −3 to −5% step time (estimate, not measured end to end) |
| K ≤ 32 (u = h (−B)ᵀ) | shipped | — | bound by the output write (50 MB in 0.08 ms = 630 GB/s) |
| 1024³ and smaller | shipped | — | dispatch / tail-bound |

For comparison, the existing `RxMmSmall` (32x64, 4x4) is 1.3–1.6x faster than the shipped
configuration on the thin shapes. The 2x2 small tiles are 2.4–2.7x faster.

## Epilogue fusion coverage

**Today** (`fuse.rs`): a region may have one head, a dense `Matmul`, a sum/mean/max row reduction or
RMSNorm, plus same-shape elementwise members computed from the head's stored bits; a sum or RMSNorm
head may also compute its row input in a prologue (next section). A probe on a dense base
with LoRA (x [2048, 2560] bf16, W [9728, 2560], r = 16) and a residual add measured this:
- the forward is 3 `fused+Matmul` dispatches (base, h, u);
- the LoRA tail `R_dt(sub(f32(base), mul(u, s)))` and the residual add ride in u's epilogue;
- forward + backward is 6 `fused+Matmul` dispatches + 3 small elementwise ones.

So **the LoRA delta add, bias adds and residual adds on dense layers are already fused.**

**Not fused.**
- `QMatmul` and `GgufMatmul` cannot head a region, so on quantised models nothing fuses into the
  matmul.
- SwiGLU needs g and u, which are different output columns.
- The slice and transpose copies around attention.
- RMSNorm inside a matmul epilogue (a row spans many tiles; see below). The residual add + RMSNorm
  (fusion 6) is done as the norm's prologue, or rides in the matmul epilogue before the norm.

Prefill dispatches for the 4B 4-bit model (`bench_prefill --profile`): 1158 dispatches at 512 tokens
(32 per layer).

| Class | 512 tokens | 2048 tokens |
|---|---|---|
| `qmatmul` | 144 nodes, 468 ms (90%) | 1757 ms (84%) |
| attention | 23 ms | 229 ms |
| elementwise (10 per layer: slice and transpose copies, residual adds) | 15.2 ms | 53.1 ms |
| fused elementwise (4 per layer) | 5.0 ms | 17.8 ms |
| RmsNorm (4 per layer) | 3.2 ms | 9.9 ms |
| SwiGlu | 1.8 ms | 5.8 ms |
| WriteSlice | 1.6 ms | 5.3 ms |
| Rope | 1.5 ms | 4.8 ms |

Everything except matmul and attention is **5.4% (512) / 4.6% (2048)** of prefill GPU time. That is
the upper bound for fusion there.

Ranked by projected benefit. The 2048-token figures are estimates from the profile, splitting the
elementwise class by bytes written per layer.

| # | Fusion | Saves per layer | Projected (2048 tokens) | T2-safe? |
|---|---|---|---|---|
| 1 | **Quantised heads** (`QMatmul`, `GgufMatmul` in `head_kind`). Their bodies already take an epilogue visitor (`rx_mm_tiles`), so this is the enabler for 2–4 on quantised models | — | — | yes: same body and rounding, the epilogue sees the stored bits |
| 2 | **Gate/up interleaved + SwiGLU epilogue**: stack the gate and up weight rows interleaved (column 2j = gate j, 2j+1 = up j), so each thread's 4 columns hold 2 (g, u) pairs; a pair epilogue computes `swiglu(load(g_bits), load(u_bits))` and writes only s [M, I] | 3 dispatches (g copy, u copy, SwiGlu) + 80 MB gate_up store; about 320 MB of traffic | ~32 ms (1.5%); ~9 ms at 512 (1.7%) | yes: the weight-row permutation leaves every chain unchanged, and SwiGLU reads the stored bf16 bits exactly as the SwiGlu kernel does |
| 3 | **qkv layout epilogue**: store q/k/v straight into head-major [1, H, T, D] (bit moves) instead of the slice copy + transpose copy (q/k-norm and RoPE are per row and accept [.., T, D]) | 6 copies, about 48 MB | ~15 ms (0.7%) | yes (bit moves) |
| 4 | **Residual add into the o / down epilogue** (quantised; dense is already fused) | 2 dispatches, about 60 MB | ~6–7 ms (0.3%) | yes: one op on stored bits, the same rounding |
| 5 | Attention output stored as [B, T, H·D] (no transpose copy) | 1 copy, 16 MB | ~5 ms (0.25%) | yes (bit moves) |
| 6 | Residual add + RMSNorm as one kernel (PERFORMANCE.md #5; not a matmul epilogue) | 1 dispatch, re-read of 10 MB | ~3–5 ms (0.2%) | yes, if the norm keeps its 256-thread tree and reads the add's stored bits |
| 7 | Bias add on quantised layers (Qwen2-style qkv bias) | 1 dispatch | model-dependent | yes |

Total: about 12 of 32 dispatches per layer, and about 3–3.5% of prefill at 2048 tokens.

**Not T2-safe (they change a rounding point; refused):**
- folding RMSNorm's γ into the next matmul's weights;
- folding the LoRA scale s into B, or merging the adapter into W;
- computing SwiGLU from unrounded f32 chain values instead of the stored g/u bits;
- an RMSNorm inside a matmul epilogue. A row spans 40 column tiles, so the reduction would need a
  cross-threadgroup order that differs from the norm's tree.

## Decode elementwise and norm fusion (Qwen3.5 hybrid)

`bench_decode --trace` lists one token's dispatches in order (node or fused region, its members, GPU
time in its own command buffer, so a few us of overhead each). Before, a linear-attention layer was
about 33 dispatches (4 matvecs) and a full-attention layer about 30 (3 attention stages):

| Step (per layer) | Before | Why it was not fused | After |
|---|---|---|---|
| input / post-attention norm: `R_bf16(rms_norm(f32(x), 1 + w))` | cast, RmsNorm, cast (3) | RmsNorm could not head a region | 1 (`fused+RmsNorm`: prologue cast, epilogue cast) |
| residual add after the down projection | own region | its inputs were in two matmul regions (two heads), so it joined neither | in the down matvec's epilogue |
| conv weight taps `f32(w[:, j])` | 4 copy + cast regions | recomputed per token from the weight | 0: widened once at load (exact) |
| L2 norms of q, k: `x * rsqrt(sum(x * x) + eps)` | [cast, mul], sum, [mul] (3 each) | a head could not read its own region | [cast, mul, sum, eps, rsqrt] + [mul] (2 each) |
| gated RMSNorm: `R(silu(z) * (w * R(rms_norm(R_bf16(y)))))` | cast, RmsNorm, [cast, mul], [mul, cast] (4) | as above | 1, or 2 when the SiLU region is planned later |
| q/k-norm (full attention) | [copy, cast], RmsNorm, [cast] (3 each) | as above | 1 each; RoPE stays separate |

Dispatches / barriers per token: 9B 1054 / 702 to 660 / 450; 0.8B 797 / 531 to 493 / 338; 4B 4-bit
(Qwen3) 655 / 537 to 583 / 464 (the residual add joins the norm as a prologue; q/k-norm absorbs its
view). The RMSNorm body also issues 4 elements' loads before their in-order arithmetic (a 4096-wide
row went from about 18 to 10-11 us); per-thread order and the tree are unchanged. Interleaved A/B,
5 rounds each, medians: 9B 26.5 to 27.4 tok/s (GPU 33.2 to 31.8 ms), 0.8B 85.7 to 90.9, 4B 95.2 to
95.8; logits hashes unchanged (9B `e834e865fdc5804a`, 0.8B `d428b5f8736667a5`, 4B `c480f260ea2f7fa8`).

Every region is fused == unfused by construction (same body, same roundings), checked by
`tests/fusion_rows.rs` (fused == unfused == CPU on NaN, ±inf, subnormals, ±0, 3e38 and 1e-19 values,
rows of 1 to 4096 around the 32/256 boundaries, exact dispatch counts). Mutants, all killed:

| Mutant | Killed by |
|---|---|
| residual sum not rounded to bf16 before the norm (prologue cast reads the unrounded add) | `residual_add_rms_norm` |
| RMSNorm sum of squares reversed within a thread's unrolled batch | `long_rows_keep_the_tree` |
| RMSNorm output as `(x * w) * r` | `rms_norm_*`, `long_rows_*` |
| sum prologue: a thread's elements summed in reverse | `long_rows_keep_the_tree` |
| prologue members not stored | `residual_add_rms_norm`, `sum_prologue_member_written` |
| every external indexed as contiguous (the new direct-index path) | `tests/fusion.rs` random graphs |
| conv taps applied in reverse order | `tests/linear_attention` |
| no single-candidate fallback; no prologue join | dispatch-count assertions |

**Left** (per token on the 9B after this round: about 2.9 ms of non-matvec GPU time):
- argmax over the 248k vocabulary is one threadgroup, 0.41 ms. Max/argmax combines are commutative
  and associative (FP_CONTRACT "Reductions"), so a multi-threadgroup argmax gives the same index.
- SwiGLU (32 dispatches): see the next section (a down-projection prologue was built, measured slower
  and refused).
- The L2 norms' broadcast product `x * r` (2 dispatches per linear layer) needs a third phase in the
  row kernel (per-row members broadcast through threadgroup memory).
- RoPE after q/k-norm: done (next section).
- The conv window copy and concat (2 per linear layer) are off the critical path; reading the window
  in place changes when the next window's inputs are released (a pending state pins the projection
  output), which the memory estimate measures exactly.

## q/k-norm + RoPE and SwiGLU (decode)

Three patterns the region builder (`fuse.rs`) matches on any graph, with no model switch:

| Pattern | Region | T2 |
|---|---|---|
| `rope(transpose(R(rms_norm(x, w))))`, also with the f32 norm between casts (Qwen3.5) | RoPE joins the RMSNorm head's epilogue: 1 dispatch per q and k instead of 2 | RoPE reads its own and its partner's *rounded* normed value; the partner's is recomputed by the norm body's own store expression with the row's r (`RxNormAt`, `rx_rms_norm_out`), the chain between them (casts, views) member by member (FP_CONTRACT_ROPE.md "Fusion") |
| RoPE in a headless region (prefill: the transpose copy + RoPE) | 1 dispatch instead of 2 | the same, with the partner's input recomputed from externals |
| a cheap elementwise region feeding a matvec (M <= 4): the product of an output and its gate (the gate itself, a sigmoid or SiLU, is costly and runs in its own region) | the matvec's x prologue (`rx_matvec_src_body`): one dispatch | every column group computes x element by element exactly as the region kernel did (stored bits, same ops), then widens it as the plain stager does |

Which prologues fire (`bench_decode --trace`, one token): the 9B 10 (7 of its 8 attention o_proj
take `attention × gate`, and 3 of its 24 linear out-projections `norm × gate`), the 0.8B 6 (5 of 6, 1 of
18). The other linear layers' gate product joins the gated RMSNorm's epilogue instead (equally one
dispatch fewer); which region it meets first depends on the evaluation order.

The partial-rotary boundary needs nothing special: features >= dims pass through (load, store), and a
pair never leaves its rope row. A rope joins a norm only when the norm row is a multiple of the rope
row.

**SwiGLU: measured, refused.** Before building, the upper bound is the SwiGLU dispatch itself (a
few us in its own command buffer, about 1-2 us in a batch; 32 per token on the 9B, 24 on the 0.8B,
36 on the 4B, whose MLP is quantised so `QMatmul` cannot head a region anyway). Options:
- (b) SwiGLU as the down matvec's x prologue. Built and measured: every column group (N / 32 of
  them: 128 on the 9B, 32 on the 0.8B) recomputes `silu(g) * u` over all K, an exp and a division
  per element per group. In isolation (a 16-layer gate_up -> SwiGLU -> down chain) it was 2-4%
  faster per layer at the 0.8B, 4B and 9B shapes; in the models it was slower: interleaved A/B
  against the same build without it, the 9B GPU 31.52 vs 31.69 ms (27.9 vs 27.5 tok/s) and the 0.8B
  7.46 vs 7.59 ms, five rounds each. So matvec prologues are restricted to cheap ops: SwiGLU, Exp,
  Log, Sqrt, Rsqrt, Div and RoPE never join one (`costly_prologue`, a fixed rule).
- (a) Gate/up interleaved rows + a pair epilogue. No recompute, but the stacked gate_up layout
  changes (strided g/u for the unfused graph, LoRA's slices, the CPU path) and the matvec body
  needs a lane exchange per column pair; the gain is bounded by the in-batch dispatch cost above
  (about 0.2% on the 9B, 0.5% on the 0.8B). Memory: none (the stacked weight is already a copy, an
  interleave is the same copy); load time: the same copy. Not built.

SwiGLU stays its own dispatch in decode; it is still a fusible member (prefill: the copies that
gather strided g and u fuse with it).

Interleaved A/B (6 rounds, medians, `bench_decode` defaults) against the previous main:

| Model | tok/s | GPU ms/token | dispatches / barriers per token | plan per step (us) |
|---|---|---|---|---|
| 9B | 27.4 -> 27.55 | 31.79 -> 31.56 | 660 / 450 -> 634 / 434 | 2314 -> 2283 |
| 0.8B | 93.15 -> 93.7 | 7.49 -> 7.47 | 493 / 338 -> 475 / 327 | 1672 -> 1602 |
| 4B 4-bit (dense, attention in all 36 layers) | 93.5 -> 93.45 | 9.35 -> 9.26 | 583 / 464 -> 511 / 430 | 345 -> 410 |

The 9B saves 16 RoPE dispatches (8 full-attention layers of 32) and 10 prologues; the 0.8B 12 and
6; the 4B 72 RoPE dispatches. In a dependent chain a norm + RoPE step went from 6.6 to 5.1 us; in the
models the q and k chains overlap other work, so the GPU gain is 0.1-0.2 ms. The plan was then rebuilt on
every decode step (the plan cache key included the K/V lengths), so planning was wall time: the 4B's
72 extra joins cost about 65 us per step, which cancelled its GPU gain (decode steps now hit the plan
cache: `eval/plan.rs`); on the hybrids the planner
now computes head kinds once and checks prologues on indices, so planning got cheaper. Logits
hashes unchanged (9B `e834e865fdc5804a`, 0.8B `d428b5f8736667a5`, 4B `c480f260ea2f7fa8`).

Evidence: `tests/fusion_rope.rs`. Mutants, each run against that file:

| Mutant | Killed by |
|---|---|
| the partner's normed value as `(x * w) * r` | `qk_norm_rope_one_dispatch` |
| the norm's rounding point dropped (partner read as the unrounded f32 norm) | `qk_norm_rope_one_dispatch`, `decoder_graphs_*` |
| RoPE pair signs swapped | all RoPE tests |
| wrong partner (split-half `dd + half - 1`; traditional: itself) | `qk_norm_rope_one_dispatch`, `rope_in_elementwise_regions` |
| RoPE output not stored | all RoPE tests |
| norm-row / rope-row guard removed | `rope_not_fused_across_rows` |
| SwiGLU member: gate and up swapped | `matvec_prologue`, `decoder_graphs_*` |
| SwiGLU member rounded through f16 (rounding point moved) | `matvec_prologue`, `decoder_graphs_*` |
| matvec prologue members never written (keep) | `matvec_prologue` |
| costly-prologue rule removed | `matvec_prologue`, `decoder_graphs_*` |
| SwiGLU's runtime -1 as a literal | survives: equivalent here (a sign flip and the multiply differ only on subnormal gates, and `rx_exp` flushes them: both give exp(0)) |

## What limits each shape

| Shape class | Limit | Evidence |
|---|---|---|
| M = 2048, N ≥ 2560 (prefill, dX) | FMA-loop instruction issue (three register operands per FMA; about 32 accumulators of register budget) | 85% of the FMA-loop ceiling; DRAM 17–60 GB/s; ablations above |
| M = 512 with N ≤ 4096 (o, down, qkv) | occupancy / tail: 320–384 threadgroups, 4–5 per core | 7.4 vs 8.3–8.9 TFLOP/s at M = 2048; split-K (more groups) gains 11–15%; BK 32 recovers +7–9% on qkv |
| M or N = r = 16, K ≥ 2048 (LoRA) | latency / parallelism: 32–40 threadgroups for 80 cores, each walking a 2–10k-step chain | 2x2 tiles (8x more threads) 2.4–2.7x; split-K adds 1.3–2.2x more |
| K = r = 16 (u) | output bandwidth | 630 GB/s |
| 1024³ and smaller | dispatch overhead / tail | `bench_matmul` 2.8 TFLOP/s through `Array` vs 7.0 TFLOP/s in-kernel |

## Split-K (analysis; it would be a contract change)

Prototype: S segments of K/S as one batched dispatch (batch stride = one segment along k), into f32
partials, then a fold in pinned segment order. Times include the fold, f32, in µs.

| Shape | Tile | S = 1 | S = 2 | S = 4 | S = 8 | S = 16 |
|---|---|---|---|---|---|---|
| 4B down M 2048 | 64x64 | 12250 | 11624 | 11360 | 11397 | 11591 |
| 4B down M 512 | 64x64 | 3461 | 3312 | 3101 | 2949 | 2950 |
| 4B o M 512 | 64x64 | 1464 | 1419 | 1322 | 1302 | 1345 |
| 4B down M 128 | 64x64 | 1732 | 1165 | 900 | 850 | 792 |
| 4B down M 16 | 16x32 2x2 | 670 | 328 | 250 | 208 | 195 |
| LoRA h (K 2560, N 16) | 32x16 2x2 | 171 | 92 | 69 | 67 | 76 |
| LoRA dh (K 9728, N 16) | 32x16 2x2 | 606 | 303 | 184 | 174 | 160 |
| LoRA dA (M 16, K 2048) | 32x64 4x4 | 275 | 138 | 83 | 67 | 75 |

**Verdict.**
- **Large prefill: no.** At M = 2048 the gain is 7%. At M = 512 it is 11–15% on o and down only,
  which are about 35% of the layer FLOPs: about 4% of a 512-token prefill and about 2% at 2048.
  That does not justify a second summation order.
- **Where it would help:** short prompts (M ≤ 128 with a large K: about 2x at M = 128, and up to 8x at
  M = 16 against the 64x64 tile) and the thin LoRA shapes (a further 1.3–2.2x after the small tiles).
  These are the same latency-bound, few-threadgroup regime as the decode matvec.
- **Recommendation.** If the matvec split-K option is adopted (pinned segments, e.g. 256 elements,
  each a chain from +0, folded in segment order; PERFORMANCE.md "Contract-level options"), extend that one
  definition opt-in to M ≤ 128 and to thin training matmuls. Do not add a separate prefill split-K.
  The small-tile configuration comes first, because it gets 2.4–2.7x with no contract change.

## llama.cpp reference

`llama-bench -p 512,2048 -n 0 -r 3 -fa 0,1` (ggml build 1579b0254) on Qwen3-VL-4B-Instruct Q4_K_M,
with a shared GPU:
- pp512: 1888 tok/s (fa 0), 1809 (fa 1);
- pp2048: 1743 (fa 0), 1821 (fa 1).

Our GGUF loader does not support the `qwen3vl` architecture yet, so ours was measured on the MLX
4-bit (g64) build of the same model: 887 tok/s at 512 and 971 at 2048 (wall medians). That is
**0.47 / 0.56x** llama.cpp. The formats differ, but both are 4-bit weights with the same FLOPs.

The linear layers are 7.27 GFLOP per token:
- llama.cpp's prefill is therefore at least 13.7 TFLOP/s on them, above our FMA-loop ceiling
  (10.7) and near the register outer-product ceiling. Its Metal `mul_mm` uses `simdgroup_matrix`
  8x8 tiles.
- Our `qmatmul` runs at 8–8.5 TFLOP/s.

Tile tuning plus fusion inside T2 projects to about 0.5 / 0.6x. The rest of the gap is the MMA path
that T2 excludes (roadmap-history.md Phase 6: "`simdgroup_matrix` matmul if it can be made exact, otherwise opt-in T1").

## Implementation plan (after the matvec agent's `matmul.metal` / `eval.rs` changes land)

1. **`RxMmDense` = `RxMmCfg<8, 4, 16, 8, 32>`** for the dense `matmul` kernels and generated fused
   matmul heads (`RxMatmulSmem` becomes `RxMmSmem<RxMmDense>`, 16 KiB).
   - `RxMmBig` (BK 16) stays for `qmatmul`, `gguf_matmul`, MoE gather and the attention stages until
     each is measured. GGUF's BK = 16 is one segment per column.
   - The host geometry (`MatmulParams::TILE_*`, `THREADS_*`) is unchanged.
   - Expected: +2–3% dense prefill and training; +7–9% on M = 512 qkv-like shapes.
2. **Thin configurations** `RxMmCfg<2, 2, 16, 8, 32>` (16x32) and `RxMmCfg<2, 2, 8, 16, 32>` (32x16).
   - Selected in the dense dispatch when M ≤ 32 or N ≤ 32 and K ≥ 512; plain and fused paths.
   - `rx_mm_fma_step` needs a float2 operand read for RM or RN = 2.
   - The staging constraint `LD % 4 == 0` holds for both (LD = 4 / 8).
   - The generated-kernel key must include the configuration, since the body and the dispatch
     geometry change together.
   - Expected: LoRA h/dh/dA/dB 2.4–2.7x; −3 to −5% training step (to be measured with `lora_train`
     at 2048 rows).
3. **Quantised fusion heads** (`head_kind` accepts `QMatmul` and `GgufMatmul`). Then the residual add
   (fusion 4) and bias (7) fuse with no other change.
4. **Gate/up interleave + pair epilogue** (fusion 2):
   - a `Linear::fuse` variant that interleaves gate/up rows;
   - an `rx_mm_tiles` epilogue form `epi2(r, j, g_acc, u_acc)` for even columns;
   - a SwiGLU-linear primitive in `nn.rs`.
5. **qkv and attention-output layout epilogues** (fusions 3 and 5).
6. Optional and contract-level: split-K for M ≤ 128 and thin shapes, only as an extension of the
   matvec segment definition.

**Tests** (each step gated by `make check` and the `bench_prefill` / `bench_decode` logits hashes,
which must be unchanged):
- **Bit identity against the current kernel.** Keep the BK 16 body reachable as a test-only
  instantiation, compiled with `Context::library_from(generated_source() + ...)`, as in the
  harness. Compare it byte for byte with the new configuration and with the CPU reference.
  - Inputs: random signs, exponents spread over [-12, 12] with heavy cancellation, ±0, subnormals,
    and inf/NaN in single rows and columns.
  - K: 0, 1, 3, 15, 16, 17, 31, 32, 33, 47, 64, 1001, and 32q + r for r in 1..31.
  - M and N: 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 200, and the real shapes.
  - Layouts: NT, NN, TN, strided views, and batch > 1 with and without broadcast.
  - Both thin selections and the boundary on each side of each threshold.
- **Mutation checks** (each must make a test fail):
  - k reversed inside a full tile (needs K ≥ 32 shapes);
  - two k steps swapped;
  - a chain not restarted: an accumulator carried across batch entries or output tiles (needs
    batch > 1 and several tiles per group);
  - a chain restarted at the second k tile;
  - FMA against padding past K in the last partial tile (caught by a −0 chain: fma(0, 0, −0) = +0)
    and by the inf/NaN rows;
  - float2 lanes swapped in the 2x2 step;
  - the thin threshold off by one, or a dispatch grid from the other configuration;
  - for fusion 2: g and u swapped in the pair epilogue, and SwiGLU from unrounded chain values (must
    differ from the unfused graph on bf16).
- **Fused == unfused** (`eval_with` fusion on/off) for every new head and epilogue, on the adversarial
  graphs of `tests/fusion.rs`.
- **Perf record.** Interleaved A/B medians on an idle GPU: `bench_matmul`, `bench_prefill
  --profile` (4B 4-bit, 512 and 2048 tokens) and a `lora_train` step at 2048 rows. Commit the tuning
  harness as an example only if the policy allows its raw encoder use outside the scheduler
  (`raw_compute_encoder_confined_to_the_scheduler`).

## Decode matrix-vector: narrow layers

Study of 2026-12-11 at `main` f9f293d (no kernel change kept; no contract change). Goal: cut the chain's
step so N = 4096 layers reach the bandwidth bound. Finding: in decode they are not bound by the
chain. `bench_matvec` now also times each shape inside a chain of dependent dispatches with about
1 GB of distinct weights (as decode runs them; one command buffer), fastest of 20, besides the old
single-dispatch time, which carries the command buffer's fixed cost (about 9 us: a 64x64 matvec
"takes" 9-15 us).

| bf16, M = 1, us, chained (GB/s) | 12352x4096 | 24576x4096 | 4096x12288 | 4096x4096 | 248320x4096 |
|---|---|---|---|---|---|
| matvec (unchanged) | 135.5 (747) | 279 (722) | 148-153 (660-680) | 51.7-52.6 (640-650) | 2570 (791) |
| bandwidth at 790 GB/s | 128 | 255 | 127 | 42.5 | 2575 |
| M = 2..4 (`matvec4`) | 198-207 | 344-363 | 217-219 | 74-76 | 2938-2971 |

- Where 4096x4096's time goes (variants of the kernel, chained, bits aside): as is 51.7 us; chains
  removed (producers stage, consumers idle) 50.5; weights not loaded (constant tiles, chains kept)
  37; neither 20-35; a pure register FMA chain in place of the tile reads equals "neither". So the
  chain is hidden behind the weight staging; a cheaper step cannot shorten these layers. With one
  threadgroup per core (N = 1024 or 1920, K = 4096) the layer takes 26-29 us, 0.8-0.9 us per
  128-k tile: a barrier (about 0.2 us per tile measured alone) plus a load round trip or 128
  consumer steps, whichever is longer, so the "8.7 ns step" is a tile period, not an FMA chain.
- Loads do not overlap a barrier: prefetching tiles 2-4 ahead in producer registers gives the
  same or worse time, and lanes loading their own columns straight from memory (no barrier, 8-32
  16-byte vectors in flight per lane) run 3x slower whatever the depth. Each tile period thus pays
  the load latency, and what a core has in flight is its threadgroups' tiles.
- Tried, all bit-identical (output hashes unchanged), none faster chained: register prefetch 2 or
  4 tiles; a software-pipelined consumer (next vector and x read before the current FMAs); tiles of
  384, 512 or 768 bytes per column (double-buffered, or one buffer with the next tile in producer
  registers: 2-35% slower); 8, 16 or 40 columns per threadgroup with 32-320 producers; 16-40
  columns per threadgroup chosen to spread N = 4096 evenly over the cores (152-256 groups). One
  observation not turned into a gain: N = 3840 (120 groups, 2 per core) runs at 778 GB/s against
  N = 4096's 640, but no split of 4096 columns into other group counts reproduced it.
- Decode, interleaved, medians of 3 (the commit adds only the dispatch guard below):
  Qwen3.5-9B 26.3-26.6 tok/s before and after, logits hash `e834e865fdc5804a` both; Qwen3.5-0.8B
  84-88 tok/s both, `d428b5f8736667a5` both.
- Dispatch guard: the matvec runs `MV_THREADS` (288) threads per threadgroup while pipeline
  creation only guarantees 256, so `eval::matmul::dispatch` now refuses (`Unsupported`) a pipeline,
  plain or fused, whose `maxTotalThreadsPerThreadgroup` is below the schedule's threadgroup.
- Tests: `matvec_order_sensitive` (inputs where every small product's rounding depends on its
  position between large cancelling ones; the test first shows in the reference that k reversed in
  a 16-byte block, two neighbouring columns swapped and K split into two partials each change at
  least a quarter of the outputs). Kernel mutants, each failing `tests/matvec.rs`: k reversed in a
  16-byte block, neighbouring columns' outputs swapped, each tile's partial added to the sum, a -0
  start, a 2^-20 start, the sum rounded to T per tile.

## Decode matrix-vector: the MoE router (`matvec1n`)

The router of Qwen3-30B-A3B is an F32 [128, 2048] matmul per layer and token. With 32 columns per
threadgroup, `matvec1` runs only 4 threadgroups, and each walks K in 32 tiles of 64 elements: the
tile round trips bound it, not bandwidth (1 MB in about 32 us). `matvec1n` (8 columns per
threadgroup, 1 KiB of each column per tile, the same 288 threads) runs 16 threadgroups through 8
tiles. It is chosen for plain one-row nodes with N <= 256 (`eval::matmul::narrow`; a fused head
keeps `matvec1`). Same chains, same bits.

| M3 Ultra, per-node profile on the real model (`bench_decode --trace`) | `matvec1` | `matvec1n` |
|---|---|---|
| router, F32 [128, 2048] | 35.8 us | 27.9 us |

On bf16 (`bench_matvec`, chained, N = 128 to 512, K = 2048) both take 21 to 24 us: the 2048-long
dependent FMA chain itself is then the floor, so the gain is confined to f32's shorter tiles.

## Flash attention prefill (opt-in `--attn flash`; same definition, same bits)

The opt-in flash attention (FP_CONTRACT.md, "Flash attention (opt-in)") was tuned for long chunked
prefills (Tq 2048 against 8k-128k cached keys) without touching its pinned blocks, segments, combine
order or exp. Every variant below gave the same output bits (hashes of each timed shape, plus the
flash tests); GPU times are per call, H 32 / Hkv 8 / D 128, M3 Ultra, minimum of 2-3 interleaved runs.

- **Before:** one 128-thread threadgroup per 8 query rows; each FMA of the score and value chains
  paid one threadgroup read (q or p), and each K/V element fed 8 rows. One call (bf16, Tq 2048):
  9.2 ms at depth 0, 278 ms at 32k, 563 ms at 64k, 1137 ms at 128k (~4 TFLOP/s).
- **Now** (`flash_prefill_r16_t{NT}`): 16 rows per threadgroup, segments in 64-key chunks; a score
  thread runs 4 rows' chains for its key (one K element feeds 4 chains), a value thread 2 or 4 rows
  x 4 dims (one V element feeds 2-4 chains, one p read feeds 4). bf16: 7.3 / 226 / 453 / 914 ms
  (-20%, ~5 TFLOP/s). f32 (the GGUF cache): 128 threads, 267 vs 291 ms at 32k and 564 vs 598 at 64k
  (-6 to -8%); with 256 threads f32 was 17% *slower* than before, hence the dtype rule. Model
  level (Qwen3-8B Q4_K_M, f32 cache, profiled attention per 2048-token call): 4.73 -> 4.34 s at 14k,
  11.46 -> 10.42 s at 31k, 15.48 -> 14.20 s at 47k.
- **Sweep** (rows x threads x key chunk; bf16 at depth 64k, f32 at 32k): 32 rows (4 x 4 outputs per
  thread) -14% slower than 16; 8 rows, 64 threads, 32- or 128-key chunks, 8 or 16 rows per score
  thread: slower. K/V vector loads: vec4 same as scalar, vec2 15-35% slower. A
  `max_total_threads_per_threadgroup` bound: no change (every variant reported 1024 threads, so no
  register-pressure signal).
- **Ablations** (wrong bits, timing only; bf16 64k, 437 ms): no score FMAs 459, no K loads 453, no
  value FMAs 328, no V loads 351, no exp 428, no softmax 376. No phase dominates. A
  simdgroup-independent schedule (each simdgroup owns 4 rows and runs all three phases with no
  threadgroup barriers, the score staying in its key's lane through the softmax) tied the tiled one
  (453 vs 456-462 ms), so barriers and phase serialisation are not the limit either.
- **A trap:** q / p tiles declared `float4` and written per component by different threads
  (`qs[r][d / 4][d % 4] = x`) lose updates: the component store compiles to a 16-byte
  read-modify-write. Reads through a `float4` view are fine; whole-`float4` writes are fine.
  `tile_and_vector_boundaries` catches that variant.
- **Gap to llama.cpp** (`-fa 1`, same file, LONG_CONTEXT_BENCH.md): whole-prompt prefill 128k 226
  tok/s vs ours 73 (measured with the 256-thread f32 tile, before the dtype rule). llama.cpp's
  flash kernel runs both products on `simdgroup_matrix` f16 tiles with f16 K/V; ours runs in-order
  f32 FMA chains on an f32 cache (twice the bytes) at ~4-5 TFLOP/s. The dense matmul study above
  puts the MMA share at about 2x; f32 vs f16 K/V traffic is most of the rest. Neither is reachable
  inside T2 without a contract change (FP_CONTRACT.md: no `simdgroup_matrix`; a bf16 KV cache for
  GGUF models would be a new, separately pinned cache mode).
