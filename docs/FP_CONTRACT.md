# Floating-point contract

This document is the single source of truth: `reference::ops` implements it, and every kernel must match
the reference built on those primitives. Every rule below was **measured** on Apple M3 Ultra, macOS 27.2.1, by the tests named alongside it.
If any of those tests fail after an OS, Xcode or hardware change, the bit-exactness
guarantees are void until this document has been re-checked.

## Tiers

| Tier | Guarantee | Status |
|---|---|---|
| T0 | Same input, chip and OS → same bits on every run | required for every kernel |
| T1 | Same bits across Apple GPU generations and macOS updates | goal; verified by re-running the suite on each machine and OS |
| **T2** | GPU output == `reference` crate output, bit for bit | **the contract for every kernel** |

## Compilation (enforced by `CompileOptions::bit_exact()` + `msl/prelude.metal`)

- `MTLCompileOptions.mathMode = Safe`
- `MTLCompileOptions.mathFloatingPointFunctions = Precise`
- `languageVersion = 3.2` (pinned)
- `#pragma METAL fp math_mode(safe)`
- `#pragma METAL fp contract(off)` — **required**. Without it the compiler fused `x*z+x` into
  an FMA for 35% of the inputs (`fp_probe::contraction_is_off`).
- Shaders are compiled at runtime by the OS compiler (`newLibraryWithSource`); no Xcode toolchain is needed.

## f32 arithmetic semantics (`reference::ops`)

| Rule | Evidence |
|---|---|
| `+ - * / sqrt fma` are IEEE-754 round-to-nearest-even | `fp_probe::arithmetic_matches_reference_ops` (1M mixed inputs each) |
| **DAZ**: subnormal inputs read as a zero of the same sign | same |
| **FTZ, tininess detected *before* rounding**: if the exact result's magnitude is below 2^-126, the result is a signed zero, even when IEEE rounding would round it up to 2^-126 | `fp_probe::ftz_tininess_is_detected_before_rounding` (a model that rounds first and then flushes is wrong in 32 mul cases and 132 fma cases, the fma ones including cancellations `a*b + c` that land near 2^-126) |
| `sqrt` correctly rounded, all 2^32 inputs | `probe::exhaustive` (`fpcheck --full`) |
| `/` correctly rounded: all 2^32 f16-valued pairs, plus 16M random pairs near the overflow/underflow extremes | `probe::exhaustive` (`fpcheck --full`) |
| `rsqrt` correctly rounded, all 2^32 inputs (MSL does not promise this; it was measured) | `probe::exhaustive` (`fpcheck --full`) |

Consequence: a reference op may use **only** `reference::ops::{add, sub, mul, div, sqrt, rsqrt, fma, rint, round}`
plus exact operations (comparisons, bit manipulation, exact int↔float conversions). Raw f32 `+`/`*` in
reference code is a bug, because it keeps subnormals that the GPU flushes.

## NaN

Owned kernels are compared on exact bits, including NaN; hardware probes accept any NaN. Every kernel stores the canonical NaN: f32 `0x7fc00000`, f16 `0x7e00`, bf16 `0x7fc0`. NaN payload propagation
is hardware-defined, so it is never part of the contract.

## Transcendentals

Never use `metal::exp`, `precise::exp` and similar, or `f32::exp` and similar. Every transcendental is
owned: written in `reference/src/math.rs` and mirrored line for line in `kernels/src/msl/math.metal`.
- `exp_f32`: all 2^32 inputs are bit-identical between GPU and reference (`probe::exhaustive`,
  about 5 s); accuracy is ≤ 3 ULP across the normal output range.
- `log_f32`: the musl/fdlibm `logf` reduction and polynomial as an exact op sequence (separate
  roundings, no fma; see `reference/src/math.rs`). Subnormal inputs flush to ±0 (as GPU arithmetic
  does), so they give -inf; x < 0 gives NaN. All 2^32 inputs are bit-identical GPU vs reference
  (fpcheck --full; all f16 and bf16 inputs in the fast check). Accuracy is ≤ 1 ULP for every normal
  positive input (checked exhaustively).
- `sqrt`, `rsqrt` elementwise are the hardware instructions, correctly rounded under the FTZ model:
  measured over all 2^32 inputs. They are not owned code, so any chip or OS change shows up in fpcheck.
- `logsumexp(x)` = `m + log(sum(exp(x - m)))` and `log_softmax(x)` = `(x - m) - log(sum(exp(x - m)))`,
  graphs of the ops above, with `m = where(|max(x)| == inf, 0, max(x))`. `logsumexp` never computes
  inf - inf: an all -inf row gives -inf, and a row containing +inf gives +inf. `log_softmax` of an all
  -inf row is NaN, since it is -inf - (-inf) and the distribution is undefined. In a row containing +inf,
  that element is NaN and the others are -inf. Mask rows so that at least one entry is finite.
- Reducing over an empty axis list returns the input unchanged: no reduction runs, so nothing is
  flushed or canonicalised.

## Conversions

| Conversion | Rule |
|---|---|
| f16 → f32 | exact (hardware or reference) |
| f32 → f16 | hardware `half()` is exact RNE including f16 subnormal outputs; allowed (`fp_probe::hardware_conversions_match_measured_models`) |
| bf16 → f32 | bit shift |
| f32 → bf16 | **bit manipulation only** (`rx_f32_to_bf16`): RNE on the bits, **keeping** subnormal bits exactly as the CPU does. Hardware `bfloat()` zeroes subnormal inputs first and is not used by kernels |

## Dtypes (f32, f16, bf16): "widen, compute, round"

Every op loads its inputs **exactly** into f32 and computes in f32 with the `reference::ops` semantics
above (DAZ, FTZ, correctly rounded). It stores the result in the output dtype with round-to-nearest-even
and a canonical NaN (`reference::dtype::Dtype::{load, store}` ↔ `dtype.metal`).

- For `+ - * / sqrt` this gives the correctly rounded f16/bf16 result. f32 has p = 24 ≥ 2p + 2 bits for
  f16 (p = 11) and bf16 (p = 8), so double rounding is harmless. The one exception is the f32 flush:
  bf16 values below 2^-126 are flushed, not rounded to bf16 subnormals.
- Reductions accumulate in f32 through the fixed tree and round once, at the end.
- Casts are load then store: exact widening, RNE narrowing, no arithmetic (so no DAZ). Raw subnormal
  bits survive f32↔bf16, as on the CPU.
- Binary ops require equal dtypes. There is no implicit promotion; use `astype`.
- Evidence: `rustmlx/tests/dtypes.rs`. It tests every f16 and bf16 value for widen, round-trip,
  cross-casts and `exp`, plus tie-point and random f32→f16/bf16 narrowing, broadcast `+ - * /` over
  random bit patterns, and `sum`, all on both streams against an oracle built from `reference::fp`.

## Reductions

- The tree shape is part of the op's spec (`reference/src/reduce.rs`). Fixed 256-thread threadgroups,
  32-lane xor butterflies, no atomics, no dependence on device-reported sizes.
- The pipeline cache rejects any device whose `threadExecutionWidth` is not 32.
- One tree (`reference::reduce::tree`, `rx_tg_*`) serves sum, mean, max, argmax and the sums inside
  softmax and the norms.
- **mean** = tree-sum / n. The division is one rounding; n is converted to f32 with RNE on the host.
- **max / argmax are selections.** Values are flushed *by bit manipulation* before any compare, so the
  result never depends on whether the hardware flushes compare operands. NaN propagates (max returns the
  canonical NaN; argmax the first NaN's index). Ties, incl. +0 vs -0, go to +0 (max) or the lowest
  index (argmax). Both combines are commutative and associative: any grouping picks the same element
  (argmax rows > 2048: blocks + a merge). Empty rows: max -inf, mean NaN, argmax an error. `u32` indices.

## Softmax and norms (`reference::norm` ↔ `norm.metal`)

All of these work on the last axis, one threadgroup per row, with every product and sum written out as a
separate primitive (contraction is off):

- **softmax:** m = max (as above), e_i = exp_f32(x_i - m), s = tree-sum(e), y_i = e_i / s. The kernel
  recomputes e_i in the final pass instead of storing it; same inputs and same ops give the same bits. A row
  whose max is ±inf or NaN becomes NaN.
- **RMSNorm:** r = rsqrt(tree-sum(x_i * x_i) / n + eps); y_i = (x_i * r) * w_i.
- **LayerNorm (two-pass):** mu = tree-sum(x) / n; var = tree-sum((x_i - mu)^2) / n;
  y_i = ((x_i - mu) * rsqrt(var + eps)) * w_i + b_i.
- Evidence: `rustmlx/tests/norms.rs`, which runs every op in f32, f16 and bf16 over row lengths around the
  256/32 tree boundaries, with NaN, ±0, subnormals, ±inf and ties. A mutation check (reordering one
  multiply in GPU RMSNorm) makes the GPU and CPU streams differ, so the test does detect order changes.

## Matmul (`reference::linalg` ↔ `matmul.metal`)

- C[i, j] = one FMA chain in k order: `acc = +0; for k in 0..K { acc = fma(A[i,k], B[k,j], acc) }` with
  `ops::fma` semantics, then a single store in the output dtype. K = 0 gives +0.
- Two schedules, same bits: tiled (64×64 output tiles, 16-wide k tiles) and, for M ≤ 4 (decode),
  matrix-vector (`matvec.metal`, one lane per output column; 32 columns per threadgroup, or 8 with longer k tiles for a plain one-row node with N ≤ 256, `matvec1n`). Both stage exactly widened values through
  threadgroup memory, walk k in order and stop at K (no `fma` against padding: 0 × inf gives NaN).
- Operands may be strided or transposed views (`x.matmul(&w.t())` reads `w` in place). Broadcast batch
  dims are used in place when they collapse to one stride, and copied otherwise.
- Dense matmul has no split-K; `simdgroup_matrix` is not part of T2. The only split-K is the pinned
  segmentation of the quantised matmul family (next section).
- Evidence: `tests/matmul.rs` and `tests/matvec.rs` (tile edges, M = 1..5, every dtype and weight
  layout, batches, K = 0, cancellation, NaN/inf/subnormals, order-sensitive inputs, fused epilogues;
  matvec rows == tiled rows). Mutants caught: k reversed in a tile; for matvec also k reversed in a
  16-byte block, neighbouring columns swapped, a -0 or 2^-20 start, K split in two partials, each
  tile's partial added to the sum, the sum rounded to T per tile.

## RoPE (`reference::rope` ↔ `rope.metal`)

Pinned in its own file: [FP_CONTRACT_ROPE.md](FP_CONTRACT_ROPE.md). Tables are input data, computed on
the host in f64 with owned `exp`/`ln`/`sin_cos` (IEEE `+ − · /` only; |angle| ≤ 1.6e6), including the
frequency scaling schemes (linear, dynamic NTK, llama3, YaRN and its attention factor) and the rotary-dims
rule; the rotation `y1 = x1·c − x2·s`, `y2 = x2·c + x1·s` (each product rounded) is the GPU-mirrored kernel.

## bf16/f16 model path

Weights stay in their stored dtype (bf16/f16) in memory and are widened exactly to f32 on load. Every product
and sum accumulates in f32 (matmul FMA chains, reduction trees). Each op's output is rounded to its dtype with
RNE (bf16 via bit manipulation) **at exactly the points where the unfused graph stores a tensor**, and nowhere
else. A fused kernel must reproduce those intermediate roundings; that is what makes "fusion never changes
bits" a testable claim.

## Attention (`reference::attention` ↔ `attention.metal`)

Fused attention is *defined* as the unfused graph `softmax((q @ kᵀ) * scale + mask) @ v`, op for op,
including every intermediate rounding R = store-then-load in the dtype:

- `s_j = R(dot_chain_d(q, k_j))`, then `s_j = R(s_j * R(scale))`, then (masked modes) `s_j = R(s_j + mask_j)`
  with `mask_j ∈ {+0, -inf}`.
- `p = R(softmax_row(s))`: fixed-tree max with bit-flush, exp, fixed-tree sum, divide.
- `o_d = dot_chain_j(p_j, v_jd)` in key order, stored once.
- Visibility: key j is visible to query i iff `j <= offset + i` and, with window w > 0, `(offset + i) - j < w`.
  A fully masked row is NaN (as softmax of an all -inf row). Tk = 0 gives +0.
- Kernels (any schedule must give exactly the bits above):
  - Decode (few query rows): three stages, scores, then the softmax tree, then P @ V with each output one chain
    in key order.
  - Prefill: query rows in chunks, also in three stages: scores via the tiled matmul (then the scale and mask
    roundings), the unchanged softmax tree, and P @ V via the tiled matmul.
  - Causal skip: when a GPU-side check proves Q, K and V finite and no dot product can overflow, every masked
    score is exactly -inf. Fully masked tiles are then not computed, softmax stops at the query's position, and
    P @ V chains stop at the last visible key. Each skipped term changes nothing exactly, except that a chain
    ending at -0 becomes +0 when a skipped value has a clear sign bit, as the full chain would; the kernel applies
    that correction. When the check fails, nothing is skipped.
  - Decode scratch is bounded: rows run in passes under a fixed cap, and a row past the cap runs the single-pass
    fused kernel (which also serves Tk = 0): [FP_CONTRACT_ATTENTION_SCRATCH.md](FP_CONTRACT_ATTENTION_SCRATCH.md).
  - GQA maps query head h to kv head `h / (H / Hkv)`.
- Evidence: `rustmlx/tests/attention.rs`. Fused == unfused graph == CPU stream in f32/f16/bf16, for no mask,
  causal, KV-cache offsets, sliding windows, GQA/MQA, Tk crossing 256-key blocks, D up to 256, fully masked
  rows and inputs at odd offsets. Dropping the rounding of p is detected.

## Flash attention (opt-in; `reference::flash_attention` ↔ `flash_attention.metal`)

An **opt-in** attention mode (`AttnImpl::Flash`, `generate --attn flash`). It is never the default, and the
default (exact) attention above is unchanged. Flash attention is **its own numerical definition**: an online
softmax over fixed key blocks and fixed key segments, pinned below. GPU == CPU bit for bit (T2) and
deterministic, but its results differ from default attention by rounding. In the contract's sense it is a
**different model**: outputs, logits and tokens are compared with default attention only for closeness.
Over a window/sinks or quantised KV cache, flash has its own pinned definitions (one per combination):
[FP_CONTRACT_FLASH_KV.md](FP_CONTRACT_FLASH_KV.md).

Notation: `R(x)` = store-then-load in the activation dtype. `+ · fma` are `reference::ops`; `exp` is the owned
`exp_f32`; `max` is the selection max of "Reductions" (operands flushed by bits, NaN wins canonically, +0 beats
−0; commutative and associative, so its evaluation order never matters). All state is f32.

Constants: **block** B = 32 keys, **segment** S = 128 keys (4 blocks). Block β holds keys `32β .. min(32β+32, Tk)`,
segment σ holds blocks `4σ .. 4σ+3`. Both are processed in ascending key order.

Per query row (b, h, i), with kv head `h / (H / Hkv)` (GQA) and visibility exactly as in default attention
(key j visible iff `j ≤ offset + i` and, with window w > 0, `offset + i − j < w`; every key visible without a mask):

1. **Scores.** Visible key j: `s_j = R(dot_chain_d(q, k_j))`, `s_j = R(s_j · R(scale))`, and in masked modes
   `s_j = R(s_j + (+0))`, then flushed by bits (the default's rounding sequence for a visible key). A key that
   is not visible is *excluded*: `s_j = −inf`, and its dot product is never computed. (Default attention
   computes `R(s_j + −inf)` instead; the two differ only when `R(s_j · scale)` is +inf or NaN, where the
   default yields NaN.)
2. **Segment partial** (m, l, o_d), from (−inf, +0, +0). For each block β of the segment, in order:
   1. `m_b = max_j s_j` over the block's keys (padding lanes j ≥ Tk hold −inf).
   2. If `m_b = −inf` (no visible key, or every score −inf) the block is **skipped**: the state is unchanged.
   3. `m' = max(m, m_b)`.
   4. `α = exp(m − m')`. On the first contributing block m = −inf, so `m − m' = −inf` and α = +0 (also when
      m' = +inf); a NaN m' gives α = NaN.
   5. `p_j = exp(s_j − m')` for every key of the block (a masked key gives exp(−inf) = +0). p is f32, never
      rounded to the dtype.
   6. `σ_b` = 32-lane xor butterfly sum: lane t holds `p_{32β+t}` (+0 for j ≥ Tk); for off = 16, 8, 4, 2, 1:
      `v[t] = v[t] + v[t ^ off]`; σ_b = v[0] (every lane holds the same value, since + is commutative).
   7. `l = fma(l, α, σ_b)`.
   8. For each output dimension d: `c = o_d · α`, then one FMA chain over the block's **visible** keys in
      ascending order, `c = fma(p_j, v_jd, c)`; `o_d = c`. (Masked keys have p_j = +0 but are not chained, so a
      row's result depends only on its visible keys and their positions: a cached decode step equals the
      matching prefill row bit for bit, and inf/NaN in a masked key's v never reaches the output.)
   9. `m = m'`.
3. **Segment combine** (M, L, O_d), from (−inf, +0, +0). For each segment σ in ascending order, with partial
   (m, l, o): if `m = −inf` it is skipped; otherwise `M' = max(M, m)`, `a = exp(M − M')`, `c = exp(m − M')`,
   `L = fma(L, a, l · c)`, `O_d = fma(O_d, a, o_d · c)`, `M = M'`.
4. **Output.** `y_d = store(O_d / L)`: one f32 division (rounded once), then one store in the activation dtype
   (RNE, canonical NaN).

Special cases (all follow from the steps; none is a separate rule except the two skips):
- A row with no contributing block (fully masked, Tk = 0, or every visible score −inf): L = +0, O = +0, so
  `y = 0/0 = NaN`, as a fully masked row is NaN in default attention. (Default attention gives +0 for Tk = 0.)
- A NaN score makes that block's m_b NaN and the whole row NaN. A +inf score makes `p_j = exp(inf − inf) = NaN`
  and the row NaN (default attention: also NaN).
- Large finite scores never overflow: every exp argument is `≤ 0` (`s_j ≤ m'`, `m ≤ m'`).
- Tk not a multiple of 32 or 128: the last block and segment are partial (padding as in 2.1 and 2.6; the
  chains of 2.8 stop at Tk).
- inf or NaN in a visible key's v affect only the dimensions they touch, through the FMA chains
  (`fma(+0, inf, c) = NaN` even when that key's p underflowed to +0).

Kernels (each evaluates exactly the ops above, in the same order per row):
- **Decode** (Tq ≤ 4): one 128-thread threadgroup per (b, kv head, segment, R ≤ 8 rows of the GQA group);
  the group's query heads share each K/V read. Thread t computes key t's scores for all R rows (one dot chain
  each) into threadgroup memory; one simdgroup per row runs steps 2.1–2.7 (lane = key); thread t then runs
  the chains of 2.8 for dims t (and t + 128) of all rows. Partials (m, l, o) are written as exact f32; a
  combine kernel (one thread per row and dimension) runs steps 3 and 4. With a single segment the decode
  kernel applies steps 3–4 itself.
- **Prefill** (Tq > 4): one threadgroup of 256 threads (128 for f32, D ≤ 128) per (b, kv head, 16
  rows). A thread runs 4 or 8 score chains (4 rows × 1 or 2 keys) and 8 or 16 value chains (2 or 4
  rows × 4 dims) over 64-key segment chunks, step 3 in registers. Segments no row of the threadgroup sees (m = −inf for every
  row: step 3 skips them) are not run.
- Autodiff through flash attention is refused (`Error::Unsupported`) in v1: training uses default attention.
- Evidence: `rustmlx/tests/flash_attention.rs`. GPU == CPU on random and adversarial inputs (−inf masks, NaN
  and inf in q/k/v, scores up to 1e30, Tk = 1 and Tk off the 32/128 grid, GQA/MQA, sliding windows, cache
  offsets, f32/f16/bf16, both schedules); both equal an independent hand-written oracle of the steps above;
  a decode row equals the matching prefill row, and a model's cached decode equals its prefill; mutants of
  the oracle (block order reversed, `l·α + σ` rounded twice instead of one fma, the rescale applied after
  the block's chain instead of before it, block size 16 or 64, segment size 256, the final division dropped)
  are each detected. Flash vs default attention is checked for closeness
  only.

## Quantised matmul family: f32 weights in the chain, pinned K segments

**A documented definition change (v2).** It applies to every matmul over quantised weights:
`quantized_matmul` (MLX affine; `qmatvec`, `qmatmul`), `gguf_matmul` (every GGUF format; `gguf_qmatvec`,
`gguf_qmatmul`), `gather_qmatmul` (quantised MoE experts; `gather_qmatvec`, `gather_qmatmul`) and
`gather_gguf_matmul` (GGUF MoE experts; `gather_gguf_qmatvec`, `gather_gguf_qmatmul`, and the decode gate + up `gather_gguf_qmatvec_swiglu`), in every schedule (decode matrix-vector and prefill tiles alike). Outputs differ from earlier versions: for
bf16/f16 activations through rule 1 (MLX affine models such as the 4B, GGUF files with an F16/BF16
embedding), and for every model through rule 2 whenever K > 256. Nothing else changes: dense
`matmul`, the dense `gather_matmul`, attention, the LoRA adapter matmuls and the stand-alone
`dequantize` / `gguf_dequantize` ops (stored tensors, still rounded to their dtype) keep their
definitions.

For one output `y[i, n]` with activation row `x` (dtype T, length K) and quantised weight row `n`:

1. **Weights stay f32.** `w_k = dequant_f32(W)[n, k]`: the format's dequantisation formula evaluated in f32
   with `reference::ops`, **without** the final rounding R to the activation dtype. Affine:
   `w = fma(load(scale), q, load(bias))` (scale and bias widened exactly from their stored dtype). GGUF:
   the formula listed under "Dequantisation" before its R (`reference::gguf::dequant_f32`). For f32
   activations R was already the identity, so rule 1 alone changes no f32 bit.
2. **Segments.** `S = 256` (`reference::linalg::QSEG`; one K-quant super-block, a multiple of every
   affine group (32/64/128) and every GGUF block (32/256), so a scale group never straddles a segment).
   Segment `s` (0 ≤ s < ceil(K/S)) holds k in `[s·S, min(K, (s+1)·S))`; when S does not divide K the last
   segment is shorter, and K < S is a single segment.
3. **Segment chains.** `p_s = +0; for k in segment s, in order: p_s = fma(load(x_k), w_k, p_s)`, each
   chain from +0 (`ops::fma`: one rounding per step, DAZ/FTZ).
4. **Fold.** A **sequential left fold in ascending segment order**, never a tree:
   `acc = p_0; for s in 1..: acc = add(acc, p_s)` (`ops::add`), with **no intermediate rounding** (every
   `p_s` and `acc` is f32; rule 5 is the only rounding). The matrix-vector kernel's threadgroup partials
   are combined the same way: one lane per column adds them in segment order, round after round of
   segments. Equivalent forms (same bits for every input): starting from `acc = -0` (the identity of
   `add` for every value that is not f32-subnormal, including ±0, ±inf and NaN, and a chain result is
   never subnormal under FTZ; kernels use it), and either operand order of one `add` (IEEE addition is
   commutative), so any order of exactly 2 segments or of the first two. Orders that move a later
   segment differ on some inputs (kill matrix: docs/MUTATION.md).
5. **Store.** `y = R_T(acc)`: the only rounding to T.

So `y = R_T(fold_s chain_s(load(x_k), dequant_f32(w_k)))`, and for K ≤ 256 `y = R_T(chain_k(...))`, the old
chain with f32 weights.

- **One definition for every row count.** The bits of an output depend only on its own x row and weight
  row: never on M, the batch, the number of rows in the call, the kernel chosen (matrix-vector for rows ≤ 4,
  tiled above; the gathered decode schedule up to 32 rows) or its tile shape. Hence cached decode ==
  prefill, a batched (or padded) row == the same row alone, and training (prefill-shaped) computes the
  same function as inference.
- **The unfused graph.** `y = astype(fold_s(matmul(f32(x)[.., seg s], dequant_f32(W)[:, seg s].T)), T)` with
  the f32 `add`s in segment order: every op is an existing T2 op (a dense f32 matmul over a K-slice is
  exactly `p_s`), so the fused kernels are checked against this graph bit for bit.
- **No other split.** This is the only split-K in the runtime: S and the fold order are pinned, there are no
  atomics, and dense matmul stays one chain per output.
- **Kernels** (each a schedule of the definition above):
  - matrix-vector (`rx_qmv_row`: `qmatvec`, `gguf_qmatvec`, the gathered kernels; `rx_qmv_rows` runs it for two weight matrices over one staged x, each its own chains and fold): one lane per
    (output column, segment); 32 lanes of a simdgroup take 32 columns of the same segment, the simdgroups
    of a threadgroup take consecutive segments; each lane loads, dequantises and chains its own segment;
    the partials go through threadgroup memory and one lane per column folds them in segment order
    (rounds of up to 8 segments when K > 2048);
  - tiled (`rx_mm_tiles` with segment size S, every quantised prefill path): each thread's chains restart
    at +0 at every segment boundary (every 16th k tile) and are added into a running f32 total there (the
    left fold), so one extra accumulator per output is live.
- **Autodiff is unchanged:** `quantized_matmul`, `gguf_matmul` and `gather_qmatmul` still differentiate
  w.r.t. x only, `dx = g @ W` with W the *stored* dequantised weights (`dequantize` in x's dtype, a
  tensor), as a dense matmul over N. For f32 activations this is the transpose of the forward's weights
  exactly; for bf16/f16 it uses the weights rounded to T (as before), not the f32 values of rule 1.
- **Accuracy.** Rule 1 removes one rounding per weight; rule 2 shortens the error-accumulating chain from
  K to S terms plus a fold of ceil(K/S) terms. Measured against f64 on real Qwen3-VL-4B 4-bit layers
  (`examples/qmm_quality`; docs/ROADMAP.md, "Performance analysis", split-K round): the f32 accumulator's
  mean error fell from about 1e-3 to about 1e-7 of the outputs' RMS, and the stored bf16 outputs' from
  1.2-1.7e-3 to 0.9-1.1e-3 (the floor of rounding the exact value to bf16).
- Evidence: `rustmlx/tests/quant.rs`, `gguf_quant/`, `moe_ops.rs` (GPU == CPU == the unfused graph above
  == an independent host oracle, for every format in f32/f16/bf16; decode and prefill shapes, M = 4 and 5,
  K a multiple of S, K not a multiple of S, K < S; batched and strided x), the model, LoRA and MoE tests
  (cached decode == prefill, batched == single). Mutants caught: the merge-step kill matrix
  (`tests/qmm_mutants.rs`, docs/MUTATION.md); S changed on one side, the dequantised weight rounded to T
  again, decode and prefill segmented differently.

## Quantised matmul (`reference::quant` ↔ `quant.metal`)

- **Format (MLX-compatible):** W [N, K] is quantised along K in groups of 32/64/128 at 4 or 8 bits, packed
  little-endian into u32 words (value j of a word at bits `[j·bits, (j+1)·bits)`), giving `wq` [N, K·bits/32].
  `scales` and `biases` are [N, K/group] in the model dtype.
- **Dequantisation:** `w[n,k] = R(fma(scale, q, bias))`, a single FMA rounded to the dtype as a stored
  dequantised weight would be. `q` converts to f32 exactly.
- `quantized_matmul(x, w)` is defined by "Quantised matmul family" above: f32 weights
  `fma(scale, q, bias)` in 256-element segment chains folded in order, one rounding to x's dtype. (Before
  v2 it was `matmul(x, dequantize(w).T)`, one chain over the rounded weights.) This gives MLX *format*
  compatibility, not MLX bit compatibility. `dequantize` itself still rounds: `R(fma(scale, q, bias))`.
- `rustmlx::quantize` (host side, deterministic, uses only `ops`): bias = group min, scale = (max - min) /
  (2^bits - 1) (1 for a constant group), both rounded to the dtype; then `q = clamp(rint((w - bias) / scale))`
  using the rounded parameters. Non-finite weights, and groups whose range or rounded parameters are not
  finite in the dtype, are rejected. Round-trip error is at most half a step (`s/2`) for f32. For f16/bf16
  it is at most `s/2 + (2^bits - 1)·|range/(2^bits - 1) - s| + |min - b|` (clamping after the scale and
  bias are rounded) plus the final rounding of the result to the dtype. For 8-bit bf16 that is about one
  step, not half (measured 0.8 on uniform data).
- Evidence: `rustmlx/tests/quant.rs`, and `reference::quant` tests for the bound in each dtype. In 3 dtypes × {4, 8} bits × {32, 64, 128} groups × decode and prefill
  shapes, dequantize equals the reference oracle and fused equals unfused on both streams, plus batched
  inputs. A two-rounding dequant (`s*q + b`) is detected. Since the fused and unfused kernels share the
  dequant helper, the oracle and CPU-stream comparisons are what guard the formula.

## GGUF quantisation (`reference::gguf` ↔ `gguf.metal`)

Source of the formats: llama.cpp `ggml/src/ggml-common.h` (`block_q8_0`, `block_q4_K`, `block_q6_K`) and
`ggml/src/ggml-quants.c` (`dequantize_row_q8_0`, `dequantize_row_q4_K`, `get_scale_min_k4`,
`dequantize_row_q6_K`), read at commit `39e0748` (2026-12); Q6_K (and `ggml-metal.metal`'s `dequantize_q6_K`)
read at commit `312cf03` (2026-12). The other types (`block_q2_K`, `block_q3_K`, `block_q5_K`, `block_q4_0`,
`block_q4_1`, `block_q5_0`, `block_q5_1`, `block_iq4_nl`, `block_iq4_xs`, `kvalues_iq4nl`, and their
`dequantize_row_*`; `ggml-metal.metal`'s `dequantize_*`) were also read at `312cf03`. `llama-quantize ... F32`
dequantises through `ggml.c`'s `type_traits[t].to_float`, which is exactly these C functions for every type here.
**Our reference defines the bits**; agreement with llama.cpp is a reported bound.

- **Blocks (GGUF, little-endian, packed, no padding).** A GGUF tensor with `ne = [K, N]` (K innermost) is N
  rows of K/QK blocks each, rows back to back; in rustmlx shape order it is `[N, K]` (the last axis is the
  quantised one, K a multiple of QK).
  - **Q8_0**: QK = 32, 34 bytes: `d` (f16), then `qs[32]` (int8, two's complement). Element `i` of the block
    is `qs[i]`.
  - **Q4_K**: QK = 256, 144 bytes: `d` (f16), `dmin` (f16), `scales[12]`, `qs[128]`. Byte `qs[32c + l]`
    (c in 0..4, l in 0..32) holds element `64c + l` in its low nibble and element `64c + 32 + l` in its high
    nibble. Element `e` belongs to sub-block `j = e / 32`, whose 6-bit scale and min are
    `get_scale_min_k4(j)`: for j < 4, `sc = scales[j] & 63`, `m = scales[j+4] & 63`; for j ≥ 4,
    `sc = (scales[j+4] & 0xF) | ((scales[j-4] >> 6) << 4)`, `m = (scales[j+4] >> 4) | ((scales[j] >> 6) << 4)`.
  - **Q6_K**: QK = 256, 210 bytes: `ql[128]` (low 4 bits), `qh[64]` (high 2 bits), `scales[16]` (int8, two's
    complement), `d` (f16, last). Element `e = 128h + 32t + l` (h in 0..2, t in 0..4, l in 0..32) has the
    6-bit `q = lo | (hi << 4)` with `lo = ql[64h + 32(t & 1) + l]`'s low nibble for t < 2 and high nibble for
    t ≥ 2, and `hi = (qh[32h + l] >> 2t) & 3`. Its scale is `scales[e / 16]` (16 sub-blocks of 16).
  - **Q5_K**: QK = 256, 176 bytes: `d`, `dmin` (f16), `scales[12]` (as Q4_K), `qh[32]`, `qs[128]`. Element
    `e` has the 5-bit `q = lo | (hi << 4)`: `lo` is element e's nibble in `qs` exactly as for Q4_K, and
    `hi = (qh[e mod 32] >> (e / 32)) & 1`. Sub-block `j = e / 32`, (sc, m) = `get_scale_min_k4(j)`.
  - **Q3_K**: QK = 256, 110 bytes: `hmask[32]`, `qs[64]`, `scales[12]`, `d` (f16, last). Element
    `e = 128h + 32t + l` (h in 0..2, t in 0..4, l in 0..32) has `lo = (qs[32h + l] >> 2t) & 3` and the high
    bit `hb = (hmask[l] >> (4h + t)) & 1 = (hmask[e mod 32] >> (e / 32)) & 1`; its signed 3-bit value is
    `q = lo - (hb ? 0 : 4)` in [-4, 3]. Scale `i = e / 16` (16 sub-blocks of 16) is 6 bits,
    `s = low4 | (high2 << 4)` with `low4 = scales[i] & 0xF` for i < 8 and `scales[i - 8] >> 4` for i ≥ 8,
    `high2 = (scales[8 + i mod 4] >> 2(i / 4)) & 3` (what the `kmask1`/`kmask2` shuffle in
    `dequantize_row_q3_K` computes), used as `s - 32` in [-32, 31].
  - **Q2_K**: QK = 256, 84 bytes: `scales[16]`, `qs[64]`, `d`, `dmin` (f16). Element `e = 128h + 32t + l`
    has `q = (qs[32h + l] >> 2t) & 3`; scale byte `scales[e / 16]` holds the 4-bit scale (low nibble) and
    4-bit min (high nibble).
  - **Q4_0** (QK = 32, 18 bytes: `d`, `qs[16]`), **Q4_1** (20 bytes: `d`, `m` (f16), `qs[16]`), **IQ4_NL** (18
    bytes, as Q4_0): element `j < 16` is the low nibble of `qs[j]`, element `j + 16` its high nibble.
    **Q5_0** (22 bytes: `d`, `qh[4]`, `qs[16]`), **Q5_1** (24 bytes: `d`, `m`, `qh[4]`, `qs[16]`): the same
    nibbles, plus the fifth bit of element `e` = bit `e` of `qh` read as a LE u32.
  - **IQ4_XS**: QK = 256, 136 bytes: `d` (f16), `scales_h` (LE u16), `scales_l[4]`, `qs[128]`. Element
    `e = 32b + 16u + j` (b in 0..8, u in 0..2, j in 0..16) is nibble u (low, then high) of `qs[16b + j]`; the
    6-bit scale of sub-block b is `ls = ((scales_l[b / 2] >> 4(b mod 2)) & 0xF) | (((scales_h >> 2b) & 3) << 4)`.
    IQ4_NL and IQ4_XS map a nibble n through `kvalues_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22,
    -10, 1, 13, 25, 38, 53, 69, 89, 113}`.
- **Dequantisation (the spec), in f32 with `reference::ops`, then one store R in the output dtype:**
  - Q8_0: `w = R(mul(f16→f32(d), i8→f32(q)))`.
  - Q4_K: `d1 = mul(f16→f32(d), u→f32(sc))`, `m1 = mul(f16→f32(dmin), u→f32(m))`,
    `w = R(sub(mul(d1, u→f32(q)), m1))`.
  - Q6_K: `w = R(mul(mul(f16→f32(d), i8→f32(sc)), i→f32(q - 32)))` (`q - 32` in integers, in [-32, 31]),
    the C evaluation order of llama.cpp's `d * sc[is] * q1`.
  - Q5_K: as Q4_K with the 5-bit q: `d1 = mul(d, sc)`, `m1 = mul(dmin, m)`, `w = R(sub(mul(d1, u→f32(q)), m1))`
    (llama.cpp: `d1 * ((ql & 0xF) + (qh & u1 ? 16 : 0)) - m1`).
  - Q3_K: `dl = mul(f16→f32(d), i→f32(s - 32))`, `w = R(mul(dl, i→f32(q)))`, q in [-4, 3] as above
    (llama.cpp: `dl = d_all * (scales[is] - 32)`, `dl * ((q >> shift) & 3) - (hm & m ? 0 : 4))`).
  - Q2_K: `dl = mul(d, u→f32(sc & 0xF))`, `ml = mul(dmin, u→f32(sc >> 4))`, `w = R(sub(mul(dl, u→f32(q)), ml))`.
  - Q4_0: `w = R(mul(i→f32(q - 8), d))`; Q5_0: `w = R(mul(i→f32(q - 16), d))` (llama.cpp: `x0*d`).
  - Q4_1, Q5_1: `w = R(add(mul(u→f32(q), d), m))` (llama.cpp: `x0*d + m`; an add, and `m` is the f16 min itself).
  - IQ4_NL: `w = R(mul(d, i→f32(kvalues_iq4nl[n])))`. IQ4_XS: `dl = mul(d, i→f32(ls - 32))`,
    `w = R(mul(dl, i→f32(kvalues_iq4nl[n])))` (llama.cpp: `dl * kvalues_iq4nl[qs[j] & 0xf]`).
  - Every conversion is exact. **Every product is exact** in f32: d has ≤ 11 significant bits (subnormal f16
    widens to a normal f32 ≥ 2^-24), sc and m ≤ 6, q ≤ 8 (Q8_0) or 4 (Q4_K), so no product needs more than
    21 bits and none is tiny. Hence the only f32 rounding is Q4_K's `sub` (correctly rounded; its operands
    are multiples of 2^-24, so the result is never subnormal and FTZ never fires), and Q8_0 is exact in f32.
    It follows that fusing `d1*q - m1` into an fma, or associating `d*sc*q` differently, gives the same bits;
    those are equivalent forms, not mutants. Non-finite d or dmin propagate by IEEE rules (inf·0 = NaN,
    inf - inf = NaN; NaN stored canonical).
  - **Q6_K is exact in f32**: d ≤ 11 significant bits, the int8 scale ≤ 7 (|sc| ≤ 127, or 128 = one bit),
    `q - 32` ≤ 5 (|q - 32| ≤ 31, or 32 = one bit), so `d·sc` needs ≤ 18 bits and `d·sc·(q-32)` ≤ 23 < 24;
    every nonzero product is ≥ 2^-24 in magnitude (never tiny, FTZ never fires) and < 2^28 (no overflow).
    R is the only rounding. The other association `mul(d, mul(sc, q-32))` is therefore an equivalent form,
    including for non-finite d: inf times a zero `sc` or `q - 32` is NaN in either order, and the sign of a
    product of three factors does not depend on their grouping.
  - **Exactness of the other types** (same argument: count significant bits; d, dmin, m from f16 have ≤ 11
    and are multiples of 2^-24, so no nonzero product is below 2^-24 and FTZ never fires; none overflows f32):
    - Q5_K: `d·sc` ≤ 17 bits, `·q` (q ≤ 31) ≤ 22: exact; `dmin·m` exact. `sub` is the only f32 rounding
      (operands multiples of 2^-24, so never subnormal), as for Q4_K. `fma(d1, q, -m1)` is an equivalent form.
    - Q2_K: `d·sc` ≤ 15 bits, `·q` (q ≤ 3) ≤ 17: exact; `sub` the only rounding.
    - Q3_K: `s - 32` ≤ 5 bits (|·| ≤ 31, or 32 = one bit), q ≤ 2 bits (|q| ≤ 3, or 4 = one bit): ≤ 18 bits,
      **exact in f32**; R the only rounding. `mul(d, mul(s - 32, q))` is equivalent (also for non-finite d, as
      for Q6_K).
    - Q4_0, Q5_0: `q - 8` ≤ 3 bits, `q - 16` ≤ 4: **exact in f32**; R the only rounding.
    - Q4_1, Q5_1: `q·d` ≤ 15 / 16 bits, exact; the `add` is the only f32 rounding (operands multiples of 2^-24:
      never subnormal). A contracted `fma(q, d, m)` (clang contracts `x0*d + m` on arm64 by default) is
      therefore an equivalent form; `sub(mul(q, d), -m)` is identical too. Not equivalent: rounding `q·d`
      to f16 first, or adding `m` before scaling.
    - IQ4_NL: table values ≤ 7 bits: ≤ 18, exact. IQ4_XS: 11 + 5 + 7 = 23 bits ≤ 24: **exact in f32**, R the
      only rounding; the other association is equivalent.
  - The output dtype R is chosen by the caller (f32, f16, bf16). For `gguf_matmul` it is x's dtype.
- **Matmul.** `gguf_matmul(x, W)` is defined by "Quantised matmul family" above: the f32 values of the
  formulas here (no R) in 256-element segment chains folded in order, then one store in x's dtype. The
  decode kernel (rows ≤ 4) and the tiled prefill kernel are two schedules of the same definition. (Before
  v2 it was `matmul(x, dequantize(W, x.dtype).T)`.)
- **Storage (exact repack, done on the host when the weight is built).** Raw blocks are repacked into aligned
  planes; this moves bits only. Q8_0: `qs` U32 [N, K/4] (word w = bytes 4w..4w+3 of the row's quants, LE) and
  `d` F16 [N, K/32]. Q4_K: `qs` U32 [N, K/8] (element k in nibble k mod 8 of word k/8, the MLX order) and
  `hdr` U32 [N, 4·K/256] (each super-block's first 16 bytes verbatim: `d | dmin << 16`, then `scales` as three
  LE words). Same bits per weight as GGUF (8.5 and 4.5), 4-byte aligned word loads, and one nibble order for
  every 4-bit kernel. Q6_K: `ql` U32 [N, K/8] (the low 4 bits of element k in nibble k mod 8 of word k/8, the
  Q4_K order) and `meta` U32 [N, 21·K/256]: per super-block one word `d` (zero-extended), `scales` as four LE
  words, then 16 `qh` words with the high 2 bits of element k at bits `2(k mod 16)` of word k/16 (the MLX
  2-bit order). 212 bytes per 256 weights against GGUF's 210 (6.625 bpw against 6.5625).
  The other types keep the same idea: a `qs` plane of low bits in MLX order (4-bit: element k in nibble k mod 8
  of word k/8, `per_word` 8; 2-bit: element k at bits 2(k mod 16) of word k/16, `per_word` 16) and one meta
  plane; single high bits are stored as element k at bit k mod 32 of a u32 word. Per block (32 weights) or
  super-block (256): Q4_0 and IQ4_NL: meta F16 `d` (18 bytes, as GGUF). Q4_1: one word `d | m << 16` (20).
  Q5_0: `d` (zero-extended), then `qh` (24 bytes against GGUF's 22: 6.0 against 5.5 bpw). Q5_1: `d | m << 16`,
  `qh` (24). Q2_K: 2-bit `qs`; meta `d | dmin << 16` and `scales` as four LE words (84). Q3_K: 2-bit `qs`;
  meta `d` (zero-extended), `scales` as three LE words, 8 `hmask` words (112 against 110: 3.5 against 3.4375
  bpw). Q5_K: the Q4_K `qs` and header words, then 8 high-bit words (176). IQ4_XS: `d | scales_h << 16`,
  `scales_l` as one LE word (136). Every quant word lies in one scale group, so each kernel loads one word and
  its group's parameters.
- **Agreement with llama.cpp (a bound, not a promise).** In f32, `dequantize_row_q8_0/q4_K/q6_K` round
  exactly as above (the products are exact, so its compiler's contraction choice cannot matter; its f16
  conversion is exact): bit-identical dequantised weights. Measured: 0 of 31,457,280 Q8_0 weights
  (Qwen3-Embedding-0.6B Q8_0, 14 tensors), 0 of 23,068,672 Q4_K weights and 0 of 163,697,664 Q6_K weights
  (its `llama-quantize` Q4_K_M copy; 10 and 5 tensors, `token_embd` included) differ from the F32 file that
  `llama-quantize ... F32` (Homebrew llama.cpp 1.1.1) writes. The other types, over every tensor of
  `llama-quantize --allow-requantize` copies of the same model (Q5_K_M, Q5_K_S, Q3_K_M, Q3_K_L, Q2_K,
  Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL, IQ4_XS; counts summed over the files): 0 of 1,022,361,600 Q5_K,
  704,643,072 Q3_K, 264,241,152 Q2_K, 440,401,920 each of Q4_0, Q4_1, Q5_0 and Q5_1, and 430,964,736
  each of IQ4_NL and IQ4_XS weights differ (and 0 of the Q4_K and Q6_K tensors those files also hold).
  llama.cpp's Metal
  dequantisers differ: Q4_K's high-nibble path computes `d / 16` in half precision (inexact for small or
  subnormal d) and its f16 paths round to half. Its Q6_K Metal dequantiser computes `d·sc·q - d·sc·32`
  (q unsigned): for finite d every term and the difference are exact, so its f32 values equal ours, but an
  infinite d gives inf - inf = NaN where ours gives ±inf. Its matmuls (`vec_dot_*` with int8-quantised activations on
  the CPU; on Metal, half-precision operands (activations and dequantised weights rounded to f16)
  with reassociated simdgroup sums, see docs/EVAL.md) are different computations, so logits agree only to a
  tolerance. llama.cpp's Metal dequantisers for the other types (`312cf03`), against our f32 values: Q4_0 and
  Q5_0 compute `d·q + md` with `md = -8·d` (`-16·d`) in **half** precision, which overflows to ±inf for
  |d| ≥ 8188 (Q4_0) or 4094 (Q5_0) where ours is finite, and Q4_0/Q4_1 scale the high nibble by `d / 16`
  in half, inexact for small or subnormal d (the Q4_K issue); otherwise equal. Q3_K computes
  `dl·q - (hb ? 0 : 4·dl)` and Q2_K folds a half power-of-two `coef` into `dl`: exact for finite d (equal
  values), but an infinite d gives NaN where ours gives ±inf. Q5_K (`d / 16` in f32, exact), Q5_1, IQ4_NL
  and IQ4_XS compute our values. Every f16 path then rounds to half. Measured on that Q4_K_M file: greedy 20-token continuations equal `llama-simple`'s for 2 of 3
  prompts; the third differs at its first token, a near-tie (our top two logits differ by 0.006 of 27.4),
  and there `llama-simple` on the F32 copy (the same weights, no half-precision rounding of the
  quantised path) gives our tokens.
  The other types' files (Q5_K_M, Q5_K_S, Q3_K_M, Q3_K_L, Q2_K, Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL, IQ4_XS),
  same model, 4 prompts each (3 raw ChatML, 1 plain; `generate --raw --add-special`): 43 of 44 greedy
  20-token continuations equal `llama-simple`'s byte for byte; the other (Q2_K, first prompt) diverges at
  its 8th token, and there `llama-simple` on that file's F32 copy gives exactly our continuation.
- Evidence: `rustmlx/tests/gguf_quant/`. GPU == CPU bits for dequantize, the matvec and the tiled matmul, in f32,
  f16 and bf16, on random blocks and adversarial ones (subnormal, ±0, ±inf and NaN `d`/`dmin`; q = -128 and
  127; 6-bit scale/min extremes 0 and 63 in every sub-block slot; Q6_K scales -128, 127, 0, -1 and q = 0,
  63); the reference against an independent
  decoder of the raw bytes written in the test and against hand-worked blocks; `gguf_matmul` == the unfused
  graph; the x-gradient. Real tensors (ignored tests, `RUSTMLX_GGUF`, `RUSTMLX_GGUF_Q4K`, and optionally
  `RUSTMLX_GGUF_F32`/`RUSTMLX_GGUF_Q4K_F32` for the llama.cpp comparison): finite dequant, matvec and tiled matmul ==
  the unfused segmented graph bit for bit. Mutants caught: Q8_0 product rounded to f16 (kernel; and reference), q read
  unsigned; Q4_K `d·sc` rounded to half (kernel), min high bits from the wrong byte, `d·(sc·q - m1/d)`
  (reference); the matvec chain or a tiled K walk reordered. The equivalent form `fma(d1, q, -m1)` passes,
  as the exact products predict. Q6_K mutants caught: `d·sc` rounded to half and the scale read unsigned
  (kernel); llama.cpp Metal's `d·sc·q - d·sc·32` (kernel and reference; only infinite d tells it apart);
  the `qh` pairs of t and t^1 swapped and the `ql` nibble/offset roles swapped (reference repack, caught by
  the independent decoder). The other association `d·(sc·(q-32))` passes, as predicted. `tests/gguf/`:
  a D = 256 model mixing Q6_K, Q4_K and Q8_0 like a Q4_K_M file equals its dequantised dense twin.
- Evidence for the other types (same tests, every `GgufFormat`): GPU == CPU == the independent decoder (a
  literal transcription of each `dequantize_row_*` loop, f64) for dequantize, the matvec and the tiled
  matmul in f32, f16 and bf16, on random blocks and adversarial ones (every quant, scale and high-bit byte
  0x00 or 0xff, or a mix of 0x00/0xff/0x0f/0xf0, with the special `d`/`dmin`/`m` values above); a
  hand-worked block per type (Q4_1's with an add that rounds); the x-gradient; `tests/gguf/`: a D = 256
  Qwen3 and Llama model using all 12 types equals its dequantised dense twin on both streams; the
  ignored `real_mixed_files` (`RUSTMLX_GGUF_MIX`, quantised=F32 file pairs) for the counts above. Mutants
  caught (20; each by the decoder test, most also by the matmul and gradient tests): Q5_K high-bit word
  shift (kernel), fifth bit weighted 8 (reference), high bit of sub-block j^1 (repack); Q3_K hmask sign
  swapped and `s - 31` (kernel), `high2` shift by 2(i mod 4) (reference); Q2_K scale/min nibbles swapped
  (kernel), `dl·q + ml` (reference); Q4_0 `q - 7` (kernel), nibble halves swapped (repack); Q4_1 `q·d`
  rounded to half (kernel), `q·d - m` (reference); Q5_0 fifth-bit byte (kernel), `q - 15` (reference);
  Q5_1 `q·d - m` (kernel), `(q + m)·d` (reference); IQ4_NL table entry -128 (kernel), `kvalues[15 - q]`
  (reference); IQ4_XS `scales_h` shift (kernel), `ls - 31` (reference). Equivalent forms pass, as the
  exact products predict: Q3_K `d·((s-32)·q)`, Q2_K `fma(dl, q, -ml)`, Q4_1 `fma(q, d, m)`.

### GGUF quantisation (encoder: `reference::gguf_quant`)

The encoder turns f32 rows into the blocks above. It is a host-only reference function (no kernel), so the
contract here is **T0 across machines**: the same input gives the same bytes on every run and machine,
because every step is a `reference::ops` primitive or an exact operation. It mirrors llama.cpp's
`quantize_row_{q8_0,q5_0,q4_K,q5_K,q6_K}_ref` (the path `llama-quantize` takes without an imatrix) and the
weighted `quantize_row_{q5_0,q4_K,q5_K,q6_K}_impl` (with `--imatrix`) op for op, **including the `a*b + c` sites that the Homebrew build of llama.cpp contracts
into one fma** (read from its disassembly; docs/QUANTIZE.md has the derivation). Agreement with llama.cpp is a
measured claim, not part of the contract. Notation: `fma` is `ops::fma` (one rounding), `mul`/`add`/`sub`/`div`/
`sqrt` the ops, `-` on a value an exact negation, `|x|` an exact absolute value, `max(a, b)` means
`a > b ? a : b` with that argument order, `f16(v)` is `fp::f32_to_f16` (RNE; equal on all finite f32 to
ggml's `GGML_FP32_TO_FP16`, checked exhaustively) and `f32(h)` the exact widening.

- **Input.** One row of K f32 values (f16/bf16 widened exactly first), K a multiple of the block size. Any
  NaN or ±inf element is an error (llama.cpp would write a block that its own `ggml_validate_row_data`
  rejects). Subnormal inputs read as zero of the same sign (DAZ, as in every op). A block whose stored f16
  scale would overflow (`f16(d)` infinite, e.g. a Q8_0 block with `amax > 65504·127`) is an error, and so is a
  sub-block whose scale search overflows to NaN (possible only for inputs far beyond any f16 scale). Optional
  per-value importance weights `qw` (one per input value; from an imatrix) select the weighted path below;
  Q8_0 ignores them as llama.cpp does. A non-finite weight is an error; subnormal weights read as zero (DAZ).
- **`nearest_int(v)`** = `(bits(add(v, 12582912.0)) & 0x7fffff) - 0x400000` as i32 (round half to even for
  `|v| ≤ 2^22 - 1`; llama.cpp asserts that range in debug builds and computes the same bits otherwise).
  `clamp(l, a, b)` = `max(a, min(b, l))` in integers.
- **Q8_0** (per block of 32): `amax = max(amax, |x_j|)` from +0 in j order; `d = div(amax, 127)`;
  `id = d != 0 ? div(1, d) : 0`; stored `d16 = f16(d)`; `q_j = round_half_away(mul(x_j, id))` as i8 (`|q| ≤ 127`).
  The quants use the unrounded f32 `d`, not `d16`, as llama.cpp does.
- **Q4_K** (per super-block of 256; sub-block j = elements 32j..32j+32):
  - `sum_x2 = add(sum_x2, mul(x_l, x_l))` from +0 in l order (not fused: the build splits it);
    `av_x = sqrt(div(sum_x2, 32))`; weights `w_l = add(av_x, |x_l|)`.
  - `(scale_j, mmin_j) = make_qkx2(x, w)` with nmax = 15, rmin = -1, rdelta = 0.1f, nstep = 20, squared error:
    1. `min = max = x_0`, `sum_w = w_0`, `sum_x = mul(w_0, x_0)`; for i = 1..32: `if x_i < min {min = x_i}`,
       `if x_i > max {max = x_i}`, `sum_w = add(sum_w, w_i)`, `sum_x = fma(w_i, x_i, sum_x)`.
    2. `if min > 0 {min = +0}`. If `max == min`: all L = 0, return `(0, -min)`.
    3. `iscale = div(15, sub(max, min))`, `scale = div(1, iscale)`. For each i:
       `L_i = clamp(nearest_int(mul(iscale, sub(x_i, min))), 0, 15)`,
       `diff = sub(fma(scale, L_i, min), x_i)`, `best = fma(w_i, mul(diff, diff), best)` (from +0).
    4. For `is` = 0..=20, with the **current** `min` (an accepted candidate replaces it for the later ones):
       `iscale = div(add(fma(is, 0.1f, -1), 15), sub(max, min))`;
       `l_i = clamp(nearest_int(mul(iscale, sub(x_i, min))), 0, 15)`; from +0:
       `sum_l = fma(w_i, l_i, sum_l)`, `t = mul(w_i, l_i)`, `sum_l2 = fma(t, l_i, sum_l2)`,
       `sum_xl = fma(t, x_i, sum_xl)`. `D = fma(sum_w, sum_l2, -mul(sum_l, sum_l))`. If `D > 0`:
       `s = div(fma(sum_w, sum_xl, -mul(sum_x, sum_l)), D)`, `m = div(fma(sum_l2, sum_x, -mul(sum_l, sum_xl)), D)`;
       if `m > 0` then `m = +0`, `s = div(sum_xl, sum_l2)`; `err = fma(w_i, mul(e_i, e_i), err)` from +0 with
       `e_i = sub(fma(s, l_i, m), x_i)`; if `err < best`: `L = l`, `best = err`, `scale = s`, `min = m`.
    5. Return `(scale, -min)`.
  - `max_scale`, `max_min` = running `max` from +0 (strict `>`) of the scales and of the mins.
    `inv_s = max_scale > 0 ? div(63, max_scale) : 0` (same for `inv_m`). The 6-bit codes are
    `ls_j = min(63, nearest_int(mul(inv_s, scale_j)) as u8)`, `lm_j = min(63, nearest_int(mul(inv_m, mmin_j)) as u8)`
    (`as u8` keeps the low 8 bits), packed by `get_scale_min_k4`'s inverse: j < 4: `scales[j] = ls`,
    `scales[j+4] = lm`; j ≥ 4: `scales[j+4] = (ls & 15) | (lm & 15) << 4`, `scales[j-4] |= (ls >> 4) << 6`,
    `scales[j] |= (lm >> 4) << 6`. `d = f16(div(max_scale, 63))`, `dmin = f16(div(max_min, 63))`.
  - Final quants: for each j, `dj = mul(f32(d), sc_j)` (the stored 6-bit code); if `dj == 0` the sub-block
    keeps make_qkx2's L; else `dm = mul(f32(dmin), m_j)` and `L_i = clamp(nearest_int(div(add(x_i, dm), dj)), 0, 15)`.
- **Q6_K** (per super-block of 256; sub-block ib = elements 16ib..16ib+16):
  - `scale_ib = make_qx(x)` with nmax = 32 and weights `w_i = mul(x_i, x_i)`:
    1. `amax = 0, mx = 0`; for each i: if `|x_i| > amax` then `amax = |x_i|`, `mx = x_i`. If `amax < 1e-15f`:
       all L = 0, return 0.
    2. `iscale = div(-32, mx)`; for each i: `l = clamp(nearest_int(mul(iscale, x_i)), -32, 31)`, `L_i = l + 32`,
       `sumlx = fma(mul(x_i, w_i), l, sumlx)`, `suml2 = fma(mul(w_i, l), l, suml2)` (from +0).
       `scale = suml2 != 0 ? div(sumlx, suml2) : 0`, `best = mul(sumlx, scale)`.
    3. For `is` = -9..=9, is ≠ 0: `iscale = div(-fma(is, 0.1f, 32), mx)`; recompute `sumlx`, `suml2` as in 2
       (without storing L). If `suml2 > 0` and `mul(sumlx, sumlx) > mul(best, suml2)`: store that pass's L,
       `scale = div(sumlx, suml2)`, `best = mul(sumlx, scale)`. Return `scale`.
  - `max_scale` = the scale of largest `|scale|` (first on ties, strict `>` from 0). If that magnitude is below
    `1e-15f` the whole block is zero bytes. Else `iscale = div(-128, max_scale)`, `d = f16(div(1, iscale))`,
    `scales[ib] = min(127, nearest_int(mul(iscale, scale_ib))) as i8`.
  - Final quants: `dj = mul(f32(d), scales[j])`; if `dj == 0` the sub-block keeps make_qx's L; else
    `L_i = clamp(nearest_int(div(x_i, dj)), -32, 31) + 32`. Packed into `ql`/`qh` as in the block layout.
- **Weighted Q4_K** (`qw` given; llama.cpp `quantize_row_q4_K_impl`, the path `llama-quantize --imatrix`
  takes), per super-block of 256:
  - `sum_x2 = add(sum_x2, mul(x_l, x_l))` over all 256 values from +0 in l order (not fused);
    `sigma2 = div(mul(2, sum_x2), 256)`; weights `w_l = mul(qw_l, sqrt(fma(x_l, x_l, sigma2)))` (fused);
    `sw_j = add(sw_j, w_l)` over the sub-block from +0 in l order.
  - `(scale_j, mmin_j) = make_qkx3(x, w)`: make_qkx2 above (steps 1, 3, 4, 5, same fused sites) with
    rmin = -0.9f, rdelta = 0.05f and `is` = 0..=36; step 2 returns `(0, -min)` with all L = 0 when
    `max <= min`; and in the search `v = mul(iscale, sub(x_i, min))`, `l_i = v > 0 ? nearest_int(v < 15 ? v : 15) : 0`.
  - `(d_b, Ls) = make_qp(scale, sw)` and `(m_b, Lm) = make_qp(mmin, sw)`, with n = 8, nmax = 63, L as u8
    (`as u8` keeps the low 8 bits; `l` below is the i32 before that cast):
    1. `max = max(max, v_j)` from +0. If `max < 1e-15f`: all L = 0, return 0.
    2. `iscale = div(63, max)`, `L_j = nearest_int(mul(iscale, v_j)) as u8`, `ns = div(-1, iscale)`;
       `best = fma(mul(sw_j, e_j), e_j, best)` from +0 with `e_j = fma(ns, L_j, v_j)`.
    3. For `is` = -4..=4, is ≠ 0: `iscale' = div(fma(is, 0.1f, 63), max)`, `ns' = div(-1, iscale')`,
       `l_j = min(63, nearest_int(mul(iscale', v_j)))`, `err = fma(mul(sw_j, e_j), e_j, err)` from +0 with
       `e_j = fma(ns', l_j, v_j)`; if `err < best`: `best = err`, `iscale = iscale'`.
    4. From +0: `l_j = min(63, nearest_int(mul(iscale, v_j)))`, `L_j = l_j as u8`,
       `sumlx = fma(mul(v_j, sw_j), l_j, sumlx)`, `suml2 = fma(mul(sw_j, l_j), l_j, suml2)`.
    5. Up to 5 rounds, stopping after a round that changes nothing; for j in order:
       `slx = fma(-mul(v_j, sw_j), L_j, sumlx)`; if `slx > 0`: `sl2 = fma(-mul(L_j, sw_j), L_j, suml2)`; if `sl2 > 0`:
       `n = min(63, nearest_int(div(mul(v_j, sl2), slx)))`; if `n != L_j`: `slx = fma(mul(sw_j, v_j), n, slx)`,
       `sl2 = fma(mul(sw_j, n), n, sl2)`, and if `mul(suml2, mul(slx, slx)) > mul(mul(sumlx, sumlx), sl2)`:
       `L_j = n as u8`, `sumlx = slx`, `suml2 = sl2`.
    6. Return `suml2 > 0 ? div(sumlx, suml2) : 0`.
  - Codes packed as in the plain path from `ls = Ls_j`, `lm = Lm_j` (bits above the 6 kept are dropped as
    the u8 stores drop them: `scales[j-4] |= ((ls >> 4) & 3) << 6`); `d = f16(d_b)`, `dmin = f16(m_b)`;
    final quants exactly as in the plain path (a zero `dj` keeps make_qkx3's L).
- **Weighted Q6_K** (`quantize_row_q6_K_impl`): the plain Q6_K with make_qx's weights `w_i = qw_i` in place of
  `mul(x_i, x_i)`; every other step and fused site is unchanged (the same machine code serves both).
- **Q5_0** (per block of 32; `quantize_row_q5_0_ref`): `amax`, `mx` from 0: if `amax < |x_j|` (strict, so the
  first of equal magnitudes) then `amax = |x_j|`, `mx = x_j`. `d = div(mx, -16)` (= `mul(mx, -1/16)`),
  `id = d != 0 ? div(1, d) : 0`, stored `f16(d)`. Quants from the f32 `id`:
  `q_j = min(31, trunc(add(mul(x_j, id), 16.5)) as i8)` (not fused; `trunc` toward zero, as `(int8_t)`). Packed:
  `qs[j] = (q_j & 15) | (q_{j+16} & 15) << 4`, bit 4 of `q_j` to bit j of the little-endian u32 `qh`.
- **Weighted Q5_0** (`quantize_row_q5_0_impl`; the weights cover **one whole row**: `sigma2` is per row):
  `sum_x2 = fma(x_i, x_i, sum_x2)` over the row from +0 in order (**fused**, unlike Q4_K's), `sigma2 =
  div(sum_x2, f32(K))`; per block `w_j = mul(qw_j, sqrt(fma(x_j, x_j, sigma2)))`; `d = make_qx(x, w)` with n = 32,
  nmax = 16 (Q6_K's make_qx above with 16 for 32 and the weights `w`; `q_j = l_j + 16`), stored `f16(d)`; no
  recomputation of the quants; packed as Q5_0.
- **Q5_K** (`quantize_row_q5_K_ref`): Q4_K's plain path with nmax = 31: `make_qkx2` with nmax = 31, rmin = -0.5,
  rdelta = 0.1f, nstep = 15 (`is` = 0..=15; candidate `iscale = div(add(fma(is, 0.1f, -0.5), 31), sub(max, min))`;
  clamps to [0, 31]); the same 6-bit codes, `d`, `dmin`; final `L_i = clamp(nearest_int(div(add(x_i, dm), dj)), 0, 31)`
  (a zero `dj` keeps make_qkx2's L). Packed: for n = 0, 64, 128, 192 (pair c = n/64) and j < 32: `l1 = L[n+j]`,
  `l2 = L[n+j+32]`; if `l1 > 15` then `l1 -= 16`, `qh[j] |= 1 << 2c`; if `l2 > 15` then `l2 -= 16`,
  `qh[j] |= 2 << 2c`; `qs[32c + j] = l1 | l2 << 4`.
- **Weighted Q5_K** (`quantize_row_q5_K_impl`): weighted Q4_K with nmax = 31 in make_qkx3 and in the final
  clamp, `ls = min(63, Ls_j)` and `lm = min(63, Lm_j)` before packing (Q4_K's impl has no `min`), packed as Q5_K.
- **Weights from an imatrix** (llama-quantize's `quant_weights`; `rustmlx::imatrix`): for a tensor with rows of
  K values, `qw` of column c is `div(in_sum2[c], f32(count))` (GGUF imatrix; `count` = the entry's `counts`
  rounded to an integer; a zero count gives 1) or `div(sums[c], f32(ncall))` (legacy `.dat`; ncall 0 gives
  `sums[c]`), the same for every row.
- **Equivalences that are not mutants.** `div(sum_x2, 32)` and `mul(sum_x2, 2^-5)` are identical; so are
  `-(a·b)` and `a·(-b)`, and `div(-32, mx)` and `-div(32, mx)`. The two candidate grids are fusion-independent:
  `add(fma(is, 0.1f, -1), 15)` equals `add(add(mul(is, 0.1f), -1), 15)` for every is in 0..=20, and
  `fma(is, 0.1f, 32)` equals `add(mul(is, 0.1f), 32)` for every is in -9..=9 (unit test). Every other fused
  site, unfused, and the unfused `sum_x2`, fused, **change bytes** (mutants in docs/QUANTIZE.md).
- **Where it can differ from llama.cpp.** llama.cpp computes on the CPU with IEEE subnormals; `ops` flush
  them. The paths differ only if an intermediate falls below 2^-126 in magnitude, e.g. `x³` for
  `|x| < 2^-42` in Q6_K's `w·x·l`. Inputs widened from f16 (smallest nonzero 2^-24) never get there; bf16 or
  f32 inputs with tiny nonzero weights can. And llama.cpp's own bits depend on its compiler's contraction
  choices: another build (another compiler, `-ffp-contract=off`, or a different vectoriser decision) can
  quantise differently, while this encoder does not change.
- **Measured agreement** (Homebrew llama.cpp 1.1.1 / ggml 1.2.0, commit 1579b02, AppleClang 21, M3 Ultra):
  byte-identical to `quantize_row_{q8_0,q5_0,q4_K,q5_K,q6_K}_ref` on 23,040 Q8_0 / Q5_0 and 2,880 Q4_K / Q5_K /
  Q6_K blocks of 12 distributions, to the weighted `quantize_{q8_0,q5_0,q4_K,q5_K,q6_K}` on the same blocks
  with 7 weight sets and on 20,000 `make_qp_quants` stress blocks (all pinned as hashes); and the Q8_0, Q6_K
  and Q4_K_M files of Qwen3-Embedding-0.6B (from its F16 copy, 595.7M weights) are byte-identical to
  `llama-quantize`'s, whole file included, with and without `--imatrix`.
- Evidence: `reference::gguf_quant` unit tests (hand-worked Q8_0/Q4_K/Q6_K blocks, zero/subnormal/±max/
  spike rows, NaN/inf/overflow errors, round-trip bounds: Q8_0 `|x - w| <= d/2 + 127|d - f16(d)|`, k-quants
  nearest grid point; determinism; weighted: Q6_K with weights x² equals the plain path, subnormal weights
  read as zero), `reference/tests/gguf_quant_llama.rs` (pinned hashes; ignored harness comparison),
  `rustmlx/tests/gguf_quantize.rs` (file driver, imatrix, 70B plan; ignored `llama-quantize` comparisons).
  Mutants: listed in docs/QUANTIZE.md with the ones that survive as equivalent or unobservable forms.

## Sign, selection and comparison ops
These are exact (no rounding), so their semantics are fixed bit for bit:
- **`neg`, `abs`.** Flip or clear the sign bit by bit manipulation, never `0 - x`. A subnormal stays
  subnormal (no arithmetic, so no DAZ). NaN becomes the canonical NaN. For f16/bf16 the result is
  exactly representable, so the store does not round.
- **`maximum(a, b)`, `minimum(a, b)`, `relu(x) = maximum(x, +0)`.** These use the reductions'
  combines on bit-flushed operands. NaN in either gives the canonical NaN. Ties, including +0 vs -0,
  go to +0 for max and -0 for min. A subnormal operand acts, and is returned, as its signed zero.
  `clamp(x, lo, hi) = minimum(maximum(x, lo), hi)`.
- **Comparisons** (`eq ne lt le gt ge`) compare bit-flushed operands with IEEE semantics: -0 == +0,
  NaN is unordered (only `ne` is true). The result is a `u32` 0/1 mask. Measured on the M3 Ultra: the
  hardware already flushes subnormal compare operands (fpcheck's informational "compare flushes subnormal
  operands"), so there the explicit flush is equivalent and no test can catch its removal. It is kept
  because the spec does not promise this, and it makes the result independent of the chip.
- **`where(cond, a, b)`.** `cond` is `u32` (non-zero means true). It is a bit move of `a` or `b`, like
  `copy`, so NaN payloads pass through. `a` and `b` share a dtype, and all three broadcast.
- **`take_along_last(x, idx)`** is `x[..., idx[...]]`, a bit move. An index past the last axis gives the
  dtype's canonical NaN, as `take_rows` does.
- **`scatter_add_rows(base, idx, src)`** (the VJP of `take_rows`). Every row touched by an in-range index
  is `base` plus its contributions in index order, accumulated in f32 with one rounding per add
  (`reference::ops::add`), then stored once. Untouched rows are a bit copy of `base`, and indices past
  the table are skipped. The GPU order is fixed without atomics: a pass computes each index's next
  occurrence, and one thread per (row, column) follows that chain.
- **`cross_entropy(logits, targets)`** is `-mean(take_along_last(log_softmax(logits), targets))` over all
  positions: a graph of the ops above.
- **Reductions over several axes** (`sum_axes`, `mean_axes`, `max_axes`) reduce the reduced axes as
  one flattened row, in row-major order of the original axes, with the single fixed tree. Kept axes
  stay in order. `sum_to_shape(target)` (the broadcast VJP) is `sum_axes` over every broadcast axis
  at once.

## Fusion (`EvalOptions { fuse }`, on by default)
- **Regions.** `eval` fuses connected elementwise regions (binary, unary, cast, copy, compare, where, SwiGLU,
  RoPE (FP_CONTRACT_ROPE.md "Fusion") of one shape, joined by same-shape edges) into generated kernels.
- **Exact by construction.** Each member is computed as its own kernel would be: its operands are the
  stored bits of their producers (external loads, or a member's bits kept in a register), loaded with the
  producer's dtype, then one op and one store with the member's dtype. No reassociation, no
  contraction across ops, no change to any reduction.
- **Only needed outputs are written.** A member's output is written if something outside the region
  consumes it in this eval, it is a root, or it is held outside the graph (its reference count exceeds
  what the graph accounts for: optimizer state, user handles). Other members are not materialised.
- **Fusion never makes an eval fail.** A region whose kernel fails to compile or violates the dispatch
  contract (remembered, not retried), whose key collides, or whose members were evaluated concurrently
  runs per node instead. Pipelines are held from planning to dispatch (`clear_kernel_cache` is safe).
- **Epilogues.** A region may contain one head: a matmul, a sum/mean/max row reduction or RMSNorm. The
  head's kernel body runs unchanged (same accumulation order, same final rounding to its dtype). It hands
  each stored output, as bits at its row-major index, to an epilogue visitor that computes the elementwise
  members at that index exactly as above. The head's output is written only if needed outside the region.
- **Prologues.** A sum, RMSNorm or matvec (M <= 4) head may compute its row input in-region (from its
  ancestors only): the shared body gets element i from generated code where it would load it (same tree or
  chain, same roundings). Each column group computes it (same bits); group 0 writes members.
- **Alias views.** A view that addresses element i exactly where its source does (both row-major
  contiguous at offset 0, same size) joins its source's region as a bit move. Other views (transpose,
  broadcast, slice) are region boundaries.
- **A head never reads a member of its own region** (its operands must exist before its kernel runs),
  except a prologue head's row input. A node whose input regions cannot merge joins the latest valid one.
- **Plan cache.** Region plans are cached by a key of what planning reads (per node: primitive, role,
  inputs, keep flag; metadata of non-opaque nodes and their inputs) and the kernel context and
  its epoch (`eval/plan.rs`), compared in full; debug builds re-plan each hit. Never a bit.
- **Regions never form across a non-fusible dependency:** every external input precedes the region's
  first member.
- **Evidence.** Fused == unfused bits (`eval_with` with fusion on vs off) on random graphs (broadcasting,
  casts, compares, where, strided copies, NaN/inf/subnormal/±0) in three dtypes. Every GPU == CPU test in
  the suite now runs fused. Mutants (no validity check, wrong load dtype, outputs not written) are caught.
  Row heads, RoPE, matvec prologues: `tests/fusion_rows.rs`, `fusion_rope.rs`; mutants: MATMUL_TUNING.md.

## Autodiff (`rustmlx::grad`)
- **Gradients are graphs of contracted ops** (`vjp`, `value_and_grad`, `grad`), so they are bit-identical
  on both streams by construction, and differentiable again.
- **Batch-shared weights accumulate in one chain.** `x [B.., M, K] @ w [K, N]` with a row-major `x` runs
  as one `[B*M, K] @ [K, N]` matmul (forward bits unchanged: each output is the same K-order FMA chain).
  The weight's gradient is therefore `x_flat^T @ g_flat`: one FMA chain over all B*M rows in row order.
  This differs from the earlier per-batch matmuls + batch reduce by rounding, so weight gradients and
  trained parameters from before this rule do not match bit for bit.
- **Accumulation order is fixed.** A value used by several consumers gets the sum of their contributions
  in reverse topological order of the forward graph (a deterministic DFS from the outputs), then in input
  order. The same program gives the same gradient bits on every run and on either stream.
- **Rules:**
  - fused attention is differentiated through its defining graph;
  - SwiGLU has an explicit derivative in f32, rounded once to each input's dtype: with `x = f32(gate)`,
    `e = exp(x · -1)`, `d = 1 + e`, `s = 1 / d`: `d_up = g · (x / d)` and
    `d_gate = ((g · f32(up)) · s) · (1 + x · (1 − s))`. It is finite for every finite x. Differentiating
    the defining graph instead gives `0 · inf = NaN` once `exp(-x)` overflows (x below about -88),
    which happens in Qwen3-0.6B's last MLP; the old rule is caught by `tests/grad.rs`;
  - `exp`'s VJP is `mul(g, e)` with `e = where(g == 0, where(y == +inf, +0, y), y)` (flushed compares; y
    the output): it equals `g · y` bit for bit unless y = +inf and g is ±0 (or subnormal), where it gives
    `g · (+0)` = ±0 instead of NaN (0·inf). Proof: y = exp(x) is ≥ +0 or NaN; where the guard does not fire,
    e = y; where it fires (g flushed zero), with y finite, `g · (+0)` and `g · y` are both the zero with g's
    sign (DAZ flushes a subnormal g; −0 stays −0); y NaN keeps e = y, so NaN; a NaN g fails `g == 0`, so NaN.
    This keeps the gradients of the SiLU, sigmoid and softplus graphs (linear attention, gated attention)
    finite where exp overflows, as SwiGLU's explicit rule does. Without it, d silu(x) at x < -88.7 is NaN;
  - `maximum`/`minimum` send the gradient to the selected operand, with ties going to the first;
  - `max` reductions send it to every position equal to the max (flushed compare);
  - `abs` at 0 and `relu` at 0 use the `x < 0` and `x > 0` branches;
  - norm backward passes compute in f32 and round once to the input dtype;
  - u32 inputs, `compare`, `dequantize` and quantised weights have no gradient (`quantized_matmul`
    differentiates w.r.t. x only).
- **Stacked projections.** The x-gradient of a stacked layer (`Linear::fuse`, e.g. q/k/v) is one
  chain over all stacked outputs, `g_stack @ W_stack`, not the sum of per-part chains. So input
  gradients depend on whether a model's projections were stacked. That is decided at load time from
  the weights' kinds and dtypes alone (dense and MLX-quantised stack; GGUF does not), identically on
  both streams, so T2 holds; but a stacked and an unstacked model differ by rounding.
- **Gradient norm** (`optim::grad_norm(&[g_1, .., g_P])`): `s_p = tree-sum(f32(g_p) · f32(g_p))` over
  each tensor's elements in row-major order (one flattened row, the fixed tree), then
  `sqrt(tree-sum([s_1, .., s_P]))` in the given tensor order (for LoRA, the parameter order below).
  A graph of the ops above, so bit-identical on both streams.
- **Evidence.**
  - GPU == CPU gradient bits, and identical across runs, for every rule.
  - Hand-built formula graphs are matched bit for bit.
  - Every rule is checked against central finite differences. These are the only tolerance-based tests
    in the suite (T3).

## LoRA (`rustmlx::lora`)
LoRA is a graph of the ops above, so an adapted forward, its loss and its gradients are bit-identical
on both streams by construction. These definitions pin the graph.

- **Adapted layer.** A base linear layer (dense, MLX-quantised or GGUF; frozen) with input `x` and stored
  output `base` (activation dtype `dt`, bias included) gets an adapter `A` [r, in], `B` [out, r] (both
  f32) and a scale `s` (f32, > 0). Its output is
  `y = R_dt( sub( f32(base), mul( (f32(x) @ Aᵀ) @ neg(B)ᵀ, s ) ) )`:
  1. `x32 = f32(x)` (exact widening; shared by every adapter on the same input);
  2. `h = x32 @ Aᵀ` [.., r] and `u = h @ neg(B)ᵀ` [.., out]: matmuls (one FMA chain per output, k
     order; batch-shared, so over flattened rows); `neg` is the sign-bit flip;
  3. `d = mul(u, s)`;
  4. `y = R_dt(sub(f32(base), d))`: the only rounding to `dt`.
  Mathematically `y = base + s·(x Aᵀ) Bᵀ` (PEFT's `base + lora_B(lora_A(x)) * scaling`); `neg(B)` and
  `sub` only fix the signs of zeros so that the next identity holds. Relation to PEFT's order
  (x cast to the adapter dtype, `(x Aᵀ) Bᵀ`, then `* s` after B, the sum in f32, one rounding to the
  base dtype): with the same chains, `v = h @ Bᵀ` and our `u` satisfy `u = −v` exactly except for the
  sign of a zero (RNE and FTZ are sign-symmetric; an exact-zero sum is +0 either way), so `u·s = −(v·s)`
  likewise and `sub(f32(base), u·s) = add(f32(base), v·s)` whenever that sum is nonzero. The two orders
  differ only in the sign of an output that is exactly zero (for B = 0, PEFT's turns `-0` into `+0`).
  PEFT's own matmuls (BLAS / Metal Performance Shaders) use other accumulation orders, so agreement
  with PEFT is a tolerance, not bits.
- **B = 0 identity (the reason for the form).** If every entry of B is ±0 and h is finite, then
  `y == base` bit for bit, so a freshly initialised adapter leaves every logit unchanged. Proof: each
  `u` chain is `acc = +0; acc = fma(h_k, ∓0, acc)`; `h_k·(±0)` is a zero and `+0 + (±0) = +0` (RNE), so
  `u = +0`; `d = +0 · s = +0` (s > 0); `sub(v, +0) = v + (-0) = v` for every v that is not
  f32-subnormal, including -0 (`-0 + -0 = -0`) and the canonical NaN. `f32(base)` is never subnormal:
  f32 results of the base ops are flushed (FTZ), a bf16 store of a normal f32 is normal, and f16
  subnormals widen to normal f32. The final `R_dt` of an exactly representable value is exact. The naive
  form `base + s·(h Bᵀ)` fails: it gives `+0` where `base` is `-0` (a matmul output is -0 when its
  chain flushes a tiny negative result). A non-finite h gives NaN (0·inf), as the base would.
- **Stacked projections.** `Linear::fuse` still stacks q/k/v and gate/up: the stacked base output is
  split into views (bits unchanged, as before), and each adapted part gets its own adapter on its slice.
- **Frozen base.** Only A and B are parameters. Gradients reach x through quantised layers by the
  x-only rules above; base weights are never updated.
- **Scale (host, f64, one rounding).** `s = f32(alpha / r)`, or with `use_rslora`
  `s = f32(alpha / sqrt(r))`. `alpha` and `r` are converted to f64 exactly (r < 2^53), `/` and
  `sqrt` are IEEE f64 (correctly rounded, so `f64::sqrt` is exact to the spec; no libm), and the f64
  result is rounded to f32 once (RNE). This is PEFT's `lora_alpha / r` or `lora_alpha / math.sqrt(r)`
  in Python floats, then used as an f32 multiplier. `s` must be finite and > 0 (alpha > 0).
  Per-module r and alpha follow PEFT's `rank_pattern` / `alpha_pattern`: the first key in JSON order
  for which `re.match(rf"(.*\.)?({key})$", path)` succeeds, with `path` the module path
  `model.layers.{i}.{self_attn|mlp}.{name}`. Keys are limited to `[A-Za-z0-9_.]` (with `.` matching
  any character, as in the regex) and an optional leading `^`; other regex syntax is refused.
- **Initialisation.** `B = +0` everywhere. `A = mul(sub(mul(u, 2), 1), bound)` with
  `u = random::uniform(key, [r, in])`, `key = Key::new(seed).fold_in(layer).fold_in(m)`, and m the
  module's index in (q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj) = 0..6.
  `bound = f32(1 / sqrt(f64(in)))` (host f64, one rounding). `u = k·2^-24` with k odd, so `2u − 1 =
  (k − 2^23)·2^-23` is exact and never zero: A is uniform on 2^23 symmetric nonzero points of
  (−bound, bound), with one rounding (the product with `bound`). This is the distribution of PEFT's
  default (`kaiming_uniform_(a=√5)`, bound `1/√in`), not its bits.
- **Training loss.** `tokens` [T] and a target mask [T] (`mask[0]` false; at least one target).
  The forward runs over `tokens[..T-1]` without a KV cache (the same graph as a cached prefill; attention
  reads the keys directly). Let `t_1 < … < t_n` be the targets. Hidden rows `t_j − 1` are gathered
  (`take_rows`, a bit move; every later op is per row, so these rows equal the full forward's), then the
  final norm and output head give `logits` [n, V]. `nll_j = neg(take_along_last(log_softmax(f32(logits)),
  tokens[t_j]))`, and `loss = div(sum(nll), f32(n))`: the fixed-tree f32 sum over the n values in
  position order, then one division by n (n < 2^24, exact). Masked positions do not enter the graph.
- **Optimizer.** AdamW (above, f32) over the adapter parameters only, in a fixed order: layer, then
  module index m, then A before B. Each step also reports `grad_norm` of the adapter gradients in that
  order.
- **Gradients at B = 0.** With every B entry ±0 and finite activations and cotangents, every dA entry
  is exactly +0: `dh = du @ neg(B)` is a chain of `fma(g, ±0, acc)` from +0, which stays +0 (as in the
  identity above), and `dA = dhᵀ @ x32` is a chain of `fma(+0, x, acc)` from +0, again +0. dB =
  `s`-scaled `(-du)ᵀ @ h` is generally nonzero, so the first AdamW step moves only B (and A only through
  weight decay); from the second step on dA is nonzero.
- **Padded batch.** B ≥ 1 sequences `tokens_b` [L_b] (L_b ≥ 1) with target masks [L_b] (`mask_b[0]`
  false), and a pad id `p` that is a valid token id (< vocab). Let `W = max_b L_b − 1` (W ≥ 1). Row b of
  the input is `tokens_b[..L_b − 1]` followed by `W − (L_b − 1)` copies of `p` (**right padding**). The
  forward (`LlamaModel::hidden_states_batch`) runs on the [B, W] ids with the unchanged causal mask
  (offset 0), RoPE positions 0..W and no KV cache; every linear layer sees the rows flattened to
  [B·W, in] (batch-shared weights, above). Pads are never targets; pad rows are computed, then ignored.
- **Batched == single (forward).** For every real position `t < L_b − 1`, the hidden row and logits row
  of sequence b equal those of its single-sequence forward over `tokens_b[..L_b − 1]` bit for bit, provided
  every pad row is finite and no pad key's score overflows (pads are valid tokens run through the same model,
  so this is the condition a sequence's own later tokens already meet). Proof, by induction over the layers
  (rows < L_b − 1 equal at the input to a layer ⇒ equal at its output):
  - embedding gather, RMSNorm (incl. q/k norms), SwiGLU, residual adds and casts act per row or per element;
    RoPE reads the table row of the position, which is the same position in both runs;
  - every linear layer (dense, MLX, GGUF) and every adapter matmul computes an output from its own input row and
    the weights only (one K-order FMA chain for dense layers and adapters; the pinned segmented definition for
    quantised layers): the number of rows, and the kernel chosen for it (matrix-vector or tiled), never change
    it (Matmul, Quantised matmul family sections);
  - attention, per (b, head, query i): keys j ≤ i are the single run's keys (same bits). Every other key, real
    or pad, is masked: `s_j = R(s + −inf) = −inf` (finite s). Right padding appends masked keys **after** the
    single run's keys (j ≥ L_b − 1). The max tree assigns element j to thread `j mod 256` with identity −inf,
    and `max_combine(a, −inf) = a`, so the max is unchanged. Each extra `e_j = exp(−inf − m) = +0`, and every
    partial sum of the e's is ≥ +0, so `acc + (+0) = acc` in each thread and a thread holding only extra
    entries holds +0, the identity: the sum, hence every visible `p_j`, is unchanged, and the extra `p_j` are
    +0. The P @ V chain is the single run's chain followed by terms `fma(+0, v_jd, acc)` (finite v): the exact
    sum is acc, so acc is kept when it is nonzero or +0. **Exception:** an acc of exactly −0 becomes +0 when
    `v_jd` has a clear sign bit. A chain of finite terms ends at −0 only when a negative partial result below
    2^-126 is flushed (FTZ) and every later term is zero; the next layer's chains absorb that sign (a
    `±0 · w` term leaves a nonzero or +0 acc unchanged) except in the same corner. So the identity holds
    except for the sign of a zero that only FTZ corners can produce. Removing it would need a per-row
    key-length mask in attention, which is not part of the op;
  - the final norm, output head and `log_softmax` act per row.
  Left padding breaks the identity (RoPE positions shift and real queries see the pads).
- **Batched loss.** Targets are listed in sequence order, then position order: `(b, t)` with `mask_b[t]`,
  t ≥ 1, read from flattened row `b·W + t − 1` with label `tokens_b[t]`. With `nll_j` as in the training
  loss, `nll_sum = sum(nll)`, the fixed-tree f32 sum over this concatenated list (one tree), and
  `loss = div(nll_sum, f32(n))` with n the total target count of the batch (1 ≤ n < 2^24, exact). It is the
  token-weighted mean, not the mean of per-sequence losses. With B = 1 there are no pads and the graph is the
  single-sequence training loss itself, so `step_batch` on a batch of one equals `step` bit for bit; in both,
  the 1/n reaches the gradients as the derivative of that one division (the backward seed `1 / n`, rounded
  once), not as a later scaling. An empty batch, an empty sequence, `mask_b[0]` set, a mask of the wrong
  length or n = 0 is an error.
- **Gradient through pad rows (no masking).** Pad rows (and real rows of sequences with no later target)
  receive a cotangent that is exactly a zero: `take_rows`' backward writes only target rows; each VJP of a
  per-row op is a sum of products each containing the row's cotangent; in attention the (real query, pad key)
  probabilities are +0, so `dS = p·(…)` and `dV = Pᵀ dO` give zeros for pad keys, and pad queries have zero dO.
  In each flattened weight-gradient chain (dA = dhᵀ x32, dB, and x-gradient chains over keys or queries), a
  pad row's term is `fma(x, ±0, acc)` with finite x: the exact result is acc, so acc is kept unless acc is −0
  and the product +0 (then +0). The same holds for a ±0 term added in a backward reduction tree (e.g.
  softmax's `Σ p·dP`), whose threads start from the identity +0. Hence the batched gradients equal the same chains with the pad rows deleted, except the sign of an
  entry that is exactly −0 at that point and gets only zero terms afterwards (again only via FTZ). Requirement:
  pad activations finite (`0 · inf` is NaN); real embeddings and the forward above keep them finite. Pad hidden
  rows are **not** masked to +0 before the projections: masking would not remove the zero-sign caveat
  (`+0 · g` still carries g's sign), the forward identity already needs finite pad rows, and leaving them
  unmasked keeps the training forward identical to inference. Consequence, tested: appending a sequence with
  no targets (which widens W and inserts pad rows mid-chain) leaves the loss and every adapter gradient bit for
  bit unchanged, and so does changing the pad id.
- **Gradient accumulation** over micro-batches `M_1, …, M_N` (in the caller's order), each a padded batch
  with `n_k` targets, `n = Σ n_k` (< 2^24): `S_k = nll_sum(M_k)` and `G_k = ∇ S_k` (the sum's gradient,
  seed 1, no division), each evaluated on its own. Accumulate in micro-batch order with f32 adds, starting
  from the first: `acc_1 = G_1`, `acc_k = add(acc_{k−1}, G_k)`, and likewise `S = S_1 + … + S_N`
  (sequential f32 adds). Then **once**, with `c = div(1, f32(n))` (an f32 division in the graph, so the
  same rounding on both streams): `g = mul(acc_N, c)` per element and the reported `loss = mul(S, c)`.
  Then `grad_norm(g)` (the norm of the accumulated, scaled gradient: the place where gradient clipping
  would go, never per micro-batch), and one AdamW step on g. Training computes in f32 throughout (adapters,
  gradients, optimizer); there is no reduced-precision compute path.
  - In real arithmetic this is the per-token mean over the whole window: the same value as one batch of all
    N micro-batches' sequences. **It is not bit-equal to it**, nor (even for N = 1) to `step_batch`, by
    rounding: one batch's weight gradients are one flattened chain over all rows, here a sum of
    per-micro-batch chains; its loss is one tree and a division, here per-micro-batch trees, adds and a
    multiply by a rounded reciprocal; its 1/n is the backward seed, here a final multiply.
  - **Guaranteed:** the result is a fixed graph of the micro-batch list (order, sequences, masks), so it is
    identical on GPU and CPU and on every run, independent of how evaluations are split (each micro-batch is
    evaluated separately to bound memory), and equal to the hand-built graph above bit for bit. Swapping
    micro-batches can change bits (f32 addition is commutative but not associative, so the order of three or
    more matters).
- **Evidence.** `rustmlx/tests/lora/`: B = 0 adapters on every module give the base logits bit for
  bit on GPU and CPU for dense bf16, MLX 4-bit and GGUF Q8_0/Q4_K/Q6_K models, and an adapted layer
  keeps a -0 base output; a 20-step fine-tune of a quantised model gives identical losses and adapter
  bits on GPU, CPU and a second run; adapter gradients equal a hand-written graph bit for bit and
  finite differences at T3 tolerance; the loss equals a host oracle built from `reference::reduce` and
  `reference::ops`; save/load round trips are bit-identical. Mutants caught: `base + s·(h Bᵀ)` (the -0
  test), a loss divided by T or including a prompt position, and a trainer that also updates a base
  weight. Batches and accumulation (same file): each sequence's logits in a right-padded batch (lengths
  1-40, pad ids 5 and 77) equal its single forward bit for bit on all six model kinds, GPU and CPU; the
  batch loss and NLL sum equal a host oracle from single forwards; appending an untargeted sequence or
  changing the pad id leaves the loss and every gradient bit unchanged; a batch of one equals `step` over
  10 steps; 10-step batched and accumulated fine-tunes are identical on GPU, CPU and a rerun; the
  accumulated gradient, loss, norm and update equal the hand-built graph. Mutants caught: a pad counted
  as a target, left padding, reversed micro-batch order, per-micro-batch means, a division by n instead
  of the multiply by `div(1, n)`, a partial accumulation kept after a failed `step_accum`. Not testable
  without fault injection: an optimizer advanced by an evaluation that fails (the trainer advances a copy
  and commits it only after the evaluation succeeds).
- **Companion LoRA contracts:** Philox training dropout: [FP_CONTRACT_LORA_DROPOUT.md](FP_CONTRACT_LORA_DROPOUT.md);
  `modules_to_save` full-rank norms and `lm_head`: [FP_CONTRACT_MODULES_TO_SAVE.md](FP_CONTRACT_MODULES_TO_SAVE.md);
  packed MoE expert LoRA: [FP_CONTRACT_MOE_LORA.md](FP_CONTRACT_MOE_LORA.md); transposed quantised matmul VJPs:
  [FP_CONTRACT_QMATMUL_T.md](FP_CONTRACT_QMATMUL_T.md); deterministic dense LoRA `merge_into`, merged safetensors
  export, and HF `bf16` MoE / PEFT per-expert interop: [FP_CONTRACT_LORA_MERGE.md](FP_CONTRACT_LORA_MERGE.md);
  LoRA+, DoRA / QDoRA, IA³, and PEFT refusals: [FP_CONTRACT_DORA.md](FP_CONTRACT_DORA.md); preference
  optimisation (`DPO`, `SimPO`, `ORPO`): [FP_CONTRACT_DPO.md](FP_CONTRACT_DPO.md).

## Sampling (`reference::random`, `reference::sort` ↔ `random.metal`, `sort.metal`; `rustmlx::random`)
Sampling is integer arithmetic plus exact selections plus graphs of the ops above, so seeded sampling gives
the same tokens on both streams and on every run.

- **Philox-4x32-10** (Salmon, Moraes, Dror, Shaw, "Parallel random numbers: as easy as 1, 2, 3", SC'11;
  the Random123 library). Counter `c = (c0, c1, c2, c3)` and key `k = (k0, k1)` are u32 words. One round:
  `(hi0, lo0) = 0xD2511F53 · c0` and `(hi1, lo1) = 0xCD9E8D57 · c2` (full 64-bit products), then
  `c = (hi1 ^ c1 ^ k0, lo1, hi0 ^ c3 ^ k1, lo0)`. Between rounds the key is bumped (mod 2^32):
  `k0 += 0x9E3779B9`, `k1 += 0xBB67AE85`. Ten rounds, nine bumps. Integer-only, so it is exact on both
  streams. On the GPU the products are `ulong` multiplies, not `mulhi`.
- **Keys are explicit values** (`random::Key`). There is no global RNG state: every random op takes a key,
  and the caller derives new keys.
  - `Key::new(seed: u64)` = `(low 32 bits, high 32 bits)`.
  - `key.split(n)[i]` = words 0 and 1 of `philox(key, (i, 0, 0, 1))`.
  - `key.fold_in(d)` = words 0 and 1 of `philox(key, (d, 0, 0, 2))`.
  - Word 3 of the counter separates the domains: 0 for bits, 1 for split, 2 for fold_in.
- **`bits(key, shape)`** (u32): element `i` in row-major order is word `i mod 4` of
  `philox(key, (i div 4, 0, 0, 0))`. Element counts are below 2^32, so the block counter fits `c0`.
- **`uniform(key, shape)`** (f32, open interval): `u = (2·(b >> 9) + 1) · 2^-24` with `b` from `bits`.
  It keeps the top 23 bits of each word. The odd integer is below 2^24, so converting it is exact, and the
  product with 2^-24 is exact, never subnormal. Range: `{2^-24, 3·2^-24, …, 1 − 2^-24}`, 2^23 equally
  likely values, symmetric (`1 − u` has the same distribution), mean exactly 1/2. Neither 0 nor 1 occurs.
- **`gumbel(key, shape)`** = `neg(log(neg(log(u))))`, using the owned `log_f32` and the sign-bit `neg`.
  For every one of the 2^23 values of `u` the result is finite, in about [−2.8, 16.7]. This is checked
  exhaustively against the reference.
- **`categorical(logits, key)`** over the last axis = `argmax(f32(logits) + gumbel(key, shape(logits)))`
  (Gumbel-max), so every rule follows from `add` and `argmax`:
  - an exact tie of `x + g` goes to the lowest index;
  - `-inf` is never chosen unless the whole row is `-inf`, in which case the result is index 0;
  - `+inf` absorbs the noise, so the first `+inf` is chosen;
  - a row containing NaN returns its first NaN's index. That result is defined but not meaningful: NaN
    logits are a model bug.
  Why Gumbel-max rather than an inverse CDF: it is a graph of existing T2 ops with no new arithmetic
  kernel. It needs no normalisation (no exp, no sum, no division), so no rounding of probabilities or
  cumsum can shift a token boundary. It is elementwise plus one fixed-tree argmax. The cost is one 32-bit
  draw per vocabulary entry, which Philox makes cheap and parallel. `P(i) ∝ exp(x_i)` holds up to the
  2^23-point quantisation of `u`.
- **Sort order (`argsort`, `sort`).** These are stable ascending sorts of a float row (f32, f16 or bf16,
  widened exactly). They compare a u32 key `K(x)` computed by bit manipulation, and break ties by index,
  lower first:
  - subnormals are flushed to a zero of the same sign first;
  - both zeros map to `0x80000000`, so -0 and +0 tie;
  - any NaN maps to `0xFFFFFFFF`: NaN sorts after `+inf`, and all NaNs tie (index order);
  - otherwise a negative value maps to `!bits` and a non-negative one to `bits | 0x80000000`.
  Each position's sort key `(K(x) << 32) | index` is unique, so the sorted order is unique. Any correct
  sorting network gives these bits. The GPU uses a bitonic network padded to a power of two with `!0`:
  global steps for distances of at least 2048 keys, threadgroup-memory passes below that. Padding cannot
  collide, because rows are limited to 2^30 elements (and rows × padded length < 2^32). `argsort`
  returns u32 indices. `sort(x) = gather_last(x, argsort(x))` is a bit move. A descending order is
  `argsort(neg(x))`: largest first, ties still by lower index, NaN still last.
- **`argsort_ranks`** returns `(order, ranks)`, where `ranks[order[j]] = j` (the inverse permutation, a
  scatter of a permutation, so it cannot conflict).
- **`gather_last(x, idx)`**: `x [.., n]`, `idx` u32 `[.., m]` (same leading dims) → `[.., m]`, with
  `out[.., j] = x[.., idx[.., j]]` as a bit move. An index ≥ n gives the dtype's canonical NaN.
- **`cumsum(x, axis)`** is sequential: `acc = +0; for j in order: acc = ops::add(acc, x_j); y_j = R(acc)`.
  The accumulator stays f32 and is never re-rounded to the dtype, and each output is stored once. So the
  first output is `0 + x_0`, which flushes a subnormal x_0 and turns -0 into +0, exactly like `sum`. NaN
  and inf propagate by IEEE addition, and `+inf + -inf` = canonical NaN. The GPU runs one thread per row in
  the same order (no scan tree).
- **`sample(logits, {temperature T, top_k k, top_p p}, key)`** over the last axis is this graph, in this
  order:
  1. Validate: T is finite and ≥ 0, p is in [0, 1] (not NaN), k is any integer (0 means off).
     `x = f32(logits)`.
  2. If T = 0, return `argmax(x)` (greedy; the key is unused).
  3. `x = x / T` (`ops::div`). A tiny T overflows to ±inf; a huge T flushes to ±0, which is uniform.
  4. Filters are active when 1 ≤ k < V or p < 1. Then:
     - `(order, ranks) = argsort_ranks(neg(x))` (descending, lower index first, NaN last).
     - `xs = gather_last(x, order)` (the sorted logits).
     - **top-k**: `xs[j] = -inf` for `j ≥ k`. k = 0 or k ≥ V is off.
     - **top-p** (after top-k):
       - `q = softmax(xs)`, the fixed tree over the sorted row, as Hugging Face computes it;
       - `c = cumsum(q)`, sequential;
       - keep position j iff `e_j < p`, where `e_0 = -inf` and `e_j = c_{j-1}`: the mass strictly before j
         is below p, with no subtraction;
       - otherwise `xs[j] = -inf`.
       Position 0 is always kept, so p = 0 keeps exactly one token (the same as k = 1). p = 1 is off: it
       keeps every token, rather than dropping a tail whose rounded mass reaches 1. If softmax gives NaN
       (a row with NaN or +inf, or all -inf), every `e_j` with j ≥ 1 is NaN and fails `<`, so only
       position 0 is kept.
     - `x = gather_last(xs, ranks)`, which restores vocabulary order with the filtered entries at -inf.
  5. Return `categorical(x, key)`.

  The nucleus order is the order of the logits, not of the rounded probabilities: q is computed in that
  order, so one sort serves both filters. Its tie rule (lower index first) is the stated one. Sampling
  always happens in vocabulary order, so `sample` with every filter off equals `categorical(x / T)`.
- **Generation** (`LlamaModel::generate_sampled`): the token at step s is
  `sample(logits_s, params, key.fold_in(s))`. With T = 0 it equals `generate_greedy` token for token.
- **Not promised:** compatibility with MLX's or JAX's random streams. They use different key derivations
  and different bit-to-float maps.
- **Evidence** (`rustmlx/tests/sampling.rs`, `reference::random` tests, `tests/model.rs`):
  - the Random123 known-answer vectors for philox4x32 at 7 and 10 rounds;
  - GPU == CPU == independent oracle for `bits`, `uniform`, `argsort`, `argsort_ranks`, `sort`,
    `gather_last` and `cumsum`, in three dtypes, on rows around the power-of-two boundaries, with NaN
    payloads, ±inf, ±0, subnormals, ties and all-equal rows;
  - exhaustive finiteness of `gumbel`;
  - `sample` == a host oracle written from this section, on both streams, over temperature extremes,
    k ∈ {0, 1, 2, V−1, V, > V}, p ∈ {0, small, 0.9, 1} and adversarial logits;
  - the exit test: a seeded sampling loop on a synthetic model gives identical tokens on GPU and CPU and
    across runs.

## Mixture of experts (`reference::moe` ↔ `moe.metal`, `quant.metal`; `rustmlx::moe`)

Sources of the semantics, read 2026-12 on `main`: Hugging Face transformers
`models/qwen3_moe/modeling_qwen3_moe.py` (`Qwen3MoeTopKRouter.forward`, `Qwen3MoeExperts.forward`),
`models/qwen3_vl_moe/modeling_qwen3_vl_moe.py` (`Qwen3VLMoeTextTopKRouter.forward`),
`models/qwen2_moe/modeling_qwen2_moe.py` (`Qwen2MoeSparseMoeBlock.forward`); mlx-vlm
`mlx_vlm/models/qwen3_vl_moe/language.py` (`Qwen3VLMoESparseMoeBlock.__call__`). Where they differ we follow
HF and list the difference (llama.cpp's `build_moe_ffn`, for GGUF files: docs/moe.md). **Our definition fixes the bits**; agreement with either is a semantic match, not a
bit match.

One MoE layer, input `h` [T, D] in the activation dtype dt, E experts, k selected (1 ≤ k ≤ E). Every step is a
graph of contracted ops, so the layer is GPU == CPU by construction, and its structure does not depend on the
routing values (routing is data: one gathered-matmul node per projection, never one node per expert).

1. **Router logits** `l = Linear(h)` [T, E] in dt: the router is an ordinary dense or quantised `Linear` (HF:
   `F.linear` in the model dtype; the MLX checkpoint stores it 4-bit).
2. **Probabilities** `p = softmax(astype(l, f32))`: exact widening, then the fixed-tree softmax (above) in f32.
   p stays f32. (HF: `softmax(..., dtype=torch.float)`. mlx-vlm: `softmax(precise=True)` returns dt, so its
   probabilities are rounded to bf16 before selection, which creates ties ours does not have.)
3. **Selection** `idx = top_k(p, k)`, U32 [T, k]: the k entries that come first in the order "larger value
   first; values flushed by bit manipulation (subnormal = signed zero, -0 == +0); ties go to the lower expert
   index; NaN after every number" (exactly the first k of `argsort(neg(p))`, the sampling sort order). The k
   indices are returned in **ascending expert id**: the result is the selected set, the rank order is not
   kept. Only comparisons, no arithmetic. NaN: softmax turns a row with a NaN or +inf logit (or with every logit
   -inf) into all-NaN, so such a row selects experts 0..k-1 with NaN weights, and that token's output is
   NaN. A -inf logit among finite ones just gets probability 0 (exp(-inf) = 0 after the max subtraction). Top-k is piecewise
   constant: **no gradient flows through the selection**. `idx` is one graph node that feeds the expert
   matmuls and the weights, and the backward pass uses that same node (never a recomputed selection).
   (HF: `torch.topk`, tie order unspecified; mlx-vlm: `argpartition`, order unspecified.)
4. **Weights** `w = gather_last(p, idx)` (f32 bit move). If `norm_topk_prob`: `s = tree-sum(w)` (the fixed
   reduction tree over the k values in ascending-expert-id order), `w_j = ops::div(w_j, s)`. Then
   `w = R_dt(w)`, one rounding. (HF: the same in f32, `/=` then `.to(dtype)`; its sum order is unspecified.
   Qwen3-VL-MoE's HF router always renormalises; its config sets `norm_topk_prob: true`.)
5. **Experts** are packed: one tensor per projection, gate and up [E, I, D], down [E, D, I], dense in dt or
   MLX-quantised along the last axis (`wq` [E, N, K·bits/32], `scales`/`biases` [E, N, K/group]; the
   "Quantised matmul" format per expert), or GGUF block-quantised (an [E, N, K] `ffn_*_exps` tensor:
   expert e is stored rows e·N .. e·N+N−1, row by row `gguf_matmul(x, W_e)`). `gather_matmul(x, idx, W)` with x [T, k, K] (slot j's input row):
   `y[t, j, :] = x[t, j, :] @ W[idx[t, j]]^T`, row by row exactly `quantized_matmul(x[t, j], W_e)` for
   quantised experts (the "Quantised matmul family" definition: f32 weights `fma(scale, q, bias)`, 256-element
   segment chains folded in order, stored once in dt) and `matmul(x[t, j], W_e^T)` for dense experts (one FMA
   chain over K in k order from +0, stored once). An index ≥ E gives a row of the canonical NaN.
   The layer computes `g = gather_matmul(hb, idx, gate)`, `u = gather_matmul(hb, idx, up)` with `hb` = h
   broadcast over the k axis (a view), `a = swiglu(g, u)` (the dense MLP's definition), and
   `y = gather_matmul(a, idx, down)`, [T, k, D].
6. **Combine** `out[t, d] = R_dt(acc)` with `acc = +0; for j in 0..k: acc = fma(w[t, j], y[t, j, d], acc)`,
   j in **ascending expert id** (the order `idx` holds): `matmul(w [T, 1, k], y [T, k, D])`, one FMA chain per
   output, rounded once. Why ascending expert id: it is HF's accumulation order (`index_add_` per hit expert,
   experts ascending), and it depends only on the selected set, so the rank order of the probabilities
   (and how its ties break) cannot change the output. Why one chain: it is an existing T2 op with its VJP.
   HF rounds each product and each partial sum to dt; mlx-vlm rounds each product to dt, then sums over k.
   Ours differs from both by at most k + 1 dt roundings.
7. **Shared expert** (Qwen2-MoE; Qwen3-MoE has none): `se = Mlp(h)` (the dense MLP definition),
   `z = astype(Linear_sg(h), f32)` ([T, 1], `shared_expert_gate`), `sg = R_dt(div(1, add(1, exp(neg(z)))))`
   (separate f32 ops: sign-bit `neg`, owned `exp`, `add`, `div`), `sh = R_dt(sg * se)`, and the layer output
   is `R_dt(out + sh)`: added **exactly once, after** the routed combine. (HF:
   `expert_output + F.sigmoid(shared_expert_gate(x)) * shared_expert(x)`.)
8. The decoder block is the dense one with the MLP replaced: `x = x + moe(post_attention_norm(x))`.

- **Dense equivalence.** With E = 1, k = 1, no shared expert: `p = exp(0)/exp(0) = 1` for finite logits, the
  weight is 1 (renormalised or not), the gathered matmuls equal the dense (or quantised) MLP's matmuls, and `fma(1, y, +0) = y` for
  every y except y = -0 (gives +0; y is a stored chain result, so never subnormal). So the layer equals the
  dense MLP bit for bit except that a -0 output becomes +0, which changes the residual sum only when the
  residual is also -0.
- **Autodiff.** Quantised experts stay frozen; dense `gather_matmul` also has a deterministic `dW`
  VJP (`FP_CONTRACT_MOE_LORA.md`). `dx[t, j, :] = g[t, j, :] @ W_e` (W dense or `dequantize`d to dt), each output
  one FMA chain over N in order from +0; the broadcast of h over the k axis sums the slot gradients with the
  fixed tree (`sum_to_shape`). The combine's gradient is the matmul VJP (to w and to y). `gather_last`
  differentiates as a per-slot scatter of the gradient into its row position, summed over slots with the fixed
  tree. So the router input (and a dense router's weight) gets gradient through w, renormalisation, the
  gather and softmax; nothing flows through `idx`.
- **Schedules** (bits as above in every case): decode (up to 32 rows) runs `qmatvec`'s schedule (one lane
  per (column, K segment), folded in segment order) per (token, slot) row, reading only that row's
  expert. Prefill buckets the T·k rows by expert with a deterministic counting sort (one threadgroup,
  no atomics, rows in ascending order within an expert), then runs the tiled (dequantising) matmul per
  (expert, row tile), reading only selected experts. Quantised
  experts use 32-row tiles when the rows per expert average at most `GATHER_SMALL_ROWS_PER_EXPERT` (the
  common prefill case), else 64-row tiles; dense experts use 64-row tiles. Same bits either way. A dispatch
  binds a fixed set of buffers (x, idx, the packed weight planes, output, parameters, bucket scratch): the
  count does not depend on E.
- **Fused nodes** (same bits as the steps above; `moe::route_ops` and the separate ops are the tested
  twins): steps 2-4 always run as two nodes, `RouteTopK` (softmax and top-k) and `RouteWeights`
  (softmax, gather, sum, divide, cast; its VJP is the separate ops' with the same `idx`); GGUF gate + up
  with one format run as one `gather_gguf_qmatvec_swiglu` node (two folds over one staged x, each stored
  to dt, then SwiGLU) exactly when T·k ≤ 32 (decode), else as the step-5 ops.
- **Chip independence.** Routing uses only bit-flushed comparisons (top-k), the fixed softmax tree with the
  owned exp, and correctly rounded `+ - * / fma`: nothing chip-specific beyond what `fpcheck` already
  measures. `fpcheck` runs a top-k probe (GPU vs reference on tie-heavy and NaN rows), so a run on another
  chip checks it.
- **Evidence:** `rustmlx/tests/moe_ops.rs`, `moe_model.rs`, `moe_train.rs`, `moe_lora.rs` (`moe_real.rs`
  is ignored: the real checkpoint) and the `reference::moe` tests: top-k GPU == CPU == an independent
  oracle (ties, ±0, subnormals, NaN rows, all-equal rows, a tie storm); gathered matmul (dense and 4/8-bit,
  decode and prefill schedules, out-of-range indices) == per-row `quantized_matmul`/`matmul`; synthetic MoE
  models (dense and quantised experts, with and without a shared expert) GPU == CPU == a hand-written per-token
  forward; gradients == hand-built graphs and finite differences; the plan cache hits across routings;
  mutation checks listed there.

## KV cache modes (`reference::kvcache` ↔ `kvcache.metal`; `rustmlx::kvcache`)

The KV cache has a default mode and opt-in modes. **Every opt-in mode that drops, quantises or narrows cached keys
is a different model** from the default: its logits are not the default model's logits, and nothing here promises
they are close. Each mode is defined below exactly, so its bits are GPU == CPU (T2) under that mode. Quality
against the default is measured and reported (docs/inference.md, ROADMAP item 3), never assumed.
Flash attention over these modes is pinned separately, each combination its own definition (window
blocks over absolute positions; 8-bit only: flash over the dequantised rows, read packed): [FP_CONTRACT_FLASH_KV.md](FP_CONTRACT_FLASH_KV.md).

Notation: a forward call appends T tokens at positions `offset .. offset + T`; query row i has position
`p = offset + i`. K and V rows are the post-RoPE keys and the values of one KV head, D = head_dim. R = store
then load in the activation dtype dt. Positions are u32: `offset + T ≤ 2^32 - 1`.

**Modes.**

| Mode | Visible keys of query p | Storage per (token, KV head) | Default? |
|---|---|---|---|
| full | `0 ..= p` | D values in the store dtype (below) | yes |
| window W, sinks S | `{j ≤ p : j < S} ∪ {j ≤ p : p - j < W}` | D values in the store dtype | no |
| quantised (bits, G) | as full or window | one packed row (below) | no |

`window` W ≥ 1; `sinks` S ≥ 0 (S > 0 needs a window). Quantisation combines with either. The store
dtype of unquantised rows is dt, except under f32 dt, where it is **bf16 by default** (f32 opt-in;
[FP_CONTRACT_KV_DTYPE.md](FP_CONTRACT_KV_DTYPE.md): rounded on write, widened exactly on read; an
explicit 16-bit store never with quantisation).

**Positions and RoPE.** A key is rotated once, at write, with its own absolute position, and is never
re-rotated: a key keeps its original RoPE position however far the window has moved. This is the classic
sliding-window semantics. StreamingLLM's variant, which re-positions the cached keys relative to the window
(rotating at read time, so sinks sit at positions 0..S-1 and window keys right after), is a different model
and is **not** implemented.

**Visible set and logical order (window mode).** `V(p) = {j ≤ p : j < S} ∪ {j ≤ p : p - j < W}`. A position
that is both a sink and in the window is counted once. So:
- `|V(p)| ≤ S + W`; while `p < S + W`, `V(p) = {0 ..= p}`, exactly the full model's visible set;
- with `s_vis = min(S, p + 1)` and `w0 = max(S, p + 1 - W)` (taking `p + 1 - W` as 0 when W > p + 1),
  `V(p) = [0, s_vis) ∪ [w0, p]`, the second range empty when `w0 > p`;
- the **logical key order** is ascending position, which is "sinks first, then window keys in position order"
  (every sink position is below every non-sink window position).

**Window-mode attention (the definition).** For query p, with the "Attention" definitions of a score and a
probability:
- `s_j = R(R(R(dot_chain_d(q, k_j)) * R(scale)) + 0)` for `j ∈ V(p)`: the masked-mode score sequence, with
  the `+0` of a visible mask entry (so a score of -0 becomes +0, as in the full model).
- `m` = max over V(p) (flushed selection, as softmax). `sum` = the fixed reduction tree with **key position j in
  tree slot j**: thread `j mod 256` adds the terms `exp_f32(s_j - m)` of its positions in ascending j, then the
  butterflies. This is the tree the full model's masked softmax builds over positions `0 ..= p`, where every
  invisible key adds `exp(-inf - m) = +0` to a non-negative partial (an exact identity); those terms are
  therefore skipped, not computed.
- `p_j = R(div(exp_f32(s_j - m), sum))` for `j ∈ V(p)`.
- `o_d = dot_chain` over `j ∈ V(p)` **in logical order**, from +0, stored once. Invisible keys take no step
  (their values may have been evicted).

Relation to the full model's masked `attention` (the existing `AttnMask` window mode) over the same keys:
- **Decode rows with S = 0 are identical**: for query p over keys `0 ..= p` with `Causal { offset: p, window: W }`,
  the masked full computation has the same scores, max, tree partials (invisible terms are exact +0
  additions), probabilities, and its P·V chain has extra *leading* steps `fma(+0, v_j, +0) = +0`, provided the
  evicted v_j are finite. So the window cache equals the full cache plus a window mask, bit for bit.
- With sinks, the full model's chain would have steps for the keys between the sinks and the window:
  `fma(+0, v, acc)` is `acc` unless `acc = -0` (an FTZ underflow) and v has a clear sign bit, when it is +0.
  Multi-row (prefill) rows of the full model also take *trailing* steps for keys after p (the causal-skip
  correction exists for exactly this). In both cases the only possible difference is the sign of an exactly
  zero output element reached through FTZ.
- Hence with `W ≥ offset + T` and S = 0 the window mode equals the full mode: decode rows bit for bit, prefill
  rows up to that zero-sign corner.

**Physical layout (window mode).** Per layer, K and V are buffers of `S + R` rows, `R = W + C`, C = the most tokens
one forward call writes (`prefill_chunk`, default 512 in window mode). Position j is stored at row j if j < S,
else at row `S + (j - S) mod R`. The buffer grows by doubling from 256 rows up to `S + R`; below that the map is
the identity. (Full mode grows the same way: doubling from 256 rows up to 32768, then by 32768 rows.) A call appending positions `P0 .. P0 + T - 1` (T ≤ C) overwrites positions `j - R`, all below
`P0 - W + 1`, the oldest key its first query still sees, because `R ≥ W + T - 1`. So memory is bounded by
`S + W + C` rows per layer for any context length, and evicted rows are reused. The kernels read keys through
this map in logical order (sinks, then the window keys as at most two contiguous ring runs); the map moves bits
only, so the physical layout never changes a result. Forward calls longer than C are split into chunks of C.
The KV-attention op takes any `(S, W, R)` layout but refuses a call of T > 1 query rows unless `R ≥ W + T - 1`
(with a smaller ring the call's own writes would evict keys its first rows see). A grown buffer is written
once: the old rows, the new rows and zero padding as one concatenation (bit copies).

**Schedules (window mode; any schedule must give the bits above).**
- Single query row (decode): three stages as the "Attention" decode schedule, reading keys through the map:
  scores per (key, row), the softmax with position tree slots, P·V chains over the visible keys as at most
  three contiguous storage runs (sinks, ring up to its end, ring from its start). Scratch bound: rows in passes
  under the decode cap ([FP_CONTRACT_ATTENTION_SCRATCH.md](FP_CONTRACT_ATTENTION_SCRATCH.md)).
- Several query rows (prefill chunks): the call's key range (the sinks, then the first row's window start to
  the last position) is gathered dense (bit copies; dequantised for a quantised cache, which is its
  definition). The dot products are one `matmul` (each output is exactly `R(dot_chain_d)`); a softmax kernel
  applies the score roundings, the max, the position-slot tree and the division per row over that row's
  visible columns and writes +0 at every other column; P·V is one `matmul` over all gathered columns. Its
  extra steps `fma(+0, v, acc)` for a row's invisible columns are identities except that they turn an
  accumulator of -0 into +0 (v with a clear sign bit) and that `0 · inf` is NaN; so a matmul output can
  differ from the definition only when it is a zero or a NaN, and exactly those elements are recomputed as
  the chain over the visible columns (`kv_pv_fix`). The query rows run in blocks whose scores fit a scratch
  budget (128 MiB), each block exactly the rows above over the same gathered columns: rows are independent, so
  the blocking never changes a bit. A quantised cache dequantises only the gathered range.

**Quantised cache.** On write, each (token, KV head) row of D values is quantised in groups of G values
(G divides D; G = 64 is the default and the CLI's, 32 is allowed) with `bits = 8` (4 is an experiment, not a
supported mode). Per group, exactly `reference::quant::quantize`:
- values flushed; `lo` = min, `hi` = max as selections in the order `-0 < +0` (no arithmetic);
- `range = sub(hi, lo)`; `scale = range > 0 ? div(range, 2^bits - 1) : 1`; `s = R(scale)`, `b = R(lo)`;
- `q = clamp(rint(div(sub(v, b), s)), 0, 2^bits - 1)`, a NaN quotient giving 0;
- non-finite: if the group holds a NaN or ±inf, or `range`, `s` or `b` is not finite, then `s = b =` the canonical
  NaN of dt and every `q = 0`, so the group dequantises to NaN (the host `quantize` rejects such input instead).

Packed row (U32 words): `D·bits/32` value words (value k of a word at bits `[k·bits, (k+1)·bits)`, MLX's
packing), then per group the parameters: for f16/bf16 one word `s_bits | b_bits << 16`, for f32 two words `s`,
`b`. For D = 128, G = 64, 8-bit, bf16: 34 words = 136 bytes instead of 256.

Dequantised value `x̂ = R(fma(s, q, b))` (the "Quantised matmul" dequantisation). **Attention is defined over
the dequantised cache**: every attention row is the row the unquantised mode computes with every cached K and V
row, the current call's own rows included, replaced by its dequantised copy. Kernels read the packed rows and
dequantise in registers; the result is the same bits. In full mode, single-query calls run the KV-cache kernels
(for one query at the last position they compute exactly `attention`'s decode row: no trailing keys), and
multi-row calls dequantise rows `0 .. offset + T` to a dense temporary and run `attention` unchanged (every
row is visible to the call; `kvcache::estimate` counts `ceil(256 MiB / layer) + 1` layers' dense
K, V: each lives until eval's next flush).

**Chunked prefill (any mode).** A prompt fed as several forward calls ("chunks") gives, row for row, the
logits of one call over the whole prompt, because every op except attention is row-independent and attention
rows depend only on the cache contents and the query position:
- window and quantised-window modes: exact (each query row has its own visible set; no trailing keys);
- full and quantised-full modes: exact up to the zero-sign corner above (a one-shot row takes trailing masked
  steps that a chunk's last rows do not).
- a chunked call is atomic: if any chunk fails, the cache returns to its state before the call (its length and
  every row still visible from it; in window mode each chunk first copies the visible ring rows it will
  overwrite: at most `W - 1` per layer per call). A one-chunk call is not: the caller evals its rows.

**Not promised.** Closeness of any opt-in mode to the full model; re-positioned (StreamingLLM) keys; paged or
shared caches across sequences (PLAN_NEXT E).

**Evidence:** `rustmlx/tests/kvcache.rs` and the `reference::kvcache` tests: KV quantise GPU == CPU ==
`reference::quant::quantize` (all dtypes, groups 32/64, bits 4/8, ±0, subnormals, constant groups, non-finite
poison); KV attention GPU == CPU == a hand-written reference over the visible set, in every mode and dtype,
single and multi-row, with the ring wrapped many times; window cache == full cache + window mask (decode, S = 0);
window ≥ length == full cache; quantised attention == attention over the dequantised copy; the multi-row schedule == the per-row kernels
(with forced -0 chains and 0 · inf at invisible keys); chunked == one-shot
prefill on synthetic models in every mode; split multi-row blocks == one block; a failed chunked call (a
persistent OOM too) keeps the length and visible rows; a retry equals a fresh run; ring layouts one row too small for a
multi-row call refused; measured growth/rollback-copy peaks == the estimate; bounded live buffers over 10k+ decode steps; the
mutation checks listed there.

## Linear attention (gated delta rule)

Pinned in its own file: [FP_CONTRACT_LINEAR_ATTENTION.md](FP_CONTRACT_LINEAR_ATTENTION.md) (the Qwen3.5
hybrid decoder: `Prim::GatedDeltaRule`, the Gated DeltaNet layer graph, the gated partial-RoPE attention, the
zero-centred norms, and the recurrent states in the KV cache). Its gradient and LoRA on hybrids:
[FP_CONTRACT_LINEAR_ATTENTION_GRAD.md](FP_CONTRACT_LINEAR_ATTENTION_GRAD.md). Qwen4 (`qwen4exp` / `qwen4_moe`)
multi-stream hyper-connections, lightning-indexer sparse attention, and N-gram per-layer embeddings:
[FP_CONTRACT_QWEN4.md](FP_CONTRACT_QWEN4.md). Llama 4 (`llama4` Scout / Maverick) iRoPE schedule and
sigmoid pre-input MoE routing: [FP_CONTRACT_LLAMA4.md](FP_CONTRACT_LLAMA4.md). Inkling 2 (`inkling2` /
`inkling2_loop`) looped MoE, relative-position + dynamic-sink attention, shortconv, and block attention
residuals: [FP_CONTRACT_INKLING2.md](FP_CONTRACT_INKLING2.md). Muse-Glimmer (`muse-glimmer`) 4-norm sandwich,
3:1 SWA + interleaved RoPE / NoPE schedule, pre-`o_proj` attention gate, and scaled softcapped logits / QLoRA:
[FP_CONTRACT_MUSE_GLIMMER.md](FP_CONTRACT_MUSE_GLIMMER.md). Gemma 4 (`gemma4`) owned `tanh`-GeGLU, heterogeneous
5:1 SWA / global `k_eq_v` attention, proportional RoPE, parallel Dense + 128E MoE, and SPM-BPE tokenizer / QLoRA:
[FP_CONTRACT_GEMMA4.md](FP_CONTRACT_GEMMA4.md).

## Rules for future ops
- **Comparisons and boolean casts** (`any`, `all`, `astype(bool)` when added) flush operands by bit
  manipulation before comparing, as max, argmax and the comparison ops above already do. Hardware may
  treat subnormal compare operands as zero; MLX has reported `any` and `astype(bool)` doing so. The
  result must not depend on that.
- **Rounding mode.** Metal cannot select the f32 arithmetic rounding mode. Round-to-nearest-even is a
  measured property (`fpcheck`'s exhaustive and boundary sweeps), never an assumption, so every new chip
  or OS is re-checked.
- **Conversion rounding.** Conversion rounding is the MSL 3.2 default (ties-to-even), measured. The
  language version is pinned, and Metal 4's conversion-rounding controls are not used. Narrowing to bf16
  is done by bit manipulation regardless, because the hardware conversion flushes subnormals.

## Not promised

- The accumulation order of `simdgroup_matrix`. It is undocumented and may change. Any kernel that uses it is an
  opt-in T1 fast path with its own empirical characterisation, never T2.
- Any Metal math-library transcendental (`exp`, `log`, `tanh`, ...), even with precise functions enabled.
- Behaviour under fast or relaxed math, or with contraction enabled.
- Stability across OS, Xcode or GPU changes without re-running `fpcheck --full`.
- NaN payloads (outputs are canonicalised).
- f64 (Apple GPUs have none).

## Test obligations

- Changing a primitive in `reference::ops`, the prelude pragmas, `CompileOptions::bit_exact()`, or the pinned
  language version requires `fpcheck --full` to report CONTRACT INTACT before the change is merged.
- Every new kernel ships with a bit-exact test against its `reference` twin. Unary f16/bf16 ops are tested
  exhaustively (2^16 inputs); unary f32 ops get an exhaustive 2^32 sweep where it's cheap (~1–5 s), and otherwise
  dense sampling of the boundaries.
- Every new machine or OS: run `fpcheck --full` and commit its record under `docs/fp-baselines/`.
- Every new arithmetic kernel gets a **non-equivalent** mutation check, one that changes the number or
  order of roundings (an `fma`, a reassociation, a reordered loop), which the GPU==CPU test must catch.
  Commuting the operands of a single IEEE `+` or `*` is bit-identical, so it is not a valid mutation (seen
  with RoPE: swapping `a*c + b*s` to `b*s + a*c` passes, as it should; fusing to `fma` is caught).

## Running

```
cargo run  --release -p kernels --bin fpcheck -- --full   # versioned contract check -> docs/fp-baselines/
cargo test --release                                     # fast suite (~1 s of GPU work)
cargo test --release -- --ignored --nocapture            # exhaustive 2^32 sweeps (~10 s total)
```

Run both on every macOS or Xcode update and on every new chip.
