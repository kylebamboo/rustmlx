# FP Contract: Norms, Matmul, RoPE, bf16/f16 Model Path & Exact Selection Ops

Part of [FP_CONTRACT.md](../FP_CONTRACT.md).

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

Pinned in its own file: [FP_CONTRACT_ROPE.md](../FP_CONTRACT_ROPE.md). Tables are input data, computed on
the host in f64 with owned `exp`/`ln`/`sin_cos` (IEEE `+ − · /` only; |angle| ≤ 1.6e6), including the
frequency scaling schemes (linear, dynamic NTK, llama3, YaRN and its attention factor) and the rotary-dims
rule; the rotation `y1 = x1·c − x2·s`, `y2 = x2·c + x1·s` (each product rounded) is the GPU-mirrored kernel.

## bf16/f16 model path

Weights stay in their stored dtype (bf16/f16) in memory and are widened exactly to f32 on load. Every product
and sum accumulates in f32 (matmul FMA chains, reduction trees). Each op's output is rounded to its dtype with
RNE (bf16 via bit manipulation) **at exactly the points where the unfused graph stores a tensor**, and nowhere
else. A fused kernel must reproduce those intermediate roundings; that is what makes "fusion never changes
bits" a testable claim.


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

