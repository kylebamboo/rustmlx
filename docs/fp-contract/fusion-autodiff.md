# FP Contract: Kernel Fusion & Reverse-Mode Autodiff

Part of [FP_CONTRACT.md](../FP_CONTRACT.md).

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

