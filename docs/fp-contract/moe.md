# FP Contract: Mixture of Experts (`rustmlx::moe`)

Part of [FP_CONTRACT.md](../FP_CONTRACT.md).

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

