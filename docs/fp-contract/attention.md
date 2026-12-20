# FP Contract: Exact & Flash Attention

Part of [FP_CONTRACT.md](../FP_CONTRACT.md).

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
    fused kernel (which also serves Tk = 0): [FP_CONTRACT_ATTENTION_SCRATCH.md](../FP_CONTRACT_ATTENTION_SCRATCH.md).
  - GQA maps query head h to kv head `h / (H / Hkv)`.
- Evidence: `rustmlx/tests/attention.rs`. Fused == unfused graph == CPU stream in f32/f16/bf16 (and
  f32 over 16-bit KV stores), for no mask, causal, KV-cache offsets, sliding windows (including
  256-aligned zero-copy SWA window views in `KvCache::attend_window`), GQA/MQA, Tk crossing
  256-key blocks, D up to 512, fully masked rows and inputs at odd offsets. Dropping the rounding
  of p is detected.

## Flash attention (opt-in; `reference::flash_attention` ↔ `flash_attention.metal`)

An **opt-in** attention mode (`AttnImpl::Flash`, `generate --attn flash`). It is never the default, and the
default (exact) attention above is unchanged. Flash attention is **its own numerical definition**: an online
softmax over fixed key blocks and fixed key segments, pinned below. GPU == CPU bit for bit (T2) and
deterministic, but its results differ from default attention by rounding. In the contract's sense it is a
**different model**: outputs, logits and tokens are compared with default attention only for closeness.
Over a window/sinks or quantised KV cache, flash has its own pinned definitions (one per combination):
[FP_CONTRACT_FLASH_KV.md](../FP_CONTRACT_FLASH_KV.md).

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
  the chains of 2.8 for dims t + 128c of all rows (c < DC; DC = 1, 2, 4 for D ≤ 128, 256, 512). Partials (m, l, o) are written as exact f32; a
  combine kernel (one thread per row and dimension) runs steps 3 and 4. With a single segment the decode
  kernel applies steps 3–4 itself.
- **Prefill** (Tq > 4): one threadgroup of 256 threads (128 for f32, D ≤ 128) per (b, kv head, 16
  rows). A thread runs 4 or 8 score chains (4 rows × 1 or 2 keys) and 8 or 16 value chains (2 or 4
  rows × 4 dims) over 64-key segment chunks, step 3 in registers. Head dims 257 to 512: 8 rows of 256
  threads over one 128-key chunk per segment (a 16-row q tile of 512 dims would fill the 32 KiB of
  threadgroup memory alone; [FP_CONTRACT_FLASH_KV.md](../FP_CONTRACT_FLASH_KV.md), "Head dims above 256"). Segments no row of the threadgroup sees (m = −inf for every
  row: step 3 skips them) are not run.
- Autodiff through flash attention is refused (`Error::Unsupported`) in v1: training uses default attention.
- Shapes: D ≤ 512 (`flash::MAX_D`); the tile is a schedule choice, so every D has the same definition.
- Evidence: `rustmlx/tests/flash_attention.rs`. GPU == CPU on random and adversarial inputs (−inf masks, NaN
  and inf in q/k/v, scores up to 1e30, Tk = 1 and Tk off the 32/128 grid, GQA/MQA, sliding windows, cache
  offsets, f32/f16/bf16, both schedules, D up to 512 including 257, 300, 384, 510); both equal an independent hand-written oracle of the steps above;
  a decode row equals the matching prefill row, and a model's cached decode equals its prefill; mutants of
  the oracle (block order reversed, `l·α + σ` rounded twice instead of one fma, the rescale applied after
  the block's chain instead of before it, block size 16 or 64, segment size 256, the final division dropped)
  are each detected. Flash vs default attention is checked for closeness
  only.

