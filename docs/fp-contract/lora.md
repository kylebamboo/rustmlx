# FP Contract: LoRA, Batched Loss & Gradient Accumulation

Part of [FP_CONTRACT.md](../FP_CONTRACT.md).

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
- **Companion LoRA contracts:** Philox training dropout: [FP_CONTRACT_LORA_DROPOUT.md](../FP_CONTRACT_LORA_DROPOUT.md);
  `modules_to_save` full-rank norms and `lm_head`: [FP_CONTRACT_MODULES_TO_SAVE.md](../FP_CONTRACT_MODULES_TO_SAVE.md);
  packed MoE expert LoRA: [FP_CONTRACT_MOE_LORA.md](../FP_CONTRACT_MOE_LORA.md); transposed quantised matmul VJPs:
  [FP_CONTRACT_QMATMUL_T.md](../FP_CONTRACT_QMATMUL_T.md); deterministic dense LoRA `merge_into`, merged safetensors
  export, and HF `bf16` MoE / PEFT per-expert interop: [FP_CONTRACT_LORA_MERGE.md](../FP_CONTRACT_LORA_MERGE.md);
  LoRA+, DoRA / QDoRA, IA³, and PEFT refusals: [FP_CONTRACT_DORA.md](../FP_CONTRACT_DORA.md); preference
  optimisation (`DPO`, `SimPO`, `ORPO`): [FP_CONTRACT_DPO.md](../FP_CONTRACT_DPO.md).

