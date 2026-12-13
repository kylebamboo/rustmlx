# FP Contract — Checkpointed Target-Row Chunked Cross-Entropy

Companion to [FP_CONTRACT.md](FP_CONTRACT.md) ("LoRA", training loss and batched loss),
[FP_CONTRACT_FULL_FINETUNE.md](FP_CONTRACT_FULL_FINETUNE.md), and
[FP_CONTRACT_MODULES_TO_SAVE.md](FP_CONTRACT_MODULES_TO_SAVE.md).

## 1. Motivation

On large-vocabulary models (`V = 151,936 .. 248,320` on Qwen3 / Qwen3.5 / Qwen4; `V = 202,048` on
Llama 4), materialising `[n, V]` `f32` logits and `log_softmax` intermediates across `n = B * T`
target tokens in a single unchunked autodiff graph holds 6–8 concurrent `[n, V]` `f32` buffers live
across the forward-to-backward turn-around (~25–32 GiB at `n = 4,096, V = 248,320`).

Chunking along the **target-row axis** in fixed chunks of `LOSS_CHUNK_ROWS = 128` rows with
reverse-mode activation checkpointing bounds `[*, V]` intermediates to `[128, V]` (~121 MiB per
tensor at `V = 248,320`), freeing each chunk's forward `[128, V]` buffers before the next chunk
runs.

## 2. Forward Rule (Pure Schedule Identity — Zero Bit Change)

Given target hidden states `x_tgt` (`[n, D]`) and target token indices `ids` (`[n]` `u32`):

1. **Final normalisation (unchunked):**
   `h = final_norm(x_tgt)` (`[n, D]`; identity on architectures without a separate post-stack norm
   such as Qwen4). Running `final_norm` on `[n, D]` before chunking preserves its weight cotangent
   `d_gamma` bit-for-bit across all `n`.
2. **Small-target fast path (`n <= LOSS_CHUNK_ROWS`):**
   Evaluates the unchunked graph directly:
   `nll = -take_along_last(log_softmax(f32(head(h)), -1), ids)` (`[n]` `f32`).
3. **Chunked path (`n > LOSS_CHUNK_ROWS`):**
   For `c = 0 .. ceil(n / C) - 1` with `C = LOSS_CHUNK_ROWS = 128`, `lo = c * C`,
   `hi = min(lo + C, n)`, and `h_c = h[lo..hi, :]`:
   `nll_c = -take_along_last(log_softmax(f32(head(h_c)), -1), ids[lo..hi])` (`[hi - lo]` `f32`).
   The per-target negative log-likelihoods are concatenated in order:
   `nll = concat([nll_0, ..., nll_{K-1}], axis = 0)` (`[n]` `f32`),
   and reduced by the single contracted `sum(nll, -1)` (and `div(..., f32(n))` for mean loss).

Because `Linear::forward`, `f32(...)`, `log_softmax(-1)`, `take_along_last`, and `neg` are strictly
row-independent, **`nll` and the scalar loss are bit-for-bit identical to the unchunked graph for
every `n`, every activation dtype, every head representation (dense, MLX affine, GGUF), and on both
GPU and CPU**.

## 3. Reverse-Mode VJP Rule

`nll` registers a checkpointed custom VJP macro-node over `(h, head_weights...)` so forward
`[hi - lo, V]` buffers are not retained for backward. Given cotangent `g_nll` (`[n]` `f32`) with
`g_c = g_nll[lo..hi]`:

1. **Hidden-state cotangent `gh` (`[n, D]`):**
   For each chunk `c`, recomputes chunk `c`'s local VJP `gh_c = d(nll_c) / d(h_c)` at cotangent
   `g_c` and concatenates `gh = concat([gh_0, ..., gh_{K-1}], axis = 0)`.
   Because each row's `log_softmax` VJP and `g_logits_c @ W` (or `QMatmulT` / `GgufMatmulT`) are
   strictly row-independent and `concat` is a bit copy (preserving `-0.0`), **`gh` and every
   upstream decoder / LoRA / QLoRA gradient are bit-for-bit identical to the unchunked graph for
   every `n`**.
2. **Dense head weight & bias cotangents (`dW`, `dbias`, active only when `lm_head` or tied
   `embed_tokens` is trained and `n > LOSS_CHUNK_ROWS`):**
   Let `g_raw_c` (`[hi - lo, V]` in `W.dtype()`) be the cotangent of chunk `c`'s pre-bias dense
   projection `h_c @ W^T`.
   - `dw_c = matmul(f32(g_raw_c)^T, f32(h_c))` (`[V, D]` `f32`, unrounded to `W.dtype()` per chunk).
   - `acc_W` folds `dw_c` sequentially in ascending chunk order `c = 0 .. K - 1` via IEEE `add_f32`
     (`acc_0 = dw_0`, `acc_c = add_f32(acc_{c-1}, dw_c)`), then rounds once: `dW = R_{W.dtype()}(acc_{K-1})`.
   - If `head` has an active bias `b`, `db_c = sum_axes(f32(g_raw_c), [0])` (`[V]` `f32`) folds
     sequentially in ascending chunk order via `add_f32` and rounds once: `db = R_{b.dtype()}(acc_b)`.
   - `GPU == CPU` holds to 0 ULP for all `n` and all dtypes.
