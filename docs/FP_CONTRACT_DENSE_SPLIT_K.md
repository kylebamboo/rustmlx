# FP Contract — Opt-In Dense Split-K Matmul (`MatmulImpl::SplitK` / `--matmul split-k`)

Companion to [FP_CONTRACT.md](FP_CONTRACT.md) ("Matmul", "Quantised matmul family", "Mixture of experts"),
[FP_CONTRACT_GGUF_F32_RESIDUAL.md](FP_CONTRACT_GGUF_F32_RESIDUAL.md), and [PERFORMANCE.md](PERFORMANCE.md#performance-analysis-t2-safe-optimisations-first-llamacpp-baseline)
("Dense matrix-vector round").

## 1. Motivation & Model Identity

By default (`MatmulImpl::Exact`, `--matmul exact`), dense matrix multiplication (`Prim::Matmul`,
`Prim::GatherMatmul`) evaluates each output element as a single sequential `f32` FMA chain over
`k = 0..K-1` from `+0.0` (`reference::linalg::dot_chain`). At `M <= 4` (decode), parallelism is over
the `N` output columns and `M` rows only, leaving a `K`-step dependent FMA chain per column.

Opting into `MatmulImpl::SplitK` (`--matmul split-k`) selects a distinct, contracted inference model
in which dense linear and MoE expert projections (`Linear::Dense`, `Experts::Dense`) adopt the
**exact same pinned `QSEG = 256` segmented accumulation and sequential left-fold order** as the
quantised matmul family (`reference::linalg::seg_dot`):

- `MatmulImpl::Exact` remains the default across all APIs, models, and CLI commands; default logits
  hashes, attention `P @ V` (`AttnImpl`), and transposed backward `QMatmulT` (`g @ dequantize(W)`)
  are unchanged bit-for-bit.
- `MatmulImpl::SplitK` composes orthogonally with `AttnImpl` (`Exact` or `Flash`), `KvCacheConfig`,
  and `--f32-residual` (mixed-output `(T_w, T_w) -> F32`).

## 2. Numerical Definition (`Prim::SegMatmul`, `Prim::GatherSegMatmul`)

Let `QSEG = 256` (`reference::linalg::QSEG`, `RX_QSEG` in MSL).

### 2.1 `Array::try_seg_matmul` and `Array::try_seg_matmul_f32` (`Prim::SegMatmul`)

For `A` (`[..., M, K]` in `T_in`) and `B` (`[..., K, N]` in `T_in`) with
`T_in in {F32, BF16, F16}` and output dtype `T_out in {T_in, F32}` (broadcasting leading batch axes
identically to `Array::try_matmul`):

1. **Operand widening:** Each input element is loaded to `f32` via `T_in::load` (flushing `F32`
   subnormals; `F16` and `BF16` subnormals widen to exact normal `f32`).
2. **Empty contraction (`K == 0`):** Every output element is `+0.0` (`T_out::store(0.0f32)`).
3. **Segmented FMA chains (`K > 0`):** Partition `[0, K)` into `nseg = ceil(K / 256)` contiguous
   segments `s in 0..nseg` covering `k in [256*s, min(K, 256*(s+1)))`. For each segment `s`, compute
   the partial sum `p_s` in ascending `k` order from `+0.0f32` via single-rounded DAZ/FTZ FMA
   (`p = ops::fma(a_k, b_k, p)`).
4. **Sequential left fold:** Combine segment partials in ascending segment order `s = 0..nseg-1`
   via IEEE `f32` addition (`tot = p_0; for s in 1..nseg { tot = ops::add(tot, p_s) }`; equivalently
   folding from `-0.0f32` for `nseg >= 1`, since `add(-0.0, x) == x` for every `f32` value including
   `+0.0` and `-0.0`, and canonicalising any NaN). Note that for `1 <= K <= 256` (`nseg == 1`),
   `seg_dot` is bit-identical to `dot_chain`.
5. **Single output rounding:** Round `tot` once to `T_out` (`T_out::store(tot)`).

### 2.2 `Array::try_gather_seg_matmul` and `Array::try_gather_seg_matmul_f32` (`Prim::GatherSegMatmul`)

For `x` (`[T, kk, K]` in `T_in`), `idx` (`[T, kk]` in `U32`), and `W` (`[E, N, K]` in `T_in`), each
routed output `(t, j, col)` with `e = idx[t, j]`:

- If `e >= E`, writes the canonical quiet NaN of `T_out` (`CANONICAL_NAN_F32` stored to `T_out`).
- If `e < E`, evaluates `seg_dot(K, |k| T_in::load(x[t, j, k]), |k| T_in::load(W[e, col, k]))` and
  stores once to `T_out`.

## 3. Schedules, Fusion, and Bit-Exactness (`T2`)

Every schedule computes the identical function above, so `GPU == CPU` holds to **0 ULP** across all
batch sizes, row counts `M`, strided/transposed layouts, and fusion boundaries:

- **Few-row dense (`M <= 4`, `seg_matvec1` / `seg_matvec4`):** Grid `(ceil(N / 32), 1, batch)` with
  `32 * clamp(ceil(K / 256), 1, 8)` threads (`<= 256 = THREADGROUP`). Up to 8 simdgroups per
  threadgroup evaluate consecutive `256`-element segments in parallel using per-simdgroup coalesced
  `16`-byte vector sub-tiles, then simdgroup 0 folds the round's partials left-to-right in ascending
  segment order. Both kernels serve as fusion heads (`HeadKind::SegMatvec1`, `HeadKind::SegMatvec4`)
  accepting elementwise prologues and epilogues with `(head_kind, in_dtype, out_dtype)` in the
  fusion cache key.
- **Tiled dense (`M >= 5`, `seg_matmul` / `seg_matmul_small`):** Reuses `rx_mm_tiles<..., SEG = 256>`
  (`RxMmSmall` `32x64` tiles with prefetch for plain `M <= 192`, `RxMmBig` `64x64` tiles for `M > 192`
  and `HeadKind::SegMatmul` fused epilogues), folding `acc` into `tot` at every `256`-element `k`
  boundary and at `K`.
- **Gathered MoE (`gather_seg_matvec` for `T * kk <= 32`, `gather_seg_matmul` / `gather_seg_matmul_small`
  above):** Decode runs one `(t, slot)` row per threadgroup row via the segmented matvec body;
  prefill buckets rows by expert (`moe_bucket`) and runs `rx_mm_tiles<..., SEG = 256>`.
- **Kill matrix:** Both `DenseSeg` and `DenseSegMoe` participate in the 6-mutant fold kill matrix
  (`tests/qmm_mutants.rs`: `Reversed`, `Pairwise`, `Dropped`, `Swapped`, `Rounded`, `NoRestart`).

## 4. Scope (Inference-Only; Fail-Closed Autodiff & Training)

`MatmulImpl::SplitK` is an inference option (like `AttnImpl::Flash`):

- Reverse-mode autodiff (`grad.rs`) fails closed on `Prim::SegMatmul` and `Prim::GatherSegMatmul`
  with `Error::Unsupported`.
- `LoraTrainer::new` and `FullTrainer::new` fail closed with `Error::Unsupported` when
  `model.matmul_impl != MatmulImpl::Exact`.
