# Floating-point contract: MoE expert LoRA (`rustmlx::lora`, `rustmlx::moe`)

This document pins the bit-exact semantics of `Prim::GatherMatmul`'s weight gradient and packed
Mixture-of-Experts LoRA adapters (`gate_proj`, `up_proj`, `down_proj` on `FeedForward::Moe`
layers), extending the "LoRA" and "Mixture of experts" sections of [FP_CONTRACT.md](FP_CONTRACT.md)
(with packed expert QLoRA `dx` scheduled directly from packed weights via
[FP_CONTRACT_QMATMUL_T.md](FP_CONTRACT_QMATMUL_T.md)).
Every op is an existing T2 op, so MoE expert LoRA (dense, MLX affine, and GGUF QLoRA) is
bit-identical on GPU and CPU and reproducible across runs.

## `GatherMatmul` weight gradient (`dW`)

For `y = gather_matmul(x, idx, W)` with `x` `[T, slots, K]`, `idx` `U32 [T, slots]`, `W`
`[E, N, K]` (all float dtype `dt`), `y` `[T, slots, N]`, and output cotangent `g` `[T, slots, N]`:

- **Input gradient `dx`:** unchanged (`g.try_gather_matmul(idx, W.transpose([0, 2, 1]))`), computed
  when `x` depends on a differentiation primal.
- **Weight gradient `dW`:** computed only when `W` depends on a differentiation primal (frozen
  experts pay zero cost). Let `M = T * slots`.
  - If `M == 0`: `dW = zeros([E, N, K], dt)`.
  - Otherwise, rows `0..M` are processed in fixed chunks of
    `C = max(1, min(max(floor(16_777_216 / NK), E), floor((2^32 - 1) / NK)))` rows (`NK = max(1, N * K)`;
    at least `E` rows, because each `scatter_add_rows` copies the whole `[E, N * K]` accumulator, so
    the copies stay within the outer-product work) into an f32 accumulator `acc` (`zeros([E, N * K], F32)`):
    ```
    for start in (0..M).step_by(C):
        outer_c = reshape(mul(g[start..end], x[start..end]), [c, N * K])   // product in dt
        acc     = scatter_add_rows(acc, idx[start..end], f32(outer_c))     // f32 accumulation
    dW = reshape(R_dt(acc), [E, N, K])                                     // single rounding to dt
    ```
  - For each expert `e` (`0 <= e < E`) and weight element `(n, k)`, `acc` starts at `+0.0` and sums
    `f32(mul_dt(g[r, n], x[r, k]))` over every row `r` (`0 <= r < M`) with `idx[r] == e` in
    ascending row-major `(t, slot)` order (no atomics; deterministic bitonic-linked accumulation in
    f32, rounded once to `dt`). Out-of-range `idx[r] >= E` contributes nothing. Because accumulation
    stays in f32 across chunks, the output bits are independent of chunk size `C` (tested bit-for-bit
    against unchunked `C = M` across `F32`, `BF16`, and `F16`), while capping each `outer_c`
    intermediate at 64 MiB or the accumulator's size, whichever is larger, and avoiding any `M * N * K <= 2^32 - 1` limit on batch/sequence length
    (only a single weight matrix `N * K <= 2^32 - 1` is required).
- **Schedule actually run (`moe::vjp::gather_matmul_dw`).** The chunked graph above is the
  *definition*. When the tiling fits (`ceil(M / BM) + E + 1 <= 65535` work items, with
  `BM = MatmulParams::SMALL_TILE_M` if `M <= E * GATHER_SMALL_ROWS_PER_EXPERT`, else `TILE_M`, and
  `E`, `N`, `K` within `u32`), the VJP instead emits one `Prim::GatherMatmulDw { e }` node: on the
  GPU a `moe_bucket` pass groups the rows by expert in ascending row order, then one
  `gather_matmul_dw_{dt}` dispatch over `(ceil(K / 64), ceil(N / 64), E)` threadgroups accumulates
  each expert's rows in f32 and rounds once to `dt`; the CPU evaluates the same definition. It is
  bit-identical to the chunked graph (test `chunked_dw_is_bit_identical_to_unchunked_across_dtypes_and_streams`
  in `moe/vjp.rs`, `F32`/`BF16`/`F16`, GPU and CPU, including an out-of-range index), and its
  second-order VJP differentiates the chunked graph. Shapes that do not fit fall back to the chunked
  graph.

## Packed expert LoRA adapters

On a sparse MoE layer `i` (`config.moe.is_sparse(i)`), `Module::Gate`, `Module::Up`, and
`Module::Down` adapt the packed expert projections (`mlp.switch_mlp.{gate,up,down}_proj`):

- **Shapes (f32):** `A` is `[E, r, in]`, `B` is `[E, out, r]`, with `(in, out) = (D, I_moe)` for
  `gate_proj`/`up_proj` and `(I_moe, D)` for `down_proj`, where `E = num_experts` and
  `I_moe = moe_intermediate_size`.
- **Initialisation:** `A` uniform in `(-1/sqrt(in), 1/sqrt(in))` from
  `Key::new(seed).fold_in(layer).fold_in(module.index())` over shape `[E, r, in]`; `B = +0.0` over
  `[E, out, r]`.
- **Forward:** for routed input `x` `[T, top_k, in]`, routing indices `idx` `U32 [T, top_k]`, and
  frozen base output `base` `[T, top_k, out]` (dtype `dt`; dense, MLX-quantised, or GGUF):
  1. `x32 = f32(x)` (computed once and shared across `gate_proj` and `up_proj` when either is
     adapted, matching dense `adapt_all`).
  2. When training-time `lora_dropout` is active (`FP_CONTRACT_LORA_DROPOUT.md`),
     `x_in = where(u >= p, x32 * inv_keep, +0.0)` with `u = uniform(key, [T, top_k, in])`;
     otherwise `x_in = x32`.
  3. `h = gather_matmul(x_in, idx, A)` (`[T, top_k, r]` f32).
  4. `u = gather_matmul(h, idx, neg(B))` (`[T, top_k, out]` f32).
  5. `d = mul(u, s)` with `s = f32(alpha / r)` (or `f32(alpha / sqrt(r))` for rsLoRA).
  6. `out = R_dt(sub(f32(base), d))`.
  When `B = +0.0`, `u = +0.0` and `d = +0.0`, so `sub(f32(base), +0.0)` preserves `-0` and leaves
  every base MoE logit bit-identical.
- **Shared expert LoRA adapters (`Module::SharedGate`, `Module::SharedUp`, `Module::SharedDown`):**
  On MoE models whose sparse layers carry a shared expert (`Qwen2-MoE`, `Qwen3.5-MoE`, `Qwen4`,
  `Llama 4`; `MoeConfig::shared_intermediate_size = Some(I_shared)`), the shared expert's three
  projections (`mlp.shared_expert.{gate,up,down}_proj`, with HF path aliases `.mlp.shared_experts.`
  and `.feed_forward.shared_expert.` canonicalised to `.mlp.shared_expert.`) occupy indices `12, 13, 14`
  at the end of `Module::ALL` (preserving Philox initialisation and dropout keys `0..11` for all
  existing modules). Each is adapted as a standard 2-D dense `LoraLayer` (`A: [r, in]`, `B: [out, r]`,
  `f32`, `LoraLayer::apply`, `adapt_all` sharing `f32(h)` across `SharedGate` and `SharedUp`) before
  any optional scalar `sigmoid(shared_expert_gate(h))` gating. Select via `--targets shared-expert`,
  `--targets attn+shared-expert`, `--targets all-linear`, or explicit module paths; refuses with
  `Error::Unsupported` on models without a shared expert. GGUF LoRA files (`LoraAdapter::load_gguf`,
  `serve --lora`) name them `blk.{i}.ffn_{gate,up,down}_shexp.weight.lora_{a,b}` and load onto the
  same modules, bit-identical to the PEFT adapter and reloading bit for bit after `save_peft`
  (`tests/moe_lora_gguf.rs`); GGUF LoRA on packed routed experts (`ffn_*_exps`) is refused.
- **Unadapted components:** the router (`mlp.gate`) and the 1-row scalar `mlp.shared_expert_gate`
  stay frozen (explicitly targeting them in `target_modules` is refused with `Error::Unsupported`).
- **Default targets:** `LoraConfig::for_model(&Config)` defaults to attention-only (`q/k/v/o`, plus
  `linear_attn` on hybrids) on MoE models so default adapters remain PEFT/Unsloth-interoperable and
  low-memory, and `"all-linear"` on dense and non-MoE hybrid models. Opt in to MoE shared-expert
  and/or packed routed-expert LoRA with `LoraConfig::parse_targets("attn+shared-expert")`,
  `"shared-expert"`, `"attn+experts"`, `"experts"`, or `LoraConfig::all_linear()`.

## Saved tensor layout (packed by default, PEFT 2-D on request)

By default (`LoraAdapter::save`), packed expert adapters are saved in `adapter_model.safetensors` as f32 3-D tensors under the
model's decoder prefix (`model.` or `model.language_model.`):

- `base_model.model.{prefix}layers.{i}.mlp.switch_mlp.{gate,up,down}_proj.lora_A.weight` (`[E, r, in]`)
- `base_model.model.{prefix}layers.{i}.mlp.switch_mlp.{gate,up,down}_proj.lora_B.weight` (`[E, out, r]`)

**Interoperability note:** Hugging Face PEFT expects per-expert 2-D `mlp.experts.{e}.*_proj` keys
and will silently ignore 3-D `switch_mlp.*` tensors, so the default packed layout is
**rustmlx-only**. For PEFT/Unsloth, save with `LoraAdapter::save_peft` (`rustmlx lora-train
--peft-experts`), which unstacks each `[E, r, in]` / `[E, out, r]` pair into 2-D
`mlp.experts.{e}.{gate,up,down}_proj.lora_{A,B}.weight` tensors; `LoraAdapter::load` / `load_into`
read both layouts back (2-D requires every expert `0..E-1` with one rank;
[LORA_INTEROP.md](LORA_INTEROP.md) §8, [FP_CONTRACT_LORA_MERGE.md](FP_CONTRACT_LORA_MERGE.md) §4).
Attention-only adapters (`--targets attn`, the MoE default) need neither.
Loading in rustmlx accepts f32/f16/bf16 tensors (widened exactly to f32) and fails closed
(`Error::Format`) on shape mismatches or if a dense `mlp.{name}` tensor is supplied for a sparse
MoE layer (or vice versa).
