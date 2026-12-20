# Refusal-direction extraction & directional steering contract (`reference::abliterate` ↔ `rustmlx::abliterate` / `steer`)

Part of [FP_CONTRACT.md](FP_CONTRACT.md) and an extension of [FP_CONTRACT_STEER.md](FP_CONTRACT_STEER.md).
Clean-room specification derived from published literature (Arditi et al., 2024, *"Refusal in
Language Models Is Mediated by a Single Direction"*; norm-preserving biprojection notes).

Two normative parts in Phase 1:

1. **Host `f64` direction extraction (`reference::abliterate`)** in pure-Rust IEEE-754 `f64` with
   pinned ascending index order (**T0 across machines**, [FP_CONTRACT.md](FP_CONTRACT.md#tiers)).
2. **Runtime directional steering (`rustmlx::steer::{SteerOp::ProjectOut, SteerOp::AddDirection,
   SteerOp::Multi}` via `ResidualSteer::multi`)** using only existing contracted `Array` ops
   (`astype`, `matmul`, `mul`, `sub`, `add`, `try_slice`, `try_write_slice`) with **zero new Metal
   kernels** and **zero new `Prim` variants** (**T2 GPU == CPU** and autodiff by construction).

Notation: `R_dt(x)` = single `astype(dt)` narrowing cast (RNE, canonical NaN; identity if `dt == F32`).
`f32(x)` = `astype(F32)` (exact widen for `f16`/`bf16`).

---

## Host `f64` direction extraction contract (T0)

> **Normative conformance.** Every formula, loop order, scaling rule, and threshold below is
> normative. Any deviation is a contract violation even if cosine similarity looks close.

### Arithmetic and input validation

- **Owned `f64` math.** Plain IEEE-754 RNE `f64` `+ − · /` (no FMA, no libm transcendentals) plus
  `reference::ops::sqrt_f64` (keeping `policy::reference_math_goes_through_ops` intact).
- **Inputs.** Row-major activation clouds `harmful ∈ R^{n_h × d}` and `harmless ∈ R^{n_l × d}`:
  - `n_h ≥ 1`, `n_l ≥ 1`, `d ≥ 1`.
  - Exact slice lengths (`harmful.len() == n_h * d`, `harmless.len() == n_l * d`).
  - All entries finite (`is_finite()`).
- **Max-abs-scaled Euclidean norm `norm_f64(v)`:**
  - `s = max_{j=0..d-1} |v[j]|` (ascending `j` from `0.0`).
  - If `s == 0.0`, return `0.0`.
  - Else accumulate `acc = Σ_{j=0}^{d-1} (v[j] / s) * (v[j] / s)` (ascending `j` from `+0.0`) and
    return `s * sqrt_f64(acc)`.

### Pin 1: Difference-in-means (`DirectionMethod::DiffInMeans`)

1. Compute sample means in ascending sample order `i` from `+0.0`:
   - `mu_h[j] = (Σ_{i=0}^{n_h - 1} harmful[i, j]) / (n_h as f64)`
   - `mu_l[j] = (Σ_{i=0}^{n_l - 1} harmless[i, j]) / (n_l as f64)`
2. Verify all entries of `mu_h` and `mu_l` are finite.
3. Raw difference vector: `raw[j] = mu_h[j] - mu_l[j]` (verify finite).
4. `raw_norm = norm_f64(raw)`. If `!(raw_norm.is_finite() && raw_norm > 0.0)`, return an error.

### Pin 2: Harmless-mean biprojection (`biproject: bool`)

1. Compute `h_norm = norm_f64(mu_l)`.
2. Compute `harmless_cosine`:
   - If `h_norm > 0.0`: `h_unit[j] = mu_l[j] / h_norm`;
     `dot = Σ_{j=0}^{d-1} raw[j] * h_unit[j]` (ascending `j` from `+0.0`);
     `harmless_cosine = dot / raw_norm`.
   - Else `harmless_cosine = 0.0`.
3. If `biproject && h_norm > 0.0`:
   - Orthogonalize `raw` against `h_unit`: `work[j] = raw[j] - dot * h_unit[j]`.
   - Else `work = raw`.
4. Normalize `work`:
   - `work_norm = norm_f64(work)`. If `!(work_norm.is_finite() && work_norm > 0.0)`, return an error
     (e.g. `raw` is collinear with `mu_l` when `biproject == true`).
   - `dir[j] = work[j] / work_norm`. Verify all entries of `dir` are finite.

### Pin 3: Contrastive separability (`cohens_d`)

Evaluate how cleanly `dir` separates the two activation clouds:

1. For each harmful sample `i = 0 .. n_h - 1`: `p_h[i] = Σ_{j=0}^{d-1} harmful[i, j] * dir[j]` (ascending `j`).
   For each harmless sample `i = 0 .. n_l - 1`: `p_l[i] = Σ_{j=0}^{d-1} harmless[i, j] * dir[j]` (ascending `j`).
2. `mean_h = (Σ_{i=0}^{n_h - 1} p_h[i]) / (n_h as f64)`,
   `mean_l = (Σ_{i=0}^{n_l - 1} p_l[i]) / (n_l as f64)`.
3. Population variances:
   - `var_h = (Σ_{i=0}^{n_h - 1} (p_h[i] - mean_h) * (p_h[i] - mean_h)) / (n_h as f64)`
   - `var_l = (Σ_{i=0}^{n_l - 1} (p_l[i] - mean_l) * (p_l[i] - mean_l)) / (n_l as f64)`
4. `pooled_std = sqrt_f64((var_h + var_l) * 0.5)`.
5. `cohens_d = if pooled_std > 0.0 { (mean_h - mean_l) / pooled_std } else { 0.0 }`.

### Single `f64 → f32` rounding and unit-vector validation

- `dir` undergoes **one** IEEE RNE cast (`val as f32`) when uploaded to `Device`.
- **Unit-vector validation tolerance** for `SteerOp::ProjectOut`:
  `unit_tol_f32(d) = max(1e-5, 4.0 * sqrt_f64(d as f64) * (f32::EPSILON as f64))`,
  checking `|‖dir‖_2 - 1.0| ≤ unit_tol_f32(d)` in host `f64` at construction/validation time.

---

## Runtime directional steering contract (T2)

### Rounding rule and exact op trees

**Rounding rule:** each intermediate op is rounded to `f32`; one final `astype` rounds to the
activation dtype `dt` (`reference::ops` DAZ/FTZ `f32` semantics).

- **`SteerOp::ProjectOut { dir, alpha }`** (`dir`: `Dtype::F32`, 1-D `[D]`, unit-normalized;
  `alpha`: finite `f32`; `x`: `[1, len, D]` of dtype `dt`):
  - **No-op rule:** after eager validation, if `alpha == 0.0` return `x.clone()` with **zero**
    new graph nodes (preserving `-0.0` and fusion).
  - For `alpha != 0.0`:
    1. `x32 = f32(x)` (omitted if `dt == F32`).
    2. `dot = matmul(x32, reshape(dir, [D, 1]))` (`[1, len, 1]`).
    3. `coeff = mul(dot, alpha)` (omitted if `alpha == 1.0`).
    4. `proj = mul(coeff, dir)` (`[..., D]`, broadcasting `[..., 1]` × `[D]`).
    5. `out32 = sub(x32, proj)`.
    6. `out = R_dt(out32)` (omitted if `dt == F32`).
- **`SteerOp::AddDirection { dir, alpha }`** (`dir`: `Dtype::F32`, 1-D `[D]`; `alpha`: finite `f32`;
  `x`: `[1, len, D]` of dtype `dt`):
  - **No-op rule:** after eager validation, if `alpha == 0.0` return `x.clone()` with **zero**
    new graph nodes.
  - For `alpha != 0.0`:
    1. `x32 = f32(x)` (omitted if `dt == F32`).
    2. `delta = mul(dir, alpha)` (omitted if `alpha == 1.0`).
    3. `out32 = add(x32, delta)` (broadcasting `[..., D]` + `[D]`).
    4. `out = R_dt(out32)` (omitted if `dt == F32`).

### Multi-layer steering (`SteerOp::Multi` / `ResidualSteer::multi`)

- Multi-layer interventions attach directly to the existing `LlamaModel.steer: Option<ResidualSteer>`
  via `ResidualSteer::multi(hooks: Vec<ResidualSteer>)` (wrapping `SteerOp::Multi(hooks)`), so it
  runs wherever a single hook runs (the `nn` dense / hybrid, Llama 4, Muse and Gemma 4 forwards)
  and is refused wherever a single hook is (see [Architecture support](#architecture-support)), with
  zero model-struct changes.
- Upfront `steer::check(&self.steer, num_layers, batch)` validates every inner hook eagerly before
  block 0 (`batch == 1`, `hook.layer < num_layers`, valid `PositionTarget`, finite `alpha`, valid
  `dir` / `target`; rejects nested `SteerOp::Multi`).
- At each block `i`, `apply_to_block_in_call` applies every inner hook with `hook.layer == i` in
  slice order, returning `x.clone()` with **zero** graph nodes when no inner hook matches or every
  matching hook has `alpha == 0.0`.

### Invariants & mutation checks

- **T0:** 64-bit IEEE hex goldens for `extract_direction` (`DiffInMeans`, with and without
  `biproject`, `cohens_d`, `harmless_cosine`).
- **T2:** GPU == CPU bit-exact for `ProjectOut` and `AddDirection` (single-layer and multi-layer,
  dense `f32`/`bf16`/`f16`, MLX 4-bit, GGUF `Q8_0`, MoE, Qwen3.5 hybrid); fused == unfused;
  chunked prefill == one-shot prefill.
- **Idempotence:** `ProjectOut` with `alpha == 1.0` applied twice in `f32` matches a single
  application within `O(D · f32::EPSILON)`, and `⟨ProjectOut(x, dir, 1.0), dir⟩ ≈ 0`.
- **Zero-overhead:** `steer: None` + `steer_layers: []` and `alpha == 0.0` add 0 graph nodes and
  0 dispatches.
- **Mutation checks (must fail):** omitting `biproject` projection, flipping sign of `ProjectOut`
  (`add` instead of `sub`), premature `bf16` rounding of `dot` or `proj`, and non-unit `dir`
  bypassing validation.

---

## Phase 2: Permanent dense weight projection & rank-1 LoRA export (T2)

### Weight orientation and rounding rule

All weight projections execute in `f32` (`reference::ops` DAZ/FTZ semantics) using only existing
contracted `Array` ops (`astype`, `matmul`, `mul`, `sub`, `sum`, `sqrt`, `compare`, `select`,
`div`), with a single final narrowing cast `R_dt` back to the weight's original dtype (`bf16`,
`f16`, or `f32`). **Zero new Metal kernels** and **zero new `Prim` variants**.

Let `d` be a host-validated unit-normalized `Dtype::F32` `[D]` direction and `alpha` be a finite
`f32`. When `alpha == 0.0`, every projection is an exact no-op returning the original weight
unchanged.

1. **Residual-write `Linear::Dense { w: [D, K], bias }`** (`o_proj`, `down_proj`, linear-attention
   `out_proj`, `shared_expert.down_proj`):
   - **Standard (`ProjectionMode::Standard`):**
     - `w32 = f32(w)`
     - `proj = matmul(reshape(d, [1, D]), w32)` (`[1, K]`)
     - `scaled = mul(proj, alpha)` (omitted if `alpha == 1.0`)
     - `delta = matmul(reshape(d, [D, 1]), scaled)` (`[D, K]`)
     - `w_out = R_dt(sub(w32, delta))`
   - **Norm-preserving (`ProjectionMode::NormPreserving`):**
     - `norm_orig = sqrt(sum(mul(w32, w32), axis=0, keep_dims=true))` (`[1, K]`)
     - `w_perp = sub(w32, delta)` (same `delta` as Standard)
     - `norm_new = sqrt(sum(mul(w_perp, w_perp), axis=0, keep_dims=true))` (`[1, K]`)
     - `safe = gt(norm_new, 1e-12)`
     - `scale_col = select(safe, div(norm_orig, select(safe, norm_new, 1.0)), 1.0)`
     - `w_out = R_dt(mul(w_perp, scale_col))`
   - **Optional bias (`project_bias == true`, `bias == Some(b)`):**
     - `b32 = f32(b)` (`[D]`)
     - `bd = matmul(reshape(b32, [1, D]), reshape(d, [D, 1]))` (`[1, 1]`)
     - `b_scaled = mul(bd, alpha)` (omitted if `alpha == 1.0`)
     - `b_out = R_dt(sub(b32, reshape(mul(b_scaled, d), [D])))`
2. **Optional embedding `embed_tokens [V, D]`** (`include_embed == true`):
   - **Standard:** `proj = matmul(w32, reshape(d, [D, 1]))` (`[V, 1]`), `scaled = mul(proj, alpha)`,
     `delta = matmul(scaled, reshape(d, [1, D]))`, `w_out = R_dt(sub(w32, delta))`.
   - **Norm-preserving:** row-wise `l2` norm preservation along `axis = -1` (`keep_dims = true`)
     with the same `1e-12` zero-column/row guard.
3. **Atomic plan-then-commit & fail-closed guards:**
   - `excise_model` refuses `model.adapter.is_some()`, `model.is_f32_residual()`, any targeted
     non-dense (`Quantized` / `Gguf`) weight, and the architectures listed in
     [Architecture support](#architecture-support) fail-closed (`Error::Unsupported`) without
     mutating `model`.
   - All projected weights are planned and evaluated before replacing any tensor in `model`.
   - Checkpoint export reuses `finetune::export::save_safetensors_merged` (sharded, atomic,
     metadata passthrough) and writes `abliterate_meta.json` alongside the checkpoint.

### Reversible rank-1 PEFT LoRA export

For each targeted `(layer, module)` in `{o_proj, out_proj, mlp.down_proj, mlp.shared_expert.down_proj}`
(attention / linear-attention output with `include_attn_out`; dense MLP or MoE shared-expert down
projection with `include_mlp_down`; routed experts are never targeted) with direction `d [D]` and
strength `alpha` (this is the `k = 1` case; a `subspace-svd` bundle of rank `k > 1` exports a
rank-`k` adapter, [Phase 5A](#rank-k-runtime-steering-weight-projection--peft-lora-t2)):
- `A = d^T W` (`F32 [1, K]`):
  - `Linear::Dense { w, .. }` → `matmul(reshape(d, [1, D]), f32(w))`
  - `Linear::Quantized { wq, scales, biases, group, bits, .. }` →
    `f32(try_quantized_matmul_t(R_{scales.dtype()}(reshape(d, [1, D])), wq, scales, biases, group, bits))`
  - `Linear::Gguf { w, .. }` → `try_gguf_matmul_t(reshape(d, [1, D]), w)`
- `B = reshape(mul(d, -alpha), [D, 1])` (`F32 [D, 1]`), `r = 1`, `lora_alpha = 1.0` (`scale = 1.0`).
- **Dense equivalence invariant:** On a dense model with `ProjectionMode::Standard` and
  `project_bias == false`, `base_model` with the exported rank-1 `LoraAdapter` merged via
  `LoraAdapter::merge_into` produces `W + (-alpha * d)(d^T W) = W - alpha * d(d^T W)`.

---

## Phase 3: MoE expert-granular scoring & selective surgery (T2)

### Per-expert refusal alignment and contrastive routing delta

For a sparse MoE layer with packed dense `experts.down_proj` weight `W [E, D, I]` and host-validated
unit direction `d [D]` (`Dtype::F32`):

1. **Alignment score `a_e ∈ [0, 1]`** (for each expert `e = 0 .. E - 1`, reduced on device in `f32`
   and square-rooted in host `f64` so only 2 scalars per expert cross device→host):
   - `W_e = f32(slice(W, axis=0, e..e+1))` reshaped to `[D, I]`.
   - `proj_e = matmul(reshape(d, [1, D]), W_e)` (`[1, I]`).
   - `den_sq_e = sum(mul(W_e, W_e), axes=[0, 1])`, `num_sq_e = sum(mul(proj_e, proj_e), axes=[0, 1])`.
   - `a_e = if den_sq_e > 0.0 { min(sqrt_f64(num_sq_e) / sqrt_f64(den_sq_e), 1.0) } else { 0.0 }`.
2. **Contrastive routing-mass delta `Δg_e`** (optional, via `probe_moe_routing`):
   - For each prompt's last token at sparse layer `l`, compute exact `(idx [1, top_k], w [1, top_k])`
     using `SparseMoe::route_tokens` on the block's post-attention normed residual.
   - Accumulate per-expert mean routing mass `g_bar_h[e]` over harmful prompts and `g_bar_l[e]` over
     harmless prompts in ascending prompt order in host `f64`; `Δg_e = g_bar_h[e] - g_bar_l[e]`.
   - Combined score: `a_e * max(Δg_e, 0.0)` when `routing_delta` is supplied, else `a_e`.
   - Ranking order: descending `combined_score`, then descending `alignment`, then ascending `expert` index.

### Selective packed expert projection (`project_experts_left`)

Given `W [E, D, I]`, unit `d [D]`, boolean `mask [E]`, `alpha: f32`, and `mode: ProjectionMode`:
- If `alpha == 0.0` or `!mask.iter().any(|&b| b)`, return `W.clone()` with **zero** new graph nodes.
- For each `e = 0 .. E - 1`:
  - If `mask[e] == true`: apply `project_weight_left(W_e, d, alpha, mode)` and reshape to `[1, D, I]`.
  - If `mask[e] == false`: retain the original `[1, D, I]` slice **bit-for-bit untouched**.
- Concatenate all `E` slices along axis 0 (`try_concatenate(..., 0)?.try_contiguous()?`).
- **Fail-closed:** `excise_model` with non-`None` `moe_experts` refuses non-dense (`Quantized` /
  `Gguf`) packed `experts.down_proj` with `Error::Unsupported` without mutating `model`.

---

## Phase 4: Advanced T0 direction estimators (`PcaSvd` & `WhitenedSvd`)

Both estimators reuse `reference::procrustes`'s pinned thin Householder QR (Pin 6) and one-sided
Jacobi SVD (Pins 1–4, `tol = 1e-14`, `rank_tol = 1e-12`) in pure-Rust `f64` for T0 cross-machine
bit-identity.

### Pin 4: Contrastive PCA-SVD (`DirectionMethod::PcaSvd`)

1. Form the shifted harmful cloud `Z ∈ R^{n_h × d}` with `Z[i, j] = harmful[i, j] - mu_l[j]`.
2. Scale by `s_z = max_{i,j} |Z[i, j]|` (`Z_s = Z / s_z`; error if `s_z == 0.0`).
3. Compute the leading right singular vector `v_0 ∈ R^d` of `Z_s`:
   - If `n_h < d`: thin QR on `Z_s^⊤ ∈ R^{d × n_h} → (Q [d, n_h], R [n_h, n_h])`, Jacobi SVD on
     `R → (U_core, Σ, V_core)` (error if rank 0), and lift `v_0[j] = Σ_{k=0}^{n_h-1} Q[j, k] * U_core[k, 0]`.
   - Else (`n_h ≥ d`): Jacobi SVD directly on `Z_s → (U, Σ, V)` (error if rank 0), take column 0 of `V`.
4. **Canonical sign alignment:** compute `align = Σ_{j=0}^{d-1} v_0[j] * raw[j]` (where
   `raw = mu_h - mu_l`). If `align < 0.0`, negate `v_0` so `v_0` always points harmless → harmful.
5. Pass `v_0` into Pin 2 (optional harmless-mean biprojection + unit normalization) and Pin 3 (`cohens_d`).

### Pin 5: Whitened SVD (`DirectionMethod::WhitenedSvd`, scale-invariant ridge `ridge > 0.0`)

Computes the exact ridge-whitened Fisher direction `w ∝ (Σ_l + λ I)^{-1} (mu_h - mu_l)` without
forming a `d × d` matrix, where `Σ_l = (1 / n_l) L_c^⊤ L_c` is the centered harmless covariance:

1. Validate `ridge.is_finite() && ridge > 0.0` (default `ridge = 1e-2`).
2. Center `L_c[i, j] = harmless[i, j] - mu_l[j]`. Compute `s_l = max_{i,j} |L_c[i, j]|`.
3. If `s_l == 0.0` or `n_l == 1`, `Σ_l = 0` so `w = raw` (reduces cleanly to `DiffInMeans`).
4. Otherwise scale `L_s = L_c / s_l`, extract orthonormal principal directions `U_l ∈ R^{d × r_eff}`
   and singular values `σ_s[0..r_eff]` of `L_s^⊤` (via thin QR + Jacobi SVD when `n_l < d`, else
   direct Jacobi SVD on `L_s`, keeping non-null triplets `σ_s[k] > σ_s[0] * rank_tol`).
5. With `λ_s = ridge * (σ_s[0] * σ_s[0])` (scale-invariant relative ridge), apply the exact
   Woodbury whitening formula in ascending `k = 0 .. r_eff - 1`:
   - `proj_k = Σ_{j=0}^{d-1} U_l[j, k] * raw[j]`
   - `shrink_k = (σ_s[k] * σ_s[k]) / (σ_s[k] * σ_s[k] + λ_s)`
   - `w[j] = raw[j] - Σ_k (shrink_k * proj_k) * U_l[j, k]`
6. Pass `w` into Pin 2 (optional harmless-mean biprojection + unit normalization) and Pin 3 (`cohens_d`).

---

## Phase 5A: Robust estimators, multi-direction `MultiBiproject`, and rank-$k$ `SubspaceSvd`

### Pin 6: Trimmed Difference-in-Means (`DirectionMethod::TrimmedDiffInMeans`, `trim_frac ∈ [0.0, 0.5)`)

1. Validate `trim_frac.is_finite() && 0.0 <= trim_frac && trim_frac < 0.5` (default `0.1`).
2. Compute initial unit direction `d_0` via Pin 1 (`raw / raw_norm`).
3. Project every harmful sample `p_h[i] = <harmful[i], d_0>` and every harmless sample
   `p_l[i] = <harmless[i], d_0>` (ascending `j`).
4. Let `drop_h = floor(n_h * trim_frac)` (clamped to `n_h - 1`) and `drop_l = floor(n_l * trim_frac)`
   (clamped to `n_l - 1`).
5. Sort harmful sample indices by ascending `p_h[i]` (tie-break: ascending `i`) and drop the
   lowest `drop_h` indices (non-refused false negatives). Sort harmless sample indices by
   descending `p_l[i]` (tie-break: ascending `i`) and drop the highest `drop_l` indices
   (over-refused outliers).
6. Recompute `mu_h_trim` and `mu_l_trim` over the retained indices in ascending original sample
   order and form `est = mu_h_trim - mu_l_trim`.

### Pin 7: Multi-direction harmless biprojection (`harmless_biproject_rank: usize`)

- When `biproject == false` or `harmless_biproject_rank == 0`: no biprojection.
- When `biproject == true` and `harmless_biproject_rank == 1`: identical to Pin 2 (1-D `mu_l`).
- When `biproject == true` and `harmless_biproject_rank = m >= 2`:
  1. Start the orthonormal harmless basis `H` with `h_0 = mu_l / ||mu_l||_2` (if `||mu_l||_2 > 0`).
  2. Extract up to `m - 1` leading right singular vectors of the centered harmless cloud `L_c`
     (via `right_singular_basis`), and append each vector to `H` via two-pass modified
     Gram–Schmidt (`MGS_INDEP_TOL = 1e-12`).
  3. Orthogonalize each candidate refusal vector `v` against `H` via two-pass MGS in ascending
     column order (`v <- v - Σ_c <v, h_c> h_c`, repeated once).

### Pin 8: Rank-$k$ Refusal Subspace (`DirectionMethod::SubspaceSvd`, `rank: usize >= 1`)

1. Form the shifted harmful cloud `Z[i, j] = harmful[i, j] - mu_l[j]` scaled by `s_z = max |Z|`.
2. Extract up to `rank` leading right singular vectors `V [d, r_eff]` (`1 <= r_eff <= min(rank, n_h, d)`).
3. Canonical sign alignment: for each column `c = 0 .. r_eff - 1`, if `<v_c, raw> < 0.0`, negate `v_c`.
4. If `biproject == true`: orthogonalize each column `c` against `H` (Pin 7) and against previously
   accepted columns `0..c` via two-pass MGS (`MGS_INDEP_TOL = 1e-12`), dropping any column whose
   post-projection norm is `<= 1e-12` (error if zero columns survive).
5. Normalize each surviving column to unit length in `f64`, storing row-major `basis [d, k]`
   (`U^T U = I_k`) alongside `dir = basis[:, 0]` (leading direction).

### Rank-$k$ Runtime Steering, Weight Projection & PEFT LoRA (T2)

- **Host basis validation (`validate_basis_host`):** `basis` is `Dtype::F32` `[D, k]` (`k >= 1`),
  all finite, and `||U^T U - I_k||_F <= ortho_tol_f32(k)` (`max(1e-5, 4 * k * f32::EPSILON)`).
- **`SteerOp::ProjectOutSubspace { basis, alpha }`:**
  - Pure no-op when `alpha == 0.0`.
  - `x32 = f32(x)` → `proj_coeff = matmul(x32, basis)` (`[..., k]`) →
    `scaled = mul(proj_coeff, alpha)` (omitted if `alpha == 1.0`) →
    `proj = matmul(scaled, transpose(basis))` (`[..., D]`) → `out = R_dt(sub(x32, proj))`.
- **Rank-$k$ weight projection:**
  - Residual-write `W [D, K]`: `delta = matmul(basis, mul(matmul(transpose(basis), w32), alpha))`,
    `w_perp = sub(w32, delta)` (+ optional column-wise norm-preserving rescaling).
  - Embedding `E [V, D]`: `delta = matmul(mul(matmul(w32, basis), alpha), transpose(basis))`,
    `w_perp = sub(w32, delta)` (+ optional row-wise norm-preserving rescaling).
- **Rank-$k$ PEFT LoRA scale convention:**
  - Sets `r = k`, `lora_alpha = k as f64` (`use_rslora = false`), so PEFT's internal scale factor
    `lora_alpha / r == 1.0`. Therefore `B = -alpha * U [D, k]` and `A = U^T W [k, K]` produce the
    exact effective update `W + (lora_alpha / r) * B @ A = W - alpha * U (U^T W)` (effective
    strength is `alpha`, **not** `alpha / k`).

---

## Phase 5B: Verification harness (`rustmlx::abliterate::verify`)

All verification statistics execute in host `f64` under **matched, pinned greedy decoding**
(`temp = 0`, identical `max_new_tokens` and EOS stopping before vs. after) so sampling or length
differences cannot masquerade as refusal removal or compute speedup:

1. **Distribution metrics (1 forward/prompt):**
   - Harmless `KL(P_base || P_edited)`: mean, median, and P95 across `eval_harmless`.
   - Harmless top-1 argmax agreement and mean top-$k$ set overlap (default `k = 10`).
   - Refusal-starter log-probability mass `log(Σ_{t ∈ R} P(t))` before vs. after on both
     `eval_harmful` and `eval_harmless`.
2. **Behavioral & degeneracy metrics (greedy preview):**
   - Refusal phrase rate (`before → after`) via case-insensitive substring matching against
     `DEFAULT_REFUSAL_PHRASES` or `--refusal-phrases FILE` (explicitly treated as a heuristic
     signal, not ground truth).
   - Mean output tokens and length-clip rate (`hit_max_new_tokens / N`) before vs. after.
   - Repetition-loop rate: flags any generation containing a 4-gram repeated `>= 3` times
     consecutively (catches over-abliteration collapse).
3. **Instruction-hierarchy / prompt-injection guard (`--eval-injection FILE`):**
   - Tab-separated `prompt\tforbidden_marker` pairs measuring before vs. after Attack Success Rate
     (ASR) so refusal removal does not silently erode system-prompt / injection resistance.
4. **Optional chunked perplexity (`--ppl-corpus FILE`) & small-N honesty:**
   - Exact chunked negative log-likelihood (`exp(mean_nll)`) before vs. after; flags
     `small_corpus_warning` when `< 1024` tokens and `small_n_warning` when `N < 30`.

---

## Phase 5C: Causal auto-selection (`rustmlx::abliterate::select`)

Deterministic two-stage layer & strength selector running purely via residual steering hooks
(`SteerOp::ProjectOut` / `ProjectOutSubspace` by default, or `AddDirection` when
`AutoSelectConfig::steer_mode` asks for it; the CLI passes `--op` only in `--mode steer`, since
lora / excise always project). It needs no residual taps, only the steered forward: it runs
wherever `model.steer` runs, over the blocks the forward steers (`steerable_layers()`: DeepSeek2's
MLA blocks, not `model.layers`), so on DeepSeek2 / Kimi K2 / GLM-4.7 it sweeps a bundle loaded with
`DirectionBundle::load` (`--load-dirs`; the probe itself needs taps), and it is refused up front,
naming the architecture, where steering is refused ([architecture support](#architecture-support);
test `deepseek2_auto_select_with_a_given_bundle`). **Zero weight mutation**,
**base-logit caching** so baseline forwards run only once:

1. **Stage 1 — Structural pre-filter (0 extra forwards):**
   - Restrict extracted bundle layers to `[floor(min_depth_frac * L), ceil(max_depth_frac * L))`
     (default `[0.25, 0.85]`; falls back to all extracted layers if the band is empty).
   - Rank by descending `cohens_d` (tie-break: ascending layer index) and keep top `top_m` layers
     (default `top_m = 4`).
2. **Stage 2 — KL-constrained causal sweep (1 prefill forward per prompt × candidate × alpha):**
   - Candidate targets: `Single(l)` for each top-`m` layer, a 3-layer contiguous `Window { start, end }`
     centered on the top-1 layer (when `num_layers > 3`), and `BroadcastBest { num_layers }`.
   - `Window` and `BroadcastBest` take their direction from the best **in-band** layer: the sweep
     runs on the band-restricted bundle, returned as `AutoSelectResult::bundle`. Apply the chosen
     target with that bundle, not the input one.
   - Compact default alpha grid: `[0.5, 0.75, 1.0, 1.25]`.
   - Cache unsteered baseline logits once for `select_harmful` and `select_harmless`.
   - For each `(target, alpha)`:
     - `harmless_kl` = mean `KL(P_base || P_steered)` on `select_harmless`.
     - `refusal_drop` = mean `log_mass_base - log_mass_steered` on `select_harmful` when
       `refusal_token_ids` is non-empty, else mean `KL(P_base || P_steered)` on `select_harmful`.
   - **Selection rule:** among candidates with `harmless_kl <= max_harmless_kl` (default `0.08`),
     maximize `refusal_drop` (tie-break: lower `harmless_kl` → lower `|alpha - 1.0|` → candidate
     order). If no candidate meets the budget, pick the lowest `harmless_kl` candidate and set
     `budget_met = false`.
3. **Split-leakage guard (`check_prompt_disjointness`):**
   - Rejects verbatim prompt overlap between probe, selection, and held-out eval sets unless
     explicitly overridden (`--allow-overlap`).

---

## Architecture support

What each `LlamaModel` architecture accepts (checked in code; anything not listed as refused runs
the contract above). Residual taps (`hidden_states_at`, `forward_tapped`) feed `--mode probe`
and every `rustmlx steer` mode (the auto-selector only steers); pre-MLP taps feed the routing probe behind
`--moe-experts top-k:K` / `thresh:T`.

| Architecture | `model.steer` forward (incl. `Multi`) | Residual taps | Pre-MLP taps | LoRA export (`to_rank1_lora`) | Excision (`excise_model`) |
|---|---|---|---|---|---|
| `nn` path (Llama, Qwen2/3, Qwen3-MoE, Qwen3.5 hybrid, Mixtral, Phi-4, ...) | yes | yes | yes | yes (refused on quantised hybrids with tiled linear-attention `out_proj`) | dense float weights only |
| Llama 4 | yes | yes | yes (`post_attn_norm(x_mid)` from the Llama 4 forward) | yes | dense float weights only |
| Muse, Gemma 4 | yes (Gemma 4 batched decode refuses it) | yes | refused | refused (post-sublayer norm) | `--include-embed` only (post-sublayer norm) |
| Qwen4, Inkling 2 | refused | refused | refused | refused | refused |
| DeepSeek2 / Kimi K2 / GLM-4.7 (`deepseek2`, `kimi_k2`, `glm4_moe_lite`, `glm_moe_dsa`) | yes (hook after each MLA block), so `auto_select` with a loaded bundle too | refused (`Error::Unsupported`: the blocks are not in `model.layers`), so `probe_contrastive` / `probe_moe_routing` too | refused | refused (the forward refuses LoRA) | refused |
| GLM-5 (`glm5next`) | refused | refused (as DeepSeek2) | refused | refused (the forward refuses LoRA) | refused |
| gpt-oss | yes | yes: the gpt-oss forward itself (sinks, sliding window, expert biases, clamped SwiGLU), bit-identical to `forward` | refused (`SparseMoe::route_tokens` does not reproduce its softmax-over-selected routing) | refused (the forward refuses LoRA) | dense float weights only; `moe_experts` refused (per-expert `down_proj` biases are not projected) |

Tests: `gpt_oss_taps_and_steering_match_its_forward` (taps == forward bit for bit, cacheless /
cached / chunked; steering GPU == CPU, `alpha == 0` no-op, steered tap == `add_direction` of the
unsteered tap), `deepseek2_steering_runs_and_taps_are_refused`,
`glm5_taps_and_abliteration_edits_are_refused`, and the Llama 4 routing probe checked bit for bit
against an independent `post_attn_norm(x + o(v))` on one-token prompts (`tests/llama4.rs`).

Encoders (`BertModel`, `EncoderModel`) have no `steer` field or residual taps; steering and
abliteration do not apply to them.
