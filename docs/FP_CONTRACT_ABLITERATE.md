# Refusal-direction extraction & directional steering contract (`reference::abliterate` ↔ `rustmlx::abliterate` / `steer`)

Part of [FP_CONTRACT.md](FP_CONTRACT.md) and an extension of [FP_CONTRACT_STEER.md](FP_CONTRACT_STEER.md).
Clean-room specification derived from published literature (Arditi et al., 2024, *"Refusal in
Language Models Is Mediated by a Single Direction"*; norm-preserving biprojection notes).

Two normative parts in Phase 1:

1. **Host `f64` direction extraction (`reference::abliterate`)** in pure-Rust IEEE-754 `f64` with
   pinned ascending index order (**T0 cross-machine bit-identity**).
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
  via `ResidualSteer::multi(hooks: Vec<ResidualSteer>)` (wrapping `SteerOp::Multi(hooks)`),
  automatically supporting every `LlamaModel` family (`nn`, `gemma4`, `llama4`, `muse`, hybrid) and
  preserving all existing `model.steer.is_some()` guards (`batch_decode`, `finetune`, `imatrix`,
  `qwen4`, `inkling2`) with zero model-struct changes.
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

## Non-normative notes (Phases 2–4 preview)

- **Phase 2 (Permanent dense weight projection & rank-1 LoRA):**
  - Residual-write `Linear::Dense { w: [D_model, D_in], bias }` uses **left-projection**
    `W' = W - alpha * d (d^T W)` (and `b' = b - alpha * (d^T b) d`), which is identically a rank-1
    LoRA with `B = -alpha * d` and `A = d^T W`.
  - `embed_tokens [V, D_model]` uses **right-projection** `E' = E - alpha * (E d) d^T`.
  - Norm-preserving projection rescales each column `w_j` of `W` back to `‖w_j‖_2` after orthogonalization.
- **Phase 3 (MoE expert-granular surgery & Qwen4):**
  - Selective projection of `experts.down_proj[e]` gated by contrastive routing-mass delta and
    refusal alignment; multi-stream tapping for Qwen4 hyper-connections.
- **Phase 4 (Advanced estimators):**
  - `PcaSvd` and `WhitenedSvd` reusing `reference::procrustes` thin Householder QR + one-sided Jacobi SVD.
