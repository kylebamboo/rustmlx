# Residual-stream steering & Procrustes contract (`reference::procrustes` ↔ `rustmlx::steer`)

Part of [FP_CONTRACT.md](FP_CONTRACT.md) (inheriting `reference::ops`, dtype conversions, matmul
dispatch, fusion invariance, and [FP_CONTRACT_LINEAR_ATTENTION.md](FP_CONTRACT_LINEAR_ATTENTION.md));
design plan: [PLAN_STEER.md](PLAN_STEER.md).

Two parts: (1) offline **host `f64` Procrustes fit (`reference::procrustes`)** in pure-Rust IEEE-754
`f64` with pinned index order (**T0 across machines**, [FP_CONTRACT.md](FP_CONTRACT.md#tiers)); (2) **runtime inference
(`rustmlx::steer`)** using only existing contracted `Array` ops (`astype`, `sub`, `add`, `mul`,
`matmul`, `try_slice`, `try_write_slice` / `try_concatenate`) with **zero new Metal kernels** and
**zero new `Prim` variants** (**T2 GPU == CPU** and autodiff by construction).

Notation: `R_dt(x)` = single `astype(dt)` narrowing cast (RNE, canonical NaN; identity if `dt == F32`).
`f32(x)` = `astype(F32)` (exact widen for `f16`/`bf16`). Host `f64` Procrustes fitting uses only
plain IEEE-754 RNE `+ − · /` (no FMA, no libm transcendentals) plus `reference::ops::sqrt_f64`;
`random_orthogonal` additionally uses `reference::random::{DOMAIN_BITS, key_from_seed, philox4x32}`
and the owned T0 helpers `reference::rope::{PI, ln_f64, sin_cos_f64}`.

---

## Host f64 Procrustes numerical contract

> **Normative conformance.** Every rule, formula, loop order, tie-break, and threshold below is
> normative.
> **Any deviation (different pair order, different rotation formula, different null threshold, etc.) is a contract violation even if the final orthogonality residual still looks small.**

### Arithmetic, layout, and preprocessing

- **Owned `f64` math.** Pure-Rust `f64` `+ − · /` (no FMA) + `reference::ops::sqrt_f64(a)`
  (`f64::sqrt` in `crates/reference/src/ops.rs`, keeping `reference_math_goes_through_ops` intact);
  `random_orthogonal` also uses owned T0 `reference::rope::{PI, ln_f64, sin_cos_f64}`.
- **Input validation.** Row-major `X ∈ R^{N × D_in}`, `Y ∈ R^{N × D_out}`: `N, D_in, D_out ≥ 1`,
  exact lengths, all finite; if `centered && scale != ScaleMode::None`, `N ≥ 2`; if `rank == Some(r)`,
  `1 ≤ r ≤ min(D_in, D_out)`; finite `tol > 0.0`, finite `0.0 < rank_tol < 1.0`,
  `max_sweeps: Option<usize>` rejecting `Some(0)` (`None` resolves to `default_max_sweeps(n)`).
  `ProcrustesFit` stores the exact `config: ProcrustesConfig` used to produce the fit.
- **Transpose convention (`[D_out, D_in]`, matching `Linear`).** Minimizing `‖X_c R^⊤ − Y_c‖_F^2`
  forms `M = Y_c^⊤ X_c = U Σ V^⊤`, sets `R = U V^⊤`, and applies `x @ R^⊤` at runtime.
- **Centering, max-abs rescaling & norms.** If `centered`:
  `mu_x[j] = (Σ_{i=0}^{N-1} X[i, j]) / (N as f64)` (ascending `i` from `+0.0`),
  `X_c[i, j] = X[i, j] − mu_x[j]` (likewise `mu_y`, `Y_c`); else `mu_x = mu_y = None`. Verify all
  entries of `mu_x`, `mu_y`, `X_c`, `Y_c` are finite. Compute `sx = max_{i,j} |X_c[i, j]|` and
  `sy = max_{i,j} |Y_c[i, j]|` (ascending row-major scan from `0.0`); if `scale != ScaleMode::None`
  and `sx == 0.0`, return an error. Form scale-normalized matrices `X_c,s[k] = X_c[k] / sx` (when
  `sx > 0.0`, else `0.0`) and `Y_c,s[k] = Y_c[k] / sy` (when `sy > 0.0`, else `0.0`), strictly
  bounded in `[-1.0, 1.0]` to prevent overflow and underflow in QR, `M`, and Jacobi SVD. Compute
  `nx2_s = Σ_k X_c,s[k] * X_c,s[k]` and `ny2_s = Σ_k Y_c,s[k] * Y_c,s[k]` (row-major ascending
  from `+0.0`), so `‖X_c‖_F = sx * sqrt_f64(nx2_s)` and `‖Y_c‖_F = sy * sqrt_f64(ny2_s)`.
- **Solver path (executed on `(X_c,s, Y_c,s)`):**
  - **QR-reduced factored** (`N < min(D_in, D_out)` or `rank.is_some()`): thin QR (Pin 6) on
    `X_c,s^⊤ = Q_x R_x` (`r_x = min(D_in, N)`) and `Y_c,s^⊤ = Q_y R_y` (`r_y = min(D_out, N)`);
    `M_core[a, b] = Σ_{k=0}^{N-1} R_y[a, k] * R_x[b, k]` (ascending `k`); Jacobi SVD (Pins 1–4) on
    `M_core` → `(U_core, Σ_s, V_core)` of rank `r_eff`; lift `U = Q_y U_core`, `V = Q_x V_core`
    (ascending inner sums).
  - **Direct dense** (`N ≥ min(D_in, D_out)` and `rank.is_none()`):
    `M[a, b] = Σ_{i=0}^{N-1} Y_c,s[i, a] * X_c,s[i, b]` (ascending `i`); Jacobi SVD (Pins 1–4) on
    `M` → `(U, Σ_s, V)` of width `k = min(D_out, D_in)`; `R = U V^⊤` (ascending `j = 0 .. k−1`).
- **Singular-value rescaling & output finiteness.** Rescale `singular_values[j] = Σ_s[j] * (sx * sy)`;
  return an error if `sx * sy` or any rescaled singular value is non-finite. Before returning
  `Ok(fit)`, verify `ortho_err_u`, `ortho_err_v`, `scale` (`> 0.0`), `singular_values`, `mu_x`,
  `mu_y`, and `R`/`U`/`V` are all finite, and `!fit_rel_err.is_nan()`.

### Pin 1: Per-pair Demmel–Veselić convergence & skip test

- Cyclic upper-triangular pair order: outer `p = 0 .. n − 2`, inner `q = p + 1 .. n − 1` (ascending).
- Skip pair `(p, q)` when `α == 0.0`, `β == 0.0`, or
  `|γ| <= (tol * sqrt_f64(α)) * sqrt_f64(β)`
  computing `sqrt_f64(α)` and `sqrt_f64(β)` separately and multiplying left-to-right (never
  `sqrt_f64(α * β)`) to avoid overflow/underflow. Default: **`tol = 1e-14`**.
- **Convergence:** when `n <= 1`, execute zero sweeps and return `sweeps = 0`, `converged = true`.
  Otherwise stop with `converged = true` after the first full cyclic sweep where **zero pairs
  rotate**. Hard sweep cap `max_sweeps: Option<usize>`, defaulting (`None`) to
  **`default_max_sweeps(n) = max(60, 2 * n)`** (saturating multiplication; if reached with any
  rotation in the last sweep, `converged = false`). Record `sweeps` and `converged` in `ProcrustesFit`.

### Pin 2: Stable Rutishauser rotation + overflow guard

- Initialize `W ∈ R^{m × n} ← M`, `V ∈ R^{n × n} ← I_n`.
- Accumulate in ascending row order `i = 0 .. m − 1` from `+0.0` (plain IEEE `f64`, no FMA):
  `α = Σ_i W[i, p] * W[i, p]`, `β = Σ_i W[i, q] * W[i, q]`, `γ = Σ_i W[i, p] * W[i, q]`.
- When not skipped by Pin 1, compute (one `f64` rounding per op):
  ```text
  ζ = (β - α) / (2.0 * γ)
  t = if !ζ.is_finite() { γ / (β - α) }
      else if |ζ| > 1e150 { 0.5 / ζ }
      else { sign(ζ) / (|ζ| + sqrt_f64(1.0 + ζ * ζ)) }
  if t == 0.0 { continue }   // do NOT mark rotated = true
  c = 1.0 / sqrt_f64(1.0 + t * t)
  s = c * t
  ```
  with `sign(z) = -1.0` if `z < 0.0` else `+1.0` (**`sign(0.0) = +1.0`**), keeping `|t| ≤ 1`
  (`|θ| ≤ π/4`), preventing `ζ * ζ` overflow above `1e150`, preserving subnormal rotations via
  `γ / (β - α)` when `ζ` itself overflows to `±∞`, and skipping `t == 0.0` before setting
  `rotated = true` so true sub-underflow rotations cannot stall convergence.
- Apply `J = [[c, s], [-s, c]]` to columns `(p, q)` of `W` (ascending `i = 0 .. m − 1`) and `V`
  (ascending `i = 0 .. n − 1`), preserving `W V^⊤ = M`:
  `wp' = (c * wp) - (s * wq)`, `wq' = (s * wp) + (c * wq)` (and identically `vp'`, `vq'`; separate
  product roundings, no FMA).
- Post-sweep: `σ_j = sqrt_f64(Σ_{i=0}^{m-1} W[i, j] * W[i, j])` (ascending `i`); for non-null
  columns (Pin 4), normalize `U[i, j] = W[i, j] / σ_j`.

### Pin 3: Tall-or-square precondition (`m ≥ n`)

One-sided column Jacobi requires `m ≥ n`. Whenever `m < n` (`D_out < D_in` on the direct path or
`r_y < r_x` on the QR path), form `M^⊤ ∈ R^{n × m}`, run pinned Jacobi SVD (Pins 1, 2, 4) on `M^⊤`
to obtain `(U', Σ, V')`, and swap `(U, V) ← (V', U')` so `M = U Σ V^⊤`.

### Pin 4: Centered rank deficiency, deterministic null handling & `det = +1`

- Centering enforces `Σ_i (x_i − μ_x) = 0`, so `rank(X_c) ≤ min(N − 1, D_in)` and at least one
  singular value is numerical zero whenever `N ≤ D_in` (likewise `Y_c`).
- **Sorting & tie-breaking:** sort `(σ_j, u_j, v_j)` by descending `σ_j`, breaking ties by
  ascending original column index `j` (stable sort).
- **Null threshold:** with `σ_max = σ_0`, column `j` is **null** iff `σ_max == 0.0` or
  `σ_j ≤ σ_max * rank_tol`, with `0.0 < rank_tol < 1.0`. Default: **`rank_tol = 1e-12`**.
- **Factored subspace path:** drop all null triplets so roundoff is never normalized into a random
  unit vector; keep `r_eff = min(non_null_count, rank.unwrap_or(non_null_count))` (error if `0`).
- **Square full-rank dense path (`D_in == D_out = D`):** keep the `non_null` non-null columns
  `u_0..u_{non_null-1}` and complete `j = non_null .. D − 1` via **two-pass modified Gram–Schmidt
  (MGS)** against standard basis vectors `e_0, e_1, ..., e_{D-1}` in ascending `b`, using a fixed
  independence threshold **`MGS_INDEP_TOL = 1e-12`** (independent of `rank_tol`):
  1. `w = e_b`; for `c = 0 .. j − 1` ascending, `dot = Σ_i U[i, c] * w[i]` (ascending `i`),
     `w[i] = w[i] - dot * U[i, c]`.
  2. `norm = sqrt_f64(Σ_i w[i] * w[i])`; if `norm ≤ 1e-12`, try `e_{b+1}`.
  3. Re-orthogonalize `w` once more against `c = 0 .. j − 1` (same ascending order), recompute
     `norm = sqrt_f64(Σ_i w[i] * w[i])`; if `!(norm.is_finite() && norm > 1e-12)`, try `e_{b+1}`;
     otherwise set `U[i, j] = w[i] / norm`.
  4. If fewer than `D` columns are filled after exhausting `e_0 .. e_{D-1}`, return an error.
  - **Proper rotation (`det_sign(R) = +1`):** applies **only** when `D_in == D_out`, full-rank
    dense, and `proper_rotation == true`. After MGS completion, compute `det_sign(R) ∈ {+1.0, -1.0, 0.0}`
    in `f64` via Gaussian elimination with partial pivoting (ascending row tie-break; returns `0.0`
    if any element or pivot is non-finite or zero). If `det_sign(R) < 0.0`, negate the **last
    column** of `U` (`U[i, D − 1] = -U[i, D − 1]`), recompute `R = U V^⊤`, and record
    `flipped_last = true` (negating `σ_{s,D-1}` in `ScaleMode::LeastSquares` only when
    `non_null == D`).
- **Rectangular full-rank dense path (`D_in ≠ D_out`):** complete any null columns in the taller
  factor (`U` if `D_out > D_in`, `V` if `D_in > D_out`, after Pin 3's swap) using the same MGS
  procedure (`MGS_INDEP_TOL = 1e-12`, pass-2 norm check, error if incomplete); `proper_rotation`
  does not apply.

### Pin 5: Partial isometry vs. full orthogonal semantics

- **Full-rank dense:** `R` is orthogonal (`R^⊤ R = R R^⊤ = I_D`) when square, column-orthonormal
  (`R^⊤ R = I_{D_in}`) when `D_out > D_in`, or row-orthonormal (`R R^⊤ = I_{D_out}`) when
  `D_out < D_in`. Audit fields in `ProcrustesFit`:
  - Square (`D_out == D_in`): `ortho_err_u = ‖R^⊤ R − I_D‖_F`, `ortho_err_v = ‖R R^⊤ − I_D‖_F`.
  - Tall (`D_out > D_in`): both `ortho_err_u` and `ortho_err_v` store `‖R^⊤ R − I_{D_in}‖_F`.
  - Wide (`D_out < D_in`): both `ortho_err_u` and `ortho_err_v` store `‖R R^⊤ − I_{D_out}‖_F`.
- **Factored subspace:** `R_sub = U V^⊤` is a rank-`r_eff` **partial isometry** (`U^⊤ U = I_{r_eff}`,
  `V^⊤ V = I_{r_eff}`, **not** `R_sub^⊤ R_sub = I_{D_in}`): it rotates `x_∥ ∈ span(V)` isometrically
  into `span(U)` and projects out `x_⊥`. Audited separately by `ortho_err_u = ‖U^⊤ U − I_{r_eff}‖_F`
  and `ortho_err_v = ‖V^⊤ V − I_{r_eff}‖_F`; drivers report held-out captured variance to make
  projection shrinkage observable.

### Pin 6: Householder QR T0 rules

Thin QR of `A ∈ R^{m × n}` (`X_c^⊤`, `Y_c^⊤`, `random_orthogonal`) into `Q ∈ R^{m × r}`,
`R ∈ R^{r × n}` (`r = min(m, n)`):
- For `k = 0 .. r − 1` (ascending), on `a = A[k..m, k]` (`len = m − k`):
  1. `norm = sqrt_f64(Σ_{i=0}^{len-1} a[i] * a[i])` (ascending `i` from `+0.0`).
  2. If `norm == 0.0`, set `τ_k = 0.0` (identity reflector; no update).
  3. **Reflector sign (`sign(0.0) = +1.0`):** `sgn = -1.0` if `a[0] < 0.0` else `+1.0`;
     `v0 = a[0] + sgn * norm`; `v[0] = 1.0`, `v[i] = a[i] / v0` (`i = 1..len−1`);
     `τ_k = 2.0 / (1.0 + Σ_{i=1}^{len-1} v[i] * v[i])` (ascending `i`).
  4. Trailing columns `j = k .. n − 1` (ascending): `dot = Σ_i v[i] * A[k+i, j]` (ascending `i`),
     `sc = τ_k * dot`, `A[k+i, j] = A[k+i, j] - sc * v[i]` (ascending `i`).
- `R[i, j] = A[i, j]` (`i ≤ j`), `0.0` (`i > j`).
- **Thin `Q`:** start with the first `r` columns of `I_m`; for `k = r − 1` down to `0`, if
  `τ_k != 0.0`, for `j = k .. r − 1` (ascending), `dot = Σ_i v_k[i] * Q[k+i, j]` (ascending `i`),
  `Q[k+i, j] = Q[k+i, j] - (τ_k * dot) * v_k[i]` (ascending `i`).

### Scaling, `fit_rel_err`, single `f64 → f32` rounding, and random orthogonal control

- **`ScaleMode` (with positive-scale validation in `fit`):**
  - `None` → `1.0`.
  - `NormRatio` → `(sy * sqrt_f64(ny2_s)) / (sx * sqrt_f64(nx2_s))` (requires `sx > 0.0 && sy > 0.0`).
  - `LeastSquares` → on scaled singular values `σ_s`, sum ONLY `j = 0 .. active − 1` in ascending
    `j` where `active = min(non_null, σ_s.len())` (excluding null roundoff singular values; negating
    term `k − 1` iff `flipped_last && non_null == k`), then `scale = (sy / sx) * (tr_s / nx2_s)`
    (requires `sx > 0.0`).
  - `fit` validates `scale.is_finite() && scale > 0.0` and returns an error otherwise (e.g.
    `NormRatio` with zero `Y_c`, 1-D reflected `proper_rotation` + `LeastSquares`, or 2-D
    equal-singular-value zero trace).
- **`fit_rel_err`:** let `err_norm = ‖y_hat − Y‖_F` computed via max-abs-scaled Frobenius norm
  (`s_e = max_k |y_hat[k] − Y[k]|`; `0.0` if `s_e == 0.0`, else
  `s_e * sqrt_f64(Σ_k ((y_hat[k] − Y[k]) / s_e)^2)` in ascending row-major order), and
  `denom = sy * sqrt_f64(ny2_s)`. Then `fit_rel_err = 0.0` if `err_norm == 0.0`, `f64::INFINITY` if
  `err_norm > 0.0 && denom == 0.0`, else `err_norm / denom`.
- **Single `f64 → f32` rounding:** `R` or `(U, V)`, optional `mu_x`/`mu_y`, and `scale` undergo
  **one** IEEE RNE cast (`val as f32`) when constructing `ProcrustesMap`.
- **`random_orthogonal(rows, cols, seed)`:** let `(m, n, need_t) = (rows, cols, false)` when
  `rows ≥ cols`, else `(cols, rows, true)` (fill `cols × rows` row-major, then transpose at the
  end). With `total = rows * cols` and `key = reference::random::key_from_seed(seed)`, for
  `pair = 0 .. ceil(total / 2) − 1` ascending:
  1. `w = philox4x32([pair as u32, ((pair as u64) >> 32) as u32, 0, DOMAIN_BITS], key)`.
  2. `u1 = (((((w[0] as u64) << 32) | (w[1] as u64)) >> 12) as f64 + 0.5) * 2^-52` and
     `u2 = (((((w[2] as u64) << 32) | (w[3] as u64)) >> 12) as f64 + 0.5) * 2^-52`
     (`2^-52 = 1.0 / ((1u64 << 52) as f64)`).
  3. Using owned `reference::rope::{PI, ln_f64, sin_cos_f64}` and `reference::ops::sqrt_f64`:
     `neg2ln = -2.0 * ln_f64(u1)`, `rad = sqrt_f64(if neg2ln > 0.0 { neg2ln } else { 0.0 })`,
     `(s, c) = sin_cos_f64(2.0 * PI * u2)`; write `g[2 * pair] = rad * c` and (if
     `2 * pair + 1 < total`) `g[2 * pair + 1] = rad * s`.
  4. Run Pin 6 thin Householder QR on `g [m, n]` → `(Q, R)`, negate column `j` of `Q` whenever
     `R[j, j] < 0.0` (Mezzadri diagonal sign normalization), and return `Q^⊤` if `need_t` else `Q`.

---

## Runtime inference contract

### Parameter storage & plan-cache stability

`ProcrustesMap` stores persistent `Dtype::F32` `Array`s on the model's `Device`: dense `R [D_out, D_in]`
or factored `U [D_out, r]`, `V [D_in, r]`, optional `mu_x [D_in]` and `mu_y [D_out]`, and scalar
`scale: f32`. All parameter arrays are built **once** as model constants so structural plan-cache
keys remain stable across calls.

### Rounding rule and exact op trees

**Rounding rule:** **each intermediate op is rounded to `f32`; one final `astype` rounds to the activation dtype `dt`.**

Every op below is an existing contracted `Array` op (`reference::ops` DAZ/FTZ f32 semantics):

- **Dense `map(x)`** (`x` of dtype `dt`, `[..., D_in]`):
  `R_dt(add(mu_y, mul(s, matmul(sub(f32(x), mu_x), transpose(R)))))`
  (`x32 = f32(x)` → `xc = sub(x32, mu_x)` → `xr = matmul(xc, R^⊤)` with `R [D_out, D_in]` →
  `xs = mul(xr, scale)` → `yo = add(xs, mu_y)` → `y = R_dt(yo)`; `sub`/`add` omitted when
  `centered == false`, `mul` omitted when `scale == 1.0`, casts omitted when `dt == F32`).
- **Factored `map(x)`** (`x` of dtype `dt`, `[..., D_in]`):
  `R_dt(add(mu_y, mul(s, matmul(matmul(sub(f32(x), mu_x), V), transpose(U)))))`
  (`x32 = f32(x)` → `xc = sub(x32, mu_x)` → `z = matmul(xc, V)` `[..., r]` →
  `xr = matmul(z, U^⊤)` `[..., D_out]` → `xs = mul(xr, scale)` → `yo = add(xs, mu_y)` →
  `y = R_dt(yo)`; same omissions when uncentered, `scale == 1.0`, or `dt == F32`).
- **Blend injection `inject(x, target, alpha)`** (`alpha != 0.0`):
  `R_dt(add(f32(x), mul(sub(f32(target), f32(x)), alpha)))`
  (`diff = sub(f32(target), f32(x))` → `delta = mul(diff, alpha)` → `out32 = add(f32(x), delta)` →
  `out = R_dt(out32)`).

`SteerOp::Transform { map }` replaces affected positions with `map(x_pos)`;
`SteerOp::BlendTarget { target, alpha }` replaces them with `inject(x_pos, target, alpha)` (where
`target` was pre-mapped via `map.apply`).

`SteerOp` has four more variants, specified in [FP_CONTRACT_ABLITERATE.md](FP_CONTRACT_ABLITERATE.md):
`ProjectOut { dir, alpha }`, `ProjectOutSubspace { basis, alpha }`, `AddDirection { dir, alpha }`
(built with `ResidualSteer::project_out` / `project_out_subspace` / `add_direction`, which also
validate `dir` / `basis` on the host), and `Multi(hooks)` (`ResidualSteer::multi`), which applies
several non-nested hooks, each at its own layer, in slice order. `rustmlx steer` itself only uses
`BlendTarget` at one layer; `rustmlx abliterate --mode steer` builds directional hooks, wrapped in
`Multi` when it targets several layers (as the default `--target broadcast` does).

### Position targeting, batch restriction, and eager validation

- **Upfront check before block 0 (`steer::check`):** whenever `self.steer.is_some()`, every
  `LlamaModel` forward/hidden call (`forward`, `forward_tapped`, `hidden_states`,
  `hidden_states_at`, `hidden_states_batch`) runs `steer::check(&self.steer, num_layers, batch)`
  upfront before block 0, validating `ResidualSteer::validate()`, `batch == 1` (rejecting
  `batch != 1` with `Error::Unsupported` so padded batched training rows are never silently
  corrupted), and `steer.layer < num_layers` (for `Multi`, every inner hook's layer; rejecting
  out-of-range layers with `Error::InvalidArgument`, never silently no-oping).
- **Architectures.** The hook runs in the dense / hybrid, Llama 4, Muse, Gemma 4, gpt-oss and
  DeepSeek2-family forwards; Qwen4, Inkling 2 and GLM-5 forwards refuse an attached `steer`. Per-architecture
  table (taps, LoRA export, excision): [FP_CONTRACT_ABLITERATE.md](FP_CONTRACT_ABLITERATE.md#architecture-support).
- **Block hook & standalone wrapper (`B == 1`):** `LlamaModel` calls the 5-argument hook
  `steer::hook(&self.steer, i, x, offset, abs_end)`, which dispatches to
  `ResidualSteer::apply_to_block_in_call(layer, x, offset, abs_end)` (while standalone
  `ResidualSteer::apply_to_block(layer, x, offset)` wraps it passing
  `abs_end = offset.saturating_add(t)`). `apply_to_block_in_call` also enforces `B == 1` directly.
- **`PositionTarget` semantics:**
  - `All`: every token in the call (`offset .. offset + T`).
  - `Absolute(pos)`: single absolute 0-indexed position `pos`.
  - `Range(start, end)`: half-open absolute range `[start, end)`, requiring `start < end` (rejecting
    empty or inverted ranges `start >= end`).
  - `LastInCall`: resolves against the call's absolute end `abs_end` (specifically absolute position
    `abs_end - 1`, where `abs_end` is the full call end across internal chunked prefill), so
    internal chunked prefill matches one-shot prefill bit-for-bit.
- **Strict absolute-indexed multi-position `BlendTarget`:** multi-position targets (`[T_target, D]`
  or `[1, T_target, D]` with `T_target > 1`) index strictly by absolute position `abs_lo .. abs_lo + len`
  (requiring `abs_lo + len <= T_target`), with **no** local-length (`T_target == len`) fallback.
- **Explicit `steer: None` and `alpha == 0.0` pure no-op rule (with eager validation):**
  When `LlamaModel.steer` is `None` or `layer != steer.layer`,
  `ResidualSteer::apply_to_block_in_call(layer, x, offset, abs_end)` returns `x.clone()`
  immediately with **zero** graph nodes (after `steer::check` has validated `steer.layer < num_layers`,
  `ResidualSteer::validate()`, and `batch == 1` upfront before block 0). At `layer == steer.layer`,
  `PositionTarget::Range` (`start < end`), `B == 1`, `alpha.is_finite()`, and `target` compatibility
  (device/dtype/shape) are validated **eagerly** even when `alpha == 0.0`; once validated, if
  `alpha == 0.0` (`BlendTarget`) or no position in `offset .. offset + T` matches `steer.position`,
  `apply_to_block_in_call` returns `x.clone()` immediately with **zero** slice, write, cast, or
  arithmetic graph nodes. This preserves `-0.0` and subnormals exactly, keeps dispatch count
  identical to the unsteered baseline, and leaves residual-add + RMSNorm fusion untouched.

### Tap/injection point, LoRA ordering, and fusion boundary

- **Tap/injection point.** For block `i` (`0 ≤ i < num_layers`), both steering and
  `hidden_states_at` / `forward_tapped` operate on the **post-block residual immediately after
  block `i`'s MLP add, before block `i + 1`'s pre-norm and before the model's final RMSNorm** (even
  when `i == num_layers - 1`), identically in **both** `Mixer::Attention` and `Mixer::Linear` blocks
  (before `continue;` in `crates/rustmlx/src/nn.rs`). `hidden_states_at` early-exits at `max(layers)`:
  when `self.steer.is_none()`, it returns the bit-identical pre-steering tensor observed by
  `ResidualSteer::apply_to_block_in_call(layer, x, offset, abs_end)` (and standalone wrapper
  `apply_to_block(layer, x, offset)`, which passes `offset.saturating_add(t)`); when
  `self.steer.is_some()`, it captures the **post-steering** residual (after
  `steer::hook(&self.steer, i, x, offset, abs_end)`).
- **LoRA / adapter ordering.** Adapters (`self.adapter`) run inside the block; steering observes
  the post-block residual **already including the LoRA delta**.
- **Residual-add + RMSNorm fusion boundary.** Untouched when `steer` is `None` or inactive; when
  active at layer `l`, only the `l → l + 1` (or `l → final_norm`) boundary splits, with zero bit
  changes under [FP_CONTRACT.md](FP_CONTRACT.md).

### Deterministic representation & matmul dispatch

- **Dense vs. factored selection** is a fixed source constant (pinned by unit test, never a timing
  heuristic): `N < min(D_in, D_out)` or `rank.is_some()` → factored `(U, V)`; else dense `R`.
- **Matmul dispatch** uses the existing static `M ≤ 4` rule (`matvec1`/`matvec4` vs. tiled
  `matmul`) with bit-exact epilogue fusion (`fuse.rs`).

### Constructor & loader validation tolerances

`from_fit`, `from_dense`, `from_factored`, and `load` route through **one centralized host
validator** checking finiteness, shapes, `Dtype::F32`, positive normal scale
(`scale.is_finite() && scale >= f32::MIN_POSITIVE`, rejecting zero, negative, non-finite, and
positive subnormal scales that would flush to `0.0` under DAZ/FTZ), and orthogonality:

- **Host `f64` fit audit (`ProcrustesFit`):** `f64` Gram residuals scale as `O(k · tol)` (`~1e-15`
  for small `k`, `≤ 1e-10` for `k ~ 1000..4096`).
- **Post-`f32` runtime validation tolerance:**
  `ortho_tol_f32(k) = max(1e-5, 4 * k * f32::EPSILON)` (`f32::EPSILON = 2^-23 ≈ 1.1920929e-7`),
  with `k = r` for factored `(U, V)` (`‖U^⊤ U − I_r‖_F`, `‖V^⊤ V − I_r‖_F`) and `k = min(D_in, D_out)`
  for dense `R` (`‖R^⊤ R − I‖_F` if `D_out ≥ D_in` else `‖R R^⊤ − I‖_F`). By Cauchy–Schwarz, `f32`
  rounding perturbs the Frobenius norm by at most `k · ε_f32`, so `4 · k · ε_f32` gives clean headroom:

| `k` | `k · f32::EPSILON` | `4 · k · f32::EPSILON` | `ortho_tol_f32(k)` |
|---:|---:|---:|---:|
| 16 | `1.91e-6` | `7.63e-6` | `1.00e-5` (floor) |
| 200 | `2.38e-5` | `9.54e-5` | `9.54e-5` |
| 1024 | `1.22e-4` | `4.88e-4` | `4.88e-4` |
| 4096 | `4.88e-4` | `1.95e-3` | `1.95e-3` |
| 8192 | `9.77e-4` | `3.91e-3` | `3.91e-3` |

`ProcrustesMap::save` / `load` use `crate::safetensors`, persisting `ProcrustesFit` audit fields
(`format_version`, `repr`, `d_in`, `d_out`, `rank`, `rank_cap`, `max_sweeps`, `centered`,
`proper_rotation`, `scale_mode`, `scale`, `sweeps`, `converged`, `tol`, `rank_tol`, `fit_rel_err`,
`ortho_err_u`, `ortho_err_v`) in `__metadata__` and re-running the centralized validator on load.

### Invariants & mutation checks

- **Chunked prefill == one-shot prefill** for all `PositionTarget` variants (`All`, `Absolute(pos)`,
  `Range(start, end)`, and `LastInCall` resolved against `abs_end`) across arbitrary internal chunks
  — **including exact bit-for-bit equality of hybrid linear-attention recurrent states
  (`conv_state`, `S`) on layers `> l`**. (Separate external decode calls each advance `abs_end` to
  the end of that call.)
- **Upstream cache isolation:** KV caches and linear states on layers `≤ l` are unaffected.
- **T2 / fusion / T3:** GPU == CPU bit-exact (dense `f32`/`f16`/`bf16`, MLX 4-bit, GGUF `Q8_0`,
  MoE, Qwen3.5 hybrid); `fuse: true` == `fuse: false`; `value_and_grad` matches finite differences
  and GPU == CPU.
- **Mutation checks (must fail):** transposing `R`, omitting the `det = +1` flip, dropping
  centering, off-by-one layer/position, and mutating any intermediate `f32` rounding point to `bf16`.

---

## Non-normative notes

### Mismatch control convention

Identity-mode and optional cross-mode mismatch control is the deterministic cyclic shift of the donor prompt list by --mismatch-shift (default 1). Shift 0 is the matched condition.

For `N` ordered eval donor prompts and signed shift `k`, recipient `i` receives donor
`(i + k.rem_euclid(N as isize) as usize) % N` while `recip_prompt`, `expected_donor_next`, and
`expected_recip_next` remain at `i` (zero extra donor forwards). Matched `R_rand` uses
`reference::procrustes::random_orthogonal` with the same representation/rank, `mu_x`, `mu_y`, and
`scale`.

### Phase 2: Orthogonal parameterizations

Future work (Lohe/Kuramoto flow or gradient refinement of `R`) can add a host-side `f64`
`crates/reference/src/cayley.rs` implementing the *Cayley transform of a skew-symmetric matrix, with a pivot or fallback when a computed eigenvalue is near -1*.
Because `rustmlx` has no GPU linear-solve `Prim`, GPU `value_and_grad` can differentiate w.r.t.
unconstrained `R` or `(U, V)` via existing matmul VJPs and apply a host-side `f64` Wen–Yin
`2r × 2r` Cayley retraction on the Stiefel manifold (zero new Metal kernels/`Prim`s, bit-exact
inference). Matrix exponential (`exp(A)`) is deferred unless geodesic interpolation on `SO(r)` is
empirically needed.

### Phase 2: Randomized SVD option

For large `N` or multi-checkpoint Platonic centroids, an opt-in randomized SVD behind a
`ProcrustesConfig` flag can combine a fixed-seed Philox Rademacher (`±1`) sketch `Ω` (zero
transcendentals, T0), pinned Householder QR power iterations (Pin 6), and the pinned Jacobi core
(Pins 1–4), reporting sketch error alongside captured variance. Neither Phase 2 option changes
`ProcrustesMap`, `nn.rs`, or the safetensors format.

### Plan-cache note: `PositionTarget::LastInCall` during multi-token decode

Model constants (`R` / `(U, V)`, `mu_x`, `mu_y`) keep structural plan-cache keys stable, whereas
`PositionTarget::LastInCall` during multi-token calls (`T > 1`) slices position `T - 1` on every
call (call-shape-dependent slice/write nodes). Single-token decode (`T == 1`) operates directly on
`[B, 1, D]` with zero slicing.
