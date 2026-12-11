# Residual-stream steering & Procrustes contract (`reference::procrustes` ↔ `rustmlx::steer`)

Part of [FP_CONTRACT.md](FP_CONTRACT.md) (inheriting `reference::ops`, dtype conversions, matmul
dispatch, fusion invariance, and [FP_CONTRACT_LINEAR_ATTENTION.md](FP_CONTRACT_LINEAR_ATTENTION.md));
design plan: [PLAN_STEER.md](PLAN_STEER.md).

Two parts: (1) offline **host `f64` Procrustes fit (`reference::procrustes`)** in pure-Rust IEEE-754
`f64` with pinned index order (**T0 cross-machine bit-identity**); (2) **runtime inference
(`rustmlx::steer`)** using only existing contracted `Array` ops (`astype`, `sub`, `add`, `mul`,
`matmul`, `try_slice`, `try_write_slice` / `try_concatenate`) with **zero new Metal kernels** and
**zero new `Prim` variants** (**T2 GPU == CPU** and autodiff by construction).

Notation: `R_dt(x)` = single `astype(dt)` narrowing cast (RNE, canonical NaN; identity if `dt == F32`).
`f32(x)` = `astype(F32)` (exact widen for `f16`/`bf16`). Host `f64` ops use plain IEEE-754 RNE
`+ − · /` (no FMA, no libm transcendentals) plus `reference::ops::sqrt_f64`.

---

## Host f64 Procrustes numerical contract

> **Normative conformance.** Every rule, formula, loop order, tie-break, and threshold below is
> normative.
> **Any deviation (different pair order, different rotation formula, different null threshold, etc.) is a contract violation even if the final orthogonality residual still looks small.**

### Arithmetic, layout, and preprocessing

- **Owned `f64` math.** Pure-Rust `f64` `+ − · /` (no FMA) + `reference::ops::sqrt_f64(a)`
  (`f64::sqrt` in `crates/reference/src/ops.rs`, keeping `reference_math_goes_through_ops` intact).
- **Input validation.** Row-major `X ∈ R^{N × D_in}`, `Y ∈ R^{N × D_out}`: `N, D_in, D_out ≥ 1`,
  exact lengths, all finite; if `centered && scale != ScaleMode::None`, `N ≥ 2`; if `rank == Some(r)`,
  `1 ≤ r ≤ min(D_in, D_out)`; finite `tol > 0.0`, `rank_tol > 0.0`, `max_sweeps ≥ 1`.
- **Transpose convention (`[D_out, D_in]`, matching `Linear`).** Minimizing `‖X_c R^⊤ − Y_c‖_F^2`
  forms `M = Y_c^⊤ X_c = U Σ V^⊤`, sets `R = U V^⊤`, and applies `x @ R^⊤` at runtime.
- **Centering & norms.** If `centered`: `mu_x[j] = (Σ_{i=0}^{N-1} X[i, j]) / (N as f64)` (ascending
  `i` from `+0.0`), `X_c[i, j] = X[i, j] − mu_x[j]` (likewise `mu_y`, `Y_c`); else `mu_x = mu_y = None`.
  `nx2 = Σ_i Σ_j X_c[i, j] * X_c[i, j]` (row-major ascending `(i, j)` from `+0.0`), `‖X_c‖_F = sqrt_f64(nx2)`
  (likewise `ny2`).
- **Solver path:**
  - **QR-reduced factored** (`N < min(D_in, D_out)` or `rank.is_some()`): thin QR (Pin 6) on
    `X_c^⊤ = Q_x R_x` (`r_x = min(D_in, N)`) and `Y_c^⊤ = Q_y R_y` (`r_y = min(D_out, N)`);
    `M_core[a, b] = Σ_{k=0}^{N-1} R_y[a, k] * R_x[b, k]` (ascending `k`); Jacobi SVD (Pins 1–4) on
    `M_core` → `(U_core, Σ, V_core)` of rank `r_eff`; lift `U = Q_y U_core`, `V = Q_x V_core`
    (ascending inner sums).
  - **Direct dense** (`N ≥ min(D_in, D_out)` and `rank.is_none()`):
    `M[a, b] = Σ_{i=0}^{N-1} Y_c[i, a] * X_c[i, b]` (ascending `i`); Jacobi SVD (Pins 1–4) on `M`
    → `(U, Σ, V)` of width `k = min(D_out, D_in)`; `R = U V^⊤` (ascending `j = 0 .. k−1`).

### Pin 1: Per-pair Demmel–Veselić convergence & skip test

- Cyclic upper-triangular pair order: outer `p = 0 .. n − 2`, inner `q = p + 1 .. n − 1` (ascending).
- Skip pair `(p, q)` when `α == 0.0`, `β == 0.0`, or
  `|γ| <= (tol * sqrt_f64(α)) * sqrt_f64(β)`
  computing `sqrt_f64(α)` and `sqrt_f64(β)` separately and multiplying left-to-right (never
  `sqrt_f64(α * β)`) to avoid overflow/underflow. Default: **`tol = 1e-14`**.
- **Convergence:** stop with `converged = true` after the first full cyclic sweep where **zero
  pairs rotate**. Hard sweep cap `max_sweeps`, default **`max(60, 2 * n)`** (if reached with any
  rotation in the last sweep, `converged = false`). Record `sweeps` and `converged` in `ProcrustesFit`.

### Pin 2: Stable Rutishauser rotation + overflow guard

- Initialize `W ∈ R^{m × n} ← M`, `V ∈ R^{n × n} ← I_n`.
- Accumulate in ascending row order `i = 0 .. m − 1` from `+0.0` (plain IEEE `f64`, no FMA):
  `α = Σ_i W[i, p] * W[i, p]`, `β = Σ_i W[i, q] * W[i, q]`, `γ = Σ_i W[i, p] * W[i, q]`.
- When not skipped by Pin 1, compute (one `f64` rounding per op):
  ```text
  ζ = (β - α) / (2.0 * γ)
  t = if |ζ| > 1e150 { 0.5 / ζ } else { sign(ζ) / (|ζ| + sqrt_f64(1.0 + ζ * ζ)) }
  c = 1.0 / sqrt_f64(1.0 + t * t)
  s = c * t
  ```
  with `sign(z) = -1.0` if `z < 0.0` else `+1.0` (**`sign(0.0) = +1.0`**), keeping `|t| ≤ 1`
  (`|θ| ≤ π/4`) and preventing `ζ * ζ` overflow above `1e150`.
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
  `σ_j ≤ σ_max * rank_tol`. Default: **`rank_tol = 1e-12`**.
- **Factored subspace path:** drop all null triplets so roundoff is never normalized into a random
  unit vector; keep `r_eff = min(non_null_count, rank.unwrap_or(non_null_count))` (error if `0`).
- **Square full-rank dense path (`D_in == D_out = D`):** keep the `k` non-null columns `u_0..u_{k-1}`
  and complete `j = k .. D − 1` via **modified Gram–Schmidt (MGS)** against standard basis vectors
  `e_0, e_1, ..., e_{D-1}` in ascending `b`:
  1. `w = e_b`; for `c = 0 .. j − 1` ascending, `dot = Σ_i U[i, c] * w[i]` (ascending `i`),
     `w[i] = w[i] - dot * U[i, c]`.
  2. `norm = sqrt_f64(Σ_i w[i] * w[i])`; if `norm ≤ rank_tol`, try `e_{b+1}`.
  3. Re-orthogonalize `w` once more against `c = 0 .. j − 1` (same ascending order), recompute
     `norm`, and set `U[i, j] = w[i] / norm`.
  - **Proper rotation (`det(R) = +1`):** applies **only** when `D_in == D_out`, full-rank dense,
    and `proper_rotation == true`. After MGS completion, compute `det(R)` in `f64` (Gaussian
    elimination with partial pivoting, ascending row tie-break). If `det(R) < 0.0`, negate the
    **last column** of `U` (`U[i, D − 1] = -U[i, D − 1]`), recompute `R = U V^⊤`, and record
    `σ'_{D-1} = -σ_{D-1}` for `ScaleMode::LeastSquares`.
- **Rectangular full-rank dense path (`D_in ≠ D_out`):** complete any null columns in the taller
  factor (`U` if `D_out > D_in`, `V` if `D_in > D_out`, after Pin 3's swap) using the same MGS
  procedure; `proper_rotation` does not apply.

### Pin 5: Partial isometry vs. full orthogonal semantics

- **Full-rank dense:** `R` is orthogonal (`R^⊤ R = R R^⊤ = I_D`) when square, column-orthonormal
  (`R^⊤ R = I_{D_in}`) when `D_out > D_in`, or row-orthonormal (`R R^⊤ = I_{D_out}`) when
  `D_out < D_in`, audited by `‖R^⊤ R − I‖_F` or `‖R R^⊤ − I‖_F`.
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

### Scaling, single `f64 → f32` rounding, and random orthogonal control

- **`ScaleMode`:** `None` → `1.0`; `NormRatio` → `‖Y_c‖_F / ‖X_c‖_F` (requires `‖X_c‖_F > 0`);
  `LeastSquares` → `(Σ_{j=0}^{r_eff-1} σ'_j) / nx2` in ascending `j` (requires `‖X_c‖_F > 0`, with
  `σ'_{D-1} = -σ_{D-1}` after Pin 4's `det = +1` flip).
- **Single `f64 → f32` rounding:** `R` or `(U, V)`, optional `mu_x`/`mu_y`, and `scale` undergo
  **one** IEEE RNE cast (`val as f32`) when constructing `ProcrustesMap`.
- **`random_orthogonal(rows, cols, seed)`:** fills a `rows × cols` matrix (`rows ≥ cols`; else
  transpose/swap) in row-major ascending order via `reference::random::philox4x32` with
  `key_from_seed(seed)`, runs Pin 6 Householder QR, and flips column `k` of `Q` when `R[k, k] < 0.0`.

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

### Explicit `steer: None` and `alpha == 0.0` pure no-op rule

When `LlamaModel.steer` is `None`, `layer != steer.layer`, `alpha == 0.0` (`BlendTarget`), or no
position in `offset .. offset + T` matches `steer.position`, `ResidualSteer::apply_to_block`
returns `x.clone()` immediately with **zero** slice, write, cast, or arithmetic graph nodes. This
preserves `-0.0` and subnormals exactly, keeps dispatch count identical to the unsteered baseline,
and leaves residual-add + RMSNorm fusion untouched.

### Tap/injection point, LoRA ordering, and fusion boundary

- **Tap/injection point.** For block `i` (`0 ≤ i < num_layers`), both steering and
  `hidden_states_at` / `forward_tapped` operate on the **post-block residual immediately after
  block `i`'s MLP add, before block `i + 1`'s pre-norm and before the model's final RMSNorm** (even
  when `i == num_layers - 1`), identically in **both** `Mixer::Attention` and `Mixer::Linear` blocks
  (before `continue;` in `crates/rustmlx/src/nn.rs`). `hidden_states_at` early-exits at `max(layers)`
  and returns the bit-identical tensor observed by `ResidualSteer::apply_to_block`.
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
validator** checking finiteness, shapes, `Dtype::F32`, and orthogonality:

- **Host `f64` fit audit (`ProcrustesFit`):** `f64` Gram residuals (`~1e-15`, tested `< 1e-12`).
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
(`format_version`, `repr`, `d_in`, `d_out`, `rank`, `centered`, `proper_rotation`, `scale_mode`,
`scale`, `sweeps`, `converged`, `tol`, `rank_tol`, `fit_rel_err`, `ortho_err_u`, `ortho_err_v`) in
`__metadata__` and re-running the centralized validator on load.

### Invariants & mutation checks

- **Chunked prefill == one-shot prefill** for position-targeted steering (`All`, `Absolute(pos)`,
  `Range(start, end)`) across arbitrary chunks — **including exact bit-for-bit equality of hybrid
  linear-attention recurrent states (`conv_state`, `S`) on layers `> l`**. (`LastInCall` is
  call-relative and excluded.)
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
