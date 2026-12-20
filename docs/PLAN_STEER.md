# Plan: Frozen Orthogonal Procrustes Rotation & Residual-Stream Steering PoC

Status: **Planned** (not yet implemented; waiting for in-flight repo work to settle).

## 1. Goal & Scope (v1)

Implement a minimal, bit-exact proof-of-concept for frozen orthogonal Procrustes alignment and residual-stream steering ("Plato's Key" / `platonic_rotation`) on `rustmlx`, with **no weight updates** and **no fine-tuning**:

1. Load two frozen models already supported by `rustmlx` (or one model at the same or different layers).
2. Collect post-MLP residual-stream activations at chosen layers for a calibration set of paired prompts (defaulting to each prompt's last token).
3. Fit one orthogonal Procrustes map $R$ (dense or factored $(U, V)$, with optional centering $(\mu_x, \mu_y)$ and global scale $s$) in pure-Rust `f64` on the host.
4. At inference time, map a donor residual vector $\hat{y} = \bar{Y} + s \cdot (x_{\text{donor}} - \bar{X}) R^\top$ and blend it into the recipient's residual stream at layer $\ell$, position $t$:
   $$x_{\text{recip}}[t] \leftarrow x_{\text{recip}}[t] + \alpha \cdot (\hat{y} - x_{\text{recip}}[t])$$
5. Measure whether the recipient's next-token distribution shifts toward the donor's predicted token relative to matched controls, while staying **bit-exact between GPU and CPU (T2)** and **bit-identical across runs/machines during fitting (T0)**.

---

## 2. Key Architectural Decisions & Policy Alignment

1. **Zero new Metal kernels and zero new `Prim` variants in v1**
   - `x @ R.t()` already dispatches through `matvec1` / `matvec4` ($M \le 4$, sub-millisecond on M3 at $D = 4096$) or tiled `matmul` ($M > 4$), and `crates/rustmlx/src/fuse.rs` fuses trailing `Cast`/`Mul`/`Add`/`Sub` ops into `HeadKind::Matvec1`/`Matvec4`/`Matmul` epilogues.
   - Position-selective injection uses existing `Array::try_slice` + `try_write_slice` / `try_concatenate` (T2-verified and differentiable in `crates/rustmlx/src/grad.rs`).
   - Consequences: T2 (GPU == CPU) and reverse-mode autodiff (for future regression fine-tuning) hold by construction; **0 lines** touched in `eval.rs` or `array.rs` (both under the `OVERSIZED` ratchet in `crates/policy/tests/size_caps.rs`); no new MSL kernels or `NodeEncoder` risk.

2. **Host-side pure-Rust `f64` Procrustes + SVD**
   - Follows the pattern of `reference::rope` and `reference::gguf_quant`. Apple GPUs lack `f64`, and fitting $R$ is an offline one-off step where `f64` preserves $\|U^\top U - I\|_F \sim 10^{-15}$.
   - Computing the fit in pure-Rust `f64` (IEEE `+ - * /` with no FMA, plus `sqrt_f64`, in pinned index order) guarantees **T0 cross-machine bit-identity**. Uploading the resulting `f32` arrays as constants guarantees **T2 GPU == CPU** inference.
   - **Policy rule (`reference_math_goes_through_ops`)**: verified in `crates/policy/tests/policy.rs:159-177` — the check forbids only method calls (`.mul_add(`, `.sqrt()`, `.exp()`, `.ln()`, `.powf(`, `.powi(`, `.recip()`, `.round_ties_even()`) outside `ops.rs`, **not** raw `+ - * /` on `f64` (already used by `rope.rs`). Adding `pub fn sqrt_f64(a: f64) -> f64` in `crates/reference/src/ops.rs` satisfies the policy with no allowlist change (if the policy is ever tightened to flag raw `f64` operators, route Jacobi through `ops::{add,sub,mul,div}_f64` or add a documented host-only T0 allowlist entry).

3. **Row-vector transpose convention (`[D_out, D_in]`, matching `Linear`)**
   - For row-vector clouds $X_c \in \mathbb{R}^{N \times D_x}$ and $Y_c \in \mathbb{R}^{N \times D_y}$, minimizing $\|X_c R^\top - Y_c\|_F^2$ forms $M = Y_c^\top X_c \in \mathbb{R}^{D_y \times D_x} = U \Sigma V^\top$ and sets $R = U V^\top \in \mathbb{R}^{D_y \times D_x}$.
   - Runtime application is `x @ R.t()`, avoiding the classic $R$ vs. $R^\top$ bug and keeping `matvec.metal`'s coalesced `[N, K]` layout.

4. **Cross-dimension models, centering, and scaling**
   - Thin SVD naturally handles rectangular $D_x \neq D_y$ (e.g., Qwen3-0.6B 1024 $\leftrightarrow$ Qwen3-VL-4B 2560 $\leftrightarrow$ Qwen3.5-9B 4096), producing a semi-orthogonal map. The $\det(R) = +1$ check applies only when $D_x = D_y$, full-rank dense, and `proper_rotation = true`.
   - Transformer residual streams have large non-zero layer means. When `centered = true`, both fit and inference center consistently: $\hat{y} = \bar{Y} + s \cdot (x - \bar{X}) R^\top$. Expose `centered: bool` and `ScaleMode::{None, NormRatio, LeastSquares}` ($\|Y_c\|_F / \|X_c\|_F$ vs. $\operatorname{tr}(\Sigma') / \|X_c\|_F^2$).

5. **Small-$N$ tractability ($N \ll D$)**
   - At $N = 100\text{--}200$ and $D = 4096\text{--}8192$, a naive $D \times D$ scalar SVD is $O(D^3)$ and rotates the $(D - N)$-dimensional uncalibrated null space arbitrarily.
   - Instead, when $N < \min(D_x, D_y)$ (or `rank.is_some()`), reduce via thin Householder QR ($X_c^\top = Q_x R_x$, $Y_c^\top = Q_y R_y$), run one-sided Jacobi SVD on the tiny $r_y \times r_x$ core $M_{\text{core}} = R_y R_x^\top$ ($r_x, r_y \le N$), and lift $U = Q_y U_{\text{core}}$, $V = Q_x V_{\text{core}}$.
   - Store and apply the result in factored form `((x - mu_x) @ V) @ U.t()` ($2 r D$ ops instead of $D^2$), or dense $R \in \mathbb{R}^{D_y \times D_x}$ when full-rank ($N \ge \min(D_x, D_y)$).
   - **Deterministic selection**: `x @ R.t()` follows the existing static matmul rule (`M <= 4` $\to$ matvec, else tiled); any dense-vs.-factored selection threshold is a fixed constant in source covered by a unit test, never a runtime timing heuristic.

6. **Cross-model tokenizer alignment**
   - Tokenize donor and recipient prompts independently with their own tokenizers and pair at explicit token positions (default: each prompt's last token), never blind index-by-index alignment.

7. **File-size discipline (`docs/FILE_SIZES.md`) & `nn.rs` hard byte cap**
   - All new files stay well under the target (600 lines / 25 KB for source; 50 KB for docs).
   - **`crates/rustmlx/src/nn.rs` is at ~44,782 / 45,000 bytes (~200 bytes remaining)**: move `hidden_states_at`, `forward_tapped`, and the hook body into `crates/rustmlx/src/steer.rs` (`impl LlamaModel` or free functions). `nn.rs` receives **only**:
     1. the field `pub steer: Option<crate::steer::ResidualSteer>` (initialized `None`),
     2. a one-line hook call after the attention-arm MLP residual add, and
     3. a one-line hook call **before** the `continue;` in the `Mixer::Linear` arm (`nn.rs:788-797`).
     If in-flight edits push `nn.rs` past the cap even with those 3 lines, split `nn.rs` per `docs/FILE_SIZES.md` item 14 in a separate moves-only commit first.

---

## 3. Host `f64` Procrustes Numerical Contract (Normative)

Write `docs/FP_CONTRACT_STEER.md` **before** any implementation commit (following `FP_CONTRACT_ROPE.md` and `FP_CONTRACT_LINEAR_ATTENTION.md`). Include a normative subsection **"Host f64 Procrustes numerical contract"** that pins the six rules below and states explicitly that **any deviation (different pair order, different rotation formula, different null threshold, etc.) is a contract violation even if the final orthogonality residual still looks small**:

1. **Per-pair Demmel–Veselić convergence & skip test**
   - For column pair $(p, q)$ in cyclic order $p = 0 \dots n-2$, $q = p+1 \dots n-1$, skip rotation when $\alpha = 0$, $\beta = 0$, or
     $$|\gamma| \le \mathrm{tol} \cdot \sqrt{\alpha} \cdot \sqrt{\beta}$$
     with `sqrt_f64(alpha)` and `sqrt_f64(beta)` multiplied separately (avoiding `alpha * beta` overflow/underflow) and default `tol = 1e-14`.
   - Declare convergence when **zero pairs rotate** in a full cyclic sweep; enforce a hard sweep cap (e.g. `max_sweeps = max(60, 2 * n)`). Record `sweeps` and `converged` in `ProcrustesFit`.

2. **Stable Rutishauser rotation + overflow guard**
   - Accumulate $\alpha = \sum_i W_{i,p}^2$, $\beta = \sum_i W_{i,q}^2$, $\gamma = \sum_i W_{i,p} W_{i,q}$ in ascending row order $i = 0 \dots m-1$ using plain IEEE `f64` arithmetic (no FMA).
   - Compute:
     $$\zeta = \frac{\beta - \alpha}{2\gamma}, \qquad t = \begin{cases} 0.5 / \zeta & |\zeta| > 10^{150} \\ \dfrac{\operatorname{sign}(\zeta)}{|\zeta| + \sqrt{1 + \zeta^2}} & \text{otherwise} \end{cases}, \qquad c = \frac{1}{\sqrt{1 + t^2}}, \qquad s = c \cdot t$$
     with $\operatorname{sign}(0) = +1$, keeping $|t| \le 1$ ($|\theta| \le \pi/4$).
   - Update $W$ and $V$ in ascending row order with $J = \begin{pmatrix} c & s \\ -s & c \end{pmatrix}$ (`wp' = c*wp - s*wq`, `wq' = s*wp + c*wq`), preserving $W V^\top = M$.

3. **Tall-or-square precondition ($m \ge n$)**
   - One-sided column Jacobi requires $m \ge n$. Whenever $m < n$ (either $D_y < D_x$ on the direct path or $r_y < r_x$ on the QR-reduced path), run Jacobi on $M^\top$ and swap $(U, V)$ afterward.

4. **Centered rank deficiency & deterministic null handling**
   - Centering enforces $\sum_{i=1}^N (x_i - \bar{x}) = 0$, so $\operatorname{rank}(X_c) \le \min(N - 1, D_x)$ and at least one singular value is numerical zero whenever $N \le D$.
   - Sort singular triplets by descending $\sigma_j$ with original column index as stable tie-breaker, and apply a deterministic null threshold $\sigma_j \le \sigma_{\max} \cdot \mathrm{rank\_tol}$ (default `rank_tol = 1e-12`):
     - **Factored subspace path ($r < D$)**: drop null triplets, keeping effective rank $r_{\text{eff}}$ so floating-point roundoff is never normalized into a random unit vector.
     - **Square full-rank dense path ($D_x = D_y$)**: complete any null columns of $U$ deterministically via modified Gram–Schmidt against standard basis vectors $e_0, e_1, \dots$ in ascending order before checking $\det(R) = +1$ and flipping the last column of $U$ when $\det < 0$.

5. **Partial isometry vs. full orthogonal semantics**
   - In the $N < D$ factored path, $R_{\text{sub}} = U V^\top$ is a rank-$r_{\text{eff}}$ **partial isometry** ($U^\top U = V^\top V = I_{r_{\text{eff}}}$, not $R^\top R = I_D$): it rotates the calibration span and projects out the orthogonal complement $x_\perp$.
   - The contract distinguishes full-rank orthogonality ($\|R^\top R - I\|_F$) from factored semi-orthogonality ($\|U^\top U - I_{r_{\text{eff}}}\|_F$, $\|V^\top V - I_{r_{\text{eff}}}\|_F$), and the experiment driver reports held-out captured variance to make projection shrinkage directly observable.

6. **Householder QR T0 rules**
   - Reflector sign $v_0 = a_0 + \operatorname{sign}(a_0)\|a\|_2$ with $\operatorname{sign}(0) = +1$; identity reflector ($\tau = 0$) when $\|a\|_2 = 0$; ascending index order for every dot product and rank-1 update.

### Runtime Inference Contract (also in `docs/FP_CONTRACT_STEER.md`)
- Single `f64` $\to$ `f32` rounding of fitted parameters (`R` or `(U, V)`, `mu_x`, `mu_y`, `scale`).
- `map(x)` and `inject(x, target, alpha)` rounding rule: **each intermediate op is rounded to `f32`; one final `astype` rounds to the activation dtype `dt`**:
  - Dense `map(x)`: $R_{\text{dt}}(\operatorname{add}(\mu_y,\; \operatorname{mul}(s,\; \operatorname{matmul}(\operatorname{sub}(\mathrm{f32}(x), \mu_x), R^\top))))$
  - Factored `map(x)`: $R_{\text{dt}}(\operatorname{add}(\mu_y,\; \operatorname{mul}(s,\; \operatorname{matmul}(\operatorname{matmul}(\operatorname{sub}(\mathrm{f32}(x), \mu_x), V), U^\top))))$
  - `sub`/`add` omitted when `centered = false`; `mul(s, ...)` omitted when `s == 1.0`.
- `inject(x, target, alpha)`:
  - **Explicit $\alpha = 0.0$ / `steer: None` no-op rule**: when `steer` is `None` or `alpha == 0.0`, `ResidualSteer::apply_to_block` returns `x.clone()` with zero slice/write/graph nodes (exact identity, preserves `-0.0`, graph and dispatch count identical to unsteered baseline).
  - For $\alpha \neq 0.0$: $R_{\text{dt}}(\operatorname{add}(\mathrm{f32}(x),\; \operatorname{mul}(\operatorname{sub}(\mathrm{f32}(\text{target}), \mathrm{f32}(x)), \alpha)))$.
- **Residual-add + RMSNorm fusion interaction**: when `steer` is `None` (or `alpha == 0.0`), the existing residual-add + next-layer RMSNorm fusion region is completely untouched. When steering is active at layer $\ell$, that fusion region at block $\ell \to \ell+1$ is split; bits remain identical under the contract, and only layer $\ell$ pays the unfused boundary cost.
- **LoRA / adapter ordering**: adapters (`self.adapter`) are applied inside each transformer block; steering runs on the post-block residual that already includes the LoRA delta.
- **Plan-cache stability**: build `mu_x`, `mu_y`, and `R` / `(U, V)` once and store them as model constants so structural plan-cache keys stay stable across calls. Note that `PositionTarget::LastInCall` during multi-token decode slices on every step; flag this interaction for the plan-cache work (single-token decode `T == 1` avoids slicing altogether).
- **Invariants**:
  - Chunked prefill == one-shot prefill for position-targeted steering — **including exact equality of all hybrid linear-attention recurrent states** on layers $> \ell$ (steering at layer $\ell$ changes the input to every subsequent recurrent state; compare states using the pattern from the linear-attention test suite).
  - KV caches (and linear-attention states) at layers $\le \ell$ are unaffected when intervening after block $\ell$.

---

## 4. Module & File Plan

### 4.1 `docs/FP_CONTRACT_STEER.md`
- Normative host `f64` Procrustes contract (Section 3 above), runtime `f32` inference graph, constructor validation tolerances (`f64` fit residual vs. post-`f32`-rounded runtime check), and non-normative Phase 2 notes (Section 7 below).

### 4.2 `crates/reference/src/ops.rs` + `crates/reference/src/procrustes.rs`
- `ops::sqrt_f64(a: f64) -> f64`: direct call to `f64::sqrt(a)` (already IEEE-correct; no extra logic; keeps the `ops.rs` exemption in `crates/policy/tests/policy.rs` intact).
- `ScaleMode { None, NormRatio, LeastSquares }`.
- `ProcrustesConfig { centered, proper_rotation, scale, rank: Option<usize>, max_sweeps, tol, rank_tol }`.
- `ProcrustesRepr { Dense(Vec<f64>), Factored { u: Vec<f64>, v: Vec<f64> } }`.
- `ProcrustesFit { d_in, d_out, rank, repr, mu_x, mu_y, scale, singular_values, sweeps, converged, fit_rel_err, ortho_err_u, ortho_err_v }`.
- `fit(x: &[f64], y: &[f64], n: usize, d_in: usize, d_out: usize, cfg: &ProcrustesConfig) -> Result<ProcrustesFit, String>`:
  - Validates finite inputs, $N \ge 1$ ($N \ge 2$ when centered with scaling), positive norm when scaling.
  - Selects QR-reduced factored path when $N < \min(D_x, D_y)$ or `rank.is_some()`, direct Jacobi path otherwise.
- `random_orthogonal(rows: usize, cols: usize, seed: u64) -> Vec<f64>`: deterministic host `f64` semi-orthogonal matrix via `reference::random` Philox + pinned Householder QR (for matched random controls).

### 4.3 `crates/rustmlx/src/steer.rs`
- `ProcrustesMap` holding `f32` `Array`s on target `Device` (dense `R [D_out, D_in]` or factored `U [D_out, r]`, `V [D_in, r]`, optional `mu_x [D_in]` / `mu_y [D_out]`, `scale: f32`, optional `FitAudit` metadata).
- **Constructors** (decoupling runtime steering from how $R$ was produced):
  - `ProcrustesMap::from_fit(&ProcrustesFit, Device) -> Result<Self>`
  - `ProcrustesMap::fit_arrays(x: &Array, y: &Array, cfg: &ProcrustesConfig) -> Result<(Self, ProcrustesFit)>`
  - `ProcrustesMap::from_dense(r: Array, mu_x: Option<Array>, mu_y: Option<Array>, scale: f32) -> Result<Self>`
  - `ProcrustesMap::from_factored(u: Array, v: Array, mu_x: Option<Array>, mu_y: Option<Array>, scale: f32) -> Result<Self>`
  - `ProcrustesMap::save(&self, path) / load(path, device) -> Result<Self>` reusing `crate::safetensors::{save, SafeTensors}` (which already supports string `__metadata__` natively) to store full `ProcrustesFit` audit fields (`format_version`, `repr`, `d_in`, `d_out`, `rank`, `centered`, `proper_rotation`, `scale_mode`, `scale`, `sweeps`, `converged`, `tol`, `rank_tol`, `fit_rel_err`, `ortho_err_u`, `ortho_err_v`).
- **Centralized validation helper**: `from_fit`, `from_dense`, `from_factored`, and `load` all route through one shared host validator run once at construction/load time, checking:
  - finite values across weights, optional `mu_x`/`mu_y`, and `scale`,
  - matching shapes and `Dtype::F32`,
  - orthogonality within the documented post-`f32` tolerance:
    $$\mathrm{ortho\_tol\_f32}(k) = \max\bigl(10^{-5},\; 4 \cdot k \cdot \varepsilon_{\mathrm{f32}}\bigr)$$
    where $\varepsilon_{\mathrm{f32}} = 2^{-23}$ and $k = r$ for factored $(U, V)$ ($\|U^\top U - I_r\|_F$, $\|V^\top V - I_r\|_F$) or $k = \min(D_{\text{in}}, D_{\text{out}})$ for full-rank dense $R$ ($\|R^\top R - I\|_F$ / $\|R R^\top - I\|_F$). By Cauchy–Schwarz, `f32` rounding perturbs each Gram entry by at most $\varepsilon_{\mathrm{f32}}$ and the Frobenius norm by at most $k \cdot \varepsilon_{\mathrm{f32}}$ ($\approx 2.4 \times 10^{-5}$ at $k = 200$, $\approx 4.9 \times 10^{-4}$ at $k = 4096$, $\approx 9.8 \times 10^{-4}$ at $k = 8192$), so $4 k \varepsilon_{\mathrm{f32}}$ gives a clean, non-magic bound with headroom.
- `ProcrustesMap::apply(&self, x: &Array) -> Result<Array>`: pure lazy `Array` graph, differentiable.
- `PositionTarget`: `All | Absolute(usize) | Range(usize, usize) | LastInCall`.
- `SteerOp`:
  - `Transform { map: ProcrustesMap }` (Mode A: $x' = \operatorname{map}(x)$)
  - `BlendTarget { target: Array, alpha: f32 }` (Mode B: $x' = x + \alpha(\text{target} - x)$, where `target` is pre-mapped via `map.apply(&x_donor)`).
- `ResidualSteer { layer: usize, position: PositionTarget, op: SteerOp }`:
  - `apply_to_block(&self, layer: usize, x: &Array, offset: usize) -> Result<Array>`: returns `x.clone()` immediately (zero slice/write/graph nodes) if `layer != self.layer`, `alpha == 0.0`, or no position in `offset..offset + t` matches; slices & writes back only affected positions (`T == 1` has zero slice/copy overhead).

### 4.4 `crates/rustmlx/src/nn.rs` (3-line hook only) + `LlamaModel` helpers in `steer.rs`
- Keep `crates/rustmlx/src/nn.rs` under its 45,000-byte hard cap (~200 bytes headroom):
  - Add `pub steer: Option<crate::steer::ResidualSteer>` on `LlamaModel` (initialized `None`, mirroring `adapter` and `attn_impl`).
  - Add a one-line hook call after the MLP residual add in the `Mixer::Attention` arm.
  - Add a one-line hook call **before** `continue;` in the `Mixer::Linear` arm (`nn.rs:788-797`).
- Place `LlamaModel::hidden_states_at`, `LlamaModel::forward_tapped`, and the hook helper body in `crates/rustmlx/src/steer.rs` (as `impl LlamaModel` or free functions):
  - `LlamaModel::hidden_states_at(&self, tokens: &[u32], layers: &[usize]) -> Result<Vec<Array>>`: cacheless activation collection with early exit at `max(layers)` so remaining layers and `lm_head` are skipped. Document explicitly in both `docs/FP_CONTRACT_STEER.md` and rustdoc that the tapped tensor for block `i` is the **post-block residual immediately after block `i`'s MLP add, before block `i+1`'s pre-norm and before the model's final RMSNorm** (even when `i == num_layers - 1`), matching the exact tensor seen by `ResidualSteer::apply_to_block` during a normal forward pass.
  - `LlamaModel::forward_tapped(&self, tokens: &[u32], cache: &mut KvCache, last_only: bool, tap_layer: usize) -> Result<(Array, Array)>` (returning `(logits, tapped_residual)` after steering at `tap_layer`, powering the two-point `--verify-cpu` check).

---

## 5. Tests & Mutation Checks (`crates/rustmlx/tests/steer.rs` + `procrustes.rs`)

- **Host Procrustes & SVD unit tests**:
  - Exact recovery of known rotations ($D_x = D_y$ with $\det = +1$ and reflected $\det = -1$, rectangular $D_x < D_y$ and $D_x > D_y$, rank-deficient $N < D$ subspace mode).
  - Orthogonality residuals ($< 10^{-12}$ in `f64`), centered $N$-vector null-space handling, degenerate/tied singular values, overflow-guard $|\zeta| > 10^{150}$, NaN/Inf rejections, T0 bit-for-bit determinism.
  - Centralized constructor validator tests (rejects NaN/Inf, mismatched shapes, wrong dtype, non-orthogonal $U$/$V$/$R$).
  - Safetensors save/load round-trip (bit-identical tensors + full `__metadata__` audit fields).
- **Runtime T2 tests**:
  - GPU == CPU bit-exact for `ProcrustesMap::apply` (dense & factored), `ResidualSteer` (Mode A & Mode B, `All` & `Absolute(pos)`, `alpha == 0.0` exact no-op) across synthetic dense `f32`/`bf16`, MLX 4-bit, GGUF `Q8_0`, MoE, and Qwen3.5 hybrid models.
  - **`steer: None` zero-overhead check**: explicit test asserting that `steer: None` (and `alpha == 0.0`) builds zero extra graph nodes and produces the exact same dispatch count as an unsteered model (preserving residual-add + RMSNorm fusion).
  - **Deterministic dense-vs.-factored selection**: unit test pinning the fixed constant threshold in source.
  - **LoRA + steering coexistence**: test with both `adapter: Some(...)` and `steer: Some(...)` active, verifying steering observes the post-block residual including the LoRA delta and GPU == CPU bit-exact.
  - Fused == unfused (`EvalOptions { fuse: false }`).
  - Chunked prefill == one-shot prefill with `Absolute(pos)` crossing chunk boundaries — including exact bit-for-bit equality of hybrid linear-attention recurrent states on layers $> \ell$ (following the linear-attention test suite's state-comparison pattern).
  - Early-exit `hidden_states_at` == full forward at layer $\ell$ (for both attention and linear-attention blocks, and for $\ell = \text{num\_layers} - 1$); KV caches and linear states at layers $\le \ell$ unchanged.
- **Autodiff**:
  - `value_and_grad` through `apply` + `inject` matches central finite differences (T3) and GPU == CPU bit-exact.
- **Mutation checks (verified to fail)**:
  - Transposing $R$ ($R$ vs. $R^\top$), omitting the $\det = +1$ flip on a reflected cloud, dropping $\mu_x$/$\mu_y$ centering, off-by-one layer or token position, and mutating **each intermediate `f32` rounding point** (e.g., rounding intermediate `sub`, `matmul`, or `mul` to `bf16` before the final `astype`).
- **`#[ignore]` real-model test** (`RUSTMLX_STEER_DONOR`, `RUSTMLX_STEER_RECIP`): GPU == CPU bit-identical steered residual & logits + sanity check vs. random-orthogonal control.

---

## 6. PoC Experiment Driver (`crates/rustmlx/examples/steer_poc/main.rs`)

Matches `examples/generate.rs`'s zero-dependency CLI style (unified directory/`.gguf` loader, hand-rolled flag parser) and embeds committed starter data files via `include_str!`:
- `crates/rustmlx/examples/steer_data/calib.txt` (~100–120 diverse completion stems, disjoint from eval; no trailing spaces on prompt lines)
- `crates/rustmlx/examples/steer_data/eval.tsv` (~20 held-out factual swap pairs: `donor_prompt\trecip_prompt\texpected_donor_next\texpected_recip_next`; no trailing spaces on prompt or expected-token fields so the built-in set triggers zero BPE trailing-space warnings)
- Both paths listed in `--help`, so the example runs out of the box from any working directory.

### 6.1 Three Modes (Single Code Path)
1. **`identity`** (`--mode identity --model PATH --layer L`): $R = I$, $s = 1$, uncentered. Establishes the empirical steering ceiling at layer $L$ before any Procrustes error.
2. **`cross-layer`** (`--mode cross-layer --model PATH --donor-layer L1 --recip-layer L2`): loads model once; same tokenizer and width $D$.
3. **`cross-model`** (`--mode cross-model --donor PATH --recip PATH --donor-layer L1 --recip-layer L2`): handles mixed formats (safetensors/GGUF), different hidden widths, and different tokenizers. Uses **sequential loading by default** (load donor $\to$ collect calibration & eval residuals + donor baseline predictions $\to$ drop donor $\to$ load recipient $\to$ fit $R$ $\to$ sweep) to halve peak unified memory on Apple Silicon.

### 6.2 Prompt Loading, Tokenization & Guards
- Raw completion prompts by default (no chat template); optional `--add-special` plus per-model overrides `--donor-add-special` / `--recip-add-special` for mixed Llama/Qwen pairs.
- Independent tokenization per model; tap and inject at `PositionTarget::Absolute(toks.len() - 1)`.
- Tokenize `expected_*_next` under the recipient tokenizer (no specials, first token ID) for flip metrics, **and** check single-token encoding under the donor tokenizer (flagging surface-form disagreements and trailing-space BPE pitfalls).
- Strict calibration/eval leakage guard (rejects verbatim overlap unless `--allow-overlap`).
- `--save-map PATH` / `--load-map PATH` using safetensors with full `ProcrustesFit` `__metadata__`.

### 6.3 Controls: Deterministic Cyclic-Shift Mismatch & Matched Random Orthogonal
- **Deterministic mismatch control (`--mismatch-shift K`, default `1`; `0` disables; signed `K` allowed)**:
  - For $N$ ordered eval donor prompts, inject `matched[shift_index(i, k, n)]` into recipient `i` using `let shift = k.rem_euclid(n as isize) as usize; (i + shift) % n` while keeping `recip_prompt`, `expected_donor_next`, and `expected_recip_next` fixed at index `i`.
  - Reuses the already-collected donor residual `Array`s (zero extra donor forward passes) and the exact same `ProcrustesMap::apply` + `ResidualSteer` path.
  - Rejects `N == 0`; prints a one-line wrap warning when `k != 0` and (`N == 1` or `shift == 0`).
  - Documented verbatim in `steer_poc/main.rs` and `docs/FP_CONTRACT_STEER.md`:
    > Identity-mode and optional cross-mode mismatch control is the deterministic cyclic shift of the donor prompt list by `--mismatch-shift` (default 1). Shift 0 is the matched condition.
- **Matched random orthogonal control (`R_rand`)**:
  - Generated deterministically from `--seed` via `reference::procrustes::random_orthogonal` with the **same representation/rank, `mu_x`, `mu_y`, and `scale`** as fitted $R$.

### 6.4 Diagnostics Block & $\alpha$ Sweep Table
Diagnostics printed before the $\alpha$ table:
- Fit summary: `N_calib`, `D_donor -> D_recip`, `repr (dense|factored)`, `rank`, `sweeps`, `converged`, `scale`, `centered`, `mismatch control: cyclic shift k=<k>`.
- Orthogonality residual (`‖U^T U - I‖_F`, `‖V^T V - I‖_F`, and `‖R^T R - I‖_F` when full-rank).
- Generalization: train vs. held-out relative Procrustes error on held-out same-prompt pairs.
- **Captured variance (Pin 5)** (factored maps): donor and recipient held-out mean & min, with an explicit PoC adequacy target line (`adequacy target: mean >= 0.80`), plus a note that $\alpha = 1.0$ projects onto the $r_{\text{eff}}$-D calibration subspace (explaining any norm shrinkage).
- Norm ratio: mean $\|\hat{y}\|_2 / \|y_{\text{recip}}\|_2$ on held-out pairs.
- Baseline competence: unsteered donor accuracy on `expected_donor_next` and unsteered recipient accuracy on `expected_recip_next`.

Per-$\alpha$ table (default `--alphas 0.0,0.25,0.5,0.75,1.0`, rows for `fitted R`, `mismatch (shift=K)`, and `random (R_rand)`):
- `flip@1`, `p_donor`, `rank_donor` (median 1-indexed), `p_recip`, `kl_unsteered`, `kl_donor`, `topK_overlap`, `entropy` (all in host `f64`).
- In `cross-model` mode where vocabularies differ, explicitly skip `kl_donor` and donor `topK_overlap` and print `n/a` so columns stay aligned across modes.

### 6.5 Latency & Two-Point Bit-Exactness
- **Latency (`--bench-iters N`, default `5`)**: after 1 warmup pass, report paired **with-steering vs. without-steering** single-forward timings at the same layer $\ell$ (wall-clock `Instant` and GPU `rustmlx::alloc::gpu_seconds()` side-by-side), capturing both the extra matvec/blend and the split residual-add + RMSNorm fusion boundary at layer $\ell$.
- **Bit-exactness (`--verify-cpu`)**: opt-in flag that runs the first held-out steered example at a non-trivial $\alpha$ (e.g. `0.5`) on both GPU and CPU and compares `f32::to_bits` on both:
  1. the **steered residual** at layer $\ell$ (immediately after `ProcrustesMap::apply` + blend), and
  2. the **final logits** after `lm_head`.

---

## 7. Phase 2 / Future Options (Non-Normative)

Documented in `docs/FP_CONTRACT_STEER.md`, not part of v1:

- **Orthogonal matrix parameterizations** (for Lohe / Kuramoto flow or gradient refinement of $R$):
  - Add a host-side `f64` `crates/reference/src/cayley.rs` implementing the **Cayley transform of a skew-symmetric matrix, with a pivot or fallback when a computed eigenvalue is near $-1$**.
  - Because `rustmlx` has no GPU linear-solve `Prim`, GPU gradient refinement via `value_and_grad` can differentiate w.r.t. unconstrained $R$ (or $(U, V)$) using existing matmul VJPs and apply a host-side `f64` Wen–Yin $2r \times 2r$ Cayley retraction on the Stiefel manifold—keeping zero new Metal kernels/`Prim`s and bit-exact inference.
  - Matrix exponential ($\exp(A)$) is deferred unless global geodesic interpolation on $\mathrm{SO}(r)$ is empirically needed.
- **Randomized SVD** (if $N$ grows into the thousands or for multi-checkpoint Platonic centroids):
  - Opt-in behind a `ProcrustesConfig` flag: fixed-seed Philox Rademacher ($\pm 1$) test matrix $\Omega$ (zero transcendentals, T0) + pinned Householder QR power iterations + the same pinned one-sided Jacobi on the small core, reporting sketch error alongside captured variance.
  - Because `ProcrustesMap` consumes only validated dense `R` or factored `(U, V)`, neither Phase 2 option requires changing the runtime steering path, `nn.rs`, or safetensors format.

---

## 8. Execution & Commit Sequence (Once Repo Is Clean)

Before writing any code, re-check `git status`, `crates/rustmlx/src/nn.rs` line count, and `OVERSIZED` in `crates/policy/tests/size_caps.rs`. Run `make check` (`lint` + `policy` + release & debug tests) after every commit:

1. **Commit 1**: `docs/FP_CONTRACT_STEER.md` (normative contract + Phase 2 notes).
2. **Commit 2**: `crates/reference/src/ops.rs` (`sqrt_f64`) + `crates/reference/src/procrustes.rs` (QR + pinned one-sided Jacobi SVD, `random_orthogonal`, unit tests + mutation checks).
3. **Commit 3**: `crates/rustmlx/src/steer.rs` (`ProcrustesMap` + centralized validator + safetensors save/load + `ResidualSteer`), minimal `crates/rustmlx/src/nn.rs` hooks, and `crates/rustmlx/tests/steer.rs` (T2 GPU == CPU, fused == unfused, chunked == one-shot, autodiff T3, mutation checks, `#[ignore]` real-model test).
4. **Commit 4**: `crates/rustmlx/examples/steer_data/{calib.txt,eval.tsv}` + `crates/rustmlx/examples/steer_poc/main.rs`.
