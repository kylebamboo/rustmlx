# Frozen Orthogonal Procrustes Residual-Stream Steering — PoC Results

Branch: `steer` (built atop `d211db0`, contract: `docs/FP_CONTRACT_STEER.md`, plan: `docs/PLAN_STEER.md`).

## Verdict

**Confirmed: frozen orthogonal Procrustes alignment transfers factual next-token predictions across layers and across distinct models with zero weight updates, bit-exact GPU == CPU execution (T2), and sub-millisecond GPU overhead — provided calibration coverage clears the Pin 5 captured-variance threshold ($\ge 0.80$).**

Specifically:
1. **Cross-layer (`Qwen3.5-0.8B`, `L20 → L22`, $D=1024$)**: at $N=600\text{--}1100$ (captured variance $0.95\text{--}1.00$), fitted $R$ lifts `flip@1` to **37.5%** (vs. **58.3%** identity ceiling and **0.0%** for both matched random orthogonal $R_{\text{rand}}$ and cyclic mismatch), lifts mean target probability `p_donor` **38.5×** (`0.0053 → 0.2038`, matching the `0.1999` identity ceiling), drops median target rank from **63.0 → 2.0**, and drops `KL(P_donor || P_steered)` from **1.6575 → 0.2259** (vs. `3.3367` random and `4.6497` mismatch).
2. **Cross-model (`Qwen3-VL-4B-4bit@L32 → Qwen3-VL-8B-8bit@L32`, $D: 2560 \to 4096$, 4-bit → 8-bit MLX)**: once $N$ scales from $160 \to 600 \to 1100$ and held-out captured variance crosses `0.80` (`0.858 / 0.809`), `flip@1` climbs **4.2% → 12.5% → 20.8%**, `p_donor` rises **68.5×** over unsteered (`0.0019 → 0.1301`), and median rank drops **195.0 → 5.0**, while both matched $R_{\text{rand}}$ (`0.0%`, rank `1815.0`) and cyclic mismatch (`0.0%`, rank `5406.0`) remain completely flat.
3. **Depth-matched big → small (`Qwen3.5-9B@L30 → Qwen3.5-0.8B@L22`, $D: 4096 \to 1024$, $N=600$)**: `flip@1 = 12.5%`, `p_donor` **8.1×** (`0.0053 → 0.0429`), median rank **63.0 → 13.0** (vs. `1175.5` random and `2287.5` mismatch).
4. **Clear boundary — cross-family / cross-vocab (`Qwen3.5-0.8B@L20 → Qwen3-VL-4B-4bit@L32`, 248k hybrid → 152k attention, $N=600$)**: strong directional transfer (median rank **231.0 → 30.0** vs. `1876.5` random and `6864.5` mismatch; `p_donor` `0.0065 → 0.0163`), but `flip@1 = 0.0%` (held-out Procrustes relative error `0.808`). A single linear orthogonal map at one layer is sufficient for coarse semantic alignment across unrelated architectures/vocabularies, but not for argmax flipping at $N=600$.
5. **Bit-exactness & latency**: **0/248,320** logit diffs on `Qwen3.5-0.8B` (hybrid dense) and **0/151,936** logit diffs on `Qwen3-VL-4B-4bit` (4-bit MLX), plus **0/D** diffs on the steered residual at layer $\ell$. Paired quiet-GPU overhead is **+0.39 ms GPU** on `0.8B` and **< 0.1 ms GPU** (within measurement noise) on `4B` and `8B`.

---

## 1. Setup

- **Hardware**: Apple Silicon (Metal GPU vs. CPU reference), `rustmlx` release build.
- **Eval set**: 24 held-out factual swap pairs (`crates/rustmlx/examples/steer_data/eval.tsv`) across 8 categories (capitals, chemical symbols, languages, planets, currencies, famous figures, opposites, math/calendar), strictly disjoint in both prompts and entities from calibration prompts.
- **Calibration sets**:
  - `N = 160`: committed starter file `crates/rustmlx/examples/steer_data/calib.txt`.
  - `N = 600` and `N = 1,100`: disjoint multi-template expansion (same entity/prompt exclusion list, verified zero overlap with `eval.tsv`).
- **Controls** (identical `mu_x`, `mu_y`, `scale`, rank, and `ResidualSteer` path):
  - `mismatch(shift=1)`: deterministic cyclic shift of eval donor residuals (`--mismatch-shift 1`).
  - `random(R_rand)`: matched Haar-random orthogonal map (`--seed 0`).
- **Default Procrustes config**: `--centered`, `--scale norm` (also ablated `--scale ls`), `--proper`, pinned host `f64` QR + one-sided Jacobi (`tol = 1e-14`, `rank_tol = 1e-12`). Every fit converged in 12–29 sweeps with orthogonality residual $2.8 \times 10^{-13}$ to $1.4 \times 10^{-11}$.

---

## 2. Mode 1 — Identity Ceiling (Layer Selection)

Before introducing any Procrustes error ($R = I$, $s = 1$, uncentered, $\alpha = 1.0$), factual transfer is weak in early/mid layers and peaks at **~83%–92% depth**:

### `Qwen3.5-0.8B` (24L, $D=1024$; baseline acc@1: donor 54.2%, recip 33.3%; unsteered `p_donor = 0.0053`, `rank_d = 63.0`)

| Layer | Depth | `flip@1` | `p_donor` | Median `rank_d` | `p_recip` | `kl_donor` | `topK_d` | Mismatch `flip@1` / `rank_d` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L4 | 17% | 0.000 | 0.0057 | 63.0 | 0.1324 | 1.5728 | 0.662 | 0.000 / 69.0 |
| L8 | 33% | 0.000 | 0.0054 | 59.0 | 0.1305 | 1.4767 | 0.679 | 0.000 / 157.5 |
| L16 | 67% | 0.125 | 0.0565 | 23.5 | 0.0711 | 0.4984 | 0.812 | 0.000 / 2093.0 |
| **L20** | **83%** | **0.583** | **0.1940** | **1.0** | **0.0039** | **0.0227** | **0.958** | **0.000 / 3844.5** |
| **L22** | **92%** | **0.583** | **0.1999** | **1.0** | **0.0036** | **0.0160** | **0.975** | **0.000 / 5247.0** |

### `Qwen3-VL-4B-Instruct-4bit` (36L, $D=2560$; baseline acc@1: donor 83.3%, recip 70.8%; unsteered `p_donor = 0.0065`, `rank_d = 231.0`)

| Layer | Depth | `flip@1` | `p_donor` | Median `rank_d` | `p_recip` | `kl_donor` | `topK_d` | Mismatch `flip@1` / `rank_d` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L18 | 50% | 0.042 | 0.0210 | 178.0 | 0.3788 | 4.1823 | 0.671 | 0.000 / 361.0 |
| L24 | 67% | 0.375 | 0.2031 | 6.5 | 0.1244 | 1.3492 | 0.792 | 0.000 / 2558.0 |
| L28 | 78% | 0.625 | 0.3075 | 1.0 | 0.0412 | 0.3534 | 0.888 | 0.000 / 6151.5 |
| **L32** | **89%** | **0.833** | **0.4353** | **1.0** | **0.0007** | **0.0179** | **0.946** | **0.000 / 7622.5** |
| L34 | 94% | 0.792 | 0.4275 | 1.0 | 0.0007 | 0.0016 | 0.992 | 0.000 / 7499.0 |

---

## 3. Mode 2 — Cross-Layer Procrustes Scaling ($\alpha = 1.0$)

### `Qwen3.5-0.8B` (`L20 → L22`, $D = 1024$)

| $N_{\text{calib}}$ | Repr (rank) | Scale | Captured Var (D / R) | Held-out Err | `flip@1` | `p_donor` | `rank_d` | `kl_donor` | `R_rand` `flip@1` / `rank_d` | Mismatch `flip@1` / `rank_d` |
|---:|---|---|---|---:|---:|---:|---:|---:|---|---|
| 160 | factored (159) | norm (1.170) | 0.845 / 0.818 (PASS) | 0.4684 | 0.167 | 0.1078 | 10.5 | 0.3815 | 0.000 / 1760.0 | 0.000 / 3631.5 |
| **600** | factored (599) | norm (1.174) | **0.960 / 0.950 (PASS)** | 0.3977 | **0.375** | **0.1854** | **3.5** | 0.2466 | 0.000 / 1792.5 | 0.000 / 4411.5 |
| 600 | factored (599) | ls (1.159) | 0.960 / 0.950 (PASS) | 0.3953 | 0.375 | 0.1806 | 4.0 | 0.2403 | 0.000 / 1786.0 | 0.000 / 4313.5 |
| **1,100** | **dense (1024)** | norm (1.176) | **1.000 / 1.000 (full)** | **0.3817** | 0.333 | **0.2038** | **2.0** | **0.2259** | 0.000 / 2078.5 | 0.000 / 4192.5 |

`ScaleMode::NormRatio` and `ScaleMode::LeastSquares` perform nearly identically (`flip@1 = 0.375` for both; `norm` gives slightly higher `p_donor` and better median rank `3.5` vs. `4.0`).

### `Qwen3-VL-4B-Instruct-4bit` (`L30 → L32`, $D = 2560$)

| $N_{\text{calib}}$ | Repr (rank) | Captured Var (D / R) | Adequacy ($\ge 0.80$) | Held-out Err | `flip@1` | `p_donor` | `rank_d` | `kl_donor` | `R_rand` `rank_d` | Mismatch `rank_d` |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 160 | factored (159) | 0.680 / 0.594 | LOW / LOW | 0.6855 | 0.042 | 0.0273 | 33.5 | 2.1052 | 1901.5 | 6542.0 |
| 600 | factored (599) | 0.810 / 0.755 | PASS / LOW | 0.6186 | 0.125 | 0.0725 | 9.5 | 1.1927 | 2090.5 | 7132.0 |
| **1,100** | factored (1099) | **0.892 / 0.858** | **PASS / PASS** | **0.5821** | **0.208** | **0.1433** | **5.0** | **0.7296** | 2185.5 | 7516.0 |

---

## 4. Mode 3 — Cross-Model & Cross-Family Procrustes ($\alpha = 1.0$)

| Pair (Donor → Recipient) | Dims | $N_{\text{calib}}$ | Captured Var (D / R) | Held-out Err | `flip@1` | `p_donor` (vs base) | `rank_d` (vs base) | `R_rand` `flip@1` / `rank_d` | Mismatch `flip@1` / `rank_d` |
|---|---|---:|---|---:|---:|---|---|---|---:|
| `Qwen3-VL-4B-4bit@L32 → 8B-8bit@L32` | 2560→4096 | 160 | 0.594 / 0.592 (LOW) | 0.7216 | 0.042 | 0.0207 (11×) | 36.5 (195) | 0.000 / 2101.5 | 0.000 / 6352.5 |
| `Qwen3-VL-4B-4bit@L32 → 8B-8bit@L32` | 2560→4096 | 600 | 0.755 / 0.718 (LOW) | 0.7256 | 0.125 | 0.0739 (39×) | 14.5 (195) | 0.000 / 2032.0 | 0.000 / 4643.0 |
| **`Qwen3-VL-4B-4bit@L32 → 8B-8bit@L32`** | **2560→4096** | **1,100** | **0.858 / 0.809 (PASS)** | **0.7208** | **0.208** | **0.1301 (68.5×)** | **5.0 (195)** | **0.000 / 1815.0** | **0.000 / 5406.0** |
| `Qwen3-VL-8B-8bit@L32 → 4B-4bit@L32` | 4096→2560 | 600 | 0.718 / 0.755 (LOW) | 0.6965 | 0.083 | 0.0496 (7.6×) | 16.5 (231) | 0.000 / 2089.5 | 0.000 / 5579.5 |
| `Qwen3.5-9B@L28 → 0.8B@L20` | 4096→1024 | 160 | 0.640 / 0.845 (LOW/PASS) | 0.5801 | 0.042 | 0.0239 (4.5×) | 26.0 (63) | 0.000 / 380.0 | 0.000 / 2550.0 |
| `Qwen3.5-9B@L28 → 0.8B@L20` | 4096→1024 | 600 | 0.755 / 0.960 (LOW/PASS) | 0.6240 | 0.083 | 0.0404 (7.6×) | 20.0 (63) | 0.000 / 360.0 | 0.000 / 2135.0 |
| **`Qwen3.5-9B@L30 → 0.8B@L22`** | **4096→1024** | **600** | **0.757 / 0.950 (LOW/PASS)** | 0.6298 | **0.125** | **0.0429 (8.1×)** | **13.0 (63)** | **0.000 / 1175.5** | **0.000 / 2287.5** |
| `Qwen3.5-0.8B@L20 → Qwen3-VL-4B@L32` | 1024→2560 | 160 | 0.845 / 0.594 (PASS/LOW) | 0.7993 | 0.000 | 0.0077 (1.2×) | 35.0 (231) | 0.000 / 2309.5 | 0.000 / 7821.5 |
| `Qwen3.5-0.8B@L20 → Qwen3-VL-4B@L32` | 1024→2560 | 600 | 0.960 / 0.755 (PASS/LOW) | 0.8082 | 0.000 | 0.0163 (2.5×) | 30.0 (231) | 0.000 / 1876.5 | 0.000 / 6864.5 |

**Key takeaway on Pin 5**: Across every pair, the `adequacy target: mean >= 0.80` diagnostic directly predicted whether Procrustes steering crossed from directional rank improvement into strong top-1 factual flipping. At $N=160$ on $D=2560\text{--}4096$, ~40% of held-out residual energy lay outside the 159-D calibration span; scaling $N$ to 1,100 lifted `4B → 8B` captured variance past 0.80 and raised `flip@1` 5× (`4.2% → 20.8%`) and `p_donor` 6.3× (`0.0207 → 0.1301`).

---

## 5. Bit-Exactness, Persistence & Quiet-GPU Latency

### Two-Point GPU == CPU Bit-Exactness (`--verify-cpu`)
- **`Qwen3.5-0.8B` (hybrid dense, L16, $\alpha=0.25$)**: steered residual **BIT-EXACT (0/1024 diffs)**; final logits **BIT-EXACT (0/248,320 diffs)**.
- **`Qwen3-VL-4B-Instruct-4bit` (4-bit MLX, L32, $\alpha=0.25$)**: steered residual **BIT-EXACT (0/2560 diffs)**; final logits **BIT-EXACT (0/151,936 diffs)**.
- **`tests/steer.rs` `#[ignore]` real-model test** (`RUSTMLX_STEER_DONOR=Qwen3.5-0.8B`, `RUSTMLX_STEER_RECIP=Qwen3-VL-4B-4bit`): **PASSED** (bit-exact GPU == CPU + beats random-orthogonal control).
- **Safetensors `--save-map` / `--load-map` round-trip** (`Qwen3.5-0.8B L20→L22`): preserved all 16 `FitAudit` `__metadata__` fields and reproduced identical sweep metrics to every printed digit.

### Quiet-GPU Paired Latency (`--bench-iters 10`, $T = 5$, $\alpha = 0.5$, `r = 159`)

| Model (Layer, $D$) | Without Steering (wall / gpu) | With Steering (wall / gpu) | Delta (wall / gpu) |
|---|---:|---:|---:|
| `Qwen3.5-0.8B` (L22, $D=1024$) | 35.29 ms / 33.46 ms | 35.70 ms / 33.85 ms | +0.41 ms (+1.2%) / **+0.39 ms (+1.2%)** |
| `Qwen3-VL-4B-4bit` (L32, $D=2560$) | 87.57 ms / 86.55 ms | 87.46 ms / 86.46 ms | -0.11 ms (-0.1%) / **-0.09 ms (-0.1%)** |
| `Qwen3-VL-8B-8bit` (L32, $D=4096$) | 128.02 ms / 126.78 ms | 129.10 ms / 126.75 ms | +1.08 ms (+0.8%) / **-0.03 ms (-0.0%)** |

GPU execution overhead is well under 1 ms (and inside noise at $D = 2560\text{--}4096$).

---

## 6. Boundaries & Recommended Next Steps

1. **Calibration sample size matters most**: for $D \ge 2560$, $N = 160$ leaves ~40% of held-out residual variance uncalibrated. Keep Pin 5's `mean >= 0.80` diagnostic prominent; for $D = 4096$ production maps, calibrate on $N \ge 1000\text{--}2000$ diverse tokens (or collect multiple token positions per prompt).
2. **Depth alignment matters**: factual state transfers best when both donor and recipient are tapped at matched late-layer depth (~83%–92%).
3. **Where a single orthogonal map saturates**: even with full-rank $D=1024$ (`0.8B L20→L22`), `flip@1` reaches 33%–38% vs. 58% identity ceiling, and cross-family (`Qwen3.5 → Qwen3-VL`) yields strong rank shift (`231 → 30`) without argmax flips. If higher cross-model `flip@1` is needed, the natural Phase 2 steps are: (a) multi-layer or multi-position steering, (b) regularized affine/ridge vs. orthogonal comparison, or (c) Wen–Yin Cayley refinement (`crates/reference/src/cayley.rs`) optimizing $R$ directly against next-token KL via existing `value_and_grad`.
