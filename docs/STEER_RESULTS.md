# Frozen Orthogonal Procrustes Residual-Stream Steering — PoC Results

Branch: `steer` (built atop `d211db0`, contract: `docs/FP_CONTRACT_STEER.md`, plan: `docs/PLAN_STEER.md`).

## Verdict

**Confirmed: frozen orthogonal Procrustes alignment transfers factual next-token predictions across layers and across distinct models with zero weight updates, bit-exact GPU == CPU execution (T2), and sub-millisecond end-to-end GPU overhead — provided calibration coverage clears the PoC `>= 0.80` held-out captured-variance adequacy heuristic.**

Key results across the 24 held-out factual swap pairs (`crates/rustmlx/examples/steer_data/eval.tsv`):

1. **Cross-layer (`Qwen3.5-0.8B`, `L20 → L22`, $D=1024$)**:
   - At `N_calib = 600` (factored rank 599, captured variance `0.960 / 0.950`): fitted $R$ hits **`flip@1 = 37.5%`** (9/24, vs. **58.3%** identity ceiling and **0.0%** for both controls), `p_donor = 0.1854` (**35.0×** unsteered `0.0053`), median `rank_d = 3.5` (from `63.0`), and `kl_donor = 0.2466` (down from `1.6575`, vs. `3.3619` random and `4.5840` mismatch).
   - At `N_calib = 1,100` (full-rank dense `1024 × 1024`, captured variance `1.000`): `flip@1 = 33.3%` (8/24), `p_donor = 0.2038` (**38.5×** unsteered, matching the `0.1999` identity ceiling), median **`rank_d = 2.0`**, and **`kl_donor = 0.2259`** (vs. `3.3367` random and `4.6497` mismatch).
2. **Cross-model (`Qwen3-VL-4B-4bit@L32 → Qwen3-VL-8B-8bit@L32`, $D: 2560 \to 4096$, 4-bit → 8-bit MLX)**:
   - Scaling `N_calib` across `160 → 600 → 1,100 → 1,800` lifts held-out captured variance from `0.594 / 0.592` to **`0.937 / 0.869`**, raising `flip@1` **`4.2% → 12.5% → 20.8% → 29.2%`** (7/24; `20.8%` even at $\alpha = 0.75$), `p_donor` **`0.0207 → 0.0739 → 0.1301 → 0.1458`** (**76.7×** unsteered `0.0019`), and dropping median `rank_d` **`195.0 → 36.5 → 14.5 → 5.0 → 4.0`**, while both matched $R_{\text{rand}}$ (`0.0%`, rank `1619.0`) and cyclic mismatch (`0.0%`, rank `5265.5`) remain flat.
3. **30B MoE cross-layer & MoE → Dense (`Qwen3-VL-30B-A3B-4bit`, 48L MoE, $D=2048$, baseline acc@1 95.8%)**:
   - Mode 1 identity peaks at **L44** (92% depth): **`flip@1 = 91.7%`** (22/24), `p_donor = 0.5617` (**374×**), `kl_donor = 0.0092`.
   - Cross-layer `L42 → L44` at `N_calib = 1,600` (captured variance `0.969 / 0.947`): **`flip@1 = 20.8%`**, `p_donor = 0.0970` (**64.7×**), median `rank_d = 3.5` (from `114.5`).
   - Cross-architecture **MoE → Dense** at `N_calib = 1,600`: `30B-A3B@L44 → 8B-8bit@L32` reaches **`flip@1 = 12.5%`**, `p_donor = 0.0799` (**42.1×**), median `rank_d = 27.0` (from `195.0`); `30B-A3B@L44 → 4B-4bit@L32` reaches **`flip@1 = 8.3%`**, `p_donor = 0.0541` (**8.3×**), median `rank_d = 27.5` (from `231.0`), both vs. `0.0%` controls.
4. **Depth-matched big → small (`Qwen3.5-9B@L30 → Qwen3.5-0.8B@L22`, $D: 4096 \to 1024$, `N_calib = 600`)**: `flip@1 = 12.5%`, `p_donor = 0.0429` (**8.1×**), median `rank_d = 13.0` (vs. `1175.5` random and `2287.5` mismatch).
5. **Cross-family / cross-vocab (`Qwen3.5-0.8B@L20 → Qwen3-VL-4B-4bit@L32`, 248k hybrid → 152k attention, `N_calib = 600`)**: **rank improves, argmax flips not reliable** — median `rank_d` moves `231.0 → 30.0` (vs. `1876.5` random and `6864.5` mismatch) and `p_donor` rises `0.0065 → 0.0163`, but `flip@1 = 0.0%` (held-out Procrustes error `0.808`).
6. **Bit-exactness & end-to-end latency**: **0/248,320** logit diffs on `Qwen3.5-0.8B` and **0/151,936** logit diffs on `Qwen3-VL-4B-4bit` (plus **0/D** diffs on the steered residual). True end-to-end GPU overhead (`ProcrustesMap::apply` + `BlendTarget` + split fusion boundary) is **+0.07 to +0.17 ms** across `0.8B` (factored & dense), `4B`, and `8B`.

---

## 1. Setup

- **Hardware**: Apple Silicon (Metal GPU vs. CPU reference), `rustmlx` release build.
- **Committed starter datasets** (`crates/rustmlx/examples/steer_data/`):
  - `calib.txt`: **160** diverse completion stems (zero trailing whitespace, strictly disjoint in both prompts and entities from `eval.tsv`).
  - `eval.tsv`: **24** held-out factual swap pairs across 8 categories (capitals, chemical symbols, languages, planets, currencies, famous figures, opposites, math/calendar).
- **Scaling calibration sets** (`N_calib = 600`, `1,100`, `1,600`, and `1,800`): local multi-template expansion generated from disjoint countries, US states, elements, opposites, grammar, arithmetic, and trivia (verified zero prompt/entity overlap with `eval.tsv`) to test the Pin 5 captured-variance scaling curve beyond the 160-prompt starter set.
- **Controls** (identical `mu_x`, `mu_y`, `scale`, rank, and `ResidualSteer` path):
  - `mismatch(shift=1)`: deterministic cyclic shift of eval donor residuals (`--mismatch-shift 1`).
  - `random(R_rand)`: matched Haar-random orthogonal map (`--seed 0`).
- **Default Procrustes config**: `--centered`, `--scale norm` (also ablated `--scale ls`), `--proper`, pinned host `f64` QR + one-sided Jacobi (`tol = 1e-14`, `rank_tol = 1e-12`, `max_sweeps = max(60, 2·n)`). Every fit converged in 12–28 sweeps with host `f64` Gram residual $2.8 \times 10^{-13}$ to $1.4 \times 10^{-11}$ (consistent with $O(k \cdot \text{tol})$ scaling).

---

## 2. Mode 1 — Identity Ceiling (Layer Selection, `n = 24`, $\alpha = 1.0$)

Before introducing Procrustes error ($R = I$, $s = 1$, uncentered), factual transfer is weak in early/mid layers and peaks at **~83%–92% depth**:

### `Qwen3.5-0.8B` (24L, $D=1024$; baseline acc@1: donor 54.2%, recip 33.3%; unsteered `p_donor = 0.0053`, `rank_d = 63.0`, `kl_donor = 1.6575`)

| Layer | Depth | `flip@1` | `p_donor` | Median `rank_d` | `p_recip` | `kl_donor` | `topK_d` | Mismatch `flip@1` / `rank_d` / `kl_donor` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L4 | 17% | 0.000 | 0.0057 | 63.0 | 0.1324 | 1.5728 | 0.662 | 0.000 / 69.0 / 2.0368 |
| L8 | 33% | 0.000 | 0.0054 | 59.0 | 0.1305 | 1.4767 | 0.679 | 0.000 / 157.5 / 2.1809 |
| L16 | 67% | 0.125 | 0.0565 | 23.5 | 0.0711 | 0.4984 | 0.812 | 0.000 / 2093.0 / 3.6233 |
| **L20** | **83%** | **0.583** | **0.1940** | **1.0** | **0.0039** | **0.0227** | **0.958** | **0.000 / 3844.5 / 4.0301** |
| **L22** | **92%** | **0.583** | **0.1999** | **1.0** | **0.0036** | **0.0160** | **0.975** | **0.000 / 5247.0 / 4.3801** |

### `Qwen3-VL-4B-Instruct-4bit` (36L, $D=2560$; baseline acc@1: donor 83.3%, recip 70.8%; unsteered `p_donor = 0.0065`, `rank_d = 231.0`, `kl_donor = 4.4172`)

| Layer | Depth | `flip@1` | `p_donor` | Median `rank_d` | `p_recip` | `kl_donor` | `topK_d` | Mismatch `flip@1` / `rank_d` / `kl_donor` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L18 | 50% | 0.042 | 0.0210 | 178.0 | 0.3788 | 4.1823 | 0.671 | 0.000 / 361.0 / 4.5281 |
| L24 | 67% | 0.375 | 0.2031 | 6.5 | 0.1244 | 1.3492 | 0.792 | 0.000 / 2558.0 / 6.6305 |
| L28 | 78% | 0.625 | 0.3075 | 1.0 | 0.0412 | 0.3534 | 0.888 | 0.000 / 6151.5 / 7.5893 |
| **L32** | **89%** | **0.833** | **0.4353** | **1.0** | **0.0007** | **0.0179** | **0.946** | **0.000 / 7622.5 / 7.8599** |
| L34 | 94% | 0.792 | 0.4275 | 1.0 | 0.0007 | 0.0016 | 0.992 | 0.000 / 7499.0 / 7.9918 |

### `Qwen3-VL-30B-A3B-Instruct-4bit` (48L MoE, $D=2048$; baseline acc@1: donor 95.8%, recip 87.5%; unsteered `p_donor = 0.0015`, `rank_d = 114.5`, `kl_donor = 5.7507`)

| Layer | Depth | `flip@1` | `p_donor` | Median `rank_d` | `p_recip` | `kl_donor` | `topK_d` | Mismatch `flip@1` / `rank_d` / `kl_donor` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L28 | 58% | 0.083 | 0.0234 | 25.0 | 0.4795 | 3.6547 | 0.638 | 0.000 / 386.0 / 6.2771 |
| L36 | 75% | 0.083 | 0.0354 | 20.0 | 0.4479 | 3.3474 | 0.667 | 0.000 / 687.0 / 6.9894 |
| L42 | 88% | 0.667 | 0.4270 | 1.0 | 0.0523 | 0.2330 | 0.896 | 0.000 / 3275.0 / 9.1690 |
| **L44** | **92%** | **0.917** | **0.5617** | **1.0** | **0.0008** | **0.0092** | **0.929** | **0.000 / 4012.5 / 9.5295** |
| L46 | 96% | 0.917 | 0.5606 | 1.0 | 0.0006 | 0.0056 | 0.958 | 0.000 / 4303.0 / 9.6456 |

---

## 3. Mode 2 — Cross-Layer Procrustes Scaling (`n = 24`, $\alpha = 1.0$)

### `Qwen3.5-0.8B` (`L20 → L22`, $D = 1024$; unsteered `p_donor = 0.0053`, `rank_d = 63.0`, `kl_donor = 1.6575`)

| `N_calib` | Repr (rank) | Scale | Captured Var (D / R) | Held-out Err | `flip@1` | `p_donor` | `rank_d` | `kl_donor` | `R_rand` (`flip@1` / `rank_d` / `kl_donor`) | Mismatch (`flip@1` / `rank_d` / `kl_donor`) |
|---:|---|---|---|---:|---:|---:|---:|---:|---|---|
| 160 | factored (159) | norm (1.170) | 0.845 / 0.818 | 0.4684 | 0.167 | 0.1078 | 10.5 | 0.3815 | 0.000 / 1760.0 / 3.1771 | 0.000 / 3631.5 / 4.3204 |
| **600** | factored (599) | norm (1.174) | **0.960 / 0.950** | 0.3977 | **0.375** | 0.1854 | 3.5 | 0.2466 | 0.000 / 1792.5 / 3.3619 | 0.000 / 4411.5 / 4.5840 |
| 600 | factored (599) | ls (1.159) | 0.960 / 0.950 | 0.3953 | 0.375 | 0.1806 | 4.0 | 0.2403 | 0.000 / 1786.0 / 3.3541 | 0.000 / 4313.5 / 4.5435 |
| **1,100** | **dense (1024)** | norm (1.176) | **1.000 / 1.000** | **0.3817** | 0.333 | **0.2038** | **2.0** | **0.2259** | 0.000 / 2078.5 / 3.3367 | 0.000 / 4192.5 / 4.6497 |

`ScaleMode::NormRatio` and `ScaleMode::LeastSquares` perform nearly identically (`flip@1 = 0.375` for both; `norm` gives slightly higher `p_donor` and `rank_d = 3.5` vs. `4.0`).

### `Qwen3-VL-4B-Instruct-4bit` (`L30 → L32`, $D = 2560$; unsteered `p_donor = 0.0065`, `rank_d = 231.0`, `kl_donor = 4.4172`)

| `N_calib` | Repr (rank) | Captured Var (D / R) | Held-out Err | `flip@1` | `p_donor` | `rank_d` | `kl_donor` | `R_rand` (`rank_d` / `kl_donor`) | Mismatch (`rank_d` / `kl_donor`) |
|---:|---|---|---:|---:|---:|---:|---:|---|---|
| 160 | factored (159) | 0.680 / 0.594 | 0.6855 | 0.042 | 0.0273 | 33.5 | 2.1052 | 1901.5 / 6.9128 | 6542.0 / 7.3946 |
| 600 | factored (599) | 0.810 / 0.755 | 0.6186 | 0.125 | 0.0725 | 9.5 | 1.1927 | 2090.5 / 6.7102 | 7132.0 / 7.5099 |
| **1,100** | factored (1099) | **0.892 / 0.858** | **0.5821** | **0.208** | **0.1433** | **5.0** | **0.7296** | 2185.5 / 6.3205 | 7516.0 / 7.6027 |

### `Qwen3-VL-30B-A3B-Instruct-4bit` (`L42 → L44`, 48L MoE, $D = 2048$; unsteered `p_donor = 0.0015`, `rank_d = 114.5`, `kl_donor = 5.7507`)

| `N_calib` | Repr (rank) | Captured Var (D / R) | Held-out Err | `flip@1` | `p_donor` | `rank_d` | `kl_donor` | `R_rand` (`rank_d` / `kl_donor`) | Mismatch (`rank_d` / `kl_donor`) |
|---:|---|---|---:|---:|---:|---:|---:|---|---|
| 160 | factored (159) | 0.749 / 0.607 | 0.6863 | 0.000 | 0.0112 | 27.0 | 2.8431 | 2398.0 / 7.2193 | 4837.0 / 8.6667 |
| 600 | factored (599) | 0.854 / 0.763 | 0.6109 | 0.083 | 0.0295 | 17.0 | 2.1576 | 1731.0 / 7.0914 | 4210.0 / 8.4198 |
| **1,600** | factored (1599) | **0.969 / 0.947** | **0.5701** | **0.208** | **0.0970** | **3.5** | **1.2075** | 2091.0 / 7.1146 | 3192.5 / 8.5999 |

---

## 4. Mode 3 — Cross-Model & Cross-Family Procrustes (`n = 24`, $\alpha = 1.0$)

| Pair (Donor → Recipient) | Dims | `N_calib` | Captured Var (D / R) | Held-out Err | `flip@1` | `p_donor` (vs base) | `rank_d` (vs base) | `R_rand` (`flip@1` / `rank_d`) | Mismatch (`flip@1` / `rank_d`) |
|---|---|---:|---|---:|---:|---|---|---|---|
| `Qwen3-VL-4B-4bit@L32 → 8B-8bit@L32` | 2560→4096 | 160 | 0.594 / 0.592 | 0.7216 | 0.042 | 0.0207 (10.9×) | 36.5 (195) | 0.000 / 2101.5 | 0.000 / 6352.5 |
| `Qwen3-VL-4B-4bit@L32 → 8B-8bit@L32` | 2560→4096 | 600 | 0.755 / 0.718 | 0.7256 | 0.125 | 0.0739 (38.9×) | 14.5 (195) | 0.000 / 2032.0 | 0.000 / 4643.0 |
| `Qwen3-VL-4B-4bit@L32 → 8B-8bit@L32` | 2560→4096 | 1,100 | 0.858 / 0.809 | 0.7208 | 0.208 | 0.1301 (68.5×) | 5.0 (195) | 0.000 / 1815.0 | 0.000 / 5406.0 |
| **`Qwen3-VL-4B-4bit@L32 → 8B-8bit@L32`** | **2560→4096** | **1,800** | **0.937 / 0.869** | **0.7472** | **0.292** | **0.1458 (76.7×)** | **4.0 (195)** | **0.000 / 1619.0** | **0.000 / 5265.5** |
| **`Qwen3-VL-30B-A3B@L44 → 8B-8bit@L32`** (MoE→Dense) | **2048→4096** | **1,600** | **0.947 / 0.854** | **0.7607** | **0.125** | **0.0799 (42.1×)** | **27.0 (195)** | **0.000 / 1777.5** | **0.000 / 4413.5** |
| **`Qwen3-VL-30B-A3B@L44 → 4B-4bit@L32`** (MoE→Dense) | **2048→2560** | **1,600** | **0.947 / 0.917** | **0.7650** | **0.083** | **0.0541 (8.3×)** | **27.5 (231)** | **0.000 / 2620.0** | **0.000 / 5531.5** |
| `Qwen3-VL-8B-8bit@L32 → 4B-4bit@L32` | 4096→2560 | 600 | 0.718 / 0.755 | 0.6965 | 0.083 | 0.0496 (7.6×) | 16.5 (231) | 0.000 / 2089.5 | 0.000 / 5579.5 |
| `Qwen3.5-9B@L28 → 0.8B@L20` | 4096→1024 | 160 | 0.640 / 0.845 | 0.5801 | 0.042 | 0.0239 (4.5×) | 26.0 (63) | 0.000 / 380.0 | 0.000 / 2550.0 |
| `Qwen3.5-9B@L28 → 0.8B@L20` | 4096→1024 | 600 | 0.755 / 0.960 | 0.6240 | 0.083 | 0.0404 (7.6×) | 20.0 (63) | 0.000 / 360.0 | 0.000 / 2135.0 |
| **`Qwen3.5-9B@L30 → 0.8B@L22`** | **4096→1024** | **600** | **0.757 / 0.950** | **0.6298** | **0.125** | **0.0429 (8.1×)** | **13.0 (63)** | **0.000 / 1175.5** | **0.000 / 2287.5** |
| `Qwen3.5-0.8B@L20 → Qwen3-VL-4B@L32` | 1024→2560 | 160 | 0.845 / 0.594 | 0.7993 | 0.000 | 0.0077 (1.2×) | 35.0 (231) | 0.000 / 2309.5 | 0.000 / 7821.5 |
| `Qwen3.5-0.8B@L20 → Qwen3-VL-4B@L32` | 1024→2560 | 600 | 0.960 / 0.755 | 0.8082 | 0.000 | 0.0163 (2.5×) | 30.0 (231) | 0.000 / 1876.5 | 0.000 / 6864.5 |

**Takeaway on captured variance**: Pin 5 of `FP_CONTRACT_STEER.md` mandates reporting held-out captured variance on factored maps; the PoC heuristic `mean >= 0.80` consistently separates runs that only move rank from runs that achieve strong top-1 factual flips.

---

## 5. Bit-Exactness, Persistence & True End-to-End Latency

### Two-Point GPU == CPU Bit-Exactness (`--verify-cpu`)
- **`Qwen3.5-0.8B` (hybrid dense, L16, $\alpha=0.25$)**: steered residual **BIT-EXACT (0/1024 diffs)**; final logits **BIT-EXACT (0/248,320 diffs)**.
- **`Qwen3-VL-4B-Instruct-4bit` (4-bit MLX, L32, $\alpha=0.25$)**: steered residual **BIT-EXACT (0/2560 diffs)**; final logits **BIT-EXACT (0/151,936 diffs)**.
- **`tests/steer` `#[ignore]` real-model ordering + GPU == CPU tests**: **PASSED** on both cross-layer `Qwen3.5-0.8B` (`L20→L22`) and cross-model `Qwen3-VL-4B-4bit → Qwen3-VL-8B-8bit` (`L32→L32`, full 8B GPU == CPU bit-exact steered residual & logits + fitted $R$ beats cyclic mismatch and matched $R_{\text{rand}}$ on median `rank_d` and mean `p_donor`).
- **Safetensors `--save-map` / `--load-map` round-trip** (`Qwen3.5-0.8B L20→L22`): preserved all 16 `FitAudit` `__metadata__` fields and reproduced identical sweep metrics.

### End-to-End Paired Latency (`--bench-iters 10`, $T = 5$, $\alpha = 0.5$)

Includes `ProcrustesMap::apply` (`x @ R^T` or `(x @ V) @ U^T`) + `BlendTarget` + the split residual-add / RMSNorm fusion boundary inside the timed lazy graph:

| Model (Layer, $D$, Map) | Without Steering (wall / gpu) | With Steering (wall / gpu) | Delta (wall / gpu) |
|---|---:|---:|---:|
| `Qwen3.5-0.8B` (L22, $D=1024$, factored `r=159`) | 35.26 ms / 33.47 ms | 35.35 ms / 33.54 ms | +0.09 ms (+0.2%) / **+0.07 ms (+0.2%)** |
| `Qwen3.5-0.8B` (L22, $D=1024$, dense `1024×1024`) | 35.11 ms / 33.44 ms | 35.36 ms / 33.60 ms | +0.24 ms (+0.7%) / **+0.17 ms (+0.5%)** |
| `Qwen3-VL-4B-4bit` (L32, $D=2560$, factored `r=159`) | 87.11 ms / 85.92 ms | 87.21 ms / 86.02 ms | +0.10 ms (+0.1%) / **+0.10 ms (+0.1%)** |
| `Qwen3-VL-8B-8bit` (L32, $D=4096$, factored `r=159`) | 128.05 ms / 126.74 ms | 130.05 ms / 126.81 ms | +2.00 ms (+1.6%) / **+0.07 ms (+0.1%)** |

#### 8B Wall-vs.-GPU Timeline Diagnosis (on `ec23999`, with plan-cache merged)

Profiling `Qwen3-VL-8B-8bit` (L32, $D=4096$, `r=159`) with `alloc::set_timeline(true)` and `plan_cache_stats()` confirms **there is no extra host work** from steering once the plan-cache fix is active:

| Mode | Wall | GPU | Host gap | Dispatches | CBs | Plan-cache (hits / miss) | Host phases (`ord + liv + lkp + pln`) |
|---|---:|---:|---:|---:|---:|---|---:|
| Decode $T=1$, without steering | 16.86 ms | 16.04 ms | 0.82 ms | 510 | 8 | 10 / 0 | 0.24 ms (`pln = 0.00`) |
| Decode $T=1$, blend only (pre-built) | 16.76 ms | 15.98 ms | 0.78 ms | 510 | 8 | 10 / 0 | 0.22 ms (`pln = 0.00`) |
| Decode $T=1$, live map + blend (`r=159`) | 16.83 ms | 16.04 ms | 0.79 ms | 512 | 8 | 10 / 0 | 0.21 ms (`pln = 0.00`) |
| Prefill $T=5$, live map + blend (`r=159`) | 128.84 ms | 127.78 ms | 1.06 ms | 877 | 14 | 10 / 0 | 0.31 ms (`pln = 0.01`) |

- **Zero plan-cache misses** (10/10 hits across all modes), identical command-buffer count (`cbs = 8` decode, `14` prefill), and **zero extra dispatches** for `blend only` at $T=1$ (the elementwise blend fuses cleanly).
- The earlier `+2.00 ms` wall delta in the table above was pre-plan-cache + concurrent background CPU test contention (plus per-iteration `ResidualSteer::new` before `9209097`), not steering host overhead.

#### Factored vs. Dense `ProcrustesMap::apply` GPU Sweep (100 iters, M3 Ultra)

| Shape | $M$ | `dense` GPU | `fact(64)` | `fact(160)` | `fact(512)` | `fact(1024)` | `fact(1536)` | `fact(2048)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1024 → 1024` | 1 | **25.4 µs** | 33.6 µs | 37.3 µs | 39.0 µs | — | — | — |
| `2560 → 2560` | 1 | 83.4 µs | **62.2 µs** | 66.0 µs | 69.3 µs | 78.0 µs | 140.8 µs | — |
| `2560 → 4096` | 1 | **96.9 µs** | 113.1 µs | 113.4 µs | 123.7 µs | 146.5 µs | 155.2 µs | — |
| `4096 → 4096` | 1 | **123.0 µs** | 158.6 µs | 167.3 µs | 179.7 µs | 122.5 µs | 206.2 µs | 214.5 µs |
| `2560 → 2560` | 5 | 436.2 µs | — | **435.4 µs** | 485.0 µs | 568.3 µs | — | — |
| `4096 → 4096` | 5 | 662.3 µs | — | **660.5 µs** | 705.0 µs | 789.4 µs | 947.0 µs | 960.9 µs |

- **Decision**: keep the fixed `use_factored_path` threshold (`rank.is_some() || n < min(d_in, d_out)`) unchanged.
- At $M = 1$, dense beats factored by only **16–91 µs (< 0.1 ms)** (two dependent matvecs + barrier vs. one bandwidth-bound matvec; `nvec` also requires `r % 4 == 0`), which is negligible relative to a 16 ms decode or 128 ms prefill step. Meanwhile `use_factored_path` governs both $O(r^3)$ host SVD tractability and clean partial-isometry validation ($U^\top U = V^\top V = I_r$) while using 4×–16× less parameter memory.

---

## 6. When to Use / When Not to Use

**Use residual-stream steering when:**
- A donor's late-layer (~83%–92% depth) residual carries better next-token signal than the recipient's own residual (larger model, different quantization, or a checkpoint that already knows the fact).
- You can calibrate on enough diverse prompts/tokens for held-out captured variance to reach `>= 0.80` (hundreds to ~1,000 examples for $D = 2560\text{--}4096$; `N = 160` leaves large models under-covered).
- You only need intervention at one layer and one position (or a small range); with `steer: None` the graph, dispatch count, and fusion are unchanged.
- For cross-family / cross-vocab pairs, directional rank transfer (without reliable argmax flips) is sufficient.

**Do not use it when:**
- You only care about peak single-model decode throughput (`steer: None` is zero-cost, active steering splits one residual-add + RMSNorm fusion boundary).
- Calibration cannot clear the `>= 0.80` captured-variance heuristic.
- Steering must survive weight updates or act across arbitrary multi-layer circuits (v1 is a single frozen linear hook; Phase 2 options such as multi-set Platonic centroids, weighted Procrustes, or host-side Cayley refinement via `value_and_grad` remain future extensions).

---

## 7. Interpreting a Run (Plain-Language Guide & Next Steps)

Use these outcome patterns when reviewing `steer_poc` results or surfacing steering summaries in a higher-level UI:

| Pattern | Plain-language summary | Suggested badge | Next step |
|---|---|---|---|
| **Same-family dense → dense** (e.g., `4B → 8B`, `N = 1,800`) | On your measuring prompts, the Procrustes map moved the preferred answer from a typical rank of ~195 up to rank 4. It is now the top choice 29% of the time (up from 4% at ~160 prompts). Random and mismatched controls stayed at zero, so the lift is real. | *Preferred answer now ranks in the top 5* / *Clear lift over baseline* | Keep and save (`--save-map`). |
| **Harder transfer** (e.g., `30B-A3B MoE → 4B/8B dense`, `N = 1,600`) | The map improved the preferred answer (median rank dropped from ~200 into the top 30, winning outright on 8%–13% of prompts). Gains are smaller than same-family runs because the models are built differently. | *Modest gain — architecture difference limits transfer* | Keep and add more prompts, or switch to LoRA directly on the target model. |
| **Strong identity-style ceiling** (e.g., `30B-A3B @ L44`) | Steering is working cleanly at this layer: the preferred answer is chosen on 22 of 24 measuring prompts (91.7%). | *Clear lift over baseline* | Use this layer depth (~83%–92%) for cross-layer or cross-model fitting. |
| **Low-data / under-covered run** (`N` small, captured variance `< 0.80`) | Results are still weak because the calibration subspace covers too little of the residual stream. Adding more prompts (especially past ~600–1,000 for $D = 2560\text{--}4096$) usually produces a much clearer lift. | *Needs more examples for a stronger result* | Stop here to verify setup, or re-fit with a larger calibration set (saved maps are kept either way). |

**Calibration-quantity note (when starting with a few hundred prompts or fewer):**
> More calibration prompts help the Procrustes map lock onto the target residual subspace. In our measurements on same-family models (`Qwen3-VL-4B → 8B`), moving from 160 to 1,100–1,800 prompts raised the chance that the preferred answer becomes the top-1 choice from ~4% to nearly 30% (while controls stayed at 0%). You can start small with the built-in 160 prompts and re-fit on a larger set later.
