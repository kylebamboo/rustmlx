# Floating-Point Contract: Preference Optimization (`DPO`, `SimPO`, `ORPO`)

Companion contract to [`FP_CONTRACT.md`](FP_CONTRACT.md) ("LoRA" and "Autodiff"),
[`FP_CONTRACT_CHUNKED_LOSS.md`](FP_CONTRACT_CHUNKED_LOSS.md), and
[`FP_CONTRACT_DORA.md`](FP_CONTRACT_DORA.md). Every operation in `rustmlx::dpo` (`rustmlx dpo-train`)
is **Tier T2 (`Device::Gpu == Device::Cpu` 0-ULP bit-identical)**, uses **zero external crates**,
**zero new Metal shaders**, **zero Metal math-library transcendentals**, and **zero duplicate
reference-model weights**.

---

## 1. Single-Model Zero-Extra-RAM Reference Pass (`DetachedRefGuard`)

For **DPO**, the reference distribution $\pi_{\text{ref}}$ is the frozen base model before adapter
training:

1. Only **one** `LlamaModel` resides in memory (dense safetensors, MLX 4/8-bit, or GGUF).
2. Before evaluating $\pi_{\text{ref}}$ on a preference batch, `DetachedRefGuard` atomically:
   - removes `ad = model.adapter.take()`, and
   - for every `SavedModule` in `ad.saved` (`--train-norms` / `--train-lm-head`) currently installed in
     `model`, swaps `s.original.clone()` (`Arc` handle copy, **0 buffer bytes allocated**) into the
     corresponding model slot.
3. The reference token negative log-likelihood sums `ref_nll_w` and `ref_nll_l` (`F32 [B]`) are
   evaluated **outside** `value_and_grad` (`no_grad`, retaining zero backward tape or activations, and
   with Philox LoRA dropout inactive).
4. Before returning (and on `Drop` if an error occurs), `DetachedRefGuard` swaps each `s.installed`
   weight back into `model` and restores `model.adapter = Some(ad)`.
5. **SimPO** and **ORPO** are reference-free and execute only the policy forward+backward pass.

---

## 2. Overflow-Safe & Boundary-Exact Scalar Primitives (`F32`)

### 2.1 `log_sigmoid_f32(z)` (`log(1 / (1 + exp(-z)))`)

Using `min(z, 0) - log(1 + exp(-|z|))` produces an incorrect derivative (`1.5` instead of `0.5`) at
`z = 0.0` (which occurs on step 0 of every DPO run where $\pi_\theta = \pi_{\text{ref}}$) because
`Minimum` and `Abs` split ties differently at zero. `rustmlx::dpo::log_sigmoid_f32` pins **one**
`CompareOp::Lt` mask for both branches:

```text
neg  = compare_lt(z, 0.0_f32)
a    = where(neg, z, neg(z))                    // a = -|z| <= 0, so exp_f32(a) in [0, 1] never overflows
m    = where(neg, z, 0.0_f32)                   // m = z if z < 0 else 0.0 (dm/dz(±0.0) = 0.0)
out  = sub(m, log_f32(add(1.0_f32, exp_f32(a))))
```

- **Forward:** `a <= 0.0_f32` everywhere; no `exp` overflow for any finite `z in [-FLT_MAX, +FLT_MAX]`.
  At `z = ±0.0_f32`, `out = -log_f32(2.0_f32) = -0.6931472_f32`.
- **Backward VJP at `z = ±0.0_f32`:** `neg = false`, so `dm/dz = 0`, `da/dz = -1`, and
  `dout/dz = -(-1) * exp(0) / (1 + exp(0)) = 0.5_f32` **bit-for-bit**.

### 2.2 `log1mexp_neg_f32(a)` (`log(1 - exp(-a))` for `a >= 0`, ORPO)

For mean token NLL $a \ge 0$, naive `log(1 - exp(-a))` loses precision as $a \to 0^+$ and evaluates to
`log(0) = -inf` (yielding `NaN` gradients) when $a < 2^{-24}$:

```text
ac     = maximum(a, 1e-30_f32)                  // strictly above 2^-126 FTZ boundary
small  = compare_lt(ac, 1e-2_f32)
approx = add(sub(log_f32(ac), mul(ac, 0.5_f32)), mul(mul(ac, ac), 1.0_f32 / 24.0_f32))
a_hi   = where(small, 1e-2_f32, ac)             // keeps unselected exact branch away from a = 0 in VJP
exact  = log_f32(sub(1.0_f32, exp_f32(neg(a_hi))))
out    = where(small, approx, exact)
```

- For $a \in [10^{-30}, 10^{-2})$, the 3-term series $\log a - \frac{a}{2} + \frac{a^2}{24}$ has
  truncation error $\frac{a^4}{2880} < 3.5 \times 10^{-12} \ll 2^{-24}$ (`< 10^-4` ULP of `f32`).
- For $a \ge 10^{-2}$, $1 - e^{-a} \ge 0.00995$ (zero catastrophic cancellation), and guarding
  unselected lanes with `1e-2_f32` prevents `0 * inf = NaN` in the unselected branch's VJP.

---

## 3. Token Log-Probabilities, Padding Separation & Loss Equations

Given a batch of $B \ge 1$ preference pairs $(x_b, y_{w,b}, y_{l,b})$ (`b = 0..B`):

1. **Separate right-padded forwards & single checkpointed vocabulary head:**
   - Chosen sequences `{(prompt_b + chosen_b, mask_{w,b})}` form `chosen_batch` (`[B, W_w]`,
     $n_{w,b} \ge 1$ target tokens per example); rejected sequences form `rejected_batch` (`[B, W_l]`,
     $n_{l,b} \ge 1$ target tokens per example).
   - Under Philox LoRA dropout at optimizer step `step` and accumulation index `mb`, `chosen_batch`
     uses `micro_batch = 2 * mb` and `rejected_batch` uses `micro_batch = 2 * mb + 1`.
   - Target hidden states from `chosen_batch` (`M_w = sum_b n_{w,b}` rows) and `rejected_batch`
     (`M_l = sum_b n_{l,b}` rows) are concatenated to `[M_w + M_l, D]` and scored in **one**
     checkpointed `target_nlls` call (`LOSS_CHUNK_ROWS = 128`, `FP_CONTRACT_CHUNKED_LOSS.md`, including
     any `HeadPost` logit scaling / softcapping).
   - Per-example NLL sums $N_\theta(w_b) = \sum_{t=1}^{n_{w,b}} \text{nll}_{w,b,t}$ and
     $N_\theta(l_b) = \sum_{t=1}^{n_{l,b}} \text{nll}_{l,b,t}$ are reduced in `F32` via `try_sum(-1)`
     over each example's contiguous slice `[lo..hi]` (`log pi_theta(y | x) = -N_theta(y)`).

2. **Per-pair objective $\ell_b$ (`F32`):**
   - **DPO** (`beta > 0`, `label_smoothing = eps in [0.0, 0.5)`):
     ```text
     delta_w = sub(N_ref(w_b), N_theta(w_b))
     delta_l = sub(N_ref(l_b), N_theta(l_b))
     u_b     = mul(beta, sub(delta_w, delta_l))
     ell_b   = if eps == 0.0 {
                   neg(log_sigmoid_f32(u_b))
               } else {
                   neg(add(mul(1.0 - eps, log_sigmoid_f32(u_b)),
                           mul(eps, log_sigmoid_f32(neg(u_b)))))
               }
     ```
     Rewards reported in `DpoStepStats`: $r_{w,b} = \beta \delta_w$, $r_{l,b} = \beta \delta_l$.
     At step 0 ($B = +0.0$, dropout off), $u_b = +0.0 \implies \ell_b = \log(2) = 0.6931472\text{\_f32}$.
   - **SimPO** (Meng et al., NeurIPS 2024; `beta > 0`, `gamma >= 0`, `label_smoothing = eps in [0.0, 0.5)`):
     ```text
     s_w   = neg(div(N_theta(w_b), f32(n_{w,b})))
     s_l   = neg(div(N_theta(l_b), f32(n_{l,b})))
     u_b   = sub(mul(beta, sub(s_w, s_l)), gamma)
     ell_b = (same log_sigmoid_f32 / label_smoothing formula on u_b as DPO)
     ```
     Rewards reported: $r_{w,b} = \beta s_w$, $r_{l,b} = \beta s_l$.
   - **ORPO** (Hong et al., EMNLP 2024; `lambda >= 0`):
     ```text
     a_w      = div(N_theta(w_b), f32(n_{w,b}))          // SFT mean token NLL >= 0
     a_l      = div(N_theta(l_b), f32(n_{l,b}))
     log_odds = add(sub(a_l, a_w), sub(log1mexp_neg_f32(a_l), log1mexp_neg_f32(a_w)))
     ell_b    = sub(a_w, mul(lambda, log_sigmoid_f32(log_odds)))
     ```
     Rewards reported: $r_{w,b} = -a_w - \operatorname{log1mexp\_neg\_f32}(a_w)$,
     $r_{l,b} = -a_l - \operatorname{log1mexp\_neg\_f32}(a_l)$ (so $r_{w,b} - r_{l,b} = \text{log\_odds}$).

3. **Batch & gradient-accumulation reduction:**
   - Single batch (`B` pairs): `L = mul(sum(ell_0..B), scalar(reference::ops::div(1.0, B as f32)))`.
   - Across `M` micro-batches (`total_pairs = sum_m B_m`): micro-batch pair-loss sums `sum(ell)` and
     their gradients are accumulated in `F32` in micro-batch order `0..M` and multiplied once at
     `apply` by `reference::ops::div(1.0, total_pairs as f32)`, so `batch = B, accum = 1` (at `B = 1`
     per micro-batch) and accumulated multi-step updates follow the exact same single-division rule as
     `LoraTrainer`.

---

## 4. Non-Equivalent Mutations Killed by Tests

1. Using `min(z, 0) - log(1 + exp(-|z|))` in `log_sigmoid_f32` (caught by `z = ±0.0` VJP == `0.5` test
   and step-0 DPO gradient check).
2. Omitting the `a < 1e-2` Taylor branch in `log1mexp_neg_f32` (caught by `a = 1e-10` forward/VJP
   finiteness and `f64` oracle comparison).
3. Forgetting to swap `SavedModule.original` inside `DetachedRefGuard` when `--train-norms` /
   `--train-lm-head` is active (caught by asserting $\pi_{\text{ref}}$ NLLs remain 0-ULP constant
   across multi-step DPO updates with `modules_to_save`).
4. Scoring prompt tokens in `chosen` / `rejected` instead of `completion_mask(prompt_len, full_len)`
   (caught by prompt-perturbation invariance on SimPO/ORPO completion masks and DPO $\delta$ checks).
5. Dividing by `n_w` in DPO (length-normalized SimPO) or omitting `1 / n_w` in SimPO/ORPO (caught by
   asymmetric chosen/rejected length scalar oracle tests).
