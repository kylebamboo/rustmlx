# FP Contract — Deterministic Learning-Rate Schedules

Companion to [FP_CONTRACT.md](FP_CONTRACT.md) ("Autodiff", AdamW) and
[FP_CONTRACT_FULL_FINETUNE.md](FP_CONTRACT_FULL_FINETUNE.md).

## 1. Parameters & Validation

`LrSchedule::new(kind, max_lr, min_lr, warmup_steps, total_steps)` validates:

- `max_lr` is finite and `max_lr >= 0.0`.
- `min_lr` is finite and `0.0 <= min_lr <= max_lr`.
- `kind` is one of `Constant`, `Cosine`, or `Linear` (`FromStr`: `"constant"`, `"cosine"`, `"linear"`).

All schedule arithmetic runs on the host in pure IEEE-754 `f64` (using `reference::rope::{PI, sin_cos_f64}`,
zero `libm` calls, zero FMA) and rounds once to `f32` before passing `lr` as a scalar to `AdamW::step`,
so GPU and CPU training streams remain bit-for-bit identical on every platform.

## 2. Step Formula (`0`-indexed `step`)

1. **Constant without warmup (`kind == Constant && warmup_steps == 0`):**
   Returns `max_lr` verbatim (zero bit change vs unscheduled `AdamW`).
2. **Linear warmup (`step < warmup_steps`, `warmup_steps > 0`):**
   `lr(step) = R_f32(((step + 1) as f64 / warmup_steps as f64) * f64(max_lr))`.
   Step `0` takes a positive step `max_lr / warmup_steps` (never wasting a step at `0.0`), and step
   `warmup_steps - 1` reaches `max_lr`.
3. **Post-warmup (`step >= warmup_steps`):**
   - `Constant`: returns `max_lr`.
   - `Linear` / `Cosine`: let `peak_step = warmup_steps.saturating_sub(1)`.
     - If `total_steps <= peak_step + 1`:
       returns `max_lr` when `total_steps <= 1 && warmup_steps == 0 && step == 0`, otherwise `min_lr`.
     - If `step >= total_steps - 1`: returns `min_lr`.
     - Otherwise let `p = (step - peak_step) as f64 / (total_steps - 1 - peak_step) as f64` (`0 <= p < 1`),
       `hi = f64(max_lr)`, `lo = f64(min_lr)`:
       - `Linear`: `R_f32(lo + (1.0 - p) * (hi - lo))`
       - `Cosine`: `(_, c) = sin_cos_f64(PI * p)`, `R_f32(lo + 0.5 * (1.0 + c) * (hi - lo))`.
